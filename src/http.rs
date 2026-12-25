//! 本機 REST API（基於 `axum` + `hyper` HTTP/1.1 與獨立 OS worker thread），提供兩套運作模式：
//! - **Full 模式**（預設）：同時暴露筆記 RAG 工具與 `POST /v1/embed`。
//! - **EmbedOnly 無狀態模式**（`--embed-only`）：僅開放 `GET /health` 與 `POST /v1/embed`，
//!   不開啟任何向量資料庫，適合做為無狀態 Embedding 微服務。
//!
//! ## 安全與可用性防護設計
//! 1. **Loopback 預設綁定**：`parse_listen_addr` 預設只允許 `127.0.0.1` / `[::1]`，
//!    除非明確設定 `--allow-non-loopback`（例如跑在容器內）。
//! 2. **Host Header 白名單**：所有 `/v1/*` 與未知路由皆檢查 `Host` 必須是 loopback
//!    或 `--allowed-host`（擋掉 DNS rebinding 攻擊）；`GET /health` 豁免 `Host` 檢查，
//!    方便 Kubernetes kubelet 直接以 Pod IP 執行探針。
//! 3. **Constant-time Bearer Token**：`/v1/*` 端點一律在讀取 body 前檢查 `Authorization: Bearer <token>`，
//!    並先用 `blake3::hash` 雜湊後比對，避免計時側通道（timing side-channel）。
//! 4. **Pre-body 防護與逾時隔離**：先檢查 `Content-Length` 上限（1 MiB）與 body/header 讀取逾時，
//!    避免超大宣告長度配置記憶體或慢速連線阻塞；`/health` 直接於 async 層回應，不受推論阻塞。
//! 5. **獨立 OS Worker Thread**：推論與同步 `postgres` 客戶端皆執行於專用 `std::thread`，
//!    絕不進入 Tokio runtime，以有界佇列提供背壓（滿載回 `503`）。
//! 6. **無 CORS + `Cache-Control: no-store`**：不回傳任何 CORS header。
//!
//! ## 端點一覽
//! | Method | Path              | Body                                 | 對應功能         |
//! |--------|-------------------|--------------------------------------|------------------|
//! | GET    | `/health`         | –（不需 token / 豁免 Host，回傳 mode）| 健康檢查         |
//! | GET    | `/v1/stats`       | –                                    | `index_stats`    |
//! | POST   | `/v1/embed`       | `{text, task?, title?, dimension?}`  | 純文字向量化     |
//! | POST   | `/v1/search`      | `{query, top_k?, mode?}`             | `search_notes`   |
//! | POST   | `/v1/search/file` | `{path, top_k?}`                     | `search_by_file` |
//! | POST   | `/v1/index`       | `{path?}`                            | `index_folder`   |
//!
//! 錯誤回應統一為 `{"error": {"code": "...", "message": "..."}}`。

use anyhow::{Context, Result, anyhow};
use axum::Router;
use axum::body::to_bytes;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::Response;
use hyper::server::conn::http1;
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::service::TowerToHyperService;
use serde_json::{Value, json};
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Semaphore, mpsc, oneshot, watch};

use crate::mcp::{Embedder, McpServer, ToolError};
use crate::model::{BASE_EMBEDDING_DIM, MODEL_ID, TokenLimitExceeded};
use crate::task::TaskType;

/// 預設監聽位址（僅限本機 loopback）。
pub const DEFAULT_LISTEN: &str = "127.0.0.1:8787";
/// 單筆 HTTP 請求 body 最大上限（1 MiB），防止大量 payload 耗盡記憶體。
pub const MAX_BODY_BYTES: usize = 1024 * 1024;

/// HTTP 伺服器逾時、連線數上限與佇列背壓設定。
#[derive(Debug, Clone, Copy)]
pub struct ServeConfig {
    /// 等待 HTTP request headers 完成的最大時間。
    pub header_read_timeout: Duration,
    /// 等待 HTTP request body 讀取完成的最大時間。
    pub body_read_timeout: Duration,
    /// 單筆請求於 worker 佇列排隊＋執行的總逾時上限。
    pub request_timeout: Duration,
    /// worker 執行緒前方有界佇列的最大請求數（滿載直接回 `503`）。
    pub max_queue_depth: usize,
    /// 同時允許的最大 TCP 連線數（超過時立即丟棄連線，防止連線洪水耗盡 FD／記憶體）。
    pub max_connections: usize,
    /// 收到關閉訊號後等待進行中連線結束的寬限時間。
    pub shutdown_grace_period: Duration,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            header_read_timeout: Duration::from_secs(10),
            body_read_timeout: Duration::from_secs(10),
            request_timeout: Duration::from_secs(120),
            max_queue_depth: 16,
            max_connections: 128,
            shutdown_grace_period: Duration::from_secs(10),
        }
    }
}

/// 抽離自 HTTP 框架的純資料請求結構，讓路由、認證與參數驗證不需啟動 TCP server 即可單元測試。
#[derive(Debug, Clone, Copy)]
pub struct ApiRequest<'a> {
    pub method: &'a str,
    /// 請求路徑（不含主機；驗證與比對時會剝除 `?query`）。
    pub path: &'a str,
    pub host: Option<&'a str>,
    pub authorization: Option<&'a str>,
    pub content_type: Option<&'a str>,
    pub body: &'a [u8],
}

struct OwnedApiRequest {
    method: String,
    path: String,
    host: Option<String>,
    authorization: Option<String>,
    content_type: Option<String>,
    body: Vec<u8>,
}

impl OwnedApiRequest {
    fn as_ref(&self) -> ApiRequest<'_> {
        ApiRequest {
            method: &self.method,
            path: &self.path,
            host: self.host.as_deref(),
            authorization: self.authorization.as_deref(),
            content_type: self.content_type.as_deref(),
            body: &self.body,
        }
    }
}

/// 純資料 HTTP 回應結構（由 [`ApiServer::handle`] 產生）。
#[derive(Debug, Clone)]
pub struct ApiResponse {
    pub status: u16,
    pub body: Value,
}

impl ApiResponse {
    fn ok(body: Value) -> Self {
        Self { status: 200, body }
    }

    fn error(status: u16, code: &str, message: impl Into<String>) -> Self {
        Self {
            status,
            body: json!({ "error": { "code": code, "message": message.into() } }),
        }
    }
}

/// HTTP 伺服器的後端模式：完整 MCP 筆記工具組，或純無狀態向量推論器。
enum ApiBackend<E: Embedder> {
    Full(McpServer<E>),
    EmbedOnly(E),
}

impl<E: Embedder> ApiBackend<E> {
    fn mode_name(&self) -> &'static str {
        match self {
            Self::Full(_) => "full",
            Self::EmbedOnly(_) => "embed-only",
        }
    }

    /// 兩種模式共用同一個 `Embedder` 介面，因此 `POST /v1/embed` 可無縫支援兩者。
    fn embedder_mut(&mut self) -> &mut E {
        match self {
            Self::Full(service) => service.embedder_mut(),
            Self::EmbedOnly(embedder) => embedder,
        }
    }
}

/// 不可變的安全守門員狀態，供 async HTTP 層在讀取 body 前快速驗證請求。
struct HttpGuardState {
    mode: &'static str,
    token_hash: blake3::Hash,
    allowed_hosts: Vec<String>,
    body_read_timeout: Duration,
    request_timeout: Duration,
    worker_tx: mpsc::Sender<(OwnedApiRequest, oneshot::Sender<ApiResponse>)>,
}

impl HttpGuardState {
    fn host_allowed(&self, host: Option<&str>) -> bool {
        host_allowed_in(&self.allowed_hosts, host)
    }

    fn authorized(&self, header: Option<&str>) -> bool {
        authorized_with_hash(&self.token_hash, header)
    }
}

/// 包裝 [`McpServer`] 工具組或純無狀態 [`Embedder`] 的 REST API 伺服器。
pub struct ApiServer<E: Embedder> {
    backend: ApiBackend<E>,
    /// 以 BLAKE3 儲存 token 雜湊值，比對時採固定時間（constant-time）。
    token_hash: blake3::Hash,
    /// 額外允許出現在 `Host` header 的小寫主機名稱（不含 port）。
    allowed_hosts: Vec<String>,
}

impl<E: Embedder> ApiServer<E> {
    /// 建立完整模式（MCP 工具 + `/v1/embed`）的 API server；`token` 不得為空。
    pub fn new(service: McpServer<E>, token: &str) -> Result<Self> {
        Self::with_backend(ApiBackend::Full(service), token)
    }

    /// 建立無狀態純向量 API server（僅開放 `GET /health` + `POST /v1/embed`）。
    pub fn new_embed_only(embedder: E, token: &str) -> Result<Self> {
        Self::with_backend(ApiBackend::EmbedOnly(embedder), token)
    }

    fn with_backend(backend: ApiBackend<E>, token: &str) -> Result<Self> {
        if token.is_empty() {
            return Err(anyhow!("API token must not be empty"));
        }
        Ok(Self {
            backend,
            token_hash: blake3::hash(token.as_bytes()),
            allowed_hosts: Vec::new(),
        })
    }

    /// 註冊額外允許的 `Host` 名稱（不分大小寫、不含 port，例如容器名稱 `egm`）；空字串會被忽略。
    pub fn with_allowed_hosts(mut self, hosts: &[String]) -> Self {
        self.allowed_hosts = hosts
            .iter()
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect();
        self
    }

    /// 檢查 `Host` header 是否為 loopback 或位於白名單內（防 DNS rebinding）。
    fn host_allowed(&self, host: Option<&str>) -> bool {
        host_allowed_in(&self.allowed_hosts, host)
    }

    /// 純函式請求處理器，依序執行檢查：
    /// `GET /health (200，豁免 Host 與 Auth)` → `Host 白名單 (403)` → `路由/方法比對 (404/405)` →
    /// `Bearer Auth (401)` → `JSON Body 解析 (400/415)` → `派送至 /v1/embed 或對應工具`。
    pub fn handle(&mut self, req: &ApiRequest) -> ApiResponse {
        let path = req.path.split('?').next().unwrap_or("");
        if req.method == "GET" && path == "/health" {
            return health_response(self.backend.mode_name());
        }

        if !self.host_allowed(req.host) {
            return forbidden_host_response();
        }

        let route = match match_route(req.method, path) {
            RouteMatch::Health => return health_response(self.backend.mode_name()),
            RouteMatch::Valid(r) => r,
            RouteMatch::MethodNotAllowed => {
                return method_not_allowed_response(req.method, path);
            }
            RouteMatch::NotFound => return not_found_response(path),
        };

        if !self.authorized(req.authorization) {
            return unauthorized_response();
        }

        let args = if req.method == "POST" {
            match parse_json_body(req) {
                Ok(args) => args,
                Err(resp) => return resp,
            }
        } else {
            json!({})
        };

        match route {
            ApiRoute::Embed => self.handle_embed(&args),
            ApiRoute::Tool(tool) => match &mut self.backend {
                ApiBackend::Full(service) => match service.run_tool(tool, &args) {
                    Ok(result) => ApiResponse::ok(
                        result
                            .get("structuredContent")
                            .cloned()
                            .unwrap_or(Value::Null),
                    ),
                    Err(ToolError::InvalidParams(m)) => {
                        ApiResponse::error(400, "invalid_params", m)
                    }
                    Err(ToolError::NotFound(m)) => ApiResponse::error(404, "not_enabled", m),
                    Err(ToolError::Failed(m)) => ApiResponse::error(500, "tool_failed", m),
                },
                ApiBackend::EmbedOnly(_) => ApiResponse::error(
                    404,
                    "not_enabled",
                    format!(
                        "{path} is disabled in embed-only mode; only /health and /v1/embed are active"
                    ),
                ),
            },
        }
    }

    /// 處理 `POST /v1/embed`：驗證請求欄位並產生單筆文字向量。
    ///
    /// - `text`：必填非空白字串
    /// - `task`：選填（預設 `"search-query"`），對應 [`TaskType::parse_kebab`]
    /// - `title`：僅在 `task == "document"` 時允許傳入非 null 字串（供拼接 `title: ... | text: ...`）
    /// - `dimension`：選填（預設 768，範圍 `1..=768`），指定 MRL 輸出維度
    fn handle_embed(&mut self, args: &Value) -> ApiResponse {
        let Some(text) = args
            .get("text")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        else {
            return ApiResponse::error(400, "invalid_params", "text must be a non-empty string");
        };

        let task = match args.get("task") {
            None | Some(Value::Null) => TaskType::SearchQuery,
            Some(Value::String(s)) => match TaskType::parse_kebab(s) {
                Ok(t) => t,
                Err(msg) => return ApiResponse::error(400, "invalid_params", msg),
            },
            Some(_) => return ApiResponse::error(400, "invalid_params", "task must be a string"),
        };

        let title = match args.get("title") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                if task != TaskType::Document {
                    return ApiResponse::error(
                        400,
                        "invalid_params",
                        "title is only allowed when task is \"document\"",
                    );
                }
                Some(s.as_str())
            }
            Some(_) => {
                return ApiResponse::error(400, "invalid_params", "title must be a string or null");
            }
        };

        let dimension = match args.get("dimension") {
            None | Some(Value::Null) => BASE_EMBEDDING_DIM,
            Some(v) => match v.as_u64() {
                Some(d) if (1..=BASE_EMBEDDING_DIM as u64).contains(&d) => d as usize,
                _ => {
                    return ApiResponse::error(
                        400,
                        "invalid_params",
                        format!("dimension must be an integer between 1 and {BASE_EMBEDDING_DIM}"),
                    );
                }
            },
        };

        match self
            .backend
            .embedder_mut()
            .embed_text(text, task, title, dimension)
        {
            Ok(embedding) => {
                let dim = embedding.len();
                ApiResponse::ok(json!({
                    "embedding": embedding,
                    "dimension": dim,
                    "model": MODEL_ID,
                }))
            }
            Err(e) if e.downcast_ref::<TokenLimitExceeded>().is_some() => {
                ApiResponse::error(400, "token_limit_exceeded", format!("{e}"))
            }
            Err(e) => ApiResponse::error(500, "embed_failed", format!("{e:#}")),
        }
    }

    /// 驗證 `Authorization: Bearer <token>`（scheme 不分大小寫，雜湊後做固定時間比對）。
    fn authorized(&self, header: Option<&str>) -> bool {
        authorized_with_hash(&self.token_hash, header)
    }

    /// 綁定 `addr` 並啟動 HTTP/1.1 伺服器（監聽 `SIGINT` / `SIGTERM` 執行優雅關閉）。
    pub fn serve_addr(self, addr: SocketAddr, config: ServeConfig) -> Result<()>
    where
        E: Send + 'static,
    {
        let listener = std::net::TcpListener::bind(addr)
            .with_context(|| format!("Failed to listen on {addr}"))?;
        self.serve_inner(listener, config, shutdown_signal())
    }

    /// 使用既有的 `std::net::TcpListener` 啟動 `axum` 伺服器，支援優雅關閉訊號。
    ///
    /// 推論與資料庫操作會移交至獨立 OS worker thread（不在 Tokio runtime 內執行），
    /// 確保同步 `postgres` 客戶端安全且 `GET /health` 永不被推論阻塞。
    pub fn serve_listener(
        self,
        listener: std::net::TcpListener,
        config: ServeConfig,
        shutdown: oneshot::Receiver<()>,
    ) -> Result<()>
    where
        E: Send + 'static,
    {
        self.serve_inner(listener, config, async move {
            let _ = shutdown.await;
        })
    }

    fn serve_inner<F>(
        mut self,
        listener: std::net::TcpListener,
        config: ServeConfig,
        shutdown: F,
    ) -> Result<()>
    where
        E: Send + 'static,
        F: Future<Output = ()> + Send + 'static,
    {
        listener
            .set_nonblocking(true)
            .context("Failed to set TCP listener non-blocking")?;

        let mode = self.backend.mode_name();
        let token_hash = self.token_hash;
        let allowed_hosts = self.allowed_hosts.clone();
        let queue_depth = config.max_queue_depth.max(1);
        let max_conns = config.max_connections.max(1);
        let (worker_tx, mut worker_rx) =
            mpsc::channel::<(OwnedApiRequest, oneshot::Sender<ApiResponse>)>(queue_depth);

        // 專用原生 OS 執行緒：同步 postgres 客戶端絕不進入 Tokio runtime。
        let worker = std::thread::Builder::new()
            .name("egm-worker".to_string())
            .spawn(move || {
                while let Some((req, reply)) = worker_rx.blocking_recv() {
                    if reply.is_closed() {
                        continue;
                    }
                    let resp = self.handle(&req.as_ref());
                    let _ = reply.send(resp);
                }
            })
            .context("Failed to spawn inference worker thread")?;

        let state = Arc::new(HttpGuardState {
            mode,
            token_hash,
            allowed_hosts,
            body_read_timeout: config.body_read_timeout,
            request_timeout: config.request_timeout,
            worker_tx,
        });

        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .context("Failed to build Tokio HTTP runtime")?;

        let serve_result = runtime.block_on(async move {
            let listener = tokio::net::TcpListener::from_std(listener)
                .context("Failed to convert TCP listener to Tokio")?;
            let app = Router::new().fallback(handle_http).with_state(state);
            let conn_sem = Arc::new(Semaphore::new(max_conns));
            let (conn_shutdown_tx, conn_shutdown_rx) = watch::channel(false);
            tokio::pin!(shutdown);

            loop {
                tokio::select! {
                    _ = &mut shutdown => break,
                    accepted = listener.accept() => {
                        let (stream, _peer) = match accepted {
                            Ok(pair) => pair,
                            Err(e) => {
                                eprintln!("[api] accept failed: {e}");
                                continue;
                            }
                        };
                        let permit = match conn_sem.clone().try_acquire_owned() {
                            Ok(p) => p,
                            Err(_) => {
                                eprintln!("[api] connection rejected: max_connections ({max_conns}) reached");
                                drop(stream);
                                continue;
                            }
                        };
                        let svc = TowerToHyperService::new(app.clone());
                        let header_timeout = config.header_read_timeout;
                        let mut shutdown_rx = conn_shutdown_rx.clone();
                        tokio::spawn(async move {
                            let _permit = permit;
                            let io = TokioIo::new(stream);
                            let mut builder = http1::Builder::new();
                            builder
                                .timer(TokioTimer::new())
                                .header_read_timeout(header_timeout);
                            let conn = builder.serve_connection(io, svc);
                            tokio::pin!(conn);
                            let result = tokio::select! {
                                res = conn.as_mut() => res,
                                _ = async {
                                    loop {
                                        if *shutdown_rx.borrow_and_update() {
                                            break;
                                        }
                                        if shutdown_rx.changed().await.is_err() {
                                            break;
                                        }
                                    }
                                } => {
                                    conn.as_mut().graceful_shutdown();
                                    conn.await
                                }
                            };
                            if let Err(e) = result {
                                let msg = e.to_string();
                                if !msg.contains("connection closed before message completed") {
                                    eprintln!("[api] connection error: {msg}");
                                }
                            }
                        });
                    }
                }
            }

            // Stop accepting new sockets, signal hyper to close idle keep-alive connections,
            // and wait up to `shutdown_grace_period` for in-flight requests to drain.
            drop(listener);
            drop(app);
            let _ = conn_shutdown_tx.send(true);
            if tokio::time::timeout(
                config.shutdown_grace_period,
                conn_sem.acquire_many(max_conns as u32),
            )
            .await
            .is_err()
            {
                eprintln!(
                    "[api] shutdown grace period ({:?}) elapsed with connections still active",
                    config.shutdown_grace_period
                );
            }
            Ok::<(), anyhow::Error>(())
        });

        runtime.shutdown_timeout(Duration::from_secs(1));
        let _ = worker.join();
        serve_result
    }
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = match signal(SignalKind::terminate()) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[api] failed to install SIGTERM handler: {e}");
                let _ = tokio::signal::ctrl_c().await;
                return;
            }
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = sigterm.recv() => {}
        }
        eprintln!("[api] shutdown signal received, draining in-flight requests...");
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        eprintln!("[api] shutdown signal received, draining in-flight requests...");
    }
}

async fn handle_http(State(state): State<Arc<HttpGuardState>>, req: Request) -> Response {
    let started = Instant::now();
    let method = req.method().as_str().to_string();
    let uri_path = req.uri().path().to_string();
    let full_path = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| uri_path.clone());

    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let authorization = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let content_length = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);

    // 1. /health 永遠在 async 層直接回應：豁免 Host（支援 kubelet Pod IP 探針）且不被推論阻塞；
    //    若 worker 執行緒已退出（例如 panic），回傳 503 讓 K8s 探針重啟 Pod。
    let resp = if method == "GET" && uri_path == "/health" {
        if state.worker_tx.is_closed() {
            ApiResponse::error(503, "worker_unavailable", "Inference worker stopped")
        } else {
            health_response(state.mode)
        }
    } else if !state.host_allowed(host.as_deref()) {
        // 2. Host 白名單（讀取 body 之前）
        forbidden_host_response()
    } else {
        // 3. 路由與方法檢查（讀取 body 之前）
        match match_route(&method, &uri_path) {
            RouteMatch::Health => health_response(state.mode),
            RouteMatch::MethodNotAllowed => method_not_allowed_response(&method, &uri_path),
            RouteMatch::NotFound => not_found_response(&uri_path),
            RouteMatch::Valid(_) => {
                // 4. Bearer token 驗證（讀取 body 之前）
                if !state.authorized(authorization.as_deref()) {
                    unauthorized_response()
                } else {
                    dispatch_authorized(
                        &state,
                        &method,
                        &full_path,
                        host,
                        authorization,
                        content_type,
                        content_length,
                        req,
                    )
                    .await
                }
            }
        }
    };

    let status = resp.status;
    eprintln!(
        "[api] {method} {uri_path} -> {status} ({:.0?})",
        started.elapsed()
    );
    into_axum_response(resp)
}

#[allow(clippy::too_many_arguments)]
async fn dispatch_authorized(
    state: &Arc<HttpGuardState>,
    method: &str,
    full_path: &str,
    host: Option<String>,
    authorization: Option<String>,
    content_type: Option<String>,
    content_length: Option<String>,
    req: Request,
) -> ApiResponse {
    // 5. 先檢查宣告的 Content-Length，超大請求立刻回 413，絕不配置或讀取 body。
    if let Some(raw_len) = content_length.as_deref() {
        match raw_len.trim().parse::<usize>() {
            Ok(len) if len <= MAX_BODY_BYTES => {}
            _ => {
                return ApiResponse::error(
                    413,
                    "payload_too_large",
                    format!("Body exceeds {MAX_BODY_BYTES} bytes"),
                );
            }
        }
    }

    // 6. 僅對 POST 讀取 body，並套用嚴格逾時與上限。
    let body = if method == "POST" {
        match tokio::time::timeout(
            state.body_read_timeout,
            to_bytes(req.into_body(), MAX_BODY_BYTES),
        )
        .await
        {
            Err(_) => {
                return ApiResponse::error(
                    408,
                    "request_timeout",
                    "Timed out reading request body",
                );
            }
            Ok(Ok(bytes)) => bytes.to_vec(),
            Ok(Err(e)) => {
                let msg = e.to_string();
                if msg.to_ascii_lowercase().contains("length limit exceeded") {
                    return ApiResponse::error(
                        413,
                        "payload_too_large",
                        format!("Body exceeds {MAX_BODY_BYTES} bytes"),
                    );
                }
                return ApiResponse::error(
                    400,
                    "bad_request",
                    format!("Failed to read body: {msg}"),
                );
            }
        }
    } else {
        Vec::new()
    };

    // 7. 派送至獨立 OS worker thread（有界佇列背壓）。
    let (reply_tx, reply_rx) = oneshot::channel();
    let owned = OwnedApiRequest {
        method: method.to_string(),
        path: full_path.to_string(),
        host,
        authorization,
        content_type,
        body,
    };
    if let Err(err) = state.worker_tx.try_send((owned, reply_tx)) {
        return match err {
            mpsc::error::TrySendError::Full(_) => {
                ApiResponse::error(503, "service_unavailable", "Worker queue is full")
            }
            mpsc::error::TrySendError::Closed(_) => {
                ApiResponse::error(500, "worker_unavailable", "Inference worker stopped")
            }
        };
    }

    // 8. 等待 worker 回應並套用請求總逾時。
    match tokio::time::timeout(state.request_timeout, reply_rx).await {
        Err(_) => ApiResponse::error(504, "gateway_timeout", "Request timed out"),
        Ok(Ok(resp)) => resp,
        Ok(Err(_)) => ApiResponse::error(500, "worker_unavailable", "Inference worker closed"),
    }
}

fn into_axum_response(resp: ApiResponse) -> Response {
    let status = StatusCode::from_u16(resp.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut http = Response::builder()
        .status(status)
        .header(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json; charset=utf-8"),
        )
        .header(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if status == StatusCode::UNAUTHORIZED {
        http = http.header(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    }
    http.body(axum::body::Body::from(resp.body.to_string()))
        .expect("static HTTP response is valid")
}

fn health_response(mode: &str) -> ApiResponse {
    ApiResponse::ok(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "mode": mode,
    }))
}

fn forbidden_host_response() -> ApiResponse {
    ApiResponse::error(
        403,
        "forbidden_host",
        "Host header must be localhost, 127.0.0.1, [::1] or an allowed host",
    )
}

fn unauthorized_response() -> ApiResponse {
    ApiResponse::error(401, "unauthorized", "Missing or invalid bearer token")
}

fn method_not_allowed_response(method: &str, path: &str) -> ApiResponse {
    ApiResponse::error(
        405,
        "method_not_allowed",
        format!("{method} not allowed on {path}"),
    )
}

fn not_found_response(path: &str) -> ApiResponse {
    ApiResponse::error(404, "not_found", format!("No route for {path}"))
}

enum ApiRoute {
    Embed,
    Tool(&'static str),
}

enum RouteMatch {
    Health,
    Valid(ApiRoute),
    MethodNotAllowed,
    NotFound,
}

fn match_route(method: &str, path: &str) -> RouteMatch {
    match (method, path) {
        ("GET", "/health") => RouteMatch::Health,
        ("POST", "/v1/embed") => RouteMatch::Valid(ApiRoute::Embed),
        ("GET", "/v1/stats") => RouteMatch::Valid(ApiRoute::Tool("index_stats")),
        ("POST", "/v1/search") => RouteMatch::Valid(ApiRoute::Tool("search_notes")),
        ("POST", "/v1/search/file") => RouteMatch::Valid(ApiRoute::Tool("search_by_file")),
        ("POST", "/v1/index") => RouteMatch::Valid(ApiRoute::Tool("index_folder")),
        (
            _,
            "/health" | "/v1/embed" | "/v1/stats" | "/v1/search" | "/v1/search/file" | "/v1/index",
        ) => RouteMatch::MethodNotAllowed,
        _ => RouteMatch::NotFound,
    }
}

fn host_allowed_in(allowed_hosts: &[String], host: Option<&str>) -> bool {
    let Some(name) = host.and_then(host_name) else {
        return false;
    };
    is_loopback_name(name) || allowed_hosts.iter().any(|h| h.eq_ignore_ascii_case(name))
}

fn authorized_with_hash(token_hash: &blake3::Hash, header: Option<&str>) -> bool {
    let Some(token) = header.and_then(|h| {
        let (scheme, value) = h.trim().split_once(' ')?;
        scheme
            .eq_ignore_ascii_case("bearer")
            .then_some(value.trim())
    }) else {
        return false;
    };
    // blake3::Hash::eq 內部採 constant-time 比對。
    blake3::hash(token.as_bytes()) == *token_hash
}

/// POST body 必須為 JSON 物件（若完全空白則視為 `{}`，供如 `/v1/index` 省略參數使用）。
fn parse_json_body(req: &ApiRequest) -> Result<Value, ApiResponse> {
    if req.body.iter().all(u8::is_ascii_whitespace) {
        return Ok(json!({}));
    }
    let is_json = req
        .content_type
        .and_then(|ct| ct.split(';').next())
        .is_some_and(|ct| ct.trim().eq_ignore_ascii_case("application/json"));
    if !is_json {
        return Err(ApiResponse::error(
            415,
            "unsupported_media_type",
            "Content-Type must be application/json",
        ));
    }
    match serde_json::from_slice::<Value>(req.body) {
        Ok(v @ Value::Object(_)) => Ok(v),
        Ok(_) => Err(ApiResponse::error(
            400,
            "invalid_json",
            "Body must be a JSON object",
        )),
        Err(e) => Err(ApiResponse::error(
            400,
            "invalid_json",
            format!("Invalid JSON: {e}"),
        )),
    }
}

/// 從 `Host` header 拆出純主機名稱（支援 `name`、`name:port`、`[v6]`、`[v6]:port`），格式錯誤回 `None`。
pub fn host_name(host: &str) -> Option<&str> {
    let host = host.trim();
    if let Some(rest) = host.strip_prefix('[') {
        let (inner, tail) = rest.split_once(']')?;
        return (tail.is_empty() || tail.starts_with(':')).then_some(inner);
    }
    match host.rsplit_once(':') {
        Some((name, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => {
            Some(name)
        }
        Some(_) => None,
        None => (!host.is_empty()).then_some(host),
    }
}

fn is_loopback_name(name: &str) -> bool {
    name.eq_ignore_ascii_case("localhost") || name == "127.0.0.1" || name == "::1"
}

/// 判斷名稱是否屬於本機 loopback（`localhost`、`127.0.0.1`、`[::1]`）。
pub fn host_is_loopback(host: &str) -> bool {
    host_name(host).is_some_and(is_loopback_name)
}

/// 解析監聽 `SocketAddr`；除非 `allow_non_loopback` 為 true，否則拒絕非 loopback IP。
pub fn parse_listen_addr(listen: &str, allow_non_loopback: bool) -> Result<SocketAddr> {
    let addr: SocketAddr = listen.parse().with_context(|| {
        format!("Invalid listen address {listen:?}; expected e.g. {DEFAULT_LISTEN}")
    })?;
    if !addr.ip().is_loopback() && !allow_non_loopback {
        return Err(anyhow!(
            "Refusing to listen on {addr}: the REST API is loopback-only (use 127.0.0.1 or [::1]), \
             or pass --allow-non-loopback (e.g. inside a container)"
        ));
    }
    Ok(addr)
}

/// 解析並強制要求必須是 loopback IP 的輔助函式。
pub fn parse_loopback_addr(listen: &str) -> Result<SocketAddr> {
    parse_listen_addr(listen, false)
}

/// 使用跨平台作業系統 CSPRNG（`getrandom`）產生 256-bit、64 字元 hex token。
pub fn generate_token() -> Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|e| anyhow!("Failed to generate random token: {e}"))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
