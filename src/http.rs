//! 本機 REST API（基於同步 `tiny_http`），提供兩套運作模式：
//! - **Full 模式**（預設）：同時暴露筆記 RAG 工具與 `POST /v1/embed`。
//! - **EmbedOnly 無狀態模式**（`--embed-only`）：僅開放 `GET /health` 與 `POST /v1/embed`，
//!   不開啟任何向量資料庫，專供 `nstudion-sre-agent` 等外部服務呼叫。
//!
//! ## 四層安全防護設計（即使只聽本機也防止瀏覽器惡意請求）
//! 1. **Loopback 預設綁定**：[`parse_listen_addr`] 預設只允許 `127.0.0.1` / `[::1]`，
//!    除非明確設定 `--allow-non-loopback`（例如跑在容器內）。
//! 2. **Host Header 白名單**：[`ApiServer::host_allowed`] 檢查 `Host` 必須是 loopback
//!    或 `--allowed-host`（例如 K8s service 名稱），擋掉 DNS rebinding 攻擊。
//! 3. **Constant-time Bearer Token**：`/v1/*` 端點一律檢查 `Authorization: Bearer <token>`，
//!    並先用 `blake3::hash` 雜湊後比對，避免計時側通道（timing side-channel）。
//! 4. **無 CORS + 1 MB Body 上限**：不回傳任何 CORS header，且讀取超過 1 MB 即回 `413`。
//!
//! ## 端點一覽
//! | Method | Path              | Body                                 | 對應功能         |
//! |--------|-------------------|--------------------------------------|------------------|
//! | GET    | `/health`         | –（不需 token，回傳目前 `mode`）     | 健康檢查         |
//! | GET    | `/v1/stats`       | –                                    | `index_stats`    |
//! | POST   | `/v1/embed`       | `{text, task?, title?, dimension?}`  | 純文字向量化     |
//! | POST   | `/v1/search`      | `{query, top_k?, mode?}`             | `search_notes`   |
//! | POST   | `/v1/search/file` | `{path, top_k?}`                     | `search_by_file` |
//! | POST   | `/v1/index`       | `{path?}`                            | `index_folder`   |
//!
//! 錯誤回應統一為 `{"error": {"code": "...", "message": "..."}}`（400/401/403/404/405/413/415/500）。

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::io::Read;
use std::net::SocketAddr;
use std::time::Instant;

use crate::mcp::{Embedder, McpServer, ToolError};
use crate::model::{BASE_EMBEDDING_DIM, MODEL_ID};
use crate::task::TaskType;

/// 預設監聽位址（僅限本機 loopback）。
pub const DEFAULT_LISTEN: &str = "127.0.0.1:8787";
/// 單筆 HTTP 請求 body 最大上限（1 MiB），防止大量 payload 耗盡記憶體。
pub const MAX_BODY_BYTES: usize = 1024 * 1024;

/// 抽離自 `tiny_http` 的純資料請求結構，讓路由、認證與參數驗證不需啟動 TCP server 即可單元測試。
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
        Self { status, body: json!({ "error": { "code": code, "message": message.into() } }) }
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

/// 包裝 [`McpServer`] 工具組或純無狀態 [`Embedder`] 的 REST API 伺服器。
pub struct ApiServer<E: Embedder> {
    backend: ApiBackend<E>,
    /// 以 BLAKE3 儲存 token 雜湊值，比對時天然為固定時間（constant-time）。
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
        Ok(Self { backend, token_hash: blake3::hash(token.as_bytes()), allowed_hosts: Vec::new() })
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
        let Some(name) = host.and_then(host_name) else {
            return false;
        };
        is_loopback_name(name) || self.allowed_hosts.iter().any(|h| h.eq_ignore_ascii_case(name))
    }

    /// 純函式請求處理器，依序執行五關檢查：
    /// `Host 白名單 (403)` → `路由/方法比對 (404/405 或 /health 200)` → `Bearer Auth (401)` →
    /// `JSON Body 解析 (400/415)` → `派送至 /v1/embed 或對應工具`。
    pub fn handle(&mut self, req: &ApiRequest) -> ApiResponse {
        if !self.host_allowed(req.host) {
            return ApiResponse::error(403, "forbidden_host", "Host header must be localhost, 127.0.0.1, [::1] or an allowed host");
        }
        let path = req.path.split('?').next().unwrap_or("");

        let route = match (req.method, path) {
            ("GET", "/health") => {
                return ApiResponse::ok(json!({
                    "status": "ok",
                    "version": env!("CARGO_PKG_VERSION"),
                    "mode": self.backend.mode_name(),
                }));
            }
            ("POST", "/v1/embed") => ApiRoute::Embed,
            ("GET", "/v1/stats") => ApiRoute::Tool("index_stats"),
            ("POST", "/v1/search") => ApiRoute::Tool("search_notes"),
            ("POST", "/v1/search/file") => ApiRoute::Tool("search_by_file"),
            ("POST", "/v1/index") => ApiRoute::Tool("index_folder"),
            (_, "/health" | "/v1/embed" | "/v1/stats" | "/v1/search" | "/v1/search/file" | "/v1/index") => {
                return ApiResponse::error(405, "method_not_allowed", format!("{} not allowed on {path}", req.method));
            }
            _ => return ApiResponse::error(404, "not_found", format!("No route for {path}")),
        };

        if !self.authorized(req.authorization) {
            return ApiResponse::error(401, "unauthorized", "Missing or invalid bearer token");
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
                    Ok(result) => ApiResponse::ok(result.get("structuredContent").cloned().unwrap_or(Value::Null)),
                    Err(ToolError::InvalidParams(m)) => ApiResponse::error(400, "invalid_params", m),
                    Err(ToolError::NotFound(m)) => ApiResponse::error(404, "not_enabled", m),
                    Err(ToolError::Failed(m)) => ApiResponse::error(500, "tool_failed", m),
                },
                ApiBackend::EmbedOnly(_) => ApiResponse::error(
                    404,
                    "not_enabled",
                    format!("{path} is disabled in embed-only mode; only /health and /v1/embed are active"),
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
        let Some(text) = args.get("text").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) else {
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
            Some(_) => return ApiResponse::error(400, "invalid_params", "title must be a string or null"),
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

        match self.backend.embedder_mut().embed_text(text, task, title, dimension) {
            Ok(embedding) => {
                let dim = embedding.len();
                ApiResponse::ok(json!({
                    "embedding": embedding,
                    "dimension": dim,
                    "model": MODEL_ID,
                }))
            }
            Err(e) => ApiResponse::error(500, "embed_failed", format!("{e:#}")),
        }
    }

    /// 驗證 `Authorization: Bearer <token>`（scheme 不分大小寫，雜湊後做固定時間比對）。
    fn authorized(&self, header: Option<&str>) -> bool {
        let Some(token) = header.and_then(|h| {
            let (scheme, value) = h.trim().split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then_some(value.trim())
        }) else {
            return false;
        };
        // blake3::Hash::eq 內部採 constant-time 比對。
        blake3::hash(token.as_bytes()) == self.token_hash
    }

    /// 阻塞迴圈：從 `tiny_http::Server` 依序逐筆處理請求（因 ONNX Session 為 `&mut self` 循序執行）。
    pub fn serve(&mut self, server: &tiny_http::Server) -> Result<()> {
        for mut request in server.incoming_requests() {
            let started = Instant::now();
            let header = |name: &str| {
                request
                    .headers()
                    .iter()
                    .find(|h| h.field.as_str().as_str().eq_ignore_ascii_case(name))
                    .map(|h| h.value.as_str().to_string())
            };
            let host = header("Host");
            let authorization = header("Authorization");
            let content_type = header("Content-Type");
            let method = request.method().as_str().to_string();
            let path = request.url().to_string();

            let mut body = Vec::new();
            let read = request
                .as_reader()
                .take(MAX_BODY_BYTES as u64 + 1)
                .read_to_end(&mut body);
            let response = match read {
                Err(e) => ApiResponse::error(400, "bad_request", format!("Failed to read body: {e}")),
                Ok(_) if body.len() > MAX_BODY_BYTES => {
                    ApiResponse::error(413, "payload_too_large", format!("Body exceeds {MAX_BODY_BYTES} bytes"))
                }
                Ok(_) => self.handle(&ApiRequest {
                    method: &method,
                    path: &path,
                    host: host.as_deref(),
                    authorization: authorization.as_deref(),
                    content_type: content_type.as_deref(),
                    body: &body,
                }),
            };

            let status = response.status;
            let mut http = tiny_http::Response::from_string(response.body.to_string())
                .with_status_code(status)
                .with_header(header_line("Content-Type", "application/json; charset=utf-8"))
                .with_header(header_line("Cache-Control", "no-store"));
            if status == 401 {
                http = http.with_header(header_line("WWW-Authenticate", "Bearer"));
            }
            if let Err(e) = request.respond(http) {
                eprintln!("[api] failed to send response: {e}");
            }
            eprintln!("[api] {method} {path} -> {status} ({:.0?})", started.elapsed());
        }
        Ok(())
    }
}

fn header_line(name: &str, value: &str) -> tiny_http::Header {
    tiny_http::Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("static header is valid")
}

enum ApiRoute {
    Embed,
    Tool(&'static str),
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
        return Err(ApiResponse::error(415, "unsupported_media_type", "Content-Type must be application/json"));
    }
    match serde_json::from_slice::<Value>(req.body) {
        Ok(v @ Value::Object(_)) => Ok(v),
        Ok(_) => Err(ApiResponse::error(400, "invalid_json", "Body must be a JSON object")),
        Err(e) => Err(ApiResponse::error(400, "invalid_json", format!("Invalid JSON: {e}"))),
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
        Some((name, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => Some(name),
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
    let addr: SocketAddr = listen
        .parse()
        .with_context(|| format!("Invalid listen address {listen:?}; expected e.g. {DEFAULT_LISTEN}"))?;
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

/// 從作業系統 `/dev/urandom` 讀取 256-bit 隨機位元組並轉成 64 字元 hex token。
pub fn generate_token() -> Result<String> {
    let mut bytes = [0u8; 32];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .context("Failed to read random bytes from /dev/urandom")?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
