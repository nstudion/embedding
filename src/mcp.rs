//! MCP (Model Context Protocol) stdio 伺服器，以及跨模組共用的 `Embedder` 抽象層。
//!
//! ## 為什麼是同步實作（不用 tokio）？
//! 本專案底層使用的同步 `postgres` crate 若在 async runtime 內執行會 panic，
//! 且 ONNX Runtime `Session::run` 本身需要 `&mut self` 循序推論，因此採純同步
//! 「一行一 JSON-RPC 2.0」設計；`stdout` 只寫協定訊息，所有日誌一律寫到 `stderr`。
//!
//! ## 模組構成
//! - `Embedder` / `ModelEmbedder`：可注入 Fake 測試的推論抽象層（支援 `new_text_only`、`warmup`、`embed_text`）。
//! - `McpServer`：提供 `search_notes`、`index_stats`、`search_by_file`、`index_folder`（後兩者受 `--allow-dir` 沙盒保護）。

use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use crate::audio::is_audio_path;
use crate::indexer::{
    EmbedError, EmbedOptions, Embedded, IMAGE_EXTENSIONS, IndexStore, SourceFile, embed_source,
    scan_dir_checked, sync_sources_checked,
};
use crate::model::{DEFAULT_MAX_LENGTH, EmbeddingGemma, ModelOptions};
use crate::search::{HybridHit, SearchMode, hybrid_search, keyword_terms};
use crate::store::Store;
use crate::task::TaskType;

/// 本 server 支援的 MCP 協定版本清單（由新到舊）。
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] =
    &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
pub const SERVER_NAME: &str = "embedding-gemma-2";
pub const MAX_TOP_K: usize = 50;
pub const DEFAULT_TOP_K: usize = 5;

// JSON-RPC 2.0 標準錯誤碼。
const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;

/// 向量推論抽象介面（同時被 [`McpServer`] 與 [`crate::http::ApiServer`] 共用）。
///
/// 實際環境由 [`ModelEmbedder`] 實作；測試則可注入輕量 Fake（不需載入 166 MB 模型檔）。
pub trait Embedder {
    /// 以 `SearchQuery` 前綴將查詢字串向量化並截斷至 `dimension`。
    fn embed_query(&mut self, text: &str, dimension: usize) -> Result<Vec<f32>>;
    /// 依指定任務前綴（若為 `TaskType::Document` 可選填 `title`）將文字向量化。
    fn embed_text(
        &mut self,
        text: &str,
        task: TaskType,
        title: Option<&str>,
        dimension: usize,
    ) -> Result<Vec<f32>> {
        let _ = (task, title);
        self.embed_query(text, dimension)
    }
    /// 將圖片或音訊檔案編碼為查詢向量。
    fn embed_file(&mut self, path: &Path, dimension: usize) -> Result<Vec<f32>>;
    /// 將索引掃描到的單一來源檔案切塊並向量化。
    fn embed_source(
        &mut self,
        file: &SourceFile,
        opts: EmbedOptions,
    ) -> Result<Embedded, EmbedError>;
}

/// 由 [`EmbeddingGemma`] 實作的預設推論器，支援延遲載入（lazy load）與啟動預熱（[`Self::warmup`]）。
///
/// - `api`（非 `--embed-only`）與 `serve` 模式採延遲載入，純關鍵字搜尋時不會花時間載模型。
/// - `api --embed-only` 則會在啟動時呼叫 `warmup()`，確保模型有誤立即失敗（fail fast）。
pub struct ModelEmbedder {
    model_dir: PathBuf,
    text_only: bool,
    intra_threads: Option<usize>,
    max_embed_tokens: Option<usize>,
    model: Option<EmbeddingGemma>,
}

impl ModelEmbedder {
    /// 建立完整多模態推論器（首次推論時才載入模型）。
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            text_only: false,
            intra_threads: None,
            max_embed_tokens: None,
            model: None,
        }
    }

    /// 建立純文字推論器：只載入文字骨幹，跳過視覺與音訊編碼器。
    pub fn new_text_only(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            text_only: true,
            intra_threads: None,
            max_embed_tokens: None,
            model: None,
        }
    }

    /// 設定 ONNX Runtime intra-op 執行緒數（需在模型載入前呼叫）。
    pub fn with_intra_threads(mut self, intra_threads: Option<usize>) -> Self {
        self.intra_threads = intra_threads;
        self
    }

    /// 設定 `embed_text` 的最大輸入 token 數上限（超出會回傳 `TokenLimitExceeded`）。
    pub fn with_max_embed_tokens(mut self, max_embed_tokens: Option<usize>) -> Self {
        self.max_embed_tokens = max_embed_tokens;
        self
    }

    /// 於啟動時強制預先載入模型，避免模型缺失或損毀時 `/health` 假陽性通過。
    pub fn warmup(&mut self) -> Result<()> {
        self.model().map(|_| ())
    }

    fn model(&mut self) -> Result<&mut EmbeddingGemma> {
        if self.model.is_none() {
            eprintln!(
                "[mcp] loading {}model from {}",
                if self.text_only { "text-only " } else { "" },
                self.model_dir.display()
            );
            let opts = ModelOptions {
                max_length: DEFAULT_MAX_LENGTH,
                intra_threads: self.intra_threads,
            };
            let loaded = if self.text_only {
                EmbeddingGemma::new_text_only_with_options(&self.model_dir, opts)?
            } else {
                EmbeddingGemma::new_with_options(&self.model_dir, opts)?
            };
            self.model = Some(loaded);
        }
        Ok(self.model.as_mut().expect("model just loaded"))
    }
}

impl Embedder for ModelEmbedder {
    fn embed_query(&mut self, text: &str, dimension: usize) -> Result<Vec<f32>> {
        self.model()?
            .encode(text, TaskType::SearchQuery, Some(dimension))
    }

    fn embed_text(
        &mut self,
        text: &str,
        task: TaskType,
        title: Option<&str>,
        dimension: usize,
    ) -> Result<Vec<f32>> {
        let max_tokens = self.max_embed_tokens;
        let model = self.model()?;
        model.encode_text_with_limit(text, task, title, Some(dimension), max_tokens)
    }

    fn embed_file(&mut self, path: &Path, dimension: usize) -> Result<Vec<f32>> {
        let model = self.model()?;
        if is_audio_path(path) {
            model.encode_audio(path, None, Some(dimension))
        } else {
            model.encode_image(path, None, Some(dimension))
        }
    }

    fn embed_source(
        &mut self,
        file: &SourceFile,
        opts: EmbedOptions,
    ) -> Result<Embedded, EmbedError> {
        let model = self.model().map_err(EmbedError::Fatal)?;
        Ok(embed_source(model, file, opts)?)
    }
}

/// MCP 與工具執行設定（含檔案沙盒允許目錄清單）。
pub struct McpConfig {
    /// 經 `canonicalize()` 解析後的允許目錄；只有這些目錄內的檔案能被 `index_folder` / `search_by_file` 讀取。
    pub allowed_dirs: Vec<PathBuf>,
    pub embed_options: EmbedOptions,
    /// `index_folder` 會跳過大於此上限的文字檔（圖片與音訊不受此限）。
    pub max_text_bytes: u64,
}

impl McpConfig {
    /// 將每個傳入路徑轉為真實規範路徑（解析符號連結並確認皆為存在目錄）。
    pub fn new(dirs: &[PathBuf], embed_options: EmbedOptions, max_text_bytes: u64) -> Result<Self> {
        let allowed_dirs = dirs
            .iter()
            .map(|d| {
                let c = d
                    .canonicalize()
                    .with_context(|| format!("--allow-dir {} does not exist", d.display()))?;
                if !c.is_dir() {
                    return Err(anyhow!("--allow-dir {} is not a directory", d.display()));
                }
                Ok(c)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            allowed_dirs,
            embed_options,
            max_text_bytes,
        })
    }
}

/// 工具執行錯誤分類（同一錯誤型別在 MCP 與 HTTP 會對應成不同層級的錯誤）：
/// - MCP：`InvalidParams` / `NotFound` 轉為 JSON-RPC protocol error；`Failed` 轉為 `isError: true` 回傳給模型自省修正。
/// - HTTP：分別對應 HTTP `400`、`404`、`500`。
#[derive(Debug)]
pub enum ToolError {
    /// 參數缺漏／格式錯誤，或檔案路徑越出 `--allow-dir` 沙盒範圍。
    InvalidParams(String),
    /// 查無該工具，或未設定 `--allow-dir` 卻呼叫檔案工具。
    NotFound(String),
    /// 執行期間失敗（例如模型載入失敗、資料庫錯誤）。
    Failed(String),
}

impl From<anyhow::Error> for ToolError {
    fn from(e: anyhow::Error) -> Self {
        ToolError::Failed(format!("{e:#}"))
    }
}

/// MCP 伺服器核心狀態機，同時充當 HTTP server Full 模式的底層工具排程器。
pub struct McpServer<E: Embedder> {
    store: Store,
    embedder: E,
    config: McpConfig,
}

impl<E: Embedder> McpServer<E> {
    pub fn new(store: Store, embedder: E, config: McpConfig) -> Self {
        Self {
            store,
            embedder,
            config,
        }
    }

    pub fn embedder(&self) -> &E {
        &self.embedder
    }

    pub fn embedder_mut(&mut self) -> &mut E {
        &mut self.embedder
    }

    /// 持續讀取 `input`（stdin）每一行 JSON-RPC 請求並將回應寫入 `output`（stdout），直到 EOF。
    pub fn run<R: BufRead, W: Write>(&mut self, input: R, mut output: W) -> Result<()> {
        for line in input.lines() {
            let line = line.context("Failed to read from stdin")?;
            if line.trim().is_empty() {
                continue;
            }
            if let Some(response) = self.handle_line(&line) {
                writeln!(output, "{}", serde_json::to_string(&response)?)?;
                output.flush()?;
            }
        }
        Ok(())
    }

    /// 解析並處理單行 JSON（支援單筆物件與 JSON-RPC batch 陣列）。
    pub fn handle_line(&mut self, line: &str) -> Option<Value> {
        match serde_json::from_str::<Value>(line) {
            Ok(Value::Array(batch)) => {
                let responses: Vec<Value> = batch
                    .iter()
                    .filter_map(|m| self.handle_message(m))
                    .collect();
                (!responses.is_empty()).then_some(Value::Array(responses))
            }
            Ok(msg) => self.handle_message(&msg),
            Err(e) => Some(error_response(
                Value::Null,
                PARSE_ERROR,
                &format!("Parse error: {e}"),
            )),
        }
    }

    /// 分派單筆 JSON-RPC 訊息；無 `id` 的 notification 或單純回應不產生回覆（回傳 `None`）。
    pub fn handle_message(&mut self, msg: &Value) -> Option<Value> {
        let id = msg.get("id").cloned();
        let Some(method) = msg.get("method").and_then(Value::as_str) else {
            // A response from the client (we never send requests) or garbage.
            return id
                .filter(|_| msg.get("result").is_none() && msg.get("error").is_none())
                .map(|id| error_response(id, INVALID_REQUEST, "Missing method"));
        };
        let id = id?; // notification: e.g. notifications/initialized, notifications/cancelled
        let params = msg.get("params").cloned().unwrap_or(Value::Null);

        let result = match method {
            "initialize" => Ok(self.initialize(&params)),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": self.tool_definitions() })),
            "tools/call" => self.call_tool(&params),
            _ => Err((METHOD_NOT_FOUND, format!("Method not found: {method}"))),
        };
        Some(match result {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err((code, message)) => error_response(id, code, &message),
        })
    }

    fn initialize(&self, params: &Value) -> Value {
        let requested = params.get("protocolVersion").and_then(Value::as_str);
        let version = requested
            .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v))
            .unwrap_or(SUPPORTED_PROTOCOL_VERSIONS[0]);
        let mut instructions = String::from(
            "Personal multimodal note index (text, images, audio in one embedding space). \
             Use search_notes for any question about the user's notes; it combines semantic \
             and exact-keyword matching, so names and codes work too. Results carry file paths \
             and, for audio, time ranges.",
        );
        if !self.config.allowed_dirs.is_empty() {
            instructions.push_str(
                " search_by_file finds notes related to an image or recording; index_folder \
                 refreshes the index after files change.",
            );
        }
        json!({
            "protocolVersion": version,
            "capabilities": { "tools": { "listChanged": false } },
            "serverInfo": { "name": SERVER_NAME, "version": env!("CARGO_PKG_VERSION") },
            "instructions": instructions,
        })
    }

    pub fn tool_definitions(&self) -> Vec<Value> {
        let mut tools = vec![
            json!({
                "name": "search_notes",
                "title": "Search notes",
                "description": "Search the user's notes (text, images, audio) with a natural-language \
                    or keyword query. Default 'hybrid' mode fuses semantic similarity with exact \
                    keyword matching (works for Chinese and English, names, project codes). \
                    Images and audio are matched semantically, so a text query can find a photo or \
                    a voice memo segment. Returns the best matches with file path, content, and scores.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "What to look for." },
                        "top_k": { "type": "integer", "minimum": 1, "maximum": MAX_TOP_K, "default": DEFAULT_TOP_K,
                                   "description": "Number of results." },
                        "mode": { "type": "string", "enum": ["hybrid", "vector", "keyword"], "default": "hybrid",
                                  "description": "hybrid (default), vector (meaning only), or keyword (exact terms only)." }
                    },
                    "required": ["query"]
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            }),
            json!({
                "name": "index_stats",
                "title": "Index statistics",
                "description": "Show what the note index holds: backend, embedding dimension, number of \
                    documents and source files, and which folders may be indexed.",
                "inputSchema": { "type": "object", "properties": {} },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            }),
        ];
        if !self.config.allowed_dirs.is_empty() {
            let dirs: Vec<String> = self
                .config
                .allowed_dirs
                .iter()
                .map(|d| d.display().to_string())
                .collect();
            tools.push(json!({
                "name": "search_by_file",
                "title": "Search notes by image or audio",
                "description": format!(
                    "Find notes related to an image or audio file (cross-modal: matches text, \
                     images and recordings). The file must be inside one of: {}.",
                    dirs.join(", ")
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute path to an image (jpg, png, webp, ...) or audio file (wav, mp3, m4a, flac, ogg)." },
                        "top_k": { "type": "integer", "minimum": 1, "maximum": MAX_TOP_K, "default": DEFAULT_TOP_K }
                    },
                    "required": ["path"]
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            }));
            tools.push(json!({
                "name": "index_folder",
                "title": "Index a folder",
                "description": format!(
                    "Incrementally (re)index a folder of notes: new and changed files are embedded, \
                     unchanged files skipped, deleted files removed. Run after notes change. \
                     The folder must be one of, or inside one of: {}. Defaults to the first.",
                    dirs.join(", ")
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Folder to index (absolute path)." }
                    }
                },
                "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false }
            }));
        }
        tools
    }

    /// 依名稱執行工具並回傳 MCP 格式結果（含給模型讀的 `content` 與給程式讀的 `structuredContent`），由 MCP 與 REST API 共用。
    pub fn run_tool(&mut self, name: &str, args: &Value) -> Result<Value, ToolError> {
        let file_tools = !self.config.allowed_dirs.is_empty();
        match name {
            "search_notes" => self.tool_search_notes(args),
            "index_stats" => self.tool_index_stats(),
            "search_by_file" | "index_folder" if !file_tools => Err(ToolError::NotFound(format!(
                "{name} is not enabled: start the server with --allow-dir"
            ))),
            "search_by_file" => self.tool_search_by_file(args),
            "index_folder" => self.tool_index_folder(args),
            _ => Err(ToolError::NotFound(format!("Unknown tool: {name}"))),
        }
    }

    fn call_tool(&mut self, params: &Value) -> Result<Value, (i64, String)> {
        let name = params.get("name").and_then(Value::as_str).ok_or((
            INVALID_PARAMS,
            "tools/call requires a tool name".to_string(),
        ))?;
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));
        match self.run_tool(name, &args) {
            Ok(result) => Ok(result),
            Err(ToolError::InvalidParams(msg) | ToolError::NotFound(msg)) => {
                Err((INVALID_PARAMS, msg))
            }
            Err(ToolError::Failed(msg)) => Ok(json!({
                "content": [{ "type": "text", "text": format!("Error: {msg}") }],
                "isError": true
            })),
        }
    }

    fn tool_search_notes(&mut self, args: &Value) -> Result<Value, ToolError> {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|q| !q.is_empty())
            .ok_or_else(|| ToolError::InvalidParams("'query' must be a non-empty string".into()))?;
        let top_k = parse_top_k(args)?;
        let mode = match args.get("mode").and_then(Value::as_str) {
            None | Some("hybrid") => SearchMode::Hybrid,
            Some("vector") => SearchMode::Vector,
            Some("keyword") => SearchMode::Keyword,
            Some(other) => {
                return Err(ToolError::InvalidParams(format!(
                    "'mode' must be hybrid, vector or keyword, got {other:?}"
                )));
            }
        };

        self.store.refresh()?;
        let terms = keyword_terms(query);
        // Keyword-only search with usable terms needs no embedding.
        let query_vec = if mode == SearchMode::Keyword && !terms.is_empty() {
            None
        } else {
            Some(self.embedder.embed_query(query, self.store.dimension())?)
        };
        let hits = hybrid_search(
            &mut self.store,
            Some(query),
            query_vec.as_deref(),
            top_k,
            mode,
        )?;
        Ok(results_response(
            &format!("Results for \"{query}\""),
            &hits,
            terms.len(),
        ))
    }

    fn tool_search_by_file(&mut self, args: &Value) -> Result<Value, ToolError> {
        let path = self.allowed_path(args, "path")?;
        if !path.is_file() {
            return Err(ToolError::InvalidParams(format!(
                "{} is not a file",
                path.display()
            )));
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !is_audio_path(&path) && !IMAGE_EXTENSIONS.contains(&ext.as_str()) {
            return Err(ToolError::InvalidParams(format!(
                "{} is not a supported image or audio file",
                path.display()
            )));
        }
        let top_k = parse_top_k(args)?;
        self.store.refresh()?;
        let query_vec = self.embedder.embed_file(&path, self.store.dimension())?;
        let hits = hybrid_search(
            &mut self.store,
            None,
            Some(&query_vec),
            top_k,
            SearchMode::Vector,
        )?;
        Ok(results_response(
            &format!("Results for file {}", path.display()),
            &hits,
            0,
        ))
    }

    fn tool_index_folder(&mut self, args: &Value) -> Result<Value, ToolError> {
        let dir = if args.get("path").is_some_and(|p| !p.is_null()) {
            self.allowed_path(args, "path")?
        } else {
            self.config.allowed_dirs[0].clone()
        };
        if !dir.is_dir() {
            return Err(ToolError::InvalidParams(format!(
                "{} is not a directory",
                dir.display()
            )));
        }

        self.store.refresh()?;
        let scan = scan_dir_checked(&dir, self.config.max_text_bytes)?;
        let root = scan.root;
        let opts = self.config.embed_options;
        let embedder = &mut self.embedder;
        let report = sync_sources_checked(
            &mut self.store,
            &root,
            &scan.files,
            &scan.unreadable,
            &scan.skipped,
            |f| embedder.embed_source(f, opts),
            |_, _| {},
        )?;
        self.store.finish()?;
        let total = self.store.len()?;

        let mut text = format!(
            "Indexed {}: {} added, {} updated, {} unchanged, {} removed ({} documents written). \
             The index now holds {total} documents.",
            root.display(),
            report.added,
            report.updated,
            report.unchanged,
            report.removed,
            report.documents_written
        );
        for (path, reason) in &report.skipped {
            text.push_str(&format!("\nSkipped {path}: {reason}"));
        }
        for (path, err) in &report.failed {
            text.push_str(&format!("\nFailed {path}: {err}"));
        }
        let structured = json!({
            "folder": root.display().to_string(),
            "added": report.added,
            "updated": report.updated,
            "unchanged": report.unchanged,
            "removed": report.removed,
            "documents_written": report.documents_written,
            "total_documents": total,
            "skipped": report.skipped.iter().map(|(p, r)| json!({ "path": p, "reason": r })).collect::<Vec<_>>(),
            "failed": report.failed.iter().map(|(p, e)| json!({ "path": p, "error": e })).collect::<Vec<_>>(),
        });
        Ok(
            json!({ "content": [{ "type": "text", "text": text }], "structuredContent": structured }),
        )
    }

    fn tool_index_stats(&mut self) -> Result<Value, ToolError> {
        self.store.refresh()?;
        let documents = self.store.len()?;
        let sources = self.store.source_fingerprints()?.len();
        let dirs: Vec<String> = self
            .config
            .allowed_dirs
            .iter()
            .map(|d| d.display().to_string())
            .collect();
        let structured = json!({
            "store": self.store.describe(),
            "dimension": self.store.dimension(),
            "documents": documents,
            "sources": sources,
            "allowed_dirs": dirs,
        });
        let text = format!(
            "Store: {}\nDimension: {}\nDocuments: {documents} (from {sources} source files)\nIndexable folders: {}",
            self.store.describe(),
            self.store.dimension(),
            if dirs.is_empty() {
                "none (server started without --allow-dir)".to_string()
            } else {
                dirs.join(", ")
            }
        );
        Ok(
            json!({ "content": [{ "type": "text", "text": text }], "structuredContent": structured }),
        )
    }

    /// 從 `args[key]` 讀取路徑並驗證其真實路徑（解析 symlink 與 `..` 後）確實位於 `allowed_dirs` 內，防止目錄穿越攻擊。
    fn allowed_path(&self, args: &Value, key: &str) -> Result<PathBuf, ToolError> {
        let raw = args
            .get(key)
            .and_then(Value::as_str)
            .filter(|p| !p.trim().is_empty())
            .ok_or_else(|| ToolError::InvalidParams(format!("'{key}' must be a non-empty path")))?;
        let path = Path::new(raw)
            .canonicalize()
            .map_err(|e| ToolError::InvalidParams(format!("Cannot access {raw}: {e}")))?;
        if self.config.allowed_dirs.iter().any(|d| path.starts_with(d)) {
            Ok(path)
        } else {
            Err(ToolError::InvalidParams(format!(
                "{} is outside the allowed folders ({})",
                path.display(),
                self.config
                    .allowed_dirs
                    .iter()
                    .map(|d| d.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )))
        }
    }
}

fn parse_top_k(args: &Value) -> Result<usize, ToolError> {
    match args.get("top_k") {
        None | Some(Value::Null) => Ok(DEFAULT_TOP_K),
        Some(v) => v
            .as_u64()
            .filter(|&k| (1..=MAX_TOP_K as u64).contains(&k))
            .map(|k| k as usize)
            .ok_or_else(|| {
                ToolError::InvalidParams(format!(
                    "'top_k' must be an integer from 1 to {MAX_TOP_K}"
                ))
            }),
    }
}

fn error_response(id: Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

/// Tool result for a list of hits: readable text for the model plus structured JSON.
fn results_response(heading: &str, hits: &[HybridHit], num_terms: usize) -> Value {
    let results: Vec<Value> = hits
        .iter()
        .enumerate()
        .map(|(i, h)| hit_json(i + 1, h))
        .collect();
    let mut text = if hits.is_empty() {
        format!("{heading}: no matching notes.")
    } else {
        format!("{heading} ({} matches):", hits.len())
    };
    for (i, hit) in hits.iter().enumerate() {
        let r = &hit.result;
        let meta = |k: &str| r.metadata.get(k).map(String::as_str);
        text.push_str(&format!(
            "\n\n[{}] {}",
            i + 1,
            r.title.as_deref().unwrap_or("Untitled")
        ));
        if let Some(path) = meta("file_path") {
            text.push_str(&format!("\nFile: {path}"));
        }
        if let (Some(start), Some(end)) = (meta("start_secs"), meta("end_secs")) {
            text.push_str(&format!("\nAudio segment: {start}s – {end}s"));
        }
        let mut why = Vec::new();
        if let (Some(rank), Some(score)) = (hit.vector_rank, hit.vector_score) {
            why.push(format!("semantic #{rank} (similarity {score:.3})"));
        }
        if let (Some(rank), Some(score)) = (hit.keyword_rank, hit.keyword_score) {
            let matched = (score * num_terms as f32).round() as usize;
            why.push(format!("keyword #{rank} ({matched}/{num_terms} terms)"));
        }
        if !why.is_empty() {
            text.push_str(&format!("\nMatched by: {}", why.join(", ")));
        }
        text.push_str(&format!("\n{}", r.content.trim()));
    }
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": { "results": results }
    })
}

fn hit_json(rank: usize, hit: &HybridHit) -> Value {
    let r = &hit.result;
    let meta = |k: &str| r.metadata.get(k).cloned();
    let secs = |k: &str| r.metadata.get(k).and_then(|v| v.parse::<f64>().ok());
    json!({
        "rank": rank,
        "id": r.id,
        "title": r.title,
        "file_path": meta("file_path"),
        "modality": meta("modality").unwrap_or_else(|| "text".into()),
        "content": r.content,
        "score": r.score,
        "vector_rank": hit.vector_rank,
        "vector_score": hit.vector_score,
        "keyword_rank": hit.keyword_rank,
        "keyword_score": hit.keyword_score,
        "start_secs": secs("start_secs"),
        "end_secs": secs("end_secs"),
    })
}
