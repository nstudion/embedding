//! Local REST API over the same tools as the MCP server.
//!
//! Loopback-only by design. Two guards stop other local software (in particular any web
//! page open in a browser, which can send requests to `localhost`) from using it:
//! - every `/v1/*` request needs `Authorization: Bearer <token>`;
//! - the `Host` header must name a loopback host, which defeats DNS rebinding.
//!
//! No CORS headers are sent, so browsers cannot read responses cross-origin either.
//!
//! | Method | Path              | Body                         | Tool             |
//! |--------|-------------------|------------------------------|------------------|
//! | GET    | `/health`         | –  (no token needed)         | –                |
//! | GET    | `/v1/stats`       | –                            | `index_stats`    |
//! | POST   | `/v1/search`      | `{query, top_k?, mode?}`     | `search_notes`   |
//! | POST   | `/v1/search/file` | `{path, top_k?}`             | `search_by_file` |
//! | POST   | `/v1/index`       | `{path?}`                    | `index_folder`   |
//!
//! Success responses are the tool's structured result. Errors are
//! `{"error": {"code": "...", "message": "..."}}` with status 400/401/403/404/405/413/415/500.

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::io::Read;
use std::net::SocketAddr;
use std::time::Instant;

use crate::mcp::{Embedder, McpServer, ToolError};

pub const DEFAULT_LISTEN: &str = "127.0.0.1:8787";
/// Largest accepted request body.
pub const MAX_BODY_BYTES: usize = 1024 * 1024;

/// The parts of an HTTP request the API looks at (decoupled from the HTTP library, so the
/// routing and auth logic can be tested directly).
#[derive(Debug, Clone, Copy)]
pub struct ApiRequest<'a> {
    pub method: &'a str,
    /// Request target; any `?query` is ignored.
    pub path: &'a str,
    pub host: Option<&'a str>,
    pub authorization: Option<&'a str>,
    pub content_type: Option<&'a str>,
    pub body: &'a [u8],
}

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

/// REST front-end around an [`McpServer`]'s tools.
pub struct ApiServer<E: Embedder> {
    service: McpServer<E>,
    token_hash: blake3::Hash,
}

impl<E: Embedder> ApiServer<E> {
    /// `token` is the bearer token clients must send (non-empty).
    pub fn new(service: McpServer<E>, token: &str) -> Result<Self> {
        if token.is_empty() {
            return Err(anyhow!("API token must not be empty"));
        }
        Ok(Self { service, token_hash: blake3::hash(token.as_bytes()) })
    }

    /// Route and answer one request.
    pub fn handle(&mut self, req: &ApiRequest) -> ApiResponse {
        if !req.host.is_some_and(host_is_loopback) {
            return ApiResponse::error(403, "forbidden_host", "Host header must be localhost, 127.0.0.1 or [::1]");
        }
        let path = req.path.split('?').next().unwrap_or("");

        let tool = match (req.method, path) {
            ("GET", "/health") => {
                return ApiResponse::ok(json!({ "status": "ok", "version": env!("CARGO_PKG_VERSION") }));
            }
            ("GET", "/v1/stats") => "index_stats",
            ("POST", "/v1/search") => "search_notes",
            ("POST", "/v1/search/file") => "search_by_file",
            ("POST", "/v1/index") => "index_folder",
            (_, "/health" | "/v1/stats" | "/v1/search" | "/v1/search/file" | "/v1/index") => {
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

        match self.service.run_tool(tool, &args) {
            Ok(result) => ApiResponse::ok(result.get("structuredContent").cloned().unwrap_or(Value::Null)),
            Err(ToolError::InvalidParams(m)) => ApiResponse::error(400, "invalid_params", m),
            Err(ToolError::NotFound(m)) => ApiResponse::error(404, "not_enabled", m),
            Err(ToolError::Failed(m)) => ApiResponse::error(500, "tool_failed", m),
        }
    }

    fn authorized(&self, header: Option<&str>) -> bool {
        let Some(token) = header.and_then(|h| {
            let (scheme, value) = h.trim().split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then_some(value.trim())
        }) else {
            return false;
        };
        // blake3::Hash equality is constant-time.
        blake3::hash(token.as_bytes()) == self.token_hash
    }

    /// Serve requests from `server` one at a time until it is closed.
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

/// POST bodies must be a JSON object; an empty body counts as `{}`.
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

/// True for `localhost`, `127.0.0.1`, `[::1]` (any letter case), with or without a port.
pub fn host_is_loopback(host: &str) -> bool {
    let host = host.trim();
    let name = if let Some(rest) = host.strip_prefix('[') {
        // [::1] or [::1]:8787
        match rest.split_once(']') {
            Some((inner, tail)) if tail.is_empty() || tail.starts_with(':') => inner,
            _ => return false,
        }
    } else {
        match host.rsplit_once(':') {
            Some((name, port)) if port.chars().all(|c| c.is_ascii_digit()) => name,
            Some(_) => return false,
            None => host,
        }
    };
    name.eq_ignore_ascii_case("localhost") || name == "127.0.0.1" || name == "::1"
}

/// Parse `listen` and refuse anything that is not a loopback address.
pub fn parse_loopback_addr(listen: &str) -> Result<SocketAddr> {
    let addr: SocketAddr = listen
        .parse()
        .with_context(|| format!("Invalid listen address {listen:?}; expected e.g. {DEFAULT_LISTEN}"))?;
    if !addr.ip().is_loopback() {
        return Err(anyhow!(
            "Refusing to listen on {addr}: the REST API is loopback-only (use 127.0.0.1 or [::1])"
        ));
    }
    Ok(addr)
}

/// A random 256-bit token as hex, from the OS RNG.
pub fn generate_token() -> Result<String> {
    let mut bytes = [0u8; 32];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .context("Failed to read random bytes from /dev/urandom")?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
