//! Local REST API: auth, host checks, routing, and one real TCP round trip.

use anyhow::Result;
use embedding_gemma_2::http::{
    generate_token, host_is_loopback, parse_loopback_addr, ApiRequest, ApiResponse, ApiServer,
};
use embedding_gemma_2::indexer::{EmbedError, EmbedOptions, Embedded, SourceFile};
use embedding_gemma_2::mcp::{Embedder, McpConfig, McpServer};
use embedding_gemma_2::store::Store;
use embedding_gemma_2::Document;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const TOKEN: &str = "test-token-123";

struct Fake;

fn fake_vec(text: &str) -> Vec<f32> {
    if text.contains("牙醫") { vec![0.0, 1.0] } else { vec![1.0, 0.0] }
}

impl Embedder for Fake {
    fn embed_query(&mut self, text: &str, _: usize) -> Result<Vec<f32>> {
        Ok(fake_vec(text))
    }
    fn embed_file(&mut self, _: &Path, _: usize) -> Result<Vec<f32>> {
        Ok(vec![0.0, 1.0])
    }
    fn embed_source(&mut self, file: &SourceFile, _: EmbedOptions) -> Result<Embedded, EmbedError> {
        let text = fs::read_to_string(&file.path).unwrap_or_default();
        Ok(Embedded::Docs(vec![Document {
            id: file.path.display().to_string(),
            title: None,
            embedding: fake_vec(&text),
            content: text,
            metadata: HashMap::new(),
        }]))
    }
}

struct Fx {
    _tmp: tempfile::TempDir,
    notes: PathBuf,
    outside: PathBuf,
}

fn api(allow: bool) -> (ApiServer<Fake>, Fx) {
    let tmp = tempfile::tempdir().unwrap();
    let notes = tmp.path().join("notes");
    let outside = tmp.path().join("outside");
    fs::create_dir(&notes).unwrap();
    fs::create_dir(&outside).unwrap();
    fs::write(notes.join("todo.md"), "記得預約牙醫").unwrap();
    fs::write(notes.join("meeting.md"), "與陳怡君討論 Zephyrix").unwrap();
    let store = Store::json_open_any(tmp.path().join("store.json"), 2).unwrap();
    let dirs = if allow { vec![notes.clone()] } else { vec![] };
    let config = McpConfig::new(&dirs, EmbedOptions { dimension: None, batch_size: 4 }, 1_000_000).unwrap();
    let server = ApiServer::new(McpServer::new(store, Fake, config), TOKEN).unwrap();
    (server, Fx { _tmp: tmp, notes, outside })
}

fn req<'a>(method: &'a str, path: &'a str, body: &'a str) -> ApiRequest<'a> {
    ApiRequest {
        method,
        path,
        host: Some("127.0.0.1:8787"),
        authorization: Some("Bearer test-token-123"),
        content_type: Some("application/json"),
        body: body.as_bytes(),
    }
}

fn code(r: &ApiResponse) -> &str {
    r.body["error"]["code"].as_str().unwrap_or("")
}

#[test]
fn test_health_needs_no_token_but_v1_does() {
    let (mut s, _fx) = api(false);
    let r = s.handle(&ApiRequest { authorization: None, ..req("GET", "/health", "") });
    assert_eq!(r.status, 200);
    assert_eq!(r.body["status"], "ok");

    for auth in [None, Some("Bearer wrong"), Some("Basic dGVzdA=="), Some("Bearer"), Some("test-token-123")] {
        let r = s.handle(&ApiRequest { authorization: auth, ..req("GET", "/v1/stats", "") });
        assert_eq!(r.status, 401, "auth {auth:?}");
        assert_eq!(code(&r), "unauthorized");
    }
    // Scheme is case-insensitive.
    let r = s.handle(&ApiRequest { authorization: Some("bearer test-token-123"), ..req("GET", "/v1/stats", "") });
    assert_eq!(r.status, 200);
}

#[test]
fn test_non_loopback_host_is_forbidden() {
    let (mut s, _fx) = api(false);
    // DNS rebinding: attacker.example resolves to 127.0.0.1 but the Host header gives it away.
    for host in [Some("attacker.example"), Some("attacker.example:8787"), Some("192.168.1.5:8787"), None] {
        let r = s.handle(&ApiRequest { host, ..req("GET", "/health", "") });
        assert_eq!(r.status, 403, "host {host:?}");
    }
}

#[test]
fn test_host_is_loopback() {
    for ok in ["localhost", "LOCALHOST:8787", "127.0.0.1", "127.0.0.1:1", "[::1]", "[::1]:8787"] {
        assert!(host_is_loopback(ok), "{ok}");
    }
    for bad in ["", "localhost.evil.com", "127.0.0.1.nip.io", "127.0.0.2", "[::1]x", "localhost:abc", "evil.com:8787"] {
        assert!(!host_is_loopback(bad), "{bad}");
    }
}

#[test]
fn test_parse_loopback_addr_and_token() {
    assert!(parse_loopback_addr("127.0.0.1:8787").is_ok());
    assert!(parse_loopback_addr("[::1]:0").is_ok());
    assert!(parse_loopback_addr("0.0.0.0:8787").is_err());
    assert!(parse_loopback_addr("192.168.1.5:8787").is_err());
    assert!(parse_loopback_addr("localhost:8787").is_err()); // must be an IP
    let (a, b) = (generate_token().unwrap(), generate_token().unwrap());
    assert_eq!(a.len(), 64);
    assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
    assert_ne!(a, b);
}

#[test]
fn test_routing_and_body_errors() {
    let (mut s, _fx) = api(false);
    assert_eq!(s.handle(&req("GET", "/nope", "")).status, 404);
    assert_eq!(s.handle(&req("GET", "/v1/search", "")).status, 405);
    assert_eq!(s.handle(&req("DELETE", "/v1/stats", "")).status, 405);

    let r = s.handle(&ApiRequest { content_type: Some("text/plain"), ..req("POST", "/v1/search", r#"{"query":"x"}"#) });
    assert_eq!((r.status, code(&r)), (415, "unsupported_media_type"));
    let r = s.handle(&req("POST", "/v1/search", "{bad"));
    assert_eq!((r.status, code(&r)), (400, "invalid_json"));
    let r = s.handle(&req("POST", "/v1/search", "[1,2]"));
    assert_eq!((r.status, code(&r)), (400, "invalid_json"));
    let r = s.handle(&req("POST", "/v1/search", r#"{"query":""}"#));
    assert_eq!((r.status, code(&r)), (400, "invalid_params"));
    // File tools are off without --allow-dir.
    let r = s.handle(&req("POST", "/v1/index", ""));
    assert_eq!((r.status, code(&r)), (404, "not_enabled"));
    // Query strings are ignored for routing.
    assert_eq!(s.handle(&req("GET", "/v1/stats?verbose=1", "")).status, 200);
}

#[test]
fn test_index_and_search_flow() {
    let (mut s, fx) = api(true);
    // Empty body = default folder.
    let r = s.handle(&ApiRequest { content_type: None, ..req("POST", "/v1/index", "") });
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.body["added"], 2);

    let r = s.handle(&req("POST", "/v1/search", r#"{"query":"陳怡君","mode":"keyword"}"#));
    assert_eq!(r.status, 200);
    let results = r.body["results"].as_array().unwrap();
    assert_eq!(results.len(), 1);
    assert!(results[0]["file_path"].as_str().unwrap().ends_with("meeting.md"));

    let r = s.handle(&req("POST", "/v1/search", r#"{"query":"牙醫","top_k":1}"#));
    assert!(r.body["results"][0]["file_path"].as_str().unwrap().ends_with("todo.md"));

    let body = json!({ "path": fx.outside.to_str().unwrap() }).to_string();
    let r = s.handle(&req("POST", "/v1/index", &body));
    assert_eq!((r.status, code(&r)), (400, "invalid_params"));

    let photo = fx.notes.join("p.png");
    fs::write(&photo, b"x").unwrap();
    let body = json!({ "path": photo.to_str().unwrap(), "top_k": 1 }).to_string();
    let r = s.handle(&req("POST", "/v1/search/file", &body));
    assert_eq!(r.status, 200, "{}", r.body);

    let r = s.handle(&req("GET", "/v1/stats", ""));
    assert_eq!(r.body["documents"], 2);
}

/// Send one raw HTTP/1.1 request and return (status, JSON body).
fn raw_request(port: u16, request: &str) -> (u16, Value) {
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let status: u16 = response.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = response.split("\r\n\r\n").nth(1).unwrap_or("");
    (status, serde_json::from_str(body).unwrap_or(Value::Null))
}

#[test]
fn test_real_http_round_trip() {
    let (mut s, _fx) = api(false);
    let server = std::sync::Arc::new(tiny_http::Server::http("127.0.0.1:0").unwrap());
    let port = server.server_addr().to_ip().unwrap().port();
    let srv = server.clone();
    let handle = std::thread::spawn(move || s.serve(&srv).unwrap());

    let (status, body) = raw_request(
        port,
        &format!("GET /v1/stats HTTP/1.1\r\nHost: localhost:{port}\r\nAuthorization: Bearer {TOKEN}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(status, 200);
    assert_eq!(body["documents"], 0);

    let payload = r#"{"query":"陳怡君","mode":"keyword"}"#;
    let (status, body) = raw_request(
        port,
        &format!(
            "POST /v1/search HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        ),
    );
    assert_eq!(status, 200);
    assert_eq!(body["results"], json!([]));

    let (status, _) = raw_request(port, &format!("GET /v1/stats HTTP/1.1\r\nHost: localhost:{port}\r\nConnection: close\r\n\r\n"));
    assert_eq!(status, 401);

    server.unblock();
    handle.join().unwrap();
}
