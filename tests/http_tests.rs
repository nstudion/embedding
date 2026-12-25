//! Local REST API: auth, host checks, routing, and one real TCP round trip.

use anyhow::Result;
use embedding_gemma_2::http::{
    ApiRequest, ApiResponse, ApiServer, ServeConfig, generate_token, host_is_loopback,
    parse_listen_addr, parse_loopback_addr,
};
use embedding_gemma_2::indexer::{EmbedError, EmbedOptions, Embedded, SourceFile};
use embedding_gemma_2::mcp::{Embedder, McpConfig, McpServer};
use embedding_gemma_2::store::Store;
use embedding_gemma_2::{BASE_EMBEDDING_DIM, Document, MODEL_ID, TaskType, TokenLimitExceeded};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const TOKEN: &str = "test-token-123";

struct Fake;

fn fake_vec(text: &str) -> Vec<f32> {
    if text.contains("牙醫") {
        vec![0.0, 1.0]
    } else {
        vec![1.0, 0.0]
    }
}

impl Embedder for Fake {
    fn embed_query(&mut self, text: &str, _: usize) -> Result<Vec<f32>> {
        Ok(fake_vec(text))
    }
    fn embed_text(
        &mut self,
        text: &str,
        task: TaskType,
        title: Option<&str>,
        dimension: usize,
    ) -> Result<Vec<f32>> {
        let mut out = vec![0.0_f32; dimension];
        out[0] = match task {
            TaskType::SearchQuery => 1.0,
            TaskType::Document => 2.0,
            TaskType::Raw => 3.0,
            _ => 4.0,
        };
        if dimension > 1 {
            out[1] = title.map(|t| t.len() as f32).unwrap_or(-1.0);
        }
        if dimension > 2 {
            out[2] = text.len() as f32;
        }
        Ok(out)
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
    let config = McpConfig::new(
        &dirs,
        EmbedOptions {
            dimension: None,
            batch_size: 4,
        },
        1_000_000,
    )
    .unwrap();
    let server = ApiServer::new(McpServer::new(store, Fake, config), TOKEN).unwrap();
    (
        server,
        Fx {
            _tmp: tmp,
            notes,
            outside,
        },
    )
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
    let r = s.handle(&ApiRequest {
        authorization: None,
        ..req("GET", "/health", "")
    });
    assert_eq!(r.status, 200);
    assert_eq!(r.body["status"], "ok");

    for auth in [
        None,
        Some("Bearer wrong"),
        Some("Basic dGVzdA=="),
        Some("Bearer"),
        Some("test-token-123"),
    ] {
        let r = s.handle(&ApiRequest {
            authorization: auth,
            ..req("GET", "/v1/stats", "")
        });
        assert_eq!(r.status, 401, "auth {auth:?}");
        assert_eq!(code(&r), "unauthorized");
    }
    // Scheme is case-insensitive.
    let r = s.handle(&ApiRequest {
        authorization: Some("bearer test-token-123"),
        ..req("GET", "/v1/stats", "")
    });
    assert_eq!(r.status, 200);
}

#[test]
fn test_non_loopback_host_is_forbidden() {
    let (mut s, _fx) = api(false);
    // DNS rebinding: attacker.example resolves to 127.0.0.1 but the Host header gives it away.
    for host in [
        Some("attacker.example"),
        Some("attacker.example:8787"),
        Some("192.168.1.5:8787"),
        None,
    ] {
        let r = s.handle(&ApiRequest {
            host,
            ..req("GET", "/v1/stats", "")
        });
        assert_eq!(r.status, 403, "host {host:?}");
    }
    // /health is exempt from Host allowlist so kubelet Pod IP probes succeed.
    for host in [Some("10.42.0.15:8787"), Some("192.168.1.5:8787"), None] {
        let r = s.handle(&ApiRequest {
            host,
            authorization: None,
            ..req("GET", "/health", "")
        });
        assert_eq!(r.status, 200, "health host {host:?}");
    }
}

#[test]
fn test_allowed_hosts_and_non_loopback_bind() {
    let (s, _fx) = api(false);
    let mut s = s.with_allowed_hosts(&["EGM".to_string(), " ".to_string()]);
    for host in ["egm:8787", "egm", "Egm:1", "localhost:8787"] {
        assert_eq!(
            s.handle(&ApiRequest {
                host: Some(host),
                ..req("GET", "/v1/stats", "")
            })
            .status,
            200,
            "{host}"
        );
    }
    for host in ["egm.evil.com", "evil", "egm:abc", ""] {
        assert_eq!(
            s.handle(&ApiRequest {
                host: Some(host),
                ..req("GET", "/v1/stats", "")
            })
            .status,
            403,
            "{host}"
        );
    }
    assert!(parse_listen_addr("0.0.0.0:8787", false).is_err());
    assert!(parse_listen_addr("0.0.0.0:8787", true).is_ok());
}

#[test]
fn test_host_is_loopback() {
    for ok in [
        "localhost",
        "LOCALHOST:8787",
        "127.0.0.1",
        "127.0.0.1:1",
        "[::1]",
        "[::1]:8787",
    ] {
        assert!(host_is_loopback(ok), "{ok}");
    }
    for bad in [
        "",
        "localhost.evil.com",
        "127.0.0.1.nip.io",
        "127.0.0.2",
        "[::1]x",
        "localhost:abc",
        "evil.com:8787",
    ] {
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

    let r = s.handle(&ApiRequest {
        content_type: Some("text/plain"),
        ..req("POST", "/v1/search", r#"{"query":"x"}"#)
    });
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
    let r = s.handle(&ApiRequest {
        content_type: None,
        ..req("POST", "/v1/index", "")
    });
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.body["added"], 2);

    let r = s.handle(&req(
        "POST",
        "/v1/search",
        r#"{"query":"陳怡君","mode":"keyword"}"#,
    ));
    assert_eq!(r.status, 200);
    let results = r.body["results"].as_array().unwrap();
    assert_eq!(results.len(), 1);
    assert!(
        results[0]["file_path"]
            .as_str()
            .unwrap()
            .ends_with("meeting.md")
    );

    let r = s.handle(&req("POST", "/v1/search", r#"{"query":"牙醫","top_k":1}"#));
    assert!(
        r.body["results"][0]["file_path"]
            .as_str()
            .unwrap()
            .ends_with("todo.md")
    );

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

/// Start an `ApiServer` on an ephemeral loopback port with a shutdown handle.
fn spawn_server<E: Embedder + Send + 'static>(
    server: ApiServer<E>,
    config: ServeConfig,
) -> (
    u16,
    tokio::sync::oneshot::Sender<()>,
    std::thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let handle = std::thread::spawn(move || server.serve_listener(listener, config, rx).unwrap());
    (port, tx, handle)
}

/// Send one raw HTTP/1.1 request and return (status, JSON body).
fn raw_request(port: u16, request: &str) -> (u16, Value) {
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut response = String::new();
    let _ = stream.read_to_string(&mut response);
    let status: u16 = response.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = response.split("\r\n\r\n").nth(1).unwrap_or("");
    (status, serde_json::from_str(body).unwrap_or(Value::Null))
}

#[test]
fn test_real_http_round_trip() {
    let (s, _fx) = api(false);
    let (port, shutdown, handle) = spawn_server(s, ServeConfig::default());

    let (status, body) = raw_request(
        port,
        &format!(
            "GET /v1/stats HTTP/1.1\r\nHost: localhost:{port}\r\nAuthorization: Bearer {TOKEN}\r\nConnection: close\r\n\r\n"
        ),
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

    let (status, _) = raw_request(
        port,
        &format!("GET /v1/stats HTTP/1.1\r\nHost: localhost:{port}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(status, 401);

    let _ = shutdown.send(());
    handle.join().unwrap();
}

#[test]
fn test_embed_endpoint_in_full_and_embed_only_modes() {
    let (mut full, _fx) = api(false);
    let mut embed_only = ApiServer::new_embed_only(Fake, TOKEN).unwrap();

    // Health reports mode.
    let h_full = full.handle(&ApiRequest {
        authorization: None,
        ..req("GET", "/health", "")
    });
    assert_eq!(h_full.status, 200);
    assert_eq!(h_full.body["mode"], "full");

    let h_only = embed_only.handle(&ApiRequest {
        authorization: None,
        ..req("GET", "/health", "")
    });
    assert_eq!(h_only.status, 200);
    assert_eq!(h_only.body["mode"], "embed-only");

    for srv in [&mut full, &mut embed_only] {
        // Default task=search-query, dimension=768.
        let r = srv.handle(&req(
            "POST",
            "/v1/embed",
            r#"{"text":"OOMKilled in demo-prod"}"#,
        ));
        assert_eq!(r.status, 200, "{}", r.body);
        assert_eq!(r.body["model"], MODEL_ID);
        assert_eq!(r.body["dimension"], BASE_EMBEDDING_DIM);
        let vec = r.body["embedding"].as_array().unwrap();
        assert_eq!(vec.len(), BASE_EMBEDDING_DIM);
        assert_eq!(vec[0].as_f64().unwrap(), 1.0);
        assert_eq!(vec[1].as_f64().unwrap(), -1.0);

        // Document with title and custom MRL dimension.
        let r = srv.handle(&req(
            "POST",
            "/v1/embed",
            r#"{"text":"exit code 137","task":"document","title":"PodOOMKilled","dimension":256}"#,
        ));
        assert_eq!(r.status, 200, "{}", r.body);
        assert_eq!(r.body["dimension"], 256);
        let vec = r.body["embedding"].as_array().unwrap();
        assert_eq!(vec.len(), 256);
        assert_eq!(vec[0].as_f64().unwrap(), 2.0);
        assert_eq!(vec[1].as_f64().unwrap(), "PodOOMKilled".len() as f64);

        // Document without title (null / omitted) works.
        let r = srv.handle(&req(
            "POST",
            "/v1/embed",
            r#"{"text":"exit code 137","task":"document","title":null,"dimension":128}"#,
        ));
        assert_eq!(r.status, 200, "{}", r.body);
        assert_eq!(r.body["embedding"][0].as_f64().unwrap(), 2.0);
        assert_eq!(r.body["embedding"][1].as_f64().unwrap(), -1.0);
    }
}

#[test]
fn test_embed_validation_and_security() {
    let mut s = ApiServer::new_embed_only(Fake, TOKEN).unwrap();

    // Auth / Host / Method / Content-Type guards.
    let r = s.handle(&ApiRequest {
        authorization: None,
        ..req("POST", "/v1/embed", r#"{"text":"hi"}"#)
    });
    assert_eq!((r.status, code(&r)), (401, "unauthorized"));
    let r = s.handle(&ApiRequest {
        host: Some("evil.example"),
        ..req("POST", "/v1/embed", r#"{"text":"hi"}"#)
    });
    assert_eq!((r.status, code(&r)), (403, "forbidden_host"));
    let r = s.handle(&req("GET", "/v1/embed", ""));
    assert_eq!((r.status, code(&r)), (405, "method_not_allowed"));
    let r = s.handle(&ApiRequest {
        content_type: Some("text/plain"),
        ..req("POST", "/v1/embed", r#"{"text":"hi"}"#)
    });
    assert_eq!((r.status, code(&r)), (415, "unsupported_media_type"));

    // Parameter validation.
    for bad in [
        r#"{}"#,
        r#"{"text":""}"#,
        r#"{"text":"   "}"#,
        r#"{"text":123}"#,
        r#"{"text":"ok","task":"unknown-task"}"#,
        r#"{"text":"ok","task":42}"#,
        r#"{"text":"ok","task":"search-query","title":"PodOOMKilled"}"#,
        r#"{"text":"ok","task":"document","title":123}"#,
        r#"{"text":"ok","dimension":0}"#,
        r#"{"text":"ok","dimension":769}"#,
        r#"{"text":"ok","dimension":"256"}"#,
    ] {
        let r = s.handle(&req("POST", "/v1/embed", bad));
        assert_eq!(
            (r.status, code(&r)),
            (400, "invalid_params"),
            "payload: {bad}"
        );
    }
}

#[test]
fn test_embed_only_disables_store_routes() {
    let mut s = ApiServer::new_embed_only(Fake, TOKEN).unwrap();
    for (method, path, body) in [
        ("GET", "/v1/stats", ""),
        ("POST", "/v1/search", r#"{"query":"x"}"#),
        ("POST", "/v1/search/file", r#"{"path":"/tmp/x.png"}"#),
        ("POST", "/v1/index", ""),
    ] {
        let unauth = s.handle(&ApiRequest {
            authorization: None,
            ..req(method, path, body)
        });
        assert_eq!(
            (unauth.status, code(&unauth)),
            (401, "unauthorized"),
            "{method} {path}"
        );

        let authed = s.handle(&req(method, path, body));
        assert_eq!(
            (authed.status, code(&authed)),
            (404, "not_enabled"),
            "{method} {path}"
        );
    }
}

#[test]
fn test_real_http_embed_round_trip() {
    let s = ApiServer::new_embed_only(Fake, TOKEN).unwrap();
    let (port, shutdown, handle) = spawn_server(s, ServeConfig::default());

    let (status, health) = raw_request(
        port,
        &format!("GET /health HTTP/1.1\r\nHost: 10.42.0.15:{port}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(status, 200);
    assert_eq!(health["mode"], "embed-only");

    let payload = r#"{"text":"connection pool exhausted","task":"document","title":"UpstreamLatency","dimension":128}"#;
    let (status, body) = raw_request(
        port,
        &format!(
            "POST /v1/embed HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        ),
    );
    assert_eq!(status, 200);
    assert_eq!(body["model"], MODEL_ID);
    assert_eq!(body["dimension"], 128);
    assert_eq!(body["embedding"].as_array().unwrap().len(), 128);
    assert_eq!(body["embedding"][0].as_f64().unwrap(), 2.0);

    let _ = shutdown.send(());
    handle.join().unwrap();
}

#[test]
fn test_huge_content_length_does_not_abort_or_allocate() {
    let s = ApiServer::new_embed_only(Fake, TOKEN).unwrap();
    let (port, shutdown, handle) = spawn_server(s, ServeConfig::default());

    // Unauthenticated huge Content-Length is rejected before body read with 401.
    let (status, _) = raw_request(
        port,
        &format!(
            "POST /v1/embed HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: 1000000000000000\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(status, 401);

    // Authenticated huge Content-Length is rejected immediately with 413.
    let (status, body) = raw_request(
        port,
        &format!(
            "POST /v1/embed HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: 1000000000000000\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(status, 413);
    assert_eq!(body["error"]["code"], "payload_too_large");

    // Server remains healthy and responsive.
    let (status, _) = raw_request(
        port,
        &format!("GET /health HTTP/1.1\r\nHost: 10.42.0.15:{port}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(status, 200);

    let _ = shutdown.send(());
    handle.join().unwrap();
}

#[test]
fn test_slowloris_does_not_block_health_and_times_out() {
    let s = ApiServer::new_embed_only(Fake, TOKEN).unwrap();
    let cfg = ServeConfig {
        body_read_timeout: Duration::from_millis(150),
        ..ServeConfig::default()
    };
    let (port, shutdown, handle) = spawn_server(s, cfg);

    // Unauthenticated partial body gets 401 immediately without waiting for the rest.
    let mut unauth = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    unauth
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    unauth
        .write_all(
            format!(
                "POST /v1/embed HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: 5000\r\nConnection: close\r\n\r\n{{"
            )
            .as_bytes(),
        )
        .unwrap();
    let mut resp = String::new();
    let _ = unauth.read_to_string(&mut resp);
    assert!(resp.starts_with("HTTP/1.1 401"), "unexpected: {resp}");

    // Authenticated partial body stalls only itself and returns 408; /health stays instant.
    let mut slow = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    slow.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    slow.write_all(
        format!(
            "POST /v1/embed HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: 5000\r\nConnection: close\r\n\r\n{{"
        )
        .as_bytes(),
    )
    .unwrap();

    let t0 = Instant::now();
    let (h_status, _) = raw_request(
        port,
        &format!("GET /health HTTP/1.1\r\nHost: 10.42.0.15:{port}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(h_status, 200);
    assert!(t0.elapsed() < Duration::from_millis(120));

    let mut slow_resp = String::new();
    let _ = slow.read_to_string(&mut slow_resp);
    assert!(
        slow_resp.starts_with("HTTP/1.1 408"),
        "unexpected: {slow_resp}"
    );

    let _ = shutdown.send(());
    handle.join().unwrap();
}

#[test]
fn test_health_is_non_blocking_during_slow_inference() {
    struct SlowFake;
    impl Embedder for SlowFake {
        fn embed_query(&mut self, _: &str, dim: usize) -> Result<Vec<f32>> {
            Ok(vec![0.0; dim])
        }
        fn embed_text(
            &mut self,
            _: &str,
            _: TaskType,
            _: Option<&str>,
            dim: usize,
        ) -> Result<Vec<f32>> {
            std::thread::sleep(Duration::from_millis(350));
            Ok(vec![1.0; dim])
        }
        fn embed_file(&mut self, _: &Path, dim: usize) -> Result<Vec<f32>> {
            Ok(vec![0.0; dim])
        }
        fn embed_source(
            &mut self,
            _: &SourceFile,
            _: EmbedOptions,
        ) -> Result<Embedded, EmbedError> {
            Ok(Embedded::Docs(Vec::new()))
        }
    }

    let s = ApiServer::new_embed_only(SlowFake, TOKEN).unwrap();
    let (port, shutdown, handle) = spawn_server(s, ServeConfig::default());

    let embed_thread = std::thread::spawn(move || {
        let payload = r#"{"text":"slow"}"#;
        raw_request(
            port,
            &format!(
                "POST /v1/embed HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            ),
        )
    });

    std::thread::sleep(Duration::from_millis(40));
    let t0 = Instant::now();
    let (h_status, _) = raw_request(
        port,
        &format!("GET /health HTTP/1.1\r\nHost: 10.42.0.15:{port}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(h_status, 200);
    assert!(
        t0.elapsed() < Duration::from_millis(120),
        "/health blocked by inference: {:?}",
        t0.elapsed()
    );

    let (e_status, _) = embed_thread.join().unwrap();
    assert_eq!(e_status, 200);

    let _ = shutdown.send(());
    handle.join().unwrap();
}

#[test]
fn test_embed_token_limit_exceeded_maps_to_400() {
    struct TooLongFake;
    impl Embedder for TooLongFake {
        fn embed_query(&mut self, _: &str, dim: usize) -> Result<Vec<f32>> {
            Ok(vec![0.0; dim])
        }
        fn embed_text(
            &mut self,
            _: &str,
            _: TaskType,
            _: Option<&str>,
            _: usize,
        ) -> Result<Vec<f32>> {
            Err(TokenLimitExceeded {
                actual: 2048,
                max: 1024,
            }
            .into())
        }
        fn embed_file(&mut self, _: &Path, dim: usize) -> Result<Vec<f32>> {
            Ok(vec![0.0; dim])
        }
        fn embed_source(
            &mut self,
            _: &SourceFile,
            _: EmbedOptions,
        ) -> Result<Embedded, EmbedError> {
            Ok(Embedded::Docs(Vec::new()))
        }
    }

    let mut s = ApiServer::new_embed_only(TooLongFake, TOKEN).unwrap();
    let r = s.handle(&req("POST", "/v1/embed", r#"{"text":"very long"}"#));
    assert_eq!((r.status, code(&r)), (400, "token_limit_exceeded"));
}

#[test]
fn test_health_returns_503_after_worker_panic() {
    struct PanicFake;
    impl Embedder for PanicFake {
        fn embed_query(&mut self, _: &str, dim: usize) -> Result<Vec<f32>> {
            Ok(vec![0.0; dim])
        }
        fn embed_text(
            &mut self,
            _: &str,
            _: TaskType,
            _: Option<&str>,
            _: usize,
        ) -> Result<Vec<f32>> {
            panic!("simulated worker panic");
        }
        fn embed_file(&mut self, _: &Path, dim: usize) -> Result<Vec<f32>> {
            Ok(vec![0.0; dim])
        }
        fn embed_source(
            &mut self,
            _: &SourceFile,
            _: EmbedOptions,
        ) -> Result<Embedded, EmbedError> {
            Ok(Embedded::Docs(Vec::new()))
        }
    }

    let s = ApiServer::new_embed_only(PanicFake, TOKEN).unwrap();
    let (port, shutdown, handle) = spawn_server(s, ServeConfig::default());

    let (h_before, _) = raw_request(
        port,
        &format!("GET /health HTTP/1.1\r\nHost: 10.42.0.15:{port}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(h_before, 200);

    let payload = r#"{"text":"boom"}"#;
    let (crash_status, _) = raw_request(
        port,
        &format!(
            "POST /v1/embed HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        ),
    );
    assert_eq!(crash_status, 500);

    let (h_after, body) = raw_request(
        port,
        &format!("GET /health HTTP/1.1\r\nHost: 10.42.0.15:{port}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(h_after, 503);
    assert_eq!(body["error"]["code"], "worker_unavailable");

    let _ = shutdown.send(());
    handle.join().unwrap();
}

#[test]
fn test_queued_timed_out_request_is_skipped() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingSlowFake {
        calls: Arc<AtomicUsize>,
    }
    impl Embedder for CountingSlowFake {
        fn embed_query(&mut self, _: &str, dim: usize) -> Result<Vec<f32>> {
            Ok(vec![0.0; dim])
        }
        fn embed_text(
            &mut self,
            _: &str,
            _: TaskType,
            _: Option<&str>,
            dim: usize,
        ) -> Result<Vec<f32>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(260));
            Ok(vec![1.0; dim])
        }
        fn embed_file(&mut self, _: &Path, dim: usize) -> Result<Vec<f32>> {
            Ok(vec![0.0; dim])
        }
        fn embed_source(
            &mut self,
            _: &SourceFile,
            _: EmbedOptions,
        ) -> Result<Embedded, EmbedError> {
            Ok(Embedded::Docs(Vec::new()))
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let s = ApiServer::new_embed_only(
        CountingSlowFake {
            calls: calls.clone(),
        },
        TOKEN,
    )
    .unwrap();
    let cfg = ServeConfig {
        request_timeout: Duration::from_millis(120),
        ..ServeConfig::default()
    };
    let (port, shutdown, handle) = spawn_server(s, cfg);

    let send = move || {
        let payload = r#"{"text":"slow"}"#;
        raw_request(
            port,
            &format!(
                "POST /v1/embed HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            ),
        )
    };
    let t1 = std::thread::spawn(send);
    std::thread::sleep(Duration::from_millis(30));
    let t2 = std::thread::spawn(send);

    let (s1, _) = t1.join().unwrap();
    let (s2, _) = t2.join().unwrap();
    assert_eq!(s1, 504);
    assert_eq!(s2, 504);

    // Wait past the first request's sleep so the worker drains the queue.
    std::thread::sleep(Duration::from_millis(220));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "timed-out queued request should have been skipped"
    );

    let _ = shutdown.send(());
    handle.join().unwrap();
}

#[test]
fn test_max_connections_caps_concurrent_sockets() {
    let s = ApiServer::new_embed_only(Fake, TOKEN).unwrap();
    let cfg = ServeConfig {
        max_connections: 2,
        header_read_timeout: Duration::from_secs(2),
        ..ServeConfig::default()
    };
    let (port, shutdown, handle) = spawn_server(s, cfg);

    let idle1 = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    let idle2 = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    std::thread::sleep(Duration::from_millis(40));

    // Third concurrent connection must be dropped immediately without a 200 response.
    let mut rejected = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    rejected
        .set_read_timeout(Some(Duration::from_millis(500)))
        .unwrap();
    let _ = rejected.write_all(
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
            .as_bytes(),
    );
    let mut buf = String::new();
    let _ = rejected.read_to_string(&mut buf);
    assert!(
        !buf.starts_with("HTTP/1.1 200"),
        "expected 3rd connection to be rejected, got: {buf}"
    );

    // Dropping one idle connection frees a slot so /health works again.
    drop(idle1);
    std::thread::sleep(Duration::from_millis(40));
    let (status, _) = raw_request(
        port,
        &format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(status, 200);

    drop(idle2);
    let _ = shutdown.send(());
    handle.join().unwrap();
}

#[test]
fn test_graceful_shutdown_drains_in_flight_request() {
    struct DrainSlowFake;
    impl Embedder for DrainSlowFake {
        fn embed_query(&mut self, _: &str, dim: usize) -> Result<Vec<f32>> {
            Ok(vec![0.0; dim])
        }
        fn embed_text(
            &mut self,
            _: &str,
            _: TaskType,
            _: Option<&str>,
            dim: usize,
        ) -> Result<Vec<f32>> {
            std::thread::sleep(Duration::from_millis(200));
            Ok(vec![1.0; dim])
        }
        fn embed_file(&mut self, _: &Path, dim: usize) -> Result<Vec<f32>> {
            Ok(vec![0.0; dim])
        }
        fn embed_source(
            &mut self,
            _: &SourceFile,
            _: EmbedOptions,
        ) -> Result<Embedded, EmbedError> {
            Ok(Embedded::Docs(Vec::new()))
        }
    }

    let s = ApiServer::new_embed_only(DrainSlowFake, TOKEN).unwrap();
    let cfg = ServeConfig {
        shutdown_grace_period: Duration::from_secs(2),
        ..ServeConfig::default()
    };
    let (port, shutdown, handle) = spawn_server(s, cfg);

    let req_thread = std::thread::spawn(move || {
        let payload = r#"{"text":"drain me"}"#;
        raw_request(
            port,
            &format!(
                "POST /v1/embed HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            ),
        )
    });

    std::thread::sleep(Duration::from_millis(40));
    let _ = shutdown.send(());

    let (status, _) = req_thread.join().unwrap();
    assert_eq!(
        status, 200,
        "in-flight request should complete during graceful shutdown"
    );
    handle.join().unwrap();
}

#[test]
fn test_graceful_shutdown_closes_idle_keep_alive_immediately() {
    let s = ApiServer::new_embed_only(Fake, TOKEN).unwrap();
    let cfg = ServeConfig {
        shutdown_grace_period: Duration::from_secs(5),
        ..ServeConfig::default()
    };
    let (port, shutdown, handle) = spawn_server(s, cfg);

    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    stream
        .write_all(
            format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: keep-alive\r\n\r\n"
            )
            .as_bytes(),
        )
        .unwrap();

    // Read headers and body without closing the keep-alive socket.
    let mut buf = [0u8; 1024];
    let n = stream.read(&mut buf).unwrap();
    let resp = String::from_utf8_lossy(&buf[..n]);
    assert!(resp.starts_with("HTTP/1.1 200"), "unexpected: {resp}");

    let t0 = Instant::now();
    let _ = shutdown.send(());
    handle.join().unwrap();
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "idle keep-alive delayed shutdown: {:?}",
        t0.elapsed()
    );
}
