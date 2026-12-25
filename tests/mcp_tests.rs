//! MCP server protocol and tools, with a fake embedder and a temp JSON store.

use anyhow::Result;
use embedding_gemma_2::Document;
use embedding_gemma_2::indexer::{EmbedError, EmbedOptions, Embedded, SourceFile};
use embedding_gemma_2::mcp::{Embedder, McpConfig, McpServer, SUPPORTED_PROTOCOL_VERSIONS};
use embedding_gemma_2::store::Store;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// 2-d embeddings: anything mentioning "dentist"/"牙醫" points one way, the rest the other.
#[derive(Default)]
struct FakeEmbedder {
    query_calls: usize,
    file_calls: Vec<PathBuf>,
}

fn fake_vec(text: &str) -> Vec<f32> {
    if text.contains("dentist") || text.contains("牙醫") {
        vec![0.0, 1.0]
    } else {
        vec![1.0, 0.0]
    }
}

impl Embedder for FakeEmbedder {
    fn embed_query(&mut self, text: &str, dimension: usize) -> Result<Vec<f32>> {
        assert_eq!(dimension, 2);
        self.query_calls += 1;
        Ok(fake_vec(text))
    }
    fn embed_file(&mut self, path: &Path, _dimension: usize) -> Result<Vec<f32>> {
        self.file_calls.push(path.to_path_buf());
        Ok(vec![0.0, 1.0])
    }
    fn embed_source(
        &mut self,
        file: &SourceFile,
        _opts: EmbedOptions,
    ) -> Result<Embedded, EmbedError> {
        let text = fs::read_to_string(&file.path).unwrap_or_default();
        Ok(Embedded::Docs(vec![Document {
            id: file.path.display().to_string(),
            title: file
                .path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned()),
            embedding: fake_vec(&text),
            content: text,
            metadata: HashMap::from([("modality".to_string(), "text".to_string())]),
        }]))
    }
}

struct Fixture {
    _tmp: tempfile::TempDir,
    notes: PathBuf,
    outside: PathBuf,
    store_path: PathBuf,
}

fn fixture() -> Fixture {
    let tmp = tempfile::tempdir().unwrap();
    let notes = tmp.path().join("notes");
    let outside = tmp.path().join("outside");
    fs::create_dir(&notes).unwrap();
    fs::create_dir(&outside).unwrap();
    fs::write(notes.join("todo.md"), "記得預約牙醫").unwrap();
    fs::write(notes.join("meeting.md"), "與陳怡君討論 Zephyrix 上線時程").unwrap();
    fs::write(outside.join("secret.md"), "do not index").unwrap();
    let store_path = tmp.path().join("store.json");
    Fixture {
        notes,
        outside,
        store_path,
        _tmp: tmp,
    }
}

fn server(f: &Fixture, allow: bool) -> McpServer<FakeEmbedder> {
    let store = Store::json_open_any(f.store_path.clone(), 2).unwrap();
    let dirs = if allow { vec![f.notes.clone()] } else { vec![] };
    let config = McpConfig::new(
        &dirs,
        EmbedOptions {
            dimension: None,
            batch_size: 4,
        },
        1_000_000,
    )
    .unwrap();
    McpServer::new(store, FakeEmbedder::default(), config)
}

fn call(s: &mut McpServer<FakeEmbedder>, id: i64, method: &str, params: Value) -> Value {
    s.handle_message(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }))
        .expect("requests get a response")
}

fn tool(s: &mut McpServer<FakeEmbedder>, name: &str, args: Value) -> Value {
    let resp = call(
        s,
        7,
        "tools/call",
        json!({ "name": name, "arguments": args }),
    );
    assert!(resp.get("error").is_none(), "unexpected error: {resp}");
    resp["result"].clone()
}

fn text_of(result: &Value) -> String {
    result["content"][0]["text"].as_str().unwrap().to_string()
}

#[test]
fn test_initialize_and_version_negotiation() {
    let f = fixture();
    let mut s = server(&f, false);
    let r = call(
        &mut s,
        1,
        "initialize",
        json!({ "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": { "name": "t", "version": "0" } }),
    );
    assert_eq!(r["id"], 1);
    assert_eq!(r["result"]["protocolVersion"], "2025-06-18");
    assert!(r["result"]["capabilities"]["tools"].is_object());
    assert_eq!(r["result"]["serverInfo"]["name"], "embedding-gemma-2");
    // Unknown version → our newest.
    let r = call(
        &mut s,
        2,
        "initialize",
        json!({ "protocolVersion": "1999-01-01" }),
    );
    assert_eq!(
        r["result"]["protocolVersion"],
        SUPPORTED_PROTOCOL_VERSIONS[0]
    );
    // Notifications get no response; ping does.
    assert!(
        s.handle_message(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }))
            .is_none()
    );
    assert_eq!(call(&mut s, 3, "ping", json!({}))["result"], json!({}));
}

#[test]
fn test_protocol_errors() {
    let f = fixture();
    let mut s = server(&f, false);
    assert_eq!(
        call(&mut s, 1, "no/such", json!({}))["error"]["code"],
        -32601
    );
    assert_eq!(s.handle_line("{not json").unwrap()["error"]["code"], -32700);
    let r = call(&mut s, 2, "tools/call", json!({ "name": "nope" }));
    assert_eq!(r["error"]["code"], -32602);
    let r = call(
        &mut s,
        3,
        "tools/call",
        json!({ "name": "search_notes", "arguments": {} }),
    );
    assert_eq!(r["error"]["code"], -32602);
    let r = call(
        &mut s,
        4,
        "tools/call",
        json!({ "name": "search_notes", "arguments": { "query": "x", "top_k": 0 } }),
    );
    assert_eq!(r["error"]["code"], -32602);
    let r = call(
        &mut s,
        5,
        "tools/call",
        json!({ "name": "search_notes", "arguments": { "query": "x", "mode": "fuzzy" } }),
    );
    assert_eq!(r["error"]["code"], -32602);
    // Client responses (no method) are ignored.
    assert!(
        s.handle_message(&json!({ "jsonrpc": "2.0", "id": 9, "result": {} }))
            .is_none()
    );
    // Batches return an array of responses.
    let batch = s.handle_line(r#"[{"jsonrpc":"2.0","id":1,"method":"ping"},{"jsonrpc":"2.0","method":"notifications/initialized"}]"#);
    assert_eq!(batch.unwrap().as_array().unwrap().len(), 1);
}

#[test]
fn test_file_tools_only_with_allowed_dirs() {
    let f = fixture();
    let names = |s: &mut McpServer<FakeEmbedder>| -> Vec<String> {
        call(s, 1, "tools/list", json!({}))["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_string())
            .collect()
    };
    let mut locked = server(&f, false);
    assert_eq!(names(&mut locked), vec!["search_notes", "index_stats"]);
    let r = call(
        &mut locked,
        2,
        "tools/call",
        json!({ "name": "index_folder", "arguments": {} }),
    );
    assert_eq!(r["error"]["code"], -32602);

    let mut open = server(&f, true);
    assert_eq!(
        names(&mut open),
        vec![
            "search_notes",
            "index_stats",
            "search_by_file",
            "index_folder"
        ]
    );
    for t in call(&mut open, 3, "tools/list", json!({}))["result"]["tools"]
        .as_array()
        .unwrap()
    {
        assert_eq!(t["inputSchema"]["type"], "object");
    }
}

#[test]
fn test_index_then_search() {
    let f = fixture();
    let mut s = server(&f, true);

    // Default folder is the first allowed dir.
    let r = tool(&mut s, "index_folder", json!({}));
    assert_eq!(r["structuredContent"]["added"], 2);
    assert_eq!(r["structuredContent"]["total_documents"], 2);
    assert!(f.store_path.exists(), "JSON store is saved after indexing");
    let r = tool(
        &mut s,
        "index_folder",
        json!({ "path": f.notes.to_str().unwrap() }),
    );
    assert_eq!(r["structuredContent"]["unchanged"], 2);

    // Keyword mode: exact name, no embedding call.
    let r = tool(
        &mut s,
        "search_notes",
        json!({ "query": "陳怡君", "mode": "keyword" }),
    );
    let results = r["structuredContent"]["results"].as_array().unwrap();
    assert_eq!(results.len(), 1);
    assert!(
        results[0]["file_path"]
            .as_str()
            .unwrap()
            .ends_with("meeting.md")
    );
    assert_eq!(results[0]["keyword_rank"], 1);
    assert!(text_of(&r).contains("Zephyrix"));

    // Hybrid: the dentist note wins on both rankings.
    let r = tool(
        &mut s,
        "search_notes",
        json!({ "query": "牙醫", "top_k": 2 }),
    );
    let results = r["structuredContent"]["results"].as_array().unwrap();
    assert!(
        results[0]["file_path"]
            .as_str()
            .unwrap()
            .ends_with("todo.md")
    );
    assert_eq!(
        (
            results[0]["vector_rank"].clone(),
            results[0]["keyword_rank"].clone()
        ),
        (json!(1), json!(1))
    );
    assert!(text_of(&r).contains("Matched by: semantic #1"));

    let stats = tool(&mut s, "index_stats", json!({}));
    assert_eq!(stats["structuredContent"]["documents"], 2);
    assert_eq!(stats["structuredContent"]["sources"], 2);
}

#[test]
fn test_keyword_search_skips_embedder() {
    let f = fixture();
    let mut s = server(&f, true);
    tool(&mut s, "index_folder", json!({}));
    tool(
        &mut s,
        "search_notes",
        json!({ "query": "Zephyrix", "mode": "keyword" }),
    );
    assert_eq!(s.embedder().query_calls, 0);
    tool(&mut s, "search_notes", json!({ "query": "Zephyrix" }));
    assert_eq!(s.embedder().query_calls, 1);
    // A keyword query with no usable terms falls back to vector search, which needs an embedding.
    tool(
        &mut s,
        "search_notes",
        json!({ "query": "?!", "mode": "keyword" }),
    );
    assert_eq!(s.embedder().query_calls, 2);
}

#[test]
fn test_paths_outside_allowed_dirs_are_rejected() {
    let f = fixture();
    let mut s = server(&f, true);
    let outside = f.outside.to_str().unwrap();
    let r = call(
        &mut s,
        1,
        "tools/call",
        json!({ "name": "index_folder", "arguments": { "path": outside } }),
    );
    assert_eq!(r["error"]["code"], -32602);
    assert!(
        r["error"]["message"]
            .as_str()
            .unwrap()
            .contains("outside the allowed folders")
    );

    // `..` and symlinks are resolved before the check.
    let sneaky = f.notes.join("..").join("outside");
    let r = call(
        &mut s,
        2,
        "tools/call",
        json!({ "name": "index_folder", "arguments": { "path": sneaky.to_str().unwrap() } }),
    );
    assert_eq!(r["error"]["code"], -32602);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&f.outside, f.notes.join("link")).unwrap();
        let link = f.notes.join("link");
        let r = call(
            &mut s,
            3,
            "tools/call",
            json!({ "name": "index_folder", "arguments": { "path": link.to_str().unwrap() } }),
        );
        assert_eq!(r["error"]["code"], -32602);
    }
    let r = call(
        &mut s,
        4,
        "tools/call",
        json!({ "name": "search_by_file", "arguments": { "path": f.outside.join("secret.md").to_str().unwrap() } }),
    );
    assert_eq!(r["error"]["code"], -32602);
}

#[test]
fn test_search_by_file() {
    let f = fixture();
    let mut s = server(&f, true);
    tool(&mut s, "index_folder", json!({}));
    let photo = f.notes.join("photo.png");
    fs::write(&photo, b"not really a png").unwrap();
    let r = tool(
        &mut s,
        "search_by_file",
        json!({ "path": photo.to_str().unwrap(), "top_k": 1 }),
    );
    let results = r["structuredContent"]["results"].as_array().unwrap();
    assert!(
        results[0]["file_path"]
            .as_str()
            .unwrap()
            .ends_with("todo.md")
    );
    assert_eq!(s.embedder().file_calls, vec![photo.canonicalize().unwrap()]);
    // Non-media files are refused.
    let r = call(
        &mut s,
        2,
        "tools/call",
        json!({ "name": "search_by_file", "arguments": { "path": f.notes.join("todo.md").to_str().unwrap() } }),
    );
    assert_eq!(r["error"]["code"], -32602);
}

#[test]
fn test_tool_failures_are_tool_errors_not_protocol_errors() {
    let f = fixture();
    // A store with 3-d vectors while the fake embedder returns 2-d: the search fails inside the tool.
    fs::write(&f.store_path, r#"{"dimension":3,"documents":[]}"#).unwrap();
    let store = Store::json_open_any(f.store_path.clone(), 3).unwrap();
    let config = McpConfig::new(
        &[],
        EmbedOptions {
            dimension: None,
            batch_size: 4,
        },
        1_000_000,
    )
    .unwrap();
    struct Wrong;
    impl Embedder for Wrong {
        fn embed_query(&mut self, _: &str, _: usize) -> Result<Vec<f32>> {
            anyhow::bail!("model files missing")
        }
        fn embed_file(&mut self, _: &Path, _: usize) -> Result<Vec<f32>> {
            unreachable!()
        }
        fn embed_source(
            &mut self,
            _: &SourceFile,
            _: EmbedOptions,
        ) -> Result<Embedded, EmbedError> {
            unreachable!()
        }
    }
    let mut s = McpServer::new(store, Wrong, config);
    let r = s
        .handle_message(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": { "name": "search_notes", "arguments": { "query": "x" } } }))
        .unwrap();
    assert_eq!(r["result"]["isError"], true);
    assert!(
        r["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("model files missing")
    );
}

#[test]
fn test_json_store_refreshes_after_external_write() {
    let f = fixture();
    let mut s = server(&f, true);
    tool(&mut s, "index_folder", json!({}));

    // Another process rewrites the store file (e.g. the CLI re-indexed).
    std::thread::sleep(std::time::Duration::from_millis(20));
    let mut other = Store::json_load(f.store_path.clone()).unwrap();
    use embedding_gemma_2::indexer::IndexStore;
    other
        .replace_source(
            "/elsewhere/new.md",
            vec![Document {
                id: "new".into(),
                title: Some("new.md".into()),
                content: "brand new note about Quokka".into(),
                embedding: vec![1.0, 0.0],
                metadata: HashMap::from([(
                    "file_path".to_string(),
                    "/elsewhere/new.md".to_string(),
                )]),
            }],
        )
        .unwrap();
    other.finish().unwrap();

    let r = tool(
        &mut s,
        "search_notes",
        json!({ "query": "Quokka", "mode": "keyword" }),
    );
    assert_eq!(
        r["structuredContent"]["results"].as_array().unwrap().len(),
        1
    );
}

#[test]
fn test_run_over_stdio_lines() {
    let f = fixture();
    let mut s = server(&f, false);
    let input = concat!(
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        "\n",
        "\n",
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        "\n",
    );
    let mut out = Vec::new();
    s.run(input.as_bytes(), &mut out).unwrap();
    let lines: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[1]["result"]["tools"].as_array().unwrap().len(), 2);
}

#[test]
fn test_index_folder_uses_store_dimension() {
    struct DimCheckingEmbedder {
        expected_dim: usize,
    }
    impl Embedder for DimCheckingEmbedder {
        fn embed_query(&mut self, _: &str, dim: usize) -> Result<Vec<f32>> {
            assert_eq!(dim, self.expected_dim);
            Ok(vec![1.0; dim])
        }
        fn embed_file(&mut self, _: &Path, dim: usize) -> Result<Vec<f32>> {
            assert_eq!(dim, self.expected_dim);
            Ok(vec![1.0; dim])
        }
        fn embed_source(
            &mut self,
            file: &SourceFile,
            opts: EmbedOptions,
        ) -> Result<Embedded, EmbedError> {
            assert_eq!(opts.dimension, Some(self.expected_dim));
            Ok(Embedded::Docs(vec![Document {
                id: file.path.display().to_string(),
                title: None,
                content: "ok".into(),
                embedding: vec![0.5; self.expected_dim],
                metadata: HashMap::new(),
            }]))
        }
    }

    let f = fixture();
    let store = Store::json_open_any(f.store_path.clone(), 256).unwrap();
    let store_dim = store.dimension();
    let config = McpConfig::new(
        std::slice::from_ref(&f.notes),
        EmbedOptions {
            dimension: Some(store_dim),
            batch_size: 4,
        },
        1_000_000,
    )
    .unwrap();
    let mut s = McpServer::new(store, DimCheckingEmbedder { expected_dim: 256 }, config);
    let resp = s
        .handle_message(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": "index_folder", "arguments": {} }
        }))
        .unwrap();
    assert!(resp.get("error").is_none(), "unexpected error: {resp}");
    assert_eq!(resp["result"]["structuredContent"]["added"], 2);
}
