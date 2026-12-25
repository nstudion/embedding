//! Incremental indexing logic, tested with a fake embedder (no ONNX models needed).

use embedding_gemma_2::indexer::{
    EmbedError, Embedded, IndexStore, META_CONTENT_HASH, META_FILE_PATH, SourceFile, SourceKind,
    collapse_fingerprints, scan_dir, sync_sources,
};
use embedding_gemma_2::{Document, VectorStore};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// One document per line of the file, so changing line count changes the document count.
fn fake_embed(file: &SourceFile) -> anyhow::Result<Embedded> {
    let text = fs::read_to_string(&file.path).unwrap_or_default();
    Ok(Embedded::Docs(
        text.lines()
            .enumerate()
            .map(|(i, line)| Document {
                id: format!("{}:{i}", file.path.display()),
                title: None,
                content: line.to_string(),
                embedding: vec![1.0, i as f32],
                metadata: HashMap::new(),
            })
            .collect(),
    ))
}

fn sync(
    store: &mut VectorStore,
    dir: &Path,
) -> (embedding_gemma_2::indexer::SyncReport, Vec<String>) {
    let (root, files) = scan_dir(dir, 1_000_000).unwrap();
    let mut embedded = Vec::new();
    let report = sync_sources(
        store,
        &root,
        &files,
        |f| {
            embedded.push(f.path.file_name().unwrap().to_string_lossy().into_owned());
            Ok(fake_embed(f)?)
        },
        |_, _| {},
    )
    .unwrap();
    (report, embedded)
}

fn contents(store: &VectorStore) -> Vec<String> {
    let mut v: Vec<String> = store.documents.iter().map(|d| d.content.clone()).collect();
    v.sort();
    v
}

#[test]
fn test_incremental_sync_lifecycle() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("a.md"), "a1\na2\na3").unwrap();
    fs::write(dir.join("b.txt"), "b1").unwrap();
    let mut store = VectorStore::new(2);

    // First run embeds everything.
    let (r, embedded) = sync(&mut store, dir);
    assert_eq!((r.added, r.updated, r.unchanged, r.removed), (2, 0, 0, 0));
    assert_eq!(embedded, vec!["a.md", "b.txt"]);
    assert_eq!(store.len(), 4);
    for d in &store.documents {
        assert!(Path::new(&d.metadata[META_FILE_PATH]).is_absolute());
        assert_eq!(d.metadata[META_CONTENT_HASH].len(), 64);
    }

    // Nothing changed: nothing embedded.
    let (r, embedded) = sync(&mut store, dir);
    assert_eq!((r.added, r.updated, r.unchanged, r.removed), (0, 0, 2, 0));
    assert!(embedded.is_empty());

    // Shrink a.md (stale chunks must go), delete b.txt, add c.md.
    fs::write(dir.join("a.md"), "a1-new").unwrap();
    fs::remove_file(dir.join("b.txt")).unwrap();
    fs::write(dir.join("c.md"), "c1").unwrap();
    let (r, embedded) = sync(&mut store, dir);
    assert_eq!((r.added, r.updated, r.unchanged, r.removed), (1, 1, 0, 1));
    assert_eq!(embedded, vec!["a.md", "c.md"]);
    assert_eq!(contents(&store), vec!["a1-new", "c1"]);
}

#[test]
fn test_json_roundtrip_keeps_fingerprints() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("notes");
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("a.md"), "hello").unwrap();
    let json = tmp.path().join("store.json");

    let mut store = VectorStore::new(2);
    sync(&mut store, &dir);
    store.save_to_file(&json).unwrap();

    let mut reloaded = VectorStore::load_from_file(&json).unwrap();
    let (r, embedded) = sync(&mut reloaded, &dir);
    assert_eq!(r.unchanged, 1);
    assert!(embedded.is_empty());
}

#[test]
fn test_sources_outside_root_are_kept() {
    let tmp = tempfile::tempdir().unwrap();
    let (d1, d2) = (tmp.path().join("one"), tmp.path().join("two"));
    fs::create_dir(&d1).unwrap();
    fs::create_dir(&d2).unwrap();
    fs::write(d1.join("x.md"), "x").unwrap();
    fs::write(d2.join("y.md"), "y").unwrap();

    let mut store = VectorStore::new(2);
    sync(&mut store, &d1);
    sync(&mut store, &d2);
    assert_eq!(contents(&store), vec!["x", "y"]);

    // Re-syncing one directory does not remove the other's documents.
    let (r, _) = sync(&mut store, &d1);
    assert_eq!(r.removed, 0);
    assert_eq!(contents(&store), vec!["x", "y"]);
}

#[test]
fn test_prefix_sibling_dir_not_treated_as_inside_root() {
    // "/tmp/notes2/z.md" must not count as under root "/tmp/notes".
    let tmp = tempfile::tempdir().unwrap();
    let (d1, d2) = (tmp.path().join("notes"), tmp.path().join("notes2"));
    fs::create_dir(&d1).unwrap();
    fs::create_dir(&d2).unwrap();
    fs::write(d2.join("z.md"), "z").unwrap();

    let mut store = VectorStore::new(2);
    sync(&mut store, &d2);
    let (r, _) = sync(&mut store, &d1);
    assert_eq!(r.removed, 0);
    assert_eq!(contents(&store), vec!["z"]);
}

#[test]
fn test_skip_keeps_and_failure_removes() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("keep.md"), "k1").unwrap();
    fs::write(dir.join("bad.md"), "b1").unwrap();
    let mut store = VectorStore::new(2);
    sync(&mut store, dir);

    fs::write(dir.join("keep.md"), "k2").unwrap();
    fs::write(dir.join("bad.md"), "b2").unwrap();
    let (root, files) = scan_dir(dir, 1_000_000).unwrap();
    let report = sync_sources(
        &mut store,
        &root,
        &files,
        |f| {
            if f.path.ends_with("keep.md") {
                Ok(Embedded::Skip("encoder not loaded".into()))
            } else {
                Err(anyhow::anyhow!("corrupt").into())
            }
        },
        |_, _| {},
    )
    .unwrap();
    assert_eq!(report.skipped.len(), 1);
    assert_eq!(report.failed.len(), 1);
    // Skipped file keeps its old document; failed file's stale document is gone.
    assert_eq!(contents(&store), vec!["k1"]);

    // Skipped file is still considered changed next time, so it gets retried.
    let (r, embedded) = sync(&mut store, dir);
    assert_eq!(embedded, vec!["bad.md", "keep.md"]);
    assert_eq!((r.added, r.updated), (1, 1));
}

#[test]
fn test_fatal_error_aborts_and_keeps_documents() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("a.md"), "a1").unwrap();
    fs::write(dir.join("b.md"), "b1").unwrap();
    let mut store = VectorStore::new(2);
    sync(&mut store, dir);

    fs::write(dir.join("a.md"), "a2").unwrap();
    fs::write(dir.join("b.md"), "b2").unwrap();
    let (root, files) = scan_dir(dir, 1_000_000).unwrap();
    let mut calls = 0;
    let result = sync_sources(
        &mut store,
        &root,
        &files,
        |_| {
            calls += 1;
            Err(EmbedError::Fatal(anyhow::anyhow!("model missing")))
        },
        |_, _| {},
    );
    assert!(result.is_err());
    assert_eq!(calls, 1);
    assert_eq!(contents(&store), vec!["a1", "b1"]);
}

#[test]
fn test_legacy_documents_are_reembedded() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("a.md"), "new").unwrap();
    let key = dir
        .canonicalize()
        .unwrap()
        .join("a.md")
        .display()
        .to_string();

    let mut store = VectorStore::new(2);
    store
        .add(Document {
            id: format!("{key}:0"),
            title: None,
            content: "old".into(),
            embedding: vec![0.0, 1.0],
            metadata: HashMap::from([(META_FILE_PATH.to_string(), key.clone())]),
        })
        .unwrap();
    assert_eq!(store.source_fingerprints().unwrap()[&key], None);

    let (r, _) = sync(&mut store, dir);
    assert_eq!(r.updated, 1);
    assert_eq!(contents(&store), vec!["new"]);
}

#[test]
fn test_replace_source_rejects_bad_dimension_without_mutating() {
    let mut store = VectorStore::new(2);
    let doc = |id: &str, dim: usize| Document {
        id: id.into(),
        title: None,
        content: id.into(),
        embedding: vec![1.0; dim],
        metadata: HashMap::from([(META_FILE_PATH.to_string(), "/s".to_string())]),
    };
    store.replace_source("/s", vec![doc("ok", 2)]).unwrap();
    assert!(store.replace_source("/s", vec![doc("bad", 3)]).is_err());
    assert_eq!(contents(&store), vec!["ok"]);
}

#[test]
fn test_scan_dir_filters() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("note.md"), "x").unwrap();
    fs::write(dir.join("big.txt"), "x".repeat(100)).unwrap();
    fs::write(dir.join("photo.JPG"), b"").unwrap();
    fs::write(dir.join("memo.m4a"), b"").unwrap();
    fs::write(dir.join("ignore.bin"), b"").unwrap();
    fs::create_dir(dir.join(".obsidian")).unwrap();
    fs::write(dir.join(".obsidian/config.json"), "{}").unwrap();

    let (root, files) = scan_dir(dir, 10).unwrap();
    assert!(root.is_absolute());
    let got: Vec<(String, SourceKind)> = files
        .iter()
        .map(|f| {
            (
                f.path.file_name().unwrap().to_string_lossy().into_owned(),
                f.kind,
            )
        })
        .collect();
    assert_eq!(
        got,
        vec![
            ("memo.m4a".to_string(), SourceKind::Audio),
            ("note.md".to_string(), SourceKind::Text),
            ("photo.JPG".to_string(), SourceKind::Image),
        ]
    );
}

#[test]
fn test_collapse_fingerprints() {
    let fps = collapse_fingerprints(vec![
        ("/a", Some("h1")),
        ("/a", Some("h1")),
        ("/b", Some("h1")),
        ("/b", Some("h2")),
        ("/c", Some("h1")),
        ("/c", None),
        ("/d", Some("")),
    ]);
    assert_eq!(fps["/a"], Some("h1".to_string()));
    assert_eq!(fps["/b"], None);
    assert_eq!(fps["/c"], None);
    assert_eq!(fps["/d"], None);
}

#[test]
fn test_chunk_text_hard_splits_unpunctuated_long_paragraphs() {
    use embedding_gemma_2::indexer::chunk_text;

    let ascii = "a".repeat(1500);
    let chunks = chunk_text(&ascii, 600);
    assert_eq!(chunks.len(), 3);
    assert!(chunks.iter().all(|c| c.chars().count() <= 600));
    assert_eq!(chunks.concat(), ascii);

    let cjk = "漢".repeat(1300);
    let cjk_chunks = chunk_text(&cjk, 600);
    assert_eq!(cjk_chunks.len(), 3);
    assert!(cjk_chunks.iter().all(|c| c.chars().count() <= 600));
    assert_eq!(cjk_chunks.concat(), cjk);
}

#[cfg(unix)]
#[test]
fn test_unreadable_subdir_does_not_delete_existing_index() {
    use embedding_gemma_2::indexer::{scan_dir_checked, sync_sources_checked};
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let sub = dir.join("private");
    fs::create_dir(&sub).unwrap();
    fs::write(dir.join("root.md"), "root note").unwrap();
    fs::write(sub.join("secret.md"), "sub note").unwrap();

    let mut store = VectorStore::new(2);
    sync(&mut store, dir);
    assert_eq!(store.len(), 2);

    // Make subdir unreadable (skip assertion if running as root, which bypasses chmod 000).
    let orig = fs::metadata(&sub).unwrap().permissions();
    fs::set_permissions(&sub, fs::Permissions::from_mode(0o000)).unwrap();
    let scan = scan_dir_checked(dir, 1_000_000).unwrap();
    if !scan.unreadable.is_empty() {
        let report = sync_sources_checked(
            &mut store,
            &scan.root,
            &scan.files,
            &scan.unreadable,
            &scan.skipped,
            |f| Ok(fake_embed(f)?),
            |_, _| {},
        )
        .unwrap();
        assert_eq!(report.removed, 0);
        assert_eq!(store.len(), 2);
        assert!(!report.skipped.is_empty());
    }
    fs::set_permissions(&sub, orig).unwrap();
}

#[test]
fn test_oversized_media_preserves_existing_index() {
    use embedding_gemma_2::indexer::{scan_dir_checked, sync_sources_checked};
    use embedding_gemma_2::vision::MAX_IMAGE_FILE_BYTES;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let img = dir.join("huge.png");
    let f = fs::File::create(&img).unwrap();
    f.set_len(MAX_IMAGE_FILE_BYTES + 1).unwrap();
    drop(f);

    let key = img.canonicalize().unwrap().display().to_string();
    let mut store = VectorStore::new(2);
    store
        .add(Document {
            id: key.clone(),
            title: Some("huge.png".into()),
            content: "[Image]".into(),
            embedding: vec![1.0, 0.0],
            metadata: HashMap::from([
                (META_FILE_PATH.to_string(), key.clone()),
                (META_CONTENT_HASH.to_string(), "oldhash".into()),
            ]),
        })
        .unwrap();

    let scan = scan_dir_checked(dir, 1_000_000).unwrap();
    assert!(scan.files.is_empty());
    assert_eq!(scan.skipped.len(), 1);

    let report = sync_sources_checked(
        &mut store,
        &scan.root,
        &scan.files,
        &scan.unreadable,
        &scan.skipped,
        |_| panic!("should not embed skipped oversized media"),
        |_, _| {},
    )
    .unwrap();
    assert_eq!(report.removed, 0);
    assert_eq!(report.skipped.len(), 1);
    assert_eq!(store.len(), 1);
}

#[test]
fn test_text_grown_past_limit_preserves_existing_index() {
    use embedding_gemma_2::indexer::{scan_dir_checked, sync_sources_checked};

    let tmp = tempfile::tempdir().unwrap();
    let note = tmp.path().join("note.md");
    let mut store = VectorStore::new(2);
    let mut sync = |max_text_bytes| {
        let scan = scan_dir_checked(tmp.path(), max_text_bytes).unwrap();
        let report = sync_sources_checked(
            &mut store,
            &scan.root,
            &scan.files,
            &scan.unreadable,
            &scan.skipped,
            |f| {
                Ok(Embedded::Docs(vec![Document {
                    id: f.key(),
                    title: None,
                    content: fs::read_to_string(&f.path).unwrap(),
                    embedding: vec![1.0, 0.0],
                    metadata: HashMap::new(),
                }]))
            },
            |_, _| {},
        )
        .unwrap();
        let contents: Vec<String> = store.documents.iter().map(|d| d.content.clone()).collect();
        (report, contents)
    };

    // Exactly at the limit is still indexed.
    fs::write(&note, "x".repeat(10)).unwrap();
    let (report, _) = sync(10);
    assert_eq!(report.added, 1);

    // One byte over: keep the old document and say why the file was skipped.
    fs::write(&note, "y".repeat(11)).unwrap();
    let (report, contents) = sync(10);
    assert_eq!(report.removed, 0);
    assert_eq!(report.skipped.len(), 1);
    assert!(report.skipped[0].1.contains("text exceeds size limit"));
    assert_eq!(contents, vec!["x".repeat(10)]);

    // Raising the limit picks up the new content.
    let (report, contents) = sync(11);
    assert_eq!(report.updated, 1);
    assert_eq!(contents, vec!["y".repeat(11)]);

    // A file that is really gone is still removed.
    fs::remove_file(&note).unwrap();
    let (report, contents) = sync(11);
    assert_eq!(report.removed, 1);
    assert!(contents.is_empty());
}

#[test]
fn test_indexer_version_bumped_invalidates_v1_fingerprints() {
    use embedding_gemma_2::indexer::INDEXER_VERSION;

    assert!(
        INDEXER_VERSION.starts_with("egm-indexer-2"),
        "expected INDEXER_VERSION v2, got {INDEXER_VERSION}"
    );
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let bytes = b"long note content";
    fs::write(dir.join("a.md"), bytes).unwrap();
    let key = dir
        .canonicalize()
        .unwrap()
        .join("a.md")
        .display()
        .to_string();

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"egm-indexer-1;text-chunk=600;audio-seg=10s/1s");
    hasher.update(&[0]);
    hasher.update(bytes);
    let old_hash = hasher.finalize().to_hex().to_string();

    let mut store = VectorStore::new(2);
    store
        .add(Document {
            id: format!("{key}:0"),
            title: None,
            content: "old".into(),
            embedding: vec![0.0, 1.0],
            metadata: HashMap::from([
                (META_FILE_PATH.to_string(), key),
                (META_CONTENT_HASH.to_string(), old_hash),
            ]),
        })
        .unwrap();

    let (report, embedded) = sync(&mut store, dir);
    assert_eq!(report.updated, 1);
    assert_eq!(embedded, vec!["a.md"]);
}

#[cfg(unix)]
#[test]
fn test_store_files_are_created_with_0600_permissions() {
    use embedding_gemma_2::store::Store;
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempfile::tempdir().unwrap();
    let p1 = tmp.path().join("store_direct.json");
    VectorStore::new(2).save_to_file(&p1).unwrap();
    assert_eq!(
        fs::metadata(&p1).unwrap().permissions().mode() & 0o777,
        0o600
    );

    let p2 = tmp.path().join("store_atomic.json");
    let mut store = Store::json_open_any(p2.clone(), 2).unwrap();
    store.finish().unwrap();
    assert_eq!(
        fs::metadata(&p2).unwrap().permissions().mode() & 0o777,
        0o600
    );
}
