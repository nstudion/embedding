//! pgvector backend tests.
//!
//! The database tests run only when `PGVECTOR_TEST_URL` is set, e.g.
//! `PGVECTOR_TEST_URL=postgres://localhost/postgres cargo test --test pg_store_tests`.
//! They create and drop their own tables.
#![cfg(feature = "pgvector")]

use embedding_gemma_2::indexer::{IndexStore, META_CONTENT_HASH, META_FILE_PATH};
use embedding_gemma_2::pg_store::validate_identifier;
use embedding_gemma_2::{Document, PgVectorStore};
use std::collections::HashMap;
use std::f32::consts::FRAC_1_SQRT_2;

fn test_url() -> Option<String> {
    std::env::var("PGVECTOR_TEST_URL").ok()
}

fn doc(id: &str, embedding: Vec<f32>, modality: &str) -> Document {
    let mut metadata = HashMap::new();
    metadata.insert("modality".to_string(), modality.to_string());
    Document {
        id: id.to_string(),
        title: Some(format!("title {id}")),
        content: format!("content {id}"),
        embedding,
        metadata,
    }
}

#[test]
fn test_validate_identifier() {
    assert!(validate_identifier("embeddings").is_ok());
    assert!(validate_identifier("_docs_768").is_ok());
    assert!(validate_identifier("").is_err());
    assert!(validate_identifier("1table").is_err());
    assert!(validate_identifier("bad-name").is_err());
    assert!(validate_identifier("x\"; DROP TABLE y; --").is_err());
    assert!(validate_identifier(&"a".repeat(48)).is_ok());
    assert!(validate_identifier(&"a".repeat(49)).is_err());
}

#[test]
fn test_pg_roundtrip_search_and_upsert() {
    let Some(url) = test_url() else {
        eprintln!("skipping: PGVECTOR_TEST_URL not set");
        return;
    };
    let table = "egm_test_roundtrip";
    let mut store = PgVectorStore::reset(&url, table, 4).unwrap();
    assert!(store.is_empty().unwrap());

    store
        .add_batch(vec![
            doc("a", vec![1.0, 0.0, 0.0, 0.0], "text"),
            doc("b", vec![0.0, 1.0, 0.0, 0.0], "image"),
            doc("c", vec![FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0, 0.0], "audio"),
        ])
        .unwrap();
    assert_eq!(store.len().unwrap(), 3);

    let results = store.search(&[1.0, 0.0, 0.0, 0.0], 2).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].id, "a");
    assert!((results[0].score - 1.0).abs() < 1e-5);
    assert_eq!(results[1].id, "c");
    assert!((results[1].score - FRAC_1_SQRT_2).abs() < 1e-5);
    assert_eq!(results[0].metadata.get("modality").unwrap(), "text");
    assert_eq!(results[0].title.as_deref(), Some("title a"));

    // Re-adding the same id overwrites instead of duplicating.
    store
        .add(doc("a", vec![0.0, 0.0, 1.0, 0.0], "text"))
        .unwrap();
    assert_eq!(store.len().unwrap(), 3);
    let results = store.search(&[0.0, 0.0, 1.0, 0.0], 1).unwrap();
    assert_eq!(results[0].id, "a");

    // open() reads the dimension back from the column type.
    let mut reopened = PgVectorStore::open(&url, table).unwrap();
    assert_eq!(reopened.dimension(), 4);
    assert_eq!(reopened.len().unwrap(), 3);

    PgVectorStore::reset(&url, table, 4).unwrap();
}

#[test]
fn test_pg_dimension_mismatch() {
    let Some(url) = test_url() else {
        eprintln!("skipping: PGVECTOR_TEST_URL not set");
        return;
    };
    let table = "egm_test_dims";
    let mut store = PgVectorStore::reset(&url, table, 3).unwrap();

    assert!(store.add(doc("x", vec![1.0, 0.0], "text")).is_err());
    assert!(store.search(&[1.0, 0.0], 1).is_err());
    // Connecting with a different dimension to an existing table fails.
    assert!(PgVectorStore::connect(&url, table, 8).is_err());

    PgVectorStore::reset(&url, table, 3).unwrap();
}

#[test]
fn test_pg_index_store_sources() {
    let Some(url) = test_url() else {
        eprintln!("skipping: PGVECTOR_TEST_URL not set");
        return;
    };
    let table = "egm_test_sources";
    let mut store = PgVectorStore::reset(&url, table, 2).unwrap();
    let src_doc = |id: &str, source: &str, hash: Option<&str>| {
        let mut metadata = HashMap::from([(META_FILE_PATH.to_string(), source.to_string())]);
        if let Some(h) = hash {
            metadata.insert(META_CONTENT_HASH.to_string(), h.to_string());
        }
        Document {
            id: id.to_string(),
            title: None,
            content: id.to_string(),
            embedding: vec![1.0, 0.0],
            metadata,
        }
    };

    store
        .replace_source(
            "/n/a.md",
            vec![
                src_doc("a:0", "/n/a.md", Some("h1")),
                src_doc("a:1", "/n/a.md", Some("h1")),
            ],
        )
        .unwrap();
    store
        .replace_source("/n/b.md", vec![src_doc("b:0", "/n/b.md", None)])
        .unwrap();
    let fps = store.source_fingerprints().unwrap();
    assert_eq!(fps["/n/a.md"], Some("h1".to_string()));
    assert_eq!(fps["/n/b.md"], None);

    // Replacing with fewer documents drops the stale ones.
    store
        .replace_source("/n/a.md", vec![src_doc("a:0", "/n/a.md", Some("h2"))])
        .unwrap();
    assert_eq!(store.len().unwrap(), 2);
    assert_eq!(
        store.source_fingerprints().unwrap()["/n/a.md"],
        Some("h2".to_string())
    );

    // A dimension error rolls the whole replace back.
    let mut bad = src_doc("a:9", "/n/a.md", Some("h3"));
    bad.embedding = vec![1.0; 3];
    assert!(store.replace_source("/n/a.md", vec![bad]).is_err());
    assert_eq!(store.len().unwrap(), 2);

    store.remove_source("/n/b.md").unwrap();
    assert_eq!(store.len().unwrap(), 1);

    PgVectorStore::reset(&url, table, 2).unwrap();
}

#[test]
fn test_pg_keyword_search_matches_json_store() {
    use embedding_gemma_2::VectorStore;
    use embedding_gemma_2::search::{SearchBackend, keyword_terms};
    let Some(url) = test_url() else {
        eprintln!("skipping: PGVECTOR_TEST_URL not set");
        return;
    };
    let table = "egm_test_keyword";
    let mut pg = PgVectorStore::reset(&url, table, 2).unwrap();
    let mut json = VectorStore::new(2);
    let mk = |id: &str, title: Option<&str>, content: &str| Document {
        id: id.into(),
        title: title.map(str::to_string),
        content: content.into(),
        embedding: vec![1.0, 0.0],
        metadata: HashMap::new(),
    };
    let docs = vec![
        mk("a", None, "早上喝咖啡"),
        mk("b", None, "咖啡豆和牛奶記得買。咖啡豆快用完了"),
        mk("c", None, "和牛燒肉"),
        mk("d", Some("購物"), "咖啡和牛奶"),
        mk("e", Some("PgVector 筆記"), "100% literal_under\\score"),
        mk("f", None, "pgvector and pg_trgm"),
    ];
    pg.add_batch(docs.clone()).unwrap();
    json.add_batch(docs).unwrap();

    for q in [
        "咖啡豆和牛奶",
        "pgvector",
        "100%",
        "literal_under",
        "under\\score",
        "牙醫",
        "購物 牛奶",
    ] {
        let terms = keyword_terms(q);
        let from_pg: Vec<(String, f32)> = SearchBackend::keyword_search(&mut pg, &terms, 10)
            .unwrap()
            .into_iter()
            .map(|r| (r.id, r.score))
            .collect();
        let from_json: Vec<(String, f32)> = SearchBackend::keyword_search(&mut json, &terms, 10)
            .unwrap()
            .into_iter()
            .map(|r| (r.id, r.score))
            .collect();
        assert_eq!(from_pg, from_json, "query {q:?}");
    }
    // LIKE wildcards in terms are literal: "100%" must not match everything.
    let hits = SearchBackend::keyword_search(&mut pg, &keyword_terms("100%"), 10).unwrap();
    assert_eq!(
        hits.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
        vec!["e"]
    );

    PgVectorStore::reset(&url, table, 2).unwrap();
}
