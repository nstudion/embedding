//! Hybrid search: keyword term extraction, keyword ranking, RRF fusion (no models needed).

use embedding_gemma_2::search::{
    RRF_K, SearchBackend, SearchMode, hybrid_search, keyword_match, keyword_search_docs,
    keyword_terms, min_matched_terms, rrf_fuse,
};
use embedding_gemma_2::{Document, SearchResult, VectorStore};
use std::collections::HashMap;

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

fn doc(id: &str, content: &str, embedding: Vec<f32>) -> Document {
    Document {
        id: id.into(),
        title: None,
        content: content.into(),
        embedding,
        metadata: HashMap::new(),
    }
}

#[test]
fn test_keyword_terms() {
    // CJK runs of 3+ chars → overlapping bigrams.
    assert_eq!(
        keyword_terms("咖啡豆和牛奶"),
        s(&["咖啡", "啡豆", "豆和", "和牛", "牛奶"])
    );
    // Two-char CJK runs stay whole; Latin is lowercased; punctuation splits.
    assert_eq!(keyword_terms("牙醫, PgVector!"), s(&["牙醫", "pgvector"]));
    // Script changes split runs; single chars dropped when other terms exist.
    assert_eq!(keyword_terms("Rust的trait"), s(&["rust", "trait"]));
    assert_eq!(keyword_terms("a 貓 HNSW"), s(&["hnsw"]));
    // ...but kept when they are all there is.
    assert_eq!(keyword_terms("貓"), s(&["貓"]));
    assert_eq!(keyword_terms("x"), s(&["x"]));
    // Duplicates removed; Japanese kana and Hangul count as CJK.
    assert_eq!(keyword_terms("rust RUST"), s(&["rust"]));
    assert_eq!(keyword_terms("カレー"), s(&["カレ", "レー"]));
    assert_eq!(keyword_terms("한국어"), s(&["한국", "국어"]));
    assert!(keyword_terms("  ,.!? ").is_empty());
}

#[test]
fn test_min_matched_and_match_counts() {
    assert_eq!(min_matched_terms(1), 1);
    assert_eq!(min_matched_terms(2), 1);
    assert_eq!(min_matched_terms(3), 1);
    assert_eq!(min_matched_terms(5), 2);
    assert_eq!(min_matched_terms(9), 3);
    assert_eq!(
        keyword_match("咖啡加牛奶，再一杯咖啡", &s(&["咖啡", "牛奶", "紅茶"])),
        (2, 3)
    );
}

#[test]
fn test_keyword_search_docs_ranking() {
    let docs = vec![
        doc("a", "早上喝咖啡", vec![]),
        doc("b", "咖啡豆和牛奶記得買。咖啡豆快用完了", vec![]),
        doc("c", "和牛燒肉", vec![]), // only the stray bigram 和牛 → below threshold
        doc("d", "咖啡和牛奶", vec![]),
    ];
    let terms = keyword_terms("咖啡豆和牛奶"); // 5 terms, need ≥ 2
    let ids: Vec<String> = keyword_search_docs(&docs, &terms, 10)
        .into_iter()
        .map(|r| r.id)
        .collect();
    // b: all 5; d: 咖啡, 和牛, 牛奶 = 3; a: 1 (dropped); c: 1 (dropped).
    assert_eq!(ids, vec!["b", "d"]);
    let top = &keyword_search_docs(&docs, &terms, 1)[0];
    assert_eq!(top.id, "b");
    assert!((top.score - 1.0).abs() < 1e-6);
}

#[test]
fn test_keyword_matches_title_case_insensitive() {
    let mut d = doc("t", "body text", vec![]);
    d.title = Some("PgVector Notes".into());
    let r = keyword_search_docs(&[d], &keyword_terms("pgvector"), 5);
    assert_eq!(r.len(), 1);
}

fn result(id: &str, score: f32) -> SearchResult {
    SearchResult {
        id: id.into(),
        title: None,
        content: String::new(),
        score,
        metadata: HashMap::new(),
    }
}

#[test]
fn test_rrf_fuse() {
    let vector = vec![result("a", 0.9), result("b", 0.8), result("c", 0.7)];
    let keyword = vec![result("c", 1.0), result("d", 0.5)];
    let hits = rrf_fuse(vector, keyword, 10);
    let ids: Vec<&str> = hits.iter().map(|h| h.result.id.as_str()).collect();
    // c is in both lists, so it wins; a (vector #1) ties with d? No: a = 1/61, d = 1/62.
    assert_eq!(ids, vec!["c", "a", "b", "d"]);
    let c = &hits[0];
    assert_eq!((c.vector_rank, c.keyword_rank), (Some(3), Some(1)));
    assert_eq!(c.vector_score, Some(0.7));
    assert!((c.result.score - (1.0 / (RRF_K + 3.0) + 1.0 / (RRF_K + 1.0))).abs() < 1e-7);
    assert_eq!(hits[3].vector_rank, None);
    assert_eq!(rrf_fuse(vec![result("a", 1.0)], vec![], 0).len(), 0);
}

#[test]
fn test_hybrid_search_modes_on_vector_store() {
    let mut store = VectorStore::new(2);
    store
        .add_batch(vec![
            doc("near", "something unrelated", vec![1.0, 0.0]),
            doc("kw", "記得預約牙醫", vec![0.0, 1.0]),
            doc("mid", "random words", vec![0.8, 0.6]),
        ])
        .unwrap();
    let q = [1.0f32, 0.0];

    let ids = |hits: Vec<embedding_gemma_2::search::HybridHit>| -> Vec<String> {
        hits.into_iter().map(|h| h.result.id).collect()
    };
    assert_eq!(
        ids(hybrid_search(&mut store, Some("牙醫"), Some(&q), 3, SearchMode::Vector).unwrap()),
        vec!["near", "mid", "kw"]
    );
    assert_eq!(
        ids(hybrid_search(&mut store, Some("牙醫"), None, 3, SearchMode::Keyword).unwrap()),
        vec!["kw"]
    );
    // Hybrid: kw is last by vector but first by keyword, so it beats "mid".
    let hybrid =
        ids(hybrid_search(&mut store, Some("牙醫"), Some(&q), 3, SearchMode::Hybrid).unwrap());
    assert_eq!(hybrid, vec!["kw", "near", "mid"]);
    // No usable terms (or no text, e.g. an image query) → vector ranking.
    assert_eq!(
        ids(hybrid_search(&mut store, Some("?!"), Some(&q), 3, SearchMode::Hybrid).unwrap()),
        vec!["near", "mid", "kw"]
    );
    assert_eq!(
        ids(hybrid_search(&mut store, None, Some(&q), 1, SearchMode::Keyword).unwrap()),
        vec!["near"]
    );
    // Keyword mode needs no embedding; vector mode does.
    assert!(hybrid_search(&mut store, Some("牙醫"), None, 3, SearchMode::Vector).is_err());
    // The trait is what the CLI calls.
    assert_eq!(
        SearchBackend::keyword_search(&mut store, &keyword_terms("牙醫"), 5)
            .unwrap()
            .len(),
        1
    );
}
