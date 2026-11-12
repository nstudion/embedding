//! Hybrid search: vector similarity + keyword matching, fused with Reciprocal Rank Fusion.
//!
//! Keyword matching is designed for mixed Chinese/English notes, where there are no spaces
//! between CJK words:
//! - [`keyword_terms`] splits a query into lowercase Latin/digit words and, for CJK runs,
//!   overlapping character bigrams ("咖啡豆" → "咖啡", "啡豆").
//! - A document matches a term if the term is a substring of its lowercased
//!   `title + " " + content`. Documents are ranked by how many distinct terms they contain,
//!   then by total occurrences, and must contain at least [`min_matched_terms`] terms.
//!
//! Both stores implement [`SearchBackend`] with exactly these rules (the JSON store in
//! Rust, pgvector in SQL), and [`hybrid_search`] fuses the two rankings.

use anyhow::Result;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

use crate::vector_store::SearchResult;

/// RRF constant from Cormack et al. (2009); larger values flatten rank differences.
pub const RRF_K: f32 = 60.0;
/// Each ranking contributes this many candidates per requested result (at least
/// [`MIN_CANDIDATES`]) before fusion.
pub const CANDIDATES_PER_RESULT: usize = 4;
pub const MIN_CANDIDATES: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    /// Vector + keyword, fused with RRF.
    #[default]
    Hybrid,
    /// Embedding similarity only.
    Vector,
    /// Keyword matching only.
    Keyword,
}

/// Stores that can run both halves of a hybrid search.
pub trait SearchBackend {
    /// Top-`limit` documents by cosine similarity (`score` = cosine similarity).
    fn vector_search(&mut self, query: &[f32], limit: usize) -> Result<Vec<SearchResult>>;
    /// Top-`limit` documents by keyword match over `terms` (from [`keyword_terms`]),
    /// best first. `score` = fraction of terms matched.
    fn keyword_search(&mut self, terms: &[String], limit: usize) -> Result<Vec<SearchResult>>;
}

/// One fused result, with where it came from in each ranking (1-based ranks).
#[derive(Debug, Clone, Serialize)]
pub struct HybridHit {
    /// `score` is the fused score: the RRF sum in hybrid mode, otherwise the single
    /// ranking's own score.
    pub result: SearchResult,
    pub vector_rank: Option<usize>,
    pub vector_score: Option<f32>,
    pub keyword_rank: Option<usize>,
    /// Fraction of query terms found in the document.
    pub keyword_score: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CharClass {
    Cjk,
    Word,
    Sep,
}

fn char_class(c: char) -> CharClass {
    let cp = c as u32;
    let cjk = matches!(cp,
        0x3040..=0x30FF   // Hiragana, Katakana
        | 0x3100..=0x312F // Bopomofo
        | 0x3400..=0x4DBF // CJK Ext A
        | 0x4E00..=0x9FFF // CJK Unified
        | 0xAC00..=0xD7AF // Hangul syllables
        | 0xF900..=0xFAFF // CJK compatibility
        | 0x20000..=0x2FFFF // CJK Ext B+
    );
    if cjk {
        CharClass::Cjk
    } else if c.is_alphanumeric() {
        CharClass::Word
    } else {
        CharClass::Sep
    }
}

/// Split a query into distinct, lowercase match terms (in first-seen order).
///
/// Latin/digit runs become whole words; CJK runs of 3+ characters become overlapping
/// bigrams, shorter CJK runs are kept whole. Single-character terms are dropped unless
/// they are the only thing in the query (so "貓" still searches, but "的" in
/// "Rust 的 trait" does not).
pub fn keyword_terms(query: &str) -> Vec<String> {
    let lower = query.to_lowercase();
    let mut runs: Vec<(CharClass, Vec<char>)> = Vec::new();
    for c in lower.chars() {
        let class = char_class(c);
        match runs.last_mut() {
            Some((last, chars)) if *last == class && class != CharClass::Sep => chars.push(c),
            _ if class == CharClass::Sep => runs.push((CharClass::Sep, Vec::new())),
            _ => runs.push((class, vec![c])),
        }
    }

    let mut terms: Vec<String> = Vec::new();
    let mut singles: Vec<String> = Vec::new();
    for (class, chars) in runs.into_iter().filter(|(c, _)| *c != CharClass::Sep) {
        match (class, chars.len()) {
            (_, 0) => {}
            (_, 1) => singles.push(chars[0].to_string()),
            (CharClass::Cjk, n) if n >= 3 => {
                terms.extend(chars.windows(2).map(|w| w.iter().collect::<String>()));
            }
            _ => terms.push(chars.into_iter().collect()),
        }
    }
    if terms.is_empty() {
        terms = singles;
    }

    let mut seen = HashSet::new();
    terms.retain(|t| seen.insert(t.clone()));
    terms
}

/// Minimum number of distinct terms a document must contain to count as a keyword match:
/// a third of the terms, at least one. Filters out documents that share only a stray
/// bigram like "和牛" with a long query.
pub fn min_matched_terms(num_terms: usize) -> usize {
    num_terms.div_ceil(3).max(1)
}

/// Text that keyword matching runs against: lowercased `title + " " + content`.
pub fn keyword_haystack(title: Option<&str>, content: &str) -> String {
    format!("{} {}", title.unwrap_or(""), content).to_lowercase()
}

/// `(distinct terms found, total non-overlapping occurrences)` of `terms` in `haystack`.
pub fn keyword_match(haystack: &str, terms: &[String]) -> (usize, usize) {
    let mut matched = 0;
    let mut occurrences = 0;
    for term in terms.iter().filter(|t| !t.is_empty()) {
        let n = haystack.matches(term.as_str()).count();
        if n > 0 {
            matched += 1;
            occurrences += n;
        }
    }
    (matched, occurrences)
}

/// Run a search in the given mode. `query_text` drives the keyword half; without it
/// (image/audio queries) every mode falls back to vector search. `query_vec` may be
/// `None` only in keyword mode.
pub fn hybrid_search<B: SearchBackend + ?Sized>(
    backend: &mut B,
    query_text: Option<&str>,
    query_vec: Option<&[f32]>,
    top_k: usize,
    mode: SearchMode,
) -> Result<Vec<HybridHit>> {
    if top_k == 0 {
        return Ok(Vec::new());
    }
    let terms = query_text.map(keyword_terms).unwrap_or_default();
    let mode = if terms.is_empty() { SearchMode::Vector } else { mode };
    let need_vec = || {
        query_vec.ok_or_else(|| anyhow::anyhow!("a query embedding is required for {mode:?} search"))
    };

    match mode {
        SearchMode::Vector => Ok(backend
            .vector_search(need_vec()?, top_k)?
            .into_iter()
            .enumerate()
            .map(|(i, r)| HybridHit {
                vector_rank: Some(i + 1),
                vector_score: Some(r.score),
                keyword_rank: None,
                keyword_score: None,
                result: r,
            })
            .collect()),
        SearchMode::Keyword => Ok(backend
            .keyword_search(&terms, top_k)?
            .into_iter()
            .enumerate()
            .map(|(i, r)| HybridHit {
                vector_rank: None,
                vector_score: None,
                keyword_rank: Some(i + 1),
                keyword_score: Some(r.score),
                result: r,
            })
            .collect()),
        SearchMode::Hybrid => {
            let limit = (top_k * CANDIDATES_PER_RESULT).max(MIN_CANDIDATES);
            let vector = backend.vector_search(need_vec()?, limit)?;
            let keyword = backend.keyword_search(&terms, limit)?;
            Ok(rrf_fuse(vector, keyword, top_k))
        }
    }
}

/// Reciprocal Rank Fusion: `score(d) = Σ 1 / (RRF_K + rank)` over the rankings that
/// contain `d`. Ties keep the vector ranking's order.
pub fn rrf_fuse(
    vector: Vec<SearchResult>,
    keyword: Vec<SearchResult>,
    top_k: usize,
) -> Vec<HybridHit> {
    let mut hits: Vec<HybridHit> = Vec::with_capacity(vector.len() + keyword.len());
    let mut index: HashMap<String, usize> = HashMap::new();

    for (i, r) in vector.into_iter().enumerate() {
        index.insert(r.id.clone(), hits.len());
        hits.push(HybridHit {
            vector_rank: Some(i + 1),
            vector_score: Some(r.score),
            keyword_rank: None,
            keyword_score: None,
            result: r,
        });
    }
    for (i, r) in keyword.into_iter().enumerate() {
        match index.get(&r.id) {
            Some(&pos) => {
                hits[pos].keyword_rank = Some(i + 1);
                hits[pos].keyword_score = Some(r.score);
            }
            None => {
                index.insert(r.id.clone(), hits.len());
                hits.push(HybridHit {
                    vector_rank: None,
                    vector_score: None,
                    keyword_rank: Some(i + 1),
                    keyword_score: Some(r.score),
                    result: r,
                });
            }
        }
    }

    let rrf = |rank: Option<usize>| rank.map_or(0.0, |r| 1.0 / (RRF_K + r as f32));
    for hit in &mut hits {
        hit.result.score = rrf(hit.vector_rank) + rrf(hit.keyword_rank);
    }
    // Stable sort: equal scores keep insertion (vector-first) order.
    hits.sort_by(|a, b| b.result.score.total_cmp(&a.result.score));
    hits.truncate(top_k);
    hits
}

/// Keyword search over in-memory documents, shared by the JSON store.
pub fn keyword_search_docs<'a, I>(docs: I, terms: &[String], limit: usize) -> Vec<SearchResult>
where
    I: IntoIterator<Item = &'a crate::vector_store::Document>,
{
    if terms.is_empty() || limit == 0 {
        return Vec::new();
    }
    let min = min_matched_terms(terms.len());
    let mut scored: Vec<(usize, usize, &crate::vector_store::Document)> = docs
        .into_iter()
        .filter_map(|d| {
            let (matched, occ) = keyword_match(&keyword_haystack(d.title.as_deref(), &d.content), terms);
            (matched >= min).then_some((matched, occ, d))
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then_with(|| a.2.id.cmp(&b.2.id)));
    scored
        .into_iter()
        .take(limit)
        .map(|(matched, _, d)| SearchResult {
            id: d.id.clone(),
            title: d.title.clone(),
            content: d.content.clone(),
            score: matched as f32 / terms.len() as f32,
            metadata: d.metadata.clone(),
        })
        .collect()
}
