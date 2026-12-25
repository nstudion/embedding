//! 混合檢索（Hybrid Search）：向量語意相似度 + 關鍵字比對，並以 RRF（Reciprocal Rank Fusion）合併排名。
//!
//! ## 專為中英混排筆記設計的關鍵字規則
//! 中文沒有空白分詞，因此本模組採用與 `pg_store.rs` 完全對齊的雙向規則：
//! - `keyword_terms`：英文／數字保留完整小寫單字；連續 3 字以上的中日韓（CJK）字元
//!   切成重疊雙字詞（例如 `"咖啡豆"` → `"咖啡"`, `"啡豆"`）。
//! - 子字串比對：在轉小寫後的 `title + " " + content` 搜尋，至少須命中 `min_matched_terms`
//!   （總詞數的三分之一，最少 1 詞）才算合格，再依「命中詞數 → 總出現次數 → 文件 ID」排序。
//!
//! `VectorStore`（Rust 記憶體）與 `PgVectorStore`（PostgreSQL SQL）皆實作 `SearchBackend`
//! 並保證產生完全一致的關鍵字排序（見 `tests/pg_store_tests.rs`）。

use anyhow::Result;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

use crate::vector_store::SearchResult;

/// RRF 平滑常數（Cormack et al., 2009）：數值越大，前後名次的分數差距越平緩。
pub const RRF_K: f32 = 60.0;
/// 混合模式融合前，向量與關鍵字各自至少拉取 `max(top_k * 4, 40)` 筆候選集，避免漏掉跨榜單高分文件。
pub const CANDIDATES_PER_RESULT: usize = 4;
pub const MIN_CANDIDATES: usize = 40;

/// 檢索模式選項。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    /// 向量 + 關鍵字混合檢索（預設）。
    #[default]
    Hybrid,
    /// 純語意向量相似度搜尋。
    Vector,
    /// 純關鍵字子字串比對（不需載入 ONNX 模型）。
    Keyword,
}

/// 支援同時執行向量檢索與關鍵字檢索的後端介面（由 `VectorStore`、`PgVectorStore`、`Store` 實作）。
pub trait SearchBackend {
    /// 依餘弦相似度回傳前 `limit` 筆（`score` 為餘弦相似度）。
    fn vector_search(&mut self, query: &[f32], limit: usize) -> Result<Vec<SearchResult>>;
    /// 依關鍵字命中規則回傳前 `limit` 筆（`score` 為命中詞數比例）。
    fn keyword_search(&mut self, terms: &[String], limit: usize) -> Result<Vec<SearchResult>>;
}

/// 單筆融合檢索結果，附帶來源追蹤資訊（1-based 排名與原始分數）。
#[derive(Debug, Clone, Serialize)]
pub struct HybridHit {
    /// 最終排序分數：Hybrid 模式為 RRF 加總，單模模式為該榜單自身分數。
    pub result: SearchResult,
    pub vector_rank: Option<usize>,
    pub vector_score: Option<f32>,
    pub keyword_rank: Option<usize>,
    /// 命中的查詢詞比例（`matched_terms / total_terms`）。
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

/// 將查詢字串拆解為去重後的小寫關鍵字清單（保留首次出現順序）。
///
/// - 英文／數字連續段落保留完整單字。
/// - 連續 3 字以上的中日韓（CJK）字元切成重疊 bi-gram；2 字詞保留原樣。
/// - 單字元詞（例如 `"的"`）預設丟棄，除非整句找不到任何多字詞（例如只搜 `"貓"` 時仍可查）。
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

/// 最少必須命中的相異關鍵字數：總詞數的三分之一（無條件進位，至少 1 詞）。
/// 用於過濾只因單一常見 bi-gram（例如 `"和牛"`）而誤中的無關長文。
pub fn min_matched_terms(num_terms: usize) -> usize {
    num_terms.div_ceil(3).max(1)
}

/// 組合關鍵字搜尋用的目標字串（小寫 `title + " " + content`）。
pub fn keyword_haystack(title: Option<&str>, content: &str) -> String {
    format!("{} {}", title.unwrap_or(""), content).to_lowercase()
}

/// 計算 `terms` 在 `haystack` 中的 `(相異命中詞數, 非重疊總出現次數)`。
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

/// 依指定模式執行檢索；若查詢沒有可用關鍵字（例如圖片／音訊查詢），會自動退回純向量檢索。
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
    let mode = if terms.is_empty() {
        SearchMode::Vector
    } else {
        mode
    };
    let need_vec = || {
        query_vec
            .ok_or_else(|| anyhow::anyhow!("a query embedding is required for {mode:?} search"))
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

/// 執行 Reciprocal Rank Fusion：`score(d) = Σ 1 / (RRF_K + rank)`（僅加總有出現該文件的榜單）。
///
/// 同分時維持向量榜單優先順序（stable sort）。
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

/// 對記憶體內的文件集合執行關鍵字搜尋（規則必須與 `PgVectorStore::keyword_search` 完全一致）。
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
            let (matched, occ) =
                keyword_match(&keyword_haystack(d.title.as_deref(), &d.content), terms);
            (matched >= min).then_some((matched, occ, d))
        })
        .collect();
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(b.1.cmp(&a.1))
            .then_with(|| a.2.id.cmp(&b.2.id))
    });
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
