//! 輕量純記憶體向量儲存庫（JSON 檔案持久化），支援暴力 Top-K 餘弦相似度檢索。
//!
//! 實作 [`crate::indexer::IndexStore`]（增量替換／刪除）與 [`crate::search::SearchBackend`]
//! （向量 + 關鍵字檢索），適合作為本機單機測試與小型筆記庫的零依賴後端。

use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use crate::model::cosine_similarity;

/// 寫入向量庫的單筆文件／片段（包含 ID、內文、嵌入向量與中繼資料）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub title: Option<String>,
    pub content: String,
    pub embedding: Vec<f32>,
    pub metadata: HashMap<String, String>,
}

/// 單筆檢索命中結果（`score` 在純向量模式為餘弦相似度，在混合模式為 RRF 融合分數）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub id: String,
    pub title: Option<String>,
    pub content: String,
    pub score: f32,
    pub metadata: HashMap<String, String>,
}

/// 純記憶體向量庫，採線性掃描計算餘弦相似度並可整個序列化為 `vector_store.json`。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VectorStore {
    pub dimension: usize,
    pub documents: Vec<Document>,
}

impl VectorStore {
    pub fn new(dimension: usize) -> Self {
        Self {
            dimension,
            documents: Vec::new(),
        }
    }

    /// 新增單筆文件（若尚未鎖定維度則由第一筆向量自動推斷，之後強制檢查維度一致）。
    pub fn add(&mut self, doc: Document) -> Result<()> {
        if self.dimension == 0 {
            self.dimension = doc.embedding.len();
        } else if doc.embedding.len() != self.dimension {
            return Err(anyhow!(
                "Vector dimension mismatch: store expects {}, but document has {}",
                self.dimension,
                doc.embedding.len()
            ));
        }
        self.documents.push(doc);
        Ok(())
    }

    /// Add multiple documents at once
    pub fn add_batch(&mut self, docs: Vec<Document>) -> Result<()> {
        for doc in docs {
            self.add(doc)?;
        }
        Ok(())
    }

    /// Number of indexed documents
    pub fn len(&self) -> usize {
        self.documents.len()
    }

    /// Check if vector store is empty
    pub fn is_empty(&self) -> bool {
        self.documents.is_empty()
    }

    /// 以暴力掃描計算查詢向量與庫內所有文件的餘弦相似度並回傳前 `top_k` 筆。
    pub fn search(&self, query_embedding: &[f32], top_k: usize) -> Result<Vec<SearchResult>> {
        if self.documents.is_empty() {
            return Ok(Vec::new());
        }

        if query_embedding.len() != self.dimension {
            return Err(anyhow!(
                "Query dimension mismatch: vector store is configured for {}-d vectors, but query vector has {}-d. Please specify the matching dimension flag.",
                self.dimension,
                query_embedding.len()
            ));
        }

        let mut scored: Vec<SearchResult> = self
            .documents
            .iter()
            .filter_map(|doc| {
                let score = cosine_similarity(query_embedding, &doc.embedding).ok()?;
                Some(SearchResult {
                    id: doc.id.clone(),
                    title: doc.title.clone(),
                    content: doc.content.clone(),
                    score,
                    metadata: doc.metadata.clone(),
                })
            })
            .collect();

        // Sort descending by similarity score
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        scored.truncate(top_k);
        Ok(scored)
    }

    /// Save the vector store to a JSON file (restricted to mode `0600` on Unix).
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let path = path.as_ref();
        #[cfg(unix)]
        let file = {
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            let f = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(path)?;
            f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
            f
        };
        #[cfg(not(unix))]
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        serde_json::to_writer(writer, self)?;
        Ok(())
    }

    /// Load the vector store from a JSON file
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let store = serde_json::from_reader(reader)?;
        Ok(store)
    }
}

impl crate::indexer::IndexStore for VectorStore {
    fn source_fingerprints(&mut self) -> Result<HashMap<String, Option<String>>> {
        use crate::indexer::{META_CONTENT_HASH, META_FILE_PATH, collapse_fingerprints};
        Ok(collapse_fingerprints(self.documents.iter().filter_map(
            |d| {
                let source = d.metadata.get(META_FILE_PATH)?;
                Some((
                    source.as_str(),
                    d.metadata.get(META_CONTENT_HASH).map(String::as_str),
                ))
            },
        )))
    }

    fn replace_source(&mut self, source: &str, docs: Vec<Document>) -> Result<()> {
        // 先驗證整批維度，再刪除舊片段，確保驗證失敗時不會破壞既有資料。
        let expected = if self.dimension == 0 {
            docs.first().map_or(0, |d| d.embedding.len())
        } else {
            self.dimension
        };
        if let Some(bad) = docs.iter().find(|d| d.embedding.len() != expected) {
            return Err(anyhow!(
                "Vector dimension mismatch: store expects {expected}, but document \"{}\" has {}",
                bad.id,
                bad.embedding.len()
            ));
        }
        self.remove_source(source)?;
        self.add_batch(docs)
    }

    fn remove_source(&mut self, source: &str) -> Result<()> {
        let key = crate::indexer::META_FILE_PATH;
        self.documents
            .retain(|d| d.metadata.get(key).map(String::as_str) != Some(source));
        Ok(())
    }
}

impl crate::search::SearchBackend for VectorStore {
    fn vector_search(&mut self, query: &[f32], limit: usize) -> Result<Vec<SearchResult>> {
        self.search(query, limit)
    }

    fn keyword_search(&mut self, terms: &[String], limit: usize) -> Result<Vec<SearchResult>> {
        Ok(crate::search::keyword_search_docs(
            &self.documents,
            terms,
            limit,
        ))
    }
}
