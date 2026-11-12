use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use crate::model::cosine_similarity;

/// Stored document with its embedding vector and metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub title: Option<String>,
    pub content: String,
    pub embedding: Vec<f32>,
    pub metadata: HashMap<String, String>,
}

/// Search match result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub id: String,
    pub title: Option<String>,
    pub content: String,
    pub score: f32,
    pub metadata: HashMap<String, String>,
}

/// In-memory vector store with JSON persistence and Top-K cosine similarity search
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

    /// Add a document to the vector store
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

    /// Perform semantic search with a query embedding. Returns an error if dimensions mismatch.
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
        scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

        scored.truncate(top_k);
        Ok(scored)
    }

    /// Save the vector store to a JSON file
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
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
        use crate::indexer::{collapse_fingerprints, META_CONTENT_HASH, META_FILE_PATH};
        Ok(collapse_fingerprints(self.documents.iter().filter_map(|d| {
            let source = d.metadata.get(META_FILE_PATH)?;
            Some((source.as_str(), d.metadata.get(META_CONTENT_HASH).map(String::as_str)))
        })))
    }

    fn replace_source(&mut self, source: &str, docs: Vec<Document>) -> Result<()> {
        // Validate before mutating, so a bad batch leaves the store unchanged.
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
        Ok(crate::search::keyword_search_docs(&self.documents, terms, limit))
    }
}
