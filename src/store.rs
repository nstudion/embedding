//! [`Store`]: one handle over the JSON-file and pgvector backends, implementing both
//! [`IndexStore`] (incremental indexing) and [`SearchBackend`] (hybrid search).
//! Used by the CLI and the MCP server.

use anyhow::{anyhow, Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::indexer::IndexStore;
use crate::search::SearchBackend;
use crate::vector_store::{Document, SearchResult, VectorStore};
#[cfg(feature = "pgvector")]
use crate::PgVectorStore;

/// A JSON vector-store file or a pgvector table.
pub enum Store {
    Json {
        store: VectorStore,
        path: PathBuf,
        /// Modification time of `path` when last loaded or saved; used by [`Store::refresh`].
        loaded_mtime: Option<SystemTime>,
    },
    #[cfg(feature = "pgvector")]
    Pg(Box<PgVectorStore>),
}

fn mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn load_json(path: &Path) -> Result<VectorStore> {
    VectorStore::load_from_file(path)
        .map_err(|e| anyhow!("Failed to load vector store {}: {e}", path.display()))
}

impl Store {
    /// Load an existing JSON store.
    pub fn json_load(path: PathBuf) -> Result<Self> {
        let store = load_json(&path)?;
        let loaded_mtime = mtime(&path);
        Ok(Store::Json { store, path, loaded_mtime })
    }

    /// Load the JSON store at `path` if it exists (its dimension must equal `dimension`),
    /// else start empty. `reset` always starts empty.
    pub fn json_open_or_create(dimension: usize, path: PathBuf, reset: bool) -> Result<Self> {
        if reset || !path.exists() {
            return Ok(Store::Json { store: VectorStore::new(dimension), path, loaded_mtime: None });
        }
        let store = load_json(&path)?;
        if store.dimension != 0 && store.dimension != dimension {
            return Err(anyhow!(
                "{} stores {}-d vectors, but {dimension}-d was requested. Pass --dimension {} or --reset.",
                path.display(),
                store.dimension,
                store.dimension
            ));
        }
        let loaded_mtime = mtime(&path);
        Ok(Store::Json { store, path, loaded_mtime })
    }

    /// Open an existing JSON store, or create an empty one with `default_dimension`.
    pub fn json_open_any(path: PathBuf, default_dimension: usize) -> Result<Self> {
        if path.exists() {
            Self::json_load(path)
        } else {
            Self::json_open_or_create(default_dimension, path, false)
        }
    }

    /// Open an existing pgvector table, or create it with `default_dimension`.
    #[cfg(feature = "pgvector")]
    pub fn pg_open_any(url: &str, table: &str, default_dimension: usize) -> Result<Self> {
        let pg = match PgVectorStore::open(url, table) {
            Ok(pg) => pg,
            Err(_) => PgVectorStore::connect(url, table, default_dimension)?,
        };
        Ok(Store::Pg(Box::new(pg)))
    }

    pub fn describe(&self) -> String {
        match self {
            Store::Json { path, .. } => path.display().to_string(),
            #[cfg(feature = "pgvector")]
            Store::Pg(pg) => format!("pgvector table \"{}\"", pg.table()),
        }
    }

    pub fn dimension(&self) -> usize {
        match self {
            Store::Json { store, .. } => store.dimension,
            #[cfg(feature = "pgvector")]
            Store::Pg(pg) => pg.dimension(),
        }
    }

    pub fn len(&mut self) -> Result<usize> {
        match self {
            Store::Json { store, .. } => Ok(store.len()),
            #[cfg(feature = "pgvector")]
            Store::Pg(pg) => pg.len(),
        }
    }

    pub fn is_empty(&mut self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// Number of sources whose documents lack a content hash (written before incremental indexing).
    pub fn legacy_count(&mut self) -> Result<usize> {
        let fps = self.source_fingerprints()?;
        Ok(fps.values().filter(|h| h.is_none()).count())
    }

    /// Persist pending writes. JSON is written to a temp file and renamed into place, so a
    /// concurrent reader never sees a half-written file. pgvector commits per write already.
    pub fn finish(&mut self) -> Result<()> {
        match self {
            Store::Json { store, path, loaded_mtime } => {
                let file_name = path
                    .file_name()
                    .ok_or_else(|| anyhow!("Invalid store path {}", path.display()))?
                    .to_string_lossy();
                let tmp = path.with_file_name(format!(".{file_name}.tmp-{}", std::process::id()));
                store.save_to_file(&tmp)?;
                std::fs::rename(&tmp, &*path)
                    .with_context(|| format!("Failed to replace {}", path.display()))?;
                *loaded_mtime = mtime(path);
                Ok(())
            }
            #[cfg(feature = "pgvector")]
            Store::Pg(_) => Ok(()),
        }
    }

    /// Reload a JSON store if its file changed on disk since it was loaded or saved
    /// (e.g. the CLI re-indexed). Returns whether it reloaded. No-op for pgvector.
    pub fn refresh(&mut self) -> Result<bool> {
        match self {
            Store::Json { store, path, loaded_mtime } => {
                let current = mtime(path);
                if current.is_none() || current == *loaded_mtime {
                    return Ok(false);
                }
                *store = load_json(path)?;
                *loaded_mtime = current;
                Ok(true)
            }
            #[cfg(feature = "pgvector")]
            Store::Pg(_) => Ok(false),
        }
    }
}

impl SearchBackend for Store {
    fn vector_search(&mut self, query: &[f32], limit: usize) -> Result<Vec<SearchResult>> {
        match self {
            Store::Json { store, .. } => store.vector_search(query, limit),
            #[cfg(feature = "pgvector")]
            Store::Pg(pg) => pg.vector_search(query, limit),
        }
    }

    fn keyword_search(&mut self, terms: &[String], limit: usize) -> Result<Vec<SearchResult>> {
        match self {
            Store::Json { store, .. } => SearchBackend::keyword_search(store, terms, limit),
            #[cfg(feature = "pgvector")]
            Store::Pg(pg) => SearchBackend::keyword_search(pg.as_mut(), terms, limit),
        }
    }
}

impl IndexStore for Store {
    fn source_fingerprints(&mut self) -> Result<HashMap<String, Option<String>>> {
        match self {
            Store::Json { store, .. } => store.source_fingerprints(),
            #[cfg(feature = "pgvector")]
            Store::Pg(pg) => pg.source_fingerprints(),
        }
    }

    fn replace_source(&mut self, source: &str, docs: Vec<Document>) -> Result<()> {
        match self {
            Store::Json { store, .. } => store.replace_source(source, docs),
            #[cfg(feature = "pgvector")]
            Store::Pg(pg) => pg.replace_source(source, docs),
        }
    }

    fn remove_source(&mut self, source: &str) -> Result<()> {
        match self {
            Store::Json { store, .. } => store.remove_source(source),
            #[cfg(feature = "pgvector")]
            Store::Pg(pg) => pg.remove_source(source),
        }
    }
}
