//! `Store` 統一門面：封裝本機 JSON 檔案與 PostgreSQL `pgvector` 兩種後端。
//!
//! 同時實作 `IndexStore`（增量索引）與 `SearchBackend`（混合檢索），
//! 讓上層 CLI、MCP server 與 REST API（Full 模式）不必關心底層儲存型態。
//!
//! - **原子寫入**：JSON 模式在 `Store::finish` 時先寫同目錄暫存檔（`0o600`）並 `sync_all()` 後再 `rename`，避免讀取端讀到寫一半的檔案。
//! - **跨進程同步**：JSON 模式在 `Store::refresh` 會比對檔案 `mtime`，若外部 CLI 剛更新過索引即自動重載。

use anyhow::{Context, Result, anyhow};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

#[cfg(feature = "pgvector")]
use crate::PgVectorStore;
use crate::indexer::IndexStore;
use crate::search::SearchBackend;
use crate::vector_store::{Document, SearchResult, VectorStore};

/// 統一封裝 JSON 向量檔或 `pgvector` 資料表的後端枚舉。
pub enum Store {
    Json {
        store: VectorStore,
        path: PathBuf,
        /// 上次載入或寫入時檔案的最後修改時間（mtime），供 [`Store::refresh`] 判斷是否需重載。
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
        Ok(Store::Json {
            store,
            path,
            loaded_mtime,
        })
    }

    /// Load the JSON store at `path` if it exists (its dimension must equal `dimension`),
    /// else start empty. `reset` always starts empty.
    pub fn json_open_or_create(dimension: usize, path: PathBuf, reset: bool) -> Result<Self> {
        if reset || !path.exists() {
            return Ok(Store::Json {
                store: VectorStore::new(dimension),
                path,
                loaded_mtime: None,
            });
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
        Ok(Store::Json {
            store,
            path,
            loaded_mtime,
        })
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
        let pg = match PgVectorStore::open_if_exists(url, table)? {
            Some(pg) => pg,
            None => PgVectorStore::connect(url, table, default_dimension)?,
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

    /// 統計尚未寫入 `content_hash`（由舊版建立）的來源檔案數量，提醒使用者下次同步會重新編碼。
    pub fn legacy_count(&mut self) -> Result<usize> {
        let fps = self.source_fingerprints()?;
        Ok(fps.values().filter(|h| h.is_none()).count())
    }

    /// 將待寫入的變更持久化：JSON 採「寫同目錄隨機暫存檔（`0o600`）+ `sync_all()` + 原子 `persist`」，避免讀寫併發損壞；pgvector 寫入時已直接 commit。
    pub fn finish(&mut self) -> Result<()> {
        match self {
            Store::Json {
                store,
                path,
                loaded_mtime,
            } => {
                use std::io::Write;
                let parent = path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
                let mut tmp = tempfile::Builder::new()
                    .prefix(".egm-store-")
                    .suffix(".tmp")
                    .tempfile_in(parent)
                    .with_context(|| {
                        format!("Failed to create temp file in {}", parent.display())
                    })?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    tmp.as_file()
                        .set_permissions(std::fs::Permissions::from_mode(0o600))
                        .with_context(|| "Failed to set temp store permissions to 0600")?;
                }
                {
                    let mut writer = std::io::BufWriter::new(tmp.as_file_mut());
                    serde_json::to_writer(&mut writer, store)?;
                    writer.flush()?;
                }
                tmp.as_file().sync_all()?;
                tmp.persist(&*path)
                    .map_err(|e| anyhow::Error::new(e.error))
                    .with_context(|| format!("Failed to replace {}", path.display()))?;
                *loaded_mtime = mtime(path);
                Ok(())
            }
            #[cfg(feature = "pgvector")]
            Store::Pg(_) => Ok(()),
        }
    }

    /// 若磁碟上的 JSON 檔 mtime 已變動（例如外部 CLI 剛重新索引），則自動重新載入；pgvector 為 no-op。
    pub fn refresh(&mut self) -> Result<bool> {
        match self {
            Store::Json {
                store,
                path,
                loaded_mtime,
            } => {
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
