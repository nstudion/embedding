//! PostgreSQL + `pgvector` 後端儲存（給筆記 RAG 使用，**`nstudion-sre-agent` 不複用此表**）。
//!
//! ## 資料表結構與索引
//! ```text
//! CREATE TABLE <table> (
//!     id        TEXT PRIMARY KEY,
//!     title     TEXT,
//!     content   TEXT NOT NULL,
//!     metadata  JSONB NOT NULL DEFAULT '{}',
//!     embedding vector(<dimension>) NOT NULL
//! );
//! -- 1. 餘弦距離 HNSW 向量索引 (vector_cosine_ops)
//! -- 2. metadata->>'file_path' 表達式索引（加速增量索引依檔案路徑整批刪除）
//! -- 3. lower(title || ' ' || content) 的 pg_trgm GIN 索引（加速 3 字以上 LIKE 過濾）
//! ```
//!
//! 注意：在 `nstudion-sre-agent`（ADR-0004）中，歷史故障記憶 `incidents` 有專屬欄位
//! （`outcome`、`superseded_by`、`source`、`tsvector('simple')`）與 Go 層評分邏輯，
//! 因此只把本專案當成無狀態 Embedding 微服務，而不使用本檔的資料表。

use anyhow::{Context, Result, anyhow};
use pgvector::Vector;
use postgres::{Client, GenericClient, NoTls, Transaction};
use std::collections::HashMap;

use crate::indexer::{IndexStore, META_CONTENT_HASH, META_FILE_PATH, collapse_fingerprints};
use crate::search::{SearchBackend, min_matched_terms};
use crate::vector_store::{Document, SearchResult};

pub const DEFAULT_TABLE: &str = "embeddings";

/// 交易層級的 Advisory Lock key：序列化建表／啟用擴充 DDL，防止多連線併發跑 `CREATE ... IF NOT EXISTS` 時競態失敗。
const SETUP_LOCK_KEY: i64 = 0x6567_6d5f_7365_7475; // "egm_setu"

/// pgvector 的 `vector` 型別建立 HNSW 索引的最大維度上限。
const HNSW_MAX_DIMENSION: usize = 2000;
/// pgvector 預設的 `hnsw.ef_search`；查詢時會依 `top_k` 動態拉高，避免結果被截少。
const HNSW_DEFAULT_EF_SEARCH: usize = 40;
const HNSW_MAX_EF_SEARCH: usize = 1000;

/// 基於 PostgreSQL + `pgvector` 的向量與關鍵字儲存庫。
pub struct PgVectorStore {
    client: Client,
    table: String,
    dimension: usize,
}

impl PgVectorStore {
    /// 連線並確保資料表、HNSW 與 `pg_trgm` 索引存在；若既有資料表維度與指定不符則回傳錯誤。
    pub fn connect(url: &str, table: &str, dimension: usize) -> Result<Self> {
        Self::setup(url, table, dimension, false)
    }

    /// `connect` 與 `reset` 共用的建置流程：整段 DDL 包在單一交易並持有 `SETUP_LOCK_KEY` 鎖。
    fn setup(url: &str, table: &str, dimension: usize, drop_first: bool) -> Result<Self> {
        validate_identifier(table)?;
        if dimension == 0 {
            return Err(anyhow!("Embedding dimension must be greater than 0"));
        }

        let mut client = connect_client(url)?;
        let mut tx = client.transaction()?;
        tx.execute("SELECT pg_advisory_xact_lock($1)", &[&SETUP_LOCK_KEY])?;
        if drop_first {
            tx.batch_execute(&format!("DROP TABLE IF EXISTS \"{table}\""))
                .with_context(|| format!("Failed to drop table \"{table}\""))?;
        }
        tx.batch_execute("CREATE EXTENSION IF NOT EXISTS vector")
            .context(
                "Failed to enable the pgvector extension (is pgvector installed on the server?)",
            )?;
        tx.batch_execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
            .context("Failed to enable the pg_trgm extension (part of PostgreSQL contrib)")?;

        match existing_dimension(&mut tx, table)? {
            Some(existing) if existing != dimension => {
                return Err(anyhow!(
                    "Table \"{table}\" stores {existing}-d vectors, but {dimension}-d was requested. \
                     Use a different table or reset it."
                ));
            }
            Some(_) => {}
            None => create_table(&mut tx, table, dimension)?,
        }
        // Added after the first release, so also create it on existing tables.
        ensure_source_index(&mut tx, table)?;
        ensure_keyword_index(&mut tx, table)?;
        tx.commit()?;

        Ok(Self {
            client,
            table: table.to_string(),
            dimension,
        })
    }

    /// 連線至既有的資料表，並從 `pg_attribute.atttypmod` 自動讀取 `vector(N)` 的維度 `N`。
    pub fn open(url: &str, table: &str) -> Result<Self> {
        Self::open_if_exists(url, table)?.ok_or_else(|| {
            anyhow!(
                "Table \"{table}\" does not exist or has no embedding column. Run `index` first."
            )
        })
    }

    /// 僅在資料表已存在時回傳 `Ok(Some(store))`；資料表不存在回傳 `Ok(None)`，連線或權限錯誤會直接傳回。
    pub fn open_if_exists(url: &str, table: &str) -> Result<Option<Self>> {
        validate_identifier(table)?;
        let mut client = connect_client(url)?;
        let Some(dimension) = existing_dimension(&mut client, table)? else {
            return Ok(None);
        };

        Ok(Some(Self {
            client,
            table: table.to_string(),
            dimension,
        }))
    }

    /// Drop the table (if it exists) and recreate it empty with the given dimension.
    pub fn reset(url: &str, table: &str, dimension: usize) -> Result<Self> {
        Self::setup(url, table, dimension, true)
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn table(&self) -> &str {
        &self.table
    }

    /// Insert or update a single document (keyed by `id`).
    pub fn add(&mut self, doc: Document) -> Result<()> {
        self.add_batch(vec![doc])
    }

    /// Insert or update documents in one transaction. Existing rows with the
    /// same `id` are overwritten, so re-indexing the same files is idempotent.
    pub fn add_batch(&mut self, docs: Vec<Document>) -> Result<()> {
        if docs.is_empty() {
            return Ok(());
        }
        for doc in &docs {
            self.check_dimension("Document", &doc.id, doc.embedding.len())?;
        }
        let mut tx = self.client.transaction()?;
        upsert_docs(&mut tx, &self.table, docs)?;
        tx.commit()?;
        Ok(())
    }

    /// Number of stored documents.
    pub fn len(&mut self) -> Result<usize> {
        let row = self
            .client
            .query_one(&format!("SELECT COUNT(*) FROM \"{}\"", self.table), &[])?;
        let count: i64 = row.get(0);
        Ok(count as usize)
    }

    pub fn is_empty(&mut self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// 依餘弦相似度執行 Top-K 檢索（回傳 `1 - (embedding <=> $1)` 與記憶體版分數語意一致）。
    ///
    /// 每次查詢會在區域交易中設定 `SET LOCAL hnsw.ef_search`，確保至少能掃回 `top_k` 筆（上限 1000）。
    pub fn search(&mut self, query_embedding: &[f32], top_k: usize) -> Result<Vec<SearchResult>> {
        if top_k == 0 {
            return Ok(Vec::new());
        }
        self.check_dimension("Query", "query", query_embedding.len())?;

        let ef_search = top_k.clamp(HNSW_DEFAULT_EF_SEARCH, HNSW_MAX_EF_SEARCH);
        let sql = format!(
            "SELECT id, title, content, metadata, 1 - (embedding <=> $1) AS score \
             FROM \"{}\" ORDER BY embedding <=> $1 LIMIT $2",
            self.table
        );

        // SET LOCAL keeps the ef_search change scoped to this transaction.
        let mut tx = self.client.transaction()?;
        tx.batch_execute(&format!("SET LOCAL hnsw.ef_search = {ef_search}"))?;
        let query = Vector::from(query_embedding.to_vec());
        let rows = tx.query(&sql, &[&query, &(top_k as i64)])?;
        tx.commit()?;

        rows.iter()
            .map(|row| {
                let score: f64 = row.get("score");
                row_to_result(row, score as f32)
            })
            .collect()
    }

    /// 以 SQL 重現與 [`crate::search::keyword_search_docs`] 完全一致的關鍵字比對與排序規則。
    ///
    /// 先用 `LIKE ANY(...)` 觸發 `pg_trgm` GIN 索引過濾候選，再用 `strpos` / `replace` 精算相異詞數與出現次數。
    pub fn keyword_search(&mut self, terms: &[String], limit: usize) -> Result<Vec<SearchResult>> {
        let terms: Vec<String> = terms.iter().filter(|t| !t.is_empty()).cloned().collect();
        if terms.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let patterns: Vec<String> = terms
            .iter()
            .map(|t| format!("%{}%", escape_like(t)))
            .collect();
        let min = min_matched_terms(terms.len()) as i64;
        let sql = format!(
            "SELECT d.id, d.title, d.content, d.metadata, m.matched \
             FROM \"{table}\" AS d \
             CROSS JOIN LATERAL ( \
                 SELECT count(*) FILTER (WHERE strpos(h.doc, q.term) > 0) AS matched, \
                        coalesce(sum((length(h.doc) - length(replace(h.doc, q.term, ''))) / length(q.term)), 0) AS occ \
                 FROM unnest($1::text[]) AS q(term), \
                      (SELECT {KEYWORD_EXPR_D}) AS h(doc) \
             ) AS m \
             WHERE {KEYWORD_EXPR_D} LIKE ANY($2::text[]) AND m.matched >= $3 \
             ORDER BY m.matched DESC, m.occ DESC, d.id COLLATE \"C\" \
             LIMIT $4",
            table = self.table
        );
        let rows = self
            .client
            .query(&sql, &[&terms, &patterns, &min, &(limit as i64)])
            .context("Keyword search failed")?;
        rows.iter()
            .map(|row| {
                let matched: i64 = row.get("matched");
                row_to_result(row, matched as f32 / terms.len() as f32)
            })
            .collect()
    }

    fn check_dimension(&self, what: &str, id: &str, len: usize) -> Result<()> {
        if len != self.dimension {
            return Err(anyhow!(
                "{what} dimension mismatch for \"{id}\": table \"{}\" stores {}-d vectors, got {len}-d",
                self.table,
                self.dimension
            ));
        }
        Ok(())
    }
}

/// Connect, taking the password from the URL, `PGPASSWORD` or `~/.pgpass` (see [`crate::pgpass`]).
fn connect_client(url: &str) -> Result<Client> {
    let config = crate::pgpass::config_with_password(url)?;
    let has_password = config.get_password().is_some();
    config.connect(NoTls).map_err(|e| {
        let hint = if has_password {
            ""
        } else {
            " (no password found in the URL, PGPASSWORD or ~/.pgpass)"
        };
        anyhow::Error::new(e).context(format!("Failed to connect to PostgreSQL{hint}"))
    })
}

/// 從 PostgreSQL 系統目錄 `pg_attribute.atttypmod` 讀取 `vector(N)` 的宣告維度 `N`；表不存在回 `None`。
fn existing_dimension(client: &mut impl GenericClient, table: &str) -> Result<Option<usize>> {
    // pgvector 的 `vector(N)` 會把 N 存在 atttypmod（未指定維度則是 -1）。
    let row = client.query_opt(
        "SELECT a.atttypmod FROM pg_attribute a \
         WHERE a.attrelid = to_regclass($1) AND a.attname = 'embedding' AND NOT a.attisdropped",
        &[&format!("\"{table}\"")],
    )?;
    match row {
        None => Ok(None),
        Some(row) => {
            let typmod: i32 = row.get(0);
            if typmod <= 0 {
                Err(anyhow!(
                    "Column \"{table}\".embedding has no fixed dimension; expected vector(N)"
                ))
            } else {
                Ok(Some(typmod as usize))
            }
        }
    }
}

fn create_table(client: &mut impl GenericClient, table: &str, dimension: usize) -> Result<()> {
    let mut sql = format!(
        "CREATE TABLE IF NOT EXISTS \"{table}\" (
            id        TEXT PRIMARY KEY,
            title     TEXT,
            content   TEXT NOT NULL,
            metadata  JSONB NOT NULL DEFAULT '{{}}',
            embedding vector({dimension}) NOT NULL
        );"
    );
    if dimension <= HNSW_MAX_DIMENSION {
        sql.push_str(&format!(
            "CREATE INDEX IF NOT EXISTS \"{table}_embedding_hnsw\" \
             ON \"{table}\" USING hnsw (embedding vector_cosine_ops);"
        ));
    }
    client
        .batch_execute(&sql)
        .with_context(|| format!("Failed to create table \"{table}\""))
}

/// Upsert documents inside an open transaction.
fn upsert_docs(tx: &mut Transaction<'_>, table: &str, docs: Vec<Document>) -> Result<()> {
    if docs.is_empty() {
        return Ok(());
    }
    let sql = format!(
        "INSERT INTO \"{table}\" (id, title, content, metadata, embedding) \
         VALUES ($1, $2, $3, $4, $5) \
         ON CONFLICT (id) DO UPDATE SET \
             title = EXCLUDED.title, \
             content = EXCLUDED.content, \
             metadata = EXCLUDED.metadata, \
             embedding = EXCLUDED.embedding"
    );
    let stmt = tx.prepare(&sql)?;
    for doc in docs {
        let metadata = serde_json::to_value(&doc.metadata)?;
        let embedding = Vector::from(doc.embedding);
        tx.execute(
            &stmt,
            &[&doc.id, &doc.title, &doc.content, &metadata, &embedding],
        )
        .with_context(|| format!("Failed to upsert document \"{}\"", doc.id))?;
    }
    Ok(())
}

/// Text that keyword search matches against; must stay identical to the indexed expression.
const KEYWORD_EXPR: &str = "lower(coalesce(title, '') || ' ' || content)";
/// [`KEYWORD_EXPR`] qualified with the `d` table alias used in `keyword_search`.
const KEYWORD_EXPR_D: &str = "lower(coalesce(d.title, '') || ' ' || d.content)";

/// Trigram GIN index that lets `keyword_search`'s `LIKE` filter skip a full scan.
fn ensure_keyword_index(client: &mut impl GenericClient, table: &str) -> Result<()> {
    client
        .batch_execute(&format!(
            "CREATE INDEX IF NOT EXISTS \"{table}_text_trgm\" \
             ON \"{table}\" USING gin (({KEYWORD_EXPR}) gin_trgm_ops)"
        ))
        .with_context(|| format!("Failed to create keyword index on \"{table}\""))
}

/// Escape `%`, `_` and `\` so a term matches literally inside a LIKE pattern.
fn escape_like(term: &str) -> String {
    let mut out = String::with_capacity(term.len());
    for c in term.chars() {
        if matches!(c, '%' | '_' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

fn row_to_result(row: &postgres::Row, score: f32) -> Result<SearchResult> {
    let metadata: serde_json::Value = row.get("metadata");
    let metadata: HashMap<String, String> = serde_json::from_value(metadata)
        .context("metadata column is not a string-to-string JSON object")?;
    Ok(SearchResult {
        id: row.get("id"),
        title: row.get("title"),
        content: row.get("content"),
        score,
        metadata,
    })
}

impl SearchBackend for PgVectorStore {
    fn vector_search(&mut self, query: &[f32], limit: usize) -> Result<Vec<SearchResult>> {
        self.search(query, limit)
    }

    fn keyword_search(&mut self, terms: &[String], limit: usize) -> Result<Vec<SearchResult>> {
        PgVectorStore::keyword_search(self, terms, limit)
    }
}

/// Expression index for per-source lookups and deletes used by incremental indexing.
fn ensure_source_index(client: &mut impl GenericClient, table: &str) -> Result<()> {
    client
        .batch_execute(&format!(
            "CREATE INDEX IF NOT EXISTS \"{table}_file_path\" \
             ON \"{table}\" ((metadata->>'{META_FILE_PATH}'))"
        ))
        .with_context(|| format!("Failed to create source index on \"{table}\""))
}

impl IndexStore for PgVectorStore {
    fn source_fingerprints(&mut self) -> Result<HashMap<String, Option<String>>> {
        let rows = self.client.query(
            &format!(
                "SELECT DISTINCT metadata->>'{META_FILE_PATH}', metadata->>'{META_CONTENT_HASH}' \
                 FROM \"{}\" WHERE metadata ? '{META_FILE_PATH}'",
                self.table
            ),
            &[],
        )?;
        let pairs: Vec<(String, Option<String>)> =
            rows.iter().map(|r| (r.get(0), r.get(1))).collect();
        Ok(collapse_fingerprints(
            pairs.iter().map(|(s, h)| (s.as_str(), h.as_deref())),
        ))
    }

    fn replace_source(&mut self, source: &str, docs: Vec<Document>) -> Result<()> {
        for doc in &docs {
            self.check_dimension("Document", &doc.id, doc.embedding.len())?;
        }
        let mut tx = self.client.transaction()?;
        tx.execute(
            &format!(
                "DELETE FROM \"{}\" WHERE metadata->>'{META_FILE_PATH}' = $1",
                self.table
            ),
            &[&source],
        )?;
        upsert_docs(&mut tx, &self.table, docs)?;
        tx.commit()?;
        Ok(())
    }

    fn remove_source(&mut self, source: &str) -> Result<()> {
        self.client.execute(
            &format!(
                "DELETE FROM \"{}\" WHERE metadata->>'{META_FILE_PATH}' = $1",
                self.table
            ),
            &[&source],
        )?;
        Ok(())
    }
}

/// PostgreSQL 識別字上限為 63 bytes，此處限制表名最長 48 字元以保留索引名稱後綴空間（如 `_embedding_hnsw`）。
pub const MAX_TABLE_NAME_LEN: usize = 48;

/// 因表名會直接內插進 SQL，強制驗證僅允許英數字與底線且不可數字開頭（防 SQL injection）。
pub fn validate_identifier(name: &str) -> Result<()> {
    let mut chars = name.chars();
    let valid_start = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    let valid_rest = chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if valid_start && valid_rest && name.len() <= MAX_TABLE_NAME_LEN {
        Ok(())
    } else {
        Err(anyhow!(
            "Invalid table name \"{name}\": use letters, digits and underscores (max {MAX_TABLE_NAME_LEN} chars), not starting with a digit"
        ))
    }
}
