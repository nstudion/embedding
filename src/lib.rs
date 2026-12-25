//! `embedding-gemma-2` 函式庫入口與程式碼導讀路線圖。
//!
//! 本專案基於 **Rust + ONNX Runtime (`ort`)** 實作 Google DeepMind **EmbeddingGemma 2**
//! （768 維多模態統一向量空間 + Matryoshka 彈性維度截斷），同時提供兩大能力：
//! 1. **無狀態文字向量微服務**（`--embed-only`，`POST /v1/embed`），供 `nstudion-sre-agent` 呼叫。
//! 2. **多模態筆記 RAG / MCP / CLI 工具組**（文字、圖片、音訊索引與混合檢索）。
//!
//! ## 程式碼導讀路線圖（Reading Roadmap）
//!
//! ```text
//! 路線 A — 核心推論與 nstudion-sre-agent 熱路徑（建議明天先讀這 6 支）
//!   lib.rs ─▶ task.rs (官方任務前綴)
//!         ─▶ model.rs (ONNX 推論引擎、text-only 載入、MRL 截斷)
//!         ─▶ mcp.rs   (先看 Embedder trait 與 ModelEmbedder)
//!         ─▶ http.rs  (REST API、POST /v1/embed、四層安全檢查)
//!         ─▶ main.rs  (CLI 參數與 api --embed-only 啟動流程)
//!
//! 路線 B — 多模態前處理與編碼器（選讀）
//!   vision.rs (圖片縮放、16x16 patch 切割、VisionEncoder)
//!   audio.rs  (16kHz 單聲道解碼、STFT / Mel 頻譜、分段視窗、AudioEncoder)
//!
//! 路線 C — 筆記 RAG、pgvector 儲存與混合檢索（選讀，nstudion-sre-agent 不使用這層）
//!   vector_store.rs (純記憶體 JSON 向量庫)
//!   pgpass.rs       (libpq 規範密碼解析)
//!   pg_store.rs     (PostgreSQL + pgvector HNSW + pg_trgm 儲存)
//!   store.rs        (JSON / pgvector 統一門面與 mtime 熱重載)
//!   indexer.rs      (BLAKE3 增量掃描與切塊)
//!   search.rs       (CJK bi-gram 關鍵字 + RRF 混合檢索)
//!   mcp.rs          (完整 stdio JSON-RPC MCP 伺服器)
//! ```

/// 音訊前處理（STFT / Mel 頻譜）與 `AudioEncoder`。
pub mod audio;
/// 本機 REST API（含 `POST /v1/embed` 與 `EmbedOnly` 無狀態模式）。
pub mod http;
/// 目錄掃描、文字切塊與 BLAKE3 增量索引同步。
pub mod indexer;
/// stdio MCP 伺服器實作與共用的 `Embedder` / `ModelEmbedder` 抽象層。
pub mod mcp;
/// `EmbeddingGemma` 核心推論引擎（ONNX Runtime session、MRL 截斷與相似度）。
pub mod model;
/// PostgreSQL + `pgvector` 後端儲存（可由 cargo feature `pgvector` 開關）。
#[cfg(feature = "pgvector")]
pub mod pg_store;
/// 相容 `libpq` 規範的資料庫密碼解析（`PGPASSWORD` / `PGPASSFILE` / `~/.pgpass`）。
#[cfg(feature = "pgvector")]
pub mod pgpass;
/// 向量 + 關鍵字（CJK bi-gram）RRF 混合檢索演算法。
pub mod search;
/// 統一封裝 JSON 檔案與 PostgreSQL 後端的 `Store` 門面。
pub mod store;
/// EmbeddingGemma 2 官方非對稱檢索任務前綴（`search-query`、`document` 等）。
pub mod task;
/// 輕量純記憶體 + JSON 檔案向量儲存庫。
pub mod vector_store;
/// 影像前處理（Catmull-Rom 縮放、16x16 patch）與 `VisionEncoder`。
pub mod vision;

// ── 對外便利 re-export（供 binary 與外部 crate 直接引用）────────────────────────
pub use audio::AudioEncoder;
pub use model::{
    AudioSegment, BASE_EMBEDDING_DIM, DEFAULT_MAX_LENGTH, EmbeddingGemma, MODEL_ID, ModelOptions,
    TokenLimitExceeded, cosine_similarity, sanitize_multimodal_tokens, truncate_and_normalize,
};
#[cfg(feature = "pgvector")]
pub use pg_store::PgVectorStore;
pub use task::TaskType;
pub use vector_store::{Document, SearchResult, VectorStore};
pub use vision::VisionEncoder;
