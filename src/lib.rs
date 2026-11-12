pub mod audio;
pub mod http;
pub mod indexer;
pub mod mcp;
pub mod model;
#[cfg(feature = "pgvector")]
pub mod pg_store;
#[cfg(feature = "pgvector")]
pub mod pgpass;
pub mod search;
pub mod store;
pub mod task;
pub mod vector_store;
pub mod vision;

pub use audio::AudioEncoder;
pub use model::{
    cosine_similarity, truncate_and_normalize, AudioSegment, EmbeddingGemma, BASE_EMBEDDING_DIM,
    DEFAULT_MAX_LENGTH,
};
pub use task::TaskType;
pub use vector_store::{Document, SearchResult, VectorStore};
pub use vision::VisionEncoder;
#[cfg(feature = "pgvector")]
pub use pg_store::PgVectorStore;
