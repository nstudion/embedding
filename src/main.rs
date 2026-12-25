//! `embedding-gemma-2` 命令列入口（基於 `clap`）。
//!
//! ## 子命令與對應底層模組對照表
//! - `embed`：單筆文字／圖片／音訊轉向量（[`EmbeddingGemma`]）
//! - `similarity`：自動判斷文字／圖片／音訊並計算跨模態餘弦相似度（[`cosine_similarity`]）
//! - `index`：掃描目錄並透過 BLAKE3 指紋增量同步至 JSON 或 pgvector（[`indexer`] + [`store`]）
//! - `search`：混合／向量／關鍵字搜尋（[`search::hybrid_search`]）
//! - `serve`：啟動 stdio JSON-RPC MCP 伺服器（[`mcp::McpServer`]）
//! - `api`：啟動 HTTP REST API，支援完整模式與 `--embed-only` 無狀態模式（[`http::ApiServer`]）
//! - `interactive`：常駐記憶體的互動式測試 REPL
//! - `benchmark`：評測本機推論延遲與 QPS
//!
//! 注意：所有啟動橫幅皆用 `eprintln!` 輸出至 `stderr`，確保 `serve` 模式的 `stdout` 保持純淨 JSON-RPC。

use anyhow::{Result, anyhow};
use clap::{Parser, Subcommand};
use colored::Colorize;
use indicatif::{ProgressBar, ProgressStyle};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "pgvector")]
use embedding_gemma_2::PgVectorStore;
use embedding_gemma_2::audio::is_audio_path;
use embedding_gemma_2::http::{ApiServer, ServeConfig, generate_token, parse_listen_addr};
use embedding_gemma_2::indexer::{
    EmbedError, EmbedOptions, FileOutcome, META_CONTENT_HASH, SourceKind, embed_source,
    scan_dir_checked, sync_sources_checked,
};
use embedding_gemma_2::mcp::{McpConfig, McpServer, ModelEmbedder};
use embedding_gemma_2::search::{HybridHit, SearchMode, hybrid_search, keyword_terms};
use embedding_gemma_2::store::Store;
use embedding_gemma_2::{
    BASE_EMBEDDING_DIM, DEFAULT_MAX_LENGTH, EmbeddingGemma, ModelOptions, TaskType,
    cosine_similarity,
};

#[derive(Parser)]
#[command(name = "embedding-gemma-2")]
#[command(author = "nstudion")]
#[command(version)]
#[command(
    about = "High-performance Multimodal EmbeddingGemma 2 (Text, Image, Audio) semantic toolkit in Rust",
    long_about = None
)]
struct Cli {
    /// Path to model directory (contains model_q4.onnx, vision_encoder_q4.onnx, audio_encoder_q4.onnx, tokenizer.json)
    #[arg(short, long, env = "EGM_MODEL_DIR", default_value = "models")]
    model_dir: PathBuf,

    /// ONNX Runtime intra-op thread count (optional; e.g. 2 for small edge containers)
    #[arg(long, env = "EGM_INTRA_THREADS")]
    intra_threads: Option<usize>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate embedding vector for text, image, or audio input
    Embed {
        /// Text string to embed
        #[arg(short, long)]
        text: Option<String>,

        /// Path to an image file (.jpg, .png, .webp) to embed
        #[arg(long)]
        image: Option<PathBuf>,

        /// Path to an audio file (wav, mp3, m4a, aac, flac, ogg) to embed; long recordings are averaged over ~10 s segments
        #[arg(long)]
        audio: Option<PathBuf>,

        /// Task type instruction prefix for text input
        #[arg(long, value_enum, default_value_t = TaskType::SearchQuery)]
        task: TaskType,

        /// Optional prompt context to accompany image or audio
        #[arg(long)]
        prompt: Option<String>,

        /// Matryoshka target dimension (e.g., 768, 512, 256, 128)
        #[arg(short, long)]
        dimension: Option<usize>,

        /// Output full vector JSON array
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Compute semantic cosine similarity between two inputs (text, image, or audio)
    Similarity {
        /// First item: text string or file path to an image/audio
        item1: String,

        /// Second item: text string or file path to an image/audio
        item2: String,

        /// Task type instruction prefix for text inputs
        #[arg(long, value_enum, default_value_t = TaskType::SentenceSimilarity)]
        task: TaskType,

        /// Matryoshka target dimension (e.g., 768, 512, 256, 128)
        #[arg(short, long)]
        dimension: Option<usize>,
    },

    /// Incrementally index a directory (documents, code, images, audio) into a vector store
    Index {
        /// Directory containing content to index
        #[arg(short, long)]
        dir: PathBuf,

        /// Destination path for vector store JSON file
        #[arg(short, long, default_value = "vector_store.json")]
        output: PathBuf,

        /// Matryoshka target dimension (e.g., 768, 512, 256, 128)
        #[arg(long)]
        dimension: Option<usize>,

        /// Batch size for text chunk embedding
        #[arg(long, default_value_t = 16)]
        batch_size: usize,

        /// Maximum text file size to index in bytes (default 200KB); larger files are skipped and keep their old index entries
        #[arg(long, default_value_t = 204800)]
        max_file_size: u64,

        /// PostgreSQL connection URL; when set, uses the pgvector backend instead of the JSON file
        #[cfg(feature = "pgvector")]
        #[arg(long, env = "PGVECTOR_URL", hide_env_values = true)]
        db_url: Option<String>,

        /// pgvector table name (used with --db-url)
        #[cfg(feature = "pgvector")]
        #[arg(long, default_value = embedding_gemma_2::pg_store::DEFAULT_TABLE)]
        table: String,

        /// Discard the existing index (JSON file or pgvector table) and re-embed everything.
        /// Without it, indexing is incremental: unchanged files are skipped and deleted files removed.
        #[arg(long, default_value_t = false)]
        reset: bool,
    },

    /// Run an MCP server on stdio so AI clients can search (and optionally index) the notes
    Serve {
        #[command(flatten)]
        service: ServiceArgs,
    },

    /// Run a local REST API (loopback only, bearer-token auth) over the same tools as `serve`,
    /// or a stateless text-embedding-only endpoint with `--embed-only`
    Api {
        #[command(flatten)]
        service: ServiceArgs,

        /// Run stateless text-embedding-only API (`GET /health` + `POST /v1/embed`) without opening
        /// any JSON or pgvector store; loads the text model eagerly on startup
        #[arg(long, env = "EGM_EMBED_ONLY", default_value_t = false)]
        embed_only: bool,

        /// Skip loading vision and audio encoders (implied by --embed-only)
        #[arg(long, env = "EGM_TEXT_ONLY", default_value_t = false)]
        text_only: bool,

        /// Address to listen on; must be a loopback address unless --allow-non-loopback is set
        #[arg(long, env = "EGM_LISTEN", default_value = embedding_gemma_2::http::DEFAULT_LISTEN)]
        listen: String,

        /// Bearer token clients must send. If unset, a random token is generated and printed to stderr.
        #[arg(long, env = "EGM_API_TOKEN", hide_env_values = true)]
        token: Option<String>,

        /// Allow binding a non-loopback address (e.g. 0.0.0.0 inside a container). The token is
        /// still required; publish the port on the host as 127.0.0.1:PORT to stay local.
        #[arg(long, env = "EGM_ALLOW_NON_LOOPBACK", default_value_t = false)]
        allow_non_loopback: bool,

        /// Extra hostname accepted in the Host header besides localhost/127.0.0.1/[::1]
        /// (repeatable or comma-separated), e.g. the compose service name `egm`
        #[arg(
            long = "allowed-host",
            env = "EGM_ALLOWED_HOSTS",
            value_delimiter = ',',
            value_name = "HOST"
        )]
        allowed_hosts: Vec<String>,

        /// Maximum input tokens allowed on `POST /v1/embed` (0 disables the API-level cap up to 8192)
        #[arg(long, env = "EGM_MAX_EMBED_TOKENS", default_value_t = 1024)]
        max_embed_tokens: usize,
    },

    /// Search an indexed vector store using a semantic query (text, image, or audio)
    Search {
        /// Semantic text query string
        #[arg(short, long)]
        query: Option<String>,

        /// Path to an image query file (.jpg, .png, .webp)
        #[arg(long)]
        image: Option<PathBuf>,

        /// Path to an audio query file (wav, mp3, m4a, aac, flac, ogg)
        #[arg(long)]
        audio: Option<PathBuf>,

        /// Path to vector store JSON file
        #[arg(short, long, default_value = "vector_store.json")]
        index: PathBuf,

        /// Top K most relevant results
        #[arg(short = 'k', long, default_value_t = 5)]
        top_k: usize,

        /// Ranking for text queries: hybrid (vector + keyword, RRF), vector, or keyword.
        /// Image and audio queries always use vector search.
        #[arg(long, value_enum, default_value_t = SearchMode::Hybrid)]
        mode: SearchMode,

        /// Print results as JSON (one array of hits) instead of the human-readable list
        #[arg(long, default_value_t = false)]
        json: bool,

        /// PostgreSQL connection URL; when set, uses the pgvector backend instead of the JSON file
        #[cfg(feature = "pgvector")]
        #[arg(long, env = "PGVECTOR_URL", hide_env_values = true)]
        db_url: Option<String>,

        /// pgvector table name (used with --db-url)
        #[cfg(feature = "pgvector")]
        #[arg(long, default_value = embedding_gemma_2::pg_store::DEFAULT_TABLE)]
        table: String,
    },

    /// Interactive REPL mode for continuous multimodal semantic search and similarity testing
    Interactive {
        /// Matryoshka target dimension (e.g., 768, 512, 256, 128)
        #[arg(short, long)]
        dimension: Option<usize>,
    },

    /// Run a throughput and latency benchmark across text, image, and audio
    Benchmark {
        /// Number of iterations
        #[arg(short, long, default_value_t = 10)]
        iterations: usize,
    },
}

/// 執行期間可共用的長生命週期服務設定（由 `serve` 與 `api` 兩者共用）。
///
/// 注意：當 `api` 帶入 `--embed-only` 時會完全跳過此結構，不打開任何 JSON 檔或 PostgreSQL 連線。
#[derive(clap::Args)]
struct ServiceArgs {
    /// Path to vector store JSON file (created empty if missing)
    #[arg(short, long, default_value = "vector_store.json")]
    index: PathBuf,

    /// Folder that clients may index and read files from (repeatable). Without it, only
    /// note search and stats are available.
    #[arg(long = "allow-dir", value_name = "DIR")]
    allow_dirs: Vec<PathBuf>,

    /// Matryoshka dimension used when the index does not exist yet
    #[arg(long)]
    dimension: Option<usize>,

    /// Batch size for text chunk embedding
    #[arg(long, default_value_t = 16)]
    batch_size: usize,

    /// Maximum text file size to index in bytes; larger files are skipped and keep their old index entries
    #[arg(long, default_value_t = 204800)]
    max_file_size: u64,

    /// PostgreSQL connection URL; when set, uses the pgvector backend instead of the JSON file
    #[cfg(feature = "pgvector")]
    #[arg(long, env = "PGVECTOR_URL", hide_env_values = true)]
    db_url: Option<String>,

    /// pgvector table name (used with --db-url)
    #[cfg(feature = "pgvector")]
    #[arg(long, default_value = embedding_gemma_2::pg_store::DEFAULT_TABLE)]
    table: String,
}

impl ServiceArgs {
    /// 開啟向量儲存庫並組裝 [`McpServer`]（失敗時快速報錯，日誌一律輸出至 `stderr`）。
    fn build(
        self,
        model_dir: &Path,
        text_only: bool,
        intra_threads: Option<usize>,
        max_embed_tokens: Option<usize>,
    ) -> Result<McpServer<ModelEmbedder>> {
        let dim = self.dimension.unwrap_or(BASE_EMBEDDING_DIM);
        #[cfg(feature = "pgvector")]
        let store = match self.db_url {
            Some(url) => Store::pg_open_any(&url, &self.table, dim)?,
            None => Store::json_open_any(self.index, dim)?,
        };
        #[cfg(not(feature = "pgvector"))]
        let store = Store::json_open_any(self.index, dim)?;
        let store_dim = store.dimension();
        let config = McpConfig::new(
            &self.allow_dirs,
            EmbedOptions {
                dimension: Some(store_dim),
                batch_size: self.batch_size,
            },
            self.max_file_size,
        )?;
        eprintln!(
            "store: {} ({}-d); indexable folders: {}",
            store.describe(),
            store_dim,
            if config.allowed_dirs.is_empty() {
                "none".to_string()
            } else {
                config
                    .allowed_dirs
                    .iter()
                    .map(|d| d.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        );
        let embedder = if text_only {
            ModelEmbedder::new_text_only(model_dir)
        } else {
            ModelEmbedder::new(model_dir)
        }
        .with_intra_threads(intra_threads)
        .with_max_embed_tokens(max_embed_tokens);
        Ok(McpServer::new(store, embedder, config))
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let model_opts = ModelOptions {
        max_length: DEFAULT_MAX_LENGTH,
        intra_threads: cli.intra_threads,
    };

    eprintln!(
        "{} {}",
        "✦ EmbeddingGemma 2 [Multimodal Rust Engine]".bold().cyan(),
        format!("(Model dir: {})", cli.model_dir.display()).dimmed()
    );

    match cli.command {
        Commands::Embed {
            text,
            image,
            audio,
            task,
            prompt,
            dimension,
            json,
        } => {
            let mut model = EmbeddingGemma::new_with_options(&cli.model_dir, model_opts)?;
            let start = Instant::now();

            let (emb, modality_desc) = if let Some(img_path) = image {
                let vec = model.encode_image(&img_path, prompt.as_deref(), dimension)?;
                (vec, format!("Image ({})", img_path.display()))
            } else if let Some(aud_path) = audio {
                let vec = model.encode_audio(&aud_path, prompt.as_deref(), dimension)?;
                (vec, format!("Audio ({})", aud_path.display()))
            } else if let Some(txt) = text {
                let vec = model.encode(&txt, task, dimension)?;
                (vec, format!("Text: \"{}\"", txt))
            } else {
                return Err(anyhow!(
                    "Please provide at least one input via --text, --image, or --audio"
                ));
            };

            let elapsed = start.elapsed();
            let dim = emb.len();
            let l2_norm: f32 = emb.iter().map(|&x| x * x).sum::<f32>().sqrt();

            println!("\n{}", "── Embedding Result ──".bold().green());
            println!("  {}: {}", "Input".dimmed(), modality_desc);
            println!("  {}: {}", "Dimension".dimmed(), dim.to_string().yellow());
            println!("  {}: {:.4}", "L2 Norm".dimmed(), l2_norm);
            println!("  {}: {:?}", "Latency".dimmed(), elapsed);
            println!("  {}: {:?}", "First 5 Values".dimmed(), &emb[..5.min(dim)]);

            if json {
                println!("\n{}", "── Full Vector JSON ──".bold().green());
                println!("{}", serde_json::to_string(&emb)?);
            }
        }

        Commands::Similarity {
            item1,
            item2,
            task,
            dimension,
        } => {
            let mut model = EmbeddingGemma::new_with_options(&cli.model_dir, model_opts)?;

            let start = Instant::now();
            let (emb1, desc1) = encode_item_auto(&mut model, &item1, task, dimension)?;
            let (emb2, desc2) = encode_item_auto(&mut model, &item2, task, dimension)?;
            let score = cosine_similarity(&emb1, &emb2)?;
            let elapsed = start.elapsed();

            println!(
                "\n{}",
                "── Multimodal Semantic Similarity ──".bold().green()
            );
            println!("  Item 1: {}", desc1.cyan());
            println!("  Item 2: {}", desc2.cyan());
            println!(
                "  Dim:    {}",
                dimension.unwrap_or(BASE_EMBEDDING_DIM).to_string().yellow()
            );
            println!("  Time:   {:?}", elapsed);

            let score_formatted = format!("{:.4}", score);
            let score_colored = if score > 0.8 {
                score_formatted.bold().green()
            } else if score > 0.65 {
                score_formatted.bold().yellow()
            } else {
                score_formatted.bold().red()
            };

            println!("\n  {} {}", "Cosine Similarity:".bold(), score_colored);
        }

        Commands::Index {
            dir,
            output,
            dimension,
            batch_size,
            max_file_size,
            #[cfg(feature = "pgvector")]
            db_url,
            #[cfg(feature = "pgvector")]
            table,
            reset,
        } => {
            let dim = dimension.unwrap_or(BASE_EMBEDDING_DIM);
            // Open the store and scan before loading the model so errors fail fast.
            #[cfg(feature = "pgvector")]
            let mut store = match db_url {
                Some(url) => {
                    let pg = if reset {
                        PgVectorStore::reset(&url, &table, dim)?
                    } else {
                        PgVectorStore::connect(&url, &table, dim)?
                    };
                    Store::Pg(Box::new(pg))
                }
                None => Store::json_open_or_create(dim, output, reset)?,
            };
            #[cfg(not(feature = "pgvector"))]
            let mut store = Store::json_open_or_create(dim, output, reset)?;
            println!("Index destination: {}", store.describe());

            let legacy = store.legacy_count()?;
            if legacy > 0 {
                println!(
                    "  {} {legacy} source(s) were indexed without a {META_CONTENT_HASH} by an older version and will be re-embedded; \
                     entries under other paths may remain. Use --reset for a clean rebuild.",
                    "⚠".yellow()
                );
            }

            let scan = scan_dir_checked(&dir, max_file_size)?;
            let root = scan.root;
            let files = scan.files;
            let count = |k: SourceKind| files.iter().filter(|f| f.kind == k).count();
            println!(
                "Scanning {}: {} files ({} text, {} images, {} audio).",
                root.display(),
                files.len(),
                count(SourceKind::Text),
                count(SourceKind::Image),
                count(SourceKind::Audio)
            );

            // Loaded on the first file that needs embedding, so a no-op sync stays fast.
            let mut model: Option<EmbeddingGemma> = None;
            let opts = EmbedOptions {
                dimension,
                batch_size,
            };

            let pb = ProgressBar::new(files.len() as u64);
            pb.set_style(
                ProgressStyle::default_bar()
                    .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta}) {msg}")?
                    .progress_chars("#>-"),
            );

            let report = sync_sources_checked(
                &mut store,
                &root,
                &files,
                &scan.unreadable,
                &scan.skipped,
                |file| {
                    pb.set_message(
                        file.path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_string(),
                    );
                    let model = match &mut model {
                        Some(m) => m,
                        None => model.insert(
                            EmbeddingGemma::new_with_options(&cli.model_dir, model_opts)
                                .map_err(EmbedError::Fatal)?,
                        ),
                    };
                    Ok(embed_source(model, file, opts)?)
                },
                |file, outcome| {
                    if outcome == FileOutcome::Failed {
                        pb.println(format!("  {} failed: {}", "✘".red(), file.path.display()));
                    }
                    pb.inc(1);
                },
            )?;
            pb.finish_and_clear();
            store.finish()?;

            println!(
                "{} {} added, {} updated, {} unchanged, {} removed ({} documents written)",
                "✔".bold().green(),
                report.added.to_string().cyan(),
                report.updated.to_string().cyan(),
                report.unchanged,
                report.removed.to_string().cyan(),
                report.documents_written
            );
            for (path, reason) in &report.skipped {
                println!("  {} skipped {path}: {reason}", "⚠".yellow());
            }
            for (path, err) in &report.failed {
                println!("  {} {path}: {err}", "✘".red());
            }
            println!(
                "  {} now holds {} documents.",
                store.describe().bold(),
                store.len()?.to_string().cyan()
            );
        }

        Commands::Serve { service } => {
            // stdout carries MCP protocol messages only; everything else goes to stderr.
            let mut server = service.build(&cli.model_dir, false, cli.intra_threads, None)?;
            eprintln!("[mcp] serving on stdio");
            let stdin = io::stdin();
            server.run(stdin.lock(), io::stdout().lock())?;
        }

        Commands::Api {
            service,
            embed_only,
            text_only,
            listen,
            token,
            allow_non_loopback,
            allowed_hosts,
            max_embed_tokens,
        } => {
            let addr = parse_listen_addr(&listen, allow_non_loopback)?;
            if !addr.ip().is_loopback() {
                eprintln!(
                    "[api] warning: listening on non-loopback {addr}; anyone who can reach this port and has the token can use the API"
                );
            }
            // 未指定 token 時自動產生一組 256-bit 隨機 token 並印在 stderr，方便本機快速測試。
            let (token, generated) = match token.filter(|t| !t.is_empty()) {
                Some(t) => (t, false),
                None => (generate_token()?, true),
            };
            let max_tokens = (max_embed_tokens > 0).then_some(max_embed_tokens);
            // --embed-only：無狀態純文字模式，啟動時預熱文字模型；
            // 一般模式：透過 ServiceArgs 開啟 JSON / pgvector store，模型等第一次推論才載入。
            let api = if embed_only {
                let mut embedder = ModelEmbedder::new_text_only(&cli.model_dir)
                    .with_intra_threads(cli.intra_threads)
                    .with_max_embed_tokens(max_tokens);
                embedder.warmup()?;
                eprintln!("[api] mode: embed-only (text-only, stateless)");
                ApiServer::new_embed_only(embedder, &token)?
            } else {
                ApiServer::new(
                    service.build(&cli.model_dir, text_only, cli.intra_threads, max_tokens)?,
                    &token,
                )?
            }
            .with_allowed_hosts(&allowed_hosts);
            eprintln!("[api] listening on http://{addr}");
            if generated {
                eprintln!("[api] token (set EGM_API_TOKEN to keep it fixed): {token}");
            }
            if embed_only {
                eprintln!(
                    "[api] try: curl -s -H \"Authorization: Bearer $TOKEN\" -H \"Content-Type: application/json\" \
                     -d '{{\"text\":\"hello\"}}' http://{addr}/v1/embed"
                );
            } else {
                eprintln!(
                    "[api] try: curl -s -H \"Authorization: Bearer $TOKEN\" http://{addr}/v1/stats"
                );
            }
            api.serve_addr(addr, ServeConfig::default())?;
        }

        Commands::Search {
            query,
            image,
            audio,
            index,
            top_k,
            mode,
            json,
            #[cfg(feature = "pgvector")]
            db_url,
            #[cfg(feature = "pgvector")]
            table,
        } => {
            #[cfg(feature = "pgvector")]
            let mut store = match db_url {
                Some(url) => Store::Pg(Box::new(PgVectorStore::open(&url, &table)?)),
                None => Store::json_load(index)?,
            };
            #[cfg(not(feature = "pgvector"))]
            let mut store = Store::json_load(index)?;
            let store_dim = store.dimension();
            if !json {
                println!(
                    "Loaded {} documents/assets from {}. Dimension: {}",
                    store.len()?,
                    store.describe(),
                    store_dim
                );
            }

            let start = Instant::now();
            // 純關鍵字搜尋且切出有效詞時完全不需產生向量，刻意跳過載入 ONNX 模型以達成毫秒級回應。
            let keyword_only = mode == SearchMode::Keyword
                && image.is_none()
                && audio.is_none()
                && query
                    .as_deref()
                    .is_some_and(|q| !keyword_terms(q).is_empty());

            let (query_emb, query_desc, effective_mode) = if keyword_only {
                let q = query.as_deref().unwrap_or_default();
                (None, format!("Keyword Query: \"{q}\""), SearchMode::Keyword)
            } else {
                let mut model = EmbeddingGemma::new_with_options(&cli.model_dir, model_opts)?;
                if let Some(img_path) = &image {
                    let vec = model.encode_image(img_path, None, Some(store_dim))?;
                    (
                        Some(vec),
                        format!("Image Query: {}", img_path.display()),
                        SearchMode::Vector,
                    )
                } else if let Some(aud_path) = &audio {
                    let vec = model.encode_audio(aud_path, None, Some(store_dim))?;
                    (
                        Some(vec),
                        format!("Audio Query: {}", aud_path.display()),
                        SearchMode::Vector,
                    )
                } else if let Some(txt) = &query {
                    let vec = model.encode(txt, TaskType::SearchQuery, Some(store_dim))?;
                    (Some(vec), format!("Text Query: \"{txt}\""), mode)
                } else {
                    return Err(anyhow!(
                        "Please provide a search query via --query, --image, or --audio"
                    ));
                }
            };

            let text = if effective_mode == SearchMode::Vector {
                None
            } else {
                query.as_deref()
            };
            let hits = hybrid_search(
                &mut store,
                text,
                query_emb.as_deref(),
                top_k,
                effective_mode,
            )?;
            let elapsed = start.elapsed();

            if json {
                println!("{}", serde_json::to_string_pretty(&hits)?);
                return Ok(());
            }

            let terms = text.map(keyword_terms).unwrap_or_default();
            println!("\n{} (took {:?})", query_desc.bold().cyan(), elapsed);
            if !terms.is_empty() {
                println!(
                    "{} {}",
                    "Keyword terms:".dimmed(),
                    terms.join(" · ").dimmed()
                );
            }
            println!();

            if hits.is_empty() {
                println!("{}", "No matching documents found.".yellow());
            } else {
                for (rank, hit) in hits.iter().enumerate() {
                    print_hit(rank, hit, terms.len());
                }
            }
        }

        Commands::Interactive { dimension } => {
            let mut model = EmbeddingGemma::new_with_options(&cli.model_dir, model_opts)?;
            let dim = dimension.unwrap_or(BASE_EMBEDDING_DIM);
            println!(
                "\n{}",
                "Entering Interactive Mode. Type text or ':quit' to exit."
                    .bold()
                    .cyan()
            );
            println!("Commands:");
            println!(
                "  :sim <item1> | <item2>     - Compare similarity (supports text, image paths, audio paths)"
            );
            println!("  :embed <text>              - Generate embedding for text");
            println!("  :image <path>              - Generate embedding for image file");
            println!("  :audio <path>              - Generate embedding for audio file");
            println!("  :quit                      - Exit REPL\n");

            let stdin = io::stdin();
            let mut stdout = io::stdout();

            loop {
                print!("{} ", "gemma>".bold().green());
                let _ = stdout.flush();

                let mut line = String::new();
                if stdin.read_line(&mut line)? == 0 {
                    break;
                }
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if line == ":quit" || line == ":exit" {
                    println!("Goodbye!");
                    break;
                }

                if let Some(rest) = line.strip_prefix(":sim ") {
                    if let Some((t1, t2)) = rest.split_once('|') {
                        let t1 = t1.trim();
                        let t2 = t2.trim();
                        let start = Instant::now();
                        match (
                            encode_item_auto(
                                &mut model,
                                t1,
                                TaskType::SentenceSimilarity,
                                Some(dim),
                            ),
                            encode_item_auto(
                                &mut model,
                                t2,
                                TaskType::SentenceSimilarity,
                                Some(dim),
                            ),
                        ) {
                            (Ok((e1, desc1)), Ok((e2, desc2))) => {
                                match cosine_similarity(&e1, &e2) {
                                    Ok(score) => {
                                        println!(
                                            "  Comparing: {} vs {}",
                                            desc1.dimmed(),
                                            desc2.dimmed()
                                        );
                                        println!(
                                            "  Similarity: {} (took {:?})\n",
                                            format!("{:.4}", score).bold().yellow(),
                                            start.elapsed()
                                        );
                                    }
                                    Err(e) => println!("  Error computing similarity: {e}\n"),
                                }
                            }
                            (Err(e), _) => println!("  Error on item 1: {e}\n"),
                            (_, Err(e)) => println!("  Error on item 2: {e}\n"),
                        }
                    } else {
                        println!("  Format: :sim <item1> | <item2>\n");
                    }
                } else if let Some(rest) = line.strip_prefix(":embed ") {
                    let start = Instant::now();
                    match model.encode(rest, TaskType::SearchQuery, Some(dim)) {
                        Ok(e) => {
                            println!(
                                "  Generated {}-dim vector in {:?}. First 5: {:?}\n",
                                e.len(),
                                start.elapsed(),
                                &e[..5.min(e.len())]
                            );
                        }
                        Err(e) => println!("  Error generating embedding: {e}\n"),
                    }
                } else if let Some(rest) = line.strip_prefix(":image ") {
                    let start = Instant::now();
                    match model.encode_image(rest, None, Some(dim)) {
                        Ok(e) => {
                            println!(
                                "  Generated {}-dim image vector in {:?}. First 5: {:?}\n",
                                e.len(),
                                start.elapsed(),
                                &e[..5.min(e.len())]
                            );
                        }
                        Err(e) => println!("  Error encoding image: {e}\n"),
                    }
                } else if let Some(rest) = line.strip_prefix(":audio ") {
                    let start = Instant::now();
                    match model.encode_audio(rest, None, Some(dim)) {
                        Ok(e) => {
                            println!(
                                "  Generated {}-dim audio vector in {:?}. First 5: {:?}\n",
                                e.len(),
                                start.elapsed(),
                                &e[..5.min(e.len())]
                            );
                        }
                        Err(e) => println!("  Error encoding audio: {e}\n"),
                    }
                } else {
                    let start = Instant::now();
                    match model.encode(line, TaskType::SearchQuery, Some(dim)) {
                        Ok(e) => {
                            println!(
                                "  Generated {}-dim vector in {:?}. First 5: {:?}\n",
                                e.len(),
                                start.elapsed(),
                                &e[..5.min(e.len())]
                            );
                        }
                        Err(e) => println!("  Error generating embedding: {e}\n"),
                    }
                }
            }
        }

        Commands::Benchmark { iterations } => {
            let mut model = EmbeddingGemma::new_with_options(&cli.model_dir, model_opts)?;
            let sample_texts = [
                "What is Matryoshka Representation Learning in embedding models?",
                "Rust provides memory safety without a garbage collector.",
                "How to train an embedding model with multiple modalities like audio and vision?",
                "The quick brown fox jumps over the lazy dog.",
                "深度學習語言模型的向量檢索與語意搜尋實作方式。",
            ];

            println!(
                "\n{} ({} iterations across {} sample texts)...",
                "Starting Text Benchmark".bold().cyan(),
                iterations,
                sample_texts.len()
            );

            let total_runs = iterations * sample_texts.len();
            let start = Instant::now();

            for _ in 0..iterations {
                for text in &sample_texts {
                    let _ = model.encode(text, TaskType::SearchQuery, None)?;
                }
            }

            let total_elapsed = start.elapsed();
            let avg_per_run = total_elapsed / total_runs as u32;
            let qps = total_runs as f64 / total_elapsed.as_secs_f64();

            println!("\n{}", "── Text Benchmark Results ──".bold().green());
            println!("  Total Runs:      {}", total_runs);
            println!("  Total Time:      {:?}", total_elapsed);
            println!("  Average Latency: {:?}", avg_per_run);
            println!("  Throughput:      {:.2} queries/sec", qps);
        }
    }

    Ok(())
}

/// 依輸入字串是否為實際存在的圖片／音訊檔案路徑，自動決定呼叫圖片、音訊或文字編碼器。
fn encode_item_auto(
    model: &mut EmbeddingGemma,
    item: &str,
    task: TaskType,
    dimension: Option<usize>,
) -> Result<(Vec<f32>, String)> {
    let p = Path::new(item);
    if p.exists()
        && p.is_file()
        && let Some(ext) = p.extension().and_then(|s| s.to_str())
    {
        let ext_lower = ext.to_lowercase();
        match ext_lower.as_str() {
            "jpg" | "jpeg" | "png" | "webp" | "ppm" | "bmp" | "gif" | "tiff" => {
                let emb = model.encode_image(p, None, dimension)?;
                return Ok((emb, format!("Image({})", p.display())));
            }
            _ if is_audio_path(p) => {
                let emb = model.encode_audio(p, None, dimension)?;
                return Ok((emb, format!("Audio({})", p.display())));
            }
            _ => {}
        }
    }

    let emb = model.encode(item, task, dimension)?;
    Ok((emb, format!("Text(\"{}\")", item)))
}

/// Print one search hit: title, which rankings found it, path and a content preview.
fn print_hit(rank: usize, hit: &HybridHit, num_terms: usize) {
    let res = &hit.result;
    let icon = match res.metadata.get("modality").map(String::as_str) {
        Some("image") => "🖼",
        Some("audio") => "🎵",
        _ => "📄",
    };

    let mut sources = Vec::new();
    if let (Some(r), Some(s)) = (hit.vector_rank, hit.vector_score) {
        sources.push(format!("vector #{r} {s:.3}"));
    }
    if let (Some(r), Some(s)) = (hit.keyword_rank, hit.keyword_score) {
        let matched = (s * num_terms as f32).round() as usize;
        sources.push(format!("keyword #{r} {matched}/{num_terms}"));
    }

    println!(
        "{} {} {} [Score: {}] {}",
        format!("#{}:", rank + 1).bold().yellow(),
        icon,
        res.title.as_deref().unwrap_or("Untitled").bold(),
        format!("{:.4}", res.score).green(),
        format!("({})", sources.join(" · ")).dimmed()
    );
    if let Some(path) = res.metadata.get("file_path") {
        println!("   {} {}", "Path:".dimmed(), path.dimmed());
    }

    let preview: String = res.content.chars().take(120).collect();
    let ellipsis = if res.content.chars().count() > 120 {
        "..."
    } else {
        ""
    };
    println!("   {}{ellipsis}\n", preview.replace('\n', " "));
}
