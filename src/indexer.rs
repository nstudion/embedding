//! Incremental indexing of a directory into a vector store.
//!
//! Every stored [`Document`] carries two metadata keys that tie it to its source file:
//! [`META_FILE_PATH`] (absolute path, the "source key") and [`META_CONTENT_HASH`]
//! (a [`fingerprint`] of the file bytes plus [`INDEXER_VERSION`]). [`sync_sources`]
//! compares a fresh directory scan with those fingerprints and only re-embeds what changed:
//!
//! - fingerprint unchanged → skip
//! - new or changed file → embed, then atomically replace all of that file's documents
//! - file gone from the scan (under the scanned root) → remove its documents
//!
//! The store side is the [`IndexStore`] trait, implemented by the JSON
//! [`VectorStore`](crate::VectorStore) and the pgvector store.

use anyhow::{anyhow, Context, Result};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

use crate::audio::AUDIO_EXTENSIONS;
use crate::model::EmbeddingGemma;
use crate::task::TaskType;
use crate::vector_store::Document;

/// Metadata key holding the absolute source file path.
pub const META_FILE_PATH: &str = "file_path";
/// Metadata key holding the source fingerprint.
pub const META_CONTENT_HASH: &str = "content_hash";

/// Bump when chunking, segmenting, prompt formatting or document layout changes,
/// so existing indexes re-embed every file on the next sync.
pub const INDEXER_VERSION: &str = "egm-indexer-1;text-chunk=600;audio-seg=10s/1s";

/// Target size of a text chunk, in Unicode characters.
pub const TEXT_CHUNK_CHARS: usize = 600;

pub const TEXT_EXTENSIONS: &[&str] = &[
    "txt", "md", "rs", "py", "js", "ts", "json", "yaml", "toml", "html", "c", "cpp", "h", "go",
    "sh",
];
pub const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp", "ppm", "bmp", "gif", "tiff"];

/// Storage operations the incremental indexer needs.
pub trait IndexStore {
    /// Map of source key → fingerprint for every source in the store.
    /// The fingerprint is `None` when the source's documents lack a hash or disagree
    /// (e.g. written by an older version), which forces a re-embed.
    fn source_fingerprints(&mut self) -> Result<HashMap<String, Option<String>>>;
    /// Atomically delete all documents of `source` and insert `docs`.
    fn replace_source(&mut self, source: &str, docs: Vec<Document>) -> Result<()>;
    /// Delete all documents of `source`.
    fn remove_source(&mut self, source: &str) -> Result<()>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    Text,
    Image,
    Audio,
}

/// A file found by [`scan_dir`]. `path` is absolute (canonical root + relative path).
#[derive(Debug, Clone)]
pub struct SourceFile {
    pub path: PathBuf,
    pub kind: SourceKind,
}

impl SourceFile {
    /// The key stored in [`META_FILE_PATH`].
    pub fn key(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

/// Result of embedding one source file.
pub enum Embedded {
    /// Documents to store for this file (may be empty, e.g. a blank text file).
    Docs(Vec<Document>),
    /// Leave whatever is stored for this file untouched (e.g. its encoder is not loaded).
    Skip(String),
}

/// Error from an embed callback passed to [`sync_sources`].
#[derive(Debug)]
pub enum EmbedError {
    /// This file could not be embedded (corrupt, unsupported...). Its stale documents are
    /// removed and the sync continues.
    File(anyhow::Error),
    /// The embedder itself is unusable (e.g. the model failed to load). The sync stops and
    /// returns this error; documents already replaced stay consistent.
    Fatal(anyhow::Error),
}

impl From<anyhow::Error> for EmbedError {
    fn from(e: anyhow::Error) -> Self {
        EmbedError::File(e)
    }
}

#[derive(Debug, Default)]
pub struct SyncReport {
    pub added: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub removed: usize,
    /// Documents written by this sync.
    pub documents_written: usize,
    /// Files left untouched, with the reason.
    pub skipped: Vec<(String, String)>,
    /// Files that failed to embed; their old documents were removed.
    pub failed: Vec<(String, String)>,
}

/// What happened to one file, reported to the progress callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileOutcome {
    Unchanged,
    Added,
    Updated,
    Skipped,
    Failed,
}

/// Canonicalize `root` and list indexable files under it (sorted, so runs are deterministic).
/// Text files larger than `max_text_bytes` are left out. Hidden files and directories
/// (names starting with `.`) are skipped.
pub fn scan_dir(root: &Path, max_text_bytes: u64) -> Result<(PathBuf, Vec<SourceFile>)> {
    let root = root
        .canonicalize()
        .with_context(|| format!("Cannot open directory {}", root.display()))?;
    let mut files = Vec::new();
    let walker = WalkDir::new(&root)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_name().to_string_lossy().starts_with('.'));
    for entry in walker.filter_map(|e| e.ok()) {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
            continue;
        };
        let ext = ext.to_ascii_lowercase();
        let kind = if TEXT_EXTENSIONS.contains(&ext.as_str()) {
            let small_enough = entry.metadata().is_ok_and(|m| m.len() <= max_text_bytes);
            if !small_enough {
                continue;
            }
            SourceKind::Text
        } else if IMAGE_EXTENSIONS.contains(&ext.as_str()) {
            SourceKind::Image
        } else if AUDIO_EXTENSIONS.contains(&ext.as_str()) {
            SourceKind::Audio
        } else {
            continue;
        };
        files.push(SourceFile { path: path.to_path_buf(), kind });
    }
    Ok((root, files))
}

/// Content fingerprint of a source file: BLAKE3 over [`INDEXER_VERSION`] and the file bytes.
pub fn fingerprint(bytes: &[u8]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(INDEXER_VERSION.as_bytes());
    hasher.update(&[0]);
    hasher.update(bytes);
    hasher.finalize().to_hex().to_string()
}

/// Bring `store` in line with `files` (a scan of `root`).
///
/// `embed` is called only for new or changed files. An [`EmbedError::Fatal`] aborts the sync. Every returned document gets
/// [`META_FILE_PATH`] and [`META_CONTENT_HASH`] set here, so embedders need not.
/// Stored sources under `root` that are not in `files` are removed; sources outside
/// `root` are never touched, so several directories can share one store.
pub fn sync_sources<S, E, P>(
    store: &mut S,
    root: &Path,
    files: &[SourceFile],
    mut embed: E,
    mut on_progress: P,
) -> Result<SyncReport>
where
    S: IndexStore + ?Sized,
    E: FnMut(&SourceFile) -> Result<Embedded, EmbedError>,
    P: FnMut(&SourceFile, FileOutcome),
{
    let mut report = SyncReport::default();
    let stored = store.source_fingerprints()?;
    let mut seen = HashSet::with_capacity(files.len());

    for file in files {
        let key = file.key();
        seen.insert(key.clone());

        let hash = match fs::read(&file.path) {
            Ok(bytes) => fingerprint(&bytes),
            Err(e) => {
                // Unreadable right now (permissions, mid-write): keep what we have.
                report.skipped.push((key, format!("cannot read file: {e}")));
                on_progress(file, FileOutcome::Skipped);
                continue;
            }
        };

        let previous = stored.get(&key);
        if previous.is_some_and(|h| h.as_deref() == Some(hash.as_str())) {
            report.unchanged += 1;
            on_progress(file, FileOutcome::Unchanged);
            continue;
        }

        let outcome = match embed(file) {
            Ok(Embedded::Docs(mut docs)) => {
                for doc in &mut docs {
                    doc.metadata.insert(META_FILE_PATH.to_string(), key.clone());
                    doc.metadata.insert(META_CONTENT_HASH.to_string(), hash.clone());
                }
                report.documents_written += docs.len();
                store.replace_source(&key, docs)?;
                if previous.is_some() {
                    report.updated += 1;
                    FileOutcome::Updated
                } else {
                    report.added += 1;
                    FileOutcome::Added
                }
            }
            Ok(Embedded::Skip(reason)) => {
                report.skipped.push((key, reason));
                FileOutcome::Skipped
            }
            Err(EmbedError::Fatal(e)) => return Err(e),
            Err(EmbedError::File(e)) => {
                // The stored documents describe content that no longer exists.
                if previous.is_some() {
                    store.remove_source(&key)?;
                }
                report.failed.push((key, format!("{e:#}")));
                FileOutcome::Failed
            }
        };
        on_progress(file, outcome);
    }

    for source in stored.keys() {
        if !seen.contains(source) && Path::new(source).starts_with(root) {
            store.remove_source(source)?;
            report.removed += 1;
        }
    }

    Ok(report)
}

/// Options for [`embed_source`].
#[derive(Debug, Clone, Copy)]
pub struct EmbedOptions {
    /// Matryoshka dimension; `None` keeps the full 768.
    pub dimension: Option<usize>,
    /// Text chunks per model call.
    pub batch_size: usize,
}

/// Embed one source file with the model: text → ~600-char chunks, image → one document,
/// audio → one document per ~10 s segment. Returns [`Embedded::Skip`] when the needed
/// encoder is not loaded, so existing documents are kept.
pub fn embed_source(
    model: &mut EmbeddingGemma,
    file: &SourceFile,
    opts: EmbedOptions,
) -> Result<Embedded> {
    let path = &file.path;
    let name = path
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let base_metadata = |modality: &str| {
        HashMap::from([("modality".to_string(), modality.to_string())])
    };

    match file.kind {
        SourceKind::Text => {
            let content = fs::read_to_string(path)
                .map_err(|e| anyhow!("not valid UTF-8 text: {e}"))?;
            let trimmed = content.trim();
            if trimmed.is_empty() {
                return Ok(Embedded::Docs(Vec::new()));
            }
            let chunks = chunk_text(trimmed, TEXT_CHUNK_CHARS);
            let mut docs = Vec::with_capacity(chunks.len());
            for (batch_idx, batch) in chunks.chunks(opts.batch_size.max(1)).enumerate() {
                let formatted: Vec<String> = batch
                    .iter()
                    .map(|c| TaskType::format_document(Some(&name), c))
                    .collect();
                let refs: Vec<&str> = formatted.iter().map(String::as_str).collect();
                let embeddings = model.encode_batch(&refs, TaskType::Raw, opts.dimension)?;
                for (offset, (chunk, embedding)) in batch.iter().zip(embeddings).enumerate() {
                    let i = batch_idx * opts.batch_size.max(1) + offset;
                    let mut metadata = base_metadata("text");
                    metadata.insert("chunk".to_string(), i.to_string());
                    docs.push(Document {
                        id: format!("{}:{i}", path.display()),
                        title: Some(format!("{name} (chunk {})", i + 1)),
                        content: chunk.clone(),
                        embedding,
                        metadata,
                    });
                }
            }
            Ok(Embedded::Docs(docs))
        }
        SourceKind::Image => {
            if !model.has_vision() {
                return Ok(Embedded::Skip("vision encoder not loaded".to_string()));
            }
            let embedding = model.encode_image(path, None, opts.dimension)?;
            Ok(Embedded::Docs(vec![Document {
                id: path.display().to_string(),
                title: Some(name),
                content: format!("[Image file: {}]", path.display()),
                embedding,
                metadata: base_metadata("image"),
            }]))
        }
        SourceKind::Audio => {
            if !model.has_audio() {
                return Ok(Embedded::Skip("audio encoder not loaded".to_string()));
            }
            let segments = model.encode_audio_segments(path, None, opts.dimension)?;
            let total = segments.len();
            let docs = segments
                .into_iter()
                .enumerate()
                .map(|(i, seg)| {
                    let mut metadata = base_metadata("audio");
                    metadata.insert("segment".to_string(), i.to_string());
                    metadata.insert("start_secs".to_string(), format!("{:.1}", seg.start_secs));
                    metadata.insert("end_secs".to_string(), format!("{:.1}", seg.end_secs));
                    let (id, title) = if total == 1 {
                        (path.display().to_string(), name.clone())
                    } else {
                        (
                            format!("{}#t={:.1},{:.1}", path.display(), seg.start_secs, seg.end_secs),
                            format!("{name} [{} – {}]", fmt_secs(seg.start_secs), fmt_secs(seg.end_secs)),
                        )
                    };
                    Document {
                        id,
                        title: Some(title),
                        content: format!(
                            "[Audio file: {} {:.1}s–{:.1}s]",
                            path.display(),
                            seg.start_secs,
                            seg.end_secs
                        ),
                        embedding: seg.embedding,
                        metadata,
                    }
                })
                .collect();
            Ok(Embedded::Docs(docs))
        }
    }
}

/// Format seconds as m:ss.
fn fmt_secs(secs: f32) -> String {
    let total = secs.round() as u64;
    format!("{}:{:02}", total / 60, total % 60)
}

/// Collapse per-document `(source, hash)` pairs into per-source fingerprints:
/// `Some(hash)` only if every document of the source has the same non-empty hash.
pub fn collapse_fingerprints<'a, I>(pairs: I) -> HashMap<String, Option<String>>
where
    I: IntoIterator<Item = (&'a str, Option<&'a str>)>,
{
    let mut out: HashMap<String, Option<String>> = HashMap::new();
    for (source, hash) in pairs {
        let hash = hash.filter(|h| !h.is_empty()).map(str::to_string);
        match out.get_mut(source) {
            None => {
                out.insert(source.to_string(), hash);
            }
            Some(existing) => {
                if *existing != hash {
                    *existing = None;
                }
            }
        }
    }
    out
}

/// Split text into chunks of roughly `max_chars` Unicode characters:
/// by paragraph first, then by sentence for oversized paragraphs.
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    let char_count = text.chars().count();
    if char_count <= max_chars {
        return vec![text.to_string()];
    }

    let mut chunks = Vec::new();
    let mut current_chunk = String::new();
    let mut current_chars = 0;

    for paragraph in text.split("\n\n") {
        let p_chars = paragraph.chars().count();

        // If a single paragraph exceeds max_chars, split it on sentence boundaries
        if p_chars > max_chars {
            if !current_chunk.trim().is_empty() {
                chunks.push(current_chunk.trim().to_string());
                current_chunk.clear();
                current_chars = 0;
            }

            let mut sentence_chunk = String::new();
            let mut sentence_chars = 0;

            for sentence in paragraph.split_inclusive(&['。', '！', '？', '.', '!', '?'][..]) {
                let s_len = sentence.chars().count();
                if sentence_chars + s_len > max_chars && !sentence_chunk.is_empty() {
                    chunks.push(sentence_chunk.trim().to_string());
                    sentence_chunk.clear();
                    sentence_chars = 0;
                }
                sentence_chunk.push_str(sentence);
                sentence_chars += s_len;
            }
            if !sentence_chunk.trim().is_empty() {
                chunks.push(sentence_chunk.trim().to_string());
            }
            continue;
        }

        if current_chars + p_chars > max_chars && !current_chunk.is_empty() {
            chunks.push(current_chunk.trim().to_string());
            current_chunk.clear();
            current_chars = 0;
        }

        current_chunk.push_str(paragraph);
        current_chunk.push_str("\n\n");
        current_chars += p_chars + 2;
    }

    if !current_chunk.trim().is_empty() {
        chunks.push(current_chunk.trim().to_string());
    }

    chunks
}
