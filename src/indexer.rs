//! 目錄增量索引引擎（Incremental Indexer）。
//!
//! ## 運作機制
//! 每筆寫入向量庫的 `Document` 都會被貼上兩個 metadata key：
//! - `META_FILE_PATH`：來源檔案的規範化絕對路徑（作為來源主鍵）
//! - `META_CONTENT_HASH`：`BLAKE3(INDEXER_VERSION + '\0' + 檔案內容位元組)`
//!
//! `sync_sources` / `sync_sources_checked` 比對磁碟掃描結果與庫內指紋：
//! - **指紋相同**：直接跳過（完全不載入 ONNX 模型，1 秒內同步完成）。
//! - **新增或變動**：重新切塊／分段編碼，再以原子方式整批替換該檔案的舊片段（檔案變短時多餘舊片段會一併清除）。
//! - **檔案已刪除**：只移除「本次掃描根目錄底下」已消失的檔案，且絕不刪除讀取失敗子目錄下的舊索引。
//! - **編碼器未載入**：回傳 `Embedded::Skip`，保留庫內既有文件不被誤刪。

use anyhow::{Context, Result, anyhow};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

use crate::audio::{AUDIO_EXTENSIONS, MAX_AUDIO_FILE_BYTES};
use crate::model::EmbeddingGemma;
use crate::task::TaskType;
use crate::vector_store::Document;
use crate::vision::MAX_IMAGE_FILE_BYTES;

/// Metadata key holding the absolute source file path.
pub const META_FILE_PATH: &str = "file_path";
/// Metadata key holding the source fingerprint.
pub const META_CONTENT_HASH: &str = "content_hash";

/// 索引格式版本指紋：每當切塊大小、音訊分段規則或文件格式改變時遞增此字串，即可觸發下次同步自動重建。
pub const INDEXER_VERSION: &str = "egm-indexer-2;text-chunk=600-hard;audio-seg=10s/1s";

/// 單一文字切塊（chunk）的目標長度（以 Unicode 字元數計算）。
pub const TEXT_CHUNK_CHARS: usize = 600;

pub const TEXT_EXTENSIONS: &[&str] = &[
    "txt", "md", "rs", "py", "js", "ts", "json", "yaml", "toml", "html", "c", "cpp", "h", "go",
    "sh",
];
pub const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp", "ppm", "bmp", "gif", "tiff"];

/// 增量索引所依賴的後端儲存抽象介面（由 `VectorStore`、`PgVectorStore`、`Store` 實作）。
pub trait IndexStore {
    /// 取得庫內每個來源路徑對應的內容指紋；若缺乏指紋或同來源多片段指紋不一致則為 `None`（觸發重建）。
    fn source_fingerprints(&mut self) -> Result<HashMap<String, Option<String>>>;
    /// 原子性地刪除 `source` 所有舊文件並寫入新版 `docs`。
    fn replace_source(&mut self, source: &str, docs: Vec<Document>) -> Result<()>;
    /// 刪除 `source` 對應的所有文件。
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

/// `embed` 回呼回傳的錯誤等級，決定同步要跳過單檔還是立刻中止：
/// - `File`：單一檔案損毀或無法解碼，移除該檔過期片段後繼續同步其他檔案。
/// - `Fatal`：模型本身載入失敗等致命問題，立即中止整輪同步（已更新的檔案仍維持一致）。
#[derive(Debug)]
pub enum EmbedError {
    /// 單檔失敗（會清除該檔既有過期資料並繼續）。
    File(anyhow::Error),
    /// 致命錯誤（立即中止同步）。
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

/// 目錄掃描結果：包含可索引檔案清單、讀取失敗路徑與因超限略過的媒體檔（用於防止誤刪既有索引）。
#[derive(Debug, Clone)]
pub struct ScanResult {
    pub root: PathBuf,
    pub files: Vec<SourceFile>,
    pub unreadable: Vec<(PathBuf, String)>,
    pub skipped: Vec<(PathBuf, String)>,
}

/// 規範化 `root` 路徑並遞迴列出可索引檔案（依檔名排序以確保重現性），同時記錄讀取失敗的子目錄或超限媒體檔。
///
/// 隱藏檔／隱藏資料夾（`.` 開頭如 `.git`、`.obsidian`）會被跳過；
/// 文字檔受 `max_text_bytes` 限制，圖片受 `MAX_IMAGE_FILE_BYTES`（50 MiB）限制，
/// 音訊受 `MAX_AUDIO_FILE_BYTES`（100 MiB）限制（超限媒體會記入 `skipped` 並保留舊索引）。
pub fn scan_dir_checked(root: &Path, max_text_bytes: u64) -> Result<ScanResult> {
    let root = root
        .canonicalize()
        .with_context(|| format!("Cannot open directory {}", root.display()))?;
    let mut files = Vec::new();
    let mut unreadable = Vec::new();
    let mut skipped = Vec::new();
    let walker = WalkDir::new(&root)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_name().to_string_lossy().starts_with('.'));
    for entry in walker {
        let entry = match entry {
            Ok(e) => e,
            Err(e) => {
                let path = e
                    .path()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| root.clone());
                unreadable.push((path, e.to_string()));
                continue;
            }
        };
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
            match entry.metadata() {
                Ok(m) if m.len() <= MAX_IMAGE_FILE_BYTES => SourceKind::Image,
                Ok(m) => {
                    skipped.push((
                        path.to_path_buf(),
                        format!(
                            "image exceeds size limit ({} bytes > {MAX_IMAGE_FILE_BYTES} bytes)",
                            m.len()
                        ),
                    ));
                    continue;
                }
                Err(e) => {
                    skipped.push((path.to_path_buf(), format!("cannot stat image: {e}")));
                    continue;
                }
            }
        } else if AUDIO_EXTENSIONS.contains(&ext.as_str()) {
            match entry.metadata() {
                Ok(m) if m.len() <= MAX_AUDIO_FILE_BYTES => SourceKind::Audio,
                Ok(m) => {
                    skipped.push((
                        path.to_path_buf(),
                        format!(
                            "audio exceeds size limit ({} bytes > {MAX_AUDIO_FILE_BYTES} bytes)",
                            m.len()
                        ),
                    ));
                    continue;
                }
                Err(e) => {
                    skipped.push((path.to_path_buf(), format!("cannot stat audio: {e}")));
                    continue;
                }
            }
        } else {
            continue;
        };
        files.push(SourceFile {
            path: path.to_path_buf(),
            kind,
        });
    }
    Ok(ScanResult {
        root,
        files,
        unreadable,
        skipped,
    })
}

/// 規範化 `root` 路徑並遞迴列出可索引檔案（舊簽名，忽略讀取失敗清單；建議改用 [`scan_dir_checked`]）。
pub fn scan_dir(root: &Path, max_text_bytes: u64) -> Result<(PathBuf, Vec<SourceFile>)> {
    let scan = scan_dir_checked(root, max_text_bytes)?;
    Ok((scan.root, scan.files))
}

/// 計算來源檔位元組的內容指紋：`BLAKE3(INDEXER_VERSION || 0x00 || file_bytes)`。
pub fn fingerprint(bytes: &[u8]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(INDEXER_VERSION.as_bytes());
    hasher.update(&[0]);
    hasher.update(bytes);
    hasher.finalize().to_hex().to_string()
}

/// 以串流方式計算檔案的內容指紋（不將整個大檔案載入 RAM）。
pub fn fingerprint_file(path: &Path) -> std::io::Result<String> {
    let mut reader = BufReader::new(fs::File::open(path)?);
    let mut hasher = blake3::Hasher::new();
    hasher.update(INDEXER_VERSION.as_bytes());
    hasher.update(&[0]);
    hasher.update_reader(&mut reader)?;
    Ok(hasher.finalize().to_hex().to_string())
}

/// Bring `store` in line with `files` (a scan of `root`).
///
/// `embed` is called only for new or changed files. An [`EmbedError::Fatal`] aborts the sync.
/// Stored sources under `root` that are not in `files` are removed; sources outside `root`
/// are never touched.
pub fn sync_sources<S, E, P>(
    store: &mut S,
    root: &Path,
    files: &[SourceFile],
    embed: E,
    on_progress: P,
) -> Result<SyncReport>
where
    S: IndexStore + ?Sized,
    E: FnMut(&SourceFile) -> Result<Embedded, EmbedError>,
    P: FnMut(&SourceFile, FileOutcome),
{
    sync_sources_checked(store, root, files, &[], &[], embed, on_progress)
}

/// 與 [`sync_sources`] 相同，但額外接受 `unreadable` 與 `skipped` 清單：
/// - 位於 `unreadable` 路徑底下的既有索引會被保留並記入 `report.skipped`；
/// - 位於 `skipped`（例如超過大小上限的媒體檔）的既有索引也會被保留並記入 `report.skipped`，不會被誤刪。
pub fn sync_sources_checked<S, E, P>(
    store: &mut S,
    root: &Path,
    files: &[SourceFile],
    unreadable: &[(PathBuf, String)],
    skipped: &[(PathBuf, String)],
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
    let mut seen = HashSet::with_capacity(files.len() + skipped.len());

    for (path, reason) in unreadable {
        report.skipped.push((
            path.display().to_string(),
            format!("unreadable path: {reason}"),
        ));
    }

    for (path, reason) in skipped {
        let key = path.to_string_lossy().into_owned();
        seen.insert(key.clone());
        report.skipped.push((key, reason.clone()));
    }

    for file in files {
        let key = file.key();
        seen.insert(key.clone());

        let hash = match fingerprint_file(&file.path) {
            Ok(h) => h,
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
                    doc.metadata
                        .insert(META_CONTENT_HASH.to_string(), hash.clone());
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
        let source_path = Path::new(source);
        if !seen.contains(source) && source_path.starts_with(root) {
            if unreadable.iter().any(|(u, _)| source_path.starts_with(u)) {
                continue;
            }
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

/// 將單一來源檔交給模型編碼：文字檔依段落／句號切塊批次編碼、圖片產生 1 筆、長音訊每 10 秒段產生 1 筆。
///
/// 若所需的視覺或音訊編碼器未載入，回傳 [`Embedded::Skip`] 以保留舊索引不被誤刪。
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
    let base_metadata =
        |modality: &str| HashMap::from([("modality".to_string(), modality.to_string())]);

    match file.kind {
        SourceKind::Text => {
            let content =
                fs::read_to_string(path).map_err(|e| anyhow!("not valid UTF-8 text: {e}"))?;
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
                            format!(
                                "{}#t={:.1},{:.1}",
                                path.display(),
                                seg.start_secs,
                                seg.end_secs
                            ),
                            format!(
                                "{name} [{} – {}]",
                                fmt_secs(seg.start_secs),
                                fmt_secs(seg.end_secs)
                            ),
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

/// 以 Unicode 字元數為單位將長文字切成約 `max_chars` 大小的片段：
/// 優先沿 `\n\n` 段落切分；若單一段落本身就超長，再退而依中英文句末標點切分。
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
                if s_len > max_chars {
                    if !sentence_chunk.trim().is_empty() {
                        chunks.push(sentence_chunk.trim().to_string());
                        sentence_chunk.clear();
                        sentence_chars = 0;
                    }
                    // 無標點超長句：依 Unicode 字元邊界硬切，避免超出模型上下文後被靜默截斷。
                    let mut buf = String::new();
                    let mut count = 0;
                    for ch in sentence.chars() {
                        buf.push(ch);
                        count += 1;
                        if count >= max_chars {
                            let piece = buf.trim();
                            if !piece.is_empty() {
                                chunks.push(piece.to_string());
                            }
                            buf.clear();
                            count = 0;
                        }
                    }
                    if !buf.trim().is_empty() {
                        chunks.push(buf.trim().to_string());
                    }
                    continue;
                }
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
