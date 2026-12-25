//! EmbeddingGemma 2 多模態核心推論引擎（基於 ONNX Runtime `ort`）。
//!
//! ## 資料流總覽
//! ```text
//! 文字輸入 ─▶ TaskType 前綴 ─▶ HF Tokenizer (padding/truncation) ─┐
//! 圖片輸入 ─▶ VisionEncoder (soft tokens) ─▶ 序列組裝 (BOI/EOI) ───┼─▶ 主模型 5-input ONNX Session
//! 音訊輸入 ─▶ AudioEncoder (soft tokens)  ─▶ 序列組裝 (BOA/EOA) ───┘         │
//!                                                                            ▼
//!                                     MRL 維度截斷 + L2 正規化 ◀── sentence_embedding (768 維)
//! ```
//!
//! ## 重要設計契約
//! - **五輸入契約**：主模型每次 `session.run` 都必須同時傳入 `input_ids`、`attention_mask`、
//!   `image_features`、`video_features`、`audio_features`，未使用的模態需給空 `(0, 512)` 張量。
//! - **Text-only 模式**：[`EmbeddingGemma::new_text_only`] 只載入語言主幹（~166 MB Q4）與
//!   `tokenizer.json`，略過 ~285 MB 的視覺／音訊編碼器，適合 `--embed-only` 微服務。

use anyhow::{Result, anyhow};
use ndarray::Array2;
use ort::inputs;
use ort::session::Session;
use ort::session::builder::AutoDevicePolicy;
use ort::value::Value;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tokenizers::{PaddingParams, Tokenizer, TruncationParams};

use crate::audio::{self, AudioEncoder};
use crate::task::TaskType;
use crate::vision::VisionEncoder;

/// 預設最大序列長度（EmbeddingGemma 2 支援至 8,192 tokens）。
pub const DEFAULT_MAX_LENGTH: usize = 8192;
/// EmbeddingGemma 2 原生輸出向量維度（支援透過 MRL 向下截斷）。
pub const BASE_EMBEDDING_DIM: usize = 768;
/// 回傳給呼叫端的模型識別名稱（例如供外部呼叫端記錄模型版本）。
pub const MODEL_ID: &str = "embeddinggemma-2";

/// 當文字輸入經 tokenizer 切分後超過上限時回傳的結構化錯誤。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenLimitExceeded {
    pub actual: usize,
    pub max: usize,
}

impl std::fmt::Display for TokenLimitExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Input exceeds maximum token limit ({} > {} tokens)",
            self.actual, self.max
        )
    }
}

impl std::error::Error for TokenLimitExceeded {}

/// 模型載入選項（最大序列長度與 ONNX Runtime intra-op 執行緒數）。
#[derive(Debug, Clone, Copy)]
pub struct ModelOptions {
    pub max_length: usize,
    pub intra_threads: Option<usize>,
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self {
            max_length: DEFAULT_MAX_LENGTH,
            intra_threads: None,
        }
    }
}

/// 需要消毒的多模態保留特殊 token（避免純文字輸入觸發空特徵張量推論錯誤）。
const MULTIMODAL_SPECIAL_TOKENS: &[&str] = &[
    "<|image|>",
    "<|audio|>",
    "<|video|>",
    "<|image>",
    "<image|>",
    "<|audio>",
    "<audio|>",
];

/// 將文字中出現的多模態保留特殊 token 在 `<` 後插入空白，使其退化為一般文字而非特殊佔位 token。
pub fn sanitize_multimodal_tokens(text: &str) -> String {
    let mut out = text.to_string();
    for tok in MULTIMODAL_SPECIAL_TOKENS {
        if out.contains(tok) {
            let safe = format!("< {}", &tok[1..]);
            out = out.replace(tok, &safe);
        }
    }
    out
}

// ── Gemma 4 多模態特殊 Token ID（對應 models/config.json）────────────────────────
/// Sentence begin token (`<bos>`).
pub const BOS_TOKEN_ID: i64 = 2;
/// Sentence end token (`<eos>`).
pub const EOS_TOKEN_ID: i64 = 1;
/// Begin-of-image marker (`<|image>`).
pub const BOI_TOKEN_ID: i64 = 255999; // <|image>
/// Image soft-token placeholder (`<|image|>`), repeated `num_soft_tokens` times.
pub const IMAGE_TOKEN_ID: i64 = 258880; // <|image|>
/// End-of-image marker (`<image|>`).
pub const EOI_TOKEN_ID: i64 = 258882; // <image|>
/// Begin-of-audio marker (`<|audio>`).
pub const BOA_TOKEN_ID: i64 = 256000; // <|audio>
/// Audio soft-token placeholder (`<|audio|>`), repeated `num_soft_tokens` times.
pub const AUDIO_TOKEN_ID: i64 = 258881; // <|audio|>
/// End-of-audio marker (`<audio|>`).
pub const EOA_TOKEN_ID: i64 = 258883; // <audio|>

/// 標記送進 [`EmbeddingGemma::run_media`] 的媒體模態來源。
#[derive(Debug, Clone, Copy)]
enum Media {
    Image,
    Audio,
}

/// 長錄音分段編碼的單一時段結果（供建立可定位時間戳的音訊索引）。
#[derive(Debug, Clone)]
pub struct AudioSegment {
    pub start_secs: f32,
    pub end_secs: f32,
    pub embedding: Vec<f32>,
}

// ONNX Runtime 環境在整個 process 內只能初始化一次；使用 OnceLock + Mutex 雙重檢查確保執行緒安全。
static GLOBAL_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// 取得或初始化 process 全域共用的 ONNX Runtime 環境。
pub fn get_or_init_env() -> Result<&'static ort::environment::Environment> {
    if let Some(env) = GLOBAL_ENV.get() {
        return Ok(env);
    }
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = GLOBAL_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .build()
        .map_err(|e| anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;
    let _ = GLOBAL_ENV.set(env);
    Ok(GLOBAL_ENV.get().expect("Global environment was just set"))
}

/// EmbeddingGemma 2 多模態推論引擎。
///
/// 持有 Hugging Face `Tokenizer`、主語言骨幹 `Session`，以及選配的 `VisionEncoder` / `AudioEncoder`。
/// 因為 `ort::Session::run` 需要 `&mut self`，所有編碼方法皆採可變借用（呼叫端序列化執行）。
pub struct EmbeddingGemma {
    tokenizer: Tokenizer,
    session: Session,
    vision_encoder: Option<VisionEncoder>,
    audio_encoder: Option<AudioEncoder>,
    max_length: usize,
}

/// 在模型目錄中尋找主文字模型（優先選 `model_q4.onnx`，次選 `model.onnx`）與 `tokenizer.json`。
fn locate_text_model(dir: &Path) -> Result<(PathBuf, PathBuf)> {
    let tokenizer_path = dir.join("tokenizer.json");
    let model_path = if dir.join("model_q4.onnx").exists() {
        dir.join("model_q4.onnx")
    } else if dir.join("model.onnx").exists() {
        dir.join("model.onnx")
    } else {
        return Err(anyhow!(
            "No model file found in {}. Expected model_q4.onnx or model.onnx",
            dir.display()
        ));
    };
    Ok((model_path, tokenizer_path))
}

impl EmbeddingGemma {
    /// 從模型目錄載入完整多模態引擎；視覺／音訊編碼器若不存在則維持 `None` 而不報錯。
    pub fn new<P: AsRef<Path>>(model_dir: P) -> Result<Self> {
        Self::new_with_options(model_dir, ModelOptions::default())
    }

    /// 依指定 [`ModelOptions`] 從模型目錄載入完整多模態引擎。
    pub fn new_with_options<P: AsRef<Path>>(model_dir: P, opts: ModelOptions) -> Result<Self> {
        let dir = model_dir.as_ref();
        let (model_path, tokenizer_path) = locate_text_model(dir)?;

        let vision_path = if dir.join("vision_encoder_q4.onnx").exists() {
            Some(dir.join("vision_encoder_q4.onnx"))
        } else if dir.join("vision_encoder.onnx").exists() {
            Some(dir.join("vision_encoder.onnx"))
        } else {
            None
        };

        let audio_path = if dir.join("audio_encoder_q4.onnx").exists() {
            Some(dir.join("audio_encoder_q4.onnx"))
        } else if dir.join("audio_encoder.onnx").exists() {
            Some(dir.join("audio_encoder.onnx"))
        } else {
            None
        };

        Self::new_with_components_and_options(
            model_path,
            tokenizer_path,
            vision_path,
            audio_path,
            opts,
        )
    }

    /// 僅載入純文字骨幹與 tokenizer，略過視覺和音訊編碼器（給 `--embed-only` / `--text-only` 用，省約 285 MB）。
    pub fn new_text_only<P: AsRef<Path>>(model_dir: P) -> Result<Self> {
        Self::new_text_only_with_options(model_dir, ModelOptions::default())
    }

    /// 依指定 [`ModelOptions`] 僅載入純文字骨幹與 tokenizer。
    pub fn new_text_only_with_options<P: AsRef<Path>>(
        model_dir: P,
        opts: ModelOptions,
    ) -> Result<Self> {
        let (model_path, tokenizer_path) = locate_text_model(model_dir.as_ref())?;
        Self::new_with_components_and_options(model_path, tokenizer_path, None, None, opts)
    }

    /// 以明確檔案路徑初始化各模態編碼器，並設定 tokenizer 截斷上限與 ONNX Session。
    pub fn new_with_components<P1: AsRef<Path>, P2: AsRef<Path>>(
        model_path: P1,
        tokenizer_path: P2,
        vision_path: Option<PathBuf>,
        audio_path: Option<PathBuf>,
        max_length: usize,
    ) -> Result<Self> {
        Self::new_with_components_and_options(
            model_path,
            tokenizer_path,
            vision_path,
            audio_path,
            ModelOptions {
                max_length,
                intra_threads: None,
            },
        )
    }

    /// 以明確檔案路徑與 [`ModelOptions`] 初始化各模態編碼器。
    pub fn new_with_components_and_options<P1: AsRef<Path>, P2: AsRef<Path>>(
        model_path: P1,
        tokenizer_path: P2,
        vision_path: Option<PathBuf>,
        audio_path: Option<PathBuf>,
        opts: ModelOptions,
    ) -> Result<Self> {
        let model_path = model_path.as_ref();
        let tokenizer_path = tokenizer_path.as_ref();
        let max_length = opts.max_length;

        if !model_path.exists() {
            return Err(anyhow!(
                "Model file does not exist: {}",
                model_path.display()
            ));
        }
        if !tokenizer_path.exists() {
            return Err(anyhow!(
                "Tokenizer file does not exist: {}",
                tokenizer_path.display()
            ));
        }

        let mut tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow!("Failed to load tokenizer: {e}"))?;

        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length,
                ..Default::default()
            }))
            .map_err(|e| anyhow!("Failed to set truncation: {e}"))?;

        // Initialize or reuse global ONNX environment
        let env = get_or_init_env()?;

        // 故意指定 PreferCPU：避免在 macOS 上自動挑到 CoreML EP 時，因空張量 (0, 512) 導致推論失敗。
        let mut builder = Session::builder(env)
            .map_err(|e| anyhow!("Failed to create SessionBuilder: {e}"))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| anyhow!("Failed to set device policy: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow!("Failed to set inter-op threads: {e}"))?;
        if let Some(threads) = opts.intra_threads.filter(|&n| n > 0) {
            builder = builder
                .with_intra_threads(threads)
                .map_err(|e| anyhow!("Failed to set intra-op threads: {e}"))?;
        }
        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load ONNX model: {e}"))?;

        // 視覺／音訊編碼器載入失敗時只印警告並降級為 None，不影響純文字推論。
        let vision_encoder = match vision_path {
            Some(p) if p.exists() => {
                match VisionEncoder::new_with_threads(&p, env, opts.intra_threads) {
                    Ok(enc) => Some(enc),
                    Err(e) => {
                        eprintln!(
                            "Warning: Failed to load vision encoder at {}: {e}",
                            p.display()
                        );
                        None
                    }
                }
            }
            _ => None,
        };

        let audio_encoder = match audio_path {
            Some(p) if p.exists() => {
                match AudioEncoder::new_with_threads(&p, env, opts.intra_threads) {
                    Ok(enc) => Some(enc),
                    Err(e) => {
                        eprintln!(
                            "Warning: Failed to load audio encoder at {}: {e}",
                            p.display()
                        );
                        None
                    }
                }
            }
            _ => None,
        };

        Ok(Self {
            tokenizer,
            session,
            vision_encoder,
            audio_encoder,
            max_length,
        })
    }

    /// 檢查視覺編碼器是否已載入。
    pub fn has_vision(&self) -> bool {
        self.vision_encoder.is_some()
    }

    /// 檢查音訊編碼器是否已載入。
    pub fn has_audio(&self) -> bool {
        self.audio_encoder.is_some()
    }

    /// 動態調整最大輸入 token 長度（上限 8,192）。
    pub fn set_max_length(&mut self, max_length: usize) -> Result<()> {
        self.max_length = max_length;
        self.tokenizer
            .with_truncation(Some(TruncationParams {
                max_length,
                ..Default::default()
            }))
            .map_err(|e| anyhow!("Failed to set truncation: {e}"))?;
        Ok(())
    }

    /// 檢查消毒後的輸入文字 token 數是否超過 `max_tokens`（含 BOS/EOS 特殊標記）。
    pub fn check_token_limit(&mut self, text: &str, max_tokens: usize) -> Result<()> {
        let sanitized = sanitize_multimodal_tokens(text);
        self.tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow!("Failed to disable truncation for token check: {e}"))?;
        let enc_res = self.tokenizer.encode(sanitized, true);
        let restore_res = self.tokenizer.with_truncation(Some(TruncationParams {
            max_length: self.max_length,
            ..Default::default()
        }));
        restore_res.map_err(|e| anyhow!("Failed to restore truncation: {e}"))?;
        let enc = enc_res.map_err(|e| anyhow!("Tokenization error: {e}"))?;
        let actual = enc.len();
        if actual > max_tokens {
            return Err(TokenLimitExceeded {
                actual,
                max: max_tokens,
            }
            .into());
        }
        Ok(())
    }

    /// 依指定任務與可選 token 上限編碼單筆文字。
    pub fn encode_text_with_limit(
        &mut self,
        text: &str,
        task: TaskType,
        title: Option<&str>,
        dimension: Option<usize>,
        max_tokens: Option<usize>,
    ) -> Result<Vec<f32>> {
        let formatted = match task {
            TaskType::Document => TaskType::format_document(title, text),
            other => other.format_text(text),
        };
        if let Some(limit) = max_tokens {
            self.check_token_limit(&formatted, limit)?;
        }
        let results = self.encode_raw_batch(&[formatted.as_str()], dimension)?;
        results
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("No embedding produced"))
    }

    /// 編碼單筆文字（自動套用 `TaskType` 前綴，並可選用 MRL 截斷維度）。
    pub fn encode(
        &mut self,
        text: &str,
        task: TaskType,
        dimension: Option<usize>,
    ) -> Result<Vec<f32>> {
        let formatted = task.format_text(text);
        let results = self.encode_raw_batch(&[formatted.as_str()], dimension)?;
        results
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("No embedding produced"))
    }

    /// 以官方文件格式 `title: {title|none} | text: {body}` 編碼單篇文件（避免 chunk ID 污染標題）。
    pub fn encode_document(
        &mut self,
        title: Option<&str>,
        body: &str,
        dimension: Option<usize>,
    ) -> Result<Vec<f32>> {
        let formatted = TaskType::format_document(title, body);
        let results = self.encode_raw_batch(&[formatted.as_str()], dimension)?;
        results
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("No embedding produced"))
    }

    /// 批次編碼多筆套用相同 `TaskType` 的文字（可大幅提升大量文件索引的吞吐量）。
    pub fn encode_batch(
        &mut self,
        texts: &[&str],
        task: TaskType,
        dimension: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        let formatted_texts: Vec<String> = texts.iter().map(|t| task.format_text(t)).collect();
        let str_refs: Vec<&str> = formatted_texts.iter().map(|s| s.as_str()).collect();
        self.encode_raw_batch(&str_refs, dimension)
    }

    /// 將圖片編碼至共享的 768 維語意向量空間（可附帶輔助文字提示）。
    pub fn encode_image<P: AsRef<Path>>(
        &mut self,
        image_path: P,
        prompt: Option<&str>,
        dimension: Option<usize>,
    ) -> Result<Vec<f32>> {
        let vision_encoder = self.vision_encoder.as_mut().ok_or_else(|| {
            anyhow!("Vision encoder is not loaded. Ensure vision_encoder_q4.onnx exists in models/")
        })?;

        let (image_features, num_soft_tokens) = vision_encoder.encode_image(image_path)?;
        self.run_media(
            Media::Image,
            image_features,
            num_soft_tokens,
            prompt,
            dimension,
        )
    }

    /// 將音訊檔編碼至共享的 768 維語意向量空間。
    ///
    /// 約 11 秒以內的短音訊直接單次編碼；超過上限的長錄音會切成重疊片段
    /// （見 [`encode_audio_segments`](Self::encode_audio_segments)），再對各片段向量取平均並 L2 正規化，
    /// 適合作為「以聲搜文／聲」的查詢向量；建立索引時則建議改用分段各自建檔。
    pub fn encode_audio<P: AsRef<Path>>(
        &mut self,
        audio_path: P,
        prompt: Option<&str>,
        dimension: Option<usize>,
    ) -> Result<Vec<f32>> {
        let samples = audio::load_audio_as_16k_mono(audio_path)?;
        if samples.len() <= audio::MAX_AUDIO_SAMPLES {
            return self.encode_audio_samples(&samples, prompt, dimension);
        }

        let segments = self.encode_audio_sample_segments(&samples, prompt, None)?;
        let mut mean = vec![0.0f32; BASE_EMBEDDING_DIM];
        for seg in &segments {
            for (m, &x) in mean.iter_mut().zip(&seg.embedding) {
                *m += x;
            }
        }
        truncate_and_normalize(&mean, dimension.unwrap_or(BASE_EMBEDDING_DIM))
    }

    /// 將已取樣為 16 kHz 單聲道的 PCM 樣本（不得超過 [`audio::MAX_AUDIO_SAMPLES`]）編碼成單一向量。
    pub fn encode_audio_samples(
        &mut self,
        samples: &[f32],
        prompt: Option<&str>,
        dimension: Option<usize>,
    ) -> Result<Vec<f32>> {
        let audio_encoder = self.audio_encoder.as_mut().ok_or_else(|| {
            anyhow!("Audio encoder is not loaded. Ensure audio_encoder_q4.onnx exists in models/")
        })?;

        let (audio_features, num_soft_tokens) = audio_encoder.encode_samples(samples)?;
        self.run_media(
            Media::Audio,
            audio_features,
            num_soft_tokens,
            prompt,
            dimension,
        )
    }

    /// 載入任意長度的音訊檔並切分為約 10 秒（重疊 1 秒）的片段分別編碼；短音訊只會產生 1 個片段。
    pub fn encode_audio_segments<P: AsRef<Path>>(
        &mut self,
        audio_path: P,
        prompt: Option<&str>,
        dimension: Option<usize>,
    ) -> Result<Vec<AudioSegment>> {
        let samples = audio::load_audio_as_16k_mono(audio_path)?;
        self.encode_audio_sample_segments(&samples, prompt, dimension)
    }

    /// 對記憶體內的 16 kHz 單聲道音訊進行滑動視窗分段編碼。
    pub fn encode_audio_sample_segments(
        &mut self,
        samples: &[f32],
        prompt: Option<&str>,
        dimension: Option<usize>,
    ) -> Result<Vec<AudioSegment>> {
        let ranges = audio::segment_ranges(
            samples.len(),
            audio::SEGMENT_SAMPLES,
            audio::SEGMENT_OVERLAP_SAMPLES,
        );
        let rate = audio::SAMPLING_RATE as f32;
        ranges
            .into_iter()
            .map(|(start, end)| {
                Ok(AudioSegment {
                    start_secs: start as f32 / rate,
                    end_secs: end as f32 / rate,
                    embedding: self.encode_audio_samples(
                        &samples[start..end],
                        prompt,
                        dimension,
                    )?,
                })
            })
            .collect()
    }

    /// 執行單筆多模態（圖片或音訊）推論：
    /// 組裝 token 序列 `[BOS, BOI|BOA, IMAGE|AUDIO × num_soft_tokens, EOI|EOA, prompt tokens..., EOS]`，
    /// 再把編碼器輸出的 soft-token 特徵放入對應欄位送進主模型（其餘模態填 `(0, 512)` 空張量）。
    fn run_media(
        &mut self,
        media: Media,
        features: Array2<f32>,
        num_soft_tokens: usize,
        prompt: Option<&str>,
        dimension: Option<usize>,
    ) -> Result<Vec<f32>> {
        let (begin, token, end) = match media {
            Media::Image => (BOI_TOKEN_ID, IMAGE_TOKEN_ID, EOI_TOKEN_ID),
            Media::Audio => (BOA_TOKEN_ID, AUDIO_TOKEN_ID, EOA_TOKEN_ID),
        };
        let mut token_ids = vec![BOS_TOKEN_ID, begin];
        token_ids.extend(std::iter::repeat_n(token, num_soft_tokens));
        token_ids.push(end);

        if let Some(p) = prompt {
            let safe_prompt = sanitize_multimodal_tokens(p);
            let enc = self
                .tokenizer
                .encode(safe_prompt, false)
                .map_err(|e| anyhow!("Prompt tokenization error: {e}"))?;
            token_ids.extend(enc.get_ids().iter().map(|&id| id as i64));
        }
        token_ids.push(EOS_TOKEN_ID);

        let seq_len = token_ids.len();
        let input_ids = Array2::from_shape_vec((1, seq_len), token_ids)?;
        let attention_mask = Array2::<i64>::ones((1, seq_len));
        let empty_features = Array2::<f32>::zeros((0, 512));
        let (image_features, audio_features) = match media {
            Media::Image => (features, empty_features.clone()),
            Media::Audio => (empty_features.clone(), features),
        };

        let outputs = self.session.run(inputs![
            "input_ids" => Value::from_array(input_ids)?,
            "attention_mask" => Value::from_array(attention_mask)?,
            "image_features" => Value::from_array(image_features)?,
            "video_features" => Value::from_array(empty_features)?,
            "audio_features" => Value::from_array(audio_features)?,
        ])?;

        let emb_ref = outputs
            .get("sentence_embedding")
            .ok_or_else(|| anyhow!("Output 'sentence_embedding' not found in session"))?;

        let emb_array = emb_ref.try_extract_array::<f32>()?;
        let slice = emb_array
            .as_slice()
            .ok_or_else(|| anyhow!("Failed to convert tensor to slice"))?;

        if let Some(target_dim) = dimension {
            truncate_and_normalize(slice, target_dim)
        } else {
            Ok(slice.to_vec())
        }
    }

    /// 底層純文字批次推論（輸入字串須已於上層組好官方前綴）。
    fn encode_raw_batch(
        &mut self,
        texts: &[&str],
        dimension: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        // 動態設定同批補齊至最長序列（避免整個 tokenizer 被複製，亦保留前面設定的 truncation 上限）。
        self.tokenizer.with_padding(Some(PaddingParams {
            strategy: tokenizers::PaddingStrategy::BatchLongest,
            ..Default::default()
        }));

        // 消毒多模態特殊 token，避免純文字輸入觸發空特徵張量錯誤。
        let sanitized: Vec<String> = texts
            .iter()
            .map(|t| sanitize_multimodal_tokens(t))
            .collect();

        // `add_special_tokens = true` 會自動加上 Gemma 的 BOS/EOS。
        let encodings = self
            .tokenizer
            .encode_batch(sanitized, true)
            .map_err(|e| anyhow!("Batch tokenization error: {e}"))?;

        let batch_size = encodings.len();
        let seq_len = encodings[0].len();

        let mut input_ids_vec = Vec::with_capacity(batch_size * seq_len);
        let mut attention_mask_vec = Vec::with_capacity(batch_size * seq_len);

        for enc in &encodings {
            for &id in enc.get_ids() {
                input_ids_vec.push(id as i64);
            }
            for &mask in enc.get_attention_mask() {
                attention_mask_vec.push(mask as i64);
            }
        }

        let input_ids = Array2::from_shape_vec((batch_size, seq_len), input_ids_vec)?;
        let attention_mask = Array2::from_shape_vec((batch_size, seq_len), attention_mask_vec)?;
        // 純文字推論時，圖片／影片／音訊特徵欄位均需傳入 (0, 512) 空張量以符合 ONNX 計算圖簽名。
        let empty_features = Array2::<f32>::zeros((0, 512));

        let in_ids = Value::from_array(input_ids)?;
        let att_m = Value::from_array(attention_mask)?;
        let img_f = Value::from_array(empty_features.clone())?;
        let vid_f = Value::from_array(empty_features.clone())?;
        let aud_f = Value::from_array(empty_features)?;

        let outputs = self.session.run(inputs![
            "input_ids" => in_ids,
            "attention_mask" => att_m,
            "image_features" => img_f,
            "video_features" => vid_f,
            "audio_features" => aud_f,
        ])?;

        // 取出主模型已做過 pooling 與正規化的句向量輸出，依 batch stride (768) 切回各筆向量。
        let emb_ref = outputs
            .get("sentence_embedding")
            .ok_or_else(|| anyhow!("Output 'sentence_embedding' not found in session"))?;

        let emb_array = emb_ref.try_extract_array::<f32>()?;
        let full_slice = emb_array
            .as_slice()
            .ok_or_else(|| anyhow!("Failed to convert tensor to slice"))?;

        let expected_len = batch_size
            .checked_mul(BASE_EMBEDDING_DIM)
            .ok_or_else(|| anyhow!("Embedding output size overflow"))?;
        if full_slice.len() < expected_len {
            return Err(anyhow!(
                "Unexpected embedding output length: got {}, expected at least {}",
                full_slice.len(),
                expected_len
            ));
        }

        let mut results = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            let start = i * BASE_EMBEDDING_DIM;
            let end = start + BASE_EMBEDDING_DIM;
            let row = &full_slice[start..end];

            let vec = if let Some(target_dim) = dimension {
                truncate_and_normalize(row, target_dim)?
            } else {
                row.to_vec()
            };
            results.push(vec);
        }

        Ok(results)
    }
}

/// Matryoshka Representation Learning (MRL)：將 768 維向量截斷至前 `target_dim` 維後重新進行 L2 正規化。
///
/// 截斷後的向量不再是單位向量，必須重新 L2 normalize，餘弦相似度與內積才會準確。
pub fn truncate_and_normalize(vector: &[f32], target_dim: usize) -> Result<Vec<f32>> {
    if target_dim == 0 || target_dim > vector.len() {
        return Err(anyhow!(
            "Invalid target dimension {} for vector of size {}",
            target_dim,
            vector.len()
        ));
    }

    let truncated = &vector[..target_dim];
    let norm_sq: f32 = truncated.iter().map(|&x| x * x).sum();
    let norm = norm_sq.sqrt().max(1e-12);

    Ok(truncated.iter().map(|&x| x / norm).collect())
}

/// 計算兩個同維度向量的餘弦相似度（範圍 -1.0 ~ 1.0）。
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(anyhow!(
            "Vector dimension mismatch: {} vs {}",
            a.len(),
            b.len()
        ));
    }
    let mut dot = 0.0f32;
    let mut norm_a_sq = 0.0f32;
    let mut norm_b_sq = 0.0f32;

    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a_sq += x * x;
        norm_b_sq += y * y;
    }

    let norm = (norm_a_sq * norm_b_sq).sqrt().max(1e-12);
    Ok(dot / norm)
}
