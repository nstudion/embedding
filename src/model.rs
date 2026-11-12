use anyhow::{anyhow, Result};
use ndarray::Array2;
use ort::inputs;
use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::Value;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tokenizers::{PaddingParams, TruncationParams, Tokenizer};

use crate::audio::{self, AudioEncoder};
use crate::task::TaskType;
use crate::vision::VisionEncoder;

pub const DEFAULT_MAX_LENGTH: usize = 8192;
pub const BASE_EMBEDDING_DIM: usize = 768;

// Gemma 4 Special Token IDs
pub const BOS_TOKEN_ID: i64 = 2;
pub const EOS_TOKEN_ID: i64 = 1;
pub const BOI_TOKEN_ID: i64 = 255999;   // <|image>
pub const IMAGE_TOKEN_ID: i64 = 258880; // <|image|>
pub const EOI_TOKEN_ID: i64 = 258882;   // <image|>
pub const BOA_TOKEN_ID: i64 = 256000;   // <|audio>
pub const AUDIO_TOKEN_ID: i64 = 258881; // <|audio|>
pub const EOA_TOKEN_ID: i64 = 258883;   // <audio|>

/// Which media encoder produced the soft-token features passed to the main model.
#[derive(Debug, Clone, Copy)]
enum Media {
    Image,
    Audio,
}

/// Embedding of one time window of a longer recording.
#[derive(Debug, Clone)]
pub struct AudioSegment {
    pub start_secs: f32,
    pub end_secs: f32,
    pub embedding: Vec<f32>,
}

static GLOBAL_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Returns the process-global ONNX Runtime environment
pub fn get_or_init_env() -> Result<&'static ort::environment::Environment> {
    if let Some(env) = GLOBAL_ENV.get() {
        return Ok(env);
    }
    let _guard = ENV_LOCK.lock().unwrap();
    if let Some(env) = GLOBAL_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .build()
        .map_err(|e| anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;
    let _ = GLOBAL_ENV.set(env);
    Ok(GLOBAL_ENV.get().expect("Global environment was just set"))
}

/// EmbeddingGemma 2 Multimodal Inference Engine
pub struct EmbeddingGemma {
    tokenizer: Tokenizer,
    session: Session,
    vision_encoder: Option<VisionEncoder>,
    audio_encoder: Option<AudioEncoder>,
    max_length: usize,
}

impl EmbeddingGemma {
    /// Load model from a directory containing `model_q4.onnx` (or `model.onnx`) and `tokenizer.json`
    pub fn new<P: AsRef<Path>>(model_dir: P) -> Result<Self> {
        let dir = model_dir.as_ref();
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

        Self::new_with_components(
            model_path,
            tokenizer_path,
            vision_path,
            audio_path,
            DEFAULT_MAX_LENGTH,
        )
    }

    /// Load model with explicit paths to all modal encoders
    pub fn new_with_components<P1: AsRef<Path>, P2: AsRef<Path>>(
        model_path: P1,
        tokenizer_path: P2,
        vision_path: Option<PathBuf>,
        audio_path: Option<PathBuf>,
        max_length: usize,
    ) -> Result<Self> {
        let model_path = model_path.as_ref();
        let tokenizer_path = tokenizer_path.as_ref();

        if !model_path.exists() {
            return Err(anyhow!("Model file does not exist: {}", model_path.display()));
        }
        if !tokenizer_path.exists() {
            return Err(anyhow!("Tokenizer file does not exist: {}", tokenizer_path.display()));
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

        // Load main model with PreferCPU policy to avoid CoreML empty tensor issues on macOS
        let session = Session::builder(env)
            .map_err(|e| anyhow!("Failed to create SessionBuilder: {e}"))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| anyhow!("Failed to set device policy: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load ONNX model: {e}"))?;

        let vision_encoder = match vision_path {
            Some(p) if p.exists() => {
                match VisionEncoder::new(&p, env) {
                    Ok(enc) => Some(enc),
                    Err(e) => {
                        eprintln!("Warning: Failed to load vision encoder at {}: {e}", p.display());
                        None
                    }
                }
            }
            _ => None,
        };

        let audio_encoder = match audio_path {
            Some(p) if p.exists() => {
                match AudioEncoder::new(&p, env) {
                    Ok(enc) => Some(enc),
                    Err(e) => {
                        eprintln!("Warning: Failed to load audio encoder at {}: {e}", p.display());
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

    /// Check if vision encoder is loaded
    pub fn has_vision(&self) -> bool {
        self.vision_encoder.is_some()
    }

    /// Check if audio encoder is loaded
    pub fn has_audio(&self) -> bool {
        self.audio_encoder.is_some()
    }

    /// Set maximum sequence length (up to 8192)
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

    /// Encode a single text string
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

    /// Encode a document with a clean title (not polluted with chunk IDs)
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

    /// Encode a batch of texts with the same task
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

    /// Encode an image file into the shared 768d vector space
    pub fn encode_image<P: AsRef<Path>>(
        &mut self,
        image_path: P,
        prompt: Option<&str>,
        dimension: Option<usize>,
    ) -> Result<Vec<f32>> {
        let vision_encoder = self
            .vision_encoder
            .as_mut()
            .ok_or_else(|| anyhow!("Vision encoder is not loaded. Ensure vision_encoder_q4.onnx exists in models/"))?;

        let (image_features, num_soft_tokens) = vision_encoder.encode_image(image_path)?;
        self.run_media(Media::Image, image_features, num_soft_tokens, prompt, dimension)
    }

    /// Encode an audio file into the shared 768d vector space.
    ///
    /// Clips up to ~11 s are embedded directly. Longer recordings are split into
    /// overlapping segments (see [`encode_audio_segments`](Self::encode_audio_segments))
    /// and the result is the L2-normalized mean of the segment embeddings, which suits
    /// a query vector. For indexing, prefer one document per segment.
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

    /// Encode raw 16 kHz mono samples (at most [`audio::MAX_AUDIO_SAMPLES`]) into one embedding.
    pub fn encode_audio_samples(
        &mut self,
        samples: &[f32],
        prompt: Option<&str>,
        dimension: Option<usize>,
    ) -> Result<Vec<f32>> {
        let audio_encoder = self
            .audio_encoder
            .as_mut()
            .ok_or_else(|| anyhow!("Audio encoder is not loaded. Ensure audio_encoder_q4.onnx exists in models/"))?;

        let (audio_features, num_soft_tokens) = audio_encoder.encode_samples(samples)?;
        self.run_media(Media::Audio, audio_features, num_soft_tokens, prompt, dimension)
    }

    /// Load an audio file of any length and embed it as overlapping ~10 s segments
    /// (1 s overlap). Short clips yield a single segment.
    pub fn encode_audio_segments<P: AsRef<Path>>(
        &mut self,
        audio_path: P,
        prompt: Option<&str>,
        dimension: Option<usize>,
    ) -> Result<Vec<AudioSegment>> {
        let samples = audio::load_audio_as_16k_mono(audio_path)?;
        self.encode_audio_sample_segments(&samples, prompt, dimension)
    }

    /// Segment-wise embedding of in-memory 16 kHz mono samples.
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
                    embedding: self.encode_audio_samples(&samples[start..end], prompt, dimension)?,
                })
            })
            .collect()
    }

    /// Run the main model on one image or audio item:
    /// `[BOS, BOI|BOA, IMAGE|AUDIO × n, EOI|EOA, prompt tokens..., EOS]`.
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
            let enc = self.tokenizer.encode(p, false)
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

    /// Low-level batch encoding on pre-formatted text strings
    fn encode_raw_batch(
        &mut self,
        texts: &[&str],
        dimension: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        // Configure padding without cloning entire tokenizer
        self.tokenizer
            .with_padding(Some(PaddingParams {
                strategy: tokenizers::PaddingStrategy::BatchLongest,
                ..Default::default()
            }));

        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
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

        let emb_ref = outputs
            .get("sentence_embedding")
            .ok_or_else(|| anyhow!("Output 'sentence_embedding' not found in session"))?;

        let emb_array = emb_ref.try_extract_array::<f32>()?;
        let full_slice = emb_array
            .as_slice()
            .ok_or_else(|| anyhow!("Failed to convert tensor to slice"))?;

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

/// Truncates an embedding vector to a target Matryoshka dimension and applies L2 re-normalization.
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

/// Computes the cosine similarity between two vectors.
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
