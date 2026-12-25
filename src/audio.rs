//! 純 Rust 聲學前處理與 Gemma 4 音訊編碼器（`audio_encoder_q4.onnx`）。
//!
//! ## 資料流總覽
//! ```text
//! 音訊檔 (wav/mp3/m4a/flac/ogg) ─▶ 16 kHz 單聲道 PCM ─▶ (長錄音切為 10s / 1s 重疊片段)
//!   ─▶ 左側補 160 點零 ─▶ 320 點 Hann 窗 ─▶ 512 點 STFT 振幅譜 (257 bins)
//!   ─▶ 128 通道 HTK 梅爾濾波器組 ─▶ ln(E + 1e-3) ─▶ AudioEncoder ONNX ─▶ [num_soft_tokens, 512]
//! ```
//!
//! ## 數值對齊原則
//! 本模組的 STFT、Hann 窗與 HTK Mel filterbank 與 Hugging Face `transformers.audio_utils`
//! 保持 `< 1e-7` 的數值一致度（見 `tests/multimodal_tests.rs`），請勿隨意更動 DSP 常數。

use anyhow::{Result, anyhow};
use hound::WavReader;
use ndarray::{Array2, Array3};
use ort::inputs;
use ort::session::Session;
use ort::session::builder::AutoDevicePolicy;
use ort::value::Value;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use std::f32::consts::PI;
use std::path::Path;
use std::sync::Arc;

/// 目標取樣率：16 kHz。
pub const SAMPLING_RATE: u32 = 16000;
/// 單一音框長度：320 點（20 ms @ 16 kHz）。
pub const FRAME_LENGTH: usize = 320;
/// 音框滑動步長：160 點（10 ms @ 16 kHz）。
pub const HOP_LENGTH: usize = 160;
/// FFT 點數：512 點（補零後計算頻譜）。
pub const FFT_LENGTH: usize = 512;
/// 梅爾頻譜濾波器數量：128 通道。
pub const NUM_MEL_BINS: usize = 128;
/// 實數訊號單邊頻率 bin 數量：`512 / 2 + 1 = 257`。
pub const NUM_FREQ_BINS: usize = FFT_LENGTH / 2 + 1; // 257
/// 對數梅爾能量的數值下限（防止 `ln(0)`）。
pub const MEL_FLOOR: f32 = 1e-3;
/// 單次呼叫音訊編碼器輸出的最大 soft token 上限（280）。
pub const MAX_AUDIO_SEQ_LENGTH: usize = 280;
/// 單次可送進編碼器的最長音訊樣本數（約 11.2 秒 @ 16 kHz，超過會觸及 280 tokens 上限）；
/// 更長的錄音必須先透過 [`segment_ranges`] 分段。
pub const MAX_AUDIO_SAMPLES: usize = 179_360;
/// 長錄音分段索引的預設視窗長度（10 秒）與前後重疊長度（1 秒）。
pub const SEGMENT_SAMPLES: usize = 10 * SAMPLING_RATE as usize;
pub const SEGMENT_OVERLAP_SAMPLES: usize = SAMPLING_RATE as usize;
const _: () =
    assert!(SEGMENT_SAMPLES <= MAX_AUDIO_SAMPLES && SEGMENT_OVERLAP_SAMPLES < SEGMENT_SAMPLES);
/// 梅爾前端可接受的最短音訊樣本數（加上左側 160 點補零後至少須湊滿 `321` 點）。
pub const MIN_AUDIO_SAMPLES: usize = FRAME_LENGTH + 1 - FRAME_LENGTH / 2;

/// 單一音訊檔案大小上限（100 MiB）。
pub const MAX_AUDIO_FILE_BYTES: u64 = 100 * 1024 * 1024;
/// 解碼並重採樣至 16 kHz 單聲道後的最大樣本數上限（30 分鐘）。
pub const MAX_DECODED_AUDIO_SAMPLES: usize = 30 * 60 * SAMPLING_RATE as usize;
/// 可接受的最低／最高來源取樣率（防止畸形 header 觸發異常升頻 OOM）。
pub const MIN_AUDIO_SAMPLE_RATE: u32 = 1_000;
pub const MAX_AUDIO_SAMPLE_RATE: u32 = 384_000;

/// [`load_audio_as_16k_mono`] 支援解碼的音訊副檔名清單。
pub const AUDIO_EXTENSIONS: &[&str] = &["wav", "mp3", "m4a", "aac", "mp4", "flac", "ogg", "oga"];

/// 檢查路徑副檔名是否屬於支援的音訊格式（不分大小寫）。
pub fn is_audio_path<P: AsRef<Path>>(path: P) -> bool {
    path.as_ref()
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| AUDIO_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// 推算 `num_samples` 個 16 kHz 音訊樣本經過 STFT 與兩次 stride-2 卷積降採樣後會產生的 soft token 數量（未截斷前）。
pub fn soft_tokens_for_samples(num_samples: usize) -> usize {
    let padded = num_samples + FRAME_LENGTH / 2;
    if padded < FRAME_LENGTH + 1 {
        return 0;
    }
    let mut t = (padded - (FRAME_LENGTH + 1)) / HOP_LENGTH + 1;
    for _ in 0..2 {
        t = (t + 2 - 3) / 2 + 1;
    }
    t
}

/// 將總長度 `len` 的樣本切為重疊的 `[start, end)` 視窗（每次前進 `window - overlap`）。
///
/// 若尾端殘餘長度不超過 `overlap`（代表已被前一段完整覆蓋），則不額外產出冗餘片段；
/// 短於單一 `window` 的音訊則直接回傳 `[(0, len)]`。
pub fn segment_ranges(len: usize, window: usize, overlap: usize) -> Vec<(usize, usize)> {
    assert!(
        window > overlap,
        "segment window must be larger than the overlap"
    );
    if len <= window {
        return vec![(0, len)];
    }
    let step = window - overlap;
    let mut ranges = Vec::new();
    let mut start = 0;
    loop {
        let end = (start + window).min(len);
        ranges.push((start, end));
        if end == len {
            break;
        }
        start += step;
        if len - start <= overlap {
            break;
        }
    }
    ranges
}

/// 封裝音訊 ONNX Session 與預先算好的 DSP 查表（Hann 窗、HTK Mel 濾波器組、FFT 計畫）。
pub struct AudioEncoder {
    session: Session,
    /// 展平的 `(257, 128)` 梅爾濾波器矩陣。
    mel_filters: Vec<f32>,
    hann_window: Vec<f32>,
    fft_plan: Arc<dyn rustfft::Fft<f32>>,
}

impl AudioEncoder {
    /// 從 ONNX 檔案載入音訊編碼器並預先建好 Hann 窗、HTK 濾波器與 512 點 FFT plan。
    pub fn new<P: AsRef<Path>>(model_path: P, env: &ort::environment::Environment) -> Result<Self> {
        Self::new_with_threads(model_path, env, None)
    }

    /// 從 ONNX 檔案載入音訊編碼器，並可選指定 intra-op 執行緒數。
    pub fn new_with_threads<P: AsRef<Path>>(
        model_path: P,
        env: &ort::environment::Environment,
        intra_threads: Option<usize>,
    ) -> Result<Self> {
        let model_path = model_path.as_ref();
        if !model_path.exists() {
            return Err(anyhow!(
                "Audio encoder file not found: {}",
                model_path.display()
            ));
        }

        let mut builder = Session::builder(env)
            .map_err(|e| anyhow!("Failed to create SessionBuilder for audio: {e}"))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| anyhow!("Failed to set audio device policy: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow!("Failed to set audio inter-op threads: {e}"))?;
        if let Some(threads) = intra_threads.filter(|&n| n > 0) {
            builder = builder
                .with_intra_threads(threads)
                .map_err(|e| anyhow!("Failed to set audio intra-op threads: {e}"))?;
        }
        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load audio ONNX model: {e}"))?;

        // Precompute Hann window of length 320: 0.5 - 0.5 * cos(2 * PI * n / 320)
        let hann_window: Vec<f32> = (0..FRAME_LENGTH)
            .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f32 / FRAME_LENGTH as f32).cos())
            .collect();

        // Precompute HTK Mel filterbank (257 x 128)
        let mel_filters = create_htk_mel_filterbank(
            NUM_FREQ_BINS,
            NUM_MEL_BINS,
            0.0,
            8000.0,
            SAMPLING_RATE as f32,
        );

        let mut planner = FftPlanner::new();
        let fft_plan = planner.plan_fft_forward(FFT_LENGTH);

        Ok(Self {
            session,
            mel_filters,
            hann_window,
            fft_plan,
        })
    }

    /// 讀取單段短音訊（≤ ~11.2 秒）並編碼成 `[num_soft_tokens, 512]` 特徵張量。
    pub fn encode_audio<P: AsRef<Path>>(&mut self, audio_path: P) -> Result<(Array2<f32>, usize)> {
        let samples = load_audio_as_16k_mono(audio_path)?;
        self.encode_samples(&samples)
    }

    /// 將 16 kHz 單聲道 PCM 樣本轉為 Log-Mel 頻譜圖後送進音訊 ONNX Session。
    pub fn encode_samples(&mut self, samples: &[f32]) -> Result<(Array2<f32>, usize)> {
        if samples.len() < MIN_AUDIO_SAMPLES {
            return Err(anyhow!(
                "Audio is too short: {} samples, need at least {MIN_AUDIO_SAMPLES} (16 kHz)",
                samples.len()
            ));
        }
        if samples.len() > MAX_AUDIO_SAMPLES {
            return Err(anyhow!(
                "Audio clip is too long for one embedding: {:.2}s, max {:.2}s. Split it into segments first.",
                samples.len() as f32 / SAMPLING_RATE as f32,
                MAX_AUDIO_SAMPLES as f32 / SAMPLING_RATE as f32
            ));
        }

        let mel_spec = self.extract_log_mel_spectrogram(samples)?;
        let num_frames = mel_spec.len() / NUM_MEL_BINS;

        // Compute expected soft tokens:
        // t = num_frames
        // for _ in 0..2 { t = (t + 2 - 3) / 2 + 1 }
        // min(t, MAX_AUDIO_SEQ_LENGTH)
        let mut t = num_frames;
        for _ in 0..2 {
            t = (t + 2 - 3) / 2 + 1;
        }
        let num_soft_tokens = t.min(MAX_AUDIO_SEQ_LENGTH);

        let input_features = Array3::from_shape_vec((1, num_frames, NUM_MEL_BINS), mel_spec)?;
        let input_features_mask = Array2::from_elem((1, num_frames), true);

        let in_feat_val = Value::from_array(input_features)?;
        let in_mask_val = Value::from_array(input_features_mask)?;

        let outputs = self.session.run(inputs![
            "input_features" => in_feat_val,
            "input_features_mask" => in_mask_val,
        ])?;

        let feat_ref = outputs
            .get("audio_features")
            .ok_or_else(|| anyhow!("audio_features output not found in audio encoder"))?;

        let feat_view = feat_ref.try_extract_array::<f32>()?;
        let shape = feat_view.shape();
        if shape.len() != 2 || shape[0] != num_soft_tokens || shape[1] != 512 {
            return Err(anyhow!(
                "Unexpected audio encoder output shape: {:?}, expected [{}, 512]",
                shape,
                num_soft_tokens
            ));
        }

        let feat_array = feat_view.to_owned().into_dimensionality::<ndarray::Ix2>()?;
        Ok((feat_array, num_soft_tokens))
    }

    /// 計算與 Gemma 4 完全對齊的對數梅爾頻譜圖（Log-Mel Spectrogram），回傳展平的 `(num_frames, 128)`。
    pub fn extract_log_mel_spectrogram(&self, waveform: &[f32]) -> Result<Vec<f32>> {
        let pad_left = FRAME_LENGTH / 2; // 160 samples
        let mut padded = vec![0.0f32; pad_left + waveform.len()];
        padded[pad_left..].copy_from_slice(waveform);

        let frame_size_for_unfold = FRAME_LENGTH + 1; // 321
        if padded.len() < frame_size_for_unfold {
            return Err(anyhow!("Audio waveform is too short for analysis"));
        }

        let num_frames = (padded.len() - frame_size_for_unfold) / HOP_LENGTH + 1;
        let mut result = Vec::with_capacity(num_frames * NUM_MEL_BINS);

        let mut buffer = vec![Complex::new(0.0f32, 0.0f32); FFT_LENGTH];
        let mut mag_spec = vec![0.0f32; NUM_FREQ_BINS];

        for i in 0..num_frames {
            let start = i * HOP_LENGTH;
            let frame = &padded[start..start + FRAME_LENGTH];

            // Windowing and zero-padding
            for (j, &sample) in frame.iter().enumerate() {
                buffer[j] = Complex::new(sample * self.hann_window[j], 0.0);
            }
            buffer[FRAME_LENGTH..FFT_LENGTH].fill(Complex::new(0.0, 0.0));

            // FFT
            self.fft_plan.process(&mut buffer);

            // Magnitude spectrum for first 257 frequency bins
            for j in 0..NUM_FREQ_BINS {
                let re = buffer[j].re;
                let im = buffer[j].im;
                mag_spec[j] = (re * re + im * im).sqrt();
            }

            // Matrix multiplication with Mel Filterbank (1 x 257) @ (257 x 128)
            for m in 0..NUM_MEL_BINS {
                let mut mel_energy = 0.0f32;
                for (f, &mag) in mag_spec.iter().enumerate() {
                    let weight = self.mel_filters[f * NUM_MEL_BINS + m];
                    mel_energy += mag * weight;
                }
                // log(mel_energy + mel_floor)
                let log_mel = (mel_energy + MEL_FLOOR).ln();
                result.push(log_mel);
            }
        }

        Ok(result)
    }
}

/// 建立與 Hugging Face `transformers.audio_utils.mel_filter_bank`（HTK 刻度、無 slaney 歸一化）一致的三角濾波器組。
pub fn create_htk_mel_filterbank(
    num_frequency_bins: usize,
    num_mel_filters: usize,
    min_frequency: f32,
    max_frequency: f32,
    sampling_rate: f32,
) -> Vec<f32> {
    fn hertz_to_mel(hz: f32) -> f32 {
        2595.0 * (1.0 + hz / 700.0).log10()
    }
    fn mel_to_hertz(mel: f32) -> f32 {
        700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
    }

    let mel_min = hertz_to_mel(min_frequency);
    let mel_max = hertz_to_mel(max_frequency);

    let mel_step = (mel_max - mel_min) / (num_mel_filters + 1) as f32;
    let filter_freqs: Vec<f32> = (0..num_mel_filters + 2)
        .map(|i| mel_to_hertz(mel_min + i as f32 * mel_step))
        .collect();

    let fft_step = (sampling_rate / 2.0) / (num_frequency_bins - 1) as f32;
    let fft_freqs: Vec<f32> = (0..num_frequency_bins)
        .map(|i| i as f32 * fft_step)
        .collect();

    let mut bank = vec![0.0f32; num_frequency_bins * num_mel_filters];

    for m in 0..num_mel_filters {
        let left = filter_freqs[m];
        let center = filter_freqs[m + 1];
        let right = filter_freqs[m + 2];

        let diff_left = center - left;
        let diff_right = right - center;

        for (f, &freq) in fft_freqs.iter().enumerate() {
            let slope = center - freq;
            let down_slope = -slope / diff_left;
            let up_slope = (right - freq) / diff_right;

            let weight = 0.0f32.max(down_slope.min(up_slope));
            bank[f * num_mel_filters + m] = weight;
        }
    }

    bank
}

/// 載入任何支援格式的音訊檔（見 [`AUDIO_EXTENSIONS`]）並轉成 16 kHz 單聲道 `f32` PCM。
///
/// WAV 直接走 `hound`（數值精準基準路徑）；MP3 / M4A / AAC / FLAC / OGG 則交由純 Rust 的 `symphonia` 解碼。
pub fn load_audio_as_16k_mono<P: AsRef<Path>>(path: P) -> Result<Vec<f32>> {
    let path = path.as_ref();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    if ext.as_deref() == Some("wav") {
        load_wav_as_16k_mono(path)
    } else {
        decode_with_symphonia(path)
    }
}

/// Load WAV file and convert to 16kHz mono float32
pub fn load_wav_as_16k_mono<P: AsRef<Path>>(path: P) -> Result<Vec<f32>> {
    let path = path.as_ref();
    let file_len = std::fs::metadata(path)?.len();
    if file_len > MAX_AUDIO_FILE_BYTES {
        return Err(anyhow!(
            "Audio file {} is too large ({file_len} bytes, max {MAX_AUDIO_FILE_BYTES} bytes)",
            path.display()
        ));
    }

    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();
    if spec.channels == 0 {
        return Err(anyhow!(
            "Invalid WAV file {}: channel count is 0",
            path.display()
        ));
    }
    if !(MIN_AUDIO_SAMPLE_RATE..=MAX_AUDIO_SAMPLE_RATE).contains(&spec.sample_rate) {
        return Err(anyhow!(
            "Invalid WAV sample rate {} Hz in {} (expected {MIN_AUDIO_SAMPLE_RATE}..={MAX_AUDIO_SAMPLE_RATE})",
            spec.sample_rate,
            path.display()
        ));
    }
    let frames = (reader.len() as usize) / spec.channels as usize;
    let estimated_resampled = (frames as f64) * (SAMPLING_RATE as f64 / spec.sample_rate as f64);
    if !estimated_resampled.is_finite() || estimated_resampled > MAX_DECODED_AUDIO_SAMPLES as f64 {
        return Err(anyhow!(
            "Decoded audio in {} exceeds maximum allowed duration ({} samples at {SAMPLING_RATE} Hz)",
            path.display(),
            MAX_DECODED_AUDIO_SAMPLES
        ));
    }

    let raw_samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect(),
        hound::SampleFormat::Int => {
            if spec.bits_per_sample == 0 || spec.bits_per_sample > 32 {
                return Err(anyhow!(
                    "Unsupported WAV bits_per_sample {} in {}",
                    spec.bits_per_sample,
                    path.display()
                ));
            }
            let max_val = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| (s.unwrap_or(0) as f32) / max_val)
                .collect()
        }
    };

    Ok(to_16k_mono(
        raw_samples,
        spec.channels as usize,
        spec.sample_rate,
    ))
}

/// Decode a compressed or container audio file (mp3, m4a/aac, flac, ogg/vorbis, ...) with symphonia.
fn decode_with_symphonia(path: &Path) -> Result<Vec<f32>> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error as SymError;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file_len = std::fs::metadata(path)?.len();
    if file_len > MAX_AUDIO_FILE_BYTES {
        return Err(anyhow!(
            "Audio file {} is too large ({file_len} bytes, max {MAX_AUDIO_FILE_BYTES} bytes)",
            path.display()
        ));
    }

    let file = std::fs::File::open(path)
        .map_err(|e| anyhow!("Failed to open audio file {}: {e}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| anyhow!("Unsupported or corrupt audio file {}: {e}", path.display()))?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| anyhow!("No audio track in {}", path.display()))?;
    let track_id = track.id;
    let codec_params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| anyhow!("Track in {} has no audio codec parameters", path.display()))?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(codec_params, &AudioDecoderOptions::default())
        .map_err(|e| anyhow!("No decoder for audio in {}: {e}", path.display()))?;

    let mut interleaved: Vec<f32> = Vec::new();
    let mut packet_buf: Vec<f32> = Vec::new();
    let mut spec: Option<(usize, u32)> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => {
                return Err(anyhow!(
                    "Failed to read audio packet from {}: {e}",
                    path.display()
                ));
            }
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let channels = buf.spec().channels().count();
                let rate = buf.spec().rate();
                if channels == 0 || !(MIN_AUDIO_SAMPLE_RATE..=MAX_AUDIO_SAMPLE_RATE).contains(&rate)
                {
                    return Err(anyhow!(
                        "Invalid decoded audio format in {}: channels={channels}, rate={rate}",
                        path.display()
                    ));
                }
                match spec {
                    None => spec = Some((channels, rate)),
                    Some(s) if s != (channels, rate) => {
                        return Err(anyhow!(
                            "Audio format changes mid-stream in {} ({:?} -> {:?})",
                            path.display(),
                            s,
                            (channels, rate)
                        ));
                    }
                    Some(_) => {}
                }
                packet_buf.resize(buf.samples_interleaved(), 0.0);
                buf.copy_to_slice_interleaved(&mut packet_buf);
                let new_frames = (interleaved.len() + packet_buf.len()) / channels;
                let projected = (new_frames as f64) * (SAMPLING_RATE as f64 / rate as f64);
                if !projected.is_finite() || projected > MAX_DECODED_AUDIO_SAMPLES as f64 {
                    return Err(anyhow!(
                        "Decoded audio in {} exceeds maximum allowed duration ({MAX_DECODED_AUDIO_SAMPLES} samples at {SAMPLING_RATE} Hz)",
                        path.display()
                    ));
                }
                interleaved.extend_from_slice(&packet_buf);
            }
            // Skip corrupt packets, as players do.
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(anyhow!("Failed to decode audio in {}: {e}", path.display())),
        }
    }

    let (channels, rate) =
        spec.ok_or_else(|| anyhow!("No audio could be decoded from {}", path.display()))?;
    Ok(to_16k_mono(interleaved, channels, rate))
}

/// 將多聲道交錯（interleaved）PCM 混音為單聲道，再以線性插值重採樣至 16 kHz。
pub fn to_16k_mono(interleaved: Vec<f32>, channels: usize, sample_rate: u32) -> Vec<f32> {
    if channels == 0 || sample_rate == 0 {
        return Vec::new();
    }
    let mono_samples = if channels > 1 {
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    } else {
        interleaved
    };

    if sample_rate == SAMPLING_RATE || mono_samples.is_empty() {
        return mono_samples;
    }

    let ratio = sample_rate as f64 / SAMPLING_RATE as f64;
    let target_len = ((mono_samples.len() as f64) / ratio).floor() as usize;
    let mut resampled = Vec::with_capacity(target_len);
    for i in 0..target_len {
        let src_idx = (i as f64) * ratio;
        let idx0 = src_idx.floor() as usize;
        let idx1 = (idx0 + 1).min(mono_samples.len() - 1);
        let frac = (src_idx - idx0 as f64) as f32;

        let s0 = mono_samples[idx0];
        let s1 = mono_samples[idx1];
        resampled.push(s0 + frac * (s1 - s0));
    }
    resampled
}
