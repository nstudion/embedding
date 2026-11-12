use anyhow::{anyhow, Result};
use hound::WavReader;
use ndarray::{Array2, Array3};
use ort::inputs;
use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::Value;
use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use std::f32::consts::PI;
use std::path::Path;
use std::sync::Arc;

pub const SAMPLING_RATE: u32 = 16000;
pub const FRAME_LENGTH: usize = 320;
pub const HOP_LENGTH: usize = 160;
pub const FFT_LENGTH: usize = 512;
pub const NUM_MEL_BINS: usize = 128;
pub const NUM_FREQ_BINS: usize = FFT_LENGTH / 2 + 1; // 257
pub const MEL_FLOOR: f32 = 1e-3;
pub const MAX_AUDIO_SEQ_LENGTH: usize = 280;
/// Longest clip (in 16 kHz samples, ~11.2 s) whose encoder output still fits in
/// `MAX_AUDIO_SEQ_LENGTH` soft tokens. Longer clips must be split with [`segment_ranges`].
pub const MAX_AUDIO_SAMPLES: usize = 179_360;
/// Default segment window and overlap used when splitting long recordings.
pub const SEGMENT_SAMPLES: usize = 10 * SAMPLING_RATE as usize;
pub const SEGMENT_OVERLAP_SAMPLES: usize = SAMPLING_RATE as usize;
const _: () = assert!(SEGMENT_SAMPLES <= MAX_AUDIO_SAMPLES && SEGMENT_OVERLAP_SAMPLES < SEGMENT_SAMPLES);
/// Shortest audio the mel front-end accepts (one 321-sample frame after 160 samples of left padding).
pub const MIN_AUDIO_SAMPLES: usize = FRAME_LENGTH + 1 - FRAME_LENGTH / 2;

/// File extensions that [`load_audio_as_16k_mono`] can decode.
pub const AUDIO_EXTENSIONS: &[&str] = &["wav", "mp3", "m4a", "aac", "mp4", "flac", "ogg", "oga"];

/// True if the path has one of the [`AUDIO_EXTENSIONS`] (case-insensitive).
pub fn is_audio_path<P: AsRef<Path>>(path: P) -> bool {
    path.as_ref()
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| AUDIO_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// Number of soft tokens the audio encoder produces for `num_samples` of 16 kHz audio
/// (before the `MAX_AUDIO_SEQ_LENGTH` cap).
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

/// Split `len` samples into overlapping `[start, end)` windows of at most `window` samples,
/// advancing by `window - overlap`. A trailing window shorter than `overlap` (already covered
/// by the previous window) is dropped. Audio that fits in one window yields a single range.
pub fn segment_ranges(len: usize, window: usize, overlap: usize) -> Vec<(usize, usize)> {
    assert!(window > overlap, "segment window must be larger than the overlap");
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

/// Audio encoder session wrapper
pub struct AudioEncoder {
    session: Session,
    mel_filters: Vec<f32>, // flattened (257, 128)
    hann_window: Vec<f32>,
    fft_plan: Arc<dyn rustfft::Fft<f32>>,
}

impl AudioEncoder {
    /// Load audio encoder from ONNX file
    pub fn new<P: AsRef<Path>>(
        model_path: P,
        env: &ort::environment::Environment,
    ) -> Result<Self> {
        let model_path = model_path.as_ref();
        if !model_path.exists() {
            return Err(anyhow!(
                "Audio encoder file not found: {}",
                model_path.display()
            ));
        }

        let session = Session::builder(env)
            .map_err(|e| anyhow!("Failed to create SessionBuilder for audio: {e}"))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| anyhow!("Failed to set audio device policy: {e}"))?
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

    /// Load and encode an audio file (≤ ~11 s) into multimodal audio features of shape [num_soft_tokens, 512]
    pub fn encode_audio<P: AsRef<Path>>(&mut self, audio_path: P) -> Result<(Array2<f32>, usize)> {
        let samples = load_audio_as_16k_mono(audio_path)?;
        self.encode_samples(&samples)
    }

    /// Encode raw 16kHz mono audio samples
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

        let input_features = Array3::from_shape_vec(
            (1, num_frames, NUM_MEL_BINS),
            mel_spec,
        )?;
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

    /// Compute Log Mel Spectrogram using exact Gemma 4 audio parameters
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
            for j in FRAME_LENGTH..FFT_LENGTH {
                buffer[j] = Complex::new(0.0, 0.0);
            }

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
                for f in 0..NUM_FREQ_BINS {
                    let weight = self.mel_filters[f * NUM_MEL_BINS + m];
                    mel_energy += mag_spec[f] * weight;
                }
                // log(mel_energy + mel_floor)
                let log_mel = (mel_energy + MEL_FLOOR).ln();
                result.push(log_mel);
            }
        }

        Ok(result)
    }
}

/// Create HTK Mel Filterbank matching transformers.audio_utils.mel_filter_bank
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

/// Load any supported audio file (see [`AUDIO_EXTENSIONS`]) as 16 kHz mono float32.
///
/// WAV goes through `hound` (the reference path for numeric parity); other formats are
/// decoded with symphonia.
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
    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();

    let raw_samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect(),
        hound::SampleFormat::Int => {
            let max_val = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| (s.unwrap_or(0) as f32) / max_val)
                .collect()
        }
    };

    Ok(to_16k_mono(raw_samples, spec.channels as usize, spec.sample_rate))
}

/// Decode a compressed or container audio file (mp3, m4a/aac, flac, ogg/vorbis, ...) with symphonia.
fn decode_with_symphonia(path: &Path) -> Result<Vec<f32>> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error as SymError;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file = std::fs::File::open(path)
        .map_err(|e| anyhow!("Failed to open audio file {}: {e}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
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
            Err(e) => return Err(anyhow!("Failed to read audio packet from {}: {e}", path.display())),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let channels = buf.spec().channels().count();
                let rate = buf.spec().rate();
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

/// Down-mix interleaved samples to mono and resample to 16 kHz (linear interpolation).
pub fn to_16k_mono(interleaved: Vec<f32>, channels: usize, sample_rate: u32) -> Vec<f32> {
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
