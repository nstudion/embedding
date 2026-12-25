use embedding_gemma_2::audio::create_htk_mel_filterbank;
use embedding_gemma_2::model::{cosine_similarity, truncate_and_normalize};
use embedding_gemma_2::task::TaskType;
use embedding_gemma_2::vector_store::{Document, VectorStore};
use embedding_gemma_2::vision::get_aspect_ratio_preserving_size;
use std::collections::HashMap;

#[test]
fn test_task_type_prefixes() {
    assert_eq!(
        TaskType::SearchQuery.prompt_prefix(),
        "task: search result | query: "
    );
    assert_eq!(TaskType::Document.prompt_prefix(), "title: none | text: ");
    assert_eq!(
        TaskType::SentenceSimilarity.prompt_prefix(),
        "task: sentence similarity | query: "
    );
    assert_eq!(
        TaskType::CodeRetrieval.prompt_prefix(),
        "task: code retrieval | query: "
    );
    assert_eq!(TaskType::Raw.prompt_prefix(), "");

    let formatted = TaskType::SearchQuery.format_text("hello");
    assert_eq!(formatted, "task: search result | query: hello");

    let doc = TaskType::format_document(Some("My Doc"), "Body content");
    assert_eq!(doc, "title: My Doc | text: Body content");

    let doc_none = TaskType::format_document(None, "Body content");
    assert_eq!(doc_none, "title: none | text: Body content");
}

#[test]
fn test_truncate_and_normalize() {
    let original = vec![3.0f32, 4.0, 0.0, 0.0];
    let truncated = truncate_and_normalize(&original, 2).unwrap();
    assert_eq!(truncated.len(), 2);
    // Norm of [3.0, 4.0] is 5.0 -> [0.6, 0.8]
    assert!((truncated[0] - 0.6).abs() < 1e-6);
    assert!((truncated[1] - 0.8).abs() < 1e-6);

    let l2: f32 = truncated.iter().map(|&x| x * x).sum::<f32>().sqrt();
    assert!((l2 - 1.0).abs() < 1e-6);
}

#[test]
fn test_cosine_similarity() {
    let a = vec![1.0f32, 0.0, 0.0];
    let b = vec![1.0f32, 0.0, 0.0];
    let c = vec![0.0f32, 1.0, 0.0];

    assert!((cosine_similarity(&a, &b).unwrap() - 1.0).abs() < 1e-6);
    assert!((cosine_similarity(&a, &c).unwrap() - 0.0).abs() < 1e-6);
}

#[test]
fn test_aspect_ratio_preserving_size() {
    let (tw, th) = get_aspect_ratio_preserving_size(256, 256, 16, 2520, 3).unwrap();
    assert_eq!(tw, 768);
    assert_eq!(th, 768);
    assert_eq!(tw % 48, 0);
    assert_eq!(th % 48, 0);

    let patches = (tw / 16) * (th / 16);
    assert!(patches <= 2520);
}

#[test]
fn test_htk_mel_filterbank() {
    let bank = create_htk_mel_filterbank(257, 128, 0.0, 8000.0, 16000.0);
    assert_eq!(bank.len(), 257 * 128);

    // Filterbank values must be in [0.0, 1.0]
    for &val in &bank {
        assert!((0.0..=1.0).contains(&val));
    }
}

#[test]
fn test_vector_store() {
    let mut store = VectorStore::new(4);
    let doc1 = Document {
        id: "doc1".to_string(),
        title: Some("Rust".to_string()),
        content: "Rust language".to_string(),
        embedding: vec![1.0, 0.0, 0.0, 0.0],
        metadata: HashMap::new(),
    };
    let doc2 = Document {
        id: "doc2".to_string(),
        title: Some("Python".to_string()),
        content: "Python language".to_string(),
        embedding: vec![0.0, 1.0, 0.0, 0.0],
        metadata: HashMap::new(),
    };

    store.add(doc1).unwrap();
    store.add(doc2).unwrap();
    assert_eq!(store.len(), 2);

    let results = store.search(&[1.0, 0.0, 0.0, 0.0], 1).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].id, "doc1");
    assert!((results[0].score - 1.0).abs() < 1e-5);

    // Dimension mismatch should return error
    let err = store.search(&[1.0, 0.0], 1);
    assert!(err.is_err());
}

#[test]
fn test_max_audio_samples_matches_token_limit() {
    use embedding_gemma_2::audio::{
        MAX_AUDIO_SAMPLES, MAX_AUDIO_SEQ_LENGTH, soft_tokens_for_samples,
    };
    assert_eq!(
        soft_tokens_for_samples(MAX_AUDIO_SAMPLES),
        MAX_AUDIO_SEQ_LENGTH
    );
    assert_eq!(
        soft_tokens_for_samples(MAX_AUDIO_SAMPLES + 1),
        MAX_AUDIO_SEQ_LENGTH + 1
    );
}

#[test]
fn test_segment_ranges() {
    use embedding_gemma_2::audio::segment_ranges;
    // Fits in one window.
    assert_eq!(segment_ranges(50, 100, 10), vec![(0, 50)]);
    assert_eq!(segment_ranges(100, 100, 10), vec![(0, 100)]);
    // Step 90; the last window is clipped to the end.
    assert_eq!(
        segment_ranges(250, 100, 10),
        vec![(0, 100), (90, 190), (180, 250)]
    );
    // A tail no longer than the overlap is already covered and gets no window of its own.
    assert_eq!(segment_ranges(190, 100, 10), vec![(0, 100), (90, 190)]);
    assert_eq!(
        segment_ranges(195, 100, 10),
        vec![(0, 100), (90, 190), (180, 195)]
    );
    // Every sample is covered and no window exceeds the limit.
    for len in [1, 99, 101, 1000, 12345] {
        let r = segment_ranges(len, 100, 10);
        assert_eq!(r.first().unwrap().0, 0);
        assert_eq!(r.last().unwrap().1, len);
        assert!(r.iter().all(|(s, e)| e - s <= 100 && e > s));
        assert!(r.windows(2).all(|w| w[1].0 < w[0].1));
    }
}

#[test]
fn test_is_audio_path() {
    use embedding_gemma_2::audio::is_audio_path;
    assert!(is_audio_path("memo.m4a"));
    assert!(is_audio_path("MEMO.MP3"));
    assert!(is_audio_path("a/b/c.flac"));
    assert!(!is_audio_path("note.md"));
    assert!(!is_audio_path("noext"));
}

#[test]
fn test_to_16k_mono() {
    use embedding_gemma_2::audio::to_16k_mono;
    // Stereo down-mix.
    assert_eq!(
        to_16k_mono(vec![1.0, 0.0, 0.5, 0.5], 2, 16000),
        vec![0.5, 0.5]
    );
    // 32 kHz -> 16 kHz halves the length.
    assert_eq!(to_16k_mono(vec![0.0; 3200], 1, 32000).len(), 1600);
    assert!(to_16k_mono(Vec::new(), 1, 44100).is_empty());
}

#[test]
fn test_decode_compressed_audio_matches_wav() {
    // docs/test_tone.m4a is docs/test_tone.wav encoded as AAC:
    // `afconvert -f m4af -d aac docs/test_tone.wav docs/test_tone.m4a`
    use embedding_gemma_2::audio::load_audio_as_16k_mono;
    let wav = load_audio_as_16k_mono("docs/test_tone.wav").unwrap();
    let m4a = load_audio_as_16k_mono("docs/test_tone.m4a").unwrap();
    // AAC adds ~2k samples of encoder priming/padding that symphonia does not trim for
    // afconvert output, so allow up to 0.25 s of length slack.
    let diff = wav.len().abs_diff(m4a.len());
    assert!(
        diff < 16000 / 4,
        "wav {} vs m4a {} samples",
        wav.len(),
        m4a.len()
    );
    let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    assert!((rms(&wav) - rms(&m4a)).abs() < 0.05);
}

#[test]
fn test_malformed_wav_rejected_without_panic_or_oom() {
    use embedding_gemma_2::audio::{load_wav_as_16k_mono, to_16k_mono};

    fn write_wav(
        path: &std::path::Path,
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        data: &[u8],
    ) {
        let block_align = channels.saturating_mul(bits_per_sample / 8).max(1);
        let byte_rate = sample_rate.saturating_mul(block_align as u32);
        let mut buf = Vec::with_capacity(44 + data.len());
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36u32 + data.len() as u32).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&bits_per_sample.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
        buf.extend_from_slice(data);
        std::fs::write(path, buf).unwrap();
    }

    let tmp = tempfile::tempdir().unwrap();
    for (name, ch, sr, bits) in [
        ("zero_rate.wav", 1, 0, 16),
        ("upsample_bomb.wav", 1, 1, 16),
        ("zero_ch.wav", 0, 16000, 16),
        ("zero_bits.wav", 1, 16000, 0),
    ] {
        let p = tmp.path().join(name);
        write_wav(&p, ch, sr, bits, &[0u8; 64]);
        assert!(
            load_wav_as_16k_mono(&p).is_err(),
            "{name} should return Err"
        );
    }

    assert!(to_16k_mono(vec![0.1, 0.2], 0, 16000).is_empty());
    assert!(to_16k_mono(vec![0.1, 0.2], 1, 0).is_empty());
}

#[test]
fn test_sanitize_multimodal_tokens() {
    use embedding_gemma_2::sanitize_multimodal_tokens;

    let raw = "note with <|image|>, <|audio|>, <|video|>, <|image>, <image|>, <|audio>, <audio|>";
    let clean = sanitize_multimodal_tokens(raw);
    for tok in [
        "<|image|>",
        "<|audio|>",
        "<|video|>",
        "<|image>",
        "<image|>",
        "<|audio>",
        "<audio|>",
    ] {
        assert!(!clean.contains(tok), "still contains {tok}: {clean}");
    }
    assert!(clean.contains("note with"));
}
