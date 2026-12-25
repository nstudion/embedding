//! 純 Rust 影像前處理與 Gemma 4 視覺編碼器（`vision_encoder_q4.onnx`）。
//!
//! ## 資料流總覽
//! ```text
//! 原始圖片 ─▶ 等比例縮放至 48 的倍數 (Catmull-Rom) ─▶ RGB 歸一化 [0, 1]
//!         ─▶ 切為 16×16 Patch + 2D 網格位置編碼 (pixel_position_ids)
//!         ─▶ 補齊至 MAX_PATCHES (2520) ─▶ VisionEncoder ONNX ─▶ [num_soft_tokens, 512]
//! ```
//!
//! 之所以縮放目標邊長必須是 `48`（`16 × 3`）的倍數，是因為視覺編碼器內部會把每 `3×3` 個
//! `16×16` patch 做一次空間 pooling 濃縮成 1 個 soft token（單張圖最多產生 280 個 soft tokens）。

use anyhow::{Result, anyhow};
use image::{DynamicImage, GenericImageView, imageops::FilterType};
use ndarray::Array2;
use ort::inputs;
use ort::session::Session;
use ort::session::builder::AutoDevicePolicy;
use ort::value::Value;
use std::path::Path;

/// 每個影像 patch 的邊長（像素）。
pub const PATCH_SIZE: u32 = 16;
/// 視覺編碼器空間降採樣（pooling）的核大小：每 `3×3 = 9` 個 patch 聚合成 1 個 soft token。
pub const POOLING_KERNEL_SIZE: u32 = 3;
/// 單張圖片最多輸出的 soft token 數量（對應 `models/config.json` 的 `vision_soft_tokens_per_image`）。
pub const MAX_SOFT_TOKENS: u32 = 280;
/// 單張圖片允許的最大 patch 數：`280 × 9 = 2,520`。
pub const MAX_PATCHES: u32 = MAX_SOFT_TOKENS * (POOLING_KERNEL_SIZE * POOLING_KERNEL_SIZE); // 2520
/// 單一 patch 展平後的維度：`16 × 16 × 3 (RGB) = 768`。
pub const PATCH_DIM: usize = (PATCH_SIZE * PATCH_SIZE * 3) as usize; // 768

/// 單一影像檔案大小上限（50 MiB）。
pub const MAX_IMAGE_FILE_BYTES: u64 = 50 * 1024 * 1024;
/// 影像解碼記憶體上限（256 MiB），防範解壓縮炸彈耗盡記憶體。
pub const MAX_IMAGE_DECODE_ALLOC: u64 = 256 * 1024 * 1024;
/// 單邊最大影像像素上限（16,384 px）。
pub const MAX_IMAGE_DIM: u32 = 16_384;

/// 封裝視覺 ONNX Session 的編碼器，負責把圖片轉成主模型可吃的 soft tokens。
pub struct VisionEncoder {
    session: Session,
}

impl VisionEncoder {
    /// 從 ONNX 檔案載入視覺編碼器（強制 CPU 執行以避免 macOS CoreML 問題）。
    pub fn new<P: AsRef<Path>>(model_path: P, env: &ort::environment::Environment) -> Result<Self> {
        Self::new_with_threads(model_path, env, None)
    }

    /// 從 ONNX 檔案載入視覺編碼器，並可選指定 intra-op 執行緒數。
    pub fn new_with_threads<P: AsRef<Path>>(
        model_path: P,
        env: &ort::environment::Environment,
        intra_threads: Option<usize>,
    ) -> Result<Self> {
        let model_path = model_path.as_ref();
        if !model_path.exists() {
            return Err(anyhow!(
                "Vision encoder file not found: {}",
                model_path.display()
            ));
        }

        let mut builder = Session::builder(env)
            .map_err(|e| anyhow!("Failed to create SessionBuilder for vision: {e}"))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| anyhow!("Failed to set vision device policy: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow!("Failed to set vision inter-op threads: {e}"))?;
        if let Some(threads) = intra_threads.filter(|&n| n > 0) {
            builder = builder
                .with_intra_threads(threads)
                .map_err(|e| anyhow!("Failed to set vision intra-op threads: {e}"))?;
        }
        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load vision ONNX model: {e}"))?;

        Ok(Self { session })
    }

    /// 讀取圖片檔案並編碼為形狀 `[num_soft_tokens, 512]` 的視覺特徵張量與 token 數。
    pub fn encode_image<P: AsRef<Path>>(&mut self, image_path: P) -> Result<(Array2<f32>, usize)> {
        let image_path = image_path.as_ref();
        let file_len = std::fs::metadata(image_path)?.len();
        if file_len > MAX_IMAGE_FILE_BYTES {
            return Err(anyhow!(
                "Image file {} is too large ({file_len} bytes, max {MAX_IMAGE_FILE_BYTES} bytes)",
                image_path.display()
            ));
        }
        let mut reader = image::ImageReader::open(image_path)?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_IMAGE_DIM);
        limits.max_image_height = Some(MAX_IMAGE_DIM);
        limits.max_alloc = Some(MAX_IMAGE_DECODE_ALLOC);
        reader.limits(limits);
        let img = reader.decode()?;
        self.encode_dynamic_image(&img)
    }

    /// 對已載入記憶體的 `DynamicImage` 執行 Gemma 4 影像前處理與視覺編碼器推論。
    pub fn encode_dynamic_image(&mut self, img: &DynamicImage) -> Result<(Array2<f32>, usize)> {
        let (width, height) = img.dimensions();
        let (target_w, target_h) = get_aspect_ratio_preserving_size(
            height,
            width,
            PATCH_SIZE,
            MAX_PATCHES,
            POOLING_KERNEL_SIZE,
        )?;

        // 使用 Catmull-Rom 雙三次插值縮放，與 Hugging Face 前處理器的 bicubic 曲線對齊。
        let resized = img.resize_exact(target_w, target_h, FilterType::CatmullRom);
        let rgb_img = resized.to_rgb8();

        let num_patches_h = target_h / PATCH_SIZE;
        let num_patches_w = target_w / PATCH_SIZE;
        let num_patches = (num_patches_h * num_patches_w) as usize;
        let num_soft_tokens = num_patches / (POOLING_KERNEL_SIZE * POOLING_KERNEL_SIZE) as usize;

        // 預先配置固定長度 MAX_PATCHES (2520) 的緩衝區；未用到的 padding patch 位置填 (-1, -1)。
        let total_pixels = MAX_PATCHES as usize * PATCH_DIM;
        let mut pv_vec = vec![0.0f32; total_pixels];
        let mut pos_vec = vec![-1i64; MAX_PATCHES as usize * 2];

        // 依列優先順序（row-major: [patch_y, patch_x]）擷取每個 16x16 patch 與其 2D 網格座標。
        let mut patch_idx = 0;
        for py in 0..num_patches_h {
            for px in 0..num_patches_w {
                // Record grid position
                pos_vec[patch_idx * 2] = px as i64;
                pos_vec[patch_idx * 2 + 1] = py as i64;

                let start_pixel_x = px * PATCH_SIZE;
                let start_pixel_y = py * PATCH_SIZE;
                let patch_offset = patch_idx * PATCH_DIM;

                // Extract 16x16 RGB pixels normalized to [0.0, 1.0]
                let mut p_offset = 0;
                for y in 0..PATCH_SIZE {
                    for x in 0..PATCH_SIZE {
                        let pixel = rgb_img.get_pixel(start_pixel_x + x, start_pixel_y + y);
                        pv_vec[patch_offset + p_offset] = pixel[0] as f32 / 255.0;
                        pv_vec[patch_offset + p_offset + 1] = pixel[1] as f32 / 255.0;
                        pv_vec[patch_offset + p_offset + 2] = pixel[2] as f32 / 255.0;
                        p_offset += 3;
                    }
                }

                patch_idx += 1;
            }
        }

        let pv_tensor =
            ndarray::Array3::from_shape_vec((1, MAX_PATCHES as usize, PATCH_DIM), pv_vec)?;
        let pos_tensor = ndarray::Array3::from_shape_vec((1, MAX_PATCHES as usize, 2), pos_vec)?;

        let pv_val = Value::from_array(pv_tensor)?;
        let pos_val = Value::from_array(pos_tensor)?;

        let outputs = self.session.run(inputs![
            "pixel_values" => pv_val,
            "pixel_position_ids" => pos_val,
        ])?;

        let feat_ref = outputs
            .get("image_features")
            .ok_or_else(|| anyhow!("image_features output not found in vision encoder"))?;

        let feat_view = feat_ref.try_extract_array::<f32>()?;
        let shape = feat_view.shape();
        if shape.len() != 2 || shape[0] != num_soft_tokens || shape[1] != 512 {
            return Err(anyhow!(
                "Unexpected vision encoder output shape: {:?}, expected [{}, 512]",
                shape,
                num_soft_tokens
            ));
        }

        let feat_array = feat_view.to_owned().into_dimensionality::<ndarray::Ix2>()?;
        Ok((feat_array, num_soft_tokens))
    }
}

/// 依 Gemma 4 視覺規格計算「保持長寬比且對齊 `patch_size × pooling_kernel_size` (48) 倍數」的縮放尺寸。
///
/// 確保總 patch 數不超過 `max_patches` (2520)，同時避免極端細長圖片導致其中一邊縮成 0。
pub fn get_aspect_ratio_preserving_size(
    height: u32,
    width: u32,
    patch_size: u32,
    max_patches: u32,
    pooling_kernel_size: u32,
) -> Result<(u32, u32)> {
    if height == 0 || width == 0 {
        return Err(anyhow!("Image dimensions cannot be 0"));
    }

    let total_px = (height as f64) * (width as f64);
    let target_px = (max_patches as f64) * ((patch_size * patch_size) as f64);
    let factor = (target_px / total_px).sqrt();

    let ideal_h = factor * (height as f64);
    let ideal_w = factor * (width as f64);
    let side_mult = (pooling_kernel_size * patch_size) as f64; // 48.0

    let mut target_h = (ideal_h / side_mult).floor() * side_mult;
    let mut target_w = (ideal_w / side_mult).floor() * side_mult;

    let max_side_len =
        ((max_patches / (pooling_kernel_size * pooling_kernel_size)) as f64) * side_mult;

    if target_h == 0.0 && target_w == 0.0 {
        target_h = side_mult;
        target_w = side_mult;
    } else if target_h == 0.0 {
        target_h = side_mult;
        target_w = ((width as f64 / height as f64).floor() * side_mult).min(max_side_len);
    } else if target_w == 0.0 {
        target_w = side_mult;
        target_h = ((height as f64 / width as f64).floor() * side_mult).min(max_side_len);
    }

    Ok((target_w as u32, target_h as u32))
}
