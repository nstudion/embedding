use anyhow::{anyhow, Result};
use image::{imageops::FilterType, DynamicImage, GenericImageView};
use ndarray::Array2;
use ort::inputs;
use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::Value;
use std::path::Path;

pub const PATCH_SIZE: u32 = 16;
pub const POOLING_KERNEL_SIZE: u32 = 3;
pub const MAX_SOFT_TOKENS: u32 = 280;
pub const MAX_PATCHES: u32 = MAX_SOFT_TOKENS * (POOLING_KERNEL_SIZE * POOLING_KERNEL_SIZE); // 2520
pub const PATCH_DIM: usize = (PATCH_SIZE * PATCH_SIZE * 3) as usize; // 768

/// Vision encoder session wrapper
pub struct VisionEncoder {
    session: Session,
}

impl VisionEncoder {
    /// Load vision encoder from ONNX file
    pub fn new<P: AsRef<Path>>(
        model_path: P,
        env: &ort::environment::Environment,
    ) -> Result<Self> {
        let model_path = model_path.as_ref();
        if !model_path.exists() {
            return Err(anyhow!(
                "Vision encoder file not found: {}",
                model_path.display()
            ));
        }

        let session = Session::builder(env)
            .map_err(|e| anyhow!("Failed to create SessionBuilder for vision: {e}"))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| anyhow!("Failed to set vision device policy: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load vision ONNX model: {e}"))?;

        Ok(Self { session })
    }

    /// Encode an image into multimodal vision features of shape [num_soft_tokens, 512]
    pub fn encode_image<P: AsRef<Path>>(&mut self, image_path: P) -> Result<(Array2<f32>, usize)> {
        let img = image::open(image_path)?;
        self.encode_dynamic_image(&img)
    }

    /// Encode a pre-loaded DynamicImage
    pub fn encode_dynamic_image(&mut self, img: &DynamicImage) -> Result<(Array2<f32>, usize)> {
        let (width, height) = img.dimensions();
        let (target_w, target_h) = get_aspect_ratio_preserving_size(
            height,
            width,
            PATCH_SIZE,
            MAX_PATCHES,
            POOLING_KERNEL_SIZE,
        )?;

        // Resize image to target dimensions
        let resized = img.resize_exact(target_w, target_h, FilterType::CatmullRom);
        let rgb_img = resized.to_rgb8();

        let num_patches_h = target_h / PATCH_SIZE;
        let num_patches_w = target_w / PATCH_SIZE;
        let num_patches = (num_patches_h * num_patches_w) as usize;
        let num_soft_tokens = num_patches / (POOLING_KERNEL_SIZE * POOLING_KERNEL_SIZE) as usize;

        // Allocate buffers for max_patches
        let total_pixels = MAX_PATCHES as usize * PATCH_DIM;
        let mut pv_vec = vec![0.0f32; total_pixels];
        let mut pos_vec = vec![-1i64; MAX_PATCHES as usize * 2];

        // Extract patches in row-major order: [patch_y, patch_x]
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

        let pv_tensor = ndarray::Array3::from_shape_vec(
            (1, MAX_PATCHES as usize, PATCH_DIM),
            pv_vec,
        )?;
        let pos_tensor = ndarray::Array3::from_shape_vec(
            (1, MAX_PATCHES as usize, 2),
            pos_vec,
        )?;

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

/// Compute target dimensions preserving aspect ratio according to Gemma 4 vision specs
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

    let max_side_len = ((max_patches / (pooling_kernel_size * pooling_kernel_size)) as f64) * side_mult;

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
