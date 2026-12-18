use std::path::Path;

/// Extracted lighting, skin-tone, and color-grade fingerprint from a user's "Best Day" reference photo.
/// Sent directly to Metal GPU for real-time 60 FPS Reference-Photo Look Transfer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceLookStats {
    pub active: bool,
    /// Target skin mean RGB (sRGB 0..1)
    pub skin_mean_rgb: [f32; 3],
    /// Target skin contrast spread RGB
    pub skin_std_rgb: [f32; 3],
    /// Target overall exposure luminance (0..1)
    pub target_luma: f32,
    /// Target directional key-light horizontal bias (-1.0 = lit from left, +1.0 = lit from right)
    pub key_azimuth: f32,
    /// Target warmth bias (-1.0 cool .. +1.0 warm)
    pub warmth_bias: f32,
    /// Target saturation multiplier (0.7..1.4)
    pub sat_scale: f32,
}

impl Default for ReferenceLookStats {
    fn default() -> Self {
        Self {
            active: false,
            skin_mean_rgb: [0.76, 0.61, 0.52],
            skin_std_rgb: [0.14, 0.12, 0.11],
            target_luma: 0.52,
            key_azimuth: 0.25,
            warmth_bias: 0.0,
            sat_scale: 1.0,
        }
    }
}

/// Curated studio reference looks (zero photo upload needed) + custom photo extraction.
impl ReferenceLookStats {
    pub fn analyze_image_file(path: &Path) -> Result<(String, Self), String> {
        let img = image::open(path).map_err(|e| format!("Could not read reference photo: {e}"))?;
        let rgb = img.to_rgb8();
        let w = rgb.width() as usize;
        let h = rgb.height() as usize;
        if w < 16 || h < 16 {
            return Err("Reference photo is too small".into());
        }

        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Reference Photo")
            .replace(['_', '-'], " ");

        let stats = Self::analyze_rgb_buffer(rgb.as_raw(), w, h);
        Ok((name, stats))
    }

    pub fn analyze_rgb_buffer(rgb: &[u8], w: usize, h: usize) -> Self {
        let mut skin_sum = [0.0f64; 3];
        let mut skin_sq = [0.0f64; 3];
        let mut skin_w_total = 0.0f64;

        let mut left_luma = 0.0f64;
        let mut left_w = 0.0f64;
        let mut right_luma = 0.0f64;
        let mut right_w = 0.0f64;

        let mut frame_luma_sum = 0.0f64;
        let mut frame_sat_sum = 0.0f64;
        let mut frame_count = 0.0f64;

        // Sample evenly (at most ~256x256 samples for <2ms analysis on 12MP photos)
        let step_x = (w / 256).max(1);
        let step_y = (h / 256).max(1);

        let mut y = 0usize;
        while y < h {
            let fy = y as f32 / h as f32;
            let mut x = 0usize;
            while x < w {
                let fx = x as f32 / w as f32;
                let idx = (y * w + x) * 3;
                let r = rgb[idx] as f32 / 255.0;
                let g = rgb[idx + 1] as f32 / 255.0;
                let b = rgb[idx + 2] as f32 / 255.0;

                let y_lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let maxc = r.max(g).max(b);
                let minc = r.min(g).min(b);
                let sat = if maxc > 1e-4 { (maxc - minc) / maxc } else { 0.0 };

                frame_luma_sum += y_lum as f64;
                frame_sat_sum += sat as f64;
                frame_count += 1.0;

                // YCbCr skin likelihood weighted toward portrait center region
                let cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5;
                let cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5;
                let dcb = (cb - 0.405) / 0.115;
                let dcr = (cr - 0.595) / 0.115;
                let skin_p = (-(dcb * dcb + dcr * dcr) * 1.1).exp();
                let portrait_prior = if fx > 0.15 && fx < 0.85 && fy > 0.08 && fy < 0.88 {
                    1.0
                } else {
                    0.2
                };
                let sw = (skin_p * portrait_prior) as f64;

                if sw > 0.22 && y_lum > 0.10 && y_lum < 0.94 {
                    skin_sum[0] += r as f64 * sw;
                    skin_sum[1] += g as f64 * sw;
                    skin_sum[2] += b as f64 * sw;
                    skin_sq[0] += (r * r) as f64 * sw;
                    skin_sq[1] += (g * g) as f64 * sw;
                    skin_sq[2] += (b * b) as f64 * sw;
                    skin_w_total += sw;

                    if fx < 0.5 {
                        left_luma += y_lum as f64 * sw;
                        left_w += sw;
                    } else {
                        right_luma += y_lum as f64 * sw;
                        right_w += sw;
                    }
                }
                x += step_x;
            }
            y += step_y;
        }

        let target_luma = if frame_count > 0.0 {
            (frame_luma_sum / frame_count) as f32
        } else {
            0.50
        };
        let mean_sat = if frame_count > 0.0 {
            (frame_sat_sum / frame_count) as f32
        } else {
            0.35
        };

        let (skin_mean_rgb, skin_std_rgb) = if skin_w_total > 15.0 {
            let m = [
                (skin_sum[0] / skin_w_total) as f32,
                (skin_sum[1] / skin_w_total) as f32,
                (skin_sum[2] / skin_w_total) as f32,
            ];
            let s = [
                ((skin_sq[0] / skin_w_total - (m[0] as f64).powi(2)).max(0.0025).sqrt()) as f32,
                ((skin_sq[1] / skin_w_total - (m[1] as f64).powi(2)).max(0.0025).sqrt()) as f32,
                ((skin_sq[2] / skin_w_total - (m[2] as f64).powi(2)).max(0.0025).sqrt()) as f32,
            ];
            (m, s)
        } else {
            ([0.74, 0.58, 0.49], [0.13, 0.11, 0.10])
        };

        let key_azimuth = if left_w > 5.0 && right_w > 5.0 {
            let l_avg = (left_luma / left_w) as f32;
            let r_avg = (right_luma / right_w) as f32;
            ((r_avg - l_avg) * 4.0).clamp(-1.0, 1.0)
        } else {
            0.25
        };

        let warmth_bias = ((skin_mean_rgb[0] - skin_mean_rgb[2]) - 0.22).clamp(-0.5, 0.5);
        let sat_scale = (mean_sat / 0.34).clamp(0.75, 1.35);

        Self {
            active: true,
            skin_mean_rgb,
            skin_std_rgb,
            target_luma: target_luma.clamp(0.28, 0.78),
            key_azimuth,
            warmth_bias,
            sat_scale,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_look_extracts_warm_right_key_lighting() {
        let w = 128usize;
        let h = 128usize;
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                // Warm portrait skin lit brighter on the right side
                let shade = if x > w / 2 { 1.0f32 } else { 0.72f32 };
                rgb[idx] = (225.0 * shade) as u8;
                rgb[idx + 1] = (172.0 * shade) as u8;
                rgb[idx + 2] = (138.0 * shade) as u8;
            }
        }
        let stats = ReferenceLookStats::analyze_rgb_buffer(&rgb, w, h);
        assert!(stats.active);
        assert!(stats.key_azimuth > 0.2, "right-lit portrait should yield positive azimuth: {:?}", stats);
        assert!(stats.skin_mean_rgb[0] > stats.skin_mean_rgb[2]);
    }
}
