use crate::iris_tracker::{box_blur_2d, point_in_polygon, smoothstep, EyeGeometry};
use crate::AiError;
use ort::ep;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use tracing::{info, warn};

const MODEL_H: usize = 48;
const MODEL_W: usize = 64;
const PIXEL_CUT_Y: usize = 3;
const PIXEL_CUT_X: usize = 4;

#[derive(Debug, Deserialize)]
struct ResponseCurveFile {
    #[serde(rename = "L")]
    left: EyeCurveRaw,
    #[serde(rename = "R")]
    right: EyeCurveRaw,
}

#[derive(Debug, Deserialize)]
struct EyeCurveRaw {
    h: Vec<[f32; 2]>,
    v: Vec<[f32; 2]>,
}

#[derive(Debug, Clone)]
struct AxisCurve {
    px: Vec<f32>,
    ang: Vec<f32>,
}

impl AxisCurve {
    fn from_pairs(pairs: &[[f32; 2]]) -> Self {
        let mut sorted: Vec<(f32, f32)> = pairs.iter().map(|p| (p[0], p[1])).collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut ang: Vec<f32> = sorted.iter().map(|p| p.0).collect();
        let mut px: Vec<f32> = sorted.iter().map(|p| p.1).collect();
        if px.last().unwrap_or(&0.0) < px.first().unwrap_or(&0.0) {
            ang.reverse();
            px.reverse();
        }
        // Enforce monotone non-decreasing px
        for i in 1..px.len() {
            if px[i] < px[i - 1] {
                px[i] = px[i - 1];
            }
        }
        Self { px, ang }
    }

    fn invert(&self, target_px: f32) -> f32 {
        if self.px.is_empty() {
            return 0.0;
        }
        let lo = self.px[0];
        let hi = *self.px.last().unwrap();
        let x = target_px.clamp(lo, hi);
        for i in 0..self.px.len().saturating_sub(1) {
            if x <= self.px[i + 1] {
                let d = self.px[i + 1] - self.px[i];
                if d.abs() < 1e-6 {
                    return self.ang[i];
                }
                let t = (x - self.px[i]) / d;
                return self.ang[i] + t * (self.ang[i + 1] - self.ang[i]);
            }
        }
        *self.ang.last().unwrap()
    }
}

struct ResponseCurves {
    left_h: AxisCurve,
    left_v: AxisCurve,
    right_h: AxisCurve,
    right_v: AxisCurve,
}

/// Real-time DeepWarp CNN gaze redirection engine running via ONNX Runtime + Apple CoreML.
pub struct NeuralGazeEngine {
    _env: Environment,
    session_l: Session,
    session_r: Session,
    curves: Option<ResponseCurves>,
    pub backend_label: String,
}

impl NeuralGazeEngine {
    pub fn load_default() -> Result<Self, AiError> {
        let model_dir = find_models_dir()
            .ok_or_else(|| AiError::ModelMissing("models/gaze_L.onnx & gaze_R.onnx".into()))?;
        Self::load_from_dir(&model_dir)
    }

    pub fn load_from_dir(dir: &Path) -> Result<Self, AiError> {
        let path_l = dir.join("gaze_L.onnx");
        let path_r = dir.join("gaze_R.onnx");
        if !path_l.exists() || !path_r.exists() {
            return Err(AiError::ModelMissing(format!("{}", dir.display())));
        }

        let env = ort::init()
            .with_name("presence")
            .build()
            .map_err(|e| AiError::InferenceFailed(e.to_string()))?;

        let (session_l, used_coreml_l) = build_session(&env, &path_l)?;
        let (session_r, used_coreml_r) = build_session(&env, &path_r)?;

        let backend_label = if used_coreml_l && used_coreml_r {
            "CoreML / ANE".to_string()
        } else {
            "ONNX CPU".to_string()
        };
        info!("Presence DeepWarp neural gaze loaded ({})", backend_label);

        let curves = std::fs::read_to_string(dir.join("response_curve.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<ResponseCurveFile>(&s).ok())
            .map(|raw| ResponseCurves {
                left_h: AxisCurve::from_pairs(&raw.left.h),
                left_v: AxisCurve::from_pairs(&raw.left.v),
                right_h: AxisCurve::from_pairs(&raw.right.h),
                right_v: AxisCurve::from_pairs(&raw.right.v),
            });

        Ok(Self {
            _env: env,
            session_l,
            session_r,
            curves,
            backend_label,
        })
    }

    /// Map desired full-res pixel shift (dx, dy) to DeepWarp input angles (v_deg, h_deg).
    pub fn displacement_to_angles(
        &self,
        is_subject_right: bool,
        dx: f32,
        dy: f32,
        eye_len: f32,
    ) -> (f32, f32) {
        let eye_len = eye_len.max(8.0);
        if let Some(curves) = &self.curves {
            let dx_m = dx * (MODEL_W as f32) / (1.5 * eye_len);
            let dy_m = dy * (MODEL_H as f32) / (1.125 * eye_len);
            if is_subject_right {
                (curves.right_v.invert(dy_m), curves.right_h.invert(dx_m))
            } else {
                (curves.left_v.invert(dy_m), curves.left_h.invert(dx_m))
            }
        } else {
            let scale = 0.42 * eye_len;
            let v = -1.5 * (dy / scale).clamp(-0.95, 0.95).asin().to_degrees();
            let h = 1.5 * (dx / scale).clamp(-0.95, 0.95).asin().to_degrees();
            (v, h)
        }
    }

    /// Redirect a single eye in-place on the BGRA8 frame using native-resolution DeepWarp flow + LCM.
    pub fn correct_eye(
        &mut self,
        frame: &mut [u8],
        w: usize,
        h: usize,
        eye: &EyeGeometry,
        ang_v: f32,
        ang_h: f32,
        blend: f32,
    ) -> Result<(), AiError> {
        let eye_cx = (eye.corner_left.x + eye.corner_right.x) * 0.5;
        let eye_cy = (eye.corner_left.y + eye.corner_right.y) * 0.5;
        let eye_len = eye.eye_len;
        if eye_len < 10.0 {
            return Ok(());
        }

        let bx_d5w = eye_len * 0.75;
        let bx_h = 1.5 * bx_d5w;
        let x0 = (eye_cx - bx_d5w) as isize;
        let x1 = (eye_cx + bx_d5w) as isize;
        let y0 = (eye_cy - bx_h * (7.0 / 12.0)) as isize;
        let y1 = (eye_cy + bx_h * (5.0 / 12.0)) as isize;
        if x0 < 0 || y0 < 0 || x1 > w as isize || y1 > h as isize {
            return Ok(());
        }
        let x0 = x0 as usize;
        let y0 = y0 as usize;
        let ori_w = (x1 - x0 as isize) as usize;
        let ori_h = (y1 - y0 as isize) as usize;
        if ori_w <= PIXEL_CUT_X * 2 + 2 || ori_h <= PIXEL_CUT_Y * 2 + 2 {
            return Ok(());
        }

        // Extract full-res crop (BGRA -> tightly packed crop)
        let mut crop = vec![0u8; ori_w * ori_h * 4];
        for row in 0..ori_h {
            let src_off = ((y0 + row) * w + x0) * 4;
            crop[row * ori_w * 4..(row + 1) * ori_w * 4]
                .copy_from_slice(&frame[src_off..src_off + ori_w * 4]);
        }

        // Downsample crop to 48x64 BGR float32 (0..1) for DeepWarp CNN
        let mut img_in = vec![0.0f32; MODEL_H * MODEL_W * 3];
        for my in 0..MODEL_H {
            let sy = (my as f32 + 0.5) * (ori_h as f32 / MODEL_H as f32) - 0.5;
            for mx in 0..MODEL_W {
                let sx = (mx as f32 + 0.5) * (ori_w as f32 / MODEL_W as f32) - 0.5;
                let mut pix = [0u8; 4];
                crate::sample_bilinear_bgra(
                    &crop,
                    ori_w,
                    ori_h,
                    sx.clamp(0.0, (ori_w - 1) as f32),
                    sy.clamp(0.0, (ori_h - 1) as f32),
                    &mut pix,
                );
                let idx = (my * MODEL_W + mx) * 3;
                // Model trained on OpenCV BGR 0..1
                img_in[idx] = pix[0] as f32 / 255.0;
                img_in[idx + 1] = pix[1] as f32 / 255.0;
                img_in[idx + 2] = pix[2] as f32 / 255.0;
            }
        }

        // Build 12-channel anchor-offset tensor (1, 48, 64, 12)
        let mut fp_in = vec![0.0f32; MODEL_H * MODEL_W * 12];
        let mut rx_arr = [0.0f32; 6];
        let mut ry_arr = [0.0f32; 6];
        for (i, pt) in eye.fp6.iter().enumerate() {
            rx_arr[i] = ((pt.x - x0 as f32) * (MODEL_W as f32) / (ori_w as f32)).floor();
            ry_arr[i] = ((pt.y - y0 as f32) * (MODEL_H as f32) / (ori_h as f32)).floor();
        }
        for my in 0..MODEL_H {
            let row_f = my as f32;
            for mx in 0..MODEL_W {
                let col_f = mx as f32;
                let base = (my * MODEL_W + mx) * 12;
                for i in 0..6 {
                    fp_in[base + 2 * i] = col_f - rx_arr[i];
                    fp_in[base + 2 * i + 1] = row_f - ry_arr[i];
                }
            }
        }

        let t_img = Tensor::from_array(([1usize, MODEL_H, MODEL_W, 3], img_in.into_boxed_slice()))
            .map_err(|e| AiError::InferenceFailed(e.to_string()))?;
        let t_fp = Tensor::from_array(([1usize, MODEL_H, MODEL_W, 12], fp_in.into_boxed_slice()))
            .map_err(|e| AiError::InferenceFailed(e.to_string()))?;
        let t_ang = Tensor::from_array(([1usize, 2usize], vec![ang_v, ang_h].into_boxed_slice()))
            .map_err(|e| AiError::InferenceFailed(e.to_string()))?;

        let session = if eye.is_subject_right {
            &mut self.session_r
        } else {
            &mut self.session_l
        };

        let outputs = session
            .run(ort::inputs![
                "input_img:0" => t_img,
                "input_fp:0" => t_fp,
                "input_ang:0" => t_ang,
            ])
            .map_err(|e| AiError::InferenceFailed(e.to_string()))?;

        let (_, flow_raw) = outputs["flow_raw:0"]
            .try_extract_tensor::<f32>()
            .map_err(|e| AiError::InferenceFailed(e.to_string()))?;
        let (_, lcm_map) = outputs["lcm_map:0"]
            .try_extract_tensor::<f32>()
            .map_err(|e| AiError::InferenceFailed(e.to_string()))?;

        // Pre-apply tanh to 48x64 flow field
        let mut flow_tanh = vec![0.0f32; MODEL_H * MODEL_W * 2];
        for i in 0..flow_tanh.len().min(flow_raw.len()) {
            flow_tanh[i] = flow_raw[i].tanh();
        }

        // Build feathered eye-aperture alpha mask (full opaque inside open eye + soft outer halo + corner guard)
        let alpha_mask = build_eye_alpha_mask(eye, x0, y0, ori_w, ori_h);

        // Apply native-resolution warp + lighting correction + sclera preservation
        let scale_x_base = MODEL_W as f32 / (MODEL_W as f32 - 1.0);
        let scale_y_base = MODEL_H as f32 / (MODEL_H as f32 - 1.0);
        let max_sx = (ori_w - 1) as f32;
        let max_sy = (ori_h - 1) as f32;

        for cy in PIXEL_CUT_Y..(ori_h - PIXEL_CUT_Y) {
            let gy = (cy as f32 + 0.5) * (MODEL_H as f32 / ori_h as f32) - 0.5;
            let base_y = cy as f32 * scale_y_base;

            for cx in PIXEL_CUT_X..(ori_w - PIXEL_CUT_X) {
                let a = (alpha_mask[cy * ori_w + cx] * blend).clamp(0.0, 1.0);
                if a < 0.005 {
                    continue;
                }

                let gx = (cx as f32 + 0.5) * (MODEL_W as f32 / ori_w as f32) - 0.5;
                let (fx, fy) = sample_2ch_bilinear(&flow_tanh, MODEL_W, MODEL_H, gx, gy);
                let (l0, l1) = sample_2ch_bilinear(lcm_map, MODEL_W, MODEL_H, gx, gy);

                let map_x = (cx as f32 * scale_x_base + 0.5 * fx * ori_w as f32).clamp(0.0, max_sx);
                let map_y = (base_y + 0.5 * fy * ori_h as f32).clamp(0.0, max_sy);

                let mut warped_u8 = [0u8; 4];
                crate::sample_bilinear_bgra(&crop, ori_w, ori_h, map_x, map_y, &mut warped_u8);

                let wb = warped_u8[0] as f32 / 255.0;
                let wg = warped_u8[1] as f32 / 255.0;
                let wr = warped_u8[2] as f32 / 255.0;

                // Lighting correction map (LCM) with sclera whiteness preservation
                let maxc = wb.max(wg).max(wr);
                let minc = wb.min(wg).min(wr);
                let sat = (maxc - minc) / (maxc + 1e-5);
                let sclera = smoothstep(maxc, 0.42, 0.72) * (1.0 - smoothstep(sat, 0.10, 0.26));
                let preserve = 0.92 * sclera;

                let rb = (wb * l0 + l1).clamp(0.0, 1.0);
                let rg = (wg * l0 + l1).clamp(0.0, 1.0);
                let rr = (wr * l0 + l1).clamp(0.0, 1.0);

                let out_b = (rb * (1.0 - preserve) + wb * preserve) * 255.0;
                let out_g = (rg * (1.0 - preserve) + wg * preserve) * 255.0;
                let out_r = (rr * (1.0 - preserve) + wr * preserve) * 255.0;

                let dst_idx = ((y0 + cy) * w + (x0 + cx)) * 4;
                frame[dst_idx] = (frame[dst_idx] as f32 * (1.0 - a) + out_b * a)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                frame[dst_idx + 1] = (frame[dst_idx + 1] as f32 * (1.0 - a) + out_g * a)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                frame[dst_idx + 2] = (frame[dst_idx + 2] as f32 * (1.0 - a) + out_r * a)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }

        Ok(())
    }
}

fn build_session(env: &Environment, path: &Path) -> Result<(Session, bool), AiError> {
    // Try CoreML (Apple Neural Engine + Metal GPU) first
    let coreml_ep = ep::CoreML::default()
        .with_static_input_shapes(true)
        .build();

    if let Ok(builder) = Session::builder(env)
        && let Ok(mut builder) = builder.with_execution_providers([coreml_ep])
        && let Ok(session) = builder.commit_from_file(path)
    {
        return Ok((session, true));
    }

    warn!(
        "CoreML EP fallback to CPU for {}",
        path.file_name().unwrap_or_default().to_string_lossy()
    );
    let session = Session::builder(env)
        .map_err(|e| AiError::InferenceFailed(e.to_string()))?
        .commit_from_file(path)
        .map_err(|e| AiError::InferenceFailed(e.to_string()))?;
    Ok((session, false))
}

fn build_eye_alpha_mask(
    eye: &EyeGeometry,
    x0: usize,
    y0: usize,
    crop_w: usize,
    crop_h: usize,
) -> Vec<f32> {
    let mut inner = vec![0.0f32; crop_w * crop_h];
    for y in 0..crop_h {
        let py = (y0 + y) as f32;
        for x in 0..crop_w {
            let px = (x0 + x) as f32;
            if point_in_polygon(px, py, &eye.contour) {
                inner[y * crop_w + x] = 1.0;
            }
        }
    }

    // Soft outer halo so eyelid crease transitions seamlessly
    let r_outer = (eye.eye_len * 0.14).round().clamp(2.0, 7.0) as usize;
    let outer = box_blur_2d(&inner, crop_w, crop_h, r_outer);
    let inner_soft = box_blur_2d(&inner, crop_w, crop_h, 1);

    // Protect eye corners (caruncle / outer canthus) so skin corners never smudge
    let corner_r = (eye.eye_len * 0.17).max(2.5);
    let corner_r2 = corner_r * corner_r;
    let c0x = eye.corner_left.x - x0 as f32;
    let c0y = eye.corner_left.y - y0 as f32;
    let c1x = eye.corner_right.x - x0 as f32;
    let c1y = eye.corner_right.y - y0 as f32;

    let mut alpha = vec![0.0f32; crop_w * crop_h];
    for y in 0..crop_h {
        let yf = y as f32;
        for x in 0..crop_w {
            let xf = x as f32;
            let base = inner_soft[y * crop_w + x].max(0.28 * outer[y * crop_w + x]);
            let d0 = (xf - c0x) * (xf - c0x) + (yf - c0y) * (yf - c0y);
            let d1 = (xf - c1x) * (xf - c1x) + (yf - c1y) * (yf - c1y);
            let g0 = (1.0 - d0 / corner_r2).clamp(0.0, 1.0);
            let g1 = (1.0 - d1 / corner_r2).clamp(0.0, 1.0);
            let guard = g0.max(g1);
            alpha[y * crop_w + x] = (base * (1.0 - 0.78 * guard * guard)).clamp(0.0, 1.0);
        }
    }
    alpha
}

#[inline]
fn sample_2ch_bilinear(data: &[f32], w: usize, h: usize, x: f32, y: f32) -> (f32, f32) {
    let sx = x.clamp(0.0, (w - 1) as f32);
    let sy = y.clamp(0.0, (h - 1) as f32);
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;

    let i00 = (y0 * w + x0) * 2;
    let i10 = (y0 * w + x1) * 2;
    let i01 = (y1 * w + x0) * 2;
    let i11 = (y1 * w + x1) * 2;

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let c0 = data[i00] * w00 + data[i10] * w10 + data[i01] * w01 + data[i11] * w11;
    let c1 = data[i00 + 1] * w00 + data[i10 + 1] * w10 + data[i01 + 1] * w01 + data[i11 + 1] * w11;
    (c0, c1)
}

fn find_models_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        // Inside Presence.app/Contents/MacOS/Presence -> ../Resources/models
        if let Some(macos_dir) = exe.parent() {
            candidates.push(macos_dir.join("../Resources/models"));
            candidates.push(macos_dir.join("models"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("models"));
    }
    candidates.push(PathBuf::from(
        "/Users/rywo/.gemini/antigravity/scratch/presence/models",
    ));

    candidates
        .into_iter()
        .find(|p| p.join("gaze_L.onnx").exists() && p.join("gaze_R.onnx").exists())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Point2D;

    #[test]
    fn deepwarp_coreml_inference_produces_nonzero_flow() {
        let mut engine = NeuralGazeEngine::load_default().expect("should load gaze models");
        println!("Loaded backend: {}", engine.backend_label);

        let w = 160usize;
        let h = 120usize;
        // Synthetic textured eye image (dark iris circle on light sclera)
        let mut frame = vec![210u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - 80.0;
                let dy = y as f32 - 64.0;
                if dx * dx + dy * dy < 64.0 {
                    let i = (y * w + x) * 4;
                    frame[i] = 35;
                    frame[i + 1] = 40;
                    frame[i + 2] = 50;
                    frame[i + 3] = 255;
                }
            }
        }
        let before = frame.clone();
        let eye = EyeGeometry {
            is_subject_right: true,
            contour: vec![
                Point2D { x: 52.0, y: 60.0 },
                Point2D { x: 70.0, y: 50.0 },
                Point2D { x: 90.0, y: 50.0 },
                Point2D { x: 108.0, y: 60.0 },
                Point2D { x: 90.0, y: 70.0 },
                Point2D { x: 70.0, y: 70.0 },
            ],
            fp6: [
                Point2D { x: 52.0, y: 60.0 },
                Point2D { x: 70.0, y: 50.0 },
                Point2D { x: 90.0, y: 50.0 },
                Point2D { x: 108.0, y: 60.0 },
                Point2D { x: 90.0, y: 70.0 },
                Point2D { x: 70.0, y: 70.0 },
            ],
            corner_left: Point2D { x: 52.0, y: 60.0 },
            corner_right: Point2D { x: 108.0, y: 60.0 },
            upper_mid: Point2D { x: 80.0, y: 50.0 },
            lower_mid: Point2D { x: 80.0, y: 70.0 },
            center: Point2D { x: 80.0, y: 60.0 },
            eye_len: 56.0,
            eye_w: 56.0,
            ear: 0.35,
            iris: Point2D { x: 80.0, y: 64.0 },
            iris_radius: 10.0,
        };

        let t0 = std::time::Instant::now();
        engine
            .correct_eye(&mut frame, w, h, &eye, 10.0, 12.0, 1.0)
            .expect("inference should succeed");
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let changed_px = frame
            .chunks_exact(4)
            .zip(before.chunks_exact(4))
            .filter(|(a, b)| a[0].abs_diff(b[0]) > 3 || a[1].abs_diff(b[1]) > 3)
            .count();
        println!("Single eye inference: {:.2}ms, modified {} pixels", elapsed_ms, changed_px);
        assert!(changed_px > 50, "DeepWarp should visibly modify eye pixels");
    }
}
