pub mod face_mesh;
pub mod gimbal;
pub mod iris_tracker;
pub mod neural_gaze;
pub mod rvm_matting;

use face_mesh::FaceMeshEngine;
use gimbal::StudioGimbal;
use iris_tracker::{analyze_eye, apply_rigid_iris, smoothstep, EyeGeometry, OneEuro2D};
use neural_gaze::NeuralGazeEngine;
use ort::environment::Environment;
use presence_pipeline::{BackgroundMode, StageTimer, StudioConfig, VideoFrame};
use rvm_matting::RvmMattingEngine;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use std::time::Instant;
use thiserror::Error;
use tracing::warn;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Process-wide singleton ONNX Runtime environment shared across DeepWarp, MediaPipe FaceMesh, and RVM.
pub(crate) fn shared_ort_env() -> Result<&'static Environment, AiError> {
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("presence-studio")
            .build()
            .map_err(|e| e.to_string())
    });
    res.as_ref().map_err(|e| AiError::InferenceFailed(e.clone()))
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct BoundingBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// Per-frame face and eye contour tracking output from Apple Vision (Neural Engine).
#[derive(Debug, Clone, Default)]
pub struct FaceTrackingResult {
    pub face_detected: bool,
    pub face_bounds: BoundingBox,
    pub left_eye_contour: Vec<Point2D>,
    pub right_eye_contour: Vec<Point2D>,
    pub left_pupil: Option<Point2D>,
    pub right_pupil: Option<Point2D>,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
}

/// Telemetry returned by each processed studio frame.
#[derive(Debug, Clone, Default)]
pub struct ProcessTelemetry {
    pub gaze_ms: f32,
    pub seg_ms: f32,
    pub ai_wall_ms: f32,
    pub render_ms: f32,
    pub active_gaze_ang: (f32, f32),
    pub gimbal_zoom: f32,
    pub neural_backend: String,
    pub last_eye_offset_norm: Option<[f32; 2]>,
}

/// Combined output of the parallel SOTA camera AI stage (Eye Contact + RVM Matting).
pub struct CameraAiOutput {
    pub eye_bgra: Vec<u8>,
    pub rvm_mask: Option<(u32, u32, Vec<u8>)>,
    pub telemetry: ProcessTelemetry,
}

#[derive(Debug, Error)]
pub enum AiError {
    #[error("model not downloaded yet: {0}")]
    ModelMissing(String),
    #[error("inference failed: {0}")]
    InferenceFailed(String),
}

/// Unified single-best-engine studio AI processor:
/// - Eye Contact: MediaPipe FaceLandmarker V2 (478-pt + 10 Iris) -> DeepWarp CNN (CoreML/ANE)
/// - Background Matting: Robust Video Matting (RVM MobileNetV3 recurrent hidden-state memory)
/// - Face Tracking: 60 Hz Studio Virtual PTZ Gimbal (Framing Presets + Deadzone + Horizon Leveling)
pub struct StudioProcessor {
    neural: Option<NeuralGazeEngine>,
    face_mesh: Option<FaceMeshEngine>,
    rvm: Option<RvmMattingEngine>,
    gimbal: StudioGimbal,
    filter_r: OneEuro2D,
    filter_l: OneEuro2D,
    effect_fade: f32,
    last_time: Option<Instant>,
    last_eye_offset_norm: Option<[f32; 2]>,
    pub neural_backend: String,
}

impl Default for StudioProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl StudioProcessor {
    pub fn new() -> Self {
        let neural = match NeuralGazeEngine::load_default() {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("DeepWarp gaze models unavailable ({e}); using fallback iris tracker");
                None
            }
        };

        let face_mesh = match FaceMeshEngine::load_default() {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("MediaPipe 478-pt FaceMesh unavailable ({e}); using Vision eye landmarks");
                None
            }
        };

        let rvm = match RvmMattingEngine::load_default() {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("RVM recurrent matting unavailable ({e}); using Vision segmentation fallback");
                None
            }
        };

        let mut parts = Vec::new();
        if face_mesh.is_some() && neural.is_some() {
            parts.push("478-pt DeepWarp");
        } else if neural.is_some() {
            parts.push("DeepWarp CoreML");
        }
        if rvm.is_some() {
            parts.push("RVM Matting");
        }
        let neural_backend = if parts.is_empty() {
            "Apple Vision".to_string()
        } else {
            parts.join(" · ")
        };

        Self {
            neural,
            face_mesh,
            rvm,
            gimbal: StudioGimbal::new(),
            filter_r: OneEuro2D::new(1.5, 0.04),
            filter_l: OneEuro2D::new(1.5, 0.04),
            effect_fade: 0.0,
            last_time: None,
            last_eye_offset_norm: None,
            neural_backend,
        }
    }

    pub fn has_neural_model(&self) -> bool {
        self.neural.is_some()
    }

    pub fn has_face_mesh(&self) -> bool {
        self.face_mesh.is_some()
    }

    pub fn has_rvm_matting(&self) -> bool {
        self.rvm.is_some()
    }

    /// Resets recurrent RVM matting memory & gaze filters when switching camera inputs.
    pub fn reset_temporal_state(&mut self) {
        if let Some(rvm) = &mut self.rvm {
            rvm.reset();
        }
        self.filter_r.reset();
        self.filter_l.reset();
    }

    /// Returns the currently measured normalized eye offset `[dx/eye_w, dy/eye_w]`
    /// so the user can click "Calibrate: Look at Lens" and lock their personal target.
    pub fn current_eye_offset_norm(&self) -> Option<[f32; 2]> {
        self.last_eye_offset_norm
    }

    /// Updates the Studio Virtual PTZ Gimbal smoothly at display refresh rate (60 Hz).
    pub fn update_gimbal(
        &mut self,
        face: &FaceTrackingResult,
        config: &StudioConfig,
        dt: f32,
    ) -> gimbal::GimbalTransform {
        self.gimbal.update(face, config, dt)
    }

    /// Runs SOTA Eye Contact (MediaPipe 478-pt Iris + DeepWarp CoreML) AND SOTA Background Matting
    /// (Robust Video Matting recurrent neural network) IN PARALLEL on Apple Silicon!
    pub fn process_camera_stage(
        &mut self,
        frame: &VideoFrame,
        face: &FaceTrackingResult,
        config: &StudioConfig,
    ) -> CameraAiOutput {
        let (out, ()) = self.process_camera_stage_with_post_eye(frame, face, config, |_| {});
        out
    }

    /// Runs Eye Contact (`~5ms`) followed immediately by `post_eye(&eye_bgra)` (e.g., Apple VideoToolbox ML
    /// 60 FPS frame interpolation) while RVM Recurrent Matting (`~12ms`) overlaps 100% in parallel!
    pub fn process_camera_stage_with_post_eye<F, R>(
        &mut self,
        frame: &VideoFrame,
        face: &FaceTrackingResult,
        config: &StudioConfig,
        post_eye: F,
    ) -> (CameraAiOutput, R)
    where
        F: FnOnce(&[u8]) -> R,
    {
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w == 0 || h == 0 || frame.data.len() < w * h * 4 {
            let extra = post_eye(&frame.data);
            return (
                CameraAiOutput {
                    eye_bgra: frame.data.clone(),
                    rvm_mask: None,
                    telemetry: ProcessTelemetry {
                        neural_backend: self.neural_backend.clone(),
                        ..Default::default()
                    },
                },
                extra,
            );
        }

        let now = Instant::now();
        let dt = self
            .last_time
            .map(|t| now.duration_since(t).as_secs_f32())
            .unwrap_or(1.0 / 30.0)
            .clamp(1.0 / 120.0, 0.15);
        self.last_time = Some(now);

        let target_fade = if face.face_detected && config.eye_contact_enabled {
            1.0
        } else {
            0.0
        };
        let tau = if target_fade > self.effect_fade {
            0.08
        } else {
            0.16
        };
        let fade_alpha = 1.0 - (-dt / tau).exp();
        self.effect_fade += (target_fade - self.effect_fade) * fade_alpha;

        let wall_timer = StageTimer::start();
        let run_rvm = config.bg_mode != BackgroundMode::Off && self.rvm.is_some();

        let neural = &mut self.neural;
        let face_mesh = &mut self.face_mesh;
        let filter_r = &mut self.filter_r;
        let filter_l = &mut self.filter_l;
        let effect_fade = self.effect_fade;
        let last_offset = &mut self.last_eye_offset_norm;
        let rvm = &mut self.rvm;

        let (eye_res, extra_res, rvm_res) = std::thread::scope(|s| {
            let rvm_handle = s.spawn(move || {
                if !run_rvm {
                    return (None, 0.0f32);
                }
                let t = StageTimer::start();
                let mask = rvm.as_mut().and_then(|engine| engine.segment_frame(frame).ok());
                (mask, t.elapsed_ms())
            });

            let eye_out = run_eye_contact_pipeline(
                frame,
                face,
                config,
                dt,
                effect_fade,
                face_mesh,
                neural,
                filter_r,
                filter_l,
                last_offset,
            );

            // Overlaps VideoToolbox ML frame interpolation directly with RVM matting!
            let extra = post_eye(&eye_out.0);
            let rvm_out = rvm_handle.join().unwrap_or((None, 0.0));
            (eye_out, extra, rvm_out)
        });

        let (eye_bgra, gaze_ms, active_gaze_ang) = eye_res;
        let (rvm_mask, seg_ms) = rvm_res;
        let ai_wall_ms = wall_timer.elapsed_ms();

        (
            CameraAiOutput {
                eye_bgra,
                rvm_mask,
                telemetry: ProcessTelemetry {
                    gaze_ms,
                    seg_ms,
                    ai_wall_ms,
                    render_ms: 0.0,
                    active_gaze_ang,
                    gimbal_zoom: 1.0,
                    neural_backend: self.neural_backend.clone(),
                    last_eye_offset_norm: self.last_eye_offset_norm,
                },
            },
            extra_res,
        )
    }

    /// Runs only the Eye Contact stage (convenience wrapper).
    pub fn process_eye_contact_stage(
        &mut self,
        frame: &VideoFrame,
        face: &FaceTrackingResult,
        config: &StudioConfig,
    ) -> (Vec<u8>, ProcessTelemetry) {
        let mut cfg = config.clone();
        cfg.bg_mode = BackgroundMode::Off;
        let out = self.process_camera_stage(frame, face, &cfg);
        (out.eye_bgra, out.telemetry)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_eye_contact_pipeline(
    frame: &VideoFrame,
    face: &FaceTrackingResult,
    config: &StudioConfig,
    dt: f32,
    effect_fade: f32,
    face_mesh: &mut Option<FaceMeshEngine>,
    neural: &mut Option<NeuralGazeEngine>,
    filter_r: &mut OneEuro2D,
    filter_l: &mut OneEuro2D,
    last_eye_offset_norm: &mut Option<[f32; 2]>,
) -> (Vec<u8>, f32, (f32, f32)) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let gaze_timer = StageTimer::start();
    let mut active_gaze_ang = (0.0f32, 0.0f32);
    let mut out_buf = frame.data[..w * h * 4].to_vec();

    // Only run MediaPipe 478-pt Iris + DeepWarp when eye contact or HUD is active
    let need_eyes = face.face_detected && (effect_fade > 0.02 || config.show_tracking_hud);
    let (eye_r, eye_l) = if need_eyes {
        // Primary SOTA engine: MediaPipe FaceLandmarker V2 (478 pts + 10 dedicated Iris pts)
        let from_mesh = face_mesh
            .as_mut()
            .and_then(|fm| fm.detect(frame, face.face_bounds, face.roll_deg).ok().flatten());
        if let Some(m) = from_mesh {
            (Some(m.eye_r), Some(m.eye_l))
        } else {
            // Fallback to Vision contours only if FaceLandmarker model is missing or low confidence
            extract_ordered_eyes(&frame.data, w, h, face)
        }
    } else {
        if !face.face_detected {
            filter_r.reset();
            filter_l.reset();
        }
        (None, None)
    };

    if let (Some(er), Some(el)) = (&eye_r, &eye_l) {
        let ox = ((er.iris.x - er.center.x) / er.eye_w + (el.iris.x - el.center.x) / el.eye_w) * 0.5;
        let oy = ((er.iris.y - er.center.y) / er.eye_w + (el.iris.y - el.center.y) / el.eye_w) * 0.5;
        *last_eye_offset_norm = Some([ox, oy]);
    }

    if effect_fade > 0.02
        && let (Some(er), Some(el)) = (&eye_r, &eye_l)
    {
        let width_ratio = er.eye_w.min(el.eye_w) / er.eye_w.max(el.eye_w).max(1.0);
        let yaw_fade = smoothstep(width_ratio, 0.42, 0.65)
            * (1.0 - smoothstep(face.yaw_deg.abs(), 24.0, 42.0));
        let blink_r = smoothstep(er.ear, 0.13, 0.22);
        let blink_l = smoothstep(el.ear, 0.13, 0.22);

        let target_r = [
            er.center.x + config.eye_horizontal_bias * er.eye_w,
            er.center.y - config.eye_vertical_lift * er.eye_w,
        ];
        let target_l = [
            el.center.x + config.eye_horizontal_bias * el.eye_w,
            el.center.y - config.eye_vertical_lift * el.eye_w,
        ];

        let raw_dr = [
            (target_r[0] - er.iris.x)
                * config.eye_contact_strength
                * blink_r
                * yaw_fade
                * effect_fade,
            (target_r[1] - er.iris.y)
                * config.eye_contact_strength
                * blink_r
                * yaw_fade
                * effect_fade,
        ];
        let raw_dl = [
            (target_l[0] - el.iris.x)
                * config.eye_contact_strength
                * blink_l
                * yaw_fade
                * effect_fade,
            (target_l[1] - el.iris.y)
                * config.eye_contact_strength
                * blink_l
                * yaw_fade
                * effect_fade,
        ];

        let sm_r = filter_r.filter(raw_dr, dt);
        let sm_l = filter_l.filter(raw_dl, dt);

        if let Some(neural_eng) = neural.as_mut() {
            let (vr, hr) = neural_eng.displacement_to_angles(true, sm_r[0], sm_r[1], er.eye_len);
            let (vl, hl) = neural_eng.displacement_to_angles(false, sm_l[0], sm_l[1], el.eye_len);

            // Synchronized angle across both eyes prevents cross-eyed drift
            let mut ang_v = (vr + vl) * 0.5;
            let mut ang_h = (hr + hl) * 0.5;
            ang_v = 14.0 * (ang_v / 14.0).tanh();
            ang_h = 18.0 * (ang_h / 18.0).tanh();
            active_gaze_ang = (ang_v, ang_h);

            if ang_v.abs() + ang_h.abs() >= 0.55 {
                let blend = effect_fade * yaw_fade * blink_r.min(blink_l);
                let _ = neural_eng.correct_eye(&mut out_buf, w, h, er, ang_v, ang_h, blend);
                let _ = neural_eng.correct_eye(&mut out_buf, w, h, el, ang_v, ang_h, blend);
            }
        } else {
            // Emergency internal fallback only if ONNX weights were deleted from bundle
            let mean_dx = (sm_r[0] / er.eye_w + sm_l[0] / el.eye_w) * 0.5;
            let mean_dy = (sm_r[1] / er.eye_w + sm_l[1] / el.eye_w) * 0.5;
            apply_rigid_iris(
                &mut out_buf,
                w,
                h,
                er,
                [mean_dx * er.eye_w, mean_dy * er.eye_w],
                1.0,
            );
            apply_rigid_iris(
                &mut out_buf,
                w,
                h,
                el,
                [mean_dx * el.eye_w, mean_dy * el.eye_w],
                1.0,
            );
            active_gaze_ang = (mean_dy * -45.0, mean_dx * 45.0);
        }

        if config.show_tracking_hud {
            draw_eye_hud(&mut out_buf, w, h, er, target_r);
            draw_eye_hud(&mut out_buf, w, h, el, target_l);
            draw_face_brackets(&mut out_buf, w, h, face.face_bounds);
        }
    } else if config.show_tracking_hud && face.face_detected {
        draw_face_brackets(&mut out_buf, w, h, face.face_bounds);
        if let Some(er) = &eye_r {
            draw_eye_hud(&mut out_buf, w, h, er, [er.center.x, er.center.y]);
        }
        if let Some(el) = &eye_l {
            draw_eye_hud(&mut out_buf, w, h, el, [el.center.x, el.center.y]);
        }
    }

    (out_buf, gaze_timer.elapsed_ms(), active_gaze_ang)
}

/// Fallback eye extractor using Apple Vision contours if FaceLandmarker V2 is unavailable.
fn extract_ordered_eyes(
    bgra: &[u8],
    w: usize,
    h: usize,
    face: &FaceTrackingResult,
) -> (Option<EyeGeometry>, Option<EyeGeometry>) {
    let mean_x = |pts: &[Point2D]| -> f32 {
        if pts.is_empty() {
            return 0.5;
        }
        pts.iter().map(|p| p.x).sum::<f32>() / pts.len() as f32
    };

    let mx_a = mean_x(&face.left_eye_contour);
    let mx_b = mean_x(&face.right_eye_contour);

    let (img_left_pts, img_left_pupil, img_right_pts, img_right_pupil) = if mx_a <= mx_b {
        (
            &face.left_eye_contour,
            face.left_pupil,
            &face.right_eye_contour,
            face.right_pupil,
        )
    } else {
        (
            &face.right_eye_contour,
            face.right_pupil,
            &face.left_eye_contour,
            face.left_pupil,
        )
    };

    let eye_r = analyze_eye(bgra, w, h, img_left_pts, img_left_pupil, true);
    let eye_l = analyze_eye(bgra, w, h, img_right_pts, img_right_pupil, false);
    (eye_r, eye_l)
}

fn draw_eye_hud(buf: &mut [u8], w: usize, h: usize, eye: &EyeGeometry, target: [f32; 2]) {
    for p in &eye.contour {
        draw_dot(buf, w, h, p.x, p.y, 1, [0x5c, 0xa5, 0x3b, 0xff]);
    }
    draw_dot(buf, w, h, eye.iris.x, eye.iris.y, 3, [0xff, 0xe0, 0x00, 0xff]);
    draw_dot(buf, w, h, target[0], target[1], 2, [0xf2, 0x65, 0xff, 0xff]);
}

fn draw_face_brackets(buf: &mut [u8], w: usize, h: usize, b: BoundingBox) {
    let x0 = (b.x * w as f32).clamp(0.0, (w - 1) as f32) as usize;
    let y0 = (b.y * h as f32).clamp(0.0, (h - 1) as f32) as usize;
    let x1 = ((b.x + b.width) * w as f32).clamp(0.0, (w - 1) as f32) as usize;
    let y1 = ((b.y + b.height) * h as f32).clamp(0.0, (h - 1) as f32) as usize;
    let len = ((x1.saturating_sub(x0)) / 6).clamp(12, 32);
    let color = [0xf2, 0x65, 0x58, 0xff];

    for i in 0..len {
        put_px(buf, w, h, x0 + i, y0, color);
        put_px(buf, w, h, x0, y0 + i, color);
        put_px(buf, w, h, x1.saturating_sub(i), y0, color);
        put_px(buf, w, h, x1, y0 + i, color);
        put_px(buf, w, h, x0 + i, y1, color);
        put_px(buf, w, h, x0, y1.saturating_sub(i), color);
        put_px(buf, w, h, x1.saturating_sub(i), y1, color);
        put_px(buf, w, h, x1, y1.saturating_sub(i), color);
    }
}

fn draw_dot(buf: &mut [u8], w: usize, h: usize, cx: f32, cy: f32, r: isize, bgra: [u8; 4]) {
    let ix = cx.round() as isize;
    let iy = cy.round() as isize;
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r {
                let x = ix + dx;
                let y = iy + dy;
                if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                    put_px(buf, w, h, x as usize, y as usize, bgra);
                }
            }
        }
    }
}

#[inline]
fn put_px(buf: &mut [u8], w: usize, h: usize, x: usize, y: usize, bgra: [u8; 4]) {
    if x < w && y < h {
        let idx = (y * w + x) * 4;
        buf[idx..idx + 4].copy_from_slice(&bgra);
    }
}

#[inline]
pub fn sample_bilinear_bgra(src: &[u8], w: usize, h: usize, sx: f32, sy: f32, out: &mut [u8]) {
    let x0 = (sx.floor() as usize).min(w - 1);
    let y0 = (sy.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;

    let i00 = (y0 * w + x0) * 4;
    let i10 = (y0 * w + x1) * 4;
    let i01 = (y1 * w + x0) * 4;
    let i11 = (y1 * w + x1) * 4;

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    for c in 0..4 {
        let val = src[i00 + c] as f32 * w00
            + src[i10 + c] as f32 * w10
            + src[i01 + c] as f32 * w01
            + src[i11 + c] as f32 * w11;
        out[c] = val.round().clamp(0.0, 255.0) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sota_parallel_eye_contact_and_rvm_pipeline_test() {
        let mut proc = StudioProcessor::new();
        assert!(proc.has_neural_model(), "DeepWarp CoreML should load");
        assert!(proc.has_face_mesh(), "MediaPipe 478-pt FaceMesh should load");
        assert!(proc.has_rvm_matting(), "RVM recurrent matting should load");
        println!("Unified SOTA AI Stack: {}", proc.neural_backend);

        let frame = VideoFrame {
            width: 1920,
            height: 1080,
            data: vec![135u8; 1920 * 1080 * 4],
            captured_at: Instant::now(),
        };
        let face = FaceTrackingResult {
            face_detected: true,
            face_bounds: BoundingBox {
                x: 0.35,
                y: 0.22,
                width: 0.30,
                height: 0.45,
            },
            ..Default::default()
        };
        let cfg = StudioConfig::default();

        // Warmup + steady-state parallel run (FaceMesh + DeepWarp || RVM Recurrent Matting)
        let _ = proc.process_camera_stage(&frame, &face, &cfg);
        let out = proc.process_camera_stage(&frame, &face, &cfg);
        println!(
            "Parallel AI Stage: wall={:.2}ms (gaze={:.2}ms, rvm_seg={:.2}ms)",
            out.telemetry.ai_wall_ms, out.telemetry.gaze_ms, out.telemetry.seg_ms
        );
        let (mw, mh, mask) = out.rvm_mask.expect("RVM matte should be produced");
        assert_eq!((mw, mh), (512, 288));
        assert_eq!(mask.len(), 512 * 288);
        assert_eq!(out.eye_bgra.len(), 1920 * 1080 * 4);
    }
}
