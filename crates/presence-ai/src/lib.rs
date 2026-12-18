pub mod gimbal;
pub mod iris_tracker;
pub mod neural_gaze;

use gimbal::StudioGimbal;
use iris_tracker::{analyze_eye, apply_rigid_iris, smoothstep, EyeGeometry, OneEuro2D};
use neural_gaze::NeuralGazeEngine;
use presence_pipeline::{EyeContactEngine, StageTimer, StudioConfig, VideoFrame};
use serde::{Deserialize, Serialize};
use std::time::Instant;
use thiserror::Error;
use tracing::warn;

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
    pub render_ms: f32,
    pub active_gaze_ang: (f32, f32),
    pub gimbal_zoom: f32,
    pub neural_backend: String,
    pub last_eye_offset_norm: Option<[f32; 2]>,
}

#[derive(Debug, Error)]
pub enum AiError {
    #[error("model not downloaded yet: {0}")]
    ModelMissing(String),
    #[error("inference failed: {0}")]
    InferenceFailed(String),
}

/// Real-time studio video processor:
/// - Neural DeepWarp CNN (ONNX Runtime + CoreML) or Rigid-Iris Eye Contact
/// - Studio Virtual PTZ Gimbal (Framing Presets + Deadzone + Horizon Leveling)
/// - Optional AI Tracking HUD & Before/After Split
pub struct StudioProcessor {
    neural: Option<NeuralGazeEngine>,
    gimbal: StudioGimbal,
    filter_r: OneEuro2D,
    filter_l: OneEuro2D,
    effect_fade: f32,
    last_time: Option<Instant>,
    work_buf: Vec<u8>,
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
        let (neural, neural_backend) = match NeuralGazeEngine::load_default() {
            Ok(engine) => {
                let label = engine.backend_label.clone();
                (Some(engine), label)
            }
            Err(e) => {
                warn!("DeepWarp neural models unavailable ({e}); using Rigid Iris engine");
                (None, "Rigid Iris (No ONNX)".to_string())
            }
        };

        Self {
            neural,
            gimbal: StudioGimbal::new(),
            filter_r: OneEuro2D::new(1.5, 0.04),
            filter_l: OneEuro2D::new(1.5, 0.04),
            effect_fade: 0.0,
            last_time: None,
            work_buf: Vec::new(),
            last_eye_offset_norm: None,
            neural_backend,
        }
    }

    pub fn has_neural_model(&self) -> bool {
        self.neural.is_some()
    }

    /// Returns the currently measured normalized eye offset `[dx/eye_w, dy/eye_w]`
    /// so the user can click "Calibrate: Look at Camera" and lock their personal lens target!
    pub fn current_eye_offset_norm(&self) -> Option<[f32; 2]> {
        self.last_eye_offset_norm
    }

    /// Updates the Studio Virtual PTZ Gimbal smoothly at display refresh rate (60 Hz)
    /// so virtual camera motion stays liquid-smooth even on 30 FPS webcams.
    pub fn update_gimbal(
        &mut self,
        face: &FaceTrackingResult,
        config: &StudioConfig,
        dt: f32,
    ) -> gimbal::GimbalTransform {
        self.gimbal.update(face, config, dt)
    }

    /// Runs ONLY Eye Contact (DeepWarp CoreML / Rigid Iris) and optional Tracking HUD
    /// directly on the source camera frame (leaving Gimbal, 4K Upscaling, Frame Gen,
    /// and Color Grading to the Apple Silicon Metal GPU engine).
    pub fn process_eye_contact_stage(
        &mut self,
        frame: &VideoFrame,
        face: &FaceTrackingResult,
        config: &StudioConfig,
    ) -> (Vec<u8>, ProcessTelemetry) {
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w == 0 || h == 0 || frame.data.len() < w * h * 4 {
            return (frame.data.clone(), ProcessTelemetry::default());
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

        let (eye_r, eye_l) = if face.face_detected {
            extract_ordered_eyes(&frame.data, w, h, face)
        } else {
            self.filter_r.reset();
            self.filter_l.reset();
            (None, None)
        };

        if let (Some(er), Some(el)) = (&eye_r, &eye_l) {
            let ox = ((er.iris.x - er.center.x) / er.eye_w + (el.iris.x - el.center.x) / el.eye_w)
                * 0.5;
            let oy = ((er.iris.y - er.center.y) / er.eye_w + (el.iris.y - el.center.y) / el.eye_w)
                * 0.5;
            self.last_eye_offset_norm = Some([ox, oy]);
        }

        let gaze_timer = StageTimer::start();
        let mut active_gaze_ang = (0.0f32, 0.0f32);
        let mut out_buf = frame.data[..w * h * 4].to_vec();

        if self.effect_fade > 0.02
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
                    * self.effect_fade,
                (target_r[1] - er.iris.y)
                    * config.eye_contact_strength
                    * blink_r
                    * yaw_fade
                    * self.effect_fade,
            ];
            let raw_dl = [
                (target_l[0] - el.iris.x)
                    * config.eye_contact_strength
                    * blink_l
                    * yaw_fade
                    * self.effect_fade,
                (target_l[1] - el.iris.y)
                    * config.eye_contact_strength
                    * blink_l
                    * yaw_fade
                    * self.effect_fade,
            ];

            let sm_r = self.filter_r.filter(raw_dr, dt);
            let sm_l = self.filter_l.filter(raw_dl, dt);

            let use_neural = config.eye_contact_engine == EyeContactEngine::NeuralDeepWarp
                && self.neural.is_some();

            if use_neural {
                if let Some(neural) = &mut self.neural {
                    let (vr, hr) = neural.displacement_to_angles(true, sm_r[0], sm_r[1], er.eye_len);
                    let (vl, hl) =
                        neural.displacement_to_angles(false, sm_l[0], sm_l[1], el.eye_len);

                    let mut ang_v = (vr + vl) * 0.5;
                    let mut ang_h = (hr + hl) * 0.5;
                    ang_v = 14.0 * (ang_v / 14.0).tanh();
                    ang_h = 18.0 * (ang_h / 18.0).tanh();
                    active_gaze_ang = (ang_v, ang_h);

                    if ang_v.abs() + ang_h.abs() >= 0.6 {
                        let blend = self.effect_fade * yaw_fade * blink_r.min(blink_l);
                        let _ = neural.correct_eye(&mut out_buf, w, h, er, ang_v, ang_h, blend);
                        let _ = neural.correct_eye(&mut out_buf, w, h, el, ang_v, ang_h, blend);
                    }
                }
            } else {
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

        let gaze_ms = gaze_timer.elapsed_ms();
        let telemetry = ProcessTelemetry {
            gaze_ms,
            render_ms: 0.0,
            active_gaze_ang,
            gimbal_zoom: 1.0,
            neural_backend: self.neural_backend.clone(),
            last_eye_offset_norm: self.last_eye_offset_norm,
        };
        (out_buf, telemetry)
    }

    /// Processes a BGRA8 frame and returns `(output_bgra, ProcessTelemetry)`.
    /// Output strictly matches the broadcast camera feed (including `config.mirror_camera`).
    pub fn process_frame(
        &mut self,
        frame: &VideoFrame,
        face: &FaceTrackingResult,
        config: &StudioConfig,
    ) -> (Vec<u8>, ProcessTelemetry) {
        let mirror = config.mirror_camera;
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w == 0 || h == 0 || frame.data.len() < w * h * 4 {
            return (frame.data.clone(), ProcessTelemetry::default());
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

        // Analyze both eyes and assign canonical Subject-Right (image-left) & Subject-Left (image-right)
        let (eye_r, eye_l) = if face.face_detected {
            extract_ordered_eyes(&frame.data, w, h, face)
        } else {
            self.filter_r.reset();
            self.filter_l.reset();
            (None, None)
        };

        // Measure current normalized gaze offset for 1-click calibration
        if let (Some(er), Some(el)) = (&eye_r, &eye_l) {
            let ox = ((er.iris.x - er.center.x) / er.eye_w + (el.iris.x - el.center.x) / el.eye_w)
                * 0.5;
            let oy = ((er.iris.y - er.center.y) / er.eye_w + (el.iris.y - el.center.y) / el.eye_w)
                * 0.5;
            self.last_eye_offset_norm = Some([ox, oy]);
        }

        // Step 1: Eye Contact synthesis (DeepWarp CNN on CoreML OR Rigid Iris)
        let gaze_timer = StageTimer::start();
        let mut active_gaze_ang = (0.0f32, 0.0f32);

        let src_after_eyes: &[u8] = if self.effect_fade > 0.02
            && let (Some(er), Some(el)) = (&eye_r, &eye_l)
        {
            self.work_buf.clear();
            self.work_buf.extend_from_slice(&frame.data[..w * h * 4]);

            // Pose fade: graceful release when turning head sharply sideways
            let width_ratio = er.eye_w.min(el.eye_w) / er.eye_w.max(el.eye_w).max(1.0);
            let yaw_fade = smoothstep(width_ratio, 0.42, 0.65)
                * (1.0 - smoothstep(face.yaw_deg.abs(), 24.0, 42.0));
            let blink_r = smoothstep(er.ear, 0.13, 0.22);
            let blink_l = smoothstep(el.ear, 0.13, 0.22);

            // Compute desired camera-looking target per eye (vertical lift aims gaze up into top-bezel webcam)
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
                    * self.effect_fade,
                (target_r[1] - er.iris.y)
                    * config.eye_contact_strength
                    * blink_r
                    * yaw_fade
                    * self.effect_fade,
            ];
            let raw_dl = [
                (target_l[0] - el.iris.x)
                    * config.eye_contact_strength
                    * blink_l
                    * yaw_fade
                    * self.effect_fade,
                (target_l[1] - el.iris.y)
                    * config.eye_contact_strength
                    * blink_l
                    * yaw_fade
                    * self.effect_fade,
            ];

            let sm_r = self.filter_r.filter(raw_dr, dt);
            let sm_l = self.filter_l.filter(raw_dl, dt);

            let use_neural = config.eye_contact_engine == EyeContactEngine::NeuralDeepWarp
                && self.neural.is_some();

            if use_neural {
                if let Some(neural) = &mut self.neural {
                    let (vr, hr) = neural.displacement_to_angles(true, sm_r[0], sm_r[1], er.eye_len);
                    let (vl, hl) =
                        neural.displacement_to_angles(false, sm_l[0], sm_l[1], el.eye_len);

                    // Shared synchronized angle across both eyes (prevents cross-eyed drift!)
                    let mut ang_v = (vr + vl) * 0.5;
                    let mut ang_h = (hr + hl) * 0.5;

                    // Soft-saturate at artifact onset (V=14°, H=18°) for crisp, uncanny-free gaze
                    ang_v = 14.0 * (ang_v / 14.0).tanh();
                    ang_h = 18.0 * (ang_h / 18.0).tanh();
                    active_gaze_ang = (ang_v, ang_h);

                    if ang_v.abs() + ang_h.abs() >= 0.6 {
                        let blend = self.effect_fade * yaw_fade * blink_r.min(blink_l);
                        let _ = neural.correct_eye(
                            &mut self.work_buf,
                            w,
                            h,
                            er,
                            ang_v,
                            ang_h,
                            blend,
                        );
                        let _ = neural.correct_eye(
                            &mut self.work_buf,
                            w,
                            h,
                            el,
                            ang_v,
                            ang_h,
                            blend,
                        );
                    }
                }
            } else {
                // Synchronized mean delta scaled per eye width for Rigid Iris engine
                let mean_dx = (sm_r[0] / er.eye_w + sm_l[0] / el.eye_w) * 0.5;
                let mean_dy = (sm_r[1] / er.eye_w + sm_l[1] / el.eye_w) * 0.5;
                apply_rigid_iris(
                    &mut self.work_buf,
                    w,
                    h,
                    er,
                    [mean_dx * er.eye_w, mean_dy * er.eye_w],
                    1.0,
                );
                apply_rigid_iris(
                    &mut self.work_buf,
                    w,
                    h,
                    el,
                    [mean_dx * el.eye_w, mean_dy * el.eye_w],
                    1.0,
                );
                active_gaze_ang = (mean_dy * -45.0, mean_dx * 45.0);
            }

            if config.show_tracking_hud {
                draw_eye_hud(&mut self.work_buf, w, h, er, target_r);
                draw_eye_hud(&mut self.work_buf, w, h, el, target_l);
                draw_face_brackets(&mut self.work_buf, w, h, face.face_bounds);
            }

            &self.work_buf
        } else if config.show_tracking_hud && face.face_detected {
            self.work_buf.clear();
            self.work_buf.extend_from_slice(&frame.data[..w * h * 4]);
            draw_face_brackets(&mut self.work_buf, w, h, face.face_bounds);
            if let Some(er) = &eye_r {
                draw_eye_hud(&mut self.work_buf, w, h, er, [er.center.x, er.center.y]);
            }
            if let Some(el) = &eye_l {
                draw_eye_hud(&mut self.work_buf, w, h, el, [el.center.x, el.center.y]);
            }
            &self.work_buf
        } else {
            &frame.data
        };
        let gaze_ms = gaze_timer.elapsed_ms();

        // Step 2: Studio Virtual PTZ Gimbal (Zoom + Pan + Horizon Leveling + Before/After Split)
        let render_timer = StageTimer::start();
        let gimbal = self.gimbal.update(face, config, dt);
        let cos_r = gimbal.roll_rad.cos();
        let sin_r = gimbal.roll_rad.sin();
        let needs_warp = gimbal.zoom > 1.005 || gimbal.roll_rad.abs() > 0.002;

        let mut out = vec![0u8; w * h * 4];
        let wf = (w - 1) as f32;
        let hf = (h - 1) as f32;
        let aspect = w as f32 / h as f32;
        let inv_zoom = 1.0 / gimbal.zoom;
        let split_x = w / 2;

        for y in 0..h {
            let v = y as f32 / hf;
            let row_off = y * w * 4;
            let dy_n = (v - 0.5) * inv_zoom;

            for x in 0..w {
                let dst_idx = row_off + x * 4;

                if config.show_before_after && x.abs_diff(split_x) <= 1 {
                    // Crisp Discord-indigo divider line (BGRA)
                    out[dst_idx] = 0xf2;
                    out[dst_idx + 1] = 0x65;
                    out[dst_idx + 2] = 0x58;
                    out[dst_idx + 3] = 0xff;
                    continue;
                }

                let use_raw = config.show_before_after && x < split_x;
                let u = if mirror {
                    1.0 - (x as f32 / wf)
                } else {
                    x as f32 / wf
                };

                if use_raw {
                    let src_x = if mirror { w - 1 - x } else { x };
                    let src_idx = (y * w + src_x) * 4;
                    out[dst_idx..dst_idx + 4].copy_from_slice(&frame.data[src_idx..src_idx + 4]);
                } else if needs_warp {
                    let dx_n = (u - 0.5) * inv_zoom;
                    // Aspect-correct rotation around gimbal center
                    let rx = (dx_n * aspect * cos_r - dy_n * sin_r) / aspect;
                    let ry = dx_n * aspect * sin_r + dy_n * cos_r;
                    let sx = ((gimbal.cx + rx) * wf).clamp(0.0, wf);
                    let sy = ((gimbal.cy + ry) * hf).clamp(0.0, hf);
                    sample_bilinear_bgra(
                        src_after_eyes,
                        w,
                        h,
                        sx,
                        sy,
                        &mut out[dst_idx..dst_idx + 4],
                    );
                } else {
                    let src_x = if mirror { w - 1 - x } else { x };
                    let src_idx = (y * w + src_x) * 4;
                    out[dst_idx..dst_idx + 4]
                        .copy_from_slice(&src_after_eyes[src_idx..src_idx + 4]);
                }
            }
        }
        let render_ms = render_timer.elapsed_ms();

        let telemetry = ProcessTelemetry {
            gaze_ms,
            render_ms,
            active_gaze_ang,
            gimbal_zoom: gimbal.zoom,
            neural_backend: self.neural_backend.clone(),
            last_eye_offset_norm: self.last_eye_offset_norm,
        };
        (out, telemetry)
    }
}

/// Deterministically assign Subject's Right Eye (image-left) and Subject's Left Eye (image-right).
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
    // Draw contour vertices (green)
    for p in &eye.contour {
        draw_dot(buf, w, h, p.x, p.y, 1, [0x5c, 0xa5, 0x3b, 0xff]);
    }
    // Detected iris (bright cyan)
    draw_dot(buf, w, h, eye.iris.x, eye.iris.y, 3, [0xff, 0xe0, 0x00, 0xff]);
    // Target camera gaze (magenta)
    draw_dot(buf, w, h, target[0], target[1], 2, [0xf2, 0x65, 0xff, 0xff]);
}

fn draw_face_brackets(buf: &mut [u8], w: usize, h: usize, b: BoundingBox) {
    let x0 = (b.x * w as f32).clamp(0.0, (w - 1) as f32) as usize;
    let y0 = (b.y * h as f32).clamp(0.0, (h - 1) as f32) as usize;
    let x1 = ((b.x + b.width) * w as f32).clamp(0.0, (w - 1) as f32) as usize;
    let y1 = ((b.y + b.height) * h as f32).clamp(0.0, (h - 1) as f32) as usize;
    let len = ((x1.saturating_sub(x0)) / 6).clamp(12, 32);
    let color = [0xf2, 0x65, 0x58, 0xff]; // Discord Indigo (BGRA)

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
