use presence_pipeline::{StudioConfig, VideoFrame};
use serde::{Deserialize, Serialize};
use thiserror::Error;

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

/// Per-frame face and eye tracking output used for auto-framing and eye-contact correction.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct FaceTrackingResult {
    pub face_detected: bool,
    pub face_bounds: BoundingBox,
    pub left_eye: BoundingBox,
    pub right_eye: BoundingBox,
    pub left_pupil: Point2D,
    pub right_pupil: Point2D,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
}

#[derive(Debug, Error)]
pub enum AiError {
    #[error("model not downloaded yet: {0}")]
    ModelMissing(String),
    #[error("inference failed: {0}")]
    InferenceFailed(String),
}

/// Real-time studio video processor: Eye Contact gaze redirection + smooth Face-Tracked Auto-Framing.
pub struct StudioProcessor {
    smooth_cx: f32,
    smooth_cy: f32,
    smooth_zoom: f32,
    initialized: bool,
    work_buf: Vec<u8>,
}

impl Default for StudioProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl StudioProcessor {
    pub fn new() -> Self {
        Self {
            smooth_cx: 0.5,
            smooth_cy: 0.45,
            smooth_zoom: 1.0,
            initialized: false,
            work_buf: Vec::new(),
        }
    }

    /// Processes a BGRA8 frame in-place/into a fresh output buffer ready for GPUI `RenderImage`.
    pub fn process_frame(
        &mut self,
        frame: &VideoFrame,
        face: &FaceTrackingResult,
        config: &StudioConfig,
        mirror: bool,
    ) -> Vec<u8> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w == 0 || h == 0 || frame.data.len() < w * h * 4 {
            return frame.data.clone();
        }

        // Step 1: Eye Contact gaze redirection on the source image space (before framing crop)
        let src_after_eyes: &[u8] = if config.eye_contact_enabled && face.face_detected {
            self.work_buf.clear();
            self.work_buf.extend_from_slice(&frame.data[..w * h * 4]);
            apply_eye_contact(
                &frame.data,
                &mut self.work_buf,
                w,
                h,
                face,
                config.eye_contact_strength,
            );
            &self.work_buf
        } else {
            &frame.data
        };

        // Step 2: Update smooth gimbal state for Face-Tracked Auto-Framing
        let (target_cx, target_cy, target_zoom) =
            if config.face_tracking_enabled && face.face_detected && face.face_bounds.width > 0.04 {
                let cx = face.face_bounds.x + face.face_bounds.width * 0.5;
                // Place face slightly above center (classic studio headroom)
                let cy = face.face_bounds.y + face.face_bounds.height * 0.62;
                let desired_face_h = 0.36;
                let raw_zoom = (desired_face_h / face.face_bounds.height.max(0.12)).clamp(1.12, 1.65);
                (cx.clamp(0.15, 0.85), cy.clamp(0.20, 0.80), raw_zoom)
            } else {
                (0.5, 0.5, 1.0)
            };

        if !self.initialized {
            self.smooth_cx = target_cx;
            self.smooth_cy = target_cy;
            self.smooth_zoom = target_zoom;
            self.initialized = true;
        } else {
            let alpha = (1.0 - config.auto_frame_smoothing.clamp(0.0, 0.96)) * 0.35 + 0.04;
            self.smooth_cx += (target_cx - self.smooth_cx) * alpha;
            self.smooth_cy += (target_cy - self.smooth_cy) * alpha;
            self.smooth_zoom += (target_zoom - self.smooth_zoom) * alpha;
        }

        let zoom = if config.face_tracking_enabled {
            self.smooth_zoom
        } else {
            1.0
        };
        let half_w = 0.5 / zoom;
        let half_h = 0.5 / zoom;
        let crop_x0 = (self.smooth_cx - half_w).clamp(0.0, 1.0 - 2.0 * half_w);
        let crop_y0 = (self.smooth_cy - half_h).clamp(0.0, 1.0 - 2.0 * half_h);
        let crop_w = 2.0 * half_w;
        let crop_h = 2.0 * half_h;

        let mut out = vec![0u8; w * h * 4];
        let wf = (w - 1) as f32;
        let hf = (h - 1) as f32;
        let split_x = w / 2;

        for y in 0..h {
            let v = y as f32 / hf;
            let framed_sy = (crop_y0 + v * crop_h) * hf;
            let raw_sy = y as f32;
            let row_off = y * w * 4;

            for x in 0..w {
                let dst_idx = row_off + x * 4;

                if config.show_before_after && x.abs_diff(split_x) <= 1 {
                    // Crisp indigo divider line in BGRA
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
                    let sx = (u * wf).clamp(0.0, wf);
                    sample_bilinear_bgra(&frame.data, w, h, sx, raw_sy, &mut out[dst_idx..dst_idx + 4]);
                } else if zoom > 1.005 {
                    let sx = ((crop_x0 + u * crop_w) * wf).clamp(0.0, wf);
                    sample_bilinear_bgra(src_after_eyes, w, h, sx, framed_sy, &mut out[dst_idx..dst_idx + 4]);
                } else {
                    let src_x = if mirror { w - 1 - x } else { x };
                    let src_idx = (y * w + src_x) * 4;
                    out[dst_idx..dst_idx + 4].copy_from_slice(&src_after_eyes[src_idx..src_idx + 4]);
                }
            }
        }

        out
    }
}

/// Smooth Gaussian local warp inside each open eye to redirect the pupil toward the camera lens.
fn apply_eye_contact(
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    face: &FaceTrackingResult,
    strength: f32,
) {
    // Attenuate gracefully if user turns head sharply sideways
    let yaw_factor = (1.0 - (face.yaw_deg.abs() - 18.0).max(0.0) / 28.0).clamp(0.0, 1.0);
    let eff_strength = strength.clamp(0.0, 1.0) * yaw_factor;
    if eff_strength < 0.02 {
        return;
    }

    warp_single_eye(src, dst, w, h, face.left_eye, face.left_pupil, eff_strength);
    warp_single_eye(src, dst, w, h, face.right_eye, face.right_pupil, eff_strength);
}

fn warp_single_eye(
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    eye: BoundingBox,
    pupil: Point2D,
    strength: f32,
) {
    let ew_px = eye.width * w as f32;
    let eh_px = eye.height * h as f32;
    if ew_px < 10.0 || eh_px < 4.0 {
        return;
    }

    // Blink guard: skip if eye is nearly closed
    let aspect = eh_px / ew_px;
    if aspect < 0.16 {
        return;
    }

    // Target gaze point: center of the eye socket, nudged slightly upward toward webcam above screen
    let target_x = (eye.x + eye.width * 0.5) * w as f32;
    let target_y = (eye.y + eye.height * 0.44) * h as f32;
    let pupil_x = pupil.x * w as f32;
    let pupil_y = pupil.y * h as f32;

    // Displacement to pull the pupil toward the target lens gaze
    let dx = ((target_x - pupil_x) * strength).clamp(-ew_px * 0.28, ew_px * 0.28);
    let dy = ((target_y - pupil_y) * strength).clamp(-eh_px * 0.35, eh_px * 0.35);

    if dx.abs() < 0.25 && dy.abs() < 0.25 {
        return;
    }

    let rx = ew_px * 0.46;
    let ry = eh_px * 0.52;
    let cx = target_x;
    let cy = (eye.y + eye.height * 0.5) * h as f32;

    let x_min = ((cx - rx).floor() as isize).max(0) as usize;
    let x_max = ((cx + rx).ceil() as isize).min((w - 1) as isize) as usize;
    let y_min = ((cy - ry).floor() as isize).max(0) as usize;
    let y_max = ((cy + ry).ceil() as isize).min((h - 1) as isize) as usize;

    let wf = (w - 1) as f32;
    let hf = (h - 1) as f32;

    for y in y_min..=y_max {
        let ny = (y as f32 - cy) / ry;
        let ny2 = ny * ny;
        for x in x_min..=x_max {
            let nx = (x as f32 - cx) / rx;
            let r2 = nx * nx + ny2;
            if r2 >= 1.0 {
                continue;
            }
            // Smooth falloff to zero at the eye contour so eyelids never tear
            let edge = 1.0 - r2;
            let weight = edge * edge * (-1.4 * r2).exp();
            let sx = (x as f32 - dx * weight).clamp(0.0, wf);
            let sy = (y as f32 - dy * weight).clamp(0.0, hf);

            let idx = (y * w + x) * 4;
            sample_bilinear_bgra(src, w, h, sx, sy, &mut dst[idx..idx + 4]);
        }
    }
}

#[inline]
fn sample_bilinear_bgra(src: &[u8], w: usize, h: usize, sx: f32, sy: f32, out: &mut [u8]) {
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
