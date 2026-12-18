use crate::FaceTrackingResult;
use presence_pipeline::{FramingPreset, StudioConfig};
use std::time::Instant;

/// Studio virtual PTZ gimbal with deadzone, velocity-adaptive damping, and horizon roll leveling.
pub struct StudioGimbal {
    cx: f32,
    cy: f32,
    zoom: f32,
    roll_rad: f32,
    hold_cx: f32,
    hold_cy: f32,
    hold_zoom: f32,
    last_seen: Option<Instant>,
    initialized: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct GimbalTransform {
    pub cx: f32,
    pub cy: f32,
    pub zoom: f32,
    pub roll_rad: f32,
}

impl Default for StudioGimbal {
    fn default() -> Self {
        Self::new()
    }
}

impl StudioGimbal {
    pub fn new() -> Self {
        Self {
            cx: 0.5,
            cy: 0.45,
            zoom: 1.0,
            roll_rad: 0.0,
            hold_cx: 0.5,
            hold_cy: 0.45,
            hold_zoom: 1.0,
            last_seen: None,
            initialized: false,
        }
    }

    pub fn update(
        &mut self,
        face: &FaceTrackingResult,
        config: &StudioConfig,
        dt: f32,
    ) -> GimbalTransform {
        let dt = dt.clamp(1.0 / 120.0, 0.15);

        if !config.face_tracking_enabled {
            let alpha = 1.0 - (-dt * 8.0).exp();
            self.cx += (0.5 - self.cx) * alpha;
            self.cy += (0.5 - self.cy) * alpha;
            self.zoom += (1.0 - self.zoom) * alpha;
            self.roll_rad += (0.0 - self.roll_rad) * alpha;
            return GimbalTransform {
                cx: self.cx,
                cy: self.cy,
                zoom: self.zoom,
                roll_rad: self.roll_rad,
            };
        }

        let (desired_face_h, min_zoom, max_zoom, headroom_y) = match config.framing_preset {
            FramingPreset::Tight => (0.48, 1.40, 2.40, 0.46),
            FramingPreset::Studio => (0.39, 1.25, 2.05, 0.56),
            FramingPreset::Wide => (0.30, 1.12, 1.65, 0.62),
        };

        let (target_cx, target_cy, target_zoom, target_roll) =
            if face.face_detected && face.face_bounds.width > 0.04 {
                let raw_cx = (face.face_bounds.x + face.face_bounds.width * 0.5).clamp(0.12, 0.88);
                let raw_cy =
                    (face.face_bounds.y + face.face_bounds.height * headroom_y).clamp(0.16, 0.84);
                let raw_zoom =
                    (desired_face_h / face.face_bounds.height.max(0.10)).clamp(min_zoom, max_zoom);

                self.hold_cx = raw_cx;
                self.hold_cy = raw_cy;
                self.hold_zoom = raw_zoom;
                self.last_seen = Some(Instant::now());

                // Gentle horizon leveling (counter-rotate up to ±10° head/camera tilt)
                let roll = if config.auto_level_horizon {
                    (-face.roll_deg.clamp(-12.0, 12.0) * 0.65).to_radians()
                } else {
                    0.0
                };
                (raw_cx, raw_cy, raw_zoom, roll)
            } else if let Some(seen) = self.last_seen
                && seen.elapsed().as_secs_f32() < 1.8
            {
                // Hold steady briefly when user ducks or turns momentarily
                (self.hold_cx, self.hold_cy, self.hold_zoom, 0.0)
            } else {
                // Gracefully return to full frame
                (0.5, 0.5, 1.0, 0.0)
            };

        if !self.initialized {
            self.cx = target_cx;
            self.cy = target_cy;
            self.zoom = target_zoom;
            self.roll_rad = target_roll;
            self.initialized = true;
        } else {
            // Velocity-adaptive deadzone: ignores micro-breathing jitter, accelerates smoothly on real movement
            let dist = ((target_cx - self.cx).powi(2) + (target_cy - self.cy).powi(2)).sqrt();
            let deadzone = 0.012;
            let response = (1.0 - config.auto_frame_smoothing.clamp(0.0, 0.95)) * 10.0 + 2.2;
            let pos_speed = if dist < deadzone {
                response * 0.15
            } else {
                response * (1.0 + (dist * 8.0).min(2.8))
            };
            let pos_alpha = 1.0 - (-dt * pos_speed).exp();
            let zoom_alpha = 1.0 - (-dt * (response * 0.7)).exp();
            let roll_alpha = 1.0 - (-dt * 4.0).exp();

            self.cx += (target_cx - self.cx) * pos_alpha;
            self.cy += (target_cy - self.cy) * pos_alpha;
            self.zoom += (target_zoom - self.zoom) * zoom_alpha;
            self.roll_rad += (target_roll - self.roll_rad) * roll_alpha;
        }

        // Clamp center so zoomed viewport stays strictly inside source frame
        let half_w = 0.5 / self.zoom.max(1.0);
        let half_h = 0.5 / self.zoom.max(1.0);
        let clamped_cx = self.cx.clamp(half_w, 1.0 - half_w);
        let clamped_cy = self.cy.clamp(half_h, 1.0 - half_h);

        GimbalTransform {
            cx: clamped_cx,
            cy: clamped_cy,
            zoom: self.zoom.max(1.0),
            roll_rad: self.roll_rad,
        }
    }
}
