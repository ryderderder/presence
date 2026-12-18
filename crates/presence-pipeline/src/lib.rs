use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

/// Raw video frame passing through the Presence pipeline.
#[derive(Debug, Clone)]
pub struct VideoFrame {
    pub width: u32,
    pub height: u32,
    /// BGRA8 pixel buffer (Phase 1 CPU/staging; will upgrade to zero-copy IOSurface/Metal texture).
    pub data: Vec<u8>,
    pub captured_at: Instant,
}

/// Real-time performance and latency telemetry shown in the Presence HUD.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct LatencyMetrics {
    pub fps: f32,
    pub capture_ms: f32,
    pub ai_ms: f32,
    pub render_ms: f32,
    pub total_ms: f32,
}

impl LatencyMetrics {
    /// Effects exceeding 65ms end-to-end are flagged as too slow for live video calls.
    pub const LIVE_CALL_BUDGET_MS: f32 = 65.0;

    pub fn within_live_budget(&self) -> bool {
        self.total_ms <= Self::LIVE_CALL_BUDGET_MS
    }
}

/// Active effect toggles for the Phase 1 prototype.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioConfig {
    pub eye_contact_enabled: bool,
    pub eye_contact_strength: f32,
    pub face_tracking_enabled: bool,
    pub auto_frame_smoothing: f32,
    pub show_before_after: bool,
    pub recording_mode_only_allowed: bool,
}

impl Default for StudioConfig {
    fn default() -> Self {
        Self {
            eye_contact_enabled: true,
            eye_contact_strength: 0.85,
            face_tracking_enabled: true,
            auto_frame_smoothing: 0.75,
            show_before_after: false,
            recording_mode_only_allowed: false,
        }
    }
}

/// Helper to measure stage durations in milliseconds.
pub struct StageTimer {
    start: Instant,
}

impl StageTimer {
    pub fn start() -> Self {
        Self {
            start: Instant::now(),
        }
    }

    pub fn elapsed_ms(&self) -> f32 {
        duration_to_ms(self.start.elapsed())
    }
}

pub fn duration_to_ms(d: Duration) -> f32 {
    d.as_secs_f32() * 1000.0
}
