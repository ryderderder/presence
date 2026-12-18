use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Raw video frame passing through the Presence pipeline.
#[derive(Debug, Clone)]
pub struct VideoFrame {
    pub width: u32,
    pub height: u32,
    /// Tightly-packed BGRA8 pixel buffer.
    pub data: Vec<u8>,
    pub captured_at: Instant,
}

/// Real-time performance and latency telemetry shown in the Presence HUD.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct LatencyMetrics {
    pub fps: f32,
    pub capture_ms: f32,
    pub vision_ms: f32,
    pub gaze_ms: f32,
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

/// Eye-contact synthesis engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EyeContactEngine {
    /// DeepWarp CNN via ONNX Runtime + CoreML (learned optical flow + lighting correction).
    NeuralDeepWarp,
    /// Rigid iris translation with seamless sclera stretch.
    RigidIris,
}

/// Studio gimbal framing preset for Face Tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FramingPreset {
    /// Close-up podcast / headshot crop.
    Tight,
    /// Classic head-and-shoulders studio framing.
    Studio,
    /// Wide desk shot with gentle pan/tilt tracking.
    Wide,
}

/// Active camera & AI settings. Everything here defines the exact broadcast output feed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct StudioConfig {
    pub eye_contact_enabled: bool,
    pub eye_contact_engine: EyeContactEngine,
    pub eye_contact_strength: f32,
    /// Vertical lift in units of eye width (positive lifts gaze up toward webcam above screen).
    pub eye_vertical_lift: f32,
    /// Horizontal target offset in units of eye width (calibrated or manually nudged).
    pub eye_horizontal_bias: f32,
    pub face_tracking_enabled: bool,
    pub framing_preset: FramingPreset,
    /// Automatically counter-rotates minor head/camera tilt.
    pub auto_level_horizon: bool,
    /// Gimbal smoothing (0.40 = Snappy, 0.72 = Balanced, 0.88 = Cinematic).
    pub auto_frame_smoothing: f32,
    /// Mirrors the actual camera output feed (WYSIWYG broadcast parity with destination apps).
    pub mirror_camera: bool,
    pub show_before_after: bool,
    pub show_tracking_hud: bool,
    pub recording_mode_only_allowed: bool,
}

impl Default for StudioConfig {
    fn default() -> Self {
        Self {
            eye_contact_enabled: true,
            eye_contact_engine: EyeContactEngine::NeuralDeepWarp,
            eye_contact_strength: 1.0,
            eye_vertical_lift: 0.14,
            eye_horizontal_bias: 0.0,
            face_tracking_enabled: true,
            framing_preset: FramingPreset::Studio,
            auto_level_horizon: true,
            auto_frame_smoothing: 0.72,
            mirror_camera: false,
            show_before_after: false,
            show_tracking_hud: false,
            recording_mode_only_allowed: false,
        }
    }
}

/// Named studio preset ("Look") saved locally by the user.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioProfile {
    pub name: String,
    pub builtin: bool,
    pub config: StudioConfig,
}

/// Persistent collection of studio profiles saved to macOS Application Support.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileStore {
    pub active_index: usize,
    pub profiles: Vec<StudioProfile>,
}

impl Default for ProfileStore {
    fn default() -> Self {
        Self {
            active_index: 0,
            profiles: vec![
                StudioProfile {
                    name: "Natural Call".to_string(),
                    builtin: true,
                    config: StudioConfig::default(),
                },
                StudioProfile {
                    name: "Podcast Close-Up".to_string(),
                    builtin: true,
                    config: StudioConfig {
                        eye_contact_enabled: true,
                        eye_contact_strength: 1.35,
                        framing_preset: FramingPreset::Tight,
                        auto_frame_smoothing: 0.82,
                        ..StudioConfig::default()
                    },
                },
                StudioProfile {
                    name: "Raw Camera".to_string(),
                    builtin: true,
                    config: StudioConfig {
                        eye_contact_enabled: false,
                        face_tracking_enabled: false,
                        auto_level_horizon: false,
                        ..StudioConfig::default()
                    },
                },
            ],
        }
    }
}

impl ProfileStore {
    pub fn storage_path() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("Presence")
            .join("profiles.json")
    }

    pub fn load() -> Self {
        let path = Self::storage_path();
        if let Ok(raw) = std::fs::read_to_string(&path)
            && let Ok(mut store) = serde_json::from_str::<ProfileStore>(&raw)
            && !store.profiles.is_empty()
        {
            store.active_index = store.active_index.min(store.profiles.len() - 1);
            return store;
        }
        Self::default()
    }

    pub fn save(&self) {
        let path = Self::storage_path();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(path, json);
        }
    }

    pub fn active_profile(&self) -> &StudioProfile {
        &self.profiles[self.active_index.min(self.profiles.len() - 1)]
    }

    pub fn update_active_config(&mut self, config: StudioConfig) {
        let idx = self.active_index.min(self.profiles.len() - 1);
        self.profiles[idx].config = config;
        self.save();
    }

    pub fn save_as_new(&mut self, config: StudioConfig) -> usize {
        let mut n = 1usize;
        let name = loop {
            let cand = format!("Custom Look {}", n);
            if !self.profiles.iter().any(|p| p.name == cand) {
                break cand;
            }
            n += 1;
        };
        self.profiles.push(StudioProfile {
            name,
            builtin: false,
            config,
        });
        self.active_index = self.profiles.len() - 1;
        self.save();
        self.active_index
    }

    pub fn delete_active(&mut self) -> bool {
        if self.profiles.len() <= 1 || self.active_profile().builtin {
            return false;
        }
        self.profiles.remove(self.active_index);
        self.active_index = self.active_index.saturating_sub(1);
        self.save();
        true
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
