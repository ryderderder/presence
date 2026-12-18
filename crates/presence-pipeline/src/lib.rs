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
    pub source_fps: f32,
    pub output_fps: f32,
    pub capture_ms: f32,
    pub vision_ms: f32,
    pub gaze_ms: f32,
    pub flow_ms: f32,
    pub gpu_render_ms: f32,
    pub frame_gen_latency_ms: f32,
    pub total_ms: f32,
    pub src_width: u32,
    pub src_height: u32,
    pub out_width: u32,
    pub out_height: u32,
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

/// Target GPU super-resolution output resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UpscaleResolution {
    /// Pass through camera native resolution (e.g. 1080p/720p).
    Native,
    /// 2560x1440 QHD Cinema ISP upscale.
    Qhd2K,
    /// 3840x2160 4K UHD Cinema ISP upscale.
    Uhd4K,
}

impl UpscaleResolution {
    pub fn dimensions(&self, src_w: u32, src_h: u32) -> (u32, u32) {
        match self {
            UpscaleResolution::Native => (src_w.max(640), src_h.max(360)),
            UpscaleResolution::Qhd2K => (2560, 1440),
            UpscaleResolution::Uhd4K => (3840, 2160),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            UpscaleResolution::Native => "Native",
            UpscaleResolution::Qhd2K => "2K QHD",
            UpscaleResolution::Uhd4K => "4K UHD",
        }
    }
}

/// Curated out-of-the-box studio color looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorPreset {
    Natural,
    StudioWarm,
    CinemaTeal,
    CrispClean,
    MoodyNoir,
}

impl ColorPreset {
    pub fn as_shader_id(&self) -> u32 {
        match self {
            ColorPreset::Natural => 0,
            ColorPreset::StudioWarm => 1,
            ColorPreset::CinemaTeal => 2,
            ColorPreset::CrispClean => 3,
            ColorPreset::MoodyNoir => 4,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            ColorPreset::Natural => "Natural",
            ColorPreset::StudioWarm => "Warm",
            ColorPreset::CinemaTeal => "Cinema",
            ColorPreset::CrispClean => "Crisp",
            ColorPreset::MoodyNoir => "Noir",
        }
    }
}

/// Active camera, GPU super-resolution, frame gen, color grading & AI settings.
/// Everything here defines the exact WYSIWYG broadcast output feed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct StudioConfig {
    // Eye Contact
    pub eye_contact_enabled: bool,
    pub eye_contact_engine: EyeContactEngine,
    pub eye_contact_strength: f32,
    pub eye_vertical_lift: f32,
    pub eye_horizontal_bias: f32,

    // Face Tracking Studio Gimbal
    pub face_tracking_enabled: bool,
    pub framing_preset: FramingPreset,
    pub auto_level_horizon: bool,
    pub auto_frame_smoothing: f32,

    // 4K Cinema Super-Resolution & Sensor ISP
    pub upscale_resolution: UpscaleResolution,
    /// Skin-protected CAS lens acutance (0.0..1.0).
    pub upscale_sharpness: f32,
    /// Motion-compensated temporal + YCbCr chroma sensor denoise (0.0..1.0).
    pub denoise_strength: f32,
    /// Skin-tone protection against harsh sharpening (0.0..1.0).
    pub skin_protection: f32,
    /// Subtle 4K cinema optical micro-texture (0.0..1.0).
    pub micro_grain: f32,
    /// Gentle 35mm full-frame optical vignette (0.0..1.0).
    pub lens_vignette: f32,

    // Optical-Flow Frame Generation (30 -> 60 FPS)
    pub frame_gen_enabled: bool,
    /// Occlusion anti-ghosting strictness (0.7 = Relaxed, 1.0 = Balanced, 1.4 = Strict).
    pub motion_sensitivity: f32,

    // Color Grading & Camera ISP
    pub color_grading_enabled: bool,
    pub color_preset: ColorPreset,
    pub exposure_ev: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub temperature: f32,
    pub tint: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub clarity: f32,
    pub lut_path: Option<String>,
    pub lut_intensity: f32,

    // Hardware Camera Controls (AVFoundation)
    pub lock_hw_exposure: bool,
    pub lock_hw_white_balance: bool,

    // Broadcast Output & View Helpers
    pub mirror_camera: bool,
    pub show_before_after: bool,
    pub show_tracking_hud: bool,
    pub loupe_4k_mode: bool,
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

            upscale_resolution: UpscaleResolution::Uhd4K,
            upscale_sharpness: 0.68,
            denoise_strength: 0.45,
            skin_protection: 0.85,
            micro_grain: 0.14,
            lens_vignette: 0.16,

            frame_gen_enabled: true,
            motion_sensitivity: 1.0,

            color_grading_enabled: true,
            color_preset: ColorPreset::Natural,
            exposure_ev: 0.05,
            contrast: 0.10,
            highlights: -0.08,
            shadows: 0.10,
            temperature: 0.0,
            tint: 0.0,
            saturation: 0.0,
            vibrance: 0.12,
            clarity: 0.18,
            lut_path: None,
            lut_intensity: 0.85,

            lock_hw_exposure: false,
            lock_hw_white_balance: false,

            mirror_camera: false,
            show_before_after: false,
            show_tracking_hud: false,
            loupe_4k_mode: false,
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
                    name: "Natural 4K Studio".to_string(),
                    builtin: true,
                    config: StudioConfig::default(),
                },
                StudioProfile {
                    name: "Cinema Podcast".to_string(),
                    builtin: true,
                    config: StudioConfig {
                        eye_contact_enabled: true,
                        eye_contact_strength: 1.25,
                        framing_preset: FramingPreset::Tight,
                        auto_frame_smoothing: 0.82,
                        upscale_resolution: UpscaleResolution::Uhd4K,
                        upscale_sharpness: 0.72,
                        micro_grain: 0.22,
                        lens_vignette: 0.30,
                        color_preset: ColorPreset::CinemaTeal,
                        contrast: 0.22,
                        shadows: 0.05,
                        highlights: -0.15,
                        clarity: 0.24,
                        ..StudioConfig::default()
                    },
                },
                StudioProfile {
                    name: "Bright Keynote".to_string(),
                    builtin: true,
                    config: StudioConfig {
                        eye_contact_enabled: true,
                        framing_preset: FramingPreset::Studio,
                        upscale_resolution: UpscaleResolution::Uhd4K,
                        lens_vignette: 0.06,
                        color_preset: ColorPreset::CrispClean,
                        exposure_ev: 0.18,
                        contrast: 0.08,
                        shadows: 0.24,
                        vibrance: 0.15,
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
                        upscale_resolution: UpscaleResolution::Native,
                        upscale_sharpness: 0.0,
                        denoise_strength: 0.0,
                        micro_grain: 0.0,
                        lens_vignette: 0.0,
                        frame_gen_enabled: false,
                        color_grading_enabled: false,
                        exposure_ev: 0.0,
                        contrast: 0.0,
                        highlights: 0.0,
                        shadows: 0.0,
                        vibrance: 0.0,
                        clarity: 0.0,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_profile_json_deserializes_with_defaults() {
        let legacy_json = r#"{
            "active_index": 0,
            "profiles": [{
                "name": "Legacy Call",
                "builtin": false,
                "config": {
                    "eye_contact_enabled": true,
                    "mirror_camera": true
                }
            }]
        }"#;
        let store: ProfileStore =
            serde_json::from_str(legacy_json).expect("legacy profile JSON should load cleanly");
        let cfg = &store.active_profile().config;
        assert!(cfg.eye_contact_enabled);
        assert!(cfg.mirror_camera);
        assert_eq!(cfg.upscale_resolution, UpscaleResolution::Uhd4K);
        assert!(cfg.frame_gen_enabled);
    }
}
