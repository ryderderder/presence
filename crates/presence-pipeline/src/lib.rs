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
    pub seg_ms: f32,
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

/// Studio gimbal framing preset for Face Tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FramingPreset {
    Tight,
    Studio,
    Wide,
}

/// Target GPU super-resolution output resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UpscaleResolution {
    Native,
    Qhd2K,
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
    RedCinema,
}

impl ColorPreset {
    pub fn as_shader_id(&self) -> u32 {
        match self {
            ColorPreset::Natural => 0,
            ColorPreset::StudioWarm => 1,
            ColorPreset::CinemaTeal => 2,
            ColorPreset::CrispClean => 3,
            ColorPreset::MoodyNoir => 4,
            ColorPreset::RedCinema => 5,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            ColorPreset::Natural => "Natural",
            ColorPreset::StudioWarm => "Warm",
            ColorPreset::CinemaTeal => "Cinema",
            ColorPreset::CrispClean => "Crisp",
            ColorPreset::MoodyNoir => "Noir",
            ColorPreset::RedCinema => "RED",
        }
    }
}

/// Studio background processing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackgroundMode {
    Off,
    Blur,
    Remove,
    Replace,
}

impl BackgroundMode {
    pub fn as_shader_id(&self) -> u32 {
        match self {
            BackgroundMode::Off => 0,
            BackgroundMode::Blur => 1,
            BackgroundMode::Remove => 2,
            BackgroundMode::Replace => 3,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            BackgroundMode::Off => "OFF",
            BackgroundMode::Blur => "Blur",
            BackgroundMode::Remove => "Remove",
            BackgroundMode::Replace => "Replace",
        }
    }
}

/// Backdrop style used when `BackgroundMode::Remove` is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackgroundRemovalStyle {
    StudioDark,
    PureBlack,
    ChromaGreen,
    StudioLight,
}

impl BackgroundRemovalStyle {
    pub fn as_shader_id(&self) -> u32 {
        match self {
            BackgroundRemovalStyle::StudioDark => 0,
            BackgroundRemovalStyle::PureBlack => 1,
            BackgroundRemovalStyle::ChromaGreen => 2,
            BackgroundRemovalStyle::StudioLight => 3,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            BackgroundRemovalStyle::StudioDark => "Dark",
            BackgroundRemovalStyle::PureBlack => "Black",
            BackgroundRemovalStyle::ChromaGreen => "Green",
            BackgroundRemovalStyle::StudioLight => "Light",
        }
    }
}

/// Curated neural hair color / sheen styles (powered by BiSeNet 19-class hair mask).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HairColorPreset {
    Original,
    JetBlack,
    PlatinumBlonde,
    AuburnCopper,
    SilverFox,
    ElectricIndigo,
    RoseGold,
}

impl HairColorPreset {
    pub fn as_shader_id(&self) -> u32 {
        match self {
            Self::Original => 0,
            Self::JetBlack => 1,
            Self::PlatinumBlonde => 2,
            Self::AuburnCopper => 3,
            Self::SilverFox => 4,
            Self::ElectricIndigo => 5,
            Self::RoseGold => 6,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Original => "Natural",
            Self::JetBlack => "Jet Black",
            Self::PlatinumBlonde => "Platinum",
            Self::AuburnCopper => "Auburn",
            Self::SilverFox => "Silver",
            Self::ElectricIndigo => "Indigo",
            Self::RoseGold => "Rose Gold",
        }
    }
}

/// Curated virtual wardrobe studio outfit transforms (powered by BiSeNet cloth class).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WardrobePreset {
    Original,
    CharcoalSuit,
    MidnightNavy,
    CrispWhite,
    MatteBlack,
    OliveStudio,
}

impl WardrobePreset {
    pub fn as_shader_id(&self) -> u32 {
        match self {
            Self::Original => 0,
            Self::CharcoalSuit => 1,
            Self::MidnightNavy => 2,
            Self::CrispWhite => 3,
            Self::MatteBlack => 4,
            Self::OliveStudio => 5,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Original => "Original",
            Self::CharcoalSuit => "Charcoal",
            Self::MidnightNavy => "Navy",
            Self::CrispWhite => "White",
            Self::MatteBlack => "Black",
            Self::OliveStudio => "Olive",
        }
    }
}

/// Real-time 478-pt 3D tracked creative & Snapchat-style studio filters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CreativeFilter {
    None,
    StudioGlasses,
    CyberVisor,
    NeonHalo,
    AnimeInk,
    Hologram,
    GoldenSparkle,
}

impl CreativeFilter {
    pub fn as_shader_id(&self) -> u32 {
        match self {
            Self::None => 0,
            Self::StudioGlasses => 1,
            Self::CyberVisor => 2,
            Self::NeonHalo => 3,
            Self::AnimeInk => 4,
            Self::Hologram => 5,
            Self::GoldenSparkle => 6,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::None => "Off",
            Self::StudioGlasses => "Glasses",
            Self::CyberVisor => "Visor",
            Self::NeonHalo => "Neon Halo",
            Self::AnimeInk => "Anime Ink",
            Self::Hologram => "Hologram",
            Self::GoldenSparkle => "Sparkle",
        }
    }
}

/// Real-time 60 FPS VTuber 3D Avatar mode driven by 478-pt gaze, blink, mouth & head pose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AvatarMode {
    Off,
    AnimeCel,
    StudioSculpt,
    CyberDroid,
    CustomVrm,
}

impl AvatarMode {
    pub fn as_shader_id(&self) -> u32 {
        match self {
            Self::Off => 0,
            Self::AnimeCel => 1,
            Self::StudioSculpt => 2,
            Self::CyberDroid => 3,
            Self::CustomVrm => 4,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::AnimeCel => "Anime VTuber",
            Self::StudioSculpt => "3D Sculpt",
            Self::CyberDroid => "Cyber Bot",
            Self::CustomVrm => "Custom VRM",
        }
    }
}

/// Corner position for simultaneous secondary camera Picture-in-Picture (PiP).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PipCorner {
    BottomRight,
    BottomLeft,
    TopRight,
}

impl PipCorner {
    pub fn as_shader_id(&self) -> u32 {
        match self {
            Self::BottomRight => 0,
            Self::BottomLeft => 1,
            Self::TopRight => 2,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::BottomRight => "Bottom R",
            Self::BottomLeft => "Bottom L",
            Self::TopRight => "Top R",
        }
    }
}

/// Active camera, background, 4K super-resolution, frame gen, color grading & AI settings.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct StudioConfig {
    // Eye Contact (MediaPipe 478-pt Iris + DeepWarp CoreML)
    pub eye_contact_enabled: bool,
    pub eye_contact_strength: f32,
    pub eye_vertical_lift: f32,
    pub eye_horizontal_bias: f32,

    // Face Tracking Studio Gimbal
    pub face_tracking_enabled: bool,
    pub framing_preset: FramingPreset,
    pub auto_level_horizon: bool,
    pub auto_frame_smoothing: f32,

    // Studio Background Engine (RVM Recurrent Matting + Metal DSLR Bokeh / Removal / Multi-Media Replace)
    pub bg_mode: BackgroundMode,
    pub bg_removal_style: BackgroundRemovalStyle,
    /// Aperture bokeh radius for Blur mode (also optional soft depth-of-field on Replace media).
    pub bg_blur_strength: f32,
    /// Guided hair-edge matte refinement & foreground edge color decontamination.
    pub bg_edge_refine: f32,
    /// Subtle studio ambient light wrap from replacement background onto silhouette fringe.
    pub bg_light_wrap: f32,
    /// Path to active PNG, JPEG, WebP, animated GIF, or MP4/MOV video background.
    pub bg_media_path: Option<String>,

    // 4K Cinema Super-Resolution & Sensor ISP
    pub upscale_resolution: UpscaleResolution,
    pub neural_sr_enabled: bool,
    pub upscale_sharpness: f32,
    pub denoise_strength: f32,
    pub skin_protection: f32,
    pub micro_grain: f32,
    pub lens_vignette: f32,
    pub cinema_bloom: f32,
    pub subject_separation: f32,

    // Optical-Flow Frame Generation (30 -> 60 FPS)
    pub frame_gen_enabled: bool,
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

    // Studio AI Relighting (3D Face-Normal Key Light, Hair Rim Backlight, Eye Catchlights)
    pub relight_enabled: bool,
    pub relight_key_intensity: f32,
    pub relight_key_azimuth: f32,
    pub relight_key_warmth: f32,
    pub relight_rim_intensity: f32,
    pub relight_catchlights: f32,
    pub relight_fill_shadows: f32,

    // Grooming, Retouching, Expression Assist & Reference-Photo Look Transfer
    pub grooming_enabled: bool,
    pub skin_smooth: f32,
    pub jaw_sculpt: f32,
    pub clean_shaven: f32,
    pub smile_assist: f32,
    pub teeth_eye_brighten: f32,
    pub reference_photo_path: Option<String>,
    pub reference_look_strength: f32,

    // Hair Color, Virtual Wardrobe & 3D Tracked Creative Filters
    pub hair_style: HairColorPreset,
    pub hair_intensity: f32,
    pub wardrobe_style: WardrobePreset,
    pub wardrobe_intensity: f32,
    pub creative_filter: CreativeFilter,

    // VTuber 3D Avatar Mode (Built-in + Custom .VRM/.GLB)
    pub avatar_mode: AvatarMode,
    pub custom_vrm_path: Option<String>,

    // Creator Tools: Broadcast Lower-Third, Dual-Cam PiP, Teleprompter
    pub lower_third_enabled: bool,
    pub lower_third_name: String,
    pub lower_third_title: String,
    pub pip_enabled: bool,
    pub pip_corner: PipCorner,
    pub pip_scale: f32,
    pub teleprompter_enabled: bool,
    pub teleprompter_playing: bool,
    pub teleprompter_speed: f32,
    pub teleprompter_font_size: f32,
    pub teleprompter_script: String,

    // Broadcast Output & View Helpers
    pub mirror_camera: bool,
    pub show_before_after: bool,
    pub show_tracking_hud: bool,
    pub loupe_4k_mode: bool,
    pub recording_mode_only_allowed: bool,
}

impl StudioConfig {
    /// Returns true when any active feature benefits from BiSeNet 19-class semantic parsing
    /// (hair, clothes, skin, teeth/lips). When false, face parsing skips completely (0ms overhead).
    pub fn needs_face_parsing(&self) -> bool {
        self.hair_style != HairColorPreset::Original
            || self.wardrobe_style != WardrobePreset::Original
            || (self.grooming_enabled
                && (self.skin_smooth > 0.02
                    || self.clean_shaven > 0.02
                    || self.teeth_eye_brighten > 0.02
                    || self.reference_look_strength > 0.02))
    }

    /// Returns true when any active feature uses 478-pt 3D facial geometry & iris telemetry.
    pub fn needs_face_mesh(&self) -> bool {
        self.eye_contact_enabled
            || self.relight_enabled
            || self.grooming_enabled
            || self.creative_filter != CreativeFilter::None
            || self.avatar_mode != AvatarMode::Off
            || self.show_tracking_hud
    }
}

impl Default for StudioConfig {
    fn default() -> Self {
        Self {
            eye_contact_enabled: true,
            eye_contact_strength: 1.0,
            eye_vertical_lift: 0.14,
            eye_horizontal_bias: 0.0,

            face_tracking_enabled: true,
            framing_preset: FramingPreset::Studio,
            auto_level_horizon: true,
            auto_frame_smoothing: 0.72,

            bg_mode: BackgroundMode::Blur,
            bg_removal_style: BackgroundRemovalStyle::StudioDark,
            bg_blur_strength: 0.65,
            bg_edge_refine: 0.80,
            bg_light_wrap: 0.35,
            bg_media_path: None,

            upscale_resolution: UpscaleResolution::Uhd4K,
            neural_sr_enabled: true,
            upscale_sharpness: 0.44,
            denoise_strength: 0.65,
            skin_protection: 0.88,
            micro_grain: 0.0,
            lens_vignette: 0.24,
            cinema_bloom: 0.42,
            subject_separation: 0.45,

            frame_gen_enabled: true,
            motion_sensitivity: 1.0,

            color_grading_enabled: true,
            color_preset: ColorPreset::RedCinema,
            exposure_ev: 0.04,
            contrast: 0.16,
            highlights: -0.14,
            shadows: -0.06,
            temperature: 0.04,
            tint: -0.02,
            saturation: 0.04,
            vibrance: 0.16,
            clarity: 0.22,
            lut_path: None,
            lut_intensity: 0.85,

            lock_hw_exposure: false,
            lock_hw_white_balance: false,

            relight_enabled: false,
            relight_key_intensity: 0.45,
            relight_key_azimuth: 0.35,
            relight_key_warmth: 0.15,
            relight_rim_intensity: 0.40,
            relight_catchlights: 0.55,
            relight_fill_shadows: 0.30,

            grooming_enabled: false,
            skin_smooth: 0.35,
            jaw_sculpt: 0.0,
            clean_shaven: 0.0,
            smile_assist: 0.0,
            teeth_eye_brighten: 0.25,
            reference_photo_path: None,
            reference_look_strength: 0.0,

            hair_style: HairColorPreset::Original,
            hair_intensity: 0.70,
            wardrobe_style: WardrobePreset::Original,
            wardrobe_intensity: 0.80,
            creative_filter: CreativeFilter::None,

            avatar_mode: AvatarMode::Off,
            custom_vrm_path: None,

            lower_third_enabled: false,
            lower_third_name: "Presence Studio".to_string(),
            lower_third_title: "Live 4K · 60 FPS".to_string(),
            pip_enabled: false,
            pip_corner: PipCorner::BottomRight,
            pip_scale: 0.26,
            teleprompter_enabled: false,
            teleprompter_playing: false,
            teleprompter_speed: 0.35,
            teleprompter_font_size: 18.0,
            teleprompter_script: "Welcome everyone! Thanks for joining today. Notice how Eye Contact keeps my eyes naturally locked on the camera lens while I read these notes right below the top bezel.\n\nPress Play to start smooth auto-scrolling, adjust the speed slider, or click any line to jump straight to your next talking point.".to_string(),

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
                        bg_mode: BackgroundMode::Blur,
                        bg_blur_strength: 0.82,
                        upscale_resolution: UpscaleResolution::Uhd4K,
                        neural_sr_enabled: true,
                        upscale_sharpness: 0.48,
                        denoise_strength: 0.68,
                        micro_grain: 0.0,
                        lens_vignette: 0.34,
                        cinema_bloom: 0.56,
                        subject_separation: 0.58,
                        color_preset: ColorPreset::RedCinema,
                        contrast: 0.24,
                        shadows: -0.10,
                        highlights: -0.18,
                        clarity: 0.28,
                        ..StudioConfig::default()
                    },
                },
                StudioProfile {
                    name: "Virtual Green Screen".to_string(),
                    builtin: true,
                    config: StudioConfig {
                        bg_mode: BackgroundMode::Remove,
                        bg_removal_style: BackgroundRemovalStyle::ChromaGreen,
                        bg_edge_refine: 0.88,
                        bg_light_wrap: 0.0,
                        lens_vignette: 0.0,
                        micro_grain: 0.0,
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
                        bg_mode: BackgroundMode::Off,
                        upscale_resolution: UpscaleResolution::Native,
                        neural_sr_enabled: false,
                        upscale_sharpness: 0.0,
                        denoise_strength: 0.0,
                        micro_grain: 0.0,
                        lens_vignette: 0.0,
                        cinema_bloom: 0.0,
                        subject_separation: 0.0,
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
                    "eye_contact_engine": "RigidIris",
                    "bg_ultra_quality": true,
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
        assert_eq!(cfg.bg_mode, BackgroundMode::Blur);
        assert!(cfg.frame_gen_enabled);
    }
}
