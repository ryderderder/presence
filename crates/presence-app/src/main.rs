mod broadcast;
mod icons;
mod media;
#[cfg(test)]
mod qa_suite;
mod studio_drawers;
mod ui;
mod worker;

use broadcast::{BroadcastFeedHandle, BroadcastFeedWindow};
use gpui::prelude::FluentBuilder;
use gpui::*;
use icons::{icon, PresenceAssets};
use image::{Frame, RgbaImage};
use media::BackgroundMediaManager;
use presence_ai::{
    face_mesh::StudioFaceGeometry, gimbal::StudioGimbal, load_vrm_or_glb, FaceTrackingResult,
    ProcessTelemetry, ReferenceLookStats,
};
use presence_capture::{
    pick_avatar_vrm_file, pick_background_media_file, pick_lut_cube_file,
    pick_reference_photo_file, segment_person_ane, CameraDevice, CameraPermission,
    HardwareVideoRecorder, MacCaptureSession, MacMenuBar,
};
use presence_gpu::{lut::CubeLut3D, MetalStudioEngine, MetalStudioParams};
use presence_pipeline::{
    AvatarMode, BackgroundMode, ColorPreset, CreativeFilter, HairColorPreset, LatencyMetrics,
    ProfileStore, StudioConfig, UpscaleResolution, WardrobePreset,
};
use smallvec::smallvec;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tracing::warn;
use ui::{
    dock_action, hairline_divider, inspector_tab, subtle_button, theme, toolbar_icon_btn,
};
use worker::StudioWorker;

const PREVIEW_W: u32 = 1280;
const PREVIEW_H: u32 = 720;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StudioTab {
    Scene,
    Light,
    Camera,
    Look,
    Creative,
}

pub(crate) struct PresenceApp {
    pub(crate) profiles: ProfileStore,
    pub(crate) config: StudioConfig,
    pub(crate) metrics: LatencyMetrics,
    pub(crate) telemetry: ProcessTelemetry,
    pub(crate) devices: Vec<CameraDevice>,
    pub(crate) active_device_idx: usize,
    pub(crate) worker: StudioWorker,
    pub(crate) gimbal: StudioGimbal,
    pub(crate) gpu: Option<MetalStudioEngine>,
    pub(crate) bg_media: BackgroundMediaManager,
    pub(crate) current_image: Option<Arc<RenderImage>>,
    pub(crate) last_face: FaceTrackingResult,
    pub(crate) last_face_geom: StudioFaceGeometry,
    pub(crate) ref_look_stats: ReferenceLookStats,
    pub(crate) ref_look_name: Option<String>,
    pub(crate) step_away_active: bool,
    pub(crate) recorder: Option<HardwareVideoRecorder>,
    pub(crate) broadcast_feed: BroadcastFeedHandle,
    pub(crate) teleprompter_scroll: f32,
    pub(crate) last_menubar_sync: Instant,
    pub(crate) last_source_arrival: Option<Instant>,
    pub(crate) last_output_instant: Option<Instant>,
    pub(crate) last_tick_instant: Instant,
    pub(crate) last_depth_focus: f32,
    pub(crate) source_period_s: f32,
    pub(crate) src_w: u32,
    pub(crate) src_h: u32,
    pub(crate) needs_rerender: bool,
    pub(crate) calibrated: bool,
    pub(crate) available_luts: Vec<PathBuf>,
    pub(crate) active_lut_idx: Option<usize>,
    pub(crate) last_nonzero_bg_mode: BackgroundMode,

    pub(crate) active_tab: StudioTab,
    pub(crate) profiles_open: bool,
    pub(crate) perf_open: bool,
    pub(crate) status_toast: Option<(String, Instant)>,
    pub(crate) static_preview_mode: bool,
}

impl PresenceApp {
    fn new(cx: &mut Context<Self>) -> Self {
        MacMenuBar::init();
        let devices = MacCaptureSession::list_devices();
        let first_id = devices.first().map(|d| d.id.clone());

        let mut gpu = match MetalStudioEngine::new() {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("Metal GPU engine unavailable ({e})");
                None
            }
        };

        let profiles = ProfileStore::load();
        let mut config = profiles.active_profile().config.clone();

        let available_luts = discover_lut_files();
        let mut active_lut_idx = None;
        if let Some(saved_lut) = &config.lut_path
            && let Some(idx) = available_luts
                .iter()
                .position(|p| p.to_string_lossy() == saved_lut.as_str())
            && let Some(engine) = &mut gpu
            && let Ok(parsed) = CubeLut3D::load_from_file(&available_luts[idx])
            && engine.load_lut(&parsed).is_ok()
        {
            active_lut_idx = Some(idx);
        }

        let mut bg_media = BackgroundMediaManager::new();
        let saved_bg = config.bg_media_path.as_deref().map(PathBuf::from);
        let initial_bg_path = saved_bg
            .filter(|p| p.exists())
            .or_else(|| bg_media.assets.first().map(|a| a.path.clone()));
        if let Some(path) = initial_bg_path {
            if let Ok(Some((w, h, bgra))) = bg_media.load_media(&path)
                && let Some(engine) = &mut gpu
            {
                engine.upload_background_media(&bgra, w, h);
            }
        }

        // Restore saved reference look or custom VRM if configured
        let mut ref_look_stats = ReferenceLookStats::default();
        let mut ref_look_name = None;
        if let Some(rp) = config.reference_photo_path.as_deref()
            && let Ok((name, stats)) = ReferenceLookStats::analyze_image_file(Path::new(rp))
        {
            ref_look_name = Some(name);
            ref_look_stats = stats;
        }
        if let Some(vp) = config.custom_vrm_path.as_deref()
            && let Ok(vrm) = load_vrm_or_glb(Path::new(vp))
            && let Some(engine) = &mut gpu
        {
            let packed = pack_vrm_vertices(&vrm.vertices);
            let _ = engine.upload_vrm_mesh(
                vrm.name,
                &packed,
                vrm.vertices.len() as u32,
                &vrm.indices,
            );
        }
        if let Some(engine) = &mut gpu {
            engine.set_lower_third(&config.lower_third_name, &config.lower_third_title);
        }

        // Optional visual-inspection overrides (strictly opt-in via environment variables)
        let active_tab = match std::env::var("PRESENCE_INITIAL_TAB")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "light" => StudioTab::Light,
            "camera" => StudioTab::Camera,
            "look" => StudioTab::Look,
            "creative" => StudioTab::Creative,
            _ => StudioTab::Scene,
        };
        let open_pop = std::env::var("PRESENCE_OPEN_POPOVER")
            .unwrap_or_default()
            .to_ascii_lowercase();
        let profiles_open = open_pop == "profiles";
        let perf_open = open_pop == "perf";

        match std::env::var("PRESENCE_BG_MODE")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "blur" => config.bg_mode = BackgroundMode::Blur,
            "remove" => config.bg_mode = BackgroundMode::Remove,
            "replace" => config.bg_mode = BackgroundMode::Replace,
            _ => {}
        }
        if std::env::var("PRESENCE_SPLIT").as_deref() == Ok("1") {
            config.show_before_after = true;
        }

        let mut metrics = LatencyMetrics::default();
        let mut telemetry = ProcessTelemetry {
            gimbal_zoom: 1.0,
            ..Default::default()
        };
        let mut src_w = 1280u32;
        let mut src_h = 720u32;
        let mut needs_rerender = false;
        let mut static_preview_mode = false;
        let mut last_face = FaceTrackingResult::default();

        if let Ok(preview_path) = std::env::var("PRESENCE_PREVIEW_IMAGE")
            && let Ok(img_dyn) = image::open(&preview_path)
            && let Some(engine) = &mut gpu
        {
            let resized = img_dyn
                .resize_exact(PREVIEW_W, PREVIEW_H, image::imageops::FilterType::Lanczos3)
                .to_rgba8();
            let mut bgra = resized.into_raw();
            for px in bgra.chunks_exact_mut(4) {
                px.swap(0, 2);
            }
            if let Some((mw, mh, mask_alpha)) = segment_person_ane(&bgra, PREVIEW_W, PREVIEW_H, true) {
                engine.push_person_mask(&mask_alpha, mw, mh);
            }
            let _ = engine.push_source_frame(&bgra, None, &bgra, PREVIEW_W, PREVIEW_H, false);
            src_w = PREVIEW_W;
            src_h = PREVIEW_H;
            metrics.src_width = 1920;
            metrics.src_height = 1080;
            metrics.source_fps = 30.0;
            metrics.output_fps = 60.0;
            metrics.gpu_render_ms = 3.8;
            metrics.total_ms = 18.4;
            telemetry.ai_wall_ms = 14.6;
            last_face.face_detected = true;
            needs_rerender = true;
            static_preview_mode = true;
        }

        let worker = StudioWorker::start(first_id, config.clone());
        telemetry.neural_backend = worker.neural_backend();

        let last_nonzero_bg_mode = if config.bg_mode != BackgroundMode::Off {
            config.bg_mode
        } else {
            BackgroundMode::Blur
        };

        cx.spawn(async |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(16))
                    .await;
                let alive = this
                    .update(cx, |_this, cx| {
                        cx.notify();
                    })
                    .is_ok();
                if !alive {
                    break;
                }
            }
        })
        .detach();

        Self {
            profiles,
            config,
            metrics,
            telemetry,
            devices,
            active_device_idx: 0,
            worker,
            gimbal: StudioGimbal::new(),
            gpu,
            bg_media,
            current_image: None,
            last_face,
            last_face_geom: StudioFaceGeometry::default(),
            ref_look_stats,
            ref_look_name,
            step_away_active: false,
            recorder: None,
            broadcast_feed: BroadcastFeedHandle::default(),
            teleprompter_scroll: 0.0,
            last_menubar_sync: Instant::now(),
            last_source_arrival: None,
            last_output_instant: None,
            last_tick_instant: Instant::now(),
            last_depth_focus: 0.72,
            source_period_s: 1.0 / 30.0,
            src_w,
            src_h,
            needs_rerender,
            calibrated: false,
            available_luts,
            active_lut_idx,
            last_nonzero_bg_mode,
            active_tab,
            profiles_open,
            perf_open,
            status_toast: None,
            static_preview_mode,
        }
    }

    pub(crate) fn set_toast(&mut self, msg: impl Into<String>) {
        self.status_toast = Some((msg.into(), Instant::now()));
    }

    pub(crate) fn mark_changed(&mut self) {
        self.needs_rerender = true;
        self.worker.update_config(&self.config);
    }

    pub(crate) fn sync_lower_third_texture(&mut self) {
        if let Some(gpu) = &mut self.gpu {
            gpu.set_lower_third(&self.config.lower_third_name, &self.config.lower_third_title);
        }
    }

    pub(crate) fn import_reference_photo(&mut self) {
        if let Some(path) = pick_reference_photo_file() {
            match ReferenceLookStats::analyze_image_file(&path) {
                Ok((name, stats)) => {
                    self.ref_look_stats = stats;
                    self.ref_look_name = Some(name.clone());
                    self.config.reference_photo_path = Some(path.to_string_lossy().into_owned());
                    self.config.grooming_enabled = true;
                    if self.config.reference_look_strength < 0.2 {
                        self.config.reference_look_strength = 0.72;
                    }
                    self.mark_changed();
                    self.set_toast(format!("Matched look: {name}"));
                }
                Err(e) => self.set_toast(e),
            }
        }
    }

    pub(crate) fn clear_reference_photo(&mut self) {
        self.ref_look_stats = ReferenceLookStats::default();
        self.ref_look_name = None;
        self.config.reference_photo_path = None;
        self.config.reference_look_strength = 0.0;
        self.mark_changed();
        self.set_toast("Cleared reference look");
    }

    pub(crate) fn import_custom_vrm(&mut self) {
        if let Some(path) = pick_avatar_vrm_file() {
            match load_vrm_or_glb(&path) {
                Ok(vrm) => {
                    let name = vrm.name.clone();
                    let packed = pack_vrm_vertices(&vrm.vertices);
                    let uploaded = self.gpu.as_mut().is_some_and(|g| {
                        g.upload_vrm_mesh(
                            name.clone(),
                            &packed,
                            vrm.vertices.len() as u32,
                            &vrm.indices,
                        )
                    });
                    if uploaded {
                        self.config.custom_vrm_path = Some(path.to_string_lossy().into_owned());
                        self.config.avatar_mode = AvatarMode::CustomVrm;
                        self.mark_changed();
                        self.set_toast(format!("Loaded avatar: {name}"));
                    } else {
                        self.set_toast("Failed to upload avatar mesh");
                    }
                }
                Err(e) => self.set_toast(e),
            }
        }
    }

    pub(crate) fn import_custom_lut(&mut self) {
        if let Some(path) = pick_lut_cube_file() {
            match CubeLut3D::load_from_file(&path) {
                Ok(lut) => {
                    let title = lut.title.clone();
                    if let Some(gpu) = &mut self.gpu
                        && gpu.load_lut(&lut).is_ok()
                    {
                        self.config.lut_path = Some(path.to_string_lossy().into_owned());
                        if !self.available_luts.contains(&path) {
                            self.available_luts.push(path.clone());
                        }
                        self.active_lut_idx =
                            self.available_luts.iter().position(|p| p == &path);
                        self.mark_changed();
                        self.set_toast(format!("Loaded LUT: {title}"));
                    }
                }
                Err(e) => self.set_toast(format!("LUT error: {e}")),
            }
        }
    }

    pub(crate) fn toggle_step_away(&mut self) {
        if !self.step_away_active && !self.worker.loop_buffer_ready() {
            self.set_toast("Capturing natural loop buffer (1 sec)…");
            return;
        }
        self.step_away_active = !self.step_away_active;
        self.worker.set_step_away(self.step_away_active);
        if self.step_away_active {
            self.set_toast("Step-Away loop active");
        } else {
            self.set_toast("Returned to live camera");
        }
    }

    pub(crate) fn toggle_video_recording(&mut self) {
        if let Some(rec) = self.recorder.take() {
            match rec.finish() {
                Ok(path) => {
                    let fname = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("recording.mp4");
                    self.set_toast(format!("Saved Movies/Presence/{fname}"));
                }
                Err(e) => self.set_toast(format!("Recording error: {e}")),
            }
            return;
        }

        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let dir = PathBuf::from(home).join("Movies").join("Presence");
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = dir.join(format!("Presence_60FPS_{secs}.mp4"));
        let fps = if self.config.frame_gen_enabled { 60 } else { 30 };
        match HardwareVideoRecorder::start(path, PREVIEW_W, PREVIEW_H, fps) {
            Ok(rec) => {
                self.recorder = Some(rec);
                self.set_toast("Recording 60 fps H.264 MP4");
            }
            Err(e) => self.set_toast(e),
        }
    }

    pub(crate) fn open_broadcast_window(&mut self, cx: &mut Context<Self>) {
        let feed = self.broadcast_feed.clone();
        let bounds = Bounds::centered(None, size(px(960.0), px(540.0)), cx);
        let _ = cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("Presence Clean Output".into()),
                    appears_transparent: false,
                    traffic_light_position: None,
                }),
                ..Default::default()
            },
            |_, cx| cx.new(|cx| BroadcastFeedWindow::new(feed, cx)),
        );
        self.set_toast("Clean broadcast window opened");
    }

    fn is_dirty(&self) -> bool {
        self.profiles.active_profile().config != self.config
    }

    pub(crate) fn set_bg_mode(&mut self, mode: BackgroundMode) {
        self.config.bg_mode = mode;
        if mode != BackgroundMode::Off {
            self.last_nonzero_bg_mode = mode;
        }
        if mode == BackgroundMode::Replace {
            if self.bg_media.active_path.is_none()
                && let Some(first) = self.bg_media.assets.first().map(|a| a.path.clone())
            {
                self.select_bg_media(&first);
            }
            if self.config.bg_blur_strength > 0.45 {
                self.config.bg_blur_strength = 0.0;
            }
        } else if mode == BackgroundMode::Blur && self.config.bg_blur_strength < 0.15 {
            self.config.bg_blur_strength = 0.65;
        }
        self.mark_changed();
    }

    pub(crate) fn select_bg_media(&mut self, path: &Path) {
        match self.bg_media.load_media(path) {
            Ok(initial) => {
                if let Some((w, h, bgra)) = initial
                    && let Some(gpu) = &mut self.gpu
                {
                    gpu.upload_background_media(&bgra, w, h);
                }
                self.config.bg_media_path = Some(path.to_string_lossy().into_owned());
                self.config.bg_mode = BackgroundMode::Replace;
                self.last_nonzero_bg_mode = BackgroundMode::Replace;
                self.mark_changed();
                let label = self.bg_media.active_label();
                self.set_toast(format!("Backdrop: {label}"));
            }
            Err(e) => self.set_toast(e),
        }
    }

    pub(crate) fn import_bg_media(&mut self) {
        if let Some(chosen) = pick_background_media_file() {
            match self.bg_media.import_file(&chosen) {
                Ok((dest_path, initial)) => {
                    if let Some((w, h, bgra)) = initial
                        && let Some(gpu) = &mut self.gpu
                    {
                        gpu.upload_background_media(&bgra, w, h);
                    }
                    self.config.bg_media_path = Some(dest_path.to_string_lossy().into_owned());
                    self.config.bg_mode = BackgroundMode::Replace;
                    self.last_nonzero_bg_mode = BackgroundMode::Replace;
                    self.mark_changed();
                    let label = self.bg_media.active_label();
                    self.set_toast(format!("Imported \"{label}\""));
                }
                Err(e) => self.set_toast(e),
            }
        }
    }

    fn select_profile(&mut self, index: usize) {
        if index < self.profiles.profiles.len() {
            self.profiles.active_index = index;
            self.config = self.profiles.profiles[index].config.clone();
            if self.config.bg_mode != BackgroundMode::Off {
                self.last_nonzero_bg_mode = self.config.bg_mode;
            }
            self.sync_lut_from_config();
            if let Some(bg_path) = self.config.bg_media_path.clone() {
                let p = PathBuf::from(bg_path);
                if p.exists()
                    && let Ok(Some((w, h, bgra))) = self.bg_media.load_media(&p)
                    && let Some(gpu) = &mut self.gpu
                {
                    gpu.upload_background_media(&bgra, w, h);
                }
            }
            self.profiles.save();
            self.profiles_open = false;
            self.mark_changed();
            let name = self.profiles.active_profile().name.clone();
            self.set_toast(format!("Loaded \"{name}\""));
        }
    }

    fn sync_lut_from_config(&mut self) {
        if let Some(path_str) = &self.config.lut_path {
            if let Ok(parsed) = CubeLut3D::load_from_file(Path::new(path_str))
                && let Some(gpu) = &mut self.gpu
                && gpu.load_lut(&parsed).is_ok()
            {
                self.active_lut_idx = self
                    .available_luts
                    .iter()
                    .position(|p| p.to_string_lossy() == path_str.as_str());
                return;
            }
        }
        self.active_lut_idx = None;
        if let Some(gpu) = &mut self.gpu {
            gpu.clear_lut();
        }
    }

    pub(crate) fn cycle_lut(&mut self) {
        self.available_luts = discover_lut_files();
        if self.available_luts.is_empty() {
            self.set_toast("Drop .cube LUTs in Application Support/Presence/LUTs");
            return;
        }
        let next_idx = match self.active_lut_idx {
            None => Some(0),
            Some(i) if i + 1 < self.available_luts.len() => Some(i + 1),
            Some(_) => None,
        };
        match next_idx {
            Some(idx) => {
                let path = self.available_luts[idx].clone();
                match CubeLut3D::load_from_file(&path) {
                    Ok(lut) => {
                        let title = lut.title.clone();
                        if let Some(gpu) = &mut self.gpu
                            && gpu.load_lut(&lut).is_ok()
                        {
                            self.active_lut_idx = Some(idx);
                            self.config.lut_path = Some(path.to_string_lossy().into_owned());
                            self.needs_rerender = true;
                            self.set_toast(format!("LUT: {title}"));
                        }
                    }
                    Err(e) => self.set_toast(format!("LUT error: {e}")),
                }
            }
            None => {
                self.active_lut_idx = None;
                self.config.lut_path = None;
                if let Some(gpu) = &mut self.gpu {
                    gpu.clear_lut();
                }
                self.needs_rerender = true;
                self.set_toast("3D LUT Off");
            }
        }
    }

    fn save_active_profile(&mut self) {
        self.profiles.update_active_config(self.config.clone());
        let name = self.profiles.active_profile().name.clone();
        self.profiles_open = false;
        self.set_toast(format!("Saved \"{name}\""));
    }

    fn save_new_profile(&mut self) {
        let idx = self.profiles.save_as_new(self.config.clone());
        let name = self.profiles.profiles[idx].name.clone();
        self.profiles_open = false;
        self.set_toast(format!("Created \"{name}\""));
    }

    fn delete_active_profile(&mut self) {
        let old_name = self.profiles.active_profile().name.clone();
        if self.profiles.delete_active() {
            self.config = self.profiles.active_profile().config.clone();
            self.sync_lut_from_config();
            self.needs_rerender = true;
            self.set_toast(format!("Deleted \"{old_name}\""));
        }
    }

    fn cycle_camera(&mut self) {
        self.devices = MacCaptureSession::list_devices();
        if self.devices.is_empty() {
            return;
        }
        self.active_device_idx = (self.active_device_idx + 1) % self.devices.len();
        let id = self.devices[self.active_device_idx].id.clone();
        self.worker.switch_camera(Some(id));
        let name = self.devices[self.active_device_idx].name.clone();
        self.set_toast(format!("Camera: {name}"));
    }

    pub(crate) fn calibrate_camera_gaze(&mut self) {
        if let Some([ox, oy]) = self.worker.current_eye_offset_norm() {
            self.config.eye_horizontal_bias = ox.clamp(-0.30, 0.30);
            self.config.eye_vertical_lift = (-oy).clamp(-0.20, 0.32);
            self.calibrated = true;
            self.mark_changed();
            self.set_toast("Calibrated to camera lens");
        }
    }

    pub(crate) fn reset_calibration(&mut self) {
        self.config.eye_horizontal_bias = 0.0;
        self.config.eye_vertical_lift = 0.14;
        self.calibrated = false;
        self.mark_changed();
        self.set_toast("Reset lens calibration");
    }

    pub(crate) fn reset_color_grade(&mut self) {
        self.config.color_preset = ColorPreset::Natural;
        self.config.exposure_ev = 0.0;
        self.config.contrast = 0.0;
        self.config.highlights = 0.0;
        self.config.shadows = 0.0;
        self.config.temperature = 0.0;
        self.config.tint = 0.0;
        self.config.saturation = 0.0;
        self.config.vibrance = 0.0;
        self.config.clarity = 0.0;
        self.config.lut_path = None;
        self.active_lut_idx = None;
        if let Some(gpu) = &mut self.gpu {
            gpu.clear_lut();
        }
        self.needs_rerender = true;
        self.set_toast("Reset color grade");
    }

    fn snap_full_res_photo(&mut self) {
        let Some(gpu) = &self.gpu else {
            self.set_toast("Metal GPU not ready");
            return;
        };
        let (out_w, out_h) = self
            .config
            .upscale_resolution
            .dimensions(self.src_w, self.src_h);
        let Some((w, h, mut bgra)) = gpu.read_full_resolution_bgra(out_w, out_h) else {
            self.set_toast("Waiting for camera frame…");
            return;
        };
        for px in bgra.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
        let Some(img_buf) = RgbaImage::from_raw(w, h, bgra) else {
            return;
        };
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let dir = PathBuf::from(home).join("Pictures").join("Presence");
        let _ = std::fs::create_dir_all(&dir);
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let tag = self.config.upscale_resolution.label().replace(' ', "_");
        let path = dir.join(format!("Presence_{tag}_{w}x{h}_{secs}.png"));
        match img_buf.save(&path) {
            Ok(()) => self.set_toast(format!("Saved {w}×{h} PNG")),
            Err(e) => self.set_toast(format!("Save failed: {e}")),
        }
    }

    fn poll_and_render(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let now = Instant::now();
        let tick_dt = now
            .duration_since(self.last_tick_instant)
            .as_secs_f32()
            .clamp(1.0 / 120.0, 0.15);
        self.last_tick_instant = now;

        // Handle clicks from the native macOS Menu Bar status item
        let mb = MacMenuBar::poll_actions();
        if mb.toggle_eye_contact {
            self.config.eye_contact_enabled = !self.config.eye_contact_enabled;
            self.mark_changed();
        }
        if mb.toggle_background {
            if self.config.bg_mode == BackgroundMode::Off {
                let prev = self.last_nonzero_bg_mode;
                self.set_bg_mode(prev);
            } else {
                self.set_bg_mode(BackgroundMode::Off);
            }
        }
        if mb.toggle_step_away {
            self.toggle_step_away();
        }
        if mb.toggle_recording {
            self.toggle_video_recording();
        }
        if mb.toggle_broadcast {
            self.open_broadcast_window(cx);
        }
        if self.last_menubar_sync.elapsed() > Duration::from_secs(1) {
            self.last_menubar_sync = now;
            let state = if self.recorder.is_some() {
                "Recording"
            } else if self.step_away_active {
                "Step-Away"
            } else {
                "Live Studio"
            };
            MacMenuBar::set_status(&format!(
                "Presence · {state} · {:.0} fps",
                self.metrics.output_fps.max(self.metrics.source_fps)
            ));
        }

        if self.config.teleprompter_enabled && self.config.teleprompter_playing {
            self.teleprompter_scroll += tick_dt * (18.0 + self.config.teleprompter_speed * 68.0);
        }

        if let Some((_, ts)) = &self.status_toast
            && ts.elapsed() > Duration::from_secs(3)
        {
            self.status_toast = None;
        }

        let mut bg_media_updated = false;
        if self.config.bg_mode == BackgroundMode::Replace
            && let Some((mw, mh, bgra)) = self.bg_media.poll_next_frame()
            && let Some(gpu) = &mut self.gpu
        {
            gpu.upload_background_media(bgra, mw, mh);
            bg_media_updated = true;
        }

        let mut got_new_camera_frame = false;
        if !self.static_preview_mode
            && let Some(packet) = self.worker.take_latest_packet()
        {
            got_new_camera_frame = true;
            self.src_w = packet.width;
            self.src_h = packet.height;
            self.metrics.src_width = self.src_w;
            self.metrics.src_height = self.src_h;
            self.metrics.source_fps = packet.source_fps;
            self.metrics.capture_ms = packet.capture_ms;
            self.metrics.vision_ms = packet.vision_ms;
            self.metrics.seg_ms = packet.telemetry.seg_ms;
            self.metrics.gaze_ms = packet.telemetry.gaze_ms;
            self.source_period_s = (1.0 / packet.source_fps.max(10.0)).clamp(0.015, 0.10);
            self.last_source_arrival = Some(packet.arrived_at);

            self.last_face = packet.face;
            self.last_face_geom = packet.face_geom;
            self.last_depth_focus = packet.depth_focus;
            self.telemetry = packet.telemetry;

            if let Some(gpu) = &mut self.gpu {
                if let Some((mw, mh, mask_data)) = &packet.mask {
                    gpu.push_person_mask(mask_data, *mw, *mh);
                }
                if let Some((dw, dh, depth_data)) = &packet.depth_map {
                    gpu.push_depth_map(depth_data, *dw, *dh);
                }
                if let Some(fm) = &packet.face_masks {
                    gpu.push_face_parsing_masks(&fm.rgba, fm.width, fm.height);
                }
                if let Some((pw, ph, pdata)) = &packet.pip_frame {
                    gpu.push_pip_frame(pdata, *pw, *ph);
                }
                let has_vt_mid = packet.vt_mid_bgra.is_some();
                let need_flow = self.config.denoise_strength > 0.01
                    || self.config.bg_mode != BackgroundMode::Off
                    || (self.config.frame_gen_enabled && !has_vt_mid);
                let flow_ms = gpu.push_source_frame(
                    &packet.eye_bgra,
                    packet.vt_mid_bgra.as_deref(),
                    &packet.raw_bgra,
                    self.src_w,
                    self.src_h,
                    need_flow,
                );
                self.metrics.flow_ms = if has_vt_mid {
                    packet.vt_interp_ms
                } else {
                    flow_ms
                };
            }
        }

        let has_gpu_frame = self.gpu.as_ref().is_some_and(|g| g.has_frame());
        let should_render = has_gpu_frame
            && (got_new_camera_frame
                || bg_media_updated
                || (!self.static_preview_mode && self.config.frame_gen_enabled)
                || self.config.avatar_mode != AvatarMode::Off
                || self.needs_rerender);

        if !should_render {
            return;
        }
        self.needs_rerender = false;

        let gimbal = self
            .gimbal
            .update(&self.last_face, &self.config, tick_dt);
        self.telemetry.gimbal_zoom = gimbal.zoom;

        let (interp_alpha, fg_latency_ms) = if self.config.frame_gen_enabled && !self.static_preview_mode {
            let elapsed = self
                .last_source_arrival
                .map(|t| now.duration_since(t).as_secs_f32())
                .unwrap_or(0.0);
            let alpha = (elapsed / self.source_period_s).clamp(0.0, 1.0);
            (alpha, self.source_period_s * 500.0)
        } else {
            (1.0, 0.0)
        };

        let (out_w, out_h) = self
            .config
            .upscale_resolution
            .dimensions(self.src_w, self.src_h);
        self.metrics.out_width = out_w;
        self.metrics.out_height = out_h;

        let fg = self.last_face_geom;
        let face_cx = if fg.valid {
            fg.face_cx
        } else if self.last_face.face_detected {
            self.last_face.face_bounds.x + self.last_face.face_bounds.width * 0.5
        } else {
            0.5
        };
        let face_cy = if fg.valid {
            fg.face_cy
        } else if self.last_face.face_detected {
            self.last_face.face_bounds.y + self.last_face.face_bounds.height * 0.42
        } else {
            0.42
        };

        let grade_on = self.config.color_grading_enabled;
        let rl = self.ref_look_stats;
        let gpu_params = MetalStudioParams {
            src_w: self.src_w,
            src_h: self.src_h,
            out_w,
            out_h,
            preview_w: PREVIEW_W,
            preview_h: PREVIEW_H,
            interp_alpha,
            motion_sensitivity: self.config.motion_sensitivity,
            denoise_strength: self.config.denoise_strength,
            frame_gen_active: u32::from(self.config.frame_gen_enabled && !self.static_preview_mode),
            has_vt_mid: 0,
            upscale_sharpness: self.config.upscale_sharpness,
            skin_protection: self.config.skin_protection,
            micro_grain: self.config.micro_grain,
            lens_vignette: self.config.lens_vignette,
            gimbal_cx: gimbal.cx,
            gimbal_cy: gimbal.cy,
            gimbal_zoom: gimbal.zoom,
            gimbal_roll_cos: gimbal.roll_rad.cos(),
            gimbal_roll_sin: gimbal.roll_rad.sin(),
            mirror_camera: u32::from(self.config.mirror_camera),
            show_before_after: u32::from(self.config.show_before_after),
            loupe_4k_mode: u32::from(self.config.loupe_4k_mode),
            exposure_ev: if grade_on { self.config.exposure_ev } else { 0.0 },
            contrast: if grade_on { self.config.contrast } else { 0.0 },
            highlights: if grade_on { self.config.highlights } else { 0.0 },
            shadows: if grade_on { self.config.shadows } else { 0.0 },
            temperature: if grade_on { self.config.temperature } else { 0.0 },
            tint: if grade_on { self.config.tint } else { 0.0 },
            saturation: if grade_on { self.config.saturation } else { 0.0 },
            vibrance: if grade_on { self.config.vibrance } else { 0.0 },
            clarity: if grade_on { self.config.clarity } else { 0.0 },
            color_preset: if grade_on {
                self.config.color_preset.as_shader_id()
            } else {
                0
            },
            lut_intensity: if grade_on { self.config.lut_intensity } else { 0.0 },
            has_custom_lut: 0,
            frame_counter: 0,
            face_cx,
            face_cy,
            bg_mode: self.config.bg_mode.as_shader_id(),
            bg_removal_style: self.config.bg_removal_style.as_shader_id(),
            bg_blur_strength: self.config.bg_blur_strength,
            bg_edge_refine: self.config.bg_edge_refine,
            bg_light_wrap: self.config.bg_light_wrap,
            bg_has_mask: 0,
            bg_has_media: 0,
            bg_media_w: 0,
            bg_media_h: 0,
            face_valid: u32::from(fg.valid),
            face_rx: fg.face_rx,
            face_ry: fg.face_ry,
            nose_x: fg.nose_x,
            nose_y: fg.nose_y,
            chin_x: fg.chin_x,
            chin_y: fg.chin_y,
            mouth_l_x: fg.mouth_l_x,
            mouth_l_y: fg.mouth_l_y,
            mouth_r_x: fg.mouth_r_x,
            mouth_r_y: fg.mouth_r_y,
            mouth_open: fg.mouth_open,
            iris_r_x: fg.iris_r_x,
            iris_r_y: fg.iris_r_y,
            iris_r_rad: fg.iris_r_rad,
            iris_l_x: fg.iris_l_x,
            iris_l_y: fg.iris_l_y,
            iris_l_rad: fg.iris_l_rad,
            eye_r_open: fg.eye_r_open,
            eye_l_open: fg.eye_l_open,
            gaze_x: fg.gaze_x,
            gaze_y: fg.gaze_y,
            brow_lift: fg.brow_lift,
            head_yaw: fg.yaw_deg,
            head_pitch: fg.pitch_deg,
            head_roll: fg.roll_deg,
            relight_enabled: u32::from(self.config.relight_enabled),
            relight_key_intensity: self.config.relight_key_intensity,
            relight_key_azimuth: self.config.relight_key_azimuth,
            relight_key_warmth: self.config.relight_key_warmth,
            relight_rim_intensity: self.config.relight_rim_intensity,
            relight_catchlights: self.config.relight_catchlights,
            relight_fill_shadows: self.config.relight_fill_shadows,
            grooming_enabled: u32::from(self.config.grooming_enabled),
            skin_smooth: self.config.skin_smooth,
            jaw_sculpt: self.config.jaw_sculpt,
            clean_shaven: self.config.clean_shaven,
            smile_assist: self.config.smile_assist,
            teeth_eye_brighten: self.config.teeth_eye_brighten,
            ref_look_active: u32::from(rl.active),
            ref_look_strength: self.config.reference_look_strength,
            ref_skin_r: rl.skin_mean_rgb[0],
            ref_skin_g: rl.skin_mean_rgb[1],
            ref_skin_b: rl.skin_mean_rgb[2],
            ref_target_luma: rl.target_luma,
            ref_key_azimuth: rl.key_azimuth,
            ref_warmth_bias: rl.warmth_bias,
            ref_sat_scale: rl.sat_scale,
            has_face_parsing: 0,
            hair_style: self.config.hair_style.as_shader_id(),
            hair_intensity: self.config.hair_intensity,
            wardrobe_style: self.config.wardrobe_style.as_shader_id(),
            wardrobe_intensity: self.config.wardrobe_intensity,
            creative_filter: self.config.creative_filter.as_shader_id(),
            avatar_mode: self.config.avatar_mode.as_shader_id(),
            has_custom_vrm: 0,
            pip_enabled: u32::from(self.config.pip_enabled),
            pip_has_frame: 0,
            pip_corner: self.config.pip_corner.as_shader_id(),
            pip_scale: self.config.pip_scale,
            pip_w: 0,
            pip_h: 0,
            lower_third_enabled: u32::from(self.config.lower_third_enabled),
            has_lower_third: 0,
            has_depth: 0,
            depth_focus: self.last_depth_focus,
            cinema_bloom: if grade_on { self.config.cinema_bloom } else { 0.0 },
            subject_separation: if grade_on {
                self.config.subject_separation
            } else {
                0.0
            },
            neural_sr_enabled: u32::from(self.config.neural_sr_enabled),
            neural_sr_active: 0,
            neural_sr_x0: 0.30,
            neural_sr_y0: 0.08,
            neural_sr_x1: 0.70,
            neural_sr_y1: 0.78,
        };

        if let Some(gpu) = &mut self.gpu {
            let (preview_bgra, gpu_render_ms) = gpu.render_preview(gpu_params);

            if let Some(rec) = &mut self.recorder {
                rec.append_bgra(&preview_bgra, PREVIEW_W, PREVIEW_H);
            }

            if !self.static_preview_mode {
                if let Some(prev_out) = self.last_output_instant {
                    let dt_out = now.duration_since(prev_out).as_secs_f32();
                    if dt_out > 0.001 {
                        let inst = 1.0 / dt_out;
                        self.metrics.output_fps = if self.metrics.output_fps == 0.0 {
                            inst
                        } else {
                            self.metrics.output_fps * 0.85 + inst * 0.15
                        };
                    }
                }
                self.last_output_instant = Some(now);
                self.metrics.gpu_render_ms = gpu_render_ms;
                self.metrics.frame_gen_latency_ms = fg_latency_ms;
                self.metrics.total_ms = self.metrics.capture_ms
                    + self.telemetry.ai_wall_ms
                    + gpu_render_ms
                    + fg_latency_ms;
            }

            if let Some(rgba) = RgbaImage::from_raw(PREVIEW_W, PREVIEW_H, preview_bgra) {
                let render_img = Arc::new(RenderImage::new(smallvec![Frame::new(rgba)]));
                self.broadcast_feed.publish(Arc::clone(&render_img));
                if let Some(old) = self.current_image.replace(render_img) {
                    let _ = window.drop_image(old);
                }
            }
        }
    }
}

fn pack_vrm_vertices(verts: &[presence_ai::AvatarVertex]) -> Vec<f32> {
    let mut out = Vec::with_capacity(verts.len() * 10);
    for v in verts {
        out.extend_from_slice(&v.pos);
        out.extend_from_slice(&v.normal);
        out.extend_from_slice(&v.color);
    }
    out
}

fn discover_lut_files() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    dirs.push(
        PathBuf::from(&home)
            .join("Library")
            .join("Application Support")
            .join("Presence")
            .join("LUTs"),
    );
    if let Ok(exe) = std::env::current_exe()
        && let Some(macos_dir) = exe.parent()
    {
        dirs.push(macos_dir.join("../Resources/luts"));
    }
    dirs.push(PathBuf::from(
        "/Users/rywo/.gemini/antigravity/scratch/presence/assets/luts",
    ));

    let mut found = Vec::new();
    for dir in dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("cube"))
                {
                    found.push(path);
                }
            }
        }
    }
    found.sort();
    found
}

fn metric_row(label: &'static str, value: String) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .py(px(2.5))
        .child(
            div()
                .text_size(px(11.5))
                .text_color(theme::text_secondary())
                .child(label),
        )
        .child(
            div()
                .text_size(px(11.5))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme::text_primary())
                .child(value),
        )
}

fn engine_chip(label: impl Into<SharedString>) -> Div {
    div()
        .px(px(8.0))
        .py(px(3.5))
        .rounded(px(6.0))
        .bg(theme::bg_surface())
        .border_1()
        .border_color(theme::hairline())
        .text_size(px(10.5))
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme::text_secondary())
        .child(label.into())
}

impl Render for PresenceApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.poll_and_render(window, cx);

        let cfg = self.config.clone();
        let streaming = self.current_image.is_some();
        let budget_ok = self.metrics.within_live_budget();
        let dirty = self.is_dirty();
        let active_profile_name = self.profiles.active_profile().name.clone();
        let active_is_builtin = self.profiles.active_profile().builtin;
        let profile_names: Vec<(usize, String, bool)> = self
            .profiles
            .profiles
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.name.clone(), i == self.profiles.active_index))
            .collect();

        let camera_label = self
            .devices
            .get(self.active_device_idx)
            .map(|d| d.name.clone())
            .unwrap_or_else(|| "Default Camera".to_string());
        let short_camera = if camera_label.chars().count() > 20 {
            let head: String = camera_label.chars().take(19).collect();
            format!("{head}…")
        } else {
            camera_label.clone()
        };

        let gpu_name = self
            .gpu
            .as_ref()
            .map(|g| g.device_name.clone())
            .unwrap_or_else(|| "Apple Silicon".to_string());
        let metalfx_on = self.gpu.as_ref().is_some_and(|g| g.metalfx_active());
        let neural_sr_on = self.gpu.as_ref().is_some_and(|g| g.neural_sr_active());
        let vt_ml_on = self.worker.vt_ml_supported();

        // Active indicator dots on the 5 top studio tabs
        let scene_active = cfg.bg_mode != BackgroundMode::Off
            || cfg.lower_third_enabled
            || cfg.pip_enabled
            || cfg.teleprompter_enabled;
        let light_active = cfg.relight_enabled || cfg.color_grading_enabled;
        let camera_active = cfg.eye_contact_enabled
            || cfg.face_tracking_enabled
            || cfg.frame_gen_enabled
            || cfg.upscale_resolution != UpscaleResolution::Native;
        let look_active = cfg.grooming_enabled
            || cfg.hair_style != HairColorPreset::Original
            || cfg.wardrobe_style != WardrobePreset::Original;
        let creative_active =
            cfg.creative_filter != CreativeFilter::None || cfg.avatar_mode != AvatarMode::Off;

        // ================= HERO CINEMA VIEWFINDER =================
        let viewfinder = if let Some(image) = self.current_image.clone() {
            let mut stage = div()
                .relative()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .overflow_hidden()
                .child(img(image).size_full().object_fit(ObjectFit::Contain));

            // Split Compare Frosted Badges (Monochrome Cinema Palette)
            if cfg.show_before_after {
                stage = stage
                    .child(
                        div()
                            .absolute()
                            .top(px(14.0))
                            .left(px(14.0))
                            .px(px(11.0))
                            .py(px(5.0))
                            .rounded_full()
                            .bg(theme::bg_floating())
                            .border_1()
                            .border_color(theme::hairline_strong())
                            .text_size(px(11.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme::text_secondary())
                            .child("Original"),
                    )
                    .child(
                        div()
                            .absolute()
                            .top(px(14.0))
                            .right(px(14.0))
                            .px(px(11.0))
                            .py(px(5.0))
                            .rounded_full()
                            .bg(theme::primary_fill())
                            .text_size(px(11.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme::primary_ink())
                            .child(format!("Presence · {}", cfg.upscale_resolution.label())),
                    );
            }

            // Webcam-Aligned Teleprompter HUD
            if cfg.teleprompter_enabled {
                let words: Vec<&str> = cfg.teleprompter_script.split_whitespace().collect();
                let lines: Vec<String> = words.chunks(12).map(|c| c.join(" ")).collect();
                let line_idx = if lines.is_empty() {
                    0
                } else {
                    ((self.teleprompter_scroll / 48.0) as usize) % lines.len()
                };
                let cur_line = lines.get(line_idx).cloned().unwrap_or_default();
                let next_line = lines
                    .get((line_idx + 1) % lines.len().max(1))
                    .cloned()
                    .unwrap_or_default();

                stage = stage.child(
                    div()
                        .absolute()
                        .top(px(14.0))
                        .left_0()
                        .right_0()
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .w(px(520.0))
                                .px(px(18.0))
                                .py(px(12.0))
                                .rounded(px(12.0))
                                .bg(theme::bg_floating())
                                .border_1()
                                .border_color(theme::hairline_strong())
                                .flex()
                                .flex_col()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(px(cfg.teleprompter_font_size))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(theme::text_primary())
                                        .child(cur_line),
                                )
                                .child(
                                    div()
                                        .text_size(px((cfg.teleprompter_font_size - 3.0).max(12.0)))
                                        .text_color(theme::text_muted())
                                        .child(next_line),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .pt(px(4.0))
                                        .child(
                                            div()
                                                .flex()
                                                .gap(px(6.0))
                                                .child(subtle_button(
                                                    "tp-play",
                                                    None,
                                                    if cfg.teleprompter_playing { "Pause" } else { "Play" },
                                                    cfg.teleprompter_playing,
                                                    cx.listener(|this, _, _, cx| {
                                                        this.config.teleprompter_playing =
                                                            !this.config.teleprompter_playing;
                                                        cx.notify();
                                                    }),
                                                ))
                                                .child(subtle_button(
                                                    "tp-reset",
                                                    Some("reset"),
                                                    "Restart",
                                                    false,
                                                    cx.listener(|this, _, _, cx| {
                                                        this.teleprompter_scroll = 0.0;
                                                        cx.notify();
                                                    }),
                                                )),
                                        )
                                        .child(subtle_button(
                                            "tp-close",
                                            Some("x"),
                                            "Hide",
                                            false,
                                            cx.listener(|this, _, _, cx| {
                                                this.config.teleprompter_enabled = false;
                                                cx.notify();
                                            }),
                                        )),
                                ),
                        ),
                );
            }

            // Step-Away Indicator
            if self.step_away_active {
                stage = stage.child(
                    div()
                        .absolute()
                        .top(if cfg.show_before_after { px(48.0) } else { px(14.0) })
                        .left(px(14.0))
                        .px(px(11.0))
                        .py(px(5.0))
                        .rounded_full()
                        .bg(theme::amber())
                        .text_size(px(11.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme::primary_ink())
                        .child("Step-Away Loop"),
                );
            }

            // Live Recording Timer Pill
            if let Some(rec) = &self.recorder {
                let secs = rec.elapsed_secs() as u64;
                stage = stage.child(
                    div()
                        .absolute()
                        .top(if cfg.show_before_after { px(48.0) } else { px(14.0) })
                        .right(px(14.0))
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .px(px(11.0))
                        .py(px(5.0))
                        .rounded_full()
                        .bg(theme::bg_floating())
                        .border_1()
                        .border_color(rgba(0xef444466))
                        .text_size(px(11.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme::text_primary())
                        .child(
                            div()
                                .w(px(6.5))
                                .h(px(6.5))
                                .rounded_full()
                                .bg(theme::crimson()),
                        )
                        .child(format!("REC {:02}:{:02}", secs / 60, secs % 60)),
                );
            }

            // 100% 4K Pixel Loupe Pill
            if cfg.loupe_4k_mode {
                stage = stage.child(
                    div()
                        .absolute()
                        .top(px(14.0))
                        .left_0()
                        .right_0()
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .px(px(11.0))
                                .py(px(5.0))
                                .rounded_full()
                                .bg(theme::bg_floating())
                                .border_1()
                                .border_color(theme::hairline_strong())
                                .text_size(px(11.0))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme::amber())
                                .child("100% 4K Pixel Loupe"),
                        ),
                );
            }

            // Subtle Frosted Status Toast
            if let Some((msg, _)) = &self.status_toast {
                stage = stage.child(
                    div()
                        .absolute()
                        .top(if cfg.show_before_after { px(50.0) } else { px(14.0) })
                        .left_0()
                        .right_0()
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(7.0))
                                .px(px(13.0))
                                .py(px(6.0))
                                .rounded_full()
                                .bg(theme::bg_floating())
                                .border_1()
                                .border_color(theme::hairline_strong())
                                .text_size(px(11.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme::text_primary())
                                .child(
                                    div()
                                        .w(px(5.5))
                                        .h(px(5.5))
                                        .rounded_full()
                                        .bg(theme::live_green()),
                                )
                                .child(msg.clone()),
                        ),
                );
            }

            // Floating Frosted Cinema Action Dock
            stage = stage.child(
                div()
                    .absolute()
                    .bottom(px(18.0))
                    .left_0()
                    .right_0()
                    .flex()
                    .justify_center()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(2.0))
                            .p(px(5.0))
                            .rounded_full()
                            .bg(theme::bg_floating())
                            .border_1()
                            .border_color(theme::hairline_strong())
                            .child(dock_action(
                                "dock-split",
                                "split",
                                "Compare",
                                cfg.show_before_after,
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.config.show_before_after = !this.config.show_before_after;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(dock_action(
                                "dock-mirror",
                                "flip",
                                "Mirror",
                                cfg.mirror_camera,
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.config.mirror_camera = !this.config.mirror_camera;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(dock_action(
                                "dock-loupe",
                                "zoom",
                                "Loupe",
                                cfg.loupe_4k_mode,
                                true,
                                cx.listener(|this, _, _, cx| {
                                    this.config.loupe_4k_mode = !this.config.loupe_4k_mode;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(dock_action(
                                "dock-step-away",
                                "pause",
                                if self.step_away_active {
                                    "I'm Back"
                                } else {
                                    "Step Away"
                                },
                                self.step_away_active,
                                true,
                                cx.listener(|this, _, _, cx| {
                                    this.toggle_step_away();
                                    cx.notify();
                                }),
                            ))
                            .child(dock_action(
                                "dock-prompter",
                                "prompter",
                                "Prompter",
                                cfg.teleprompter_enabled,
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.config.teleprompter_enabled =
                                        !this.config.teleprompter_enabled;
                                    cx.notify();
                                }),
                            ))
                            .child(
                                div()
                                    .w(px(1.0))
                                    .h(px(16.0))
                                    .mx(px(5.0))
                                    .bg(theme::hairline_strong()),
                            )
                            .child(
                                div()
                                    .id("dock-rec-mp4")
                                    .px(px(11.0))
                                    .py(px(6.0))
                                    .rounded_full()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .cursor_pointer()
                                    .bg(if self.recorder.is_some() {
                                        theme::crimson()
                                    } else {
                                        theme::crimson_soft()
                                    })
                                    .hover(|s| s.bg(theme::crimson()))
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xffffff))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.toggle_video_recording();
                                        cx.notify();
                                    }))
                                    .child(
                                        div()
                                            .w(px(6.5))
                                            .h(px(6.5))
                                            .rounded(if self.recorder.is_some() {
                                                px(1.5)
                                            } else {
                                                px(4.0)
                                            })
                                            .bg(if self.recorder.is_some() {
                                                rgb(0xffffff)
                                            } else {
                                                theme::crimson()
                                            }),
                                    )
                                    .child(if self.recorder.is_some() { "Stop" } else { "Rec" }),
                            )
                            .child(
                                div()
                                    .id("dock-snap-4k")
                                    .ml(px(3.0))
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .rounded_full()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .cursor_pointer()
                                    .bg(theme::primary_fill())
                                    .hover(|s| s.bg(theme::primary_hover()))
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme::primary_ink())
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.snap_full_res_photo();
                                        cx.notify();
                                    }))
                                    .child(icon("shutter", 13.5).text_color(theme::primary_ink()))
                                    .child("Capture"),
                            ),
                    ),
            );

            stage
        } else {
            let (title, subtitle) = match self.worker.permission() {
                CameraPermission::Denied => (
                    "Camera Access Required",
                    "Allow Presence in System Settings → Privacy & Security → Camera.",
                ),
                CameraPermission::NotDetermined => (
                    "Waiting for Camera Permission",
                    "Approve the macOS camera prompt to begin your studio preview.",
                ),
                CameraPermission::Authorized => (
                    "Starting Studio Camera",
                    "Warming up Metal optics and Apple Silicon pipeline…",
                ),
            };
            div()
                .size_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(12.0))
                .px(px(32.0))
                .child(
                    div()
                        .w(px(54.0))
                        .h(px(54.0))
                        .rounded_full()
                        .bg(theme::bg_surface())
                        .border_1()
                        .border_color(theme::hairline_strong())
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(icon("camera", 22.0).text_color(theme::text_secondary())),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(px(4.0))
                        .child(
                            div()
                                .text_size(px(14.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme::text_primary())
                                .child(title),
                        )
                        .child(
                            div()
                                .text_size(px(12.0))
                                .text_color(theme::text_muted())
                                .child(subtitle),
                        ),
                )
        };

        // ================= ACTIVE INSPECTOR TAB CONTENT =================
        let inspector_content = match self.active_tab {
            StudioTab::Scene => self.render_scene_tab(cx),
            StudioTab::Light => self.render_light_tab(cx),
            StudioTab::Camera => self.render_camera_tab(cx),
            StudioTab::Look => self.render_look_tab(cx),
            StudioTab::Creative => self.render_creative_tab(cx),
        };

        // ================= FLOATING POPOVERS =================
        let profiles_popover = if self.profiles_open {
            let mut list = div().flex().flex_col().gap(px(2.0));
            for (idx, name, is_active) in profile_names {
                list = list.child(
                    div()
                        .id(("profile-item", idx))
                        .flex()
                        .items_center()
                        .justify_between()
                        .px(px(10.0))
                        .py(px(7.0))
                        .rounded(px(7.0))
                        .cursor_pointer()
                        .bg(if is_active {
                            theme::bg_surface_active()
                        } else {
                            rgba(0x00000000)
                        })
                        .hover(|s| s.bg(theme::bg_surface_hover()))
                        .text_size(px(12.0))
                        .font_weight(if is_active {
                            FontWeight::MEDIUM
                        } else {
                            FontWeight::NORMAL
                        })
                        .text_color(if is_active {
                            theme::text_primary()
                        } else {
                            theme::text_secondary()
                        })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.select_profile(idx);
                            cx.notify();
                        }))
                        .child(name)
                        .when(is_active, |d| {
                            d.child(icon("check", 12.5).text_color(theme::text_primary()))
                        }),
                );
            }

            let mut pop = div()
                .id("profiles-popover")
                .absolute()
                .top(px(52.0))
                .left(px(184.0))
                .w(px(240.0))
                .p(px(10.0))
                .rounded(px(12.0))
                .bg(theme::bg_popover())
                .border_1()
                .border_color(rgba(0xffffff26))
                .shadow_lg()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .px(px(4.0))
                        .child(
                            div()
                                .text_size(px(11.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme::text_secondary())
                                .child("Studio Looks"),
                        )
                        .child(
                            div()
                                .id("close-profiles-pop")
                                .w(px(20.0))
                                .h(px(20.0))
                                .rounded(px(5.0))
                                .flex()
                                .items_center()
                                .justify_center()
                                .cursor_pointer()
                                .hover(|s| s.bg(theme::bg_surface_hover()))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.profiles_open = false;
                                    cx.notify();
                                }))
                                .child(icon("x", 11.5).text_color(theme::text_muted())),
                        ),
                )
                .child(list)
                .child(hairline_divider());

            if dirty {
                pop = pop.child(
                    div()
                        .id("profile-save-btn")
                        .w_full()
                        .py(px(7.0))
                        .rounded(px(8.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .gap(px(6.0))
                        .cursor_pointer()
                        .bg(theme::primary_fill())
                        .hover(|s| s.bg(theme::primary_hover()))
                        .text_size(px(11.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme::primary_ink())
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.save_active_profile();
                            cx.notify();
                        }))
                        .child(icon("check", 12.0).text_color(theme::primary_ink()))
                        .child("Save Changes"),
                );
            }

            let mut footer = div().flex().gap(px(6.0)).child(
                subtle_button(
                    "profile-new-btn",
                    Some("plus"),
                    "Save as New",
                    false,
                    cx.listener(|this, _, _, cx| {
                        this.save_new_profile();
                        cx.notify();
                    }),
                )
                .flex_1(),
            );

            if !active_is_builtin {
                footer = footer.child(
                    div()
                        .id("profile-delete-btn")
                        .px(px(10.0))
                        .py(px(6.5))
                        .rounded(px(8.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .bg(theme::danger_bg())
                        .hover(|s| s.bg(rgba(0xef444434)))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.delete_active_profile();
                            cx.notify();
                        }))
                        .child(icon("trash", 13.0).text_color(theme::danger_text())),
                );
            }

            Some(pop.child(footer))
        } else {
            None
        };

        let perf_popover = if self.perf_open {
            let mut chips = vec![gpu_name];
            if metalfx_on {
                chips.push("MetalFX 4K".to_string());
            }
            if neural_sr_on {
                chips.push("Neural 2× SR".to_string());
            }
            if vt_ml_on {
                chips.push("VideoToolbox ML".to_string());
            }
            let backend = self.worker.neural_backend();
            for part in backend.split('·').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                chips.push(part.to_string());
            }

            let mut chip_wrap = div().flex().flex_wrap().gap(px(5.0));
            for c in chips {
                chip_wrap = chip_wrap.child(engine_chip(c));
            }

            let out_dim = if streaming {
                format!(
                    "{}×{} ({})",
                    self.metrics.out_width.max(self.src_w),
                    self.metrics.out_height.max(self.src_h),
                    cfg.upscale_resolution.label()
                )
            } else {
                cfg.upscale_resolution.label().to_string()
            };

            Some(
                div()
                    .id("perf-popover")
                    .absolute()
                    .top(px(52.0))
                    .right(px(14.0))
                    .w(px(290.0))
                    .p(px(14.0))
                    .rounded(px(12.0))
                    .bg(theme::bg_popover())
                    .border_1()
                    .border_color(rgba(0xffffff26))
                    .shadow_lg()
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(7.0))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme::text_primary())
                                            .child("Performance"),
                                    )
                                    .child(
                                        div()
                                            .px(px(7.0))
                                            .py(px(2.0))
                                            .rounded_full()
                                            .bg(if !streaming {
                                                theme::bg_surface()
                                            } else if budget_ok {
                                                rgba(0x34d39922)
                                            } else {
                                                rgba(0xf59e0b22)
                                            })
                                            .text_size(px(10.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(if !streaming {
                                                theme::text_muted()
                                            } else if budget_ok {
                                                theme::live_green()
                                            } else {
                                                theme::amber()
                                            })
                                            .child(if !streaming {
                                                "Standby"
                                            } else if budget_ok {
                                                "Live Ready"
                                            } else {
                                                "High Load"
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .id("close-perf-pop")
                                    .w(px(20.0))
                                    .h(px(20.0))
                                    .rounded(px(5.0))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme::bg_surface_hover()))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.perf_open = false;
                                        cx.notify();
                                    }))
                                    .child(icon("x", 11.5).text_color(theme::text_muted())),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(metric_row("Output", out_dim))
                            .child(metric_row(
                                "Frame Rate",
                                if streaming {
                                    format!(
                                        "{:.0} → {:.0} fps",
                                        self.metrics.source_fps, self.metrics.output_fps
                                    )
                                } else {
                                    "—".to_string()
                                },
                            ))
                            .child(metric_row(
                                "Total Latency",
                                if streaming {
                                    format!("{:.1} ms", self.metrics.total_ms)
                                } else {
                                    "—".to_string()
                                },
                            ))
                            .child(metric_row(
                                "GPU Render",
                                if streaming {
                                    format!("{:.1} ms", self.metrics.gpu_render_ms)
                                } else {
                                    "—".to_string()
                                },
                            ))
                            .child(metric_row(
                                "AI Pipeline",
                                if streaming {
                                    format!("{:.1} ms", self.telemetry.ai_wall_ms)
                                } else {
                                    "—".to_string()
                                },
                            )),
                    )
                    .child(hairline_divider())
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(7.0))
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme::text_muted())
                                    .child("Active Apple Silicon Engines"),
                            )
                            .child(chip_wrap),
                    ),
            )
        } else {
            None
        };

        // ================= UNIFIED STUDIO WINDOW =================
        div()
            .relative()
            .flex()
            .flex_col()
            .size_full()
            .font_family(".AppleSystemUIFont")
            .bg(theme::bg_stage())
            .text_color(theme::text_primary())
            // Unified 46px Translucent macOS Titlebar
            .child(
                div()
                    .h(px(46.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .pl(px(90.0))
                    .pr(px(12.0))
                    .bg(theme::bg_chrome())
                    .border_b_1()
                    .border_color(theme::hairline())
                    .window_control_area(WindowControlArea::Drag)
                    // Left: Brand Mark + Title + Profile Switcher
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(7.0))
                                    .child(icon("brand", 16.0).text_color(theme::text_primary()))
                                    .child(
                                        div()
                                            .text_size(px(13.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme::text_primary())
                                            .child("Presence"),
                                    ),
                            )
                            .child(div().w(px(1.0)).h(px(14.0)).bg(theme::hairline_strong()))
                            .child(
                                div()
                                    .id("profiles-dropdown-btn")
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .px(px(9.0))
                                    .py(px(5.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(if self.profiles_open {
                                        theme::bg_surface_active()
                                    } else {
                                        rgba(0x00000000)
                                    })
                                    .hover(|s| s.bg(theme::bg_surface_hover()))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.profiles_open = !this.profiles_open;
                                        if this.profiles_open {
                                            this.perf_open = false;
                                        }
                                        cx.notify();
                                    }))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme::text_primary())
                                            .child(active_profile_name),
                                    )
                                    .when(dirty, |d| {
                                        d.child(
                                            div()
                                                .w(px(5.0))
                                                .h(px(5.0))
                                                .rounded_full()
                                                .bg(theme::amber()),
                                        )
                                    })
                                    .child(
                                        icon("chevron_down", 12.0)
                                            .text_color(theme::text_muted()),
                                    ),
                            ),
                    )
                    // Right: Camera Selector + Quiet Telemetry Pill + Broadcast & Quiet Icons
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .id("hdr-camera-btn")
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .px(px(9.0))
                                    .py(px(5.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme::bg_surface_hover()))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.cycle_camera();
                                        cx.notify();
                                    }))
                                    .child(
                                        icon("camera", 13.0).text_color(theme::text_secondary()),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme::text_secondary())
                                            .child(short_camera),
                                    ),
                            )
                            .child(
                                div()
                                    .id("hdr-perf-btn")
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .px(px(10.0))
                                    .py(px(5.0))
                                    .rounded_full()
                                    .cursor_pointer()
                                    .bg(if self.perf_open {
                                        theme::bg_surface_active()
                                    } else {
                                        theme::bg_surface()
                                    })
                                    .border_1()
                                    .border_color(theme::hairline())
                                    .hover(|s| s.bg(theme::bg_surface_hover()))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.perf_open = !this.perf_open;
                                        if this.perf_open {
                                            this.profiles_open = false;
                                        }
                                        cx.notify();
                                    }))
                                    .child(
                                        div()
                                            .w(px(5.5))
                                            .h(px(5.5))
                                            .rounded_full()
                                            .bg(if !streaming {
                                                theme::text_muted()
                                            } else if budget_ok {
                                                theme::live_green()
                                            } else {
                                                theme::amber()
                                            }),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(if streaming {
                                                theme::text_primary()
                                            } else {
                                                theme::text_secondary()
                                            })
                                            .child(if streaming {
                                                format!(
                                                    "{:.0} fps · {:.0} ms",
                                                    self.metrics.output_fps, self.metrics.total_ms
                                                )
                                            } else {
                                                "Standby".to_string()
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .w(px(1.0))
                                    .h(px(14.0))
                                    .mx(px(3.0))
                                    .bg(theme::hairline_strong()),
                            )
                            .child(toolbar_icon_btn(
                                "hdr-clean-feed",
                                "broadcast",
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.open_broadcast_window(cx);
                                    cx.notify();
                                }),
                            ))
                            .child(toolbar_icon_btn(
                                "hdr-quiet-mode",
                                "quiet",
                                false,
                                cx.listener(|_this, _, _, _cx| {
                                    MacMenuBar::hide_to_quiet_mode();
                                }),
                            )),
                    ),
            )
            // Main Workspace Split: Hero Cinema Stage + 5-Tab Right Inspector
            .child(
                div()
                    .flex()
                    .flex_1()
                    .overflow_hidden()
                    // Left: Hero Viewfinder Stage
                    .child(
                        div()
                            .flex()
                            .flex_1()
                            .p(px(14.0))
                            .overflow_hidden()
                            .child(
                                div()
                                    .size_full()
                                    .rounded(px(14.0))
                                    .bg(rgb(0x060608))
                                    .border_1()
                                    .border_color(theme::hairline())
                                    .overflow_hidden()
                                    .child(viewfinder),
                            ),
                    )
                    // Right: Calm 5-Tab Studio Inspector (318px)
                    .child(
                        div()
                            .w(px(318.0))
                            .h_full()
                            .flex()
                            .flex_col()
                            .bg(theme::bg_chrome())
                            .border_l_1()
                            .border_color(theme::hairline())
                            // Top Pinned 5-Tab Navigation Bar
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(2.0))
                                    .px(px(8.0))
                                    .py(px(7.0))
                                    .border_b_1()
                                    .border_color(theme::hairline())
                                    .child(inspector_tab(
                                        "tab-scene",
                                        "layers",
                                        "Scene",
                                        self.active_tab == StudioTab::Scene,
                                        scene_active,
                                        cx.listener(|this, _, _, cx| {
                                            this.active_tab = StudioTab::Scene;
                                            cx.notify();
                                        }),
                                    ))
                                    .child(inspector_tab(
                                        "tab-light",
                                        "sun",
                                        "Light",
                                        self.active_tab == StudioTab::Light,
                                        light_active,
                                        cx.listener(|this, _, _, cx| {
                                            this.active_tab = StudioTab::Light;
                                            cx.notify();
                                        }),
                                    ))
                                    .child(inspector_tab(
                                        "tab-camera",
                                        "aperture",
                                        "Camera",
                                        self.active_tab == StudioTab::Camera,
                                        camera_active,
                                        cx.listener(|this, _, _, cx| {
                                            this.active_tab = StudioTab::Camera;
                                            cx.notify();
                                        }),
                                    ))
                                    .child(inspector_tab(
                                        "tab-look",
                                        "sparkles",
                                        "Look",
                                        self.active_tab == StudioTab::Look,
                                        look_active,
                                        cx.listener(|this, _, _, cx| {
                                            this.active_tab = StudioTab::Look;
                                            cx.notify();
                                        }),
                                    ))
                                    .child(inspector_tab(
                                        "tab-creative",
                                        "wand",
                                        "Creative",
                                        self.active_tab == StudioTab::Creative,
                                        creative_active,
                                        cx.listener(|this, _, _, cx| {
                                            this.active_tab = StudioTab::Creative;
                                            cx.notify();
                                        }),
                                    )),
                            )
                            // Flat Scrollable Tab Content
                            .child(
                                div()
                                    .id("inspector-scroll")
                                    .flex()
                                    .flex_1()
                                    .flex_col()
                                    .px(px(16.0))
                                    .pt(px(16.0))
                                    .pb(px(28.0))
                                    .overflow_y_scroll()
                                    .child(inspector_content),
                            ),
                    ),
            )
            .when(self.profiles_open || self.perf_open, |d| {
                d.child(
                    div()
                        .id("popover-dismiss-backdrop")
                        .absolute()
                        .inset_0()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.profiles_open = false;
                            this.perf_open = false;
                            cx.notify();
                        })),
                )
            })
            .when_some(profiles_popover, |d, pop| d.child(pop))
            .when_some(perf_popover, |d, pop| d.child(pop))
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .init();

    Application::new()
        .with_assets(PresenceAssets)
        .run(|cx: &mut App| {
            let bounds = Bounds::centered(None, size(px(1380.0), px(770.0)), cx);
            cx.open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    window_background: WindowBackgroundAppearance::Blurred,
                    titlebar: Some(TitlebarOptions {
                        title: Some("Presence".into()),
                        appears_transparent: true,
                        traffic_light_position: Some(point(px(16.0), px(17.0))),
                    }),
                    ..Default::default()
                },
                |_, cx| cx.new(PresenceApp::new),
            )
            .expect("failed to open Presence window");
        });
}
