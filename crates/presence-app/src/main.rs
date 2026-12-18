mod broadcast;
mod media;
#[cfg(test)]
mod qa_suite;
mod studio_drawers;
mod ui;
mod worker;

use broadcast::{BroadcastFeedHandle, BroadcastFeedWindow};
use gpui::prelude::FluentBuilder;
use gpui::*;
use image::{Frame, RgbaImage};
use media::BackgroundMediaManager;
use presence_ai::{
    face_mesh::StudioFaceGeometry, gimbal::StudioGimbal, load_vrm_or_glb, FaceTrackingResult,
    ProcessTelemetry, ReferenceLookStats,
};
use presence_capture::{
    pick_avatar_vrm_file, pick_background_media_file, pick_lut_cube_file,
    pick_reference_photo_file, CameraDevice, CameraPermission, HardwareVideoRecorder,
    MacCaptureSession, MacMenuBar,
};
use presence_gpu::{lut::CubeLut3D, MetalStudioEngine, MetalStudioParams};
use presence_pipeline::{
    AvatarMode, BackgroundMode, BackgroundRemovalStyle, ColorPreset, FramingPreset,
    LatencyMetrics, ProfileStore, StudioConfig, UpscaleResolution,
};
use smallvec::smallvec;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tracing::warn;
use ui::{
    dock_pill, feature_body, feature_card, feature_header, section_label, segmented_item,
    segmented_track, studio_slider, theme, toggle_switch,
};
use worker::StudioWorker;

const PREVIEW_W: u32 = 1280;
const PREVIEW_H: u32 = 720;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OpenSection {
    None,
    Background,
    Upscaling,
    FrameGen,
    ColorCamera,
    Lighting,
    Grooming,
    StyleFilters,
    Vtuber,
    EyeContact,
    FaceTracking,
    OverlaysPip,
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

    pub(crate) profiles_open: bool,
    pub(crate) open_section: OpenSection,
    pub(crate) status_toast: Option<(String, Instant)>,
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
            if config.bg_media_path.is_none() {
                config.bg_media_path = Some(path.to_string_lossy().into_owned());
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

        let worker = StudioWorker::start(first_id, config.clone());
        let neural_backend = worker.neural_backend();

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
            metrics: LatencyMetrics::default(),
            telemetry: ProcessTelemetry {
                neural_backend,
                gimbal_zoom: 1.0,
                ..Default::default()
            },
            devices,
            active_device_idx: 0,
            worker,
            gimbal: StudioGimbal::new(),
            gpu,
            bg_media,
            current_image: None,
            last_face: FaceTrackingResult::default(),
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
            src_w: 1280,
            src_h: 720,
            needs_rerender: false,
            calibrated: false,
            available_luts,
            active_lut_idx,
            last_nonzero_bg_mode,
            profiles_open: false,
            open_section: OpenSection::Background,
            status_toast: None,
        }
    }

    pub(crate) fn toggle_section(&mut self, section: OpenSection) {
        self.open_section = if self.open_section == section {
            OpenSection::None
        } else {
            section
        };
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
                    self.set_toast(format!("Best-Day Look matched: {}", name));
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
        self.set_toast("Cleared reference photo look");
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
                        self.set_toast(format!("Loaded 3D VRM Avatar: {}", name));
                    } else {
                        self.set_toast("Failed to upload VRM mesh to Metal GPU");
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
                        self.set_toast(format!("Imported 3D LUT: {}", title));
                    }
                }
                Err(e) => self.set_toast(format!("LUT error: {}", e)),
            }
        }
    }

    pub(crate) fn toggle_step_away(&mut self) {
        if !self.step_away_active && !self.worker.loop_buffer_ready() {
            self.set_toast("Capturing natural loop buffer (wait 1 sec)…");
            return;
        }
        self.step_away_active = !self.step_away_active;
        self.worker.set_step_away(self.step_away_active);
        if self.step_away_active {
            self.set_toast("Step-Away Loop active — safe to step away");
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
                    self.set_toast(format!("Saved Movies/Presence/{}", fname));
                }
                Err(e) => self.set_toast(format!("Recording error: {}", e)),
            }
            return;
        }

        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let dir = PathBuf::from(home).join("Movies").join("Presence");
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = dir.join(format!("Presence_60FPS_{}.mp4", secs));
        let fps = if self.config.frame_gen_enabled { 60 } else { 30 };
        match HardwareVideoRecorder::start(path, PREVIEW_W, PREVIEW_H, fps) {
            Ok(rec) => {
                self.recorder = Some(rec);
                self.set_toast("Recording 60 FPS hardware H.264 MP4…");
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
                    title: Some("Presence Clean Broadcast Output".into()),
                    appears_transparent: false,
                    traffic_light_position: None,
                }),
                ..Default::default()
            },
            |_, cx| cx.new(|cx| BroadcastFeedWindow::new(feed, cx)),
        );
        self.set_toast("Opened Clean Broadcast Feed (select in OBS / Discord / Zoom)");
    }

    fn is_dirty(&self) -> bool {
        self.profiles.active_profile().config != self.config
    }

    fn set_bg_mode(&mut self, mode: BackgroundMode) {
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

    fn select_bg_media(&mut self, path: &Path) {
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
                self.set_toast(format!("Background: {}", label));
            }
            Err(e) => self.set_toast(e),
        }
    }

    fn import_bg_media(&mut self) {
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
                    self.set_toast(format!("Imported \"{}\"", label));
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
            self.set_toast(format!("Loaded \"{}\"", name));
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

    fn cycle_lut(&mut self) {
        self.available_luts = discover_lut_files();
        if self.available_luts.is_empty() {
            self.set_toast("Drop .cube LUTs in ~/Library/Application Support/Presence/LUTs");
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
                            self.set_toast(format!("LUT: {}", title));
                        }
                    }
                    Err(e) => self.set_toast(format!("LUT error: {}", e)),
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
        self.set_toast(format!("Saved \"{}\"", name));
    }

    fn save_new_profile(&mut self) {
        let idx = self.profiles.save_as_new(self.config.clone());
        let name = self.profiles.profiles[idx].name.clone();
        self.set_toast(format!("Created \"{}\"", name));
    }

    fn delete_active_profile(&mut self) {
        let old_name = self.profiles.active_profile().name.clone();
        if self.profiles.delete_active() {
            self.config = self.profiles.active_profile().config.clone();
            self.sync_lut_from_config();
            self.needs_rerender = true;
            self.set_toast(format!("Deleted \"{}\"", old_name));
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
        self.set_toast(format!("Switched to {}", name));
    }

    fn calibrate_camera_gaze(&mut self) {
        if let Some([ox, oy]) = self.worker.current_eye_offset_norm() {
            self.config.eye_horizontal_bias = ox.clamp(-0.30, 0.30);
            self.config.eye_vertical_lift = (-oy).clamp(-0.20, 0.32);
            self.calibrated = true;
            self.mark_changed();
            self.set_toast("Calibrated to camera lens");
        }
    }

    fn reset_calibration(&mut self) {
        self.config.eye_horizontal_bias = 0.0;
        self.config.eye_vertical_lift = 0.14;
        self.calibrated = false;
        self.mark_changed();
        self.set_toast("Reset eye calibration");
    }

    fn reset_color_grade(&mut self) {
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
            self.set_toast("Waiting for first frame…");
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
        let path = dir.join(format!("Presence_{}_{}x{}_{}.png", tag, w, h, secs));
        match img_buf.save(&path) {
            Ok(()) => self.set_toast(format!("Saved {}×{} PNG to Pictures/Presence", w, h)),
            Err(e) => self.set_toast(format!("Save failed: {}", e)),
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
                "Recording MP4"
            } else if self.step_away_active {
                "Step-Away Loop"
            } else {
                "Live Studio"
            };
            MacMenuBar::set_status(&format!(
                "Presence · {} · {:.0} FPS",
                state,
                self.metrics.output_fps.max(self.metrics.source_fps)
            ));
        }

        // Advance webcam-aligned teleprompter scroll smoothly when playing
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
        if let Some(packet) = self.worker.take_latest_packet() {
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
                || self.config.frame_gen_enabled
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

        let (interp_alpha, fg_latency_ms) = if self.config.frame_gen_enabled {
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
            frame_gen_active: u32::from(self.config.frame_gen_enabled),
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
        };

        if let Some(gpu) = &mut self.gpu {
            let (preview_bgra, gpu_render_ms) = gpu.render_preview(gpu_params);

            // Feed hardware VideoToolbox H.264 MP4 recorder directly when recording!
            if let Some(rec) = &mut self.recorder {
                rec.append_bgra(&preview_bgra, PREVIEW_W, PREVIEW_H);
            }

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

impl Render for PresenceApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.poll_and_render(window, cx);

        let cfg = self.config.clone();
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
        let short_camera = if camera_label.len() > 22 {
            format!("{}…", &camera_label[..21])
        } else {
            camera_label.clone()
        };

        let gpu_name = self
            .gpu
            .as_ref()
            .map(|g| g.device_name.clone())
            .unwrap_or_else(|| "Apple Silicon".to_string());
        let lut_label = self
            .gpu
            .as_ref()
            .and_then(|g| g.active_lut_name.clone())
            .unwrap_or_else(|| "None".to_string());

        let bg_assets: Vec<(usize, String, &'static str, PathBuf, bool)> = self
            .bg_media
            .assets
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let is_active = self.bg_media.active_path.as_ref() == Some(&a.path);
                (i, a.name.clone(), a.kind.badge(), a.path.clone(), is_active)
            })
            .collect();

        // ================= HERO VIDEO VIEWFINDER =================
        let viewfinder = if let Some(image) = self.current_image.clone() {
            let mut stage = div()
                .relative()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .overflow_hidden()
                .child(img(image).size_full().object_fit(ObjectFit::Contain));

            // Split-Screen Badges
            if cfg.show_before_after {
                stage = stage
                    .child(
                        div()
                            .absolute()
                            .top_4()
                            .left_4()
                            .px_3()
                            .py(px(5.0))
                            .rounded_full()
                            .bg(theme::glass_badge())
                            .border_1()
                            .border_color(rgb(0x2f3445))
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme::text_secondary())
                            .child("ORIGINAL"),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_4()
                            .right_4()
                            .px_3()
                            .py(px(5.0))
                            .rounded_full()
                            .bg(rgba(0x5e6ad2e0))
                            .border_1()
                            .border_color(rgb(0x838ef0))
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .child(format!("PRESENCE · {}", cfg.upscale_resolution.label())),
                    );
            }

            // Webcam-Aligned Teleprompter HUD (pinned top-center below webcam lens — NEVER recorded/broadcast!)
            if cfg.teleprompter_enabled {
                let words: Vec<&str> = cfg.teleprompter_script.split_whitespace().collect();
                let chunk_sz = 12usize;
                let lines: Vec<String> = words
                    .chunks(chunk_sz)
                    .map(|c| c.join(" "))
                    .collect();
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
                        .top_3()
                        .left_0()
                        .right_0()
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .w(px(540.0))
                                .px_4()
                                .py_2p5()
                                .rounded_xl()
                                .bg(rgba(0x090b10d8))
                                .border_1()
                                .border_color(rgb(0x2c334a))
                                .flex()
                                .flex_col()
                                .gap_1p5()
                                .child(
                                    div()
                                        .text_size(px(cfg.teleprompter_font_size))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(rgb(0xf4f6fc))
                                        .child(cur_line),
                                )
                                .child(
                                    div()
                                        .text_size(px((cfg.teleprompter_font_size - 3.0).max(12.0)))
                                        .text_color(rgb(0x8891a8))
                                        .child(next_line),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .pt_1()
                                        .text_xs()
                                        .child(
                                            div()
                                                .flex()
                                                .gap_1p5()
                                                .child(dock_pill(
                                                    "tp-play",
                                                    if cfg.teleprompter_playing { "Pause" } else { "Play" },
                                                    cfg.teleprompter_playing,
                                                    false,
                                                    cx.listener(|this, _, _, cx| {
                                                        this.config.teleprompter_playing =
                                                            !this.config.teleprompter_playing;
                                                        cx.notify();
                                                    }),
                                                ))
                                                .child(dock_pill(
                                                    "tp-reset",
                                                    "Restart",
                                                    false,
                                                    false,
                                                    cx.listener(|this, _, _, cx| {
                                                        this.teleprompter_scroll = 0.0;
                                                        cx.notify();
                                                    }),
                                                )),
                                        )
                                        .child(dock_pill(
                                            "tp-close",
                                            "Hide",
                                            false,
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

            // Step-Away Loop Banner & Live Hardware MP4 Recording Indicator
            if self.step_away_active {
                stage = stage.child(
                    div()
                        .absolute()
                        .top_4()
                        .left_4()
                        .when(cfg.show_before_after, |d| d.top(px(46.0)))
                        .px_3()
                        .py(px(5.0))
                        .rounded_full()
                        .bg(theme::amber())
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(0x090a0e))
                        .child("STEP-AWAY LOOP ACTIVE"),
                );
            }
            if let Some(rec) = &self.recorder {
                let secs = rec.elapsed_secs() as u64;
                stage = stage.child(
                    div()
                        .absolute()
                        .top_4()
                        .right_4()
                        .when(cfg.show_before_after, |d| d.top(px(46.0)))
                        .flex()
                        .items_center()
                        .gap_1p5()
                        .px_3()
                        .py(px(5.0))
                        .rounded_full()
                        .bg(rgba(0x9b1c1ce8))
                        .border_1()
                        .border_color(rgb(0xf05252))
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(0xffffff))
                        .child(div().w(px(7.0)).h(px(7.0)).rounded_full().bg(rgb(0xff8080)))
                        .child(format!("REC {:02}:{:02}", secs / 60, secs % 60)),
                );
            }

            // 100% 4K Pixel Loupe Banner
            if cfg.loupe_4k_mode {
                stage = stage.child(
                    div()
                        .absolute()
                        .top_4()
                        .left_1_2()
                        .px_3()
                        .py(px(4.0))
                        .rounded_full()
                        .bg(theme::amber())
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(0x090a0e))
                        .child("100% 4K PIXEL LOUPE"),
                );
            }

            // Subtle Status Toast (top center or bottom right)
            if let Some((msg, _)) = &self.status_toast {
                stage = stage.child(
                    div()
                        .absolute()
                        .top_4()
                        .right_4()
                        .when(cfg.show_before_after, |d| d.top(px(48.0)))
                        .px_3()
                        .py(px(6.0))
                        .rounded_lg()
                        .bg(rgba(0x162b22ee))
                        .border_1()
                        .border_color(rgb(0x2ebd78))
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(rgb(0xd8f8e8))
                        .child(msg.clone()),
                );
            }

            // Floating Cinema Action Dock (centered along the bottom of the viewfinder)
            stage = stage.child(
                div()
                    .absolute()
                    .bottom_5()
                    .left_0()
                    .right_0()
                    .flex()
                    .justify_center()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .p(px(5.0))
                            .rounded_full()
                            .bg(theme::glass_dock())
                            .border_1()
                            .border_color(rgb(0x282d3e))
                            .child(dock_pill(
                                "dock-camera",
                                short_camera,
                                false,
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.cycle_camera();
                                    cx.notify();
                                }),
                            ))
                            .child(div().w(px(1.0)).h(px(16.0)).mx_1().bg(rgb(0x262b3b)))
                            .child(dock_pill(
                                "dock-split",
                                "Split",
                                cfg.show_before_after,
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.config.show_before_after = !this.config.show_before_after;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(dock_pill(
                                "dock-loupe",
                                "4K Loupe",
                                cfg.loupe_4k_mode,
                                true,
                                cx.listener(|this, _, _, cx| {
                                    this.config.loupe_4k_mode = !this.config.loupe_4k_mode;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(dock_pill(
                                "dock-mirror",
                                "Mirror",
                                cfg.mirror_camera,
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.config.mirror_camera = !this.config.mirror_camera;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(dock_pill(
                                "dock-step-away",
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
                            .child(dock_pill(
                                "dock-prompter",
                                "Prompter",
                                cfg.teleprompter_enabled,
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.config.teleprompter_enabled =
                                        !this.config.teleprompter_enabled;
                                    cx.notify();
                                }),
                            ))
                            .child(div().w(px(1.0)).h(px(16.0)).mx_1().bg(rgb(0x262b3b)))
                            .child(
                                div()
                                    .id("dock-rec-mp4")
                                    .px_3()
                                    .py(px(6.0))
                                    .rounded_full()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .bg(if self.recorder.is_some() {
                                        rgb(0xdc2626)
                                    } else {
                                        rgb(0x24161a)
                                    })
                                    .hover(|s| s.bg(rgb(0xef4444)))
                                    .border_1()
                                    .border_color(if self.recorder.is_some() {
                                        rgb(0xf87171)
                                    } else {
                                        rgb(0x522229)
                                    })
                                    .text_color(rgb(0xffffff))
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.toggle_video_recording();
                                        cx.notify();
                                    }))
                                    .child(if self.recorder.is_some() {
                                        "■ Stop Rec"
                                    } else {
                                        "● Rec"
                                    }),
                            )
                            .child(
                                div()
                                    .id("dock-snap-4k")
                                    .px_3p5()
                                    .py(px(6.0))
                                    .rounded_full()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .bg(rgb(0xeef0f6))
                                    .hover(|s| s.bg(rgb(0xffffff)))
                                    .text_color(rgb(0x090a0e))
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.snap_full_res_photo();
                                        cx.notify();
                                    }))
                                    .child(format!("Snap {}", cfg.upscale_resolution.label())),
                            ),
                    ),
            );

            stage
        } else {
            let status_msg = match self.worker.permission() {
                CameraPermission::Denied => {
                    "Camera access denied. Enable Presence in System Settings → Privacy & Security → Camera."
                }
                CameraPermission::NotDetermined => "Requesting macOS camera permission…",
                CameraPermission::Authorized => "Initializing Apple Silicon camera & Metal pipeline…",
            };
            div()
                .size_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_2()
                .px_8()
                .child(
                    div()
                        .w(px(10.0))
                        .h(px(10.0))
                        .rounded_full()
                        .bg(theme::accent()),
                )
                .child(
                    div()
                        .text_sm()
                        .text_color(theme::text_secondary())
                        .child(status_msg),
                )
        };

        // ================= PROFILE BAR =================
        let mut profiles_card = feature_card(self.profiles_open, false).child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .px_3()
                .py(px(9.0))
                .gap_2()
                .child(
                    div()
                        .id("profiles-dropdown-btn")
                        .flex_1()
                        .flex()
                        .items_center()
                        .gap_2()
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.profiles_open = !this.profiles_open;
                            cx.notify();
                        }))
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme::text_muted())
                                .child(if self.profiles_open { "▾" } else { "▸" }),
                        )
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme::text_primary())
                                .child(active_profile_name),
                        )
                        .when(dirty, |d| {
                            d.child(
                                div()
                                    .w(px(6.0))
                                    .h(px(6.0))
                                    .rounded_full()
                                    .bg(theme::amber()),
                            )
                        }),
                )
                .child(
                    div()
                        .id("profile-save-btn")
                        .px_2p5()
                        .py(px(4.0))
                        .rounded_md()
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .cursor_pointer()
                        .bg(if dirty {
                            theme::success()
                        } else {
                            theme::bg_pill()
                        })
                        .hover(|s| {
                            if dirty {
                                s
                            } else {
                                s.bg(theme::bg_pill_hover())
                            }
                        })
                        .text_color(if dirty {
                            rgb(0x071a10)
                        } else {
                            theme::text_secondary()
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.save_active_profile();
                            cx.notify();
                        }))
                        .child("Save"),
                ),
        );

        if self.profiles_open {
            let mut body = feature_body();
            let mut list = div().flex().flex_col().gap(px(3.0));
            for (idx, name, is_active) in profile_names {
                list = list.child(
                    div()
                        .id(("profile-item", idx))
                        .flex()
                        .items_center()
                        .justify_between()
                        .px_2p5()
                        .py(px(6.0))
                        .rounded_md()
                        .text_xs()
                        .cursor_pointer()
                        .bg(if is_active {
                            theme::accent_soft()
                        } else {
                            rgba(0x00000000)
                        })
                        .hover(|s| s.bg(theme::bg_pill_hover()))
                        .text_color(if is_active {
                            rgb(0xffffff)
                        } else {
                            theme::text_secondary()
                        })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.select_profile(idx);
                            cx.notify();
                        }))
                        .child(name)
                        .when(is_active, |d| {
                            d.child(div().text_color(theme::accent()).child("✓"))
                        }),
                );
            }
            let mut actions = div().flex().gap_1p5().pt_1().text_xs().child(
                div()
                    .id("profile-new-btn")
                    .flex_1()
                    .py(px(6.0))
                    .flex()
                    .justify_center()
                    .rounded_md()
                    .bg(theme::bg_pill())
                    .hover(|s| s.bg(theme::bg_pill_hover()))
                    .text_color(theme::text_primary())
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.save_new_profile();
                        cx.notify();
                    }))
                    .child("+ Save as New Look"),
            );
            if !active_is_builtin {
                actions = actions.child(
                    div()
                        .id("profile-delete-btn")
                        .px_3()
                        .py(px(6.0))
                        .rounded_md()
                        .bg(theme::danger_bg())
                        .text_color(theme::danger_text())
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.delete_active_profile();
                            cx.notify();
                        }))
                        .child("Delete"),
                );
            }
            body = body.child(list).child(actions);
            profiles_card = profiles_card.child(body);
        }

        // ================= 1. BACKGROUND ACCORDION =================
        let bg_open = self.open_section == OpenSection::Background;
        let bg_on = cfg.bg_mode != BackgroundMode::Off;
        let bg_summary = match cfg.bg_mode {
            BackgroundMode::Off => "Off".to_string(),
            BackgroundMode::Blur => format!("DSLR Bokeh · {:.0}%", cfg.bg_blur_strength * 100.0),
            BackgroundMode::Remove => format!("Remove · {}", cfg.bg_removal_style.label()),
            BackgroundMode::Replace => format!("Replace · {}", self.bg_media.active_label()),
        };

        let mut bg_card = feature_card(bg_open, bg_on).child(feature_header(
            "hdr-background",
            "Background",
            bg_summary,
            bg_open,
            bg_on,
            cx.listener(|this, _, _, cx| {
                this.toggle_section(OpenSection::Background);
                cx.notify();
            }),
            toggle_switch(
                "sw-background",
                bg_on,
                cx.listener(|this, _, _, cx| {
                    if this.config.bg_mode == BackgroundMode::Off {
                        let prev = this.last_nonzero_bg_mode;
                        this.set_bg_mode(prev);
                    } else {
                        this.set_bg_mode(BackgroundMode::Off);
                    }
                    cx.notify();
                }),
            ),
        ));

        if bg_open {
            let mut body = feature_body().child(
                segmented_track()
                    .child(segmented_item(
                        "bg-off",
                        "Off",
                        cfg.bg_mode == BackgroundMode::Off,
                        cx.listener(|this, _, _, cx| {
                            this.set_bg_mode(BackgroundMode::Off);
                            cx.notify();
                        }),
                    ))
                    .child(segmented_item(
                        "bg-blur",
                        "Blur",
                        cfg.bg_mode == BackgroundMode::Blur,
                        cx.listener(|this, _, _, cx| {
                            this.set_bg_mode(BackgroundMode::Blur);
                            cx.notify();
                        }),
                    ))
                    .child(segmented_item(
                        "bg-rem",
                        "Remove",
                        cfg.bg_mode == BackgroundMode::Remove,
                        cx.listener(|this, _, _, cx| {
                            this.set_bg_mode(BackgroundMode::Remove);
                            cx.notify();
                        }),
                    ))
                    .child(segmented_item(
                        "bg-rep",
                        "Replace",
                        cfg.bg_mode == BackgroundMode::Replace,
                        cx.listener(|this, _, _, cx| {
                            this.set_bg_mode(BackgroundMode::Replace);
                            cx.notify();
                        }),
                    )),
            );

            match cfg.bg_mode {
                BackgroundMode::Blur => {
                    body = body.child(studio_slider(
                        "sl-bokeh",
                        "DSLR Aperture Blur",
                        format!("{:.0}%", cfg.bg_blur_strength * 100.0),
                        cfg.bg_blur_strength,
                        0.05,
                        1.0,
                        false,
                        |v| {
                            Box::new(cx.listener(move |this, _, _, cx| {
                                this.config.bg_blur_strength = v;
                                this.mark_changed();
                                cx.notify();
                            }))
                        },
                    ));
                }
                BackgroundMode::Remove => {
                    body = body.child(
                        segmented_track()
                            .child(segmented_item(
                                "rem-dark",
                                "Dark",
                                cfg.bg_removal_style == BackgroundRemovalStyle::StudioDark,
                                cx.listener(|this, _, _, cx| {
                                    this.config.bg_removal_style = BackgroundRemovalStyle::StudioDark;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(segmented_item(
                                "rem-black",
                                "Black",
                                cfg.bg_removal_style == BackgroundRemovalStyle::PureBlack,
                                cx.listener(|this, _, _, cx| {
                                    this.config.bg_removal_style = BackgroundRemovalStyle::PureBlack;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(segmented_item(
                                "rem-green",
                                "Green",
                                cfg.bg_removal_style == BackgroundRemovalStyle::ChromaGreen,
                                cx.listener(|this, _, _, cx| {
                                    this.config.bg_removal_style = BackgroundRemovalStyle::ChromaGreen;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(segmented_item(
                                "rem-light",
                                "Light",
                                cfg.bg_removal_style == BackgroundRemovalStyle::StudioLight,
                                cx.listener(|this, _, _, cx| {
                                    this.config.bg_removal_style = BackgroundRemovalStyle::StudioLight;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )),
                    );
                }
                BackgroundMode::Replace => {
                    body = body.child(
                        div()
                            .id("import-bg-media-btn")
                            .py(px(7.0))
                            .flex()
                            .justify_center()
                            .rounded_lg()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .bg(theme::accent_soft())
                            .hover(|s| s.bg(theme::accent()))
                            .border_1()
                            .border_color(theme::border_active())
                            .text_color(rgb(0xffffff))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.import_bg_media();
                                cx.notify();
                            }))
                            .child("+ Import Image, GIF, or Video…"),
                    );

                    let mut media_list = div().flex().flex_col().gap(px(3.0));
                    for (idx, name, badge, path, is_active) in bg_assets {
                        media_list = media_list.child(
                            div()
                                .id(("bg-media-item", idx))
                                .flex()
                                .items_center()
                                .justify_between()
                                .px_2p5()
                                .py(px(6.0))
                                .rounded_md()
                                .text_xs()
                                .cursor_pointer()
                                .bg(if is_active {
                                    theme::accent_soft()
                                } else {
                                    rgb(0x10131b)
                                })
                                .hover(|s| s.bg(theme::bg_pill_hover()))
                                .text_color(if is_active {
                                    rgb(0xffffff)
                                } else {
                                    theme::text_secondary()
                                })
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.select_bg_media(&path);
                                    cx.notify();
                                }))
                                .child(name)
                                .child(
                                    div()
                                        .px_1p5()
                                        .py(px(1.0))
                                        .rounded_sm()
                                        .bg(rgb(0x1b1f2c))
                                        .text_color(theme::text_muted())
                                        .child(badge),
                                ),
                        );
                    }
                    body = body.child(media_list).child(studio_slider(
                        "sl-rep-blur",
                        "Background Softness",
                        format!("{:.0}%", cfg.bg_blur_strength * 100.0),
                        cfg.bg_blur_strength,
                        0.0,
                        1.0,
                        false,
                        |v| {
                            Box::new(cx.listener(move |this, _, _, cx| {
                                this.config.bg_blur_strength = v;
                                this.mark_changed();
                                cx.notify();
                            }))
                        },
                    ));
                }
                BackgroundMode::Off => {}
            }

            if bg_on {
                body = body
                    .child(studio_slider(
                        "sl-edge",
                        "Hair Edge Refine",
                        format!("{:.0}%", cfg.bg_edge_refine * 100.0),
                        cfg.bg_edge_refine,
                        0.0,
                        1.0,
                        false,
                        |v| {
                            Box::new(cx.listener(move |this, _, _, cx| {
                                this.config.bg_edge_refine = v;
                                this.mark_changed();
                                cx.notify();
                            }))
                        },
                    ))
                    .child(studio_slider(
                        "sl-wrap",
                        "Ambient Light Wrap",
                        format!("{:.0}%", cfg.bg_light_wrap * 100.0),
                        cfg.bg_light_wrap,
                        0.0,
                        1.0,
                        false,
                        |v| {
                            Box::new(cx.listener(move |this, _, _, cx| {
                                this.config.bg_light_wrap = v;
                                this.mark_changed();
                                cx.notify();
                            }))
                        },
                    ));
            }
            bg_card = bg_card.child(body);
        }

        // ================= 2. 4K UPSCALING ACCORDION =================
        let up_open = self.open_section == OpenSection::Upscaling;
        let up_on = cfg.upscale_resolution != UpscaleResolution::Native;
        let metalfx_on = self.gpu.as_ref().is_some_and(|g| g.metalfx_active());
        let mut upscale_card = feature_card(up_open, up_on).child(feature_header(
            "hdr-upscale",
            "4K Cinema Upscaling",
            if up_on && metalfx_on {
                format!(
                    "{} · MetalFX",
                    cfg.upscale_resolution.label()
                )
            } else {
                format!(
                    "{} · Sharp {:.0}%",
                    cfg.upscale_resolution.label(),
                    cfg.upscale_sharpness * 100.0
                )
            },
            up_open,
            up_on,
            cx.listener(|this, _, _, cx| {
                this.toggle_section(OpenSection::Upscaling);
                cx.notify();
            }),
            toggle_switch(
                "sw-4k",
                up_on,
                cx.listener(|this, _, _, cx| {
                    this.config.upscale_resolution =
                        if this.config.upscale_resolution == UpscaleResolution::Native {
                            UpscaleResolution::Uhd4K
                        } else {
                            UpscaleResolution::Native
                        };
                    this.mark_changed();
                    cx.notify();
                }),
            ),
        ));

        if up_open {
            let body = feature_body()
                .child(
                    segmented_track()
                        .child(segmented_item(
                            "res-native",
                            "Native",
                            cfg.upscale_resolution == UpscaleResolution::Native,
                            cx.listener(|this, _, _, cx| {
                                this.config.upscale_resolution = UpscaleResolution::Native;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "res-2k",
                            "2K QHD",
                            cfg.upscale_resolution == UpscaleResolution::Qhd2K,
                            cx.listener(|this, _, _, cx| {
                                this.config.upscale_resolution = UpscaleResolution::Qhd2K;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "res-4k",
                            "4K UHD",
                            cfg.upscale_resolution == UpscaleResolution::Uhd4K,
                            cx.listener(|this, _, _, cx| {
                                this.config.upscale_resolution = UpscaleResolution::Uhd4K;
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                )
                .child(studio_slider(
                    "sl-sharp",
                    "Lens Crispness",
                    format!("{:.0}%", cfg.upscale_sharpness * 100.0),
                    cfg.upscale_sharpness,
                    0.0,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.upscale_sharpness = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-denoise",
                    "Sensor Denoise",
                    format!("{:.0}%", cfg.denoise_strength * 100.0),
                    cfg.denoise_strength,
                    0.0,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.denoise_strength = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-grain",
                    "Optical Micro-Texture",
                    format!("{:.0}%", cfg.micro_grain * 100.0),
                    cfg.micro_grain,
                    0.0,
                    0.5,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.micro_grain = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-vig",
                    "35mm Lens Vignette",
                    format!("{:.0}%", cfg.lens_vignette * 100.0),
                    cfg.lens_vignette,
                    0.0,
                    0.8,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.lens_vignette = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .pt_1()
                        .text_xs()
                        .child(
                            div()
                                .text_color(theme::text_secondary())
                                .child("Skin-Safe Sharpening"),
                        )
                        .child(toggle_switch(
                            "sw-skin",
                            cfg.skin_protection > 0.1,
                            cx.listener(|this, _, _, cx| {
                                this.config.skin_protection = if this.config.skin_protection > 0.1 {
                                    0.0
                                } else {
                                    0.85
                                };
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                );
            upscale_card = upscale_card.child(body);
        }

        // ================= 3. FRAME GENERATION ACCORDION =================
        let fg_open = self.open_section == OpenSection::FrameGen;
        let mut fg_card = feature_card(fg_open, cfg.frame_gen_enabled).child(feature_header(
            "hdr-fg",
            "60 FPS Frame Gen",
            if cfg.frame_gen_enabled {
                format!(
                    "{:.0} → {:.0} FPS · +{:.0}ms",
                    self.metrics.source_fps,
                    self.metrics.output_fps,
                    self.metrics.frame_gen_latency_ms
                )
            } else {
                "Native camera frame rate".to_string()
            },
            fg_open,
            cfg.frame_gen_enabled,
            cx.listener(|this, _, _, cx| {
                this.toggle_section(OpenSection::FrameGen);
                cx.notify();
            }),
            toggle_switch(
                "sw-fg",
                cfg.frame_gen_enabled,
                cx.listener(|this, _, _, cx| {
                    this.config.frame_gen_enabled = !this.config.frame_gen_enabled;
                    this.mark_changed();
                    cx.notify();
                }),
            ),
        ));

        if fg_open {
            let vt_ml = self.worker.vt_ml_supported();
            let mut body = feature_body().child(
                div()
                    .text_xs()
                    .text_color(theme::text_muted())
                    .child(if vt_ml {
                        "Apple VideoToolbox ML synthesizes crisp 60 FPS motion frames on Apple Silicon."
                    } else {
                        "Optical-flow motion synthesis doubles 30 FPS webcams to smooth 60 FPS."
                    }),
            );
            if !vt_ml {
                body = body.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme::text_secondary())
                                .child("Anti-Ghosting Protection"),
                        )
                        .child(
                            segmented_track()
                                .child(segmented_item(
                                    "fg-rel",
                                    "Relaxed",
                                    (cfg.motion_sensitivity - 0.7).abs() < 0.15,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.motion_sensitivity = 0.7;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))
                                .child(segmented_item(
                                    "fg-bal",
                                    "Balanced",
                                    (cfg.motion_sensitivity - 1.0).abs() < 0.15,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.motion_sensitivity = 1.0;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))
                                .child(segmented_item(
                                    "fg-str",
                                    "Strict",
                                    (cfg.motion_sensitivity - 1.4).abs() < 0.15,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.motion_sensitivity = 1.4;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                )),
                        ),
                );
            }
            fg_card = fg_card.child(body);
        }

        // ================= 4. COLOR & CAMERA ACCORDION =================
        let color_open = self.open_section == OpenSection::ColorCamera;
        let mut color_card =
            feature_card(color_open, cfg.color_grading_enabled).child(feature_header(
                "hdr-color",
                "Color & Camera",
                if cfg.color_grading_enabled {
                    format!("{} · {:+.1} EV", cfg.color_preset.label(), cfg.exposure_ev)
                } else {
                    "Bypassed".to_string()
                },
                color_open,
                cfg.color_grading_enabled,
                cx.listener(|this, _, _, cx| {
                    this.toggle_section(OpenSection::ColorCamera);
                    cx.notify();
                }),
                toggle_switch(
                    "sw-color",
                    cfg.color_grading_enabled,
                    cx.listener(|this, _, _, cx| {
                        this.config.color_grading_enabled = !this.config.color_grading_enabled;
                        this.mark_changed();
                        cx.notify();
                    }),
                ),
            ));

        if color_open {
            let body = feature_body()
                .child(
                    segmented_track()
                        .child(segmented_item(
                            "cp-nat",
                            "Natural",
                            cfg.color_preset == ColorPreset::Natural,
                            cx.listener(|this, _, _, cx| {
                                this.config.color_preset = ColorPreset::Natural;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "cp-warm",
                            "Warm",
                            cfg.color_preset == ColorPreset::StudioWarm,
                            cx.listener(|this, _, _, cx| {
                                this.config.color_preset = ColorPreset::StudioWarm;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "cp-cin",
                            "Cinema",
                            cfg.color_preset == ColorPreset::CinemaTeal,
                            cx.listener(|this, _, _, cx| {
                                this.config.color_preset = ColorPreset::CinemaTeal;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "cp-crisp",
                            "Crisp",
                            cfg.color_preset == ColorPreset::CrispClean,
                            cx.listener(|this, _, _, cx| {
                                this.config.color_preset = ColorPreset::CrispClean;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "cp-noir",
                            "Noir",
                            cfg.color_preset == ColorPreset::MoodyNoir,
                            cx.listener(|this, _, _, cx| {
                                this.config.color_preset = ColorPreset::MoodyNoir;
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                )
                .child(studio_slider(
                    "sl-ev",
                    "Exposure",
                    format!("{:+.2} EV", cfg.exposure_ev),
                    cfg.exposure_ev,
                    -1.5,
                    1.5,
                    true,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.exposure_ev = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-con",
                    "Contrast",
                    format!("{:+.0}%", cfg.contrast * 100.0),
                    cfg.contrast,
                    -0.5,
                    0.5,
                    true,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.contrast = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-hi",
                    "Highlights",
                    format!("{:+.0}%", cfg.highlights * 100.0),
                    cfg.highlights,
                    -0.8,
                    0.8,
                    true,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.highlights = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-sh",
                    "Shadows",
                    format!("{:+.0}%", cfg.shadows * 100.0),
                    cfg.shadows,
                    -0.8,
                    0.8,
                    true,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.shadows = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-temp",
                    "Temperature",
                    format!("{:+.0}", cfg.temperature * 100.0),
                    cfg.temperature,
                    -1.0,
                    1.0,
                    true,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.temperature = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-tint",
                    "Tint",
                    format!("{:+.0}", cfg.tint * 100.0),
                    cfg.tint,
                    -1.0,
                    1.0,
                    true,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.tint = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-vib",
                    "Vibrance",
                    format!("{:+.0}%", cfg.vibrance * 100.0),
                    cfg.vibrance,
                    -0.8,
                    0.8,
                    true,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.vibrance = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-clar",
                    "Lens Clarity",
                    format!("{:.0}%", cfg.clarity * 100.0),
                    cfg.clarity,
                    0.0,
                    0.8,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.clarity = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .pt_1()
                        .text_xs()
                        .child(
                            div()
                                .id("cycle-lut-btn")
                                .flex_1()
                                .px_2p5()
                                .py(px(6.0))
                                .rounded_md()
                                .bg(if self.active_lut_idx.is_some() {
                                    theme::accent_soft()
                                } else {
                                    theme::bg_pill()
                                })
                                .hover(|s| s.bg(theme::bg_pill_hover()))
                                .text_color(theme::text_primary())
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.cycle_lut();
                                    cx.notify();
                                }))
                                .child(format!("3D LUT: {}", lut_label)),
                        )
                        .child(
                            div()
                                .id("import-lut-btn")
                                .px_2p5()
                                .py(px(6.0))
                                .rounded_md()
                                .bg(theme::bg_pill())
                                .hover(|s| s.bg(theme::bg_pill_hover()))
                                .text_color(theme::text_primary())
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.import_custom_lut();
                                    cx.notify();
                                }))
                                .child("+ .cube"),
                        )
                        .child(
                            div()
                                .id("reset-color-btn")
                                .px_3()
                                .py(px(6.0))
                                .rounded_md()
                                .bg(theme::bg_pill())
                                .hover(|s| s.bg(theme::bg_pill_hover()))
                                .text_color(theme::text_secondary())
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.reset_color_grade();
                                    cx.notify();
                                }))
                                .child("Reset"),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .text_xs()
                        .child(
                            div()
                                .id("toggle-hw-ae")
                                .flex_1()
                                .py(px(5.0))
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if cfg.lock_hw_exposure {
                                    theme::accent_soft()
                                } else {
                                    rgb(0x10131b)
                                })
                                .text_color(if cfg.lock_hw_exposure {
                                    rgb(0xffffff)
                                } else {
                                    theme::text_muted()
                                })
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.lock_hw_exposure = !this.config.lock_hw_exposure;
                                    this.mark_changed();
                                    cx.notify();
                                }))
                                .child(if cfg.lock_hw_exposure {
                                    "AE Locked"
                                } else {
                                    "Auto Exposure"
                                }),
                        )
                        .child(
                            div()
                                .id("toggle-hw-wb")
                                .flex_1()
                                .py(px(5.0))
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if cfg.lock_hw_white_balance {
                                    theme::accent_soft()
                                } else {
                                    rgb(0x10131b)
                                })
                                .text_color(if cfg.lock_hw_white_balance {
                                    rgb(0xffffff)
                                } else {
                                    theme::text_muted()
                                })
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.lock_hw_white_balance =
                                        !this.config.lock_hw_white_balance;
                                    this.mark_changed();
                                    cx.notify();
                                }))
                                .child(if cfg.lock_hw_white_balance {
                                    "WB Locked"
                                } else {
                                    "Auto WB"
                                }),
                        ),
                );
            color_card = color_card.child(body);
        }

        // ================= 5. EYE CONTACT ACCORDION =================
        let eye_open = self.open_section == OpenSection::EyeContact;
        let mut eye_card = feature_card(eye_open, cfg.eye_contact_enabled).child(feature_header(
            "hdr-eye",
            "Eye Contact",
            if cfg.eye_contact_enabled {
                if let Some((gp, gy)) = self.telemetry.gaze3d_deg {
                    format!("Gaze360 3D · P {:+.0}° Y {:+.0}°", gp, gy)
                } else {
                    format!("Gaze360 3D · {:.0}%", cfg.eye_contact_strength * 100.0)
                }
            } else {
                "Off".to_string()
            },
            eye_open,
            cfg.eye_contact_enabled,
            cx.listener(|this, _, _, cx| {
                this.toggle_section(OpenSection::EyeContact);
                cx.notify();
            }),
            toggle_switch(
                "sw-eye",
                cfg.eye_contact_enabled,
                cx.listener(|this, _, _, cx| {
                    this.config.eye_contact_enabled = !this.config.eye_contact_enabled;
                    this.mark_changed();
                    cx.notify();
                }),
            ),
        ));

        if eye_open {
            let body = feature_body()
                .child(studio_slider(
                    "sl-eye-str",
                    "Correction Strength",
                    format!("{:.0}%", cfg.eye_contact_strength * 100.0),
                    cfg.eye_contact_strength,
                    0.3,
                    1.5,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.eye_contact_strength = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-eye-lift",
                    "Vertical Lens Lift",
                    format!("{:+.0}%", cfg.eye_vertical_lift * 100.0),
                    cfg.eye_vertical_lift,
                    -0.10,
                    0.34,
                    true,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.eye_vertical_lift = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-eye-bias",
                    "Horizontal Target",
                    format!("{:+.0}%", cfg.eye_horizontal_bias * 100.0),
                    cfg.eye_horizontal_bias,
                    -0.25,
                    0.25,
                    true,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.eye_horizontal_bias = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .pt_1()
                        .text_xs()
                        .child(
                            div()
                                .id("calibrate-cam")
                                .flex_1()
                                .py(px(6.0))
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if self.calibrated {
                                    rgb(0x1b3d2b)
                                } else {
                                    theme::bg_pill()
                                })
                                .hover(|s| s.bg(theme::bg_pill_hover()))
                                .text_color(if self.calibrated {
                                    theme::success()
                                } else {
                                    theme::text_primary()
                                })
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.calibrate_camera_gaze();
                                    cx.notify();
                                }))
                                .child(if self.calibrated {
                                    "✓ Lens Calibrated"
                                } else {
                                    "Calibrate: Look at Lens"
                                }),
                        )
                        .child(
                            div()
                                .id("eye-hud-toggle")
                                .px_2p5()
                                .py(px(6.0))
                                .rounded_md()
                                .bg(if cfg.show_tracking_hud {
                                    theme::accent()
                                } else {
                                    theme::bg_pill()
                                })
                                .hover(|s| s.bg(theme::bg_pill_hover()))
                                .text_color(if cfg.show_tracking_hud {
                                    rgb(0xffffff)
                                } else {
                                    theme::text_secondary()
                                })
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.show_tracking_hud = !this.config.show_tracking_hud;
                                    this.mark_changed();
                                    cx.notify();
                                }))
                                .child("HUD"),
                        )
                        .child(
                            div()
                                .id("reset-cal")
                                .px_3()
                                .py(px(6.0))
                                .rounded_md()
                                .bg(theme::bg_pill())
                                .hover(|s| s.bg(theme::bg_pill_hover()))
                                .text_color(theme::text_secondary())
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.reset_calibration();
                                    cx.notify();
                                }))
                                .child("Reset"),
                        ),
                );
            eye_card = eye_card.child(body);
        }

        // ================= 6. FACE TRACKING ACCORDION =================
        let face_open = self.open_section == OpenSection::FaceTracking;
        let framing_label = match cfg.framing_preset {
            FramingPreset::Tight => "Tight",
            FramingPreset::Studio => "Studio",
            FramingPreset::Wide => "Wide",
        };
        let mut face_card =
            feature_card(face_open, cfg.face_tracking_enabled).child(feature_header(
                "hdr-face",
                "Face Tracking",
                if cfg.face_tracking_enabled {
                    format!("{} · {:.2}×", framing_label, self.telemetry.gimbal_zoom)
                } else {
                    "Static frame".to_string()
                },
                face_open,
                cfg.face_tracking_enabled,
                cx.listener(|this, _, _, cx| {
                    this.toggle_section(OpenSection::FaceTracking);
                    cx.notify();
                }),
                toggle_switch(
                    "sw-face",
                    cfg.face_tracking_enabled,
                    cx.listener(|this, _, _, cx| {
                        this.config.face_tracking_enabled = !this.config.face_tracking_enabled;
                        this.mark_changed();
                        cx.notify();
                    }),
                ),
            ));

        if face_open {
            let body = feature_body()
                .child(
                    segmented_track()
                        .child(segmented_item(
                            "fr-tight",
                            "Tight",
                            cfg.framing_preset == FramingPreset::Tight,
                            cx.listener(|this, _, _, cx| {
                                this.config.framing_preset = FramingPreset::Tight;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "fr-studio",
                            "Studio",
                            cfg.framing_preset == FramingPreset::Studio,
                            cx.listener(|this, _, _, cx| {
                                this.config.framing_preset = FramingPreset::Studio;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "fr-wide",
                            "Wide",
                            cfg.framing_preset == FramingPreset::Wide,
                            cx.listener(|this, _, _, cx| {
                                this.config.framing_preset = FramingPreset::Wide;
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                )
                .child(
                    segmented_track()
                        .child(segmented_item(
                            "sp-snap",
                            "Snappy",
                            (cfg.auto_frame_smoothing - 0.42).abs() < 0.12,
                            cx.listener(|this, _, _, cx| {
                                this.config.auto_frame_smoothing = 0.42;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "sp-bal",
                            "Balanced",
                            (cfg.auto_frame_smoothing - 0.72).abs() < 0.12,
                            cx.listener(|this, _, _, cx| {
                                this.config.auto_frame_smoothing = 0.72;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "sp-smooth",
                            "Cinematic",
                            (cfg.auto_frame_smoothing - 0.88).abs() < 0.12,
                            cx.listener(|this, _, _, cx| {
                                this.config.auto_frame_smoothing = 0.88;
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .pt_1()
                        .text_xs()
                        .child(
                            div()
                                .text_color(theme::text_secondary())
                                .child("Auto-Level Horizon"),
                        )
                        .child(toggle_switch(
                            "sw-horizon",
                            cfg.auto_level_horizon,
                            cx.listener(|this, _, _, cx| {
                                this.config.auto_level_horizon = !this.config.auto_level_horizon;
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                );
            face_card = face_card.child(body);
        }

        // ================= UNIFIED STUDIO WINDOW =================
        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(theme::bg_window())
            .text_color(theme::text_primary())
            // Unified Frameless macOS Titlebar (52px tall, native traffic lights on left)
            .child(
                div()
                    .h(px(52.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .pl(px(84.0)) // clear space for native macOS traffic light buttons
                    .pr_4()
                    .bg(theme::bg_chrome())
                    .border_b_1()
                    .border_color(theme::border_subtle())
                    .window_control_area(WindowControlArea::Drag)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2p5()
                            .child(
                                div()
                                    .w(px(8.0))
                                    .h(px(8.0))
                                    .rounded_full()
                                    .bg(theme::accent()),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme::text_primary())
                                    .child("Presence"),
                            )
                            .child(
                                div()
                                    .px_2()
                                    .py(px(2.0))
                                    .rounded_md()
                                    .bg(theme::bg_pill())
                                    .border_1()
                                    .border_color(theme::border_subtle())
                                    .text_xs()
                                    .text_color(theme::text_secondary())
                                    .child(format!(
                                        "{}×{} → {}",
                                        self.metrics.src_width,
                                        self.metrics.src_height,
                                        cfg.upscale_resolution.label()
                                    )),
                            ),
                    )
                    // Right Header Controls: Clean Broadcast Feed + Quiet Mode + Live Telemetry Capsule
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(dock_pill(
                                "hdr-clean-feed",
                                "Clean Feed",
                                false,
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.open_broadcast_window(cx);
                                    cx.notify();
                                }),
                            ))
                            .child(dock_pill(
                                "hdr-quiet-mode",
                                "Quiet Mode",
                                false,
                                false,
                                cx.listener(|_this, _, _, _cx| {
                                    MacMenuBar::hide_to_quiet_mode();
                                }),
                            ))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_2p5()
                                    .px_3()
                                    .py(px(5.0))
                                    .rounded_full()
                                    .bg(theme::bg_card())
                                    .border_1()
                                    .border_color(theme::border_subtle())
                                    .text_xs()
                                    .child(
                                        div()
                                            .w(px(6.0))
                                            .h(px(6.0))
                                            .rounded_full()
                                            .bg(if budget_ok {
                                                theme::success()
                                            } else {
                                                theme::amber()
                                            }),
                                    )
                                    .child(
                                        div()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme::text_primary())
                                            .child(format!(
                                                "{:.0}→{:.0} FPS · {:.0} ms",
                                                self.metrics.source_fps,
                                                self.metrics.output_fps,
                                                self.metrics.total_ms
                                            )),
                                    )
                                    .child(
                                        div()
                                            .text_color(theme::text_muted())
                                            .child(format!(
                                                "GPU {:.1}ms · AI {:.1}ms",
                                                self.metrics.gpu_render_ms,
                                                self.telemetry.ai_wall_ms
                                            )),
                                    ),
                            ),
                    ),
            )
            // Main Split: Full-Bleed Hero Viewfinder + Flush Studio Inspector Sidebar
            .child(
                div()
                    .flex()
                    .flex_1()
                    .overflow_hidden()
                    // Hero Video Stage
                    .child(
                        div()
                            .flex()
                            .flex_1()
                            .p_4()
                            .overflow_hidden()
                            .child(
                                div()
                                    .size_full()
                                    .rounded_2xl()
                                    .bg(rgb(0x050608))
                                    .border_1()
                                    .border_color(theme::border_subtle())
                                    .overflow_hidden()
                                    .child(viewfinder),
                            ),
                    )
                    // Flush Right Studio Inspector Sidebar
                    .child(
                        div()
                            .w(px(344.0))
                            .h_full()
                            .flex()
                            .flex_col()
                            .bg(theme::bg_chrome())
                            .border_l_1()
                            .border_color(theme::border_subtle())
                            .child(
                                div()
                                    .id("inspector-scroll")
                                    .flex()
                                    .flex_1()
                                    .flex_col()
                                    .p_3p5()
                                    .gap_2()
                                    .overflow_y_scroll()
                                    .child(section_label("PROFILE"))
                                    .child(profiles_card)
                                    .child(div().pt_1p5().child(section_label("STUDIO CONTROLS")))
                                    .child(bg_card)
                                    .child(upscale_card)
                                    .child(fg_card)
                                    .child(color_card)
                                    .child(self.render_lighting_card(cx))
                                    .child(self.render_grooming_card(cx))
                                    .child(self.render_style_filters_card(cx))
                                    .child(self.render_vtuber_card(cx))
                                    .child(eye_card)
                                    .child(face_card)
                                    .child(self.render_overlays_pip_card(cx)),
                            )
                            // Pinned Minimal Hardware Status Footer
                            .child(
                                div()
                                    .px_4()
                                    .py_2p5()
                                    .border_t_1()
                                    .border_color(theme::border_subtle())
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .text_xs()
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap_1p5()
                                            .child(
                                                div()
                                                    .w(px(6.0))
                                                    .h(px(6.0))
                                                    .rounded_full()
                                                    .bg(if self.last_face.face_detected {
                                                        theme::success()
                                                    } else {
                                                        theme::text_muted()
                                                    }),
                                            )
                                            .child(
                                                div()
                                                    .text_color(theme::text_secondary())
                                                    .child(gpu_name),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_color(theme::text_muted())
                                            .child({
                                                let mut tags = Vec::new();
                                                if metalfx_on {
                                                    tags.push("MetalFX");
                                                }
                                                if self.worker.vt_ml_supported() {
                                                    tags.push("VT ML");
                                                }
                                                let ai = self.worker.neural_backend();
                                                if tags.is_empty() {
                                                    ai
                                                } else if ai.is_empty() {
                                                    tags.join(" · ")
                                                } else {
                                                    format!("{} · {}", tags.join(" · "), ai)
                                                }
                                            }),
                                    ),
                            ),
                    ),
            )
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .init();

    Application::new().run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1320.0), px(820.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("Presence".into()),
                    appears_transparent: true,
                    traffic_light_position: Some(point(px(16.0), px(18.0))),
                }),
                ..Default::default()
            },
            |_, cx| cx.new(PresenceApp::new),
        )
        .expect("failed to open Presence window");
    });
}
