mod media;

use gpui::*;
use image::{Frame, RgbaImage};
use media::BackgroundMediaManager;
use presence_ai::{BoundingBox, FaceTrackingResult, Point2D, ProcessTelemetry, StudioProcessor};
use presence_capture::{
    pick_background_media_file, CameraDevice, CameraPermission, MacCaptureSession, RawFaceData,
};
use presence_gpu::{lut::CubeLut3D, MetalStudioEngine, MetalStudioParams};
use presence_pipeline::{
    BackgroundMode, BackgroundRemovalStyle, ColorPreset, EyeContactEngine, FramingPreset,
    LatencyMetrics, ProfileStore, StudioConfig, UpscaleResolution,
};
use smallvec::smallvec;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tracing::warn;

const PREVIEW_W: u32 = 1280;
const PREVIEW_H: u32 = 720;

struct PresenceApp {
    profiles: ProfileStore,
    config: StudioConfig,
    metrics: LatencyMetrics,
    telemetry: ProcessTelemetry,
    devices: Vec<CameraDevice>,
    active_device_idx: usize,
    capture: MacCaptureSession,
    processor: StudioProcessor,
    gpu: Option<MetalStudioEngine>,
    bg_media: BackgroundMediaManager,
    current_image: Option<Arc<RenderImage>>,
    last_face: FaceTrackingResult,
    last_source_arrival: Option<Instant>,
    last_output_instant: Option<Instant>,
    last_tick_instant: Instant,
    source_period_s: f32,
    src_w: u32,
    src_h: u32,
    needs_rerender: bool,
    calibrated: bool,
    available_luts: Vec<PathBuf>,
    active_lut_idx: Option<usize>,
    last_nonzero_bg_mode: BackgroundMode,

    // Collapsible feature dropdown states
    profiles_open: bool,
    background_open: bool,
    upscaling_open: bool,
    frame_gen_open: bool,
    color_camera_open: bool,
    eye_contact_open: bool,
    face_tracking_open: bool,
    camera_output_open: bool,

    status_toast: Option<(String, Instant)>,
}

impl PresenceApp {
    fn new(cx: &mut Context<Self>) -> Self {
        let devices = MacCaptureSession::list_devices();
        let mut capture = MacCaptureSession::new();
        let first_id = devices.first().map(|d| d.id.as_str());
        capture.start(first_id);

        let processor = StudioProcessor::new();
        let mut gpu = match MetalStudioEngine::new() {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("Metal GPU engine unavailable ({e})");
                None
            }
        };

        let profiles = ProfileStore::load();
        let mut config = profiles.active_profile().config.clone();
        if !processor.has_neural_model() {
            config.eye_contact_engine = EyeContactEngine::RigidIris;
        }
        let neural_backend = processor.neural_backend.clone();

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
        // Preload saved replacement background (or first curated background if Replace mode is active)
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
            capture,
            processor,
            gpu,
            bg_media,
            current_image: None,
            last_face: FaceTrackingResult::default(),
            last_source_arrival: None,
            last_output_instant: None,
            last_tick_instant: Instant::now(),
            source_period_s: 1.0 / 30.0,
            src_w: 1280,
            src_h: 720,
            needs_rerender: false,
            calibrated: false,
            available_luts,
            active_lut_idx,
            last_nonzero_bg_mode,
            profiles_open: false,
            background_open: true,
            upscaling_open: false,
            frame_gen_open: false,
            color_camera_open: false,
            eye_contact_open: false,
            face_tracking_open: false,
            camera_output_open: false,
            status_toast: None,
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.status_toast = Some((msg.into(), Instant::now()));
    }

    fn mark_changed(&mut self) {
        self.needs_rerender = true;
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
            // Ensure an active background asset is loaded immediately
            if self.bg_media.active_path.is_none()
                && let Some(first) = self.bg_media.assets.first().map(|a| a.path.clone())
            {
                self.select_bg_media(&first);
            }
            // Default to crisp replacement (0% blur) when switching from Blur -> Replace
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
            if !self.processor.has_neural_model() {
                self.config.eye_contact_engine = EyeContactEngine::RigidIris;
            }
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
            self.needs_rerender = true;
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
        self.capture.start(Some(&id));
    }

    fn calibrate_camera_gaze(&mut self) {
        if let Some([ox, oy]) = self.processor.current_eye_offset_norm() {
            self.config.eye_horizontal_bias = ox.clamp(-0.30, 0.30);
            self.config.eye_vertical_lift = (-oy).clamp(-0.20, 0.32);
            self.calibrated = true;
            self.needs_rerender = true;
            self.set_toast("Calibrated to camera lens");
        }
    }

    fn reset_calibration(&mut self) {
        self.config.eye_horizontal_bias = 0.0;
        self.config.eye_vertical_lift = 0.14;
        self.calibrated = false;
        self.needs_rerender = true;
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
            Ok(()) => self.set_toast(format!("Saved {}x{} PNG → Pictures/Presence", w, h)),
            Err(e) => self.set_toast(format!("Save failed: {}", e)),
        }
    }

    fn poll_and_render(&mut self, window: &mut Window) {
        let now = Instant::now();
        let tick_dt = now
            .duration_since(self.last_tick_instant)
            .as_secs_f32()
            .clamp(1.0 / 120.0, 0.15);
        self.last_tick_instant = now;

        if let Some((_, ts)) = &self.status_toast
            && ts.elapsed() > Duration::from_secs(3)
        {
            self.status_toast = None;
        }

        // Sync AVFoundation hardware locks & Apple Neural Engine person segmentation state
        self.capture
            .sync_hardware_controls(self.config.lock_hw_exposure, self.config.lock_hw_white_balance);
        self.capture.sync_segmentation(
            self.config.bg_mode != BackgroundMode::Off,
            self.config.bg_ultra_quality,
        );

        // Advance animated GIF or looping hardware-decoded MP4/MOV video background
        let mut bg_media_updated = false;
        if self.config.bg_mode == BackgroundMode::Replace
            && let Some((mw, mh, bgra)) = self.bg_media.poll_next_frame()
            && let Some(gpu) = &mut self.gpu
        {
            gpu.upload_background_media(bgra, mw, mh);
            bg_media_updated = true;
        }

        // Poll new real camera frame + ANE person segmentation matte
        let mut got_new_camera_frame = false;
        if let Some(captured) = self.capture.poll_frame() {
            got_new_camera_frame = true;
            self.src_w = captured.frame.width;
            self.src_h = captured.frame.height;
            self.metrics.src_width = self.src_w;
            self.metrics.src_height = self.src_h;
            self.metrics.source_fps = captured.source_fps;
            self.metrics.capture_ms = captured.capture_ms;
            self.metrics.vision_ms = captured.face.ai_ms;
            self.metrics.seg_ms = captured.face.seg_ms;
            self.source_period_s = (1.0 / captured.source_fps.max(10.0)).clamp(0.015, 0.10);
            self.last_source_arrival = Some(now);

            let face = convert_face(&captured.face);
            self.last_face = face.clone();

            let (eye_bgra, eye_telemetry) =
                self.processor
                    .process_eye_contact_stage(&captured.frame, &face, &self.config);
            self.metrics.gaze_ms = eye_telemetry.gaze_ms;
            self.telemetry = eye_telemetry;

            if let Some(gpu) = &mut self.gpu {
                if let Some(mask) = &captured.mask {
                    gpu.push_person_mask(&mask.data, mask.width, mask.height);
                }
                let need_flow = self.config.frame_gen_enabled
                    || self.config.denoise_strength > 0.01
                    || self.config.bg_mode != BackgroundMode::Off;
                let flow_ms = gpu.push_source_frame(
                    &eye_bgra,
                    &captured.frame.data,
                    self.src_w,
                    self.src_h,
                    need_flow,
                );
                self.metrics.flow_ms = flow_ms;
            }
        }

        let has_gpu_frame = self.gpu.as_ref().is_some_and(|g| g.has_frame());
        let should_render = has_gpu_frame
            && (got_new_camera_frame
                || bg_media_updated
                || self.config.frame_gen_enabled
                || self.needs_rerender);

        if !should_render {
            return;
        }
        self.needs_rerender = false;

        let gimbal = self
            .processor
            .update_gimbal(&self.last_face, &self.config, tick_dt);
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

        let face_cx = if self.last_face.face_detected {
            self.last_face.face_bounds.x + self.last_face.face_bounds.width * 0.5
        } else {
            0.5
        };
        let face_cy = if self.last_face.face_detected {
            self.last_face.face_bounds.y + self.last_face.face_bounds.height * 0.42
        } else {
            0.42
        };

        let grade_on = self.config.color_grading_enabled;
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
        };

        if let Some(gpu) = &mut self.gpu {
            let (preview_bgra, gpu_render_ms) = gpu.render_preview(gpu_params);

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
                + self.metrics.gaze_ms
                + self.metrics.flow_ms
                + gpu_render_ms
                + fg_latency_ms;

            if let Some(rgba) = RgbaImage::from_raw(PREVIEW_W, PREVIEW_H, preview_bgra) {
                let render_img = Arc::new(RenderImage::new(smallvec![Frame::new(rgba)]));
                if let Some(old) = self.current_image.replace(render_img) {
                    let _ = window.drop_image(old);
                }
            }
        }
    }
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

fn convert_face(raw: &RawFaceData) -> FaceTrackingResult {
    let left_eye_contour = raw.left_eye_pts[..raw.left_eye_count]
        .iter()
        .map(|p| Point2D { x: p.x, y: p.y })
        .collect();
    let right_eye_contour = raw.right_eye_pts[..raw.right_eye_count]
        .iter()
        .map(|p| Point2D { x: p.x, y: p.y })
        .collect();

    FaceTrackingResult {
        face_detected: raw.face_detected,
        face_bounds: BoundingBox {
            x: raw.face_x,
            y: raw.face_y,
            width: raw.face_w,
            height: raw.face_h,
        },
        left_eye_contour,
        right_eye_contour,
        left_pupil: raw.has_left_pupil.then_some(Point2D {
            x: raw.left_pupil.x,
            y: raw.left_pupil.y,
        }),
        right_pupil: raw.has_right_pupil.then_some(Point2D {
            x: raw.right_pupil.x,
            y: raw.right_pupil.y,
        }),
        yaw_deg: raw.yaw_deg,
        pitch_deg: raw.pitch_deg,
        roll_deg: raw.roll_deg,
    }
}

impl Render for PresenceApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.poll_and_render(window);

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

        let gpu_name = self
            .gpu
            .as_ref()
            .map(|g| g.device_name.clone())
            .unwrap_or_else(|| "CPU".to_string());
        let lut_label = self
            .gpu
            .as_ref()
            .and_then(|g| g.active_lut_name.clone())
            .unwrap_or_else(|| "None (Click to Load)".to_string());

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

        // ================= STAGE VIEW =================
        let stage_content = if let Some(image) = self.current_image.clone() {
            let mut stage = div()
                .relative()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .overflow_hidden()
                .child(
                    img(image)
                        .size_full()
                        .object_fit(ObjectFit::Contain)
                        .rounded_xl(),
                );

            if cfg.show_before_after {
                stage = stage
                    .child(
                        div()
                            .absolute()
                            .top_4()
                            .left_4()
                            .px_3()
                            .py_1()
                            .rounded_full()
                            .bg(rgba(0x111216cc))
                            .border_1()
                            .border_color(rgb(0x3a3e4d))
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xdbe0e8))
                            .child("ORIGINAL"),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_4()
                            .right_4()
                            .px_3()
                            .py_1()
                            .rounded_full()
                            .bg(rgba(0x5865f2dd))
                            .border_1()
                            .border_color(rgb(0x7983f5))
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .child(format!("PRESENCE • {}", cfg.upscale_resolution.label())),
                    );
            }

            if cfg.loupe_4k_mode {
                stage = stage.child(
                    div()
                        .absolute()
                        .top_4()
                        .left_1_2()
                        .px_3()
                        .py_1()
                        .rounded_full()
                        .bg(rgba(0xfaa61add))
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(0x111216))
                        .child("100% 4K PIXEL LOUPE"),
                );
            }

            stage = stage.child(
                div()
                    .absolute()
                    .bottom_4()
                    .left_4()
                    .px_2p5()
                    .py_1()
                    .rounded_md()
                    .bg(rgba(0x111216bf))
                    .text_xs()
                    .text_color(rgb(0xb5bac1))
                    .child(format!(
                        "{}×{} → {}×{} • {}",
                        self.metrics.src_width,
                        self.metrics.src_height,
                        self.metrics.out_width,
                        self.metrics.out_height,
                        if cfg.mirror_camera {
                            "Mirrored Broadcast"
                        } else {
                            "True Orientation"
                        }
                    )),
            );

            if let Some((msg, _)) = &self.status_toast {
                stage = stage.child(
                    div()
                        .absolute()
                        .bottom_4()
                        .right_4()
                        .px_3()
                        .py_1()
                        .rounded_md()
                        .bg(rgba(0x2a5438ee))
                        .text_xs()
                        .text_color(rgb(0xffffff))
                        .child(msg.clone()),
                );
            }

            stage
        } else {
            let status_msg = match self.capture.permission {
                CameraPermission::Denied => {
                    "Camera access denied. Enable camera permission for Presence in System Settings → Privacy & Security → Camera."
                }
                CameraPermission::NotDetermined => "Requesting macOS camera permission…",
                CameraPermission::Authorized => "Starting AVFoundation 1080p stream + Metal GPU…",
            };
            div()
                .size_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .px_8()
                .child(div().text_base().text_color(rgb(0xb5bac1)).child(status_msg))
        };

        // ================= 1. PROFILES CARD =================
        let mut profiles_card = card_shell(false).child(
            div()
                .flex()
                .items_center()
                .justify_between()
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
                        .child(chevron(self.profiles_open))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .child(format!(
                                    "{}{}",
                                    active_profile_name,
                                    if dirty { " •" } else { "" }
                                )),
                        ),
                )
                .child(
                    div()
                        .id("profile-save-btn")
                        .px_2()
                        .py_0p5()
                        .rounded_md()
                        .text_xs()
                        .cursor_pointer()
                        .bg(if dirty { rgb(0x3ba55c) } else { rgb(0x232632) })
                        .text_color(if dirty { rgb(0xffffff) } else { rgb(0x949ba4) })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.save_active_profile();
                            cx.notify();
                        }))
                        .child("Save"),
                ),
        );

        if self.profiles_open {
            let mut list = div().flex().flex_col().gap_1().pt_1();
            for (idx, name, is_active) in profile_names {
                list = list.child(
                    div()
                        .id(("profile-item", idx))
                        .px_2p5()
                        .py_1p5()
                        .rounded_md()
                        .text_xs()
                        .cursor_pointer()
                        .bg(if is_active { rgb(0x3c4373) } else { rgb(0x1d2029) })
                        .hover(|s| s.bg(rgb(0x2a2e3d)))
                        .text_color(if is_active { rgb(0xffffff) } else { rgb(0xdbe0e8) })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.select_profile(idx);
                            cx.notify();
                        }))
                        .child(name),
                );
            }
            let mut actions = div().flex().gap_1p5().pt_1().text_xs().child(
                div()
                    .id("profile-new-btn")
                    .flex_1()
                    .py_1()
                    .flex()
                    .justify_center()
                    .rounded_md()
                    .bg(rgb(0x232632))
                    .hover(|s| s.bg(rgb(0x2c3040)))
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.save_new_profile();
                        cx.notify();
                    }))
                    .child("+ Save as New"),
            );
            if !active_is_builtin {
                actions = actions.child(
                    div()
                        .id("profile-delete-btn")
                        .px_2p5()
                        .py_1()
                        .rounded_md()
                        .bg(rgb(0x4a2328))
                        .hover(|s| s.bg(rgb(0x632d34)))
                        .text_color(rgb(0xffb4bc))
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.delete_active_profile();
                            cx.notify();
                        }))
                        .child("Delete"),
                );
            }
            profiles_card = profiles_card.child(list).child(actions);
        }

        // ================= 2. BACKGROUND STUDIO CARD =================
        let bg_active = cfg.bg_mode != BackgroundMode::Off;
        let mut bg_card = card_shell(bg_active).child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    div()
                        .id("bg-dropdown-header")
                        .flex_1()
                        .flex()
                        .items_center()
                        .gap_2()
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.background_open = !this.background_open;
                            cx.notify();
                        }))
                        .child(chevron(self.background_open))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .child("Background"),
                        ),
                )
                .child(
                    div()
                        .id("toggle-bg-quick")
                        .px_2p5()
                        .py_0p5()
                        .rounded_full()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .cursor_pointer()
                        .bg(if bg_active {
                            rgb(0x5865f2)
                        } else {
                            rgb(0x262933)
                        })
                        .text_color(if bg_active {
                            rgb(0xffffff)
                        } else {
                            rgb(0x949ba4)
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            if this.config.bg_mode == BackgroundMode::Off {
                                let prev = this.last_nonzero_bg_mode;
                                this.set_bg_mode(prev);
                            } else {
                                this.set_bg_mode(BackgroundMode::Off);
                            }
                            cx.notify();
                        }))
                        .child(cfg.bg_mode.label()),
                ),
        );

        if self.background_open {
            bg_card = bg_card.child(
                div()
                    .flex()
                    .gap_1()
                    .text_xs()
                    .child(bg_mode_chip("Off", BackgroundMode::Off, cfg.bg_mode, cx))
                    .child(bg_mode_chip("Blur", BackgroundMode::Blur, cfg.bg_mode, cx))
                    .child(bg_mode_chip("Remove", BackgroundMode::Remove, cfg.bg_mode, cx))
                    .child(bg_mode_chip("Replace", BackgroundMode::Replace, cfg.bg_mode, cx)),
            );

            match cfg.bg_mode {
                BackgroundMode::Blur => {
                    bg_card = bg_card.child(stepper_row(
                        "bg-blur",
                        "DSLR Bokeh",
                        format!("{:.0}%", cfg.bg_blur_strength * 100.0),
                        cx.listener(|this, _, _, cx| {
                            this.config.bg_blur_strength =
                                (this.config.bg_blur_strength - 0.10).clamp(0.05, 1.0);
                            this.mark_changed();
                            cx.notify();
                        }),
                        cx.listener(|this, _, _, cx| {
                            this.config.bg_blur_strength =
                                (this.config.bg_blur_strength + 0.10).clamp(0.05, 1.0);
                            this.mark_changed();
                            cx.notify();
                        }),
                    ));
                }
                BackgroundMode::Remove => {
                    bg_card = bg_card.child(
                        div()
                            .flex()
                            .gap_1()
                            .text_xs()
                            .child(removal_chip(
                                BackgroundRemovalStyle::StudioDark,
                                cfg.bg_removal_style,
                                cx,
                            ))
                            .child(removal_chip(
                                BackgroundRemovalStyle::PureBlack,
                                cfg.bg_removal_style,
                                cx,
                            ))
                            .child(removal_chip(
                                BackgroundRemovalStyle::ChromaGreen,
                                cfg.bg_removal_style,
                                cx,
                            ))
                            .child(removal_chip(
                                BackgroundRemovalStyle::StudioLight,
                                cfg.bg_removal_style,
                                cx,
                            )),
                    );
                }
                BackgroundMode::Replace => {
                    bg_card = bg_card.child(
                        div()
                            .id("import-bg-media-btn")
                            .py_1p5()
                            .flex()
                            .justify_center()
                            .rounded_md()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .bg(rgb(0x2a5438))
                            .hover(|s| s.bg(rgb(0x356946)))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.import_bg_media();
                                cx.notify();
                            }))
                            .child("+ Import Media (PNG/JPG/WebP/GIF/Video)"),
                    );

                    let mut media_list = div().flex().flex_col().gap_1();
                    for (idx, name, badge, path, is_active) in bg_assets {
                        media_list = media_list.child(
                            div()
                                .id(("bg-media-item", idx))
                                .flex()
                                .items_center()
                                .justify_between()
                                .px_2()
                                .py_1()
                                .rounded_md()
                                .text_xs()
                                .cursor_pointer()
                                .bg(if is_active { rgb(0x3c4373) } else { rgb(0x1d2029) })
                                .hover(|s| s.bg(rgb(0x2a2e3d)))
                                .text_color(if is_active { rgb(0xffffff) } else { rgb(0xdbe0e8) })
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.select_bg_media(&path);
                                    cx.notify();
                                }))
                                .child(name)
                                .child(
                                    div()
                                        .px_1p5()
                                        .py_0p5()
                                        .rounded_sm()
                                        .bg(rgb(0x13151a))
                                        .text_color(rgb(0x949ba4))
                                        .child(badge),
                                ),
                        );
                    }
                    bg_card = bg_card.child(media_list).child(stepper_row(
                        "bg-rep-blur",
                        "Depth Blur",
                        format!("{:.0}%", cfg.bg_blur_strength * 100.0),
                        cx.listener(|this, _, _, cx| {
                            this.config.bg_blur_strength =
                                (this.config.bg_blur_strength - 0.10).clamp(0.0, 1.0);
                            this.mark_changed();
                            cx.notify();
                        }),
                        cx.listener(|this, _, _, cx| {
                            this.config.bg_blur_strength =
                                (this.config.bg_blur_strength + 0.10).clamp(0.0, 1.0);
                            this.mark_changed();
                            cx.notify();
                        }),
                    ));
                }
                BackgroundMode::Off => {}
            }

            if cfg.bg_mode != BackgroundMode::Off {
                bg_card = bg_card
                    .child(stepper_row(
                        "bg-edge",
                        "Hair Edge Refine",
                        format!("{:.0}%", cfg.bg_edge_refine * 100.0),
                        cx.listener(|this, _, _, cx| {
                            this.config.bg_edge_refine =
                                (this.config.bg_edge_refine - 0.10).clamp(0.0, 1.0);
                            this.mark_changed();
                            cx.notify();
                        }),
                        cx.listener(|this, _, _, cx| {
                            this.config.bg_edge_refine =
                                (this.config.bg_edge_refine + 0.10).clamp(0.0, 1.0);
                            this.mark_changed();
                            cx.notify();
                        }),
                    ))
                    .child(stepper_row(
                        "bg-wrap",
                        "Light Wrap",
                        format!("{:.0}%", cfg.bg_light_wrap * 100.0),
                        cx.listener(|this, _, _, cx| {
                            this.config.bg_light_wrap =
                                (this.config.bg_light_wrap - 0.10).clamp(0.0, 1.0);
                            this.mark_changed();
                            cx.notify();
                        }),
                        cx.listener(|this, _, _, cx| {
                            this.config.bg_light_wrap =
                                (this.config.bg_light_wrap + 0.10).clamp(0.0, 1.0);
                            this.mark_changed();
                            cx.notify();
                        }),
                    ))
                    .child(
                        div()
                            .flex()
                            .gap_1p5()
                            .text_xs()
                            .child(
                                div()
                                    .id("bg-qual-balanced")
                                    .flex_1()
                                    .py_1()
                                    .flex()
                                    .justify_center()
                                    .rounded_md()
                                    .bg(if !cfg.bg_ultra_quality {
                                        rgb(0x3c4373)
                                    } else {
                                        rgb(0x20232d)
                                    })
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.config.bg_ultra_quality = false;
                                        cx.notify();
                                    }))
                                    .child("Matte: Fast"),
                            )
                            .child(
                                div()
                                    .id("bg-qual-ultra")
                                    .flex_1()
                                    .py_1()
                                    .flex()
                                    .justify_center()
                                    .rounded_md()
                                    .bg(if cfg.bg_ultra_quality {
                                        rgb(0x3c4373)
                                    } else {
                                        rgb(0x20232d)
                                    })
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.config.bg_ultra_quality = true;
                                        cx.notify();
                                    }))
                                    .child("Matte: Ultra Hair"),
                            ),
                    );
            }
        }

        // ================= 3. 4K UPSCALING CARD =================
        let is_upscaling = cfg.upscale_resolution != UpscaleResolution::Native;
        let mut upscale_card = card_shell(is_upscaling).child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    div()
                        .id("upscale-header")
                        .flex_1()
                        .flex()
                        .items_center()
                        .gap_2()
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.upscaling_open = !this.upscaling_open;
                            cx.notify();
                        }))
                        .child(chevron(self.upscaling_open))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .child("4K Upscaling"),
                        ),
                )
                .child(
                    div()
                        .id("toggle-4k-quick")
                        .px_2p5()
                        .py_0p5()
                        .rounded_full()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .cursor_pointer()
                        .bg(if is_upscaling {
                            rgb(0x5865f2)
                        } else {
                            rgb(0x262933)
                        })
                        .text_color(if is_upscaling {
                            rgb(0xffffff)
                        } else {
                            rgb(0x949ba4)
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.config.upscale_resolution =
                                if this.config.upscale_resolution == UpscaleResolution::Native {
                                    UpscaleResolution::Uhd4K
                                } else {
                                    UpscaleResolution::Native
                                };
                            this.mark_changed();
                            cx.notify();
                        }))
                        .child(cfg.upscale_resolution.label()),
                ),
        );

        if self.upscaling_open {
            upscale_card = upscale_card
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .text_xs()
                        .child(res_chip("Native", UpscaleResolution::Native, cfg.upscale_resolution, cx))
                        .child(res_chip("2K QHD", UpscaleResolution::Qhd2K, cfg.upscale_resolution, cx))
                        .child(res_chip("4K UHD", UpscaleResolution::Uhd4K, cfg.upscale_resolution, cx)),
                )
                .child(stepper_row(
                    "sharp",
                    "Lens Crispness",
                    format!("{:.0}%", cfg.upscale_sharpness * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.upscale_sharpness = (this.config.upscale_sharpness - 0.08).clamp(0.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.upscale_sharpness = (this.config.upscale_sharpness + 0.08).clamp(0.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(stepper_row(
                    "denoise",
                    "Sensor Denoise",
                    format!("{:.0}%", cfg.denoise_strength * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.denoise_strength = (this.config.denoise_strength - 0.10).clamp(0.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.denoise_strength = (this.config.denoise_strength + 0.10).clamp(0.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(stepper_row(
                    "grain",
                    "Optical Texture",
                    format!("{:.0}%", cfg.micro_grain * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.micro_grain = (this.config.micro_grain - 0.05).clamp(0.0, 0.6);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.micro_grain = (this.config.micro_grain + 0.05).clamp(0.0, 0.6);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(stepper_row(
                    "vignette",
                    "35mm Vignette",
                    format!("{:.0}%", cfg.lens_vignette * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.lens_vignette = (this.config.lens_vignette - 0.08).clamp(0.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.lens_vignette = (this.config.lens_vignette + 0.08).clamp(0.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .text_xs()
                        .child(
                            div()
                                .id("toggle-skin-protect")
                                .flex_1()
                                .py_1p5()
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if cfg.skin_protection > 0.1 {
                                    rgb(0x2c3040)
                                } else {
                                    rgb(0x20232d)
                                })
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.skin_protection =
                                        if this.config.skin_protection > 0.1 { 0.0 } else { 0.85 };
                                    this.mark_changed();
                                    cx.notify();
                                }))
                                .child(if cfg.skin_protection > 0.1 {
                                    "Skin Protect: ON"
                                } else {
                                    "Skin Protect: OFF"
                                }),
                        )
                        .child(
                            div()
                                .id("toggle-4k-loupe")
                                .flex_1()
                                .py_1p5()
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if cfg.loupe_4k_mode {
                                    rgb(0xfaa61a)
                                } else {
                                    rgb(0x232632)
                                })
                                .text_color(if cfg.loupe_4k_mode {
                                    rgb(0x111216)
                                } else {
                                    rgb(0xdbe0e8)
                                })
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.loupe_4k_mode = !this.config.loupe_4k_mode;
                                    this.mark_changed();
                                    cx.notify();
                                }))
                                .child("100% 4K Loupe"),
                        ),
                );
        }

        // ================= 4. FRAME GENERATION CARD =================
        let mut fg_card = card_shell(cfg.frame_gen_enabled).child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    div()
                        .id("fg-header")
                        .flex_1()
                        .flex()
                        .items_center()
                        .gap_2()
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.frame_gen_open = !this.frame_gen_open;
                            cx.notify();
                        }))
                        .child(chevron(self.frame_gen_open))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .child("60 FPS Frame Gen"),
                        ),
                )
                .child(
                    div()
                        .id("toggle-frame-gen")
                        .px_2p5()
                        .py_0p5()
                        .rounded_full()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .cursor_pointer()
                        .bg(if cfg.frame_gen_enabled {
                            rgb(0x5865f2)
                        } else {
                            rgb(0x262933)
                        })
                        .text_color(if cfg.frame_gen_enabled {
                            rgb(0xffffff)
                        } else {
                            rgb(0x949ba4)
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.config.frame_gen_enabled = !this.config.frame_gen_enabled;
                            this.mark_changed();
                            cx.notify();
                        }))
                        .child(if cfg.frame_gen_enabled { "60 FPS" } else { "OFF" }),
                ),
        );

        if self.frame_gen_open {
            fg_card = fg_card
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x949ba4))
                        .child(format!(
                            "Optical Flow Pyramid ({:.0} → {:.0} FPS, +{:.1}ms)",
                            self.metrics.source_fps,
                            self.metrics.output_fps,
                            self.metrics.frame_gen_latency_ms
                        )),
                )
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .text_xs()
                        .child(motion_chip("Relaxed", 0.7, cfg.motion_sensitivity, cx))
                        .child(motion_chip("Balanced", 1.0, cfg.motion_sensitivity, cx))
                        .child(motion_chip("Strict", 1.4, cfg.motion_sensitivity, cx)),
                );
        }

        // ================= 5. COLOR GRADING & CAMERA CARD =================
        let mut color_card = card_shell(cfg.color_grading_enabled).child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    div()
                        .id("color-header")
                        .flex_1()
                        .flex()
                        .items_center()
                        .gap_2()
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.color_camera_open = !this.color_camera_open;
                            cx.notify();
                        }))
                        .child(chevron(self.color_camera_open))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .child("Color & Camera"),
                        ),
                )
                .child(
                    div()
                        .id("toggle-color-grade")
                        .px_2p5()
                        .py_0p5()
                        .rounded_full()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .cursor_pointer()
                        .bg(if cfg.color_grading_enabled {
                            rgb(0x5865f2)
                        } else {
                            rgb(0x262933)
                        })
                        .text_color(if cfg.color_grading_enabled {
                            rgb(0xffffff)
                        } else {
                            rgb(0x949ba4)
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.config.color_grading_enabled = !this.config.color_grading_enabled;
                            this.mark_changed();
                            cx.notify();
                        }))
                        .child(if cfg.color_grading_enabled { "ON" } else { "OFF" }),
                ),
        );

        if self.color_camera_open {
            color_card = color_card
                .child(
                    div()
                        .flex()
                        .gap_1()
                        .text_xs()
                        .child(preset_chip(ColorPreset::Natural, cfg.color_preset, cx))
                        .child(preset_chip(ColorPreset::StudioWarm, cfg.color_preset, cx))
                        .child(preset_chip(ColorPreset::CinemaTeal, cfg.color_preset, cx))
                        .child(preset_chip(ColorPreset::CrispClean, cfg.color_preset, cx))
                        .child(preset_chip(ColorPreset::MoodyNoir, cfg.color_preset, cx)),
                )
                .child(stepper_row(
                    "ev",
                    "Exposure",
                    format!("{:+.2} EV", cfg.exposure_ev),
                    cx.listener(|this, _, _, cx| {
                        this.config.exposure_ev = (this.config.exposure_ev - 0.10).clamp(-2.0, 2.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.exposure_ev = (this.config.exposure_ev + 0.10).clamp(-2.0, 2.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(stepper_row(
                    "contrast",
                    "Contrast",
                    format!("{:+.0}%", cfg.contrast * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.contrast = (this.config.contrast - 0.08).clamp(-0.6, 0.8);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.contrast = (this.config.contrast + 0.08).clamp(-0.6, 0.8);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(stepper_row(
                    "highlights",
                    "Highlights",
                    format!("{:+.0}%", cfg.highlights * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.highlights = (this.config.highlights - 0.10).clamp(-1.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.highlights = (this.config.highlights + 0.10).clamp(-1.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(stepper_row(
                    "shadows",
                    "Shadows",
                    format!("{:+.0}%", cfg.shadows * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.shadows = (this.config.shadows - 0.10).clamp(-1.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.shadows = (this.config.shadows + 0.10).clamp(-1.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(stepper_row(
                    "temp",
                    "White Balance",
                    format!("{:+.0}", cfg.temperature * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.temperature = (this.config.temperature - 0.10).clamp(-1.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.temperature = (this.config.temperature + 0.10).clamp(-1.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(stepper_row(
                    "tint",
                    "Tint (G/M)",
                    format!("{:+.0}", cfg.tint * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.tint = (this.config.tint - 0.10).clamp(-1.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.tint = (this.config.tint + 0.10).clamp(-1.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(stepper_row(
                    "vibrance",
                    "Vibrance",
                    format!("{:+.0}%", cfg.vibrance * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.vibrance = (this.config.vibrance - 0.10).clamp(-1.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.vibrance = (this.config.vibrance + 0.10).clamp(-1.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(stepper_row(
                    "clarity",
                    "Lens Clarity",
                    format!("{:.0}%", cfg.clarity * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.clarity = (this.config.clarity - 0.08).clamp(0.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.clarity = (this.config.clarity + 0.08).clamp(0.0, 1.0);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .text_xs()
                        .child(
                            div()
                                .id("cycle-lut-btn")
                                .flex_1()
                                .px_2()
                                .py_1p5()
                                .rounded_md()
                                .bg(if self.active_lut_idx.is_some() {
                                    rgb(0x3c4373)
                                } else {
                                    rgb(0x232632)
                                })
                                .hover(|s| s.bg(rgb(0x323748)))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.cycle_lut();
                                    cx.notify();
                                }))
                                .child(format!("3D LUT: {}", lut_label)),
                        )
                        .child(
                            div()
                                .id("reset-color-btn")
                                .px_2p5()
                                .py_1p5()
                                .rounded_md()
                                .bg(rgb(0x20232d))
                                .hover(|s| s.bg(rgb(0x2c3040)))
                                .text_color(rgb(0x949ba4))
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
                                .py_1()
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if cfg.lock_hw_exposure {
                                    rgb(0x3c4373)
                                } else {
                                    rgb(0x20232d)
                                })
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.lock_hw_exposure = !this.config.lock_hw_exposure;
                                    cx.notify();
                                }))
                                .child(if cfg.lock_hw_exposure {
                                    "HW Exposure: Locked"
                                } else {
                                    "HW Exposure: Auto"
                                }),
                        )
                        .child(
                            div()
                                .id("toggle-hw-wb")
                                .flex_1()
                                .py_1()
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if cfg.lock_hw_white_balance {
                                    rgb(0x3c4373)
                                } else {
                                    rgb(0x20232d)
                                })
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.lock_hw_white_balance =
                                        !this.config.lock_hw_white_balance;
                                    cx.notify();
                                }))
                                .child(if cfg.lock_hw_white_balance {
                                    "HW WB: Locked"
                                } else {
                                    "HW WB: Auto"
                                }),
                        ),
                );
        }

        // ================= 6. EYE CONTACT CARD =================
        let mut eye_card = card_shell(cfg.eye_contact_enabled).child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    div()
                        .id("eye-dropdown-header")
                        .flex_1()
                        .flex()
                        .items_center()
                        .gap_2()
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.eye_contact_open = !this.eye_contact_open;
                            cx.notify();
                        }))
                        .child(chevron(self.eye_contact_open))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .child("Eye Contact"),
                        ),
                )
                .child(
                    div()
                        .id("toggle-eye-contact")
                        .px_2p5()
                        .py_0p5()
                        .rounded_full()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .cursor_pointer()
                        .bg(if cfg.eye_contact_enabled {
                            rgb(0x5865f2)
                        } else {
                            rgb(0x262933)
                        })
                        .text_color(if cfg.eye_contact_enabled {
                            rgb(0xffffff)
                        } else {
                            rgb(0x949ba4)
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.config.eye_contact_enabled = !this.config.eye_contact_enabled;
                            this.mark_changed();
                            cx.notify();
                        }))
                        .child(if cfg.eye_contact_enabled { "ON" } else { "OFF" }),
                ),
        );

        if self.eye_contact_open {
            eye_card = eye_card
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .text_xs()
                        .child(engine_chip("Neural CoreML", EyeContactEngine::NeuralDeepWarp, cfg.eye_contact_engine, cx))
                        .child(engine_chip("Rigid Iris", EyeContactEngine::RigidIris, cfg.eye_contact_engine, cx)),
                )
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .text_xs()
                        .child(strength_chip("Subtle", 0.65, cfg.eye_contact_strength, cx))
                        .child(strength_chip("Natural", 1.0, cfg.eye_contact_strength, cx))
                        .child(strength_chip("Strong", 1.35, cfg.eye_contact_strength, cx)),
                )
                .child(stepper_row(
                    "lift",
                    "Vertical Lift",
                    format!("{:+.0}%", cfg.eye_vertical_lift * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.eye_vertical_lift = (this.config.eye_vertical_lift - 0.03).clamp(-0.10, 0.35);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.eye_vertical_lift = (this.config.eye_vertical_lift + 0.03).clamp(-0.10, 0.35);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(stepper_row(
                    "bias",
                    "Horiz Bias",
                    format!("{:+.0}%", cfg.eye_horizontal_bias * 100.0),
                    cx.listener(|this, _, _, cx| {
                        this.config.eye_horizontal_bias = (this.config.eye_horizontal_bias - 0.03).clamp(-0.30, 0.30);
                        this.mark_changed();
                        cx.notify();
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.config.eye_horizontal_bias = (this.config.eye_horizontal_bias + 0.03).clamp(-0.30, 0.30);
                        this.mark_changed();
                        cx.notify();
                    }),
                ))
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .text_xs()
                        .child(
                            div()
                                .id("calibrate-cam")
                                .flex_1()
                                .py_1p5()
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if self.calibrated {
                                    rgb(0x2a5438)
                                } else {
                                    rgb(0x232632)
                                })
                                .hover(|s| s.bg(rgb(0x323748)))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.calibrate_camera_gaze();
                                    cx.notify();
                                }))
                                .child(if self.calibrated {
                                    "✓ Calibrated"
                                } else {
                                    "Calibrate: Look at Lens"
                                }),
                        )
                        .child(
                            div()
                                .id("reset-cal")
                                .px_2p5()
                                .py_1p5()
                                .rounded_md()
                                .bg(rgb(0x20232d))
                                .hover(|s| s.bg(rgb(0x2c3040)))
                                .text_color(rgb(0x949ba4))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.reset_calibration();
                                    cx.notify();
                                }))
                                .child("Reset"),
                        ),
                );
        }

        // ================= 7. FACE TRACKING GIMBAL CARD =================
        let mut face_card = card_shell(cfg.face_tracking_enabled).child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    div()
                        .id("face-dropdown-header")
                        .flex_1()
                        .flex()
                        .items_center()
                        .gap_2()
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.face_tracking_open = !this.face_tracking_open;
                            cx.notify();
                        }))
                        .child(chevron(self.face_tracking_open))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .child("Face Tracking"),
                        ),
                )
                .child(
                    div()
                        .id("toggle-face-tracking")
                        .px_2p5()
                        .py_0p5()
                        .rounded_full()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .cursor_pointer()
                        .bg(if cfg.face_tracking_enabled {
                            rgb(0x5865f2)
                        } else {
                            rgb(0x262933)
                        })
                        .text_color(if cfg.face_tracking_enabled {
                            rgb(0xffffff)
                        } else {
                            rgb(0x949ba4)
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.config.face_tracking_enabled = !this.config.face_tracking_enabled;
                            this.mark_changed();
                            cx.notify();
                        }))
                        .child(if cfg.face_tracking_enabled { "ON" } else { "OFF" }),
                ),
        );

        if self.face_tracking_open {
            face_card = face_card
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .text_xs()
                        .child(framing_chip("Tight", FramingPreset::Tight, cfg.framing_preset, cx))
                        .child(framing_chip("Studio", FramingPreset::Studio, cfg.framing_preset, cx))
                        .child(framing_chip("Wide", FramingPreset::Wide, cfg.framing_preset, cx)),
                )
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .text_xs()
                        .child(speed_chip("Snappy", 0.42, cfg.auto_frame_smoothing, cx))
                        .child(speed_chip("Balanced", 0.72, cfg.auto_frame_smoothing, cx))
                        .child(speed_chip("Smooth", 0.88, cfg.auto_frame_smoothing, cx)),
                )
                .child(
                    div()
                        .id("toggle-horizon")
                        .flex()
                        .items_center()
                        .justify_between()
                        .px_2p5()
                        .py_1p5()
                        .rounded_md()
                        .text_xs()
                        .bg(if cfg.auto_level_horizon {
                            rgb(0x2c3040)
                        } else {
                            rgb(0x20232d)
                        })
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.config.auto_level_horizon = !this.config.auto_level_horizon;
                            this.mark_changed();
                            cx.notify();
                        }))
                        .child("Auto-Level Horizon")
                        .child(if cfg.auto_level_horizon { "ON" } else { "OFF" }),
                );
        }

        // ================= 8. OUTPUT & TOOLS CARD =================
        let mut output_card = card_shell(false).child(
            div()
                .id("output-dropdown-header")
                .flex()
                .items_center()
                .justify_between()
                .cursor_pointer()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.camera_output_open = !this.camera_output_open;
                    cx.notify();
                }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(chevron(self.camera_output_open))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .child("Output & Tools"),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x6d7480))
                        .child(if cfg.mirror_camera { "Mirrored" } else { "Normal" }),
                ),
        );

        if self.camera_output_open {
            output_card = output_card
                .child(
                    div()
                        .id("toggle-mirror-camera")
                        .flex()
                        .items_center()
                        .justify_between()
                        .px_2p5()
                        .py_1p5()
                        .rounded_md()
                        .text_xs()
                        .bg(if cfg.mirror_camera {
                            rgb(0x5865f2)
                        } else {
                            rgb(0x20232d)
                        })
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.config.mirror_camera = !this.config.mirror_camera;
                            this.mark_changed();
                            cx.notify();
                        }))
                        .child("Mirror Camera Output")
                        .child(if cfg.mirror_camera { "ON" } else { "OFF" }),
                )
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .text_xs()
                        .child(
                            div()
                                .id("toggle-before-after")
                                .flex_1()
                                .py_1p5()
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if cfg.show_before_after {
                                    rgb(0x3ba55c)
                                } else {
                                    rgb(0x232632)
                                })
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.show_before_after = !this.config.show_before_after;
                                    this.mark_changed();
                                    cx.notify();
                                }))
                                .child("Split Screen"),
                        )
                        .child(
                            div()
                                .id("toggle-hud")
                                .flex_1()
                                .py_1p5()
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if cfg.show_tracking_hud {
                                    rgb(0x3c4373)
                                } else {
                                    rgb(0x232632)
                                })
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.show_tracking_hud = !this.config.show_tracking_hud;
                                    this.mark_changed();
                                    cx.notify();
                                }))
                                .child("Tracking HUD"),
                        ),
                )
                .child(
                    div()
                        .id("snap-4k-photo")
                        .py_1p5()
                        .flex()
                        .justify_center()
                        .rounded_md()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .bg(rgb(0x2a5438))
                        .hover(|s| s.bg(rgb(0x356946)))
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.snap_full_res_photo();
                            cx.notify();
                        }))
                        .child(format!("Snap {} Photo (PNG)", cfg.upscale_resolution.label())),
                );
        }

        // ================= ROOT LAYOUT =================
        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(0x111216))
            .text_color(rgb(0xf2f3f5))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px_5()
                    .py_3()
                    .bg(rgb(0x181a20))
                    .border_b_1()
                    .border_color(rgb(0x262933))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_3()
                            .child(
                                div()
                                    .text_lg()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child("Presence"),
                            )
                            .child(
                                div()
                                    .id("camera-picker")
                                    .px_3()
                                    .py_1()
                                    .rounded_md()
                                    .bg(rgb(0x232632))
                                    .hover(|s| s.bg(rgb(0x2c3040)))
                                    .cursor_pointer()
                                    .text_xs()
                                    .text_color(rgb(0xdbe0e8))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.cycle_camera();
                                        cx.notify();
                                    }))
                                    .child(format!("Camera: {}", camera_label)),
                            )
                            .child(
                                div()
                                    .id("topbar-split-btn")
                                    .px_2p5()
                                    .py_1()
                                    .rounded_md()
                                    .text_xs()
                                    .cursor_pointer()
                                    .bg(if cfg.show_before_after {
                                        rgb(0x3ba55c)
                                    } else {
                                        rgb(0x232632)
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.config.show_before_after = !this.config.show_before_after;
                                        this.mark_changed();
                                        cx.notify();
                                    }))
                                    .child("Before / After"),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_3()
                            .px_3()
                            .py_1()
                            .rounded_full()
                            .bg(rgb(0x20232d))
                            .text_xs()
                            .child(
                                div()
                                    .text_color(if budget_ok {
                                        rgb(0x3ba55c)
                                    } else {
                                        rgb(0xfaa61a)
                                    })
                                    .child(format!(
                                        "{:.0}→{:.0} FPS • {:.1} ms",
                                        self.metrics.source_fps,
                                        self.metrics.output_fps,
                                        self.metrics.total_ms
                                    )),
                            )
                            .child(div().text_color(rgb(0x949ba4)).child(format!(
                                "GPU {:.1}ms | Seg {:.1}ms | Gaze {:.1}ms",
                                self.metrics.gpu_render_ms,
                                self.metrics.seg_ms,
                                self.metrics.gaze_ms
                            ))),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_1()
                    .p_5()
                    .gap_5()
                    .overflow_hidden()
                    .child(
                        div()
                            .flex()
                            .flex_1()
                            .rounded_xl()
                            .bg(rgb(0x0b0c0f))
                            .border_1()
                            .border_color(rgb(0x262933))
                            .overflow_hidden()
                            .child(stage_content),
                    )
                    .child(
                        div()
                            .id("control-rail")
                            .flex()
                            .flex_col()
                            .w(px(324.0))
                            .p_3p5()
                            .gap_2()
                            .overflow_y_scroll()
                            .rounded_xl()
                            .bg(rgb(0x181a20))
                            .border_1()
                            .border_color(rgb(0x262933))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x949ba4))
                                    .child("PROFILES"),
                            )
                            .child(profiles_card)
                            .child(
                                div()
                                    .mt_1()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x949ba4))
                                    .child("STUDIO PIPELINE"),
                            )
                            .child(bg_card)
                            .child(upscale_card)
                            .child(fg_card)
                            .child(color_card)
                            .child(eye_card)
                            .child(face_card)
                            .child(output_card)
                            .child(
                                div()
                                    .mt_2()
                                    .p_2p5()
                                    .rounded_lg()
                                    .bg(rgb(0x13151a))
                                    .border_1()
                                    .border_color(rgb(0x262933))
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .text_xs()
                                    .child(
                                        div()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(if self.last_face.face_detected {
                                                rgb(0x3ba55c)
                                            } else {
                                                rgb(0x949ba4)
                                            })
                                            .child(format!(
                                                "{} • {}",
                                                gpu_name, self.telemetry.neural_backend
                                            )),
                                    )
                                    .child(div().text_color(rgb(0x949ba4)).child(format!(
                                        "Gaze V {:+.1}° H {:+.1}° • Zoom {:.2}x",
                                        self.telemetry.active_gaze_ang.0,
                                        self.telemetry.active_gaze_ang.1,
                                        self.telemetry.gimbal_zoom
                                    ))),
                            ),
                    ),
            )
    }
}

fn card_shell(active: bool) -> Div {
    div()
        .flex()
        .flex_col()
        .p_3()
        .gap_2()
        .rounded_lg()
        .bg(rgb(0x13151a))
        .border_1()
        .border_color(if active { rgb(0x3c4373) } else { rgb(0x262933) })
}

fn chevron(open: bool) -> Div {
    div()
        .text_xs()
        .text_color(rgb(0x949ba4))
        .child(if open { "▾" } else { "▸" })
}

fn stepper_row(
    id_prefix: &'static str,
    label: &'static str,
    value_text: String,
    on_dec: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    on_inc: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap_2()
        .text_xs()
        .child(div().text_color(rgb(0xb5bac1)).child(label))
        .child(
            div()
                .flex()
                .items_center()
                .gap_1p5()
                .child(
                    div()
                        .id((id_prefix, 0usize))
                        .px_2()
                        .py_0p5()
                        .rounded_md()
                        .bg(rgb(0x232632))
                        .hover(|s| s.bg(rgb(0x2c3040)))
                        .cursor_pointer()
                        .on_click(on_dec)
                        .child("−"),
                )
                .child(
                    div()
                        .w(px(56.0))
                        .flex()
                        .justify_center()
                        .text_color(rgb(0xdbe0e8))
                        .child(value_text),
                )
                .child(
                    div()
                        .id((id_prefix, 1usize))
                        .px_2()
                        .py_0p5()
                        .rounded_md()
                        .bg(rgb(0x232632))
                        .hover(|s| s.bg(rgb(0x2c3040)))
                        .cursor_pointer()
                        .on_click(on_inc)
                        .child("+"),
                ),
        )
}

fn bg_mode_chip(
    label: &'static str,
    target: BackgroundMode,
    current: BackgroundMode,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = target == current;
    div()
        .id(("bgmode", target.as_shader_id() as usize))
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x5865f2) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.set_bg_mode(target);
            cx.notify();
        }))
        .child(label)
}

fn removal_chip(
    target: BackgroundRemovalStyle,
    current: BackgroundRemovalStyle,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = target == current;
    div()
        .id(("bgrem", target.as_shader_id() as usize))
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x3c4373) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.config.bg_removal_style = target;
            this.mark_changed();
            cx.notify();
        }))
        .child(target.label())
}

fn res_chip(
    label: &'static str,
    target: UpscaleResolution,
    current: UpscaleResolution,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = target == current;
    div()
        .id(label)
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x5865f2) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.config.upscale_resolution = target;
            this.mark_changed();
            cx.notify();
        }))
        .child(label)
}

fn motion_chip(
    label: &'static str,
    val: f32,
    current: f32,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = (current - val).abs() < 0.12;
    div()
        .id(label)
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x3c4373) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.config.motion_sensitivity = val;
            this.mark_changed();
            cx.notify();
        }))
        .child(label)
}

fn preset_chip(
    target: ColorPreset,
    current: ColorPreset,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = target == current;
    let label = target.label();
    div()
        .id(label)
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x5865f2) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.config.color_preset = target;
            this.mark_changed();
            cx.notify();
        }))
        .child(label)
}

fn engine_chip(
    label: &'static str,
    target: EyeContactEngine,
    current: EyeContactEngine,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = target == current;
    div()
        .id(label)
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x3c4373) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.config.eye_contact_engine = target;
            this.mark_changed();
            cx.notify();
        }))
        .child(label)
}

fn strength_chip(
    label: &'static str,
    val: f32,
    current: f32,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = (current - val).abs() < 0.05;
    div()
        .id(label)
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x3c4373) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.config.eye_contact_strength = val;
            this.mark_changed();
            cx.notify();
        }))
        .child(label)
}

fn framing_chip(
    label: &'static str,
    target: FramingPreset,
    current: FramingPreset,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = target == current;
    div()
        .id(label)
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x3c4373) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.config.framing_preset = target;
            this.mark_changed();
            cx.notify();
        }))
        .child(label)
}

fn speed_chip(
    label: &'static str,
    val: f32,
    current: f32,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = (current - val).abs() < 0.08;
    div()
        .id(label)
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x3c4373) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.config.auto_frame_smoothing = val;
            this.mark_changed();
            cx.notify();
        }))
        .child(label)
}

fn main() {
    tracing_subscriber::fmt::init();

    Application::new().run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1280.0), px(820.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            |_, cx| cx.new(PresenceApp::new),
        )
        .expect("failed to open Presence window");
    });
}
