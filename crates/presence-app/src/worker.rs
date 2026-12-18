use presence_ai::face_mesh::StudioFaceGeometry;
use presence_ai::face_parsing::SemanticFaceMasks;
use presence_ai::{BoundingBox, FaceTrackingResult, Point2D, ProcessTelemetry, StudioProcessor};
use presence_capture::{
    segment_person_ane, CameraPermission, DepthAnythingEngine, MacCaptureSession, RawFaceData,
    SecondaryCameraSession,
};
use presence_gpu::VtFrameInterpolator;
use presence_pipeline::StudioConfig;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const STEP_AWAY_MAX_FRAMES: usize = 36; // ~2.4 seconds sampled @ 15Hz -> interpolated smoothly to 30-60 FPS (~74 MB RAM vs 1.2 GB!)

/// Completed SOTA AI + VideoToolbox ML packet produced on the background worker thread
/// for zero-stall consumption by the 60 Hz GPUI + MetalFX 4K render loop.
pub struct ProcessedCameraPacket {
    pub width: u32,
    pub height: u32,
    pub eye_bgra: Vec<u8>,
    pub vt_mid_bgra: Option<Vec<u8>>,
    pub raw_bgra: Vec<u8>,
    pub mask: Option<(u32, u32, Vec<u8>)>,
    pub depth_map: Option<(u32, u32, Vec<u16>)>,
    pub depth_focus: f32,
    pub face_masks: Option<SemanticFaceMasks>,
    pub face_geom: StudioFaceGeometry,
    pub pip_frame: Option<(u32, u32, Vec<u8>)>,
    pub face: FaceTrackingResult,
    pub capture_ms: f32,
    pub source_fps: f32,
    pub vision_ms: f32,
    pub vt_interp_ms: f32,
    pub telemetry: ProcessTelemetry,
    pub arrived_at: Instant,
}

/// Compact half-res (960x540) Step-Away loop frame — upscaled cleanly to 4K via Apple MetalFX!
#[derive(Clone)]
struct LoopFrame {
    width: u32,
    height: u32,
    eye_bgra: Vec<u8>,
    mask: Option<(u32, u32, Vec<u8>)>,
    face_geom: StudioFaceGeometry,
    face: FaceTrackingResult,
    telemetry: ProcessTelemetry,
}

/// Fast 2x box downsample for compact Step-Away ring-buffer storage (saves ~1.1 GB RAM).
fn downsample_bgra_2x(src: &[u8], w: u32, h: u32) -> (u32, u32, Vec<u8>) {
    let sw = w as usize;
    let sh = h as usize;
    if sw < 4 || sh < 4 || src.len() < sw * sh * 4 {
        return (w, h, src.to_vec());
    }
    let dw = sw / 2;
    let dh = sh / 2;
    let mut dst = vec![0u8; dw * dh * 4];
    for dy in 0..dh {
        let r0 = (dy * 2) * sw * 4;
        let r1 = (dy * 2 + 1) * sw * 4;
        let dst_row = dy * dw * 4;
        for dx in 0..dw {
            let s00 = r0 + (dx * 2) * 4;
            let s10 = s00 + 4;
            let s01 = r1 + (dx * 2) * 4;
            let s11 = s01 + 4;
            let di = dst_row + dx * 4;
            for c in 0..4 {
                let sum = src[s00 + c] as u32
                    + src[s10 + c] as u32
                    + src[s01 + c] as u32
                    + src[s11 + c] as u32;
                dst[di + c] = ((sum + 2) >> 2) as u8;
            }
        }
    }
    (dw as u32, dh as u32, dst)
}

#[derive(Default)]
struct SharedInput {
    config: StudioConfig,
    step_away_active: bool,
    pending_camera_switch: Option<Option<String>>,
}

struct SharedOutput {
    latest: Option<ProcessedCameraPacket>,
    permission: CameraPermission,
    hw_exposure_supported: bool,
    hw_wb_lock_supported: bool,
    neural_backend: String,
    vt_ml_supported: bool,
    last_eye_offset_norm: Option<[f32; 2]>,
    loop_buffer_ready: bool,
}

/// Non-blocking background studio pipeline worker.
/// Overlaps MediaPipe 478-pt Iris + DeepWarp CoreML + Apple VideoToolbox ML 60FPS Frame Gen
/// IN PARALLEL with RVM Recurrent Matting + BiSeNet 19-Class Face Parsing + Dual-Cam PiP + Step-Away Loop!
pub struct StudioWorker {
    input: Arc<Mutex<SharedInput>>,
    output: Arc<Mutex<SharedOutput>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl StudioWorker {
    pub fn start(initial_device_id: Option<String>, initial_config: StudioConfig) -> Self {
        let input = Arc::new(Mutex::new(SharedInput {
            config: initial_config,
            step_away_active: false,
            pending_camera_switch: None,
        }));
        let vt_supported = VtFrameInterpolator::is_supported();
        let output = Arc::new(Mutex::new(SharedOutput {
            latest: None,
            permission: CameraPermission::NotDetermined,
            hw_exposure_supported: false,
            hw_wb_lock_supported: false,
            neural_backend: "Initializing AI…".to_string(),
            vt_ml_supported: vt_supported,
            last_eye_offset_norm: None,
            loop_buffer_ready: false,
        }));
        let stop = Arc::new(AtomicBool::new(false));

        let in_ref = Arc::clone(&input);
        let out_ref = Arc::clone(&output);
        let stop_ref = Arc::clone(&stop);

        let handle = thread::Builder::new()
            .name("presence-ai-worker".to_string())
            .spawn(move || {
                let mut capture = MacCaptureSession::new();
                capture.start(initial_device_id.as_deref());
                let mut secondary = SecondaryCameraSession::new();

                let mut processor = StudioProcessor::new();
                let mut depth_engine = DepthAnythingEngine::load_default();
                let mut vt_interp = VtFrameInterpolator::new();
                let has_rvm = processor.has_rvm_matting();

                if let Ok(mut o) = out_ref.lock() {
                    let mut backend = processor.neural_backend.clone();
                    if depth_engine.is_some() {
                        if backend.is_empty() {
                            backend = "DepthAnything V2".to_string();
                        } else {
                            backend = format!("{backend} · DepthAnything V2");
                        }
                    }
                    o.neural_backend = backend;
                    o.vt_ml_supported = vt_interp.is_some();
                }

                let mut prev_fg_enabled = true;
                let mut loop_buf: VecDeque<LoopFrame> = VecDeque::with_capacity(STEP_AWAY_MAX_FRAMES);
                let mut loop_cursor: usize = 0;
                let mut loop_dir: isize = 1;
                let mut loop_sample_tick: u32 = 0;
                let mut last_loop_emit = Instant::now();

                while !stop_ref.load(Ordering::Relaxed) {
                    let (cfg, step_away, switch_req) = {
                        let mut inp = match in_ref.lock() {
                            Ok(g) => g,
                            Err(_) => break,
                        };
                        (
                            inp.config.clone(),
                            inp.step_away_active,
                            inp.pending_camera_switch.take(),
                        )
                    };

                    if let Some(new_dev) = switch_req {
                        capture.start(new_dev.as_deref());
                        processor.reset_temporal_state();
                        if let Some(d) = &mut depth_engine {
                            d.reset();
                        }
                        loop_buf.clear();
                        if let Some(vt) = &mut vt_interp {
                            vt.reset();
                        }
                    }

                    if cfg.frame_gen_enabled != prev_fg_enabled {
                        prev_fg_enabled = cfg.frame_gen_enabled;
                        if let Some(vt) = &mut vt_interp {
                            vt.reset();
                        }
                    }

                    // Manage simultaneous secondary camera for Dual-Cam PiP
                    if cfg.pip_enabled && !secondary.is_running() {
                        secondary.start(None);
                    } else if !cfg.pip_enabled && secondary.is_running() {
                        secondary.stop();
                    }

                    let pip_frame = secondary
                        .poll_frame()
                        .map(|(pw, ph, data)| (pw, ph, data.to_vec()));

                    // Step-Away / Natural Nodding Freeze Loop playback (smooth 15Hz->60FPS ping-pong)
                    if step_away && !loop_buf.is_empty() {
                        if last_loop_emit.elapsed() >= Duration::from_millis(66) {
                            last_loop_emit = Instant::now();
                            let len = loop_buf.len();
                            let idx = loop_cursor.min(len - 1);
                            let lf = loop_buf[idx].clone();

                            if len > 1 {
                                let next = loop_cursor as isize + loop_dir;
                                if next >= len as isize {
                                    loop_dir = -1;
                                    loop_cursor = len.saturating_sub(2);
                                } else if next < 0 {
                                    loop_dir = 1;
                                    loop_cursor = 1.min(len - 1);
                                } else {
                                    loop_cursor = next as usize;
                                }
                            }

                            let (vt_mid_bgra, vt_interp_ms) = if cfg.frame_gen_enabled
                                && let Some(vt) = vt_interp.as_mut()
                            {
                                vt.push_and_interpolate(&lf.eye_bgra, lf.width, lf.height)
                            } else {
                                (None, 0.0)
                            };

                            let raw_copy = lf.eye_bgra.clone();
                            let packet = ProcessedCameraPacket {
                                width: lf.width,
                                height: lf.height,
                                eye_bgra: lf.eye_bgra,
                                vt_mid_bgra,
                                raw_bgra: raw_copy,
                                mask: lf.mask,
                                depth_map: None,
                                depth_focus: 0.72,
                                face_masks: None,
                                face_geom: lf.face_geom,
                                pip_frame,
                                face: lf.face,
                                capture_ms: 0.2,
                                source_fps: 30.0,
                                vision_ms: 0.0,
                                vt_interp_ms,
                                telemetry: lf.telemetry,
                                arrived_at: Instant::now(),
                            };
                            if let Ok(mut o) = out_ref.lock() {
                                o.latest = Some(packet);
                            }
                        } else {
                            thread::sleep(Duration::from_millis(4));
                        }
                        continue;
                    }

                    capture.sync_hardware_controls(cfg.lock_hw_exposure, cfg.lock_hw_white_balance);
                    // Disable async capture-side segmentation so zero-lag synchronous ANE segmentation
                    // runs directly on the exact frame in parallel with RVM ResNet50 below!
                    capture.sync_segmentation(false, false);

                    let captured = capture.poll_frame();

                    if let Some(cap) = captured {
                        let w = cap.frame.width;
                        let h = cap.frame.height;
                        let face = convert_face(&cap.face);
                        let run_vt = cfg.frame_gen_enabled && vt_interp.is_some();

                        // 5-Way Frontier Apple Silicon Parallel Overlap:
                        // (Gaze360 3D + 478-pt Optical -> Apple VT ML) || RVM-R50 || Apple ANE Seg || CoreML DepthAnythingV2 || BiSeNet
                        let (ai_out, (vt_mid_bgra, vt_interp_ms)) = processor
                            .process_camera_stage_frontier(
                                &cap.frame,
                                &face,
                                &cfg,
                                |eye_bgra| {
                                    if run_vt && let Some(vt) = vt_interp.as_mut() {
                                        vt.push_and_interpolate(eye_bgra, w, h)
                                    } else {
                                        (None, 0.0)
                                    }
                                },
                                || segment_person_ane(&cap.frame.data, w, h, false),
                                || {
                                    depth_engine
                                        .as_mut()
                                        .and_then(|d| d.estimate_depth(&cap.frame.data, w, h))
                                },
                            );

                        let mask = ai_out.rvm_mask.or_else(|| {
                            cap.mask.map(|m| (m.width, m.height, m.data))
                        });

                        let mut telemetry = ai_out.telemetry;
                        if !has_rvm {
                            telemetry.seg_ms = cap.face.seg_ms;
                        }

                        // Record compact half-res frame every 2nd capture into rolling Step-Away buffer (~74 MB cap)
                        loop_sample_tick = loop_sample_tick.wrapping_add(1);
                        if loop_sample_tick.is_multiple_of(2) {
                            if loop_buf.len() >= STEP_AWAY_MAX_FRAMES {
                                loop_buf.pop_front();
                            }
                            let (lw, lh, half_eye) = downsample_bgra_2x(&ai_out.eye_bgra, w, h);
                            loop_buf.push_back(LoopFrame {
                                width: lw,
                                height: lh,
                                eye_bgra: half_eye,
                                mask: mask.clone(),
                                face_geom: ai_out.face_geom,
                                face: face.clone(),
                                telemetry: telemetry.clone(),
                            });
                            loop_cursor = loop_buf.len().saturating_sub(1);
                            loop_dir = -1;
                        }

                        let packet = ProcessedCameraPacket {
                            width: w,
                            height: h,
                            eye_bgra: ai_out.eye_bgra,
                            vt_mid_bgra,
                            raw_bgra: cap.frame.data,
                            mask,
                            depth_map: ai_out.depth_map,
                            depth_focus: ai_out.depth_focus,
                            face_masks: ai_out.face_masks,
                            face_geom: ai_out.face_geom,
                            pip_frame,
                            face,
                            capture_ms: cap.capture_ms,
                            source_fps: cap.source_fps,
                            vision_ms: cap.face.ai_ms,
                            vt_interp_ms,
                            telemetry: telemetry.clone(),
                            arrived_at: Instant::now(),
                        };

                        if let Ok(mut o) = out_ref.lock() {
                            o.permission = capture.permission;
                            o.hw_exposure_supported = cap.hw_exposure_supported;
                            o.hw_wb_lock_supported = cap.hw_wb_lock_supported;
                            o.last_eye_offset_norm = telemetry.last_eye_offset_norm;
                            o.loop_buffer_ready = loop_buf.len() >= 8;
                            o.latest = Some(packet);
                        }
                    } else {
                        if let Ok(mut o) = out_ref.lock() {
                            o.permission = capture.permission;
                            o.hw_exposure_supported = capture.hw_exposure_supported;
                            o.hw_wb_lock_supported = capture.hw_wb_lock_supported;
                        }
                        thread::sleep(Duration::from_millis(3));
                    }
                }

                secondary.stop();
                capture.stop();
            })
            .expect("failed to spawn presence-ai-worker thread");

        Self {
            input,
            output,
            stop,
            handle: Some(handle),
        }
    }

    pub fn update_config(&self, config: &StudioConfig) {
        if let Ok(mut inp) = self.input.lock() {
            inp.config = config.clone();
        }
    }

    pub fn set_step_away(&self, active: bool) {
        if let Ok(mut inp) = self.input.lock() {
            inp.step_away_active = active;
        }
    }

    pub fn switch_camera(&self, device_id: Option<String>) {
        if let Ok(mut inp) = self.input.lock() {
            inp.pending_camera_switch = Some(device_id);
        }
    }

    pub fn take_latest_packet(&self) -> Option<ProcessedCameraPacket> {
        self.output.lock().ok().and_then(|mut o| o.latest.take())
    }

    pub fn permission(&self) -> CameraPermission {
        self.output
            .lock()
            .map(|o| o.permission)
            .unwrap_or(CameraPermission::NotDetermined)
    }

    pub fn neural_backend(&self) -> String {
        self.output
            .lock()
            .map(|o| o.neural_backend.clone())
            .unwrap_or_default()
    }

    pub fn vt_ml_supported(&self) -> bool {
        self.output.lock().map(|o| o.vt_ml_supported).unwrap_or(false)
    }

    pub fn current_eye_offset_norm(&self) -> Option<[f32; 2]> {
        self.output.lock().ok().and_then(|o| o.last_eye_offset_norm)
    }

    pub fn loop_buffer_ready(&self) -> bool {
        self.output.lock().map(|o| o.loop_buffer_ready).unwrap_or(false)
    }
}

impl Drop for StudioWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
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
