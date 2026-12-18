use presence_ai::{BoundingBox, FaceTrackingResult, Point2D, ProcessTelemetry, StudioProcessor};
use presence_capture::{CameraPermission, MacCaptureSession, RawFaceData};
use presence_gpu::VtFrameInterpolator;
use presence_pipeline::{BackgroundMode, StudioConfig};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Completed SOTA AI + VideoToolbox ML packet produced on the background worker thread
/// for zero-stall consumption by the 60 Hz GPUI + MetalFX 4K render loop.
pub struct ProcessedCameraPacket {
    pub width: u32,
    pub height: u32,
    pub eye_bgra: Vec<u8>,
    pub vt_mid_bgra: Option<Vec<u8>>,
    pub raw_bgra: Vec<u8>,
    pub mask: Option<(u32, u32, Vec<u8>)>,
    pub face: FaceTrackingResult,
    pub capture_ms: f32,
    pub source_fps: f32,
    pub vision_ms: f32,
    pub vt_interp_ms: f32,
    pub telemetry: ProcessTelemetry,
    pub arrived_at: Instant,
}

#[derive(Default)]
struct SharedInput {
    config: StudioConfig,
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
}

/// Non-blocking background studio pipeline worker.
/// Overlaps MediaPipe 478-pt Iris + DeepWarp CoreML + Apple VideoToolbox ML 60FPS Frame Gen
/// in parallel with Robust Video Matting (RVM) so the 60 Hz UI & MetalFX 4K GPU loop never stalls.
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

                let mut processor = StudioProcessor::new();
                let mut vt_interp = VtFrameInterpolator::new();
                let has_rvm = processor.has_rvm_matting();

                if let Ok(mut o) = out_ref.lock() {
                    o.neural_backend = processor.neural_backend.clone();
                    o.vt_ml_supported = vt_interp.is_some();
                }

                let mut prev_fg_enabled = true;

                while !stop_ref.load(Ordering::Relaxed) {
                    let (cfg, switch_req) = {
                        let mut inp = match in_ref.lock() {
                            Ok(g) => g,
                            Err(_) => break,
                        };
                        (inp.config.clone(), inp.pending_camera_switch.take())
                    };

                    if let Some(new_dev) = switch_req {
                        capture.start(new_dev.as_deref());
                        processor.reset_temporal_state();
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

                    capture.sync_hardware_controls(cfg.lock_hw_exposure, cfg.lock_hw_white_balance);
                    // Only run Apple Vision segmentation if RVM recurrent neural matting is unavailable
                    capture.sync_segmentation(!has_rvm && cfg.bg_mode != BackgroundMode::Off, false);

                    let captured = capture.poll_frame();

                    if let Some(cap) = captured {
                        let w = cap.frame.width;
                        let h = cap.frame.height;
                        let face = convert_face(&cap.face);
                        let run_vt = cfg.frame_gen_enabled && vt_interp.is_some();

                        // Overlap Eye Contact (5ms) -> Apple VideoToolbox ML (16ms) IN PARALLEL with RVM Matting (12ms)!
                        let (ai_out, (vt_mid_bgra, vt_interp_ms)) = processor
                            .process_camera_stage_with_post_eye(&cap.frame, &face, &cfg, |eye_bgra| {
                                if run_vt && let Some(vt) = vt_interp.as_mut() {
                                    vt.push_and_interpolate(eye_bgra, w, h)
                                } else {
                                    (None, 0.0)
                                }
                            });

                        let mask = ai_out.rvm_mask.or_else(|| {
                            cap.mask.map(|m| (m.width, m.height, m.data))
                        });

                        let mut telemetry = ai_out.telemetry;
                        if !has_rvm {
                            telemetry.seg_ms = cap.face.seg_ms;
                        }

                        let packet = ProcessedCameraPacket {
                            width: w,
                            height: h,
                            eye_bgra: ai_out.eye_bgra,
                            vt_mid_bgra,
                            raw_bgra: cap.frame.data,
                            mask,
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
