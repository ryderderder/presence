pub mod face_mesh;
pub mod face_parsing;
pub mod gaze_estimator;
pub mod gimbal;
pub mod iris_tracker;
pub mod neural_gaze;
pub mod optical_gaze;
pub mod reference_look;
pub mod rvm_matting;
pub mod vrm_loader;

use face_mesh::{FaceMeshEngine, StudioFaceGeometry};
use face_parsing::{FaceParsingEngine, SemanticFaceMasks};
use gaze_estimator::Gaze360Engine;
use gimbal::StudioGimbal;
use iris_tracker::{analyze_eye, smoothstep, EyeGeometry, OneEuro2D};
use optical_gaze::{redirect_eye_optical, EyeLandmarkStabilizer};
use ort::environment::Environment;
use presence_pipeline::{BackgroundMode, StageTimer, StudioConfig, VideoFrame};
use rvm_matting::RvmMattingEngine;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use std::time::Instant;
use thiserror::Error;
use tracing::warn;

pub use face_mesh::StudioFaceGeometry as FaceGeomExport;
pub use gaze_estimator::Gaze3DEstimate;
pub use reference_look::ReferenceLookStats;
pub use rvm_matting::RvmMattingEngine as RvmEngineExport;
pub use vrm_loader::{load_vrm_or_glb, AvatarVertex, ParsedVrmAvatar};

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Process-wide singleton ONNX Runtime environment shared across DeepWarp, MediaPipe FaceMesh, RVM, and BiSeNet.
pub(crate) fn shared_ort_env() -> Result<&'static Environment, AiError> {
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("presence-studio")
            .build()
            .map_err(|e| e.to_string())
    });
    res.as_ref().map_err(|e| AiError::InferenceFailed(e.clone()))
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct BoundingBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// Per-frame face and eye contour tracking output from Apple Vision (Neural Engine).
#[derive(Debug, Clone, Default)]
pub struct FaceTrackingResult {
    pub face_detected: bool,
    pub face_bounds: BoundingBox,
    pub left_eye_contour: Vec<Point2D>,
    pub right_eye_contour: Vec<Point2D>,
    pub left_pupil: Option<Point2D>,
    pub right_pupil: Option<Point2D>,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
}

/// Telemetry returned by each processed studio frame.
#[derive(Debug, Clone, Default)]
pub struct ProcessTelemetry {
    pub gaze_ms: f32,
    pub seg_ms: f32,
    pub parse_ms: f32,
    pub depth_ms: f32,
    pub ai_wall_ms: f32,
    pub render_ms: f32,
    pub active_gaze_ang: (f32, f32),
    pub gaze3d_deg: Option<(f32, f32)>,
    pub gimbal_zoom: f32,
    pub neural_backend: String,
    pub last_eye_offset_norm: Option<[f32; 2]>,
}

/// Combined output of the parallel Frontier AI stage (Gaze360 + 478-pt Optical Eye Contact +
/// Triple-Engine 3D Matting + CoreML Depth Anything V2 + BiSeNet 19-Class Face Parsing).
pub struct CameraAiOutput {
    pub eye_bgra: Vec<u8>,
    pub rvm_mask: Option<(u32, u32, Vec<u8>)>,
    pub depth_map: Option<(u32, u32, Vec<u16>)>,
    pub depth_focus: f32,
    pub face_masks: Option<SemanticFaceMasks>,
    pub face_geom: StudioFaceGeometry,
    pub telemetry: ProcessTelemetry,
}

#[derive(Debug, Error)]
pub enum AiError {
    #[error("model not downloaded yet: {0}")]
    ModelMissing(String),
    #[error("inference failed: {0}")]
    InferenceFailed(String),
}

/// Unified Frontier Apple Silicon studio AI processor:
/// - Eye Contact & 3D Geometry: Apple MobileOne-S0 Gaze360 3D Neural Gaze + MediaPipe 478-pt Iris + 1080p Optical Redirection
/// - Background Matting: Triple-Engine 3D Consensus (Apple ANE PersonSeg + RVM ResNet50 + CoreML Depth Anything V2)
/// - 3D Scene Geometry: Native CoreML Depth Anything V2 (ANE 518x392) for Physical Z-Bokeh, 3D PBR Relighting & AR Occlusion
/// - Semantic Face Parsing: BiSeNet 19-class hair, clothes, skin, teeth, lips
/// - Face Tracking: 60 Hz Studio Virtual PTZ Gimbal (Framing Presets + Deadzone + Horizon Leveling)
pub struct StudioProcessor {
    face_mesh: Option<FaceMeshEngine>,
    gaze_est: Option<Gaze360Engine>,
    rvm: Option<RvmMattingEngine>,
    face_parsing: Option<FaceParsingEngine>,
    gimbal: StudioGimbal,
    stab_r: EyeLandmarkStabilizer,
    stab_l: EyeLandmarkStabilizer,
    filter_r: OneEuro2D,
    filter_l: OneEuro2D,
    gaze3d_filter: OneEuro2D,
    depth_focus_ema: f32,
    blink_gate: f32,
    prev_ear: f32,
    effect_fade: f32,
    last_time: Option<Instant>,
    last_eye_offset_norm: Option<[f32; 2]>,
    pub neural_backend: String,
}

impl Default for StudioProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl StudioProcessor {
    pub fn new() -> Self {
        let face_mesh = match FaceMeshEngine::load_default() {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("MediaPipe 478-pt FaceMesh unavailable ({e}); using Vision eye landmarks");
                None
            }
        };

        let gaze_est = match Gaze360Engine::load_default() {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("MobileOne-S0 Gaze360 unavailable ({e}); using geometric gaze estimation");
                None
            }
        };

        let rvm = match RvmMattingEngine::load_default() {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("RVM recurrent matting unavailable ({e}); using Vision segmentation fallback");
                None
            }
        };

        let face_parsing = match FaceParsingEngine::load_default() {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("BiSeNet 19-class face parsing unavailable ({e})");
                None
            }
        };

        let mut parts = Vec::new();
        if gaze_est.is_some() {
            parts.push("Gaze360 3D");
        } else if face_mesh.is_some() {
            parts.push("478-pt Optical Gaze");
        }
        if let Some(ref r) = rvm {
            parts.push(if r.backend_label.contains("ResNet50") {
                "ANE + RVM-R50"
            } else {
                "ANE + RVM"
            });
        }
        if face_parsing.is_some() {
            parts.push("BiSeNet");
        }
        let neural_backend = if parts.is_empty() {
            "Apple Vision".to_string()
        } else {
            parts.join(" · ")
        };

        Self {
            face_mesh,
            gaze_est,
            rvm,
            face_parsing,
            gimbal: StudioGimbal::new(),
            stab_r: EyeLandmarkStabilizer::new(),
            stab_l: EyeLandmarkStabilizer::new(),
            filter_r: OneEuro2D::new(2.2, 0.08),
            filter_l: OneEuro2D::new(2.2, 0.08),
            gaze3d_filter: OneEuro2D::new(3.5, 0.25),
            depth_focus_ema: 0.72,
            blink_gate: 1.0,
            prev_ear: 0.28,
            effect_fade: 0.0,
            last_time: None,
            last_eye_offset_norm: None,
            neural_backend,
        }
    }

    pub fn has_face_mesh(&self) -> bool {
        self.face_mesh.is_some()
    }

    pub fn has_gaze360(&self) -> bool {
        self.gaze_est.is_some()
    }

    pub fn has_rvm_matting(&self) -> bool {
        self.rvm.is_some()
    }

    pub fn has_face_parsing(&self) -> bool {
        self.face_parsing.is_some()
    }

    /// Resets recurrent RVM matting memory & gaze filters when switching camera inputs.
    pub fn reset_temporal_state(&mut self) {
        if let Some(rvm) = &mut self.rvm {
            rvm.reset();
        }
        self.stab_r.reset();
        self.stab_l.reset();
        self.filter_r.reset();
        self.filter_l.reset();
        self.gaze3d_filter.reset();
        self.depth_focus_ema = 0.72;
        self.blink_gate = 1.0;
    }

    pub fn current_eye_offset_norm(&self) -> Option<[f32; 2]> {
        self.last_eye_offset_norm
    }

    pub fn update_gimbal(
        &mut self,
        face: &FaceTrackingResult,
        config: &StudioConfig,
        dt: f32,
    ) -> gimbal::GimbalTransform {
        self.gimbal.update(face, config, dt)
    }

    pub fn process_camera_stage(
        &mut self,
        frame: &VideoFrame,
        face: &FaceTrackingResult,
        config: &StudioConfig,
    ) -> CameraAiOutput {
        let (out, ()) = self.process_camera_stage_with_hooks(frame, face, config, |_| {}, || None);
        out
    }

    pub fn process_camera_stage_with_post_eye<F, R>(
        &mut self,
        frame: &VideoFrame,
        face: &FaceTrackingResult,
        config: &StudioConfig,
        post_eye: F,
    ) -> (CameraAiOutput, R)
    where
        F: FnOnce(&[u8]) -> R,
    {
        self.process_camera_stage_with_hooks(frame, face, config, post_eye, || None)
    }

    /// Runs ALL active neural stages IN PARALLEL on Apple Silicon (legacy signature without external depth hook).
    pub fn process_camera_stage_with_hooks<F, R, S>(
        &mut self,
        frame: &VideoFrame,
        face: &FaceTrackingResult,
        config: &StudioConfig,
        post_eye: F,
        ane_seg_fn: S,
    ) -> (CameraAiOutput, R)
    where
        F: FnOnce(&[u8]) -> R,
        S: FnOnce() -> Option<(u32, u32, Vec<u8>)> + Send,
    {
        self.process_camera_stage_frontier(frame, face, config, post_eye, ane_seg_fn, || None)
    }

    /// Runs ALL 5 Frontier Apple Silicon engines IN PARALLEL:
    /// - Thread A (CPU AMX -> VT Media Engine): MediaPipe 478-pt Iris + MobileOne-S0 Gaze360 3D (`~3.8ms`) -> `post_eye` (Apple VT ML `~16ms`)
    /// - Thread B (CPU AMX): RVM ResNet50 Recurrent Matting (`~19ms`)
    /// - Thread C (ANE Vision): Apple ANE Synchronous Person Segmentation (`~11.7ms`)
    /// - Thread D (ANE CoreML): Depth Anything V2 Small FP16 (`~22.7ms`, ONLY when Bokeh/3D Relight/BG/3D AR active)
    /// - Thread E (CPU AMX): BiSeNet 19-Class Semantic Face Parsing (`~11ms`, ONLY when hair/wardrobe/grooming active)
    pub fn process_camera_stage_frontier<F, R, S, D>(
        &mut self,
        frame: &VideoFrame,
        face: &FaceTrackingResult,
        config: &StudioConfig,
        post_eye: F,
        ane_seg_fn: S,
        depth_fn: D,
    ) -> (CameraAiOutput, R)
    where
        F: FnOnce(&[u8]) -> R,
        S: FnOnce() -> Option<(u32, u32, Vec<u8>)> + Send,
        D: FnOnce() -> Option<(u32, u32, Vec<u16>, f32)> + Send,
    {
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w == 0 || h == 0 || frame.data.len() < w * h * 4 {
            let extra = post_eye(&frame.data);
            return (
                CameraAiOutput {
                    eye_bgra: frame.data.clone(),
                    rvm_mask: None,
                    depth_map: None,
                    depth_focus: self.depth_focus_ema,
                    face_masks: None,
                    face_geom: StudioFaceGeometry::default(),
                    telemetry: ProcessTelemetry {
                        neural_backend: self.neural_backend.clone(),
                        ..Default::default()
                    },
                },
                extra,
            );
        }

        let now = Instant::now();
        let dt = self
            .last_time
            .map(|t| now.duration_since(t).as_secs_f32())
            .unwrap_or(1.0 / 30.0)
            .clamp(1.0 / 120.0, 0.15);
        self.last_time = Some(now);

        let target_fade = if face.face_detected && config.eye_contact_enabled {
            1.0
        } else {
            0.0
        };
        let tau = if target_fade > self.effect_fade {
            0.12
        } else {
            0.16
        };
        let fade_alpha = 1.0 - (-dt / tau).exp();
        self.effect_fade += (target_fade - self.effect_fade) * fade_alpha;

        let wall_timer = StageTimer::start();
        let run_rvm = self.rvm.is_some()
            && (config.bg_mode != BackgroundMode::Off
                || config.relight_enabled
                || config.grooming_enabled
                || config.creative_filter != presence_pipeline::CreativeFilter::None
                || config.avatar_mode != presence_pipeline::AvatarMode::Off);
        let run_depth = config.bg_mode != BackgroundMode::Off
            || config.relight_enabled
            || matches!(
                config.creative_filter,
                presence_pipeline::CreativeFilter::NeonHalo
                    | presence_pipeline::CreativeFilter::GoldenSparkle
            );
        let run_parse = self.face_parsing.is_some() && config.needs_face_parsing();

        let face_mesh = &mut self.face_mesh;
        let gaze_est = &mut self.gaze_est;
        let stab_r = &mut self.stab_r;
        let stab_l = &mut self.stab_l;
        let filter_r = &mut self.filter_r;
        let filter_l = &mut self.filter_l;
        let gaze3d_filter = &mut self.gaze3d_filter;
        let blink_gate = &mut self.blink_gate;
        let prev_ear = &mut self.prev_ear;
        let effect_fade = self.effect_fade;
        let last_offset = &mut self.last_eye_offset_norm;
        let rvm = &mut self.rvm;
        let face_parsing = &mut self.face_parsing;

        let (eye_res, extra_res, rvm_res, ane_res, depth_res, parse_res) = std::thread::scope(|s| {
            let rvm_handle = s.spawn(move || {
                if !run_rvm {
                    return (None, 0.0f32);
                }
                let t = StageTimer::start();
                let mask = rvm
                    .as_mut()
                    .and_then(|engine| engine.segment_frame(frame, None).ok());
                (mask, t.elapsed_ms())
            });

            let ane_handle = s.spawn(move || {
                if !run_rvm {
                    return None;
                }
                ane_seg_fn()
            });

            let depth_handle = s.spawn(move || {
                if !run_depth {
                    return None;
                }
                depth_fn()
            });

            let parse_handle = s.spawn(move || {
                if !run_parse {
                    return (None, 0.0f32);
                }
                let t = StageTimer::start();
                let masks = face_parsing
                    .as_mut()
                    .and_then(|engine| engine.parse_frame(frame).ok());
                (masks, t.elapsed_ms())
            });

            let eye_out = run_eye_contact_pipeline(
                frame,
                face,
                config,
                dt,
                effect_fade,
                face_mesh,
                gaze_est,
                stab_r,
                stab_l,
                filter_r,
                filter_l,
                gaze3d_filter,
                blink_gate,
                prev_ear,
                last_offset,
            );

            // Overlaps VideoToolbox ML frame interpolation directly with ANE + Depth Anything V2 + RVM ResNet50 + BiSeNet!
            let extra = post_eye(&eye_out.0);
            let rvm_out = rvm_handle.join().unwrap_or((None, 0.0));
            let ane_out = ane_handle.join().unwrap_or(None);
            let depth_out = depth_handle.join().unwrap_or(None);
            let parse_out = parse_handle.join().unwrap_or((None, 0.0));
            (eye_out, extra, rvm_out, ane_out, depth_out, parse_out)
        });

        let (eye_bgra, gaze_ms, active_gaze_ang, gaze3d_deg, mut face_geom) = eye_res;
        face_geom.yaw_deg = face.yaw_deg;
        face_geom.pitch_deg = face.pitch_deg;
        face_geom.roll_deg = face.roll_deg;
        if !face_geom.valid && face.face_detected {
            // Graceful fallback oval from Vision face box when FaceMesh confidence is low
            face_geom.valid = true;
            face_geom.face_cx = face.face_bounds.x + face.face_bounds.width * 0.5;
            face_geom.face_cy = face.face_bounds.y + face.face_bounds.height * 0.48;
            face_geom.face_rx = (face.face_bounds.width * 0.48).clamp(0.04, 0.40);
            face_geom.face_ry = (face.face_bounds.height * 0.52).clamp(0.05, 0.45);
            face_geom.nose_x = face_geom.face_cx;
            face_geom.nose_y = face_geom.face_cy;
            face_geom.chin_x = face_geom.face_cx;
            face_geom.chin_y = (face.face_bounds.y + face.face_bounds.height * 0.96).clamp(0.0, 1.0);
            face_geom.mouth_l_x = (face_geom.face_cx - face_geom.face_rx * 0.36).clamp(0.0, 1.0);
            face_geom.mouth_r_x = (face_geom.face_cx + face_geom.face_rx * 0.36).clamp(0.0, 1.0);
            face_geom.mouth_l_y = (face_geom.face_cy + face_geom.face_ry * 0.42).clamp(0.0, 1.0);
            face_geom.mouth_r_y = face_geom.mouth_l_y;
            face_geom.eye_r_open = 1.0;
            face_geom.eye_l_open = 1.0;
        }

        // Compute smooth optical focus depth anchored to the tracked face center (nose/cheek median!)
        let (depth_map, depth_ms) = if let Some((dw, dh, dbuf, dms)) = depth_res {
            let fcx = if face_geom.valid { face_geom.face_cx } else { 0.5 };
            let fcy = if face_geom.valid { face_geom.face_cy } else { 0.42 };
            let z_sample = sample_face_focus_depth(&dbuf, dw as usize, dh as usize, fcx, fcy);
            if z_sample > 0.10 {
                let d_alpha = (1.0 - (-dt / 0.14).exp()).clamp(0.08, 0.55);
                self.depth_focus_ema += (z_sample - self.depth_focus_ema) * d_alpha;
            }
            (Some((dw, dh, dbuf)), dms)
        } else {
            (None, 0.0)
        };
        let depth_focus = self.depth_focus_ema;

        let (raw_rvm_mask, seg_ms) = rvm_res;
        // Triple-Engine 3D Consensus Matting: Apple ANE + RVM ResNet50 + Depth Anything V2 3D Z-Prior!
        let depth_ref = depth_map
            .as_ref()
            .map(|(dw, dh, dbuf)| (dbuf.as_slice(), *dw, *dh, depth_focus));
        let rvm_mask = match (raw_rvm_mask, ane_res) {
            (Some((rw, rh, rdata)), Some((aw, ah, adata))) => Some(
                RvmMattingEngine::fuse_with_ane_and_depth(
                    &rdata, rw, rh, &adata, aw, ah, depth_ref,
                ),
            ),
            (Some(r), None) => Some(r),
            (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let (face_masks, parse_ms) = parse_res;
        let ai_wall_ms = wall_timer.elapsed_ms();

        (
            CameraAiOutput {
                eye_bgra,
                rvm_mask,
                depth_map,
                depth_focus,
                face_masks,
                face_geom,
                telemetry: ProcessTelemetry {
                    gaze_ms,
                    seg_ms,
                    parse_ms,
                    depth_ms,
                    ai_wall_ms,
                    render_ms: 0.0,
                    active_gaze_ang,
                    gaze3d_deg,
                    gimbal_zoom: 1.0,
                    neural_backend: self.neural_backend.clone(),
                    last_eye_offset_norm: self.last_eye_offset_norm,
                },
            },
            extra_res,
        )
    }

    pub fn process_eye_contact_stage(
        &mut self,
        frame: &VideoFrame,
        face: &FaceTrackingResult,
        config: &StudioConfig,
    ) -> (Vec<u8>, ProcessTelemetry) {
        let mut cfg = config.clone();
        cfg.bg_mode = BackgroundMode::Off;
        let out = self.process_camera_stage(frame, face, &cfg);
        (out.eye_bgra, out.telemetry)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_eye_contact_pipeline(
    frame: &VideoFrame,
    face: &FaceTrackingResult,
    config: &StudioConfig,
    dt: f32,
    effect_fade: f32,
    face_mesh: &mut Option<FaceMeshEngine>,
    gaze_est: &mut Option<Gaze360Engine>,
    stab_r: &mut EyeLandmarkStabilizer,
    stab_l: &mut EyeLandmarkStabilizer,
    filter_r: &mut OneEuro2D,
    filter_l: &mut OneEuro2D,
    gaze3d_filter: &mut OneEuro2D,
    blink_gate: &mut f32,
    prev_ear: &mut f32,
    last_eye_offset_norm: &mut Option<[f32; 2]>,
) -> (Vec<u8>, f32, (f32, f32), Option<(f32, f32)>, StudioFaceGeometry) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let gaze_timer = StageTimer::start();
    let mut active_gaze_ang = (0.0f32, 0.0f32);
    let mut gaze3d_deg: Option<(f32, f32)> = None;
    let mut out_buf = frame.data[..w * h * 4].to_vec();
    let mut face_geom = StudioFaceGeometry::default();

    let need_mesh = face.face_detected && (effect_fade > 0.02 || config.needs_face_mesh());
    let (raw_r, raw_l) = if need_mesh {
        let from_mesh = face_mesh
            .as_mut()
            .and_then(|fm| fm.detect(frame, face.face_bounds, face.roll_deg).ok().flatten());
        if let Some(m) = from_mesh {
            face_geom = m.studio_geom;
            (Some(m.eye_r), Some(m.eye_l))
        } else if face_mesh.is_none() {
            // Only fall back to coarse Vision 6-pt eyes if MediaPipe model is absent;
            // NEVER switch back-and-forth mid-stream when a hand briefly occludes the face!
            extract_ordered_eyes(&frame.data, w, h, face)
        } else {
            (None, None)
        }
    } else {
        if !face.face_detected {
            stab_r.reset();
            stab_l.reset();
            filter_r.reset();
            filter_l.reset();
            gaze3d_filter.reset();
            *blink_gate = 1.0;
        }
        (None, None)
    };

    // Run Apple MobileOne-S0 Gaze360 3D Neural Gaze Estimator (~1.8 ms) when eye contact is active!
    if effect_fade > 0.02
        && face.face_detected
        && let Some(ge) = gaze_est.as_mut()
        && let Ok(est) = ge.estimate(frame, face.face_bounds)
    {
        let sm = gaze3d_filter.filter([est.pitch_deg, est.yaw_deg], dt);
        gaze3d_deg = Some((sm[0], sm[1]));
    }

    // Stabilize eye contour & iris landmarks in sub-pixel space (kills twitching/micro-jitter!)
    let eye_r = raw_r.as_ref().map(|e| stab_r.stabilize(e, dt));
    let eye_l = raw_l.as_ref().map(|e| stab_l.stabilize(e, dt));

    if let (Some(er), Some(el)) = (&eye_r, &eye_l) {
        let ox = ((er.iris.x - er.center.x) / er.eye_w + (el.iris.x - el.center.x) / el.eye_w) * 0.5;
        let oy = ((er.iris.y - er.center.y) / er.eye_w + (el.iris.y - el.center.y) / el.eye_w) * 0.5;
        *last_eye_offset_norm = Some([ox, oy]);
    }

    if effect_fade > 0.02
        && let (Some(er), Some(el)) = (&eye_r, &eye_l)
    {
        // Natural Intentional Engagement Gate:
        // Smoothly releases before blinks, when turning head away, OR when Gaze360 detects user
        // intentionally looking far off-screen / down at keyboard so gaze feels 100% human!
        let width_ratio = er.eye_w.min(el.eye_w) / er.eye_w.max(el.eye_w).max(1.0);
        let yaw_gate = smoothstep(width_ratio, 0.52, 0.74)
            * (1.0 - smoothstep(face.yaw_deg.abs(), 16.0, 26.0))
            * (1.0 - smoothstep(face.pitch_deg.abs(), 20.0, 30.0));

        let gaze_intent_gate = if let Some((gp, gy)) = gaze3d_deg {
            let gy_ok = 1.0 - smoothstep(gy.abs(), 20.0, 32.0);
            let gp_lo = smoothstep(gp, -36.0, -25.0);
            let gp_hi = 1.0 - smoothstep(gp, 14.0, 24.0);
            (gy_ok * gp_lo * gp_hi).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let cur_ear = er.ear.min(el.ear);
        let d_ear = (cur_ear - *prev_ear) / dt.max(0.01);
        *prev_ear = cur_ear;
        let open_target = if d_ear < -0.75 {
            0.0 // Instant pre-blink release as upper lid begins closing!
        } else {
            smoothstep(cur_ear, 0.16, 0.23)
        };
        let b_tau = if open_target < *blink_gate { 0.025 } else { 0.09 };
        *blink_gate += (open_target - *blink_gate) * (1.0 - (-dt / b_tau).exp());

        let engage = (effect_fade * yaw_gate * gaze_intent_gate * *blink_gate).clamp(0.0, 1.0);

        // Compute roll-invariant local iris deflection along each eye's true corner-to-corner axis
        let local_offset = |eye: &EyeGeometry| -> [f32; 2] {
            let ex_x = (eye.corner_right.x - eye.corner_left.x) / eye.eye_w.max(1.0);
            let ex_y = (eye.corner_right.y - eye.corner_left.y) / eye.eye_w.max(1.0);
            let ey_x = -ex_y;
            let ey_y = ex_x;
            let dx = eye.iris.x - eye.center.x;
            let dy = eye.iris.y - eye.center.y;
            [
                (dx * ex_x + dy * ex_y) / eye.eye_w.max(1.0),
                (dx * ey_x + dy * ey_y) / eye.eye_w.max(1.0),
            ]
        };
        let off_r = local_offset(er);
        let off_l = local_offset(el);
        let mean_ox = (off_r[0] + off_l[0]) * 0.5;
        let mean_oy = (off_r[1] + off_l[1]) * 0.5;

        let (raw_shift_x_norm, raw_shift_y_norm) = if let Some((g_pitch, g_yaw)) = gaze3d_deg {
            // FRONTIER 3D GAZE360-DRIVEN OPTICAL REDIRECTION:
            // Zero warp when already looking at the camera lens (|pitch| < 3.0°, |yaw| < 3.5°)!
            // Exact proportional optical lift when looking down at screen/Zoom/notes!
            let trim_pitch_deg = (config.eye_vertical_lift - 0.16) * 18.0;
            let eff_pitch = g_pitch - trim_pitch_deg;
            let pitch_err = soft_deadzone(eff_pitch, 3.0);

            let trim_yaw_deg = config.eye_horizontal_bias * 24.0;
            let eff_yaw = g_yaw - trim_yaw_deg;
            let yaw_err = soft_deadzone(eff_yaw, 3.5);

            // Fuse 75% Gaze360 true 3D angle + 25% 2D geometric centering (for rock-solid sub-pixel centering)
            let dead_2d_x = soft_deadzone(mean_ox - config.eye_horizontal_bias, 0.045);
            let sx_3d = (yaw_err * 0.0040).clamp(-0.085, 0.085);
            let sx_2d = (-dead_2d_x * 0.55).clamp(-0.06, 0.06);
            let sx = ((0.70 * sx_3d + 0.30 * sx_2d) * config.eye_contact_strength).clamp(-0.088, 0.088);

            // Looking down => g_pitch < 0 => pitch_err < 0 => shift_y < 0 (lifts iris cleanly UP toward camera!)
            let sy_3d = (pitch_err * 0.0046).clamp(-0.095, 0.065);
            let sy = (sy_3d * config.eye_contact_strength).clamp(-0.095, 0.065);
            (sx, sy)
        } else {
            // Fallback geometric centering if mobileone_s0_gaze.onnx is absent
            let err_x = mean_ox - config.eye_horizontal_bias;
            let dead_x = soft_deadzone(err_x, 0.042);
            let sx = (-dead_x * 0.65 * config.eye_contact_strength).clamp(-0.085, 0.085);

            let dead_y = soft_deadzone(mean_oy, 0.020);
            let sy = (-(config.eye_vertical_lift * 0.36 + dead_y * 0.65)
                * config.eye_contact_strength)
                .clamp(-0.095, 0.065);
            (sx, sy)
        };

        // Oculomotor One-Euro smoothing for biological eye-movement fluidity
        let sm_shift = filter_r.filter([raw_shift_x_norm * engage, raw_shift_y_norm * engage], dt);
        let _ = filter_l.filter([raw_shift_x_norm * engage, raw_shift_y_norm * engage], dt);

        // Per-eye anatomical clamp so iris never shifts past natural orbital bounds
        let clamp_shift_px = |eye: &EyeGeometry| -> [f32; 2] {
            let max_h = (eye.eye_w * 0.085).min(eye.iris_radius * 0.48);
            let max_v = (eye.eye_w * 0.080).min(eye.iris_radius * 0.44);
            [
                (sm_shift[0] * eye.eye_w).clamp(-max_h, max_h),
                (sm_shift[1] * eye.eye_w).clamp(-max_v, max_v * 0.7),
            ]
        };
        let shift_r = clamp_shift_px(er);
        let shift_l = clamp_shift_px(el);

        active_gaze_ang = gaze3d_deg.unwrap_or((-sm_shift[1] * 125.0, sm_shift[0] * 125.0));

        if engage > 0.03 {
            redirect_eye_optical(&mut out_buf, w, h, er, shift_r, engage);
            redirect_eye_optical(&mut out_buf, w, h, el, shift_l, engage);
        }

        if config.show_tracking_hud {
            let target_r = [er.iris.x + shift_r[0], er.iris.y + shift_r[1]];
            let target_l = [el.iris.x + shift_l[0], el.iris.y + shift_l[1]];
            draw_eye_hud(&mut out_buf, w, h, er, target_r);
            draw_eye_hud(&mut out_buf, w, h, el, target_l);
            draw_face_brackets(&mut out_buf, w, h, face.face_bounds);
        }
    } else if config.show_tracking_hud && face.face_detected {
        draw_face_brackets(&mut out_buf, w, h, face.face_bounds);
        if let Some(er) = &eye_r {
            draw_eye_hud(&mut out_buf, w, h, er, [er.center.x, er.center.y]);
        }
        if let Some(el) = &eye_l {
            draw_eye_hud(&mut out_buf, w, h, el, [el.center.x, el.center.y]);
        }
    }

    (out_buf, gaze_timer.elapsed_ms(), active_gaze_ang, gaze3d_deg, face_geom)
}

/// Samples median focal plane depth across a 5x5 patch centered on the user's face (nose/cheekbones).
fn sample_face_focus_depth(depth16: &[u16], dw: usize, dh: usize, fcx: f32, fcy: f32) -> f32 {
    if dw < 8 || dh < 8 || depth16.len() < dw * dh {
        return 0.72;
    }
    let cx = (fcx.clamp(0.08, 0.92) * (dw - 1) as f32).round() as isize;
    let cy = (fcy.clamp(0.08, 0.92) * (dh - 1) as f32).round() as isize;
    let step_x = (dw as isize / 40).max(2);
    let step_y = (dh as isize / 40).max(2);
    let mut samples = [0u16; 25];
    let mut k = 0usize;
    for dy in -2..=2 {
        let y = (cy + dy * step_y).clamp(0, (dh - 1) as isize) as usize;
        for dx in -2..=2 {
            let x = (cx + dx * step_x).clamp(0, (dw - 1) as isize) as usize;
            samples[k] = depth16[y * dw + x];
            k += 1;
        }
    }
    samples.sort_unstable();
    // 65th percentile locks solidly onto face/nose plane rather than background peeking past narrow face edge
    samples[16] as f32 / 65535.0
}

#[inline]
fn soft_deadzone(v: f32, dz: f32) -> f32 {
    let a = v.abs();
    if a <= dz {
        0.0
    } else {
        let excess = a - dz;
        let ramp = (excess / dz.max(1e-4)).clamp(0.0, 1.0);
        let smooth = ramp * ramp * (3.0 - 2.0 * ramp);
        v.signum() * excess * smooth
    }
}

fn extract_ordered_eyes(
    bgra: &[u8],
    w: usize,
    h: usize,
    face: &FaceTrackingResult,
) -> (Option<EyeGeometry>, Option<EyeGeometry>) {
    let mean_x = |pts: &[Point2D]| -> f32 {
        if pts.is_empty() {
            return 0.5;
        }
        pts.iter().map(|p| p.x).sum::<f32>() / pts.len() as f32
    };

    let mx_a = mean_x(&face.left_eye_contour);
    let mx_b = mean_x(&face.right_eye_contour);

    let (img_left_pts, img_left_pupil, img_right_pts, img_right_pupil) = if mx_a <= mx_b {
        (
            &face.left_eye_contour,
            face.left_pupil,
            &face.right_eye_contour,
            face.right_pupil,
        )
    } else {
        (
            &face.right_eye_contour,
            face.right_pupil,
            &face.left_eye_contour,
            face.left_pupil,
        )
    };

    let eye_r = analyze_eye(bgra, w, h, img_left_pts, img_left_pupil, true);
    let eye_l = analyze_eye(bgra, w, h, img_right_pts, img_right_pupil, false);
    (eye_r, eye_l)
}

fn draw_eye_hud(buf: &mut [u8], w: usize, h: usize, eye: &EyeGeometry, target: [f32; 2]) {
    for p in &eye.contour {
        draw_dot(buf, w, h, p.x, p.y, 1, [0x5c, 0xa5, 0x3b, 0xff]);
    }
    draw_dot(buf, w, h, eye.iris.x, eye.iris.y, 3, [0xff, 0xe0, 0x00, 0xff]);
    draw_dot(buf, w, h, target[0], target[1], 2, [0xf2, 0x65, 0xff, 0xff]);
}

fn draw_face_brackets(buf: &mut [u8], w: usize, h: usize, b: BoundingBox) {
    let x0 = (b.x * w as f32).clamp(0.0, (w - 1) as f32) as usize;
    let y0 = (b.y * h as f32).clamp(0.0, (h - 1) as f32) as usize;
    let x1 = ((b.x + b.width) * w as f32).clamp(0.0, (w - 1) as f32) as usize;
    let y1 = ((b.y + b.height) * h as f32).clamp(0.0, (h - 1) as f32) as usize;
    let len = ((x1.saturating_sub(x0)) / 6).clamp(12, 32);
    let color = [0xf2, 0x65, 0x58, 0xff];

    for i in 0..len {
        put_px(buf, w, h, x0 + i, y0, color);
        put_px(buf, w, h, x0, y0 + i, color);
        put_px(buf, w, h, x1.saturating_sub(i), y0, color);
        put_px(buf, w, h, x1, y0 + i, color);
        put_px(buf, w, h, x0 + i, y1, color);
        put_px(buf, w, h, x0, y1.saturating_sub(i), color);
        put_px(buf, w, h, x1.saturating_sub(i), y1, color);
        put_px(buf, w, h, x1, y1.saturating_sub(i), color);
    }
}

fn draw_dot(buf: &mut [u8], w: usize, h: usize, cx: f32, cy: f32, r: isize, bgra: [u8; 4]) {
    let ix = cx.round() as isize;
    let iy = cy.round() as isize;
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r {
                let x = ix + dx;
                let y = iy + dy;
                if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                    put_px(buf, w, h, x as usize, y as usize, bgra);
                }
            }
        }
    }
}

#[inline]
fn put_px(buf: &mut [u8], w: usize, h: usize, x: usize, y: usize, bgra: [u8; 4]) {
    if x < w && y < h {
        let idx = (y * w + x) * 4;
        buf[idx..idx + 4].copy_from_slice(&bgra);
    }
}

#[inline]
pub fn sample_bilinear_bgra(src: &[u8], w: usize, h: usize, sx: f32, sy: f32, out: &mut [u8]) {
    let x0 = (sx.floor() as usize).min(w - 1);
    let y0 = (sy.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;

    let i00 = (y0 * w + x0) * 4;
    let i10 = (y0 * w + x1) * 4;
    let i01 = (y1 * w + x0) * 4;
    let i11 = (y1 * w + x1) * 4;

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    for c in 0..4 {
        let val = src[i00 + c] as f32 * w00
            + src[i10 + c] as f32 * w10
            + src[i01 + c] as f32 * w01
            + src[i11 + c] as f32 * w11;
        out[c] = val.round().clamp(0.0, 255.0) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use presence_pipeline::HairColorPreset;

    #[test]
    fn sota_parallel_eye_contact_rvm_and_bisenet_pipeline_test() {
        let mut proc = StudioProcessor::new();
        assert!(proc.has_face_mesh(), "MediaPipe 478-pt FaceMesh should load");
        assert!(proc.has_rvm_matting(), "RVM ResNet50 recurrent matting should load");
        assert!(proc.has_face_parsing(), "BiSeNet 19-class face parsing should load");
        println!("Unified SOTA AI Stack: {}", proc.neural_backend);

        let frame = VideoFrame {
            width: 1920,
            height: 1080,
            data: vec![135u8; 1920 * 1080 * 4],
            captured_at: Instant::now(),
        };
        let face = FaceTrackingResult {
            face_detected: true,
            face_bounds: BoundingBox {
                x: 0.35,
                y: 0.22,
                width: 0.30,
                height: 0.45,
            },
            ..Default::default()
        };
        let mut cfg = StudioConfig::default();
        cfg.hair_style = HairColorPreset::ElectricIndigo;

        let _ = proc.process_camera_stage(&frame, &face, &cfg);
        let out = proc.process_camera_stage(&frame, &face, &cfg);
        println!(
            "3-Way Parallel AI Stage: wall={:.2}ms (gaze={:.2}ms, rvm={:.2}ms, bisenet={:.2}ms)",
            out.telemetry.ai_wall_ms, out.telemetry.gaze_ms, out.telemetry.seg_ms, out.telemetry.parse_ms
        );
        assert!(out.rvm_mask.is_some());
        assert!(out.face_masks.is_some());
        assert!(out.face_geom.valid);
    }
}
