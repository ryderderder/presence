use presence_pipeline::VideoFrame;
use serde::{Deserialize, Serialize};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::path::{Path, PathBuf};
use std::time::Instant;
use thiserror::Error;

pub const MAX_EYE_POINTS: usize = 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraDevice {
    pub id: String,
    pub name: String,
    pub is_continuity_camera: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraPermission {
    NotDetermined,
    Authorized,
    Denied,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RawPoint2D {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct RawFaceData {
    pub face_detected: bool,
    pub face_x: f32,
    pub face_y: f32,
    pub face_w: f32,
    pub face_h: f32,
    pub left_eye_pts: [RawPoint2D; MAX_EYE_POINTS],
    pub left_eye_count: usize,
    pub right_eye_pts: [RawPoint2D; MAX_EYE_POINTS],
    pub right_eye_count: usize,
    pub left_pupil: RawPoint2D,
    pub has_left_pupil: bool,
    pub right_pupil: RawPoint2D,
    pub has_right_pupil: bool,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub ai_ms: f32,
    pub seg_ms: f32,
}

impl Default for RawFaceData {
    fn default() -> Self {
        Self {
            face_detected: false,
            face_x: 0.0,
            face_y: 0.0,
            face_w: 0.0,
            face_h: 0.0,
            left_eye_pts: [RawPoint2D::default(); MAX_EYE_POINTS],
            left_eye_count: 0,
            right_eye_pts: [RawPoint2D::default(); MAX_EYE_POINTS],
            right_eye_count: 0,
            left_pupil: RawPoint2D::default(),
            has_left_pupil: false,
            right_pupil: RawPoint2D::default(),
            has_right_pupil: false,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            ai_ms: 0.0,
            seg_ms: 0.0,
        }
    }
}

/// Soft 8-bit foreground alpha matte returned by Apple Vision on the Neural Engine.
#[derive(Debug, Clone)]
pub struct PersonMask {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub frame: VideoFrame,
    pub mask: Option<PersonMask>,
    pub capture_ms: f32,
    pub source_fps: f32,
    pub face: RawFaceData,
    pub hw_exposure_supported: bool,
    pub hw_wb_lock_supported: bool,
}

#[derive(Debug, Error)]
pub enum CaptureError {
    #[error("no camera devices found")]
    NoDevices,
    #[error("camera permission denied by macOS")]
    PermissionDenied,
    #[error("failed to start capture session: {0}")]
    SessionError(String),
}

#[cfg(target_os = "macos")]
mod ffi {
    use super::MAX_EYE_POINTS;
    use std::os::raw::{c_char, c_void};

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct PresencePoint2D {
        pub x: f32,
        pub y: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct PresenceFaceData {
        pub face_detected: bool,
        pub face_x: f32,
        pub face_y: f32,
        pub face_w: f32,
        pub face_h: f32,
        pub left_eye_pts: [PresencePoint2D; MAX_EYE_POINTS],
        pub left_eye_count: u32,
        pub right_eye_pts: [PresencePoint2D; MAX_EYE_POINTS],
        pub right_eye_count: u32,
        pub left_pupil: PresencePoint2D,
        pub has_left_pupil: bool,
        pub right_pupil: PresencePoint2D,
        pub has_right_pupil: bool,
        pub yaw_deg: f32,
        pub pitch_deg: f32,
        pub roll_deg: f32,
        pub ai_ms: f32,
        pub seg_ms: f32,
    }

    impl Default for PresenceFaceData {
        fn default() -> Self {
            Self {
                face_detected: false,
                face_x: 0.0,
                face_y: 0.0,
                face_w: 0.0,
                face_h: 0.0,
                left_eye_pts: [PresencePoint2D::default(); MAX_EYE_POINTS],
                left_eye_count: 0,
                right_eye_pts: [PresencePoint2D::default(); MAX_EYE_POINTS],
                right_eye_count: 0,
                left_pupil: PresencePoint2D::default(),
                has_left_pupil: false,
                right_pupil: PresencePoint2D::default(),
                has_right_pupil: false,
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ai_ms: 0.0,
                seg_ms: 0.0,
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct PresenceFrameHeader {
        pub width: u32,
        pub height: u32,
        pub mask_width: u32,
        pub mask_height: u32,
        pub frame_seq: u64,
        pub capture_ms: f32,
        pub source_fps: f32,
        pub face: PresenceFaceData,
        pub permission_status: i32,
        pub hw_exposure_supported: bool,
        pub hw_wb_lock_supported: bool,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct PresenceCameraInfo {
        pub id: [c_char; 256],
        pub name: [c_char; 256],
        pub is_continuity: bool,
    }

    impl Default for PresenceCameraInfo {
        fn default() -> Self {
            Self {
                id: [0; 256],
                name: [0; 256],
                is_continuity: false,
            }
        }
    }

    unsafe extern "C" {
        pub fn presence_list_cameras(out_list: *mut PresenceCameraInfo, max_count: u32) -> u32;
        pub fn presence_camera_start(device_id: *const c_char);
        pub fn presence_camera_stop();
        pub fn presence_camera_set_hardware(lock_exposure: bool, lock_wb: bool);
        pub fn presence_camera_set_segmentation(enabled: bool, accurate: bool);
        pub fn presence_camera_poll_frame(
            last_seq: u64,
            out_header: *mut PresenceFrameHeader,
            out_buffer: *mut u8,
            buffer_capacity: u32,
            out_mask: *mut u8,
            mask_capacity: u32,
        ) -> bool;

        pub fn presence_pick_media_file(out_path: *mut c_char, buf_len: u32) -> bool;
        pub fn presence_pick_reference_photo(out_path: *mut c_char, buf_len: u32) -> bool;
        pub fn presence_pick_avatar_file(out_path: *mut c_char, buf_len: u32) -> bool;
        pub fn presence_pick_lut_file(out_path: *mut c_char, buf_len: u32) -> bool;
        pub fn presence_video_open(path: *const c_char) -> *mut c_void;
        pub fn presence_video_poll_frame(
            handle: *mut c_void,
            out_bgra: *mut u8,
            capacity: u32,
            out_w: *mut u32,
            out_h: *mut u32,
        ) -> bool;
        pub fn presence_video_close(handle: *mut c_void);

        pub fn presence_recorder_start(
            output_path: *const c_char,
            width: u32,
            height: u32,
            fps: u32,
        ) -> *mut c_void;
        pub fn presence_recorder_append_bgra(
            handle: *mut c_void,
            bgra: *const u8,
            width: u32,
            height: u32,
            pts_sec: f64,
        ) -> bool;
        pub fn presence_recorder_finish(handle: *mut c_void) -> bool;

        pub fn presence_menubar_init();
        pub fn presence_menubar_set_status(text: *const c_char);
        pub fn presence_window_hide_quiet_mode();
        pub fn presence_menubar_poll_actions() -> u32;

        pub fn presence_secondary_camera_start(device_id: *const c_char);
        pub fn presence_secondary_camera_stop();
        pub fn presence_secondary_camera_poll(
            io_seq: *mut u64,
            out_bgra: *mut u8,
            capacity: u32,
            out_w: *mut u32,
            out_h: *mut u32,
        ) -> bool;

        pub fn presence_vision_segment_bgra(
            bgra: *const u8,
            w: u32,
            h: u32,
            accurate: bool,
            out_mask: *mut u8,
            mask_capacity: u32,
            out_mw: *mut u32,
            out_mh: *mut u32,
        ) -> bool;

        pub fn presence_depth_create(mlpackage_path: *const c_char) -> *mut c_void;
        pub fn presence_depth_estimate(
            handle: *mut c_void,
            bgra: *const u8,
            w: u32,
            h: u32,
            out_depth16: *mut u16,
            max_capacity: u32,
            out_w: *mut u32,
            out_h: *mut u32,
            out_ms: *mut f32,
        ) -> bool;
        pub fn presence_depth_reset(handle: *mut c_void);
        pub fn presence_depth_destroy(handle: *mut c_void);
    }
}

/// Native Apple Silicon CoreML Depth Anything V2 (Small FP16) 3D monocular depth engine.
/// Compiles `.mlpackage` directly on-device via CoreML.framework (zero Xcode), caches the compiled
/// `.mlmodelc` in `~/Library/Caches/Presence/CoreML/`, and runs 518x392 dense 3D depth on the
/// Apple Neural Engine in ~25 ms for true physical Z-depth DSLR bokeh, 3D PBR relighting, and AR occlusion.
pub struct DepthAnythingEngine {
    #[cfg(target_os = "macos")]
    handle: *mut c_void,
    scratch: Vec<u16>,
}

#[cfg(target_os = "macos")]
unsafe impl Send for DepthAnythingEngine {}

impl DepthAnythingEngine {
    pub fn load_default() -> Option<Self> {
        let path = find_depth_mlpackage()?;
        Self::load_from_path(&path)
    }

    pub fn load_from_path(path: &Path) -> Option<Self> {
        #[cfg(target_os = "macos")]
        {
            let cpath = CString::new(path.to_string_lossy().as_bytes()).ok()?;
            let handle = unsafe { ffi::presence_depth_create(cpath.as_ptr()) };
            if handle.is_null() {
                None
            } else {
                Some(Self {
                    handle,
                    scratch: vec![0u16; 1024 * 1024],
                })
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = path;
            None
        }
    }

    /// Runs Depth Anything V2 on the Apple Neural Engine and returns `(depth_w, depth_h, depth_u16, ms)`.
    /// Values are normalized 16-bit relative disparity: `65535` = closest to lens, `0` = farthest back wall.
    pub fn estimate_depth(
        &mut self,
        bgra: &[u8],
        w: u32,
        h: u32,
    ) -> Option<(u32, u32, Vec<u16>, f32)> {
        if w == 0 || h == 0 || bgra.len() < (w * h * 4) as usize {
            return None;
        }
        #[cfg(target_os = "macos")]
        {
            let mut dw = 0u32;
            let mut dh = 0u32;
            let mut ms = 0.0f32;
            let ok = unsafe {
                ffi::presence_depth_estimate(
                    self.handle,
                    bgra.as_ptr(),
                    w,
                    h,
                    self.scratch.as_mut_ptr(),
                    self.scratch.len() as u32,
                    &mut dw,
                    &mut dh,
                    &mut ms,
                )
            };
            if ok && dw > 0 && dh > 0 {
                let len = (dw * dh) as usize;
                Some((dw, dh, self.scratch[..len].to_vec(), ms))
            } else {
                None
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }

    pub fn reset(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe {
            if !self.handle.is_null() {
                ffi::presence_depth_reset(self.handle);
            }
        }
    }
}

impl Drop for DepthAnythingEngine {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe {
            if !self.handle.is_null() {
                ffi::presence_depth_destroy(self.handle);
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

fn find_depth_mlpackage() -> Option<PathBuf> {
    let name = "DepthAnythingV2SmallF16.mlpackage";
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("../Resources/models").join(name));
        candidates.push(dir.join("models").join(name));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("models").join(name));
        candidates.push(cwd.join("../../models").join(name));
    }
    candidates.push(PathBuf::from(
        "/Users/rywo/.gemini/antigravity/scratch/presence/models",
    ).join(name));
    candidates.into_iter().find(|p| p.exists())
}

/// Runs Apple Neural Engine `VNGeneratePersonSegmentationRequest` synchronously on the exact frame
/// (zero async lag! ~11.7ms on M3 Max ANE for Balanced 512x384, zero CPU/GPU contention).
pub fn segment_person_ane(bgra: &[u8], w: u32, h: u32, accurate: bool) -> Option<(u32, u32, Vec<u8>)> {
    if w == 0 || h == 0 || bgra.len() < (w * h * 4) as usize {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        let cap = if accurate { 2560 * 2048 } else { 1024 * 1024 };
        let mut buf = vec![0u8; cap];
        let mut mw = 0u32;
        let mut mh = 0u32;
        let ok = unsafe {
            ffi::presence_vision_segment_bgra(
                bgra.as_ptr(),
                w,
                h,
                accurate,
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut mw,
                &mut mh,
            )
        };
        if ok && mw > 0 && mh > 0 {
            buf.truncate((mw * mh) as usize);
            Some((mw, mh, buf))
        } else {
            None
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = accurate;
        None
    }
}

/// Opens the native macOS file picker filtered to supported background media types
/// (PNG, JPG, WebP, GIF, MP4, MOV, M4V).
pub fn pick_background_media_file() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        pick_via_fn(ffi::presence_pick_media_file)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Opens the native macOS file picker for Reference-Photo Look Transfer (PNG, JPG, WebP).
pub fn pick_reference_photo_file() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        pick_via_fn(ffi::presence_pick_reference_photo)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Opens the native macOS file picker for 3D VTuber Avatars (.vrm, .glb).
pub fn pick_avatar_vrm_file() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        pick_via_fn(ffi::presence_pick_avatar_file)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Opens the native macOS file picker for Cinema 3D LUTs (.cube).
pub fn pick_lut_cube_file() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        pick_via_fn(ffi::presence_pick_lut_file)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
fn pick_via_fn(f: unsafe extern "C" fn(*mut c_char, u32) -> bool) -> Option<PathBuf> {
    let mut buf = [0 as c_char; 2048];
    let ok = unsafe { f(buf.as_mut_ptr(), buf.len() as u32) };
    if ok {
        let s = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        if !s.is_empty() {
            return Some(PathBuf::from(s));
        }
    }
    None
}

/// Hardware-accelerated macOS AVAssetWriter H.264 MP4 studio video recorder.
pub struct HardwareVideoRecorder {
    handle: *mut c_void,
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    started_at: Instant,
    finished: bool,
}

unsafe impl Send for HardwareVideoRecorder {}

impl HardwareVideoRecorder {
    pub fn start(path: PathBuf, width: u32, height: u32, fps: u32) -> Result<Self, String> {
        #[cfg(target_os = "macos")]
        {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let c_path = CString::new(path.to_string_lossy().as_bytes())
                .map_err(|_| "invalid recording path".to_string())?;
            let handle = unsafe { ffi::presence_recorder_start(c_path.as_ptr(), width, height, fps) };
            if handle.is_null() {
                return Err("AVAssetWriter failed to start hardware MP4 recording".into());
            }
            Ok(Self {
                handle,
                path,
                width,
                height,
                started_at: Instant::now(),
                finished: false,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (path, width, height, fps);
            Err("Hardware video recording is macOS-only".into())
        }
    }

    pub fn elapsed_secs(&self) -> f64 {
        self.started_at.elapsed().as_secs_f64()
    }

    pub fn append_bgra(&mut self, bgra: &[u8], width: u32, height: u32) -> bool {
        if self.finished || width != self.width || height != self.height {
            return false;
        }
        if bgra.len() < (width * height * 4) as usize {
            return false;
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_recorder_append_bgra(
                self.handle,
                bgra.as_ptr(),
                width,
                height,
                self.elapsed_secs(),
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    pub fn finish(mut self) -> Result<PathBuf, String> {
        self.finished = true;
        #[cfg(target_os = "macos")]
        {
            let ok = unsafe { ffi::presence_recorder_finish(self.handle) };
            self.handle = std::ptr::null_mut();
            if ok {
                Ok(self.path.clone())
            } else {
                Err("MP4 recording finalization failed".into())
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err("unsupported".into())
        }
    }
}

impl Drop for HardwareVideoRecorder {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if !self.finished && !self.handle.is_null() {
            self.finished = true;
            unsafe {
                let _ = ffi::presence_recorder_finish(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Pending actions clicked by the user in the native macOS Menu Bar status item.
#[derive(Debug, Clone, Copy, Default)]
pub struct MenuBarActions {
    pub toggle_eye_contact: bool,
    pub toggle_background: bool,
    pub toggle_step_away: bool,
    pub toggle_recording: bool,
    pub toggle_broadcast: bool,
}

/// Quiet macOS menu bar status item (`NSStatusItem`) for running Presence in the background.
pub struct MacMenuBar;

impl MacMenuBar {
    pub fn init() {
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_menubar_init();
        }
    }

    pub fn set_status(text: &str) {
        #[cfg(target_os = "macos")]
        if let Ok(c) = CString::new(text) {
            unsafe {
                ffi::presence_menubar_set_status(c.as_ptr());
            }
        }
    }

    pub fn hide_to_quiet_mode() {
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_window_hide_quiet_mode();
        }
    }

    pub fn poll_actions() -> MenuBarActions {
        #[cfg(target_os = "macos")]
        let bits = unsafe { ffi::presence_menubar_poll_actions() };
        #[cfg(not(target_os = "macos"))]
        let bits = 0u32;
        MenuBarActions {
            toggle_eye_contact: (bits & (1 << 0)) != 0,
            toggle_background: (bits & (1 << 1)) != 0,
            toggle_step_away: (bits & (1 << 2)) != 0,
            toggle_recording: (bits & (1 << 3)) != 0,
            toggle_broadcast: (bits & (1 << 4)) != 0,
        }
    }
}

/// Simultaneous secondary camera session for Picture-in-Picture (e.g. FaceTime + iPhone Continuity / Desk-View).
pub struct SecondaryCameraSession {
    last_seq: u64,
    scratch: Vec<u8>,
    running: bool,
}

impl SecondaryCameraSession {
    pub fn new() -> Self {
        Self {
            last_seq: 0,
            scratch: vec![0u8; 1280 * 720 * 4],
            running: false,
        }
    }

    pub fn start(&mut self, device_id: Option<&str>) {
        self.last_seq = 0;
        self.running = true;
        #[cfg(target_os = "macos")]
        {
            if let Some(id) = device_id
                && let Ok(c_id) = CString::new(id)
            {
                unsafe { ffi::presence_secondary_camera_start(c_id.as_ptr()) };
                return;
            }
            unsafe { ffi::presence_secondary_camera_start(std::ptr::null()) };
        }
    }

    pub fn stop(&mut self) {
        if !self.running {
            return;
        }
        self.running = false;
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_secondary_camera_stop();
        }
    }

    pub fn is_running(&self) -> bool {
        self.running
    }

    pub fn poll_frame(&mut self) -> Option<(u32, u32, &[u8])> {
        if !self.running {
            return None;
        }
        #[cfg(target_os = "macos")]
        {
            let mut w = 0u32;
            let mut h = 0u32;
            let ok = unsafe {
                ffi::presence_secondary_camera_poll(
                    &mut self.last_seq,
                    self.scratch.as_mut_ptr(),
                    self.scratch.len() as u32,
                    &mut w,
                    &mut h,
                )
            };
            if ok && w > 0 && h > 0 {
                let len = (w * h * 4) as usize;
                Some((w, h, &self.scratch[..len]))
            } else {
                None
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }
}

impl Default for SecondaryCameraSession {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SecondaryCameraSession {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Native hardware-decoded looping video background player (AVFoundation / VideoToolbox).
pub struct LoopingVideoDecoder {
    handle: *mut c_void,
    scratch: Vec<u8>,
}

unsafe impl Send for LoopingVideoDecoder {}

impl LoopingVideoDecoder {
    pub fn open(path: &Path) -> Option<Self> {
        #[cfg(target_os = "macos")]
        {
            let c_path = CString::new(path.to_string_lossy().as_bytes()).ok()?;
            let handle = unsafe { ffi::presence_video_open(c_path.as_ptr()) };
            if handle.is_null() {
                return None;
            }
            Some(Self {
                handle,
                scratch: vec![0u8; 3840 * 2160 * 4],
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = path;
            None
        }
    }

    pub fn poll_frame(&mut self) -> Option<(u32, u32, &[u8])> {
        #[cfg(target_os = "macos")]
        {
            let mut w = 0u32;
            let mut h = 0u32;
            let ok = unsafe {
                ffi::presence_video_poll_frame(
                    self.handle,
                    self.scratch.as_mut_ptr(),
                    self.scratch.len() as u32,
                    &mut w,
                    &mut h,
                )
            };
            if ok && w > 0 && h > 0 {
                let len = (w * h * 4) as usize;
                Some((w, h, &self.scratch[..len]))
            } else {
                None
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }
}

impl Drop for LoopingVideoDecoder {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_video_close(self.handle);
        }
    }
}

pub struct MacCaptureSession {
    last_seq: u64,
    scratch: Vec<u8>,
    mask_scratch: Vec<u8>,
    pub permission: CameraPermission,
    pub hw_exposure_supported: bool,
    pub hw_wb_lock_supported: bool,
    last_hw_lock_exp: bool,
    last_hw_lock_wb: bool,
    last_seg_enabled: bool,
    last_seg_accurate: bool,
}

impl MacCaptureSession {
    pub fn new() -> Self {
        Self {
            last_seq: 0,
            scratch: vec![0u8; 3840 * 2160 * 4],
            mask_scratch: vec![0u8; 3840 * 2160],
            permission: CameraPermission::NotDetermined,
            hw_exposure_supported: false,
            hw_wb_lock_supported: false,
            last_hw_lock_exp: false,
            last_hw_lock_wb: false,
            last_seg_enabled: false,
            last_seg_accurate: false,
        }
    }

    pub fn list_devices() -> Vec<CameraDevice> {
        #[cfg(target_os = "macos")]
        {
            let mut raw = [ffi::PresenceCameraInfo::default(); 16];
            let count = unsafe { ffi::presence_list_cameras(raw.as_mut_ptr(), raw.len() as u32) };
            (0..count as usize)
                .map(|i| {
                    let id = unsafe { CStr::from_ptr(raw[i].id.as_ptr()) }
                        .to_string_lossy()
                        .into_owned();
                    let name = unsafe { CStr::from_ptr(raw[i].name.as_ptr()) }
                        .to_string_lossy()
                        .into_owned();
                    CameraDevice {
                        id,
                        name,
                        is_continuity_camera: raw[i].is_continuity,
                    }
                })
                .collect()
        }
        #[cfg(not(target_os = "macos"))]
        {
            Vec::new()
        }
    }

    pub fn start(&mut self, device_id: Option<&str>) {
        self.last_seq = 0;
        #[cfg(target_os = "macos")]
        {
            if let Some(id) = device_id
                && let Ok(c_id) = CString::new(id)
            {
                unsafe { ffi::presence_camera_start(c_id.as_ptr()) };
                return;
            }
            unsafe { ffi::presence_camera_start(std::ptr::null()) };
        }
    }

    pub fn stop(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_camera_stop();
        }
    }

    pub fn sync_hardware_controls(&mut self, lock_exposure: bool, lock_wb: bool) {
        if lock_exposure == self.last_hw_lock_exp && lock_wb == self.last_hw_lock_wb {
            return;
        }
        self.last_hw_lock_exp = lock_exposure;
        self.last_hw_lock_wb = lock_wb;
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_camera_set_hardware(lock_exposure, lock_wb);
        }
    }

    pub fn sync_segmentation(&mut self, enabled: bool, accurate: bool) {
        if enabled == self.last_seg_enabled && accurate == self.last_seg_accurate {
            return;
        }
        self.last_seg_enabled = enabled;
        self.last_seg_accurate = accurate;
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_camera_set_segmentation(enabled, accurate);
        }
    }

    pub fn poll_frame(&mut self) -> Option<CapturedFrame> {
        #[cfg(target_os = "macos")]
        {
            let mut header = ffi::PresenceFrameHeader::default();
            let got_frame = unsafe {
                ffi::presence_camera_poll_frame(
                    self.last_seq,
                    &mut header,
                    self.scratch.as_mut_ptr(),
                    self.scratch.len() as u32,
                    self.mask_scratch.as_mut_ptr(),
                    self.mask_scratch.len() as u32,
                )
            };
            self.permission = match header.permission_status {
                1 => CameraPermission::Authorized,
                2 => CameraPermission::Denied,
                _ => CameraPermission::NotDetermined,
            };
            self.hw_exposure_supported = header.hw_exposure_supported;
            self.hw_wb_lock_supported = header.hw_wb_lock_supported;

            if !got_frame {
                return None;
            }
            self.last_seq = header.frame_seq;
            let len = (header.width * header.height * 4) as usize;
            let mask = if header.mask_width > 0 && header.mask_height > 0 {
                let mlen = (header.mask_width * header.mask_height) as usize;
                Some(PersonMask {
                    width: header.mask_width,
                    height: header.mask_height,
                    data: self.mask_scratch[..mlen].to_vec(),
                })
            } else {
                None
            };

            let f = header.face;
            let mut left_pts = [RawPoint2D::default(); MAX_EYE_POINTS];
            let mut right_pts = [RawPoint2D::default(); MAX_EYE_POINTS];
            let lc = (f.left_eye_count as usize).min(MAX_EYE_POINTS);
            let rc = (f.right_eye_count as usize).min(MAX_EYE_POINTS);
            for i in 0..lc {
                left_pts[i] = RawPoint2D {
                    x: f.left_eye_pts[i].x,
                    y: f.left_eye_pts[i].y,
                };
            }
            for i in 0..rc {
                right_pts[i] = RawPoint2D {
                    x: f.right_eye_pts[i].x,
                    y: f.right_eye_pts[i].y,
                };
            }

            Some(CapturedFrame {
                frame: VideoFrame {
                    width: header.width,
                    height: header.height,
                    data: self.scratch[..len].to_vec(),
                    captured_at: Instant::now(),
                },
                mask,
                capture_ms: header.capture_ms,
                source_fps: header.source_fps.max(1.0),
                face: RawFaceData {
                    face_detected: f.face_detected,
                    face_x: f.face_x,
                    face_y: f.face_y,
                    face_w: f.face_w,
                    face_h: f.face_h,
                    left_eye_pts: left_pts,
                    left_eye_count: lc,
                    right_eye_pts: right_pts,
                    right_eye_count: rc,
                    left_pupil: RawPoint2D {
                        x: f.left_pupil.x,
                        y: f.left_pupil.y,
                    },
                    has_left_pupil: f.has_left_pupil,
                    right_pupil: RawPoint2D {
                        x: f.right_pupil.x,
                        y: f.right_pupil.y,
                    },
                    has_right_pupil: f.has_right_pupil,
                    yaw_deg: f.yaw_deg,
                    pitch_deg: f.pitch_deg,
                    roll_deg: f.roll_deg,
                    ai_ms: f.ai_ms,
                    seg_ms: f.seg_ms,
                },
                hw_exposure_supported: header.hw_exposure_supported,
                hw_wb_lock_supported: header.hw_wb_lock_supported,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }
}

impl Default for MacCaptureSession {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for MacCaptureSession {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_avassetwriter_records_valid_mp4() {
        let out_path = PathBuf::from("/tmp/presence_hw_record_unit_test.mp4");
        let w = 640u32;
        let h = 360u32;
        let mut rec = HardwareVideoRecorder::start(out_path.clone(), w, h, 60)
            .expect("AVAssetWriter hardware H.264 recorder should start");

        let mut frame = vec![0u8; (w * h * 4) as usize];
        for i in 0..12u8 {
            for px in frame.chunks_exact_mut(4) {
                px[0] = 40 + i * 10;
                px[1] = 110;
                px[2] = 200u8.saturating_sub(i * 10);
                px[3] = 255;
            }
            assert!(rec.append_bgra(&frame, w, h), "frame {i} should append cleanly");
            std::thread::sleep(std::time::Duration::from_millis(18));
        }

        let saved = rec.finish().expect("MP4 recording should finalize cleanly");
        let meta = std::fs::metadata(&saved).expect("MP4 file should exist");
        println!("Hardware VideoToolbox H.264 MP4 test size: {} bytes", meta.len());
        assert!(meta.len() > 2048, "MP4 should contain encoded video frames");
        let _ = std::fs::remove_file(&saved);
    }

    #[test]
    fn coreml_depth_anything_v2_ane_inference() {
        let mut engine = DepthAnythingEngine::load_default()
            .expect("DepthAnythingV2SmallF16.mlpackage should compile and load on ANE");
        let w = 1280u32;
        let h = 720u32;
        let mut bgra = vec![90u8; (w * h * 4) as usize];
        // Synthetic bright foreground oval in center
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 / w as f32) - 0.5;
                let dy = (y as f32 / h as f32) - 0.45;
                if dx * dx * 8.0 + dy * dy * 4.0 < 0.25 {
                    let i = ((y * w + x) * 4) as usize;
                    bgra[i] = 175;
                    bgra[i + 1] = 195;
                    bgra[i + 2] = 225;
                    bgra[i + 3] = 255;
                }
            }
        }
        let _ = engine.estimate_depth(&bgra, w, h);
        let (dw, dh, depth16, ms) = engine
            .estimate_depth(&bgra, w, h)
            .expect("Depth Anything V2 should return valid 16-bit depth map");
        println!("CoreML Depth Anything V2 ANE: {}x{} in {:.2} ms", dw, dh, ms);
        assert!(dw >= 256 && dh >= 256);
        assert_eq!(depth16.len(), (dw * dh) as usize);
        let mn = *depth16.iter().min().unwrap();
        let mx = *depth16.iter().max().unwrap();
        assert!(mx > mn, "Depth map should have real dynamic range (min={mn}, max={mx})");
    }
}
