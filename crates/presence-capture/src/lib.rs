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
        pub fn presence_video_open(path: *const c_char) -> *mut c_void;
        pub fn presence_video_poll_frame(
            handle: *mut c_void,
            out_bgra: *mut u8,
            capacity: u32,
            out_w: *mut u32,
            out_h: *mut u32,
        ) -> bool;
        pub fn presence_video_close(handle: *mut c_void);
    }
}

/// Opens the native macOS file picker filtered to supported background media types
/// (PNG, JPG, WebP, GIF, MP4, MOV, M4V).
pub fn pick_background_media_file() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let mut buf = [0 as c_char; 2048];
        let ok = unsafe { ffi::presence_pick_media_file(buf.as_mut_ptr(), buf.len() as u32) };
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
    #[cfg(not(target_os = "macos"))]
    {
        None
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
