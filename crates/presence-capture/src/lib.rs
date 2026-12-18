use presence_pipeline::VideoFrame;
use serde::{Deserialize, Serialize};
use std::ffi::{CStr, CString};
use std::time::Instant;
use thiserror::Error;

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
pub struct RawFaceData {
    pub face_detected: bool,
    pub face_x: f32,
    pub face_y: f32,
    pub face_w: f32,
    pub face_h: f32,
    pub left_eye_x: f32,
    pub left_eye_y: f32,
    pub left_eye_w: f32,
    pub left_eye_h: f32,
    pub right_eye_x: f32,
    pub right_eye_y: f32,
    pub right_eye_w: f32,
    pub right_eye_h: f32,
    pub left_pupil_x: f32,
    pub left_pupil_y: f32,
    pub right_pupil_x: f32,
    pub right_pupil_y: f32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub ai_ms: f32,
}

#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub frame: VideoFrame,
    pub capture_ms: f32,
    pub face: RawFaceData,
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
    use std::os::raw::c_char;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct PresenceFaceData {
        pub face_detected: bool,
        pub face_x: f32,
        pub face_y: f32,
        pub face_w: f32,
        pub face_h: f32,
        pub left_eye_x: f32,
        pub left_eye_y: f32,
        pub left_eye_w: f32,
        pub left_eye_h: f32,
        pub right_eye_x: f32,
        pub right_eye_y: f32,
        pub right_eye_w: f32,
        pub right_eye_h: f32,
        pub left_pupil_x: f32,
        pub left_pupil_y: f32,
        pub right_pupil_x: f32,
        pub right_pupil_y: f32,
        pub yaw_deg: f32,
        pub pitch_deg: f32,
        pub roll_deg: f32,
        pub ai_ms: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct PresenceFrameHeader {
        pub width: u32,
        pub height: u32,
        pub frame_seq: u64,
        pub capture_ms: f32,
        pub face: PresenceFaceData,
        pub permission_status: i32,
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
        pub fn presence_camera_poll_frame(
            last_seq: u64,
            out_header: *mut PresenceFrameHeader,
            out_buffer: *mut u8,
            buffer_capacity: u32,
        ) -> bool;
    }
}

pub struct MacCaptureSession {
    last_seq: u64,
    scratch: Vec<u8>,
    pub permission: CameraPermission,
}

impl MacCaptureSession {
    pub fn new() -> Self {
        Self {
            last_seq: 0,
            scratch: vec![0u8; 1920 * 1080 * 4],
            permission: CameraPermission::NotDetermined,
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
                )
            };
            self.permission = match header.permission_status {
                1 => CameraPermission::Authorized,
                2 => CameraPermission::Denied,
                _ => CameraPermission::NotDetermined,
            };

            if !got_frame {
                return None;
            }
            self.last_seq = header.frame_seq;
            let len = (header.width * header.height * 4) as usize;
            let f = header.face;
            Some(CapturedFrame {
                frame: VideoFrame {
                    width: header.width,
                    height: header.height,
                    data: self.scratch[..len].to_vec(),
                    captured_at: Instant::now(),
                },
                capture_ms: header.capture_ms,
                face: RawFaceData {
                    face_detected: f.face_detected,
                    face_x: f.face_x,
                    face_y: f.face_y,
                    face_w: f.face_w,
                    face_h: f.face_h,
                    left_eye_x: f.left_eye_x,
                    left_eye_y: f.left_eye_y,
                    left_eye_w: f.left_eye_w,
                    left_eye_h: f.left_eye_h,
                    right_eye_x: f.right_eye_x,
                    right_eye_y: f.right_eye_y,
                    right_eye_w: f.right_eye_w,
                    right_eye_h: f.right_eye_h,
                    left_pupil_x: f.left_pupil_x,
                    left_pupil_y: f.left_pupil_y,
                    right_pupil_x: f.right_pupil_x,
                    right_pupil_y: f.right_pupil_y,
                    yaw_deg: f.yaw_deg,
                    pitch_deg: f.pitch_deg,
                    roll_deg: f.roll_deg,
                    ai_ms: f.ai_ms,
                },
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
