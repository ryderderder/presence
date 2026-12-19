pub mod lut;
pub mod vt_interp;

pub use vt_interp::VtFrameInterpolator;

use lut::CubeLut3D;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use thiserror::Error;
use tracing::info;

const STUDIO_SHADER_CORE: &str = include_str!("../shaders/studio.metal");
const STUDIO_SHADER_EFFECTS: &str = include_str!("../shaders/studio_effects.metal");

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("failed to initialize Metal GPU studio engine: {0}")]
    InitFailed(String),
    #[error("failed to upload 3D LUT")]
    LutUploadFailed,
}

/// Parameters mirrored 1:1 with `StudioParams` in `studio.metal` and `PresenceGpuParams` in `metal_studio.m`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MetalStudioParams {
    pub src_w: u32,
    pub src_h: u32,
    pub out_w: u32,
    pub out_h: u32,
    pub preview_w: u32,
    pub preview_h: u32,

    pub interp_alpha: f32,
    pub motion_sensitivity: f32,
    pub denoise_strength: f32,
    pub frame_gen_active: u32,
    pub has_vt_mid: u32,

    pub upscale_sharpness: f32,
    pub skin_protection: f32,
    pub micro_grain: f32,
    pub lens_vignette: f32,

    pub gimbal_cx: f32,
    pub gimbal_cy: f32,
    pub gimbal_zoom: f32,
    pub gimbal_roll_cos: f32,
    pub gimbal_roll_sin: f32,
    pub mirror_camera: u32,
    pub show_before_after: u32,
    pub loupe_4k_mode: u32,

    pub exposure_ev: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub temperature: f32,
    pub tint: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub clarity: f32,
    pub color_preset: u32,
    pub lut_intensity: f32,
    pub has_custom_lut: u32,
    pub frame_counter: u32,
    pub face_cx: f32,
    pub face_cy: f32,

    // Background Studio Engine
    pub bg_mode: u32,
    pub bg_removal_style: u32,
    pub bg_blur_strength: f32,
    pub bg_edge_refine: f32,
    pub bg_light_wrap: f32,
    pub bg_has_mask: u32,
    pub bg_has_media: u32,
    pub bg_media_w: u32,
    pub bg_media_h: u32,

    // 478-pt Normalized Face Geometry
    pub face_valid: u32,
    pub face_rx: f32,
    pub face_ry: f32,
    pub nose_x: f32,
    pub nose_y: f32,
    pub chin_x: f32,
    pub chin_y: f32,
    pub mouth_l_x: f32,
    pub mouth_l_y: f32,
    pub mouth_r_x: f32,
    pub mouth_r_y: f32,
    pub mouth_open: f32,
    pub iris_r_x: f32,
    pub iris_r_y: f32,
    pub iris_r_rad: f32,
    pub iris_l_x: f32,
    pub iris_l_y: f32,
    pub iris_l_rad: f32,
    pub eye_r_open: f32,
    pub eye_l_open: f32,
    pub gaze_x: f32,
    pub gaze_y: f32,
    pub brow_lift: f32,
    pub head_yaw: f32,
    pub head_pitch: f32,
    pub head_roll: f32,

    // 3D Studio AI Relighting
    pub relight_enabled: u32,
    pub relight_key_intensity: f32,
    pub relight_key_azimuth: f32,
    pub relight_key_warmth: f32,
    pub relight_rim_intensity: f32,
    pub relight_catchlights: f32,
    pub relight_fill_shadows: f32,

    // Grooming, Expression Assist & Reference-Photo Look Transfer
    pub grooming_enabled: u32,
    pub skin_smooth: f32,
    pub jaw_sculpt: f32,
    pub clean_shaven: f32,
    pub smile_assist: f32,
    pub teeth_eye_brighten: f32,
    pub ref_look_active: u32,
    pub ref_look_strength: f32,
    pub ref_skin_r: f32,
    pub ref_skin_g: f32,
    pub ref_skin_b: f32,
    pub ref_target_luma: f32,
    pub ref_key_azimuth: f32,
    pub ref_warmth_bias: f32,
    pub ref_sat_scale: f32,

    // BiSeNet 19-Class Hair Color, Virtual Wardrobe & 3D Tracked Creative Filters
    pub has_face_parsing: u32,
    pub hair_style: u32,
    pub hair_intensity: f32,
    pub wardrobe_style: u32,
    pub wardrobe_intensity: f32,
    pub creative_filter: u32,

    // Live 60 FPS VTuber 3D Avatar, Dual-Cam PiP & Retina Lower-Third Overlay
    pub avatar_mode: u32,
    pub has_custom_vrm: u32,
    pub pip_enabled: u32,
    pub pip_has_frame: u32,
    pub pip_corner: u32,
    pub pip_scale: f32,
    pub pip_w: u32,
    pub pip_h: u32,
    pub lower_third_enabled: u32,
    pub has_lower_third: u32,

    // Depth Anything V2 CoreML ANE 3D Monocular Depth
    pub has_depth: u32,
    pub depth_focus: f32,

    // Cinema Optics (Black Pro-Mist Halation Bloom, Gaffer Subject Separation) & Neural 2x Portrait SR
    pub cinema_bloom: f32,
    pub subject_separation: f32,
    pub neural_sr_enabled: u32,
    pub neural_sr_active: u32,
    pub neural_sr_x0: f32,
    pub neural_sr_y0: f32,
    pub neural_sr_x1: f32,
    pub neural_sr_y1: f32,
}

impl Default for MetalStudioParams {
    fn default() -> Self {
        Self {
            src_w: 1280,
            src_h: 720,
            out_w: 3840,
            out_h: 2160,
            preview_w: 1280,
            preview_h: 720,
            interp_alpha: 1.0,
            motion_sensitivity: 1.0,
            denoise_strength: 0.65,
            frame_gen_active: 1,
            has_vt_mid: 0,
            upscale_sharpness: 0.44,
            skin_protection: 0.88,
            micro_grain: 0.0,
            lens_vignette: 0.24,
            gimbal_cx: 0.5,
            gimbal_cy: 0.5,
            gimbal_zoom: 1.0,
            gimbal_roll_cos: 1.0,
            gimbal_roll_sin: 0.0,
            mirror_camera: 0,
            show_before_after: 0,
            loupe_4k_mode: 0,
            exposure_ev: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            temperature: 0.0,
            tint: 0.0,
            saturation: 0.0,
            vibrance: 0.0,
            clarity: 0.0,
            color_preset: 0,
            lut_intensity: 0.85,
            has_custom_lut: 0,
            frame_counter: 0,
            face_cx: 0.5,
            face_cy: 0.42,
            bg_mode: 0,
            bg_removal_style: 0,
            bg_blur_strength: 0.65,
            bg_edge_refine: 0.75,
            bg_light_wrap: 0.35,
            bg_has_mask: 0,
            bg_has_media: 0,
            bg_media_w: 0,
            bg_media_h: 0,
            face_valid: 0,
            face_rx: 0.12,
            face_ry: 0.22,
            nose_x: 0.5,
            nose_y: 0.42,
            chin_x: 0.5,
            chin_y: 0.62,
            mouth_l_x: 0.45,
            mouth_l_y: 0.52,
            mouth_r_x: 0.55,
            mouth_r_y: 0.52,
            mouth_open: 0.0,
            iris_r_x: 0.44,
            iris_r_y: 0.38,
            iris_r_rad: 0.01,
            iris_l_x: 0.56,
            iris_l_y: 0.38,
            iris_l_rad: 0.01,
            eye_r_open: 1.0,
            eye_l_open: 1.0,
            gaze_x: 0.0,
            gaze_y: 0.0,
            brow_lift: 0.2,
            head_yaw: 0.0,
            head_pitch: 0.0,
            head_roll: 0.0,
            relight_enabled: 0,
            relight_key_intensity: 0.45,
            relight_key_azimuth: 0.35,
            relight_key_warmth: 0.15,
            relight_rim_intensity: 0.40,
            relight_catchlights: 0.55,
            relight_fill_shadows: 0.30,
            grooming_enabled: 0,
            skin_smooth: 0.0,
            jaw_sculpt: 0.0,
            clean_shaven: 0.0,
            smile_assist: 0.0,
            teeth_eye_brighten: 0.0,
            ref_look_active: 0,
            ref_look_strength: 0.0,
            ref_skin_r: 0.76,
            ref_skin_g: 0.61,
            ref_skin_b: 0.52,
            ref_target_luma: 0.52,
            ref_key_azimuth: 0.25,
            ref_warmth_bias: 0.0,
            ref_sat_scale: 1.0,
            has_face_parsing: 0,
            hair_style: 0,
            hair_intensity: 0.70,
            wardrobe_style: 0,
            wardrobe_intensity: 0.80,
            creative_filter: 0,
            avatar_mode: 0,
            has_custom_vrm: 0,
            pip_enabled: 0,
            pip_has_frame: 0,
            pip_corner: 0,
            pip_scale: 0.26,
            pip_w: 0,
            pip_h: 0,
            lower_third_enabled: 0,
            has_lower_third: 0,
            has_depth: 0,
            depth_focus: 0.0,
            cinema_bloom: 0.42,
            subject_separation: 0.45,
            neural_sr_enabled: 1,
            neural_sr_active: 0,
            neural_sr_x0: 0.30,
            neural_sr_y0: 0.08,
            neural_sr_x1: 0.70,
            neural_sr_y1: 0.78,
        }
    }
}

#[cfg(target_os = "macos")]
mod ffi {
    use super::*;
    unsafe extern "C" {
        pub fn presence_gpu_create(
            shader_source: *const c_char,
            err_buf: *mut c_char,
            err_buf_len: u32,
        ) -> *mut c_void;
        pub fn presence_gpu_destroy(handle: *mut c_void);
        pub fn presence_gpu_device_name(handle: *mut c_void, out_buf: *mut c_char, buf_len: u32);
        pub fn presence_gpu_metalfx_active(handle: *mut c_void) -> bool;
        pub fn presence_gpu_neural_sr_active(handle: *mut c_void) -> bool;
        pub fn presence_gpu_upload_lut(
            handle: *mut c_void,
            rgba32f: *const f32,
            size: u32,
        ) -> bool;
        pub fn presence_gpu_clear_lut(handle: *mut c_void);
        pub fn presence_gpu_push_mask(handle: *mut c_void, mask_r8: *const u8, w: u32, h: u32);
        pub fn presence_gpu_push_face_parsing(
            handle: *mut c_void,
            rgba8: *const u8,
            w: u32,
            h: u32,
        );
        pub fn presence_gpu_push_depth(
            handle: *mut c_void,
            depth_r16: *const u16,
            w: u32,
            h: u32,
        );
        pub fn presence_gpu_upload_bg_media(handle: *mut c_void, bgra: *const u8, w: u32, h: u32);
        pub fn presence_gpu_clear_bg_media(handle: *mut c_void);
        pub fn presence_gpu_push_pip_frame(handle: *mut c_void, bgra: *const u8, w: u32, h: u32);
        pub fn presence_gpu_upload_vrm_mesh(
            handle: *mut c_void,
            verts_f32: *const f32,
            vert_count: u32,
            indices_u32: *const u32,
            index_count: u32,
        ) -> bool;
        pub fn presence_gpu_set_lower_third(
            handle: *mut c_void,
            name: *const c_char,
            title: *const c_char,
        );
        pub fn presence_gpu_push_frame(
            handle: *mut c_void,
            processed_bgra: *const u8,
            mid_bgra: *const u8,
            raw_bgra: *const u8,
            w: u32,
            h: u32,
            compute_flow: bool,
        ) -> f32;
        pub fn presence_gpu_render(
            handle: *mut c_void,
            params: *const MetalStudioParams,
            out_preview_bgra: *mut u8,
            preview_capacity: u32,
        ) -> f32;
        pub fn presence_gpu_read_full_res(
            handle: *mut c_void,
            out_bgra: *mut u8,
            capacity: u32,
            out_w: *mut u32,
            out_h: *mut u32,
        ) -> bool;
    }
}

/// Apple Silicon Metal GPU studio engine:
/// - Apple MetalFX Spatial Scaler (4K UHD) + Apple VideoToolbox ML 60 FPS Frame Gen
/// - 3D Studio AI Relighting, Grooming & Expression Assist, Reference-Photo Look Transfer
/// - BiSeNet 19-Class Neural Hair Color & Virtual Wardrobe, 3D Tracked Creative Filters
/// - Live 60 FPS VTuber 3D Avatars (SDF Raymarched + Custom VRM Hardware Rasterizer)
/// - Guided Hair-Edge Background Blur/Removal/Multi-Media Replace, Dual-Cam PiP & Retina Lower-Thirds
pub struct MetalStudioEngine {
    handle: *mut c_void,
    pub device_name: String,
    pub active_lut_name: Option<String>,
    pub active_vrm_name: Option<String>,
    frame_counter: u32,
    has_frame: bool,
}

unsafe impl Send for MetalStudioEngine {}

impl MetalStudioEngine {
    pub fn new() -> Result<Self, GpuError> {
        #[cfg(target_os = "macos")]
        {
            let combined_src = format!("{}\n{}", STUDIO_SHADER_CORE, STUDIO_SHADER_EFFECTS);
            let c_src = CString::new(combined_src)
                .map_err(|e| GpuError::InitFailed(e.to_string()))?;
            let mut err_buf = [0i8; 1024];
            let handle = unsafe {
                ffi::presence_gpu_create(
                    c_src.as_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len() as u32,
                )
            };
            if handle.is_null() {
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err(GpuError::InitFailed(msg));
            }
            let mut name_buf = [0i8; 128];
            unsafe {
                ffi::presence_gpu_device_name(handle, name_buf.as_mut_ptr(), name_buf.len() as u32);
            }
            let device_name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            info!("Presence Metal Studio GPU initialized: {}", device_name);
            Ok(Self {
                handle,
                device_name,
                active_lut_name: None,
                active_vrm_name: None,
                frame_counter: 0,
                has_frame: false,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(GpuError::InitFailed("Metal is macOS-only".into()))
        }
    }

    pub fn has_frame(&self) -> bool {
        self.has_frame
    }

    pub fn metalfx_active(&self) -> bool {
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_metalfx_active(self.handle)
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    pub fn neural_sr_active(&self) -> bool {
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_neural_sr_active(self.handle)
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    pub fn push_person_mask(&mut self, mask_r8: &[u8], width: u32, height: u32) {
        if mask_r8.len() < (width * height) as usize || width == 0 || height == 0 {
            return;
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_push_mask(self.handle, mask_r8.as_ptr(), width, height);
        }
    }

    pub fn push_face_parsing_masks(&mut self, rgba8: &[u8], width: u32, height: u32) {
        if rgba8.len() < (width * height * 4) as usize || width == 0 || height == 0 {
            return;
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_push_face_parsing(self.handle, rgba8.as_ptr(), width, height);
        }
    }

    pub fn push_depth_map(&mut self, depth_r16: &[u16], width: u32, height: u32) {
        if depth_r16.len() < (width * height) as usize || width == 0 || height == 0 {
            return;
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_push_depth(self.handle, depth_r16.as_ptr(), width, height);
        }
    }

    pub fn upload_background_media(&mut self, bgra: &[u8], width: u32, height: u32) {
        if bgra.len() < (width * height * 4) as usize || width == 0 || height == 0 {
            return;
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_upload_bg_media(self.handle, bgra.as_ptr(), width, height);
        }
    }

    pub fn clear_background_media(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_clear_bg_media(self.handle);
        }
    }

    pub fn push_pip_frame(&mut self, bgra: &[u8], width: u32, height: u32) {
        if bgra.len() < (width * height * 4) as usize || width == 0 || height == 0 {
            return;
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_push_pip_frame(self.handle, bgra.as_ptr(), width, height);
        }
    }

    /// Uploads a parsed `.vrm`/`.glb` 3D avatar mesh (packed 10 floats/vert: pos3, normal3, color4).
    pub fn upload_vrm_mesh(
        &mut self,
        name: String,
        verts_packed: &[f32],
        vert_count: u32,
        indices: &[u32],
    ) -> bool {
        if verts_packed.len() < (vert_count as usize) * 10 || indices.is_empty() {
            return false;
        }
        #[cfg(target_os = "macos")]
        let ok = unsafe {
            ffi::presence_gpu_upload_vrm_mesh(
                self.handle,
                verts_packed.as_ptr(),
                vert_count,
                indices.as_ptr(),
                indices.len() as u32,
            )
        };
        #[cfg(not(target_os = "macos"))]
        let ok = false;
        if ok {
            self.active_vrm_name = Some(name);
        }
        ok
    }

    pub fn set_lower_third(&mut self, name: &str, title: &str) {
        #[cfg(target_os = "macos")]
        if let (Ok(c_n), Ok(c_t)) = (CString::new(name), CString::new(title)) {
            unsafe {
                ffi::presence_gpu_set_lower_third(self.handle, c_n.as_ptr(), c_t.as_ptr());
            }
        }
    }

    pub fn push_source_frame(
        &mut self,
        processed_bgra: &[u8],
        mid_bgra: Option<&[u8]>,
        raw_bgra: &[u8],
        width: u32,
        height: u32,
        compute_flow: bool,
    ) -> f32 {
        let needed = (width * height * 4) as usize;
        if processed_bgra.len() < needed || raw_bgra.len() < needed {
            return 0.0;
        }
        let mid_ptr = match mid_bgra {
            Some(m) if m.len() >= needed => m.as_ptr(),
            _ => std::ptr::null(),
        };
        self.has_frame = true;
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_push_frame(
                self.handle,
                processed_bgra.as_ptr(),
                mid_ptr,
                raw_bgra.as_ptr(),
                width,
                height,
                compute_flow,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = mid_ptr;
            0.0
        }
    }

    pub fn render_preview(&mut self, mut params: MetalStudioParams) -> (Vec<u8>, f32) {
        self.frame_counter = self.frame_counter.wrapping_add(1);
        params.frame_counter = self.frame_counter;
        let preview_len = (params.preview_w * params.preview_h * 4) as usize;
        let mut out = vec![0u8; preview_len];
        #[cfg(target_os = "macos")]
        let gpu_ms = unsafe {
            ffi::presence_gpu_render(self.handle, &params, out.as_mut_ptr(), preview_len as u32)
        };
        #[cfg(not(target_os = "macos"))]
        let gpu_ms = 0.0;
        (out, gpu_ms)
    }

    pub fn read_full_resolution_bgra(
        &self,
        expected_w: u32,
        expected_h: u32,
    ) -> Option<(u32, u32, Vec<u8>)> {
        let cap = (expected_w * expected_h * 4) as usize;
        let mut buf = vec![0u8; cap];
        let mut w = 0u32;
        let mut h = 0u32;
        #[cfg(target_os = "macos")]
        let ok = unsafe {
            ffi::presence_gpu_read_full_res(
                self.handle,
                buf.as_mut_ptr(),
                cap as u32,
                &mut w,
                &mut h,
            )
        };
        #[cfg(not(target_os = "macos"))]
        let ok = false;
        if ok && w > 0 && h > 0 {
            buf.truncate((w * h * 4) as usize);
            Some((w, h, buf))
        } else {
            None
        }
    }

    pub fn load_lut(&mut self, lut: &CubeLut3D) -> Result<(), GpuError> {
        #[cfg(target_os = "macos")]
        let ok = unsafe {
            ffi::presence_gpu_upload_lut(self.handle, lut.rgba_data.as_ptr(), lut.size)
        };
        #[cfg(not(target_os = "macos"))]
        let ok = false;
        if ok {
            self.active_lut_name = Some(lut.title.clone());
            Ok(())
        } else {
            Err(GpuError::LutUploadFailed)
        }
    }

    pub fn clear_lut(&mut self) {
        self.active_lut_name = None;
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_clear_lut(self.handle);
        }
    }
}

impl Drop for MetalStudioEngine {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_destroy(self.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_shifted_test_frame(w: u32, h: u32, shift_x: i32) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let sx = x as i32 - shift_x;
                let idx = ((y * w + x) * 4) as usize;
                let dx = sx - (w as i32 / 2);
                let dy = y as i32 - (h as i32 / 2);
                let in_disc = dx * dx + dy * dy < 140 * 140;
                let diag = (sx + y as i32) > (w as i32 / 2 + h as i32 / 2);
                let (r, g, b) = if in_disc {
                    (220u8, 175u8, 145u8)
                } else if diag {
                    (40u8, 45u8, 65u8)
                } else {
                    (195u8, 200u8, 210u8)
                };
                buf[idx] = b;
                buf[idx + 1] = g;
                buf[idx + 2] = r;
                buf[idx + 3] = 255;
            }
        }
        buf
    }

    #[test]
    fn metal_4k_upscale_optical_flow_and_color_grading_benchmark() {
        let mut gpu = MetalStudioEngine::new().expect("Metal GPU should initialize");
        let mut vt = VtFrameInterpolator::new().expect("VideoToolbox ML Frame Gen should be supported on Apple Silicon");
        let src_w = 1920u32;
        let src_h = 1080u32;
        let f0 = make_shifted_test_frame(src_w, src_h, 0);
        let f1 = make_shifted_test_frame(src_w, src_h, 16);
        let f2 = make_shifted_test_frame(src_w, src_h, 32);

        let (mid0, vt_ms0) = vt.push_and_interpolate(&f0, src_w, src_h);
        assert!(mid0.is_none());
        let (mid1, vt_ms1) = vt.push_and_interpolate(&f1, src_w, src_h);
        let (mid2, vt_ms2) = vt.push_and_interpolate(&f2, src_w, src_h);
        println!("Apple VideoToolbox ML 1080p: seed={:.2}ms, warmup={:.2}ms, steady={:.2}ms", vt_ms0, vt_ms1, vt_ms2);
        let mid_buf = mid2.expect("VT ML midpoint");
        assert!(mid1.is_some());

        let _ = gpu.push_source_frame(&f1, None, &f1, src_w, src_h, true);
        let _ = gpu.push_source_frame(&f2, Some(&mid_buf), &f2, src_w, src_h, true);

        let mut params = MetalStudioParams {
            src_w,
            src_h,
            out_w: 3840,
            out_h: 2160,
            preview_w: 1280,
            preview_h: 720,
            interp_alpha: 0.4,
            frame_gen_active: 1,
            denoise_strength: 0.45,
            upscale_sharpness: 0.70,
            exposure_ev: 0.25,
            contrast: 0.20,
            temperature: 0.15,
            color_preset: 2,
            ..Default::default()
        };

        let _ = gpu.render_preview(params);
        let (preview_mid, render_4k_ms) = gpu.render_preview(params);
        assert!(gpu.metalfx_active());
        println!("Full 4K MetalFX + CAS + Filmic Grade: {:.2}ms", render_4k_ms);

        let (fw, fh, _) = gpu.read_full_resolution_bgra(3840, 2160).expect("4K readback");
        assert_eq!((fw, fh), (3840, 2160));

        params.interp_alpha = 1.0;
        let (preview_end, _) = gpu.render_preview(params);
        let diff_px = preview_mid
            .chunks_exact(4)
            .zip(preview_end.chunks_exact(4))
            .filter(|(a, b)| a[2].abs_diff(b[2]) > 15)
            .count();
        assert!(diff_px > 500);
    }

    #[test]
    fn relighting_grooming_hair_wardrobe_vtuber_filters_pip_and_lower_third_test() {
        let mut gpu = MetalStudioEngine::new().expect("Metal GPU init");
        let w = 640u32;
        let h = 360u32;
        let frame = make_shifted_test_frame(w, h, 0);
        let mask = vec![255u8; (w * h) as usize];

        // Semantic parsing mask: top-half hair (G=255), bottom-half clothes (B=255)
        let mut parse = vec![0u8; (256 * 256 * 4) as usize];
        for y in 0..256 {
            for x in 0..256 {
                let i = (y * 256 + x) * 4;
                if y < 128 {
                    parse[i + 1] = 255; // Hair
                } else {
                    parse[i + 2] = 255; // Wardrobe clothes
                }
            }
        }
        gpu.push_source_frame(&frame, None, &frame, w, h, false);
        gpu.push_person_mask(&mask, w, h);
        gpu.push_face_parsing_masks(&parse, 256, 256);

        // 1. Verify Relighting + Grooming + Neural Hair Indigo + Charcoal Wardrobe + Lower-Third + PiP!
        let mut pip_green = vec![0u8; (320 * 180 * 4) as usize];
        for px in pip_green.chunks_exact_mut(4) {
            px[0] = 30;
            px[1] = 230;
            px[2] = 40;
            px[3] = 255;
        }
        gpu.push_pip_frame(&pip_green, 320, 180);
        gpu.set_lower_third("Alex Rivera", "Presence 4K Studio");

        let p_styled = MetalStudioParams {
            src_w: w,
            src_h: h,
            out_w: 1920,
            out_h: 1080,
            preview_w: 640,
            preview_h: 360,
            frame_gen_active: 0,
            denoise_strength: 0.0,
            face_valid: 1,
            relight_enabled: 1,
            relight_key_intensity: 0.65,
            relight_rim_intensity: 0.50,
            relight_catchlights: 0.80,
            grooming_enabled: 1,
            skin_smooth: 0.50,
            jaw_sculpt: 0.45,
            clean_shaven: 0.40,
            smile_assist: 0.50,
            hair_style: 5, // Electric Indigo
            hair_intensity: 0.90,
            wardrobe_style: 1, // Charcoal Suit
            wardrobe_intensity: 0.90,
            creative_filter: 1, // Studio Glasses
            pip_enabled: 1,
            pip_corner: 0,
            pip_scale: 0.28,
            lower_third_enabled: 1,
            ..Default::default()
        };
        let (out_styled, ms_style) = gpu.render_preview(p_styled);
        println!("Full Relight + Groom + Hair + Wardrobe + Glasses + PiP + LowerThird: {:.2}ms", ms_style);
        // Check hair pixel (top center) turned distinctly blue/indigo
        let hair_px = &out_styled[((40 * 640 + 320) * 4) as usize..((40 * 640 + 320) * 4 + 4) as usize];
        assert!(hair_px[0] > hair_px[2] + 30, "Indigo hair should boost blue channel: {:?}", hair_px);
        // Check PiP bottom-right corner contains bright green secondary camera
        let pip_px = &out_styled[((310 * 640 + 570) * 4) as usize..((310 * 640 + 570) * 4 + 4) as usize];
        assert!(pip_px[1] > 170, "PiP overlay should show secondary camera feed: {:?}", pip_px);

        // 2. Verify Live 3D SDF VTuber Avatar (Anime Cel) + Custom VRM Hardware Rasterizer!
        let mut p_av = p_styled;
        p_av.avatar_mode = 1; // Anime Cel 3D SDF VTuber
        p_av.pip_enabled = 0;
        p_av.lower_third_enabled = 0;
        p_av.bg_mode = 2;
        p_av.bg_removal_style = 1; // Pure Black backdrop
        let (out_av, ms_av) = gpu.render_preview(p_av);
        let av_center = &out_av[((180 * 640 + 320) * 4) as usize..((180 * 640 + 320) * 4 + 4) as usize];
        println!("Live 3D VTuber Avatar (Anime Cel): {:.2}ms, center_bgra={:?}", ms_av, av_center);
        assert!(av_center[2] > 60 || av_center[0] > 60, "VTuber 3D avatar should render brightly at center");

        // Upload simple custom VRM triangle and test hardware Metal 3D rasterizer!
        let verts: [f32; 30] = [
            0.0, 0.7, 0.0,   0.0, 0.0, 1.0,  0.95, 0.35, 0.45, 1.0,
           -0.7,-0.7, 0.0,   0.0, 0.0, 1.0,  0.95, 0.35, 0.45, 1.0,
            0.7,-0.7, 0.0,   0.0, 0.0, 1.0,  0.95, 0.35, 0.45, 1.0,
        ];
        assert!(gpu.upload_vrm_mesh("Test VRM".into(), &verts, 3, &[0, 1, 2]));
        p_av.avatar_mode = 4; // Custom VRM hardware rasterizer
        let (out_vrm, ms_vrm) = gpu.render_preview(p_av);
        let vrm_center = &out_vrm[((180 * 640 + 320) * 4) as usize..((180 * 640 + 320) * 4 + 4) as usize];
        println!("Custom VRM Hardware 3D Rasterizer: {:.2}ms, center_bgra={:?}", ms_vrm, vrm_center);
        assert!(vrm_center[2] > 120, "Custom VRM triangle should rasterize red-coral at center: {:?}", vrm_center);
    }

    #[test]
    fn background_blur_removal_and_media_replacement_composite() {
        let mut gpu = MetalStudioEngine::new().expect("Metal GPU init");
        let w = 640u32;
        let h = 360u32;

        let mut fg = vec![0u8; (w * h * 4) as usize];
        let mut mask = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let inside = x > 220 && x < 420 && y > 80 && y < 280;
                if inside {
                    fg[idx] = 200;
                    fg[idx + 1] = 200;
                    fg[idx + 2] = 200;
                    fg[idx + 3] = 255;
                    mask[(y * w + x) as usize] = 255;
                } else {
                    fg[idx] = 180;
                    fg[idx + 1] = 40;
                    fg[idx + 2] = 30;
                    fg[idx + 3] = 255;
                }
            }
        }
        gpu.push_source_frame(&fg, None, &fg, w, h, false);
        gpu.push_person_mask(&mask, w, h);

        let p_green = MetalStudioParams {
            src_w: w,
            src_h: h,
            out_w: w,
            out_h: h,
            preview_w: w,
            preview_h: h,
            interp_alpha: 1.0,
            frame_gen_active: 0,
            denoise_strength: 0.0,
            upscale_sharpness: 0.0,
            micro_grain: 0.0,
            lens_vignette: 0.0,
            bg_mode: 2,
            bg_removal_style: 2,
            ..Default::default()
        };
        let (out_green, _) = gpu.render_preview(p_green);
        let bg_px = &out_green[((20 * w + 20) * 4) as usize..((20 * w + 20) * 4 + 4) as usize];
        let fg_px = &out_green[((180 * w + 320) * 4) as usize..((180 * w + 320) * 4 + 4) as usize];
        assert!(bg_px[1] > 165 && bg_px[2] < 10);
        assert!(fg_px[2] > 180);

        let mut orange_bg = vec![0u8; (320 * 180 * 4) as usize];
        for px in orange_bg.chunks_exact_mut(4) {
            px[0] = 20;
            px[1] = 130;
            px[2] = 240;
            px[3] = 255;
        }
        gpu.upload_background_media(&orange_bg, 320, 180);
        let mut p_rep = p_green;
        p_rep.bg_mode = 3;
        p_rep.bg_blur_strength = 0.0;
        let (out_rep, _) = gpu.render_preview(p_rep);
        let rep_bg = &out_rep[((20 * w + 20) * 4) as usize..((20 * w + 20) * 4 + 4) as usize];
        assert!(rep_bg[2] > 210 && rep_bg[0] < 40);
    }
}
