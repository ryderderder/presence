pub mod lut;
pub mod vt_interp;

pub use vt_interp::VtFrameInterpolator;

use lut::CubeLut3D;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use thiserror::Error;
use tracing::info;

const STUDIO_SHADER_SRC: &str = include_str!("../shaders/studio.metal");

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("failed to initialize Metal GPU studio engine: {0}")]
    InitFailed(String),
    #[error("failed to upload 3D LUT")]
    LutUploadFailed,
}

/// Parameters mirrored 1:1 with `StudioParams` in `shaders/studio.metal` and `metal_studio.m`.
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
    pub bg_mode: u32,          // 0=Off, 1=DSLR Bokeh, 2=Removal Backdrop, 3=Media Replace
    pub bg_removal_style: u32, // 0=StudioDark, 1=PureBlack, 2=ChromaGreen, 3=StudioLight
    pub bg_blur_strength: f32,
    pub bg_edge_refine: f32,
    pub bg_light_wrap: f32,
    pub bg_has_mask: u32,
    pub bg_has_media: u32,
    pub bg_media_w: u32,
    pub bg_media_h: u32,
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
            denoise_strength: 0.45,
            frame_gen_active: 1,
            has_vt_mid: 0,
            upscale_sharpness: 0.65,
            skin_protection: 0.80,
            micro_grain: 0.15,
            lens_vignette: 0.18,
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
        pub fn presence_gpu_upload_lut(
            handle: *mut c_void,
            rgba32f: *const f32,
            size: u32,
        ) -> bool;
        pub fn presence_gpu_clear_lut(handle: *mut c_void);
        pub fn presence_gpu_push_mask(handle: *mut c_void, mask_r8: *const u8, w: u32, h: u32);
        pub fn presence_gpu_upload_bg_media(handle: *mut c_void, bgra: *const u8, w: u32, h: u32);
        pub fn presence_gpu_clear_bg_media(handle: *mut c_void);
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
/// - 4K UHD EASU+CAS Super-Resolution
/// - 60 FPS Optical-Flow Frame Generation
/// - Guided Hair-Edge Background Blur (DSLR Bokeh), Removal, and Multi-Media Replacement
/// - 32-bit Linear Filmic Color Grading & 3D `.cube` LUTs
pub struct MetalStudioEngine {
    handle: *mut c_void,
    pub device_name: String,
    pub active_lut_name: Option<String>,
    frame_counter: u32,
    has_frame: bool,
}

unsafe impl Send for MetalStudioEngine {}

impl MetalStudioEngine {
    pub fn new() -> Result<Self, GpuError> {
        #[cfg(target_os = "macos")]
        {
            let c_src = CString::new(STUDIO_SHADER_SRC)
                .map_err(|e| GpuError::InitFailed(e.to_string()))?;
            let mut err_buf = [0i8; 512];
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

    pub fn push_person_mask(&mut self, mask_r8: &[u8], width: u32, height: u32) {
        if mask_r8.len() < (width * height) as usize || width == 0 || height == 0 {
            return;
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_push_mask(self.handle, mask_r8.as_ptr(), width, height);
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
        assert!(mid0.is_none(), "first frame seeds VT history");
        let (mid1, vt_ms1) = vt.push_and_interpolate(&f1, src_w, src_h);
        let (mid2, vt_ms2) = vt.push_and_interpolate(&f2, src_w, src_h);
        println!(
            "Apple VideoToolbox ML 1080p Frame Gen: seed={:.2}ms, warmup={:.2}ms, steady={:.2}ms",
            vt_ms0, vt_ms1, vt_ms2
        );
        let mid_buf = mid2.expect("VT ML should synthesize midpoint frame");
        assert!(mid1.is_some());
        assert_eq!(mid_buf.len(), (src_w * src_h * 4) as usize);

        // Verify VT ML midpoint frame is bright and visibly shifted from f2 (not black or copy)
        let diff_mid_vs_curr = mid_buf
            .chunks_exact(4)
            .zip(f2.chunks_exact(4))
            .filter(|(a, b)| a[2].abs_diff(b[2]) > 20)
            .count();
        println!("VT ML midpoint vs curr differing pixels: {}", diff_mid_vs_curr);
        assert!(diff_mid_vs_curr > 1000, "VT ML mid frame should interpolate motion cleanly");

        let flow0 = gpu.push_source_frame(&f1, None, &f1, src_w, src_h, true);
        let flow1 = gpu.push_source_frame(&f2, Some(&mid_buf), &f2, src_w, src_h, true);
        println!("Metal temporal flow warmup={:.2}ms, steady={:.2}ms", flow0, flow1);

        let mut params = MetalStudioParams {
            src_w,
            src_h,
            out_w: 3840,
            out_h: 2160,
            preview_w: 1280,
            preview_h: 720,
            interp_alpha: 0.4, // selects genuine Apple VT ML midTex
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
        assert!(
            gpu.metalfx_active(),
            "Apple MetalFX Spatial Scaler must be active for 1080p -> 4K UHD!"
        );
        println!(
            "Full 4K UHD (3840x2160) Apple MetalFX Spatial + CAS + Filmic Grade + Preview GPU time: {:.2}ms",
            render_4k_ms
        );
        assert_eq!(preview_mid.len(), (1280 * 720 * 4) as usize);

        let (fw, fh, full_4k) = gpu
            .read_full_resolution_bgra(3840, 2160)
            .expect("should read back true 3840x2160 4K frame");
        assert_eq!((fw, fh), (3840, 2160));
        assert_eq!(full_4k.len(), (3840 * 2160 * 4) as usize);

        params.interp_alpha = 1.0; // selects currTex
        let (preview_end, _) = gpu.render_preview(params);
        let diff_px = preview_mid
            .chunks_exact(4)
            .zip(preview_end.chunks_exact(4))
            .filter(|(a, b)| a[2].abs_diff(b[2]) > 15)
            .count();
        assert!(diff_px > 500, "VT ML mid frame and curr frame must visibly differ");
    }

    #[test]
    fn background_blur_removal_and_media_replacement_composite() {
        let mut gpu = MetalStudioEngine::new().expect("Metal GPU init");
        let w = 640u32;
        let h = 360u32;

        // Foreground white square on dark blue background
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
                    fg[idx] = 180; // Blue wall
                    fg[idx + 1] = 40;
                    fg[idx + 2] = 30;
                    fg[idx + 3] = 255;
                }
            }
        }
        gpu.push_source_frame(&fg, None, &fg, w, h, false);
        gpu.push_person_mask(&mask, w, h);

        // 1. Test Chroma Key Green removal (bg_mode=2, bg_removal_style=2)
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
        let (out_green, ms_green) = gpu.render_preview(p_green);
        let bg_px = &out_green[((20 * w + 20) * 4) as usize..((20 * w + 20) * 4 + 4) as usize];
        let fg_px = &out_green[((180 * w + 320) * 4) as usize..((180 * w + 320) * 4 + 4) as usize];
        println!(
            "Chroma Green ({:.2}ms): bg_bgra={:?}, fg_bgra={:?}",
            ms_green, bg_px, fg_px
        );
        assert!(bg_px[1] > 165 && bg_px[2] < 10, "Background must be pure Chroma Green");
        assert!(fg_px[2] > 180, "Foreground subject must stay intact");

        // 2. Test Media Replacement (bright orange replacement media)
        let mut orange_bg = vec![0u8; (320 * 180 * 4) as usize];
        for px in orange_bg.chunks_exact_mut(4) {
            px[0] = 20;  // B
            px[1] = 130; // G
            px[2] = 240; // R
            px[3] = 255;
        }
        gpu.upload_background_media(&orange_bg, 320, 180);
        let mut p_rep = p_green;
        p_rep.bg_mode = 3;
        p_rep.bg_blur_strength = 0.0;
        let (out_rep, ms_rep) = gpu.render_preview(p_rep);
        let rep_bg = &out_rep[((20 * w + 20) * 4) as usize..((20 * w + 20) * 4 + 4) as usize];
        println!("Media Replacement ({:.2}ms): bg_bgra={:?}", ms_rep, rep_bg);
        assert!(rep_bg[2] > 210 && rep_bg[0] < 40, "Background must show uploaded replacement media");

        // 3. Test 4K DSLR Optical Bokeh Blur speed!
        let p_4k_bokeh = MetalStudioParams {
            src_w: w,
            src_h: h,
            out_w: 3840,
            out_h: 2160,
            preview_w: 1280,
            preview_h: 720,
            interp_alpha: 1.0,
            frame_gen_active: 0,
            bg_mode: 1,
            bg_blur_strength: 0.75,
            ..Default::default()
        };
        let _ = gpu.render_preview(p_4k_bokeh);
        let (_, ms_bokeh) = gpu.render_preview(p_4k_bokeh);
        println!("Full 4K UHD + 32-tap DSLR Circular Bokeh GPU time: {:.2}ms", ms_bokeh);
    }
}
