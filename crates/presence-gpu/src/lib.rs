pub mod lut;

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
        pub fn presence_gpu_upload_lut(
            handle: *mut c_void,
            rgba32f: *const f32,
            size: u32,
        ) -> bool;
        pub fn presence_gpu_clear_lut(handle: *mut c_void);
        pub fn presence_gpu_push_frame(
            handle: *mut c_void,
            processed_bgra: *const u8,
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

/// Apple Silicon Metal GPU studio engine (4K Super-Resolution, 60 FPS Optical-Flow Frame Gen,
/// 32-bit Linear Filmic Color Grading, 3D `.cube` LUTs, and Studio Gimbal).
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

    /// Uploads a newly arrived camera frame (plus raw unprocessed plate for Split Screen)
    /// and computes multi-scale pyramid optical flow on the Metal GPU.
    /// Returns GPU optical-flow execution time in milliseconds.
    pub fn push_source_frame(
        &mut self,
        processed_bgra: &[u8],
        raw_bgra: &[u8],
        width: u32,
        height: u32,
        compute_flow: bool,
    ) -> f32 {
        let needed = (width * height * 4) as usize;
        if processed_bgra.len() < needed || raw_bgra.len() < needed {
            return 0.0;
        }
        self.has_frame = true;
        #[cfg(target_os = "macos")]
        unsafe {
            ffi::presence_gpu_push_frame(
                self.handle,
                processed_bgra.as_ptr(),
                raw_bgra.as_ptr(),
                width,
                height,
                compute_flow,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            0.0
        }
    }

    /// Runs the full Metal GPU studio render graph (Frame Synthesis / Denoise -> 4K EASU Super-Res
    /// -> Skin-Protected CAS + 32-bit Filmic Color Grading + 3D LUT -> Preview/4K-Loupe).
    /// Returns `(preview_bgra, gpu_render_ms)`.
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

    /// Reads back the true full-resolution output buffer (e.g., 3840x2160 4K UHD BGRA8)
    /// directly from Apple Silicon shared GPU memory for 4K photo capture or virtual camera output.
    pub fn read_full_resolution_bgra(&self, expected_w: u32, expected_h: u32) -> Option<(u32, u32, Vec<u8>)> {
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
                // High-contrast diagonal studio edge + moving circle for optical flow & 4K EASU testing
                let dx = sx - (w as i32 / 2);
                let dy = y as i32 - (h as i32 / 2);
                let in_disc = dx * dx + dy * dy < 140 * 140;
                let diag = (sx + y as i32) > (w as i32 / 2 + h as i32 / 2);
                let (r, g, b) = if in_disc {
                    (220u8, 175u8, 145u8) // skin-like disc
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
        let mut gpu = MetalStudioEngine::new().expect("Metal GPU should initialize without Xcode");
        println!("Metal GPU Device: {}", gpu.device_name);

        let src_w = 1920u32;
        let src_h = 1080u32;
        let f0 = make_shifted_test_frame(src_w, src_h, 0);
        let f1 = make_shifted_test_frame(src_w, src_h, 12); // object moved +12px right

        let flow0 = gpu.push_source_frame(&f0, &f0, src_w, src_h, true);
        let flow1 = gpu.push_source_frame(&f1, &f1, src_w, src_h, true);
        println!("Optical flow 1080p pyramid GPU time: warmup={:.2}ms, steady={:.2}ms", flow0, flow1);

        // Render true 4K UHD (3840x2160) synthesized midpoint frame (alpha = 0.5) + Filmic Color Grade
        let mut params = MetalStudioParams {
            src_w,
            src_h,
            out_w: 3840,
            out_h: 2160,
            preview_w: 1280,
            preview_h: 720,
            interp_alpha: 0.5,
            frame_gen_active: 1,
            denoise_strength: 0.45,
            upscale_sharpness: 0.70,
            exposure_ev: 0.25,
            contrast: 0.20,
            temperature: 0.15,
            color_preset: 2, // Cinema Teal
            ..Default::default()
        };

        // Warmup + timed 4K render
        let _ = gpu.render_preview(params);
        let (preview_mid, render_4k_ms) = gpu.render_preview(params);
        println!("Full 4K UHD (3840x2160) EASU+CAS+Color+Preview GPU time: {:.2}ms", render_4k_ms);
        assert_eq!(preview_mid.len(), (1280 * 720 * 4) as usize);

        // Verify true 4K readback works
        let (fw, fh, full_4k) = gpu
            .read_full_resolution_bgra(3840, 2160)
            .expect("should read back true 3840x2160 4K frame");
        assert_eq!((fw, fh), (3840, 2160));
        assert_eq!(full_4k.len(), (3840 * 2160 * 4) as usize);

        // Verify Frame Gen synthesized midpoint differs meaningfully from endpoint frame (alpha = 1.0)
        params.interp_alpha = 1.0;
        let (preview_end, _) = gpu.render_preview(params);
        let diff_px = preview_mid
            .chunks_exact(4)
            .zip(preview_end.chunks_exact(4))
            .filter(|(a, b)| a[2].abs_diff(b[2]) > 15)
            .count();
        println!("Frame Gen midpoint vs endpoint differing pixels: {}", diff_px);
        assert!(diff_px > 500, "Optical-flow midpoint frame must shift moving objects cleanly");

        // Verify .cube 3D LUT parsing + GPU upload (both curated bundled LUTs!)
        for lut_name in ["Kodak_2383_Studio.cube", "Fuji_Classic_Chrome.cube"] {
            let path = std::path::Path::new(
                "/Users/rywo/.gemini/antigravity/scratch/presence/assets/luts",
            )
            .join(lut_name);
            let lut = CubeLut3D::load_from_file(&path)
                .unwrap_or_else(|e| panic!("failed to load {lut_name}: {e}"));
            assert_eq!(lut.size, 17);
            gpu.load_lut(&lut).expect("should upload 17^3 3D LUT to Metal");
        }
    }

    #[test]
    fn optical_flow_places_moving_object_at_true_midpoint() {
        let mut gpu = MetalStudioEngine::new().expect("Metal GPU init");
        let w = 640u32;
        let h = 360u32;

        // Render a soft-edged bright circle at x=280 in f0 and x=296 in f1 (+16px shift)
        let make_circle = |cx: f32| -> Vec<u8> {
            let mut buf = vec![30u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - 180.0;
                    let d = (dx * dx + dy * dy).sqrt();
                    let v = ((42.0 - d) / 8.0).clamp(0.0, 1.0);
                    let px = (30.0 + v * 200.0) as u8;
                    let idx = ((y * w + x) * 4) as usize;
                    buf[idx] = px;
                    buf[idx + 1] = px;
                    buf[idx + 2] = px;
                    buf[idx + 3] = 255;
                }
            }
            buf
        };

        let f0 = make_circle(280.0);
        let f1 = make_circle(296.0);
        gpu.push_source_frame(&f0, &f0, w, h, true);
        gpu.push_source_frame(&f1, &f1, w, h, true);

        let params = MetalStudioParams {
            src_w: w,
            src_h: h,
            out_w: w,
            out_h: h,
            preview_w: w,
            preview_h: h,
            interp_alpha: 0.5,
            frame_gen_active: 1,
            denoise_strength: 0.0,
            upscale_sharpness: 0.0,
            micro_grain: 0.0,
            lens_vignette: 0.0,
            ..Default::default()
        };
        let (mid, _) = gpu.render_preview(params);

        // Compute horizontal brightness centroid of the bright disc in the synthesized midpoint frame
        let mut x_sum = 0.0f64;
        let mut w_sum = 0.0f64;
        for y in 130..230 {
            for x in 220..360 {
                let idx = ((y * w + x) * 4) as usize;
                let lum = mid[idx + 2] as f64;
                if lum > 120.0 {
                    x_sum += x as f64 * (lum - 120.0);
                    w_sum += lum - 120.0;
                }
            }
        }
        let centroid_x = x_sum / w_sum.max(1.0);
        println!("Optical-flow midpoint disc centroid: x={:.2} (expected ~288.0)", centroid_x);
        assert!(
            (centroid_x - 288.0).abs() < 3.5,
            "Synthesized 60fps mid-frame centroid {centroid_x:.2} should track near 288.0"
        );
    }

    #[test]
    fn color_grading_exposure_temperature_noir_and_split_screen() {
        let mut gpu = MetalStudioEngine::new().expect("Metal GPU init");
        let w = 320u32;
        let h = 180u32;
        let mut mid_gray = vec![0u8; (w * h * 4) as usize];
        for px in mid_gray.chunks_exact_mut(4) {
            px[0] = 110; // B
            px[1] = 110; // G
            px[2] = 110; // R
            px[3] = 255;
        }
        gpu.push_source_frame(&mid_gray, &mid_gray, w, h, false);

        // Test +1.0 EV exposure + Warm temperature + Split Screen
        let params = MetalStudioParams {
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
            exposure_ev: 1.0,
            temperature: 0.6,
            show_before_after: 1,
            ..Default::default()
        };
        let (out, _) = gpu.render_preview(params);

        // Left half (raw): should stay near (110, 110, 110)
        let left_idx = ((90 * w + 60) * 4) as usize;
        // Right half (graded): should be noticeably brighter and warmer (R > B)
        let right_idx = ((90 * w + 260) * 4) as usize;
        let (lb, lg, lr) = (out[left_idx], out[left_idx + 1], out[left_idx + 2]);
        let (rb, rg, rr) = (out[right_idx], out[right_idx + 1], out[right_idx + 2]);
        println!("Split left raw=({lr},{lg},{lb}) vs right graded=({rr},{rg},{rb})");
        assert!((lr as i32 - 110).abs() <= 3, "Left split must preserve original pixels");
        assert!(rr > lr + 30, "Right split +1 EV should brighten cleanly");
        assert!(rr > rb + 15, "Warm temperature should boost Red over Blue");
    }
}
