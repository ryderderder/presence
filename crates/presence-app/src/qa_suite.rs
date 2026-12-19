use crate::pack_vrm_vertices;
use image::{RgbaImage, imageops::FilterType};
use presence_ai::{
    BoundingBox, FaceTrackingResult, ReferenceLookStats, StudioProcessor,
};
use presence_capture::{segment_person_ane, DepthAnythingEngine};
use presence_gpu::{MetalStudioEngine, MetalStudioParams};
use presence_pipeline::{
    AvatarMode, BackgroundMode, BackgroundRemovalStyle, CreativeFilter,
    HairColorPreset, PipCorner, StudioConfig, VideoFrame, WardrobePreset,
};
use std::path::Path;
use std::time::Instant;

fn save_bgra_png(path: &Path, w: u32, h: u32, bgra: &[u8]) {
    let mut rgba = bgra.to_vec();
    for px in rgba.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    let img = RgbaImage::from_raw(w, h, rgba).expect("valid dimensions");
    img.save(path).expect("save QA png");
}

fn load_bgra_1080p(path: &Path) -> (u32, u32, Vec<u8>) {
    let img = image::open(path).expect("load QA image");
    let resized = img.resize_exact(1920, 1080, FilterType::Lanczos3).to_rgba8();
    let mut bgra = resized.into_raw();
    for px in bgra.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    (1920, 1080, bgra)
}

#[test]
#[ignore]
fn visual_qa_full_render_suite() {
    let out_dir = std::path::PathBuf::from(
        std::env::var("PRESENCE_QA_OUT_DIR").unwrap_or_else(|_| "target/qa_renders".to_string()),
    );
    std::fs::create_dir_all(&out_dir).unwrap();

    let raw_path = std::path::PathBuf::from(
        std::env::var("PRESENCE_QA_RAW_IMAGE")
            .expect("Set PRESENCE_QA_RAW_IMAGE=/path/to/portrait.jpg to run visual QA"),
    );
    let ref_path = std::path::PathBuf::from(
        std::env::var("PRESENCE_QA_REF_IMAGE").unwrap_or_else(|_| raw_path.to_string_lossy().into_owned()),
    );
    let bg_studio_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/backgrounds/Warm_Architect_Studio.png");

    let (w, h, raw_bgra) = load_bgra_1080p(&raw_path);
    let (ref_name, ref_stats) = ReferenceLookStats::analyze_image_file(&ref_path).expect("ref look");
    println!("Reference look '{ref_name}': {:?}", ref_stats);

    let bg_img = image::open(&bg_studio_path).expect("studio bg").to_rgba8();
    let (bg_w, bg_h) = bg_img.dimensions();
    let mut bg_bgra = bg_img.into_raw();
    for px in bg_bgra.chunks_exact_mut(4) {
        px.swap(0, 2);
    }

    let mut proc = StudioProcessor::new();
    let mut depth_eng = DepthAnythingEngine::load_default();
    let mut gpu = MetalStudioEngine::new().expect("Metal GPU init");
    gpu.upload_background_media(&bg_bgra, bg_w, bg_h);
    gpu.set_lower_third("Alex Rivera", "Presence 4K Studio");

    let parse_f32 = |k: &str, default: f32| -> f32 {
        std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
    };
    let face = FaceTrackingResult {
        face_detected: true,
        face_bounds: BoundingBox {
            x: parse_f32("PRESENCE_QA_FX", 0.40),
            y: parse_f32("PRESENCE_QA_FY", 0.14),
            width: parse_f32("PRESENCE_QA_FW", 0.21),
            height: parse_f32("PRESENCE_QA_FH", 0.46),
        },
        yaw_deg: parse_f32("PRESENCE_QA_YAW", 0.0),
        pitch_deg: parse_f32("PRESENCE_QA_PITCH", -6.0),
        roll_deg: parse_f32("PRESENCE_QA_ROLL", 0.0),
        ..Default::default()
    };

    let frame = VideoFrame {
        width: w,
        height: h,
        data: raw_bgra.clone(),
        captured_at: Instant::now(),
    };

    // Run warmup iterations so RVM recurrent memory, Depth Anything V2 EMA & Gaze360 filters converge cleanly!
    let mut ai_cfg = StudioConfig::default();
    ai_cfg.eye_contact_enabled = true;
    ai_cfg.eye_contact_strength = 1.10;
    ai_cfg.eye_vertical_lift = 0.16;
    ai_cfg.bg_mode = BackgroundMode::Blur;
    ai_cfg.relight_enabled = true;
    ai_cfg.hair_style = HairColorPreset::AuburnCopper; // triggers BiSeNet 19-class parsing

    let (mut ai_out, ()) = proc.process_camera_stage_frontier(
        &frame,
        &face,
        &ai_cfg,
        |_| {},
        || segment_person_ane(&frame.data, w, h, false),
        || depth_eng.as_mut().and_then(|d| d.estimate_depth(&frame.data, w, h)),
    );
    for _ in 0..7 {
        let (o, ()) = proc.process_camera_stage_frontier(
            &frame,
            &face,
            &ai_cfg,
            |_| {},
            || segment_person_ane(&frame.data, w, h, false),
            || depth_eng.as_mut().and_then(|d| d.estimate_depth(&frame.data, w, h)),
        );
        ai_out = o;
    }

    let fg = ai_out.face_geom;
    println!(
        "Frontier 5-Way AI: wall={:.2}ms (gaze={:.2}ms, rvm={:.2}ms, depth={:.2}ms, bisenet={:.2}ms) | depth_focus={:.3}",
        ai_out.telemetry.ai_wall_ms, ai_out.telemetry.gaze_ms, ai_out.telemetry.seg_ms,
        ai_out.telemetry.depth_ms, ai_out.telemetry.parse_ms, ai_out.depth_focus
    );
    println!(
        "Detected 478-pt FaceGeom: valid={} center=({:.3},{:.3}) r=({:.3},{:.3}) irisR=({:.3},{:.3}) irisL=({:.3},{:.3})",
        fg.valid, fg.face_cx, fg.face_cy, fg.face_rx, fg.face_ry,
        fg.iris_r_x, fg.iris_r_y, fg.iris_l_x, fg.iris_l_y
    );
    println!(
        "Gaze360 3D={:?}, active_gaze_ang={:?}, eye_offset={:?}",
        ai_out.telemetry.gaze3d_deg, ai_out.telemetry.active_gaze_ang, ai_out.telemetry.last_eye_offset_norm
    );

    // Save debug masks (Triple-Engine 3D Matte + Depth Anything V2 + BiSeNet RGB)
    if let Some((mw, mh, ref m)) = ai_out.rvm_mask {
        let mut vis = vec![0u8; (mw * mh * 4) as usize];
        for (i, &a) in m.iter().enumerate() {
            vis[i * 4] = a;
            vis[i * 4 + 1] = a;
            vis[i * 4 + 2] = a;
            vis[i * 4 + 3] = 255;
        }
        save_bgra_png(&out_dir.join("00_debug_rvm_matte.png"), mw, mh, &vis);
        gpu.push_person_mask(m, mw, mh);
    }
    if let Some((dw, dh, ref dm)) = ai_out.depth_map {
        let mut vis = vec![0u8; (dw * dh * 4) as usize];
        for (i, &d) in dm.iter().enumerate() {
            let v = (d >> 8) as u8;
            vis[i * 4] = v;
            vis[i * 4 + 1] = v;
            vis[i * 4 + 2] = v;
            vis[i * 4 + 3] = 255;
        }
        save_bgra_png(&out_dir.join("00_debug_depth_anything_v2.png"), dw, dh, &vis);
        gpu.push_depth_map(dm, dw, dh);
    }
    if let Some(ref fm) = ai_out.face_masks {
        let mut vis = fm.rgba.clone();
        // RGBA -> BGRA with opaque alpha for visualization (R=Skin, G=Hair, B=Clothes)
        for px in vis.chunks_exact_mut(4) {
            px.swap(0, 2);
            px[3] = 255;
        }
        save_bgra_png(&out_dir.join("00_debug_bisenet_rgb.png"), fm.width, fm.height, &vis);
        gpu.push_face_parsing_masks(&fm.rgba, fm.width, fm.height);
    }

    // Save Eye Contact HUD + Before/After close-up crop of eyes!
    let mut hud_cfg = ai_cfg.clone();
    hud_cfg.show_tracking_hud = true;
    let hud_out = proc.process_camera_stage(&frame, &face, &hud_cfg);
    save_bgra_png(&out_dir.join("01_eye_contact_hud.png"), w, h, &hud_out.eye_bgra);

    // Side-by-side 2x crop around the eyes: LEFT = Raw, RIGHT = Gaze360 + 1080p Optical Eye Contact!
    {
        let mid_x = (((fg.iris_r_x + fg.iris_l_x) * 0.5).clamp(0.2, 0.8) * w as f32) as usize;
        let mid_y = (((fg.iris_r_y + fg.iris_l_y) * 0.5).clamp(0.15, 0.8) * h as f32) as usize;
        let cw = 520usize;
        let ch = 220usize;
        let x0 = mid_x.saturating_sub(cw / 2).min(w as usize - cw);
        let y0 = mid_y.saturating_sub(ch / 2).min(h as usize - ch);
        let mut cmp = vec![0u8; (cw * 2) * ch * 4];
        for y in 0..ch {
            for x in 0..cw {
                let si = ((y0 + y) * w as usize + (x0 + x)) * 4;
                let di_l = (y * (cw * 2) + x) * 4;
                let di_r = (y * (cw * 2) + cw + x) * 4;
                cmp[di_l..di_l + 4].copy_from_slice(&raw_bgra[si..si + 4]);
                cmp[di_r..di_r + 4].copy_from_slice(&ai_out.eye_bgra[si..si + 4]);
            }
        }
        save_bgra_png(&out_dir.join("01_eyes_closeup_raw_vs_gaze360.png"), (cw * 2) as u32, ch as u32, &cmp);
    }

    gpu.push_source_frame(&ai_out.eye_bgra, None, &raw_bgra, w, h, false);
    gpu.push_pip_frame(&bg_bgra, bg_w, bg_h);

    let base_params = || -> MetalStudioParams {
        MetalStudioParams {
            src_w: w,
            src_h: h,
            out_w: 3840,
            out_h: 2160,
            preview_w: 1280,
            preview_h: 720,
            interp_alpha: 1.0,
            frame_gen_active: 0,
            denoise_strength: 0.35,
            upscale_sharpness: 0.65,
            skin_protection: 0.85,
            micro_grain: 0.12,
            lens_vignette: 0.16,
            face_cx: fg.face_cx,
            face_cy: fg.face_cy,
            face_valid: u32::from(fg.valid),
            face_rx: fg.face_rx,
            face_ry: fg.face_ry,
            nose_x: fg.nose_x,
            nose_y: fg.nose_y,
            chin_x: fg.chin_x,
            chin_y: fg.chin_y,
            mouth_l_x: fg.mouth_l_x,
            mouth_l_y: fg.mouth_l_y,
            mouth_r_x: fg.mouth_r_x,
            mouth_r_y: fg.mouth_r_y,
            mouth_open: fg.mouth_open,
            iris_r_x: fg.iris_r_x,
            iris_r_y: fg.iris_r_y,
            iris_r_rad: fg.iris_r_rad,
            iris_l_x: fg.iris_l_x,
            iris_l_y: fg.iris_l_y,
            iris_l_rad: fg.iris_l_rad,
            eye_r_open: fg.eye_r_open,
            eye_l_open: fg.eye_l_open,
            gaze_x: fg.gaze_x,
            gaze_y: fg.gaze_y,
            brow_lift: fg.brow_lift,
            head_yaw: fg.yaw_deg,
            head_pitch: fg.pitch_deg,
            head_roll: fg.roll_deg,
            depth_focus: ai_out.depth_focus,
            ..Default::default()
        }
    };

    // 2. DSLR Bokeh + MetalFX 4K + Natural Grade
    {
        let mut p = base_params();
        p.bg_mode = BackgroundMode::Blur.as_shader_id();
        p.bg_blur_strength = 0.72;
        p.bg_edge_refine = 0.80;
        p.exposure_ev = 0.12;
        p.contrast = 0.12;
        p.vibrance = 0.15;
        let (img, ms) = gpu.render_preview(p);
        println!("QA 02 DSLR Bokeh 4K MetalFX: {ms:.2}ms");
        save_bgra_png(&out_dir.join("02_bg_dslr_bokeh.png"), 1280, 720, &img);
    }

    // 3. Background Media Replacement (Warm Architect Studio) + Edge Despill + Light Wrap
    {
        let mut p = base_params();
        p.bg_mode = BackgroundMode::Replace.as_shader_id();
        p.bg_blur_strength = 0.25;
        p.bg_edge_refine = 0.85;
        p.bg_light_wrap = 0.45;
        let (img, ms) = gpu.render_preview(p);
        println!("QA 03 Media Replace 4K: {ms:.2}ms");
        save_bgra_png(&out_dir.join("03_bg_replace_studio.png"), 1280, 720, &img);
    }

    // 4. 3D Studio AI Relighting + Best-Day Reference Photo Look Transfer
    {
        let mut p = base_params();
        p.bg_mode = BackgroundMode::Blur.as_shader_id();
        p.bg_blur_strength = 0.65;
        p.relight_enabled = 1;
        p.relight_key_intensity = 0.65;
        p.relight_key_azimuth = 0.45;
        p.relight_key_warmth = 0.35;
        p.relight_rim_intensity = 0.55;
        p.relight_catchlights = 0.75;
        p.relight_fill_shadows = 0.45;
        p.grooming_enabled = 1;
        p.ref_look_active = 1;
        p.ref_look_strength = 0.75;
        p.ref_skin_r = ref_stats.skin_mean_rgb[0];
        p.ref_skin_g = ref_stats.skin_mean_rgb[1];
        p.ref_skin_b = ref_stats.skin_mean_rgb[2];
        p.ref_target_luma = ref_stats.target_luma;
        p.ref_key_azimuth = ref_stats.key_azimuth;
        p.ref_warmth_bias = ref_stats.warmth_bias;
        p.ref_sat_scale = ref_stats.sat_scale;
        let (img, ms) = gpu.render_preview(p);
        println!("QA 04 Relight + Reference Look: {ms:.2}ms");
        save_bgra_png(&out_dir.join("04_relight_reference_look.png"), 1280, 720, &img);
    }

    // 4B. Pure 3D Depth-Normal PBR Relighting Comparison: Strong Warm Left Key vs Cool Right Key!
    {
        let mut p_l = base_params();
        p_l.bg_mode = BackgroundMode::Blur.as_shader_id();
        p_l.bg_blur_strength = 0.72;
        p_l.relight_enabled = 1;
        p_l.relight_key_intensity = 0.85;
        p_l.relight_key_azimuth = -0.85;
        p_l.relight_key_warmth = 0.55;
        p_l.relight_rim_intensity = 0.70;
        p_l.relight_catchlights = 0.80;
        let (img_l, _) = gpu.render_preview(p_l);

        let mut p_r = p_l;
        p_r.relight_key_azimuth = 0.85;
        p_r.relight_key_warmth = -0.35;
        let (img_r, _) = gpu.render_preview(p_r);

        // Save left-half = Left Key, right-half = Right Key split comparison + full left key!
        save_bgra_png(&out_dir.join("04b_relight_3d_left_key.png"), 1280, 720, &img_l);
        save_bgra_png(&out_dir.join("04c_relight_3d_right_key.png"), 1280, 720, &img_r);
    }

    // 5. Grooming: Skin Polish + Clean-Shaven + Jaw Sculpt + Resting Smile + Teeth/Eye Brighten
    {
        let mut p = base_params();
        p.bg_mode = BackgroundMode::Blur.as_shader_id();
        p.bg_blur_strength = 0.55;
        p.grooming_enabled = 1;
        p.skin_smooth = 0.65;
        p.jaw_sculpt = 0.55;
        p.clean_shaven = 0.85;
        p.smile_assist = 0.75;
        p.teeth_eye_brighten = 0.60;
        let (img, ms) = gpu.render_preview(p);
        println!("QA 05 Grooming/Shave/Smile/Sculpt: {ms:.2}ms");
        save_bgra_png(&out_dir.join("05_grooming_shave_smile.png"), 1280, 720, &img);
    }

    // 6. BiSeNet Hair Color (Auburn Copper) + Virtual Wardrobe (Charcoal Suit)
    {
        let mut p = base_params();
        p.bg_mode = BackgroundMode::Blur.as_shader_id();
        p.bg_blur_strength = 0.55;
        p.hair_style = HairColorPreset::AuburnCopper.as_shader_id();
        p.hair_intensity = 0.80;
        p.wardrobe_style = WardrobePreset::CharcoalSuit.as_shader_id();
        p.wardrobe_intensity = 0.90;
        let (img, ms) = gpu.render_preview(p);
        println!("QA 06 Hair + Virtual Wardrobe: {ms:.2}ms");
        save_bgra_png(&out_dir.join("06_hair_and_wardrobe.png"), 1280, 720, &img);
    }

    // 7A. 3D Tracked Studio Glasses + Lower-Third + PiP
    {
        let mut p = base_params();
        p.bg_mode = BackgroundMode::Blur.as_shader_id();
        p.creative_filter = CreativeFilter::StudioGlasses.as_shader_id();
        p.lower_third_enabled = 1;
        p.pip_enabled = 1;
        p.pip_corner = PipCorner::BottomRight.as_shader_id();
        p.pip_scale = 0.25;
        let (img, ms) = gpu.render_preview(p);
        println!("QA 07 Glasses + Lower-Third + PiP: {ms:.2}ms");
        save_bgra_png(&out_dir.join("07_glasses_lowerthird_pip.png"), 1280, 720, &img);
    }

    // 7B. Depth-Ordered Neon Halo
    {
        let mut p = base_params();
        p.bg_mode = BackgroundMode::Remove.as_shader_id();
        p.bg_removal_style = BackgroundRemovalStyle::StudioDark.as_shader_id();
        p.creative_filter = CreativeFilter::NeonHalo.as_shader_id();
        let (img, _) = gpu.render_preview(p);
        save_bgra_png(&out_dir.join("08_neon_halo_dark.png"), 1280, 720, &img);
    }

    // 8. Live 3D VTuber Avatars (Anime Cel + Studio Sculpt + Cyber Droid)
    for (fname, mode) in [
        ("09_vtuber_anime.png", AvatarMode::AnimeCel),
        ("10_vtuber_sculpt.png", AvatarMode::StudioSculpt),
        ("11_vtuber_cyber.png", AvatarMode::CyberDroid),
    ] {
        let mut p = base_params();
        p.bg_mode = BackgroundMode::Replace.as_shader_id();
        p.bg_blur_strength = 0.45;
        p.avatar_mode = mode.as_shader_id();
        p.head_yaw = 12.0;
        p.head_pitch = -4.0;
        p.head_roll = 5.0;
        p.mouth_open = 0.35;
        let (img, ms) = gpu.render_preview(p);
        println!("QA {fname}: {ms:.2}ms");
        save_bgra_png(&out_dir.join(fname), 1280, 720, &img);
    }

    let _ = pack_vrm_vertices(&[]);
}

#[test]
#[ignore]
fn visual_qa_red_cinema_4k() {
    let out_dir = std::path::PathBuf::from(
        "/Users/rywo/.gemini/antigravity/brain/0898b473-60c2-4677-ae11-3b222bc73cf6/scratch/red_qa",
    );
    std::fs::create_dir_all(&out_dir).unwrap();

    let raw_path = Path::new(
        "/Users/rywo/.gemini/antigravity/brain/0898b473-60c2-4677-ae11-3b222bc73cf6/webcam_home_office_test_v2_1797615709248.jpg",
    );
    // Simulate a cheap, soft, noisy 1080p webcam feed (downscale 960x540 -> upscale 1920x1080 + CMOS noise!)
    let img = image::open(raw_path).expect("portrait");
    let soft = img
        .resize_exact(960, 540, FilterType::Triangle)
        .resize_exact(1920, 1080, FilterType::Triangle)
        .to_rgba8();
    let (w, h) = (1920u32, 1080u32);
    let mut raw_bgra = soft.into_raw();
    let mut seed: u32 = 0x9e3779b9;
    for px in raw_bgra.chunks_exact_mut(4) {
        px.swap(0, 2);
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let luma_n = (((seed >> 24) & 0xFF) as i32 - 128) / 18; // ±7 luma webcam noise
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let chroma_n = (((seed >> 24) & 0xFF) as i32 - 128) / 28; // subtle webcam color blotch
        px[0] = (px[0] as i32 + luma_n + chroma_n).clamp(0, 255) as u8;
        px[1] = (px[1] as i32 + luma_n).clamp(0, 255) as u8;
        px[2] = (px[2] as i32 + luma_n - chroma_n).clamp(0, 255) as u8;
    }

    let mut proc = StudioProcessor::new();
    let mut depth_eng = DepthAnythingEngine::load_default();
    let mut gpu = MetalStudioEngine::new().expect("Metal GPU init");

    let face = FaceTrackingResult {
        face_detected: true,
        face_bounds: BoundingBox {
            x: 0.31,
            y: 0.24,
            width: 0.16,
            height: 0.42,
        },
        ..Default::default()
    };
    let frame = VideoFrame {
        width: w,
        height: h,
        data: raw_bgra.clone(),
        captured_at: Instant::now(),
    };
    let cfg = StudioConfig::default();
    let (ai_out, ()) = proc.process_camera_stage_frontier(
        &frame,
        &face,
        &cfg,
        |_| {},
        || segment_person_ane(&frame.data, w, h, true),
        || depth_eng.as_mut().and_then(|d| d.estimate_depth(&frame.data, w, h)),
    );
    let fg = ai_out.face_geom;
    if let Some((mw, mh, ref mask)) = ai_out.rvm_mask {
        gpu.push_person_mask(mask, mw, mh);
    }
    let depth_focus = ai_out.depth_focus;
    if let Some((dw, dh, ref depth_r16)) = ai_out.depth_map {
        gpu.push_depth_map(depth_r16, dw, dh);
    }
    gpu.push_source_frame(&raw_bgra, None, &raw_bgra, w, h, true);

    let make_params = |bg_mode: BackgroundMode, split: bool| -> MetalStudioParams {
        MetalStudioParams {
            src_w: w,
            src_h: h,
            out_w: 3840,
            out_h: 2160,
            preview_w: 1280,
            preview_h: 720,
            denoise_strength: cfg.denoise_strength,
            upscale_sharpness: cfg.upscale_sharpness,
            skin_protection: cfg.skin_protection,
            micro_grain: cfg.micro_grain,
            lens_vignette: cfg.lens_vignette,
            exposure_ev: cfg.exposure_ev,
            contrast: cfg.contrast,
            highlights: cfg.highlights,
            shadows: cfg.shadows,
            temperature: cfg.temperature,
            tint: cfg.tint,
            saturation: cfg.saturation,
            vibrance: cfg.vibrance,
            clarity: cfg.clarity,
            color_preset: cfg.color_preset.as_shader_id(),
            bg_mode: bg_mode.as_shader_id(),
            bg_blur_strength: cfg.bg_blur_strength,
            bg_edge_refine: cfg.bg_edge_refine,
            bg_light_wrap: cfg.bg_light_wrap,
            face_valid: u32::from(fg.valid),
            face_cx: if fg.valid { fg.face_cx } else { 0.39 },
            face_cy: if fg.valid { fg.face_cy } else { 0.45 },
            face_rx: if fg.valid { fg.face_rx } else { 0.085 },
            face_ry: if fg.valid { fg.face_ry } else { 0.19 },
            depth_focus,
            cinema_bloom: cfg.cinema_bloom,
            subject_separation: cfg.subject_separation,
            neural_sr_enabled: u32::from(cfg.neural_sr_enabled),
            show_before_after: u32::from(split),
            ..Default::default()
        }
    };

    // Warm-up once so MPSGraph compiles its kernels
    let _ = gpu.render_preview(make_params(BackgroundMode::Blur, false));

    let t0 = Instant::now();
    let (split_img, gpu_ms) = gpu.render_preview(make_params(BackgroundMode::Blur, true));
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("RED 4K Split (Blur ON, Neural 2x SR={}, MetalFX={}): wall={wall_ms:.2}ms gpu={gpu_ms:.2}ms",
             gpu.neural_sr_active(), gpu.metalfx_active());
    save_bgra_png(&out_dir.join("01_red_split_compare.png"), 1280, 720, &split_img);

    let (full_img, _) = gpu.render_preview(make_params(BackgroundMode::Blur, false));
    save_bgra_png(&out_dir.join("02_red_full_4k_preview.png"), 1280, 720, &full_img);

    let (room_img, _) = gpu.render_preview(make_params(BackgroundMode::Off, false));
    save_bgra_png(&out_dir.join("04_red_no_blur_raw_room.png"), 1280, 720, &room_img);

    // 1:1 native 4K pixel-peep crop comparing noisy webcam vs Neural 2x SR + RED Cinema 4K!
    let (fw, fh, full_4k) = gpu.read_full_resolution_bgra(3840, 2160).expect("4k readback");
    let raw_4k = image::imageops::resize(
        &RgbaImage::from_raw(w, h, {
            let mut r = raw_bgra.clone();
            for p in r.chunks_exact_mut(4) { p.swap(0, 2); }
            r
        }).unwrap(),
        fw,
        fh,
        FilterType::Triangle,
    );
    let mut red_4k_rgba = full_4k;
    for p in red_4k_rgba.chunks_exact_mut(4) { p.swap(0, 2); }
    let red_4k = RgbaImage::from_raw(fw, fh, red_4k_rgba).unwrap();

    // Crop right over the subject's eyes, glasses, nose, mouth & hair at 1:1 4K resolution!
    let (cx, cy, cw, ch) = (1540u32, 560u32, 680u32, 680u32);
    let mut cmp = RgbaImage::new(cw * 2 + 4, ch);
    for y in 0..ch {
        for x in 0..cw {
            cmp.put_pixel(x, y, *raw_4k.get_pixel(cx + x, cy + y));
            cmp.put_pixel(cw + 4 + x, y, *red_4k.get_pixel(cx + x, cy + y));
        }
        for dx in 0..4 {
            cmp.put_pixel(cw + dx, y, image::Rgba([240, 240, 245, 255]));
        }
    }
    cmp.save(out_dir.join("03_red_1to1_crop_compare.png")).unwrap();
    println!("Saved RED Cinema 4K QA renders to {}", out_dir.display());
}
