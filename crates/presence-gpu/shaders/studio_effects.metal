// ============================================================================
// PRESENCE STUDIO GPU EFFECTS:
// - 3D Studio AI Relighting (Face-Normal Key Light, Rim Backlight, Eye Catchlights)
// - Grooming & Expression Assist (Frequency-Separation Skin, Double-Chin Sculpt,
//   Clean-Shaven, Resting Smile, Teeth/Eye Brighten, Reference-Photo Look Transfer)
// - BiSeNet 19-Class Neural Hair Color & Virtual Wardrobe
// - Real-Time 60 FPS 3D SDF Raymarched VTuber Avatars + Custom VRM 3D Rasterizer
// - 478-pt 3D Tracked Creative Filters, Dual-Cam PiP & Retina Broadcast Lower-Third
// ============================================================================

inline float3 hair_target_color(uint style) {
    if (style == 1u) return float3(0.06, 0.06, 0.08); // Jet Black
    if (style == 2u) return float3(0.92, 0.87, 0.72); // Platinum Blonde
    if (style == 3u) return float3(0.68, 0.24, 0.11); // Auburn Copper
    if (style == 4u) return float3(0.76, 0.79, 0.84); // Silver Fox
    if (style == 5u) return float3(0.32, 0.36, 0.94); // Electric Indigo
    if (style == 6u) return float3(0.88, 0.56, 0.62); // Rose Gold
    return float3(0.5);
}

inline float3 wardrobe_target_color(uint style) {
    if (style == 1u) return float3(0.18, 0.19, 0.22); // Charcoal Studio Suit
    if (style == 2u) return float3(0.09, 0.14, 0.27); // Midnight Navy
    if (style == 3u) return float3(0.91, 0.91, 0.93); // Crisp Studio White
    if (style == 4u) return float3(0.07, 0.07, 0.08); // Matte Black
    if (style == 5u) return float3(0.22, 0.27, 0.20); // Olive Studio
    return float3(0.5);
}

// ============================================================================
// KERNEL 1A: Studio Sculpt, Frequency-Separation Grooming, Hair/Wardrobe & 3D Relighting
// ============================================================================
kernel void studio_face_sculpt_and_style(
    texture2d<float, access::sample> clean_tex   [[texture(0)]],
    texture2d<float, access::sample> parsing_tex [[texture(1)]],
    texture2d<float, access::write>  styled_tex  [[texture(2)]],
    texture2d<float, access::sample> depth_tex   [[texture(3)]],
    constant StudioParams& p                     [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.src_w || gid.y >= p.src_h) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 inv_src = 1.0 / float2(p.src_w, p.src_h);
    float2 uv = (float2(gid) + 0.5) * inv_src;
    float aspect = float(p.src_w) / max(float(p.src_h), 1.0);

    float4 orig4 = clean_tex.sample(s, uv);
    float fg_alpha = orig4.a;

    // 1. Face-Guided Geometric Sculpting (Double-Chin / Jawline Lift + Resting Smile Assist)
    //    Strictly gated by foreground alpha so background walls NEVER bend!
    float2 sample_uv = uv;
    if (p.grooming_enabled != 0u && p.face_valid != 0u && fg_alpha > 0.25) {
        // A. Double-Chin / Jawline Contour Lift
        if (p.jaw_sculpt > 0.01) {
            float2 chin_p = float2(p.chin_x, p.chin_y);
            float2 rel = (uv - chin_p) / float2(max(p.face_rx * 1.15, 0.04), max(p.face_ry * 0.55, 0.03));
            float r2 = dot(rel, rel);
            if (r2 < 1.8) {
                float w_chin = exp(-r2 * 1.9) * smoothstep(-0.35, 0.35, rel.y + 0.25);
                // Pull submental/jaw pixels gently upward & slightly inward
                float2 pull = float2(rel.x * 0.010, 0.022) * (p.jaw_sculpt * w_chin * fg_alpha);
                sample_uv += pull;
            }
        }

        // B. Resting Expression / Gentle Smile Assist (auto-fades out when talking or laughing!)
        if (p.smile_assist > 0.01) {
            float talk_fade = 1.0 - smoothstep(0.08, 0.32, p.mouth_open);
            float eff_smile = p.smile_assist * talk_fade * fg_alpha;
            if (eff_smile > 0.01) {
                float2 ml = float2(p.mouth_l_x, p.mouth_l_y);
                float2 mr = float2(p.mouth_r_x, p.mouth_r_y);
                float mw = max(length((mr - ml) * float2(aspect, 1.0)), 0.03);
                // Wider soft radius lifts mouth corners & cheek apples together for a warm natural smile
                float rad = mw * 0.48;

                float2 dl = (uv - ml) * float2(aspect, 1.0);
                float2 dr = (uv - mr) * float2(aspect, 1.0);
                float wl = exp(-dot(dl, dl) / max(rad * rad, 1e-4));
                float wr = exp(-dot(dr, dr) / max(rad * rad, 1e-4));

                // Sample slightly lower & inward so mouth corners gently lift upward and slightly wider
                sample_uv.y += (wl + wr) * eff_smile * (mw * 0.145);
                sample_uv.x += (wl - wr) * eff_smile * (mw * 0.045) / aspect;
            }
        }
    }

    float4 c4 = clean_tex.sample(s, clamp(sample_uv, float2(0.0), float2(1.0)));
    float3 c = c4.rgb;
    float alpha = c4.a;

    // Sample BiSeNet 19-class semantic masks (R=skin, G=hair, B=clothes, A=teeth/lips)
    float4 sem = (p.has_face_parsing != 0u) ? parsing_tex.sample(s, sample_uv) : float4(0.0);
    float skin_sem = (p.has_face_parsing != 0u) ? sem.r : skin_mask_srgb(c);
    float hair_sem = sem.g;
    float cloth_sem = sem.b;
    float teeth_sem = (p.has_face_parsing != 0u)
        ? smoothstep(0.32, 0.48, sem.a) * (1.0 - smoothstep(0.54, 0.72, sem.a))
        : 0.0;

    // 2. Frequency-Separation Studio Skin Polish (keeps micro-pores, removes blotches & dark circles)
    if (p.grooming_enabled != 0u && p.skin_smooth > 0.02 && skin_sem > 0.05) {
        float3 low_sum = c;
        float w_sum = 1.0;
        float sigma_c = 0.065 + 0.055 * p.skin_smooth;
        float inv_2s2 = 1.0 / (2.0 * sigma_c * sigma_c);
        for (int dy = -2; dy <= 2; dy++) {
            for (int dx = -2; dx <= 2; dx++) {
                if (dx == 0 && dy == 0) continue;
                float3 nb = clean_tex.sample(s, sample_uv + float2(dx, dy) * inv_src * 2.2).rgb;
                float dc2 = dot(nb - c, nb - c);
                float wt = exp(-0.16 * float(dx * dx + dy * dy) - dc2 * inv_2s2);
                low_sum += nb * wt;
                w_sum += wt;
            }
        }
        float3 low_freq = low_sum / max(w_sum, 1e-4);
        float3 high_freq = c - low_freq;
        // Retain 45% natural skin pore texture so face never looks plastic!
        float3 polished = clamp(low_freq + high_freq * (1.0 - 0.52 * p.skin_smooth), 0.0, 1.0);
        c = mix(c, polished, clamp(skin_sem * p.skin_smooth * 0.85, 0.0, 0.85));
    }

    // 3. Clean-Shaven / Beard Shadow Softening (lower cheeks, jaw, chin & upper lip zone)
    if (p.grooming_enabled != 0u && p.clean_shaven > 0.02 && p.face_valid != 0u) {
        float2 mouth_c = 0.5 * (float2(p.mouth_l_x, p.mouth_l_y) + float2(p.mouth_r_x, p.mouth_r_y));
        float2 chin_p = float2(p.chin_x, p.chin_y);
        float2 beard_c = mix(mouth_c, chin_p, 0.44);
        float2 b_rel = (sample_uv - beard_c) / float2(max(p.face_rx * 0.92, 0.04), max(p.face_ry * 0.52, 0.03));
        float beard_zone = exp(-dot(b_rel, b_rel) * 1.45)
            * smoothstep(-0.08, 0.16, sample_uv.y - (mouth_c.y - p.face_ry * 0.18));
        // Strictly protect lips/mouth interior AND nose tip
        float2 nose_d = (sample_uv - float2(p.nose_x, p.nose_y + p.face_ry * 0.12)) /
                        float2(max(p.face_rx * 0.28, 0.02), max(p.face_ry * 0.22, 0.02));
        float nose_guard = smoothstep(0.55, 1.15, length(nose_d));
        float lip_guard = 1.0 - smoothstep(0.24, 0.55, sem.a);
        // Restrict strictly to skin pixels so dark hoodies/collars below chin never turn beige
        float skin_gate = (p.has_face_parsing != 0u) ? smoothstep(0.15, 0.55, sem.r) : fg_alpha;
        float zone_w = clamp(beard_zone * lip_guard * nose_guard * skin_gate * fg_alpha * p.clean_shaven, 0.0, 1.0);
        if (zone_w > 0.02) {
            // Sample clean upper-cheek reference skin tone (average both cheeks)
            float2 ch_l = clamp(float2(p.face_cx - p.face_rx * 0.44, p.face_cy - p.face_ry * 0.06), float2(0.0), float2(1.0));
            float2 ch_r = clamp(float2(p.face_cx + p.face_rx * 0.44, p.face_cy - p.face_ry * 0.06), float2(0.0), float2(1.0));
            float3 cheek_ref = 0.5 * (clean_tex.sample(s, ch_l).rgb + clean_tex.sample(s, ch_r).rgb);

            // Multi-radius blur dissolves dark stubble speckles while preserving macro 3D chin lighting
            float3 smooth_nb = (
                clean_tex.sample(s, sample_uv + float2( inv_src.x * 4.0, 0.0)).rgb +
                clean_tex.sample(s, sample_uv + float2(-inv_src.x * 4.0, 0.0)).rgb +
                clean_tex.sample(s, sample_uv + float2(0.0,  inv_src.y * 4.0)).rgb +
                clean_tex.sample(s, sample_uv + float2(0.0, -inv_src.y * 4.0)).rgb +
                clean_tex.sample(s, sample_uv + float2( inv_src.x * 7.5,  inv_src.y * 5.0)).rgb +
                clean_tex.sample(s, sample_uv + float2(-inv_src.x * 7.5,  inv_src.y * 5.0)).rgb +
                clean_tex.sample(s, sample_uv + float2( inv_src.x * 7.5, -inv_src.y * 5.0)).rgb +
                clean_tex.sample(s, sample_uv + float2(-inv_src.x * 7.5, -inv_src.y * 5.0)).rgb
            ) * 0.125;

            float y_c = luma(c);
            float y_sm = luma(smooth_nb);
            float y_ref = max(luma(cheek_ref), 0.18);
            // Measure cool/dark blue-grey stubble shadow relative to warm cheek complexion
            float dark_stubble = smoothstep(0.02, 0.36, (y_ref - y_c) / y_ref);
            float macro_shade = clamp((y_sm / y_ref) * 0.52 + 0.52, 0.64, 1.04);
            float3 warm_clean_skin = cheek_ref * macro_shade;
            // Neutralize grey/blue stubble follicles cleanly toward warm cheek skin tone
            float3 shaved = mix(smooth_nb, warm_clean_skin, 0.58 + 0.34 * dark_stubble);
            c = mix(c, clamp(shaved, 0.0, 1.0), clamp(zone_w * (0.68 + 0.26 * dark_stubble), 0.0, 0.92));
        }
    }

    // 4. Teeth Whitening & Eye Sclera Brightening
    if (p.grooming_enabled != 0u && p.teeth_eye_brighten > 0.02) {
        if (teeth_sem > 0.15) {
            float yt = luma(c);
            float3 whiter = mix(c, float3(min(yt * 1.12 + 0.05, 0.98)), 0.45 * p.teeth_eye_brighten);
            c = mix(c, whiter, teeth_sem);
        }
        if (p.face_valid != 0u) {
            float2 er = (sample_uv - float2(p.iris_r_x, p.iris_r_y)) * float2(aspect, 1.0);
            float2 el = (sample_uv - float2(p.iris_l_x, p.iris_l_y)) * float2(aspect, 1.0);
            float eye_rad = max(p.iris_r_rad * 2.4, 0.012);
            float in_eye = max(exp(-dot(er, er) / (eye_rad * eye_rad)), exp(-dot(el, el) / (eye_rad * eye_rad)));
            float yc = luma(c);
            float sat_c = (max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b))) / max(yc, 0.05);
            float sclera_w = in_eye * smoothstep(0.35, 0.62, yc) * (1.0 - smoothstep(0.14, 0.34, sat_c));
            c = mix(c, clamp(c * (1.0 + 0.14 * p.teeth_eye_brighten) + float3(0.01, 0.015, 0.025) * p.teeth_eye_brighten, 0.0, 1.0), sclera_w * 0.75);
        }
    }

    // 5. Reference-Photo Look Transfer ("Best Day" Photo skin warmth, luminance & contrast match)
    if (p.grooming_enabled != 0u && p.ref_look_active != 0u && p.ref_look_strength > 0.02) {
        float str = clamp(p.ref_look_strength, 0.0, 1.0);
        float3 ref_skin = float3(p.ref_skin_r, p.ref_skin_g, p.ref_skin_b);
        float ref_luma = max(luma(ref_skin), 0.18);
        float cur_luma = max(luma(c), 0.06);

        // Skin-specific warmth & complexion matching (soft highlight shoulder prevents forehead blowout)
        if (skin_sem > 0.05) {
            float3 ratio = clamp(ref_skin / max(float3(0.70, 0.56, 0.47), float3(0.1)), float3(0.80), float3(1.18));
            float luma_gain = clamp(mix(1.0, ref_luma / max(cur_luma, 0.28), 0.22), 0.88, 1.12);
            float3 target_skin = c * ratio * luma_gain;
            float3 headroom = max(float3(1.0) - c, float3(0.0));
            float3 delta = target_skin - c;
            float3 soft_delta = select(delta, delta * smoothstep(0.0, 0.38, headroom), delta > float3(0.0));
            float3 matched_skin = clamp(c + soft_delta, 0.0, 1.0);
            c = mix(c, matched_skin, skin_sem * str * 0.62);
        }
        // Scene-wide warmth & saturation tone harmonize (headroom-safe)
        float3 warm_mul = float3(1.0 + p.ref_warmth_bias * 0.20 * str, 1.0, 1.0 - p.ref_warmth_bias * 0.20 * str);
        float3 w_delta = c * (warm_mul - 1.0);
        float3 w_head = max(float3(1.0) - c, float3(0.0));
        c = clamp(c + select(w_delta, w_delta * smoothstep(0.0, 0.30, w_head), w_delta > float3(0.0)), 0.0, 1.0);
        float yg = luma(c);
        c = clamp(mix(float3(yg), c, mix(1.0, p.ref_sat_scale, str * 0.55)), 0.0, 1.0);
    }

    // 6. Neural Hair Color & Studio Sheen (BiSeNet class 17 strand-accurate hair mask)
    if (p.hair_style != 0u && hair_sem > 0.04 && p.hair_intensity > 0.02) {
        float3 target_h = hair_target_color(p.hair_style);
        float hy = luma(c);
        // Preserve natural hair lighting, highlights, and strand depth!
        float sheen = pow(clamp(hy * 1.15, 0.0, 1.0), 2.4) * 0.16;
        float3 dyed = clamp(target_h * (0.28 + 1.18 * hy) + float3(sheen), 0.0, 1.0);
        c = mix(c, dyed, clamp(hair_sem * p.hair_intensity * 0.88, 0.0, 0.90));
    }

    // 7. Virtual Wardrobe Transform (BiSeNet class 16 cloth mask — pure studio attire with zero original hue bleed)
    if (p.wardrobe_style != 0u && cloth_sem > 0.04 && p.wardrobe_intensity > 0.02) {
        float3 target_w = wardrobe_target_color(p.wardrobe_style);
        float cy = luma(c);
        // Smooth local fabric brightness so loud prints/logos dissolve while keeping real fabric folds & shadows!
        float fold_y = 0.25 * (
            luma(clean_tex.sample(s, sample_uv + float2( inv_src.x * 5.0, 0.0)).rgb) +
            luma(clean_tex.sample(s, sample_uv + float2(-inv_src.x * 5.0, 0.0)).rgb) +
            luma(clean_tex.sample(s, sample_uv + float2(0.0,  inv_src.y * 5.0)).rgb) +
            luma(clean_tex.sample(s, sample_uv + float2(0.0, -inv_src.y * 5.0)).rgb)
        );
        float shading = clamp(mix(cy, fold_y, 0.62) * 1.28 + 0.16, 0.20, 1.25);
        float3 styled_cloth = clamp(target_w * shading, 0.0, 1.0);
        // Strictly exclude facial skin pixels at the jawline while fully replacing garment chroma
        float cloth_solid = smoothstep(0.24, 0.58, cloth_sem) * (1.0 - smoothstep(0.18, 0.45, skin_sem));
        c = mix(c, styled_cloth, clamp(cloth_solid * p.wardrobe_intensity, 0.0, 1.0));
    }

    // 8. True 3D Surface-Normal PBR Studio AI Relighting (Depth Anything V2 ANE Normals + Softbox Key + GGX Sheen + 3D Rim!)
    if (p.relight_enabled != 0u) {
        float key_az = (p.grooming_enabled != 0u && p.ref_look_active != 0u && p.ref_look_strength > 0.15)
            ? mix(p.relight_key_azimuth, p.ref_key_azimuth, p.ref_look_strength * 0.65)
            : p.relight_key_azimuth;

        float3 L = normalize(float3(key_az * 1.18, -0.36, 0.70));
        float3 V = float3(0.0, 0.0, 1.0);
        float3 H = normalize(L + V);
        float3 key_tint = float3(
            1.0 + p.relight_key_warmth * 0.20,
            1.0 + p.relight_key_warmth * 0.05,
            1.0 - p.relight_key_warmth * 0.22
        );

        // Reconstruct true per-pixel 3D surface normal from CoreML Depth Anything V2 across the entire person!
        float3 N_depth = float3(0.0, 0.0, 1.0);
        bool use_depth_n = (p.has_depth != 0u && fg_alpha > 0.08);
        if (use_depth_n) {
            float2 inv_d = 3.2 / float2(max(float(depth_tex.get_width()), 1.0), max(float(depth_tex.get_height()), 1.0));
            // Smooth Sobel-like 8-tap depth gradient suppresses fine sensor quantization while resolving nose, cheeks, glasses & hands!
            float d_tl = depth_tex.sample(s, sample_uv + float2(-inv_d.x, -inv_d.y)).r;
            float d_t  = depth_tex.sample(s, sample_uv + float2( 0.0,     -inv_d.y)).r;
            float d_tr = depth_tex.sample(s, sample_uv + float2( inv_d.x, -inv_d.y)).r;
            float d_l  = depth_tex.sample(s, sample_uv + float2(-inv_d.x,  0.0    )).r;
            float d_r  = depth_tex.sample(s, sample_uv + float2( inv_d.x,  0.0    )).r;
            float d_bl = depth_tex.sample(s, sample_uv + float2(-inv_d.x,  inv_d.y)).r;
            float d_b  = depth_tex.sample(s, sample_uv + float2( 0.0,      inv_d.y)).r;
            float d_br = depth_tex.sample(s, sample_uv + float2( inv_d.x,  inv_d.y)).r;

            float dz_dx = ((d_tr + 2.0 * d_r + d_br) - (d_tl + 2.0 * d_l + d_bl)) * 0.125;
            float dz_dy = ((d_bl + 2.0 * d_b + d_br) - (d_tl + 2.0 * d_t + d_tr)) * 0.125;
            // Clamp huge silhouette edge jumps so normals stay physically smooth right up to hair/jaw contours
            dz_dx = clamp(dz_dx, -0.11, 0.11);
            dz_dy = clamp(dz_dy, -0.11, 0.11);
            // Higher disparity = closer to lens (+Z), so surface normal tilts opposite to disparity gradient!
            N_depth = normalize(float3(-dz_dx * 14.5, -dz_dy * 14.5, 1.0));
        }

        if (fg_alpha > 0.08) {
            float face_falloff = 0.0;
            float3 N = N_depth;

            if (p.face_valid != 0u) {
                float2 f_rel = (sample_uv - float2(p.face_cx, p.face_cy)) /
                               float2(max(p.face_rx * 1.48, 0.05), max(p.face_ry * 1.48, 0.06));
                float r2 = dot(f_rel, f_rel);
                face_falloff = exp(-r2 * 0.85) * fg_alpha;

                // Analytical macro head-pose normal fused with real Depth Anything V2 3D nose/cheek/brow normals!
                float nx = clamp(f_rel.x + p.head_yaw * 0.012, -0.95, 0.95);
                float ny = clamp(f_rel.y - p.head_pitch * 0.012, -0.95, 0.95);
                float nz = sqrt(max(1.0 - nx * nx - ny * ny, 0.08));
                float3 N_ellip = normalize(float3(nx, ny, nz));
                N = use_depth_n ? normalize(mix(N_ellip, N_depth, 0.76)) : N_ellip;
            }

            // Full-subject weight: 100% on face + 62% physical 3D relighting across neck, hands, hair & clothes when depth active!
            float body_w = use_depth_n ? (smoothstep(0.10, 0.65, fg_alpha) * 0.62) : 0.0;
            float lit_w = max(face_falloff, body_w);

            if (lit_w > 0.01) {
                float ndotl = max(dot(N, L), 0.0);
                float wrap_ndotl = clamp((dot(N, L) + 0.42) / 1.42, 0.0, 1.0);
                float ndoth = max(dot(N, H), 0.0);
                // Soft physically-based softbox specular sheen on cheekbones, nose bridge & hair strands
                float spec_w = (skin_sem * 0.85 + hair_sem * 0.65 + 0.15) * (use_depth_n ? 1.0 : 0.45);
                float spec = pow(ndoth, 18.0) * 0.14 * spec_w * p.relight_key_intensity * lit_w;

                float key_boost = p.relight_key_intensity * lit_w * (0.10 + 0.42 * wrap_ndotl);
                // Soft filmic highlight compression keeps forehead/cheek highlights creamy & never blown out!
                float3 headroom = max(float3(1.0) - c, float3(0.0));
                float3 soft_shoulder = 0.18 + 0.82 * smoothstep(0.0, 0.48, headroom);
                float3 key_add = (c * key_boost + float3(spec)) * key_tint * soft_shoulder;
                // Directional 3D shadow sculpting creates cinematic Rembrandt depth on the far cheek & under jaw!
                float shadow_side = (1.0 - ndotl) * p.relight_key_intensity * lit_w * (use_depth_n ? 0.16 : 0.12);
                c = clamp(c + key_add - c * shadow_side, 0.0, 1.0);
            }

            // Soft Under-Eye & Shadow Fill Lift
            if (p.relight_fill_shadows > 0.02 && face_falloff > 0.02) {
                float y_cur = luma(c);
                float dark_m = pow(1.0 - clamp(y_cur, 0.0, 1.0), 2.2) * face_falloff;
                c = clamp(c + c * (p.relight_fill_shadows * 0.48 * dark_m), 0.0, 1.0);
            }

            // DSLR Softbox Iris Specular Catchlights (makes eyes sparkle on camera!)
            if (p.face_valid != 0u && p.relight_catchlights > 0.02) {
                float2 cl_off = float2(key_az * 0.35, -0.35);
                for (int ei = 0; ei < 2; ei++) {
                    float2 ic = (ei == 0) ? float2(p.iris_r_x, p.iris_r_y) : float2(p.iris_l_x, p.iris_l_y);
                    float ir = (ei == 0) ? p.iris_r_rad : p.iris_l_rad;
                    float e_open = (ei == 0) ? p.eye_r_open : p.eye_l_open;
                    float2 cl_pos = ic + float2(cl_off.x * ir, cl_off.y * ir * aspect);
                    float2 d = (sample_uv - cl_pos) * float2(aspect, 1.0);
                    float spot_r = max(ir * 0.24, 0.0014);
                    float gl = exp(-dot(d, d) / (spot_r * spot_r)) * smoothstep(0.25, 0.55, e_open);
                    c = clamp(c + float3(0.95, 0.97, 1.0) * (gl * p.relight_catchlights * 0.65), 0.0, 1.0);
                }
            }
        }

        // True 3D Continuous Grazing-Fresnel + Hair Silhouette Studio Rim Backlight (ZERO hard banding!)
        if (p.relight_rim_intensity > 0.02 && (p.bg_has_mask != 0u || p.has_depth != 0u) && fg_alpha > 0.05) {
            float rim_edge = 0.0;
            if (p.bg_has_mask != 0u) {
                float a_in = clean_tex.sample(s, sample_uv + float2(-key_az * inv_src.x * 5.0, inv_src.y * 4.0)).a;
                rim_edge = clamp((fg_alpha - a_in) * 1.15, 0.0, 1.0) +
                           (4.0 * fg_alpha * (1.0 - fg_alpha) * 0.45);
            }
            if (use_depth_n) {
                // Silky physical grazing Fresnel rim strictly along curved surfaces facing the kicker light
                float grazing = pow(clamp(1.0 - N_depth.z, 0.0, 1.0), 2.3);
                float kicker_side = smoothstep(-0.10, 0.72, -dot(N_depth.xy, L.xy));
                float fresnel_rim = grazing * kicker_side * fg_alpha * 0.75;
                rim_edge = clamp(max(rim_edge, fresnel_rim), 0.0, 1.0);
            }
            float3 rim_col = mix(float3(0.75, 0.86, 1.0), float3(1.0, 0.88, 0.72), clamp(0.5 + p.relight_key_warmth * 0.5, 0.0, 1.0));
            // Headroom shoulder prevents bright hands or light sleeves from clipping to chalky white!
            float3 r_head = max(float3(1.0) - c, float3(0.0));
            float3 r_shoulder = 0.15 + 0.85 * smoothstep(0.0, 0.52, r_head);
            c = clamp(c + rim_col * (rim_edge * p.relight_rim_intensity * 0.34) * r_shoulder, 0.0, 1.0);
        }
    }

    styled_tex.write(float4(c, alpha), gid);
}

// ============================================================================
// KERNEL 1C: High-Craft 60 FPS 3D SDF Raymarched Studio VTuber Avatars
// Styles: 1 = Anime Cel VTuber, 2 = 3D Studio Sculpt, 3 = Cyber Droid
// Anatomical bust proportions, sculpted collar/hoodie, swept layered hair,
// recessed multi-layered irises + eyelashes + dual catchlights, live lip-sync!
// ============================================================================
inline float sd_sphere(float3 p, float r) { return length(p) - r; }
inline float sd_ellipsoid(float3 p, float3 r) {
    float k0 = length(p / r);
    float k1 = length(p / (r * r));
    return k0 * (k0 - 1.0) / max(k1, 1e-4);
}
inline float sd_capsule(float3 p, float3 a, float3 b, float r) {
    float3 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
    return length(pa - ba * h) - r;
}
inline float sd_round_box(float3 p, float3 b, float r) {
    float3 q = abs(p) - b;
    return length(max(q, float3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}
inline float sd_torus(float3 p, float2 t) {
    float2 q = float2(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}
inline float smin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}
inline float smax(float a, float b, float k) {
    return -smin(-a, -b, k);
}
inline float sd_segment_2d(float2 p, float2 a, float2 b) {
    float2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
    return length(pa - ba * h);
}

inline float3 rot_y(float3 p, float a) { float c = cos(a), s = sin(a); return float3(c*p.x + s*p.z, p.y, -s*p.x + c*p.z); }
inline float3 rot_x(float3 p, float a) { float c = cos(a), s = sin(a); return float3(p.x, c*p.y - s*p.z, s*p.y + c*p.z); }
inline float3 rot_z(float3 p, float a) { float c = cos(a), s = sin(a); return float3(c*p.x - s*p.y, s*p.x + c*p.y, p.z); }

inline float3 vtuber_head_local(float3 wp, constant StudioParams& p, float breath) {
    float yaw = clamp(p.head_yaw, -36.0, 36.0) * 0.0174533 * (p.mirror_camera != 0u ? -1.0 : 1.0);
    float pitch = clamp(p.head_pitch, -24.0, 24.0) * 0.0174533;
    float roll = clamp(p.head_roll, -26.0, 26.0) * 0.0174533 * (p.mirror_camera != 0u ? -1.0 : 1.0);
    float3 hp = wp - float3(0.0, 0.17 + breath, 0.0);
    return rot_z(rot_x(rot_y(hp, -yaw), pitch), -roll);
}

// Returns (distance, material_id):
// 1=skin/helmet, 2=hair/visor_glass, 3=hoodie/armor_body, 4=collar/accent_trim, 5=inner_shirt/chest_glow, 6=earcup/accent
inline float2 map_vtuber_scene(float3 wp, constant StudioParams& p, uint style) {
    float breath = sin(float(p.frame_counter) * 0.042) * 0.010;
    float yaw = clamp(p.head_yaw, -36.0, 36.0) * 0.0174533 * (p.mirror_camera != 0u ? -1.0 : 1.0);

    // 1. Sleek Anatomical Studio Bust: Smooth Sloped Shoulders + Tailored Hoodie/Jacket Collar
    float3 bp = wp - float3(0.0, breath, -0.02);
    float3 sbp = float3(abs(bp.x), bp.y, bp.z);
    // Continuous sculpted upper-torso flowing smoothly into sloped shoulders & arms
    float shoulder_drop = 0.20 * smoothstep(0.12, 0.62, sbp.x);
    float3 sh_p = float3(bp.x, bp.y + shoulder_drop, bp.z);
    float d_torso_core = sd_ellipsoid(sh_p - float3(0.0, -0.74, -0.02), float3(0.68, 0.56, 0.28));
    float d_lower_body = sd_round_box(bp - float3(0.0, -1.08, -0.02), float3(0.49, 0.46, 0.18), 0.14);
    float d_torso = smin(d_torso_core, d_lower_body, 0.18);

    // Tailored Hoodie / Jacket Collar Ring Blending Smoothly into Shoulders (zero protruding lump!)
    float3 cp = bp - float3(0.0, -0.255, -0.015);
    float d_collar_ring = sd_torus(cp, float2(0.155, 0.042));
    float d_vcut = sd_ellipsoid(bp - float3(0.0, -0.28, 0.18), float3(0.105, 0.14, 0.14));
    float d_collar = (style == 3u)
        ? sd_torus(bp - float3(0.0, -0.24, -0.01), float2(0.148, 0.038))
        : smax(d_collar_ring, -d_vcut, 0.018);

    // Tapered Anatomical Neck (natural portrait length)
    float d_neck = sd_capsule(bp, float3(0.0, -0.32, -0.01), float3(0.0, 0.02, 0.0), 0.098);

    // 2. Sculpted Head in Live-Tracked 3D Pose Space
    float3 hp = vtuber_head_local(wp, p, breath);
    float3 shp = float3(abs(hp.x), hp.y, hp.z);

    float d_head;
    if (style == 3u) {
        // Sleek aerodynamic Vision-Pro / Daft-Punk ceramic helmet silhouette
        float d_cranium = sd_ellipsoid(hp - float3(0.0, 0.05, -0.01), float3(0.30, 0.33, 0.31));
        float d_jaw = sd_ellipsoid(hp - float3(0.0, -0.14, 0.05), float3(0.21, 0.17, 0.24));
        d_head = smin(d_cranium, d_jaw, 0.11);
    } else {
        // Graceful stylized portrait cranium + soft cheeks + delicate tapered chin
        float d_cranium = sd_ellipsoid(hp - float3(0.0, 0.06, -0.02), float3(0.295, 0.325, 0.295));
        float d_cheeks = sd_ellipsoid(shp - float3(0.11, -0.06, 0.08), float3(0.155, 0.145, 0.175));
        float d_chin = sd_ellipsoid(hp - float3(0.0, -0.205, 0.105), (style == 1u) ? float3(0.105, 0.105, 0.125) : float3(0.125, 0.115, 0.135));
        d_head = smin(smin(d_cranium, d_cheeks, 0.09), d_chin, 0.10);

        // Delicate sculpted nose bridge & tip (subtle Pixar/Anime nose!)
        float nose_z = (style == 1u) ? 0.275 : 0.285;
        float d_nose = sd_capsule(hp, float3(0.0, 0.01, nose_z - 0.025), float3(0.0, -0.058, nose_z), (style == 1u) ? 0.018 : 0.026);
        d_head = smin(d_head, d_nose, 0.032);

        // Soft recessed eye-socket contours (gives genuine 3D orbital shadow!)
        float d_socket = sd_ellipsoid(shp - float3(0.115, 0.018, 0.275), float3(0.072, 0.048, 0.045));
        d_head = smax(d_head, -d_socket * 0.45, 0.045);

        // Subtle sculpted ears
        float d_ear = sd_ellipsoid(shp - float3(0.295, -0.03, -0.02), float3(0.042, 0.085, 0.042));
        float d_ear_in = sd_sphere(shp - float3(0.315, -0.03, 0.005), 0.032);
        d_ear = smax(d_ear, -d_ear_in, 0.015);
        d_head = smin(d_head, d_ear, 0.02);
    }

    float2 res = float2(d_torso, 3.0);
    if (d_collar < res.x) res = float2(d_collar, 4.0);
    if (d_neck < res.x) res = float2(d_neck, (style == 3u) ? 4.0 : 1.0);
    if (d_head < res.x) res = float2(d_head, 1.0);

    // 3. Contoured Stylized Hair (AnimeCel / StudioSculpt) OR Flush Obsidian Visor + Headphones (CyberDroid)
    if (style != 3u) {
        // Subtle live strand sway from head motion
        float sway = sin(float(p.frame_counter) * 0.045) * 0.008 - yaw * 0.04;

        // Volumetric scalp shell hugging the cranium with natural swept comb grooves (NO hotdog tubes!)
        float3 hcap_p = hp - float3(0.0, 0.095, -0.045);
        float d_crown = sd_ellipsoid(hcap_p, float3(0.322, 0.325, 0.330));
        // Gentle sculpted hair sweep & layered volume grooves along the crown
        float angle_h = atan2(hp.x, hp.z);
        float strand_wave = sin(angle_h * 11.0 + hp.y * 9.0) * 0.0065 + sin(angle_h * 23.0 - hp.y * 5.0) * 0.003;
        d_crown += strand_wave;

        // Carve clean face opening with asymmetric swept side-part fringe!
        // Parting sits at x = -0.10; fringe sweeps gracefully from upper-left toward right temple!
        float fringe_curve = 0.145 + 0.055 * smoothstep(-0.18, 0.24, hp.x)
                           - 0.045 * exp(-pow((hp.x + 0.02) / 0.11, 2.0))
                           - 0.038 * exp(-pow((hp.x - 0.14) / 0.09, 2.0))
                           - 0.030 * exp(-pow((hp.x + 0.19) / 0.08, 2.0));
        // Face cutout ellipsoid lowered cleanly below the sculpted fringe line
        float face_cut_y = hp.y - (fringe_curve - 0.27);
        float d_face_cut = sd_ellipsoid(float3(hp.x, face_cut_y, hp.z - 0.245), float3(0.268, 0.275, 0.225));
        float d_hair = smax(d_crown, -d_face_cut, 0.022);

        // Soft tapered cheek-framing side locks (narrow at bottom, seamlessly blended into temple!)
        float taper = clamp((0.12 - hp.y) / 0.38, 0.0, 1.0);
        float lock_r = mix(0.068, 0.024, taper * taper);
        float d_lock_l = sd_capsule(hp, float3(-0.295, 0.11, 0.04), float3(-0.265 + sway, -0.22, 0.09), lock_r);
        float d_lock_r = sd_capsule(hp, float3( 0.295, 0.11, 0.04), float3( 0.265 + sway, -0.22, 0.09), lock_r);

        // Full back-hair volume framing neck behind the ears
        float d_back_hair = sd_ellipsoid(hp - float3(sway * 0.4, -0.10, -0.18), float3(0.32, 0.27, 0.20));
        d_hair = smin(d_hair, d_back_hair, 0.055);
        d_hair = smin(d_hair, min(d_lock_l, d_lock_r), 0.038);

        // StudioSculpt gets slightly cleaner shorter modern hairstyle; AnimeCel gets sleek layered silhouette
        if (style == 2u) {
            float d_trim = hp.y + 0.13 + abs(hp.x) * 0.12;
            d_hair = smax(d_hair, -d_trim - 0.02, 0.04);
            // Swept modern top quiff volume
            float d_quiff = sd_ellipsoid(hp - float3(0.05, 0.31, 0.06), float3(0.24, 0.12, 0.23));
            d_hair = smin(d_hair, d_quiff, 0.05);
        }

        if (d_hair < res.x) res = float2(d_hair, 2.0);
    } else {
        // CyberDroid: Recessed curved obsidian glass wrap-around faceplate visor!
        float d_visor = sd_ellipsoid(hp - float3(0.0, 0.005, 0.115), float3(0.275, 0.135, 0.235));
        // Trim visor cleanly to upper-mid face band
        float d_vband = abs(hp.y - 0.005) - 0.115;
        d_visor = smax(d_visor, d_vband, 0.025);
        // Sleek flush circular studio ear-cup pods with thin cyan LED rim
        float3 ec_p = float3(shp.x - 0.305, shp.y - 0.01, shp.z + 0.01);
        float d_earcup = sd_ellipsoid(ec_p, float3(0.052, 0.112, 0.112));
        float d_earring = sd_torus(float3(ec_p.y, ec_p.x - 0.025, ec_p.z), float2(0.072, 0.011));
        if (d_visor < res.x) res = float2(d_visor, 2.0);
        if (d_earcup < res.x) res = float2(d_earcup, 4.0);
        if (d_earring < res.x) res = float2(d_earring, 6.0);
    }

    return res;
}

inline float3 calc_vtuber_normal(float3 pos, constant StudioParams& p, uint style) {
    float2 e = float2(0.0020, -0.0020);
    return normalize(
        e.xyy * map_vtuber_scene(pos + e.xyy, p, style).x +
        e.yyx * map_vtuber_scene(pos + e.yyx, p, style).x +
        e.yxy * map_vtuber_scene(pos + e.yxy, p, style).x +
        e.xxx * map_vtuber_scene(pos + e.xxx, p, style).x
    );
}

inline float calc_vtuber_ao(float3 pos, float3 nor, constant StudioParams& p, uint style) {
    float occ = 0.0;
    float sca = 1.0;
    for (int i = 1; i <= 4; i++) {
        float h = 0.03 * float(i);
        float d = map_vtuber_scene(pos + nor * h, p, style).x;
        occ += (h - d) * sca;
        sca *= 0.65;
    }
    return clamp(1.0 - 2.4 * occ, 0.25, 1.0);
}

kernel void render_vtuber_avatar(
    texture2d<float, access::write> avatar_tex [[texture(0)]],
    constant StudioParams& p                   [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = avatar_tex.get_width();
    uint h = avatar_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float aspect = float(w) / max(float(h), 1.0);
    float2 uv = (float2(gid) + 0.5) / float2(w, h);
    float2 ndc = float2((uv.x * 2.0 - 1.0) * aspect, 1.0 - uv.y * 2.0);

    float breath = sin(float(p.frame_counter) * 0.042) * 0.010;
    float pan_x = (p.face_valid != 0u) ? ((p.mirror_camera != 0u ? (1.0 - p.face_cx) : p.face_cx) - 0.5) * 0.45 : 0.0;
    float pan_y = (p.face_valid != 0u) ? (0.45 - p.face_cy) * 0.28 : 0.0;

    // Portrait framing: head + broad shoulders anchored solidly to bottom edge of frame
    float3 ro = float3(-pan_x, -pan_y - 0.02, 2.25);
    float3 rd = normalize(float3(ndc.x * 0.48, ndc.y * 0.48, -1.0));

    float t = 0.0;
    float mat_id = 0.0;
    bool hit = false;
    uint style = p.avatar_mode;

    for (int i = 0; i < 64; i++) {
        float3 pos = ro + rd * t;
        float2 d = map_vtuber_scene(pos, p, style);
        if (d.x < 0.0018) {
            hit = true;
            mat_id = d.y;
            break;
        }
        t += d.x * 0.88;
        if (t > 4.2) break;
    }

    if (!hit) {
        avatar_tex.write(float4(0.0, 0.0, 0.0, 0.0), gid);
        return;
    }

    float3 pos = ro + rd * t;
    float3 N = calc_vtuber_normal(pos, p, style);
    float3 V = -rd;
    float ao = calc_vtuber_ao(pos, N, p, style);

    float3 L_key = normalize(float3(0.45 + p.relight_key_azimuth * 0.45, 0.58, 0.82));
    float3 L_fill = normalize(float3(-0.65, 0.15, 0.65));
    float3 L_rim = normalize(float3(-0.60, 0.65, -0.58));

    float ndotl = max(dot(N, L_key), 0.0);
    float fill_l = max(dot(N, L_fill), 0.0);
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    float3 H_half = normalize(L_key + V);
    float spec = pow(max(dot(N, H_half), 0.0), 42.0);

    float3 hp = vtuber_head_local(pos, p, breath);
    float3 col = float3(0.95);
    bool emissive_override = false;

    if (style == 1u || style == 2u) {
        // Palette selection: Style 1 = Vibrant Anime Cel, Style 2 = Warm Pixar Studio Sculpt
        float3 skin_base = (style == 1u) ? float3(0.99, 0.87, 0.80) : float3(0.93, 0.77, 0.67);
        float3 skin_shad = (style == 1u) ? float3(0.86, 0.65, 0.62) : float3(0.72, 0.50, 0.44);
        float3 hair_base = (style == 1u) ? float3(0.24, 0.30, 0.72) : float3(0.22, 0.15, 0.12);
        float3 hair_hi   = (style == 1u) ? float3(0.56, 0.68, 1.00) : float3(0.46, 0.34, 0.27);
        float3 coat_base = (style == 1u) ? float3(0.14, 0.16, 0.24) : float3(0.18, 0.24, 0.34);
        float3 trim_base = (style == 1u) ? float3(0.22, 0.26, 0.42) : float3(0.13, 0.17, 0.25);
        float3 tee_base  = (style == 1u) ? float3(0.93, 0.94, 0.97) : float3(0.90, 0.88, 0.85);

        if (mat_id == 1.0) {
            // Soft subsurface skin shading + warm studio shadow tint
            float wrap = clamp((dot(N, L_key) + 0.35) / 1.35, 0.0, 1.0);
            float cel = (style == 1u) ? smoothstep(0.26, 0.42, wrap) : wrap;
            // Chin cast shadow onto neck!
            float neck_cast = smoothstep(-0.30, -0.10, pos.y) * smoothstep(0.04, -0.08, pos.y);
            float3 s_col = mix(skin_shad, skin_base, mix(0.32, 1.0, cel) * ao);
            s_col *= (1.0 - 0.18 * neck_cast);

            // Soft rosy cheekbone blush on front of face
            if (hp.z > 0.12) {
                float2 bl_l = (hp.xy - float2(-0.145, -0.055)) / float2(0.085, 0.045);
                float2 bl_r = (hp.xy - float2( 0.145, -0.055)) / float2(0.085, 0.045);
                float blush = max(exp(-dot(bl_l, bl_l) * 1.4), exp(-dot(bl_r, bl_r) * 1.4));
                s_col = mix(s_col, float3(0.96, 0.62, 0.60), blush * ((style == 1u) ? 0.24 : 0.16));

                // ---- SUB-PIXEL CRISP ANALYTICAL EYES + LASHES + MULTI-LAYERED IRIS ----
                float gx = clamp(p.gaze_x, -1.0, 1.0) * 0.020 * (p.mirror_camera != 0u ? -1.0 : 1.0);
                float gy = clamp(-p.gaze_y, -1.0, 1.0) * 0.014;
                for (int side = -1; side <= 1; side += 2) {
                    float fs = float(side);
                    float open_e = (side < 0) ? clamp(p.eye_r_open, 0.05, 1.0) : clamp(p.eye_l_open, 0.05, 1.0);
                    float2 ec = float2(fs * 0.115, 0.015);
                    float2 ep = hp.xy - ec;
                    // Mirror x per side so outer wing curves upward nicely on both eyes
                    float2 el = float2(ep.x * fs, ep.y);

                    float eye_w = (style == 1u) ? 0.068 : 0.058;
                    float eye_h = mix(0.004, (style == 1u) ? 0.056 : 0.040, open_e);
                    // Almond curve: gentle arch upward at top, flatter lower lid
                    float xn = el.x / eye_w;
                    float upper_y = eye_h * (1.0 - 0.78 * xn * xn) + 0.008 * xn;
                    float lower_y = -eye_h * 0.72 * (1.0 - 0.85 * xn * xn);

                    // Open sclera mask
                    float in_x = 1.0 - smoothstep(0.92, 1.04, abs(xn));
                    float in_eye = in_x * smoothstep(lower_y - 0.004, lower_y + 0.004, el.y)
                                       * (1.0 - smoothstep(upper_y - 0.004, upper_y + 0.004, el.y));

                    if (in_eye > 0.01 && open_e > 0.14) {
                        // Subtle upper-lid shadow gradient across top of sclera
                        float lid_shad = smoothstep(upper_y, upper_y - 0.028, el.y);
                        float3 eye_col = mix(float3(0.78, 0.82, 0.90), float3(0.98, 0.99, 1.0), lid_shad);

                        // Multi-layered detailed iris & pupil
                        float2 ip = ep - float2(gx, gy);
                        float ir_rad = (style == 1u) ? 0.040 : 0.031;
                        float ir_d = length(ip * float2(1.08, 0.95));
                        float in_iris = 1.0 - smoothstep(ir_rad - 0.003, ir_rad + 0.003, ir_d);
                        if (in_iris > 0.01) {
                            float ir_t = clamp((ip.y + ir_rad) / (2.0 * ir_rad), 0.0, 1.0);
                            float3 iris_top = (style == 1u) ? float3(0.10, 0.18, 0.52) : float3(0.14, 0.25, 0.42);
                            float3 iris_bot = (style == 1u) ? float3(0.28, 0.76, 1.00) : float3(0.32, 0.56, 0.74);
                            float3 ir_col = mix(iris_bot, iris_top, smoothstep(0.15, 0.85, ir_t));
                            // Dark outer limbal ring
                            float limbal = smoothstep(ir_rad * 0.74, ir_rad * 0.96, ir_d);
                            ir_col = mix(ir_col, float3(0.05, 0.07, 0.16), limbal * 0.82);
                            // Deep crisp pupil
                            float pup_r = ir_rad * 0.42;
                            float in_pup = 1.0 - smoothstep(pup_r - 0.0025, pup_r + 0.0025, ir_d);
                            ir_col = mix(ir_col, float3(0.04, 0.04, 0.08), in_pup);
                            // Crisp dual glossy softbox catchlights!
                            float gl1 = 1.0 - smoothstep(0.007, 0.012, length(ip - float2(-0.012, 0.013)));
                            float gl2 = 1.0 - smoothstep(0.003, 0.006, length(ip - float2( 0.011, -0.010)));
                            ir_col = mix(ir_col, float3(1.0), clamp(gl1 + gl2 * 0.75, 0.0, 1.0));
                            eye_col = mix(eye_col, ir_col, in_iris);
                        }
                        s_col = mix(s_col, eye_col, in_eye);
                    }

                    // Crisp curved dark upper eyelash arch with outer wing + delicate eyelid crease
                    float lash_thick = mix(0.0075, 0.0115, smoothstep(-0.3, 0.95, xn));
                    float lash_d = abs(el.y - upper_y);
                    float lash_x = 1.0 - smoothstep(0.95, 1.14, abs(xn - 0.04));
                    float lash_m = lash_x * (1.0 - smoothstep(lash_thick * 0.5, lash_thick, lash_d));
                    float3 lash_col = (style == 1u) ? float3(0.09, 0.10, 0.18) : float3(0.13, 0.10, 0.09);
                    s_col = mix(s_col, lash_col, lash_m * 0.95);

                    // Subtle lower lash hint
                    float lo_lash_m = (1.0 - smoothstep(0.70, 0.95, abs(xn))) * (1.0 - smoothstep(0.002, 0.0045, abs(el.y - lower_y)));
                    s_col = mix(s_col, skin_shad * 0.65, lo_lash_m * 0.45 * open_e);

                    // Soft eyelid fold crease above upper lash
                    float crease_d = abs(el.y - (upper_y + 0.020));
                    float crease_m = (1.0 - smoothstep(0.65, 0.92, abs(xn))) * (1.0 - smoothstep(0.0015, 0.0045, crease_d));
                    s_col = mix(s_col, skin_shad * 0.82, crease_m * 0.48);

                    // Expressive tapered eyebrows driven by brow_lift
                    float by = 0.095 + p.brow_lift * 0.026;
                    float brow_curve = by + 0.008 * cos(xn * 2.1) - 0.006 * xn;
                    float brow_w = (style == 1u) ? 0.0075 : 0.0105;
                    float brow_m = (1.0 - smoothstep(0.88, 1.06, abs(xn))) * (1.0 - smoothstep(brow_w * 0.45, brow_w, abs(el.y - brow_curve)));
                    s_col = mix(s_col, hair_base * 0.72, brow_m * 0.90);
                }

                // ---- EXPRESSIVE LIP-SYNCED CURVED MOUTH (NEVER A FLOATING PILL!) ----
                float m_open = clamp(p.mouth_open, 0.0, 1.0);
                float2 mp = hp.xy - float2(0.0, -0.135);
                float m_w = mix(0.064, 0.056, m_open * 0.45) + p.smile_assist * 0.012;
                float mxn = mp.x / m_w;
                float smile_arc = 0.015 * mxn * mxn;
                if (m_open < 0.08) {
                    // Delicate natural curved smile line + subtle lower lip warmth
                    float d_line = abs(mp.y - smile_arc);
                    float line_m = (1.0 - smoothstep(0.88, 1.05, abs(mxn))) * (1.0 - smoothstep(0.003, 0.0065, d_line));
                    float lip_tint = exp(-dot((mp - float2(0.0, -0.010)) / float2(m_w * 0.65, 0.018),
                                              (mp - float2(0.0, -0.010)) / float2(m_w * 0.65, 0.018)));
                    s_col = mix(s_col, float3(0.92, 0.58, 0.58), lip_tint * 0.34);
                    s_col = mix(s_col, float3(0.46, 0.24, 0.25), line_m * 0.85);
                } else {
                    // Cleanly carved open smiling/speaking mouth with upper teeth rim & warm pink tongue!
                    float m_h = mix(0.014, 0.052, m_open);
                    float top_lip = smile_arc + 0.004 * (1.0 - mxn * mxn);
                    float bot_lip = smile_arc - m_h * (1.0 - 0.88 * mxn * mxn);
                    float in_mx = 1.0 - smoothstep(0.92, 1.04, abs(mxn));
                    float in_mouth = in_mx * smoothstep(bot_lip - 0.003, bot_lip + 0.003, mp.y)
                                          * (1.0 - smoothstep(top_lip - 0.003, top_lip + 0.003, mp.y));
                    if (in_mouth > 0.01) {
                        float3 m_col = float3(0.32, 0.11, 0.16);
                        // Warm tongue curve in bottom half
                        float tongue = 1.0 - smoothstep(0.0, 0.012, mp.y - (bot_lip + m_h * 0.42 - 0.012 * mxn * mxn));
                        m_col = mix(m_col, float3(0.82, 0.42, 0.46), tongue * 0.82);
                        // Crisp subtle upper teeth strip
                        float teeth = smoothstep(top_lip - 0.014, top_lip - 0.005, mp.y);
                        m_col = mix(m_col, float3(0.97, 0.97, 0.98), teeth * 0.92);
                        s_col = mix(s_col, m_col, in_mouth);
                    }
                    // Thin clean upper mouth outline
                    float u_out = in_mx * (1.0 - smoothstep(0.0025, 0.0055, abs(mp.y - top_lip)));
                    s_col = mix(s_col, float3(0.38, 0.18, 0.20), u_out * 0.78);
                }
            }

            col = s_col + float3(0.18, 0.20, 0.26) * fill_l * 0.15 + float3(0.55, 0.65, 1.0) * rim * 0.24;
        } else if (mat_id == 2.0) {
            // Anisotropic Stylised Hair Shading + Curved Glossy Anime Halo Band!
            float shade = (style == 1u) ? (0.58 + 0.46 * smoothstep(0.18, 0.36, ndotl)) : (0.42 + 0.62 * ndotl);
            float halo_y = hp.y - (0.19 - 0.06 * hp.x * hp.x);
            float aniso_band = exp(-pow(halo_y / 0.042, 2.0)) * smoothstep(-0.10, 0.25, hp.z)
                             * (0.65 + 0.35 * sin(atan2(hp.x, hp.z) * 18.0));
            col = hair_base * shade * ao + hair_hi * aniso_band * ((style == 1u) ? 0.55 : 0.28);
            col += float3(0.45, 0.56, 1.0) * rim * 0.36;
        } else if (mat_id == 3.0) {
            // Tailored Studio Jacket / Hoodie with Flush Open-V Inner Tee & Clean Center Seam!
            float shade = (style == 1u) ? (0.52 + 0.50 * smoothstep(0.15, 0.32, ndotl)) : (0.38 + 0.64 * ndotl);
            float v_half_w = clamp((pos.y + 0.44) * 0.72, 0.0, 0.13);
            float in_v = (pos.z > 0.04 && pos.y > -0.44 && pos.y < -0.18)
                ? (1.0 - smoothstep(v_half_w - 0.008, v_half_w + 0.008, abs(pos.x)))
                : 0.0;
            float seam = (1.0 - smoothstep(0.003, 0.008, abs(pos.x))) * smoothstep(-0.42, -0.46, pos.y);
            float3 fabric = mix(coat_base * (1.0 - 0.25 * seam), tee_base, in_v);
            col = fabric * shade * ao + float3(0.38, 0.46, 0.78) * rim * 0.30;
        } else if (mat_id == 4.0) {
            float shade = 0.46 + 0.56 * ndotl;
            col = trim_base * shade * ao + float3(0.45, 0.55, 0.95) * rim * 0.32;
        } else {
            float shade = 0.56 + 0.46 * ndotl;
            col = tee_base * shade * ao;
        }

        // Crisp subtle studio ink contour rim on Anime Cel style
        if (style == 1u) {
            float outline = smoothstep(0.76, 0.92, 1.0 - max(dot(N, V), 0.0));
            col = mix(col, float3(0.09, 0.11, 0.20), outline * 0.58);
        }
    } else {
        // ---- STYLE 3: CYBER DROID (Luxury Ceramic Titanium + Obsidian Glass LED Visor) ----
        if (mat_id == 1.0) {
            // Pearl-white satin ceramic helmet shell
            float shade = 0.42 + 0.60 * ndotl;
            col = float3(0.86, 0.89, 0.94) * shade * ao + float3(0.24, 0.30, 0.42) * fill_l * 0.25;
            col += float3(0.42, 0.78, 1.0) * rim * 0.48 + float3(0.95, 0.98, 1.0) * spec * 0.45;
        } else if (mat_id == 2.0) {
            // Curved High-Gloss Obsidian Glass Faceplate Visor + Animated Glowing Cyan LED Eyes & Voice Waveform!
            float glass_spec = pow(max(dot(N, H_half), 0.0), 80.0);
            float3 glass_col = float3(0.035, 0.045, 0.075) + float3(0.16, 0.26, 0.44) * rim * 0.75
                             + float3(0.85, 0.94, 1.0) * glass_spec * 0.95;

            float gx = clamp(p.gaze_x, -1.0, 1.0) * 0.028 * (p.mirror_camera != 0u ? -1.0 : 1.0);
            float gy = clamp(-p.gaze_y, -1.0, 1.0) * 0.018;
            float led_glow = 0.0;
            for (int side = -1; side <= 1; side += 2) {
                float open_e = (side < 0) ? clamp(p.eye_r_open, 0.08, 1.0) : clamp(p.eye_l_open, 0.08, 1.0);
                float2 ec = float2(float(side) * 0.105 + gx, 0.025 + gy);
                float2 ep = hp.xy - ec;
                float eh = mix(0.006, 0.034, open_e);
                float2 q = abs(ep) - float2(0.028, eh * 0.65);
                float d_led = length(max(q, float2(0.0))) + min(max(q.x, q.y), 0.0) - 0.012;
                led_glow += (1.0 - smoothstep(-0.003, 0.004, d_led)) * 1.15 + exp(-max(d_led, 0.0) * 42.0) * 0.48;
            }
            // Live Audio/Lip-Sync LED Waveform Bar inside lower visor!
            float m_open = clamp(p.mouth_open, 0.0, 1.0);
            float2 vp = hp.xy - float2(0.0, -0.055);
            if (abs(vp.x) < 0.085 && abs(vp.y) < 0.045) {
                float bar_id = floor((vp.x + 0.085) / 0.024);
                float bar_local = fract((vp.x + 0.085) / 0.024) - 0.5;
                float amp = mix(0.005, 0.026, m_open) * (0.55 + 0.45 * sin(bar_id * 1.8 + float(p.frame_counter) * 0.25));
                float in_bar = (1.0 - smoothstep(0.28, 0.36, abs(bar_local))) * (1.0 - smoothstep(amp, amp + 0.004, abs(vp.y)));
                led_glow += in_bar * 0.95;
            }

            float3 led_col = mix(float3(0.14, 0.86, 1.0), float3(0.75, 0.96, 1.0), clamp(led_glow - 0.6, 0.0, 1.0));
            col = clamp(glass_col + led_col * led_glow, 0.0, 1.0);
            emissive_override = true;
        } else if (mat_id == 3.0) {
            // Armored matte graphite studio shoulders + glowing cyan sternum chevron!
            float shade = 0.35 + 0.62 * ndotl;
            col = float3(0.12, 0.14, 0.19) * shade * ao + float3(0.24, 0.72, 1.0) * rim * 0.42;
            float chev = exp(-pow(abs(pos.y + 0.56 + abs(pos.x) * 0.35) * 45.0, 2.0)) * smoothstep(0.18, 0.12, abs(pos.x));
            col = clamp(col + float3(0.16, 0.85, 1.0) * chev * 0.95, 0.0, 1.0);
        } else if (mat_id == 4.0 || mat_id == 5.0) {
            float shade = 0.36 + 0.60 * ndotl;
            col = float3(0.19, 0.22, 0.29) * shade * ao + float3(0.55, 0.80, 1.0) * spec * 0.35;
        } else {
            // Glowing cyan ear-cup LED ring
            col = float3(0.22, 0.88, 1.0) * 1.15;
            emissive_override = true;
        }
    }

    (void)emissive_override;
    avatar_tex.write(float4(clamp(col, 0.0, 1.0), 1.0), gid);
}

// ============================================================================
// REAL 3D METAL RASTERIZER FOR CUSTOM IMPORTED .VRM / .GLB AVATARS
// ============================================================================
struct VrmVertexIn {
    packed_float3 pos;
    packed_float3 normal;
    packed_float4 color;
};

struct VrmUniforms {
    float yaw_rad;
    float pitch_rad;
    float roll_rad;
    float aspect;
    float pan_x;
    float pan_y;
    float breath;
    float key_azimuth;
};

struct VrmVertexOut {
    float4 position [[position]];
    float3 normal;
    float4 color;
};

vertex VrmVertexOut vrm_vertex_main(
    const device VrmVertexIn* verts [[buffer(0)]],
    constant VrmUniforms& u         [[buffer(1)]],
    uint vid [[vertex_id]])
{
    VrmVertexIn v = verts[vid];
    float3 p = float3(v.pos);
    float3 n = float3(v.normal);

    // Rotate 3D VRM avatar live by user's head pose!
    p = rot_z(rot_x(rot_y(p, u.yaw_rad), u.pitch_rad), u.roll_rad);
    n = rot_z(rot_x(rot_y(n, u.yaw_rad), u.pitch_rad), u.roll_rad);

    p.x += u.pan_x;
    p.y += u.pan_y + u.breath;
    float z_view = p.z - 2.6;
    float fov = 1.65;

    VrmVertexOut out;
    out.position = float4((p.x * fov) / max(u.aspect, 0.5), p.y * fov, (-z_view - 0.1) / 8.0, -z_view);
    out.normal = normalize(n);
    out.color = float4(v.color);
    return out;
}

fragment float4 vrm_fragment_main(
    VrmVertexOut in         [[stage_in]],
    constant VrmUniforms& u [[buffer(1)]])
{
    float3 N = normalize(in.normal);
    float3 L = normalize(float3(0.45 + u.key_azimuth * 0.5, 0.65, 0.85));
    float ndotl = max(dot(N, L), 0.0);
    float rim = pow(1.0 - max(N.z, 0.0), 2.5);
    float3 lit = in.color.rgb * (0.45 + 0.62 * ndotl) + float3(0.45, 0.55, 0.95) * rim * 0.35;
    return float4(clamp(lit, 0.0, 1.0), in.color.a);
}

// ============================================================================
// HELPER: Map Normalized Source Point -> Output UV (Matching Gimbal & Mirror)
// ============================================================================
inline float2 src_to_out_uv(float2 src_pt, constant StudioParams& p) {
    float aspect = float(p.src_w) / max(float(p.src_h), 1.0);
    float dx = src_pt.x - p.gimbal_cx;
    float dy = src_pt.y - p.gimbal_cy;
    // Inverse roll rotation
    float ux = (dx * aspect * p.gimbal_roll_cos + dy * p.gimbal_roll_sin) / aspect;
    float uy = -dx * aspect * p.gimbal_roll_sin + dy * p.gimbal_roll_cos;
    float2 uv = float2(0.5 + ux * max(p.gimbal_zoom, 1.0), 0.5 + uy * max(p.gimbal_zoom, 1.0));
    if (p.mirror_camera != 0u) uv.x = 1.0 - uv.x;
    return uv;
}

// ============================================================================
// HELPER: 478-pt 3D Tracked Snapchat-Style Creative Filters
// ============================================================================
inline float3 apply_creative_filter(
    float3 col,
    float fg_alpha,
    float2 out_uv,
    float2 src_uv,
    float3 n_col,
    float3 s_col,
    float3 w_col,
    float3 e_col,
    texture2d<float, access::sample> depth_tex,
    constant StudioParams& p)
{
    if (p.creative_filter == 0u) return col;
    float aspect = float(p.out_w) / max(float(p.out_h), 1.0);

    // 1: Studio Designer Glasses / 2: Cyberpunk AR Visor
    if ((p.creative_filter == 1u || p.creative_filter == 2u) && p.face_valid != 0u) {
        float2 er = src_to_out_uv(float2(p.iris_r_x, p.iris_r_y), p);
        float2 el = src_to_out_uv(float2(p.iris_l_x, p.iris_l_y), p);
        float2 mid = 0.5 * (er + el);
        float2 axis = el - er;
        float dist_eyes = max(length(axis * float2(aspect, 1.0)), 0.04);
        float angle = atan2(axis.y, axis.x * aspect);
        float ca = cos(-angle), sa = sin(-angle);

        float2 q = (out_uv - mid) * float2(aspect, 1.0);
        float2 rq = float2(ca * q.x - sa * q.y, sa * q.x + ca * q.y) / dist_eyes;

        if (p.creative_filter == 1u) {
            // Sleek Designer Wayfarer / Oliver Peoples Studio Eyewear (sits cleanly below eyebrows!)
            float2 sym = float2(abs(rq.x), rq.y);
            // Wide sleek optical lens proportion with subtle lower cheek taper
            float2 lc = sym - float2(0.51, 0.065);
            float taper_x = lc.x * (1.0 + 0.09 * smoothstep(-0.10, 0.26, lc.y));
            float brow_tilt = lc.y + 0.022 * lc.x;
            float2 lq = abs(float2(taper_x, brow_tilt)) - float2(0.245, 0.115);
            float d_lens = length(max(lq, float2(0.0))) + min(max(lq.x, lq.y), 0.0) - 0.115;

            // Graceful arched keyhole nose bridge cleanly connecting inner rims
            float bridge_y = -0.028 - 0.042 * cos(clamp(sym.x / 0.16, 0.0, 1.0) * 1.5708);
            float d_bridge = sd_segment_2d(sym, float2(0.0, bridge_y), float2(0.175, -0.028)) - 0.019;

            // Sleek tapered temple arms extending from upper outer hinge toward ears
            float d_temple = sd_segment_2d(sym, float2(0.86, -0.045), float2(1.18, -0.015))
                           - mix(0.024, 0.013, clamp((sym.x - 0.86) / 0.32, 0.0, 1.0));

            // Clubmaster-inspired slightly bolder browline tapering to sleek lower rim
            float rim_w = mix(0.032, 0.020, smoothstep(-0.10, 0.15, lc.y));
            float d_rim = abs(d_lens) - rim_w;
            float d_frame = min(d_rim, min(d_bridge, d_temple));

            // Soft realistic drop shadow beneath lower frame rim onto cheeks
            float2 sh_lc = (sym - float2(0.51, 0.105));
            float sh_d = abs(length(max(abs(sh_lc) - float2(0.24, 0.11), float2(0.0))) - 0.11);
            float shadow_m = (1.0 - smoothstep(0.0, 0.055, sh_d)) * smoothstep(0.0, 0.12, lc.y) * fg_alpha * 0.22;
            col *= (1.0 - shadow_m);

            // Subtle anti-reflective coated optical lens + realistic diagonal window sheen
            float lens_m = 1.0 - smoothstep(-0.010, 0.010, d_lens);
            float diag_sheen = exp(-pow((rq.x * 0.72 - rq.y * 0.95 - 0.10) * 4.2, 2.0)) * 0.20
                             + exp(-pow((rq.x * 0.72 - rq.y * 0.95 + 0.44) * 6.8, 2.0)) * 0.09;
            float3 lens_col = clamp(col * float3(0.90, 0.92, 0.97) + float3(0.78, 0.90, 1.0) * diag_sheen, 0.0, 1.0);
            col = mix(col, lens_col, lens_m * 0.48);

            // Acetate/Titanium frame with crisp upper specular highlight bevel
            float frame_m = (1.0 - smoothstep(-0.007, 0.010, d_frame)) * smoothstep(0.15, 0.65, fg_alpha + 0.35);
            float bevel_hi = smoothstep(-0.02, -0.18, lc.y) * 0.20;
            float3 frame_col = float3(0.08, 0.085, 0.105) + float3(0.32, 0.36, 0.46) * bevel_hi;
            col = mix(col, frame_col, frame_m * 0.96);
        } else {
            // Cyberpunk glowing AR visor across both eyes
            float2 qv = abs(rq - float2(0.0, -0.02)) - float2(0.88, 0.23);
            float dv = length(max(qv, float2(0.0))) + min(max(qv.x, qv.y), 0.0) - 0.08;
            float visor_fill = 1.0 - smoothstep(-0.01, 0.018, dv);
            float visor_edge = 1.0 - smoothstep(0.0, 0.045, abs(dv));
            float3 grad = mix(float3(0.18, 0.82, 1.0), float3(0.68, 0.26, 0.98), clamp(rq.x * 0.55 + 0.5, 0.0, 1.0));
            float scan = 0.88 + 0.12 * sin(out_uv.y * 240.0 + float(p.frame_counter) * 0.25);
            col = mix(col, clamp(col * 0.35 + grad * 0.72 * scan, 0.0, 1.0), visor_fill * 0.78);
            col = clamp(col + grad * visor_edge * 0.85, 0.0, 1.0);
        }
    }
    // 3: True 3D Depth-Ordered Neon Aura Halo (wraps behind hair AND occludes behind raised hands via Depth Anything V2!)
    else if (p.creative_filter == 3u && p.face_valid != 0u) {
        float2 head_top = src_to_out_uv(float2(p.face_cx, p.face_cy - p.face_ry * 1.44), p);
        float2 d = (out_uv - head_top) * float2(aspect, 3.4);
        float ring_r = max(p.face_rx * 1.15 * max(p.gimbal_zoom, 1.0), 0.075);
        float dist_ring = abs(length(d) - ring_r);
        float core = exp(-dist_ring * 52.0) * 1.35;
        float aura = exp(-dist_ring * 12.0) * 0.42;
        float back_arc = smoothstep(head_top.y + 0.014, head_top.y - 0.014, out_uv.y);
        float depth_vis = mix(1.0, 1.0 - fg_alpha * 0.90, back_arc);
        if (p.has_depth != 0u) {
            constexpr sampler ds(filter::linear, address::clamp_to_edge, coord::normalized);
            float z_px = depth_tex.sample(ds, src_uv).r;
            float z_face = (p.depth_focus > 0.05)
                ? p.depth_focus
                : depth_tex.sample(ds, clamp(float2(p.face_cx, p.face_cy), float2(0.05), float2(0.95))).r;
            // Halo tilts in 3D: front arc sits slightly closer than forehead, back arc behind crown;
            // a raised hand closer than z_halo physically occludes even the front arc!
            float z_halo = z_face + mix(0.05, -0.06, back_arc);
            float phys_vis = 1.0 - smoothstep(z_halo - 0.025, z_halo + 0.045, z_px) * 0.94;
            depth_vis = min(depth_vis, phys_vis);
        }
        float3 halo_col = mix(float3(0.42, 0.52, 1.0), float3(0.24, 0.96, 0.90), 0.5 + 0.5 * sin(float(p.frame_counter) * 0.05));
        col = clamp(col + (float3(0.95, 0.98, 1.0) * core + halo_col * aura) * depth_vis, 0.0, 1.0);
    }
    // 4: Anime Ink Cel-Shader (stylized posterized lighting + crisp Sobel ink outlines)
    else if (p.creative_filter == 4u) {
        float3 quant = floor(col * 5.0 + 0.35) / 5.0;
        float edge = length(n_col - s_col) + length(e_col - w_col);
        float ink = smoothstep(0.14, 0.32, edge);
        col = mix(mix(col, quant, 0.72), float3(0.07, 0.08, 0.12), ink * 0.85);
    }
    // 5: Cyberpunk Hologram (scanlines + glowing cyan rim strictly on foreground person)
    else if (p.creative_filter == 5u && fg_alpha > 0.05) {
        float y_h = luma(col);
        float scan = 0.78 + 0.22 * sin(out_uv.y * 360.0 - float(p.frame_counter) * 0.35);
        float3 holo = float3(0.12, 0.88, 1.0) * (0.25 + 1.05 * y_h) * scan;
        float rim = 4.0 * fg_alpha * (1.0 - fg_alpha);
        holo += float3(0.75, 0.35, 1.0) * rim * 1.2;
        col = mix(col, clamp(holo, 0.0, 1.0), fg_alpha * 0.82);
    }
    // 6: True 3D Depth-Layered Golden Studio Sparkles (floating warm bokeh stars in 3D room volume!)
    else if (p.creative_filter == 6u) {
        float bg_vis = 1.0 - fg_alpha * 0.88;
        if (bg_vis > 0.05) {
            float z_px = 0.0;
            if (p.has_depth != 0u) {
                constexpr sampler ds(filter::linear, address::clamp_to_edge, coord::normalized);
                z_px = depth_tex.sample(ds, src_uv).r;
            }
            float t = float(p.frame_counter) * 0.022;
            float sparkle = 0.0;
            for (int i = 0; i < 12; i++) {
                float fi = float(i);
                float sx = fract(sin(fi * 127.1 + 1.3) * 43758.5453);
                float sy = fract(sin(fi * 311.7 + 4.7) * 43758.5453 - t * (0.08 + 0.04 * fract(fi * 0.37)));
                float z_star = 0.16 + 0.38 * fract(fi * 0.6180339);
                float z_vis = (p.has_depth != 0u) ? (1.0 - smoothstep(z_star - 0.04, z_star + 0.05, z_px)) : 1.0;
                float2 dd = (out_uv - float2(sx, sy)) * float2(aspect, 1.0);
                float pulse = 0.45 + 0.55 * sin(t * 2.5 + fi * 1.9);
                float star = exp(-dot(dd, dd) * 1800.0) + 0.45 * exp(-(abs(dd.x) * 95.0 + abs(dd.y) * 95.0));
                sparkle += star * pulse * z_vis;
            }
            col = clamp(col + float3(1.0, 0.84, 0.48) * (sparkle * bg_vis * 0.78), 0.0, 1.0);
        }
    }

    return col;
}

// ============================================================================
// HELPER: Simultaneous Dual-Cam Picture-in-Picture (Rounded Corner + Shadow)
// ============================================================================
inline float3 composite_pip(
    float3 base_col,
    float2 out_uv,
    texture2d<float, access::sample> pip_tex,
    constant StudioParams& p)
{
    if (p.pip_enabled == 0u || p.pip_has_frame == 0u || p.pip_w == 0u || p.pip_h == 0u) {
        return base_col;
    }
    float out_aspect = float(p.out_w) / max(float(p.out_h), 1.0);
    float pip_aspect = float(p.pip_w) / max(float(p.pip_h), 1.0);
    float pw = clamp(p.pip_scale, 0.16, 0.40);
    float ph = pw * out_aspect / max(pip_aspect, 0.5);
    float margin_x = 0.028;
    float margin_y = margin_x * out_aspect;

    float2 box_min;
    if (p.pip_corner == 1u) {
        box_min = float2(margin_x, 1.0 - margin_y - ph); // Bottom Left
    } else if (p.pip_corner == 2u) {
        box_min = float2(1.0 - margin_x - pw, margin_y); // Top Right
    } else {
        box_min = float2(1.0 - margin_x - pw, 1.0 - margin_y - ph); // Bottom Right
    }

    float2 local = (out_uv - box_min) / float2(pw, ph);
    if (local.x < -0.04 || local.x > 1.04 || local.y < -0.04 || local.y > 1.04) {
        return base_col;
    }

    // Rounded-rect SDF in aspect-corrected box space
    float2 half_ext = float2(0.5 * pip_aspect, 0.5);
    float2 q = abs((local - 0.5) * float2(pip_aspect, 1.0)) - (half_ext - float2(0.075));
    float d = length(max(q, float2(0.0))) + min(max(q.x, q.y), 0.0) - 0.075;

    // Subtle studio drop shadow
    float shadow = (1.0 - smoothstep(0.0, 0.05, d)) * 0.45;
    float3 out_c = base_col * (1.0 - shadow);

    if (d < 0.012) {
        constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
        float3 pip_c = pip_tex.sample(s, clamp(local, float2(0.0), float2(1.0))).rgb;
        float border = smoothstep(-0.014, -0.002, d) * (1.0 - smoothstep(0.0, 0.012, d));
        float fill = 1.0 - smoothstep(-0.004, 0.006, d);
        out_c = mix(out_c, pip_c, fill);
        out_c = mix(out_c, float3(0.42, 0.48, 0.85), border * 0.85);
    }
    return out_c;
}

// ============================================================================
// KERNEL 4B: Zero-Copy Neural 2x Portrait SR Bridges (FP16 NHWC <-> RGBA16F Texture)
// Feeds MPSGraph 2xNomosUni_compact_otf_medium directly on unified Apple Silicon memory.
// ============================================================================
kernel void extract_neural_sr_roi(
    texture2d<float, access::sample> src_tex [[texture(0)]],
    device half*                     out_buf [[buffer(0)]],
    constant StudioParams&           p       [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    constexpr uint IN_W = 384u;
    constexpr uint IN_H = 384u;
    if (gid.x >= IN_W || gid.y >= IN_H) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 uv_t = (float2(gid) + 0.5) / float2(IN_W, IN_H);
    float2 src_uv = float2(
        mix(p.neural_sr_x0, p.neural_sr_x1, uv_t.x),
        mix(p.neural_sr_y0, p.neural_sr_y1, uv_t.y)
    );
    float3 rgb = clamp(src_tex.sample(s, src_uv).rgb, float3(0.0), float3(1.0));
    uint idx = (gid.y * IN_W + gid.x) * 3u;
    out_buf[idx + 0u] = half(rgb.r);
    out_buf[idx + 1u] = half(rgb.g);
    out_buf[idx + 2u] = half(rgb.b);
}

kernel void unpack_neural_sr_roi(
    device const half*              in_buf   [[buffer(0)]],
    texture2d<float, access::write> sr_tex   [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    constexpr uint OUT_W = 768u;
    constexpr uint OUT_H = 768u;
    if (gid.x >= OUT_W || gid.y >= OUT_H) return;

    uint idx = (gid.y * OUT_W + gid.x) * 3u;
    float3 rgb = float3(float(in_buf[idx + 0u]), float(in_buf[idx + 1u]), float(in_buf[idx + 2u]));
    sr_tex.write(float4(clamp(rgb, float3(0.0), float3(1.0)), 1.0), gid);
}

// ============================================================================
// KERNEL 4C: Black Pro-Mist 1/8 Highlight Bloom + Warm RED Film Halation
// Quarter-res separable Gaussian highlight diffusion eliminates harsh digital webcam clipping!
// ============================================================================
kernel void cinema_bloom_extract(
    texture2d<float, access::sample> src_tex   [[texture(0)]],
    texture2d<float, access::write>  bloom_tex [[texture(1)]],
    constant StudioParams&           p         [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint bw = bloom_tex.get_width();
    uint bh = bloom_tex.get_height();
    if (gid.x >= bw || gid.y >= bh) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 uv = (float2(gid) + 0.5) / float2(bw, bh);
    float2 off = 0.35 / float2(bw, bh);
    float3 c = 0.25 * (
        src_tex.sample(s, uv + float2(-off.x, -off.y)).rgb +
        src_tex.sample(s, uv + float2( off.x, -off.y)).rgb +
        src_tex.sample(s, uv + float2(-off.x,  off.y)).rgb +
        src_tex.sample(s, uv + float2( off.x,  off.y)).rgb
    );
    float y = luma(c);
    // Soft Pro-Mist knee captures bright windows, practical lamps, eye catchlights & glowing cheek highlights
    float mask = smoothstep(0.46, 0.96, y);
    float3 pro_mist = c * mask * mask;
    // Film halation bleeds predominantly warm crimson-amber around high-intensity edges
    float hal_mask = smoothstep(0.68, 1.00, y);
    float3 halation = float3(1.28, 0.42, 0.16) * (y * hal_mask * 0.55);
    bloom_tex.write(float4(pro_mist + halation, 1.0), gid);
}

kernel void cinema_bloom_blur_h(
    texture2d<float, access::sample> src_tex [[texture(0)]],
    texture2d<float, access::write>  dst_tex [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = dst_tex.get_width();
    uint h = dst_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 uv = (float2(gid) + 0.5) / float2(w, h);
    float dx = 1.65 / float(w);
    const float wt[5] = { 0.204164, 0.180174, 0.123832, 0.066282, 0.027631 };
    float3 acc = src_tex.sample(s, uv).rgb * wt[0];
    for (int i = 1; i < 5; i++) {
        float o = dx * float(i);
        acc += (src_tex.sample(s, uv + float2(o, 0.0)).rgb +
                src_tex.sample(s, uv - float2(o, 0.0)).rgb) * wt[i];
    }
    dst_tex.write(float4(acc, 1.0), gid);
}

kernel void cinema_bloom_blur_v(
    texture2d<float, access::sample> src_tex [[texture(0)]],
    texture2d<float, access::write>  dst_tex [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = dst_tex.get_width();
    uint h = dst_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 uv = (float2(gid) + 0.5) / float2(w, h);
    float dy = 1.65 / float(h);
    const float wt[5] = { 0.204164, 0.180174, 0.123832, 0.066282, 0.027631 };
    float3 acc = src_tex.sample(s, uv).rgb * wt[0];
    for (int i = 1; i < 5; i++) {
        float o = dy * float(i);
        acc += (src_tex.sample(s, uv + float2(0.0, o)).rgb +
                src_tex.sample(s, uv - float2(0.0, o)).rgb) * wt[i];
    }
    dst_tex.write(float4(acc, 1.0), gid);
}

// ============================================================================
// KERNEL 5: Final 4K Studio Composite (MetalFX + 2x Neural Portrait SR + VTuber 3D
//           + Background + Creative Filters + Noise-Cored Cinema Acutance
//           + Pro-Mist Halation Bloom + RED IPP2 32-bit Filmic Color Grade)
// ============================================================================
kernel void cinema_cas_and_grade(
    texture2d<float, access::read>   up_tex          [[texture(0)]],
    texture2d<float, access::sample> raw_tex         [[texture(1)]],
    texture3d<float, access::sample> lut_tex         [[texture(2)]],
    texture2d<float, access::sample> bokeh_tex       [[texture(3)]],
    texture2d<float, access::sample> media_tex       [[texture(4)]],
    texture2d<float, access::write>  out_tex         [[texture(5)]],
    texture2d<float, access::sample> gimbal_tex      [[texture(6)]],
    texture2d<float, access::sample> avatar_tex      [[texture(7)]],
    texture2d<float, access::sample> pip_tex         [[texture(8)]],
    texture2d<float, access::sample> lower_third_tex [[texture(9)]],
    texture2d<float, access::sample> depth_tex       [[texture(10)]],
    texture2d<float, access::sample> neural_sr_tex   [[texture(11)]],
    texture2d<float, access::sample> bloom_tex       [[texture(12)]],
    constant StudioParams& p                         [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.out_h) return;

    float2 out_uv = (float2(gid) + 0.5) / float2(p.out_w, p.out_h);

    // Split Screen: left half renders pure unprocessed camera (with matching mirror)
    uint split_x = p.out_w / 2;
    if (p.show_before_after != 0u) {
        if (abs(int(gid.x) - int(split_x)) <= int(max(1u, p.out_w / 1600u))) {
            out_tex.write(float4(0.93, 0.93, 0.95, 1.0), gid);
            return;
        }
        if (gid.x < split_x) {
            constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
            float2 uv = out_uv;
            if (p.mirror_camera != 0u) uv.x = 1.0 - uv.x;
            float3 raw_c = raw_tex.sample(s, uv).rgb;
            out_tex.write(float4(raw_c, 1.0), gid);
            return;
        }
    }

    uint mx = p.out_w - 1;
    uint my = p.out_h - 1;
    uint xm = gid.x > 0 ? gid.x - 1 : 0;
    uint xp = gid.x < mx ? gid.x + 1 : mx;
    uint ym = gid.y > 0 ? gid.y - 1 : 0;
    uint yp = gid.y < my ? gid.y + 1 : my;

    constexpr sampler lin_s(filter::linear, address::clamp_to_edge, coord::normalized);
    float3 c = up_tex.read(gid).rgb;
    float fg_alpha = clamp(gimbal_tex.sample(lin_s, out_uv).a, 0.0, 1.0);
    float3 n = up_tex.read(uint2(gid.x, ym)).rgb;
    float3 s_px = up_tex.read(uint2(gid.x, yp)).rgb;
    float3 w_px = up_tex.read(uint2(xm, gid.y)).rgb;
    float3 e_px = up_tex.read(uint2(xp, gid.y)).rgb;

    // Compute source-space UV matching gimbal + mirror (reused for Neural 2x Portrait SR, 3D depth bokeh & AR occlusion)
    float2 src_uv_g = out_uv;
    if (p.mirror_camera != 0u) src_uv_g.x = 1.0 - src_uv_g.x;
    {
        float aspect_g = float(p.src_w) / max(float(p.src_h), 1.0);
        float inv_zoom_g = 1.0 / max(p.gimbal_zoom, 1.0);
        float dx_g = (src_uv_g.x - 0.5) * inv_zoom_g;
        float dy_g = (src_uv_g.y - 0.5) * inv_zoom_g;
        float rx_g = (dx_g * aspect_g * p.gimbal_roll_cos - dy_g * p.gimbal_roll_sin) / aspect_g;
        float ry_g =  dx_g * aspect_g * p.gimbal_roll_sin + dy_g * p.gimbal_roll_cos;
        src_uv_g = clamp(float2(p.gimbal_cx + rx_g, p.gimbal_cy + ry_g), float2(0.0), float2(1.0));
    }

    // 0. True Neural 2x Portrait Super-Resolution (2xNomosUni_compact_otf_medium via Metal MPSGraph FP16!)
    // Seamlessly feathered directly at full 4K output resolution over the tracked face, eyes, glasses & hair!
    float neural_sr_mask = 0.0;
    if (p.neural_sr_active != 0u && p.avatar_mode == 0u) {
        float rw = max(p.neural_sr_x1 - p.neural_sr_x0, 1e-4);
        float rh = max(p.neural_sr_y1 - p.neural_sr_y0, 1e-4);
        float2 r_uv = (src_uv_g - float2(p.neural_sr_x0, p.neural_sr_y0)) / float2(rw, rh);
        if (r_uv.x > 0.0 && r_uv.x < 1.0 && r_uv.y > 0.0 && r_uv.y < 1.0) {
            float2 d = (r_uv - 0.5) * 2.0;
            float r2 = dot(d, d);
            // Smooth raised-cosine elliptical feather + foreground alpha gate so neural SR
            // enhances eyes, glasses, skin & hair organically WITHOUT fighting DSLR bokeh behind the head!
            float fg_gate = (p.bg_has_mask != 0u && p.bg_mode != 0u) ? smoothstep(0.32, 0.85, fg_alpha) : 1.0;
            neural_sr_mask = smoothstep(0.96, 0.34, r2) * fg_gate;
            if (neural_sr_mask > 0.005) {
                float3 sr_c = neural_sr_tex.sample(lin_s, r_uv).rgb;
                c = mix(c, sr_c, neural_sr_mask * 0.62);
            }
        }
    }

    // 1. Noise-Cored Skin-Protected FidelityFX CAS (4K cinema optical lens acutance — ZERO grain boost!)
    float skin = skin_mask_srgb(c);
    float eff_sharp = p.upscale_sharpness * (1.0 - 0.62 * p.skin_protection * skin) * (1.0 - 0.45 * neural_sr_mask);

    if (eff_sharp > 0.005 && p.avatar_mode == 0u) {
        float3 avg_nb = 0.25 * (n + s_px + w_px + e_px);
        float local_contrast = length(c - avg_nb);
        // Noise coring gate: ignores tiny flat-wall sensor jitter (<1.2% contrast) so 4K stays glass-clean!
        float coring = smoothstep(0.012, 0.055, local_contrast);
        float3 mn = min(c, min(min(n, s_px), min(w_px, e_px)));
        float3 mx_c = max(c, max(max(n, s_px), max(w_px, e_px)));
        float3 inv_mx = 1.0 / max(mx_c, float3(1e-4));
        float3 amp = sqrt(clamp(min(mn, 1.0 - mx_c) * inv_mx, 0.0, 1.0));
        float peak = -1.0 / mix(8.5, 4.8, clamp(eff_sharp * coring, 0.0, 1.0));
        float3 wt = amp * peak;
        c = clamp((c + (n + s_px + w_px + e_px) * wt) / (1.0 + 4.0 * wt), 0.0, 1.0);
    }

    // 2. Broad-Radius Cinema Micro-Contrast (Cooke S4 dimensional midtone pop, zero digital haloing!)
    if (p.clarity > 0.01 && p.avatar_mode == 0u) {
        uint rx_off = max(3u, p.out_w / 320u);
        uint ry_off = max(3u, p.out_h / 180u);
        uint x2m = gid.x > rx_off ? gid.x - rx_off : 0;
        uint x2p = gid.x + rx_off < p.out_w ? gid.x + rx_off : mx;
        uint y2m = gid.y > ry_off ? gid.y - ry_off : 0;
        uint y2p = gid.y + ry_off < p.out_h ? gid.y + ry_off : my;
        float3 blur = 0.25 * (
            up_tex.read(uint2(x2m, y2m)).rgb + up_tex.read(uint2(x2p, y2m)).rgb +
            up_tex.read(uint2(x2m, y2p)).rgb + up_tex.read(uint2(x2p, y2p)).rgb
        );
        float y_m = luma(c);
        float midtone_w = 4.0 * y_m * (1.0 - y_m);
        float clarity_amt = p.clarity * 0.48 * midtone_w * (1.0 - 0.50 * skin);
        c = clamp(c + (c - blur) * clarity_amt, 0.0, 1.0);
    }

    // 3. True 4K Background Compositing + VTuber 3D Avatar Replacement
    bool is_chroma_green = (p.bg_mode == 2u && p.bg_removal_style == 2u);
    float3 bg_color = render_removal_backdrop(out_uv, 0u);
    bool composite_bg = (p.bg_mode != 0u && p.bg_has_mask != 0u) || (p.avatar_mode != 0u);

    if (composite_bg) {
        if (p.bg_mode == 1u && p.bg_has_mask != 0u) {
            bg_color = bokeh_tex.sample(lin_s, src_uv_g).rgb;
        } else if (p.bg_mode == 2u) {
            bg_color = render_removal_backdrop(out_uv, p.bg_removal_style);
        } else if (p.bg_mode == 3u) {
            if (p.bg_has_media != 0u && p.bg_media_w > 0u && p.bg_media_h > 0u) {
                bg_color = sample_replacement_media(media_tex, out_uv, p);
            } else {
                bg_color = render_removal_backdrop(out_uv, 0u);
            }
        } else if (p.avatar_mode != 0u) {
            bg_color = render_removal_backdrop(out_uv, 0u);
        }

        if (p.avatar_mode != 0u) {
            float4 av = avatar_tex.sample(lin_s, out_uv);
            fg_alpha = clamp(av.a, 0.0, 1.0);
            c = is_chroma_green ? av.rgb : mix(bg_color, av.rgb, fg_alpha);
        } else {
            if (!is_chroma_green && p.bg_light_wrap > 0.01 && fg_alpha > 0.02 && fg_alpha < 0.98) {
                float edge_band = 4.0 * fg_alpha * (1.0 - fg_alpha);
                float wrap_amt = edge_band * p.bg_light_wrap * 0.35;
                c = clamp(mix(c, max(c, bg_color * 0.95 + c * 0.25), wrap_amt), 0.0, 1.0);
            }
            if (!is_chroma_green) {
                c = mix(bg_color, c, fg_alpha);
            }
        }
    }

    // 3B. 478-pt 3D Tracked Creative Filters (Glasses, Cyber Visor, 3D-Occluded Neon Halo, Anime Ink, Hologram, 3D Sparkles)
    if (p.creative_filter != 0u && !is_chroma_green) {
        c = apply_creative_filter(c, fg_alpha, out_uv, src_uv_g, n, s_px, w_px, e_px, depth_tex, p);
    }

    // 4. 32-Bit Linear RED IPP2 Filmic Color Grading & Cinema Optics Pipeline
    float3 lin = srgb_to_linear(c);

    // 4A. Hollywood Gaffer Subject-Background Separation (subtle theatrical depth even in natural rooms!)
    if (p.subject_separation > 0.01 && p.bg_has_mask != 0u && !is_chroma_green && p.avatar_mode == 0u) {
        float bg_dim = 1.0 - p.subject_separation * 0.22;
        float fg_lift = 1.0 + p.subject_separation * 0.09;
        lin *= mix(bg_dim, fg_lift, fg_alpha);
    }

    lin *= exp2(p.exposure_ev);

    float3 wb = float3(
        1.0 + p.temperature * 0.25 + p.tint * 0.08,
        1.0 - p.tint * 0.14,
        1.0 - p.temperature * 0.25 + p.tint * 0.08
    );
    lin *= max(wb, float3(0.5));

    float y_lin = luma(lin);
    if (abs(p.shadows) > 0.005) {
        float sh_mask = pow(1.0 - clamp(y_lin, 0.0, 1.0), 2.2);
        lin *= (1.0 + p.shadows * 0.85 * sh_mask);
    }
    if (abs(p.highlights) > 0.005) {
        float hi_mask = smoothstep(0.32, 1.0, y_lin);
        lin *= (1.0 + p.highlights * 0.62 * hi_mask);
    }

    // 4B. Black Pro-Mist 1/8 Highlight Bloom + Warm RED Halation (eliminates sterile digital edges!)
    if (p.cinema_bloom > 0.01 && !is_chroma_green) {
        float3 bloom = bloom_tex.sample(lin_s, src_uv_g).rgb;
        lin += bloom * (p.cinema_bloom * 0.26);
    }

    lin = apply_color_preset(lin, p.color_preset);
    lin = filmic_highlight_rolloff(lin);
    float3 graded = linear_to_srgb(lin);

    // 4C. Subtle Cinema Skin-Tone Vectorscope Polish (corrects green/magenta webcam skin toward warm healthy glow)
    if (p.color_preset == 5u && skin > 0.08) {
        float ys = luma(graded);
        float3 cinema_skin = graded * float3(1.032, 0.996, 0.962);
        graded = mix(graded, clamp(cinema_skin, 0.0, 1.0), skin * 0.48 * smoothstep(0.10, 0.80, ys));
    }

    if (abs(p.contrast) > 0.005) {
        float pivot = (p.color_preset == 5u) ? 0.43 : 0.46;
        float slope = 1.0 + p.contrast * 0.68;
        graded = clamp((graded - pivot) * slope + pivot, 0.0, 1.0);
    }

    float y_g = luma(graded);
    float max_c = max(graded.r, max(graded.g, graded.b));
    float min_c = min(graded.r, min(graded.g, graded.b));
    float sat_local = (max_c > 1e-4) ? (max_c - min_c) / max_c : 0.0;
    float vib_boost = p.vibrance * (1.0 - sat_local) * (1.0 - 0.50 * skin);
    float total_sat = max(0.0, 1.0 + p.saturation * 0.8 + vib_boost * 0.72);
    graded = clamp(mix(float3(y_g), graded, total_sat), 0.0, 1.0);

    if (p.has_custom_lut != 0u && p.lut_intensity > 0.005) {
        constexpr sampler lut_s(filter::linear, address::clamp_to_edge, coord::normalized);
        float3 lut_c = lut_tex.sample(lut_s, graded).rgb;
        graded = mix(graded, lut_c, clamp(p.lut_intensity, 0.0, 1.0));
    }

    if (p.lens_vignette > 0.005 && !is_chroma_green) {
        float2 nuv = (out_uv - 0.5) * float2(1.0, 1.12);
        float r2 = dot(nuv, nuv);
        float vig = 1.0 - smoothstep(0.16, 0.66, r2) * (p.lens_vignette * 0.46);
        graded *= vig;
    }

    // Soft organic 2x2-clumped 35mm silver-halide grain (OFF by default: micro_grain == 0.0!)
    if (p.micro_grain > 0.005 && !is_chroma_green) {
        float g_n = hash_grain(gid / 2u, p.frame_counter);
        float mid_w = 4.0 * y_g * (1.0 - y_g);
        graded = clamp(graded + g_n * (p.micro_grain * 0.016 * (0.25 + 0.75 * mid_w)), 0.0, 1.0);
    }

    if (composite_bg && is_chroma_green) {
        graded = mix(bg_color, graded, fg_alpha);
    }

    // 5. Simultaneous Dual-Camera Picture-in-Picture (PiP)
    if (p.pip_enabled != 0u && p.pip_has_frame != 0u) {
        graded = composite_pip(graded, out_uv, pip_tex, p);
    }

    // 6. Retina Broadcast Lower-Third Overlay (Bottom-Left Broadcast Safe Zone, premultiplied alpha)
    if (p.lower_third_enabled != 0u && p.has_lower_third != 0u) {
        float2 lt_min = float2(0.032, 0.825);
        float2 lt_size = float2(0.42, 0.125);
        float2 luv = (out_uv - lt_min) / lt_size;
        if (luv.x >= 0.0 && luv.x <= 1.0 && luv.y >= 0.0 && luv.y <= 1.0) {
            float4 lt = lower_third_tex.sample(lin_s, luv);
            graded = clamp(lt.rgb + graded * (1.0 - clamp(lt.a, 0.0, 1.0)), 0.0, 1.0);
        }
    }

    out_tex.write(float4(graded, 1.0), gid);
}

// ============================================================================
// KERNEL 6: Supersampled Preview Downsample OR 1:1 Native 4K Pixel-Peep Loupe
// ============================================================================
kernel void render_preview_stage(
    texture2d<float, access::sample> full_tex [[texture(0)]],
    texture2d<float, access::write>  prev_tex [[texture(1)]],
    constant StudioParams& p                  [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.preview_w || gid.y >= p.preview_h) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);

    if (p.loupe_4k_mode != 0u && p.out_w > p.preview_w && p.out_h > p.preview_h) {
        float cx_n = (p.mirror_camera != 0u) ? (1.0 - p.face_cx) : p.face_cx;
        float cy_n = p.face_cy;
        int center_x = int(clamp(cx_n, 0.15, 0.85) * float(p.out_w));
        int center_y = int(clamp(cy_n, 0.15, 0.85) * float(p.out_h));
        int x0 = clamp(center_x - int(p.preview_w / 2), 0, int(p.out_w - p.preview_w));
        int y0 = clamp(center_y - int(p.preview_h / 2), 0, int(p.out_h - p.preview_h));
        float2 uv = (float2(x0 + int(gid.x), y0 + int(gid.y)) + 0.5) / float2(p.out_w, p.out_h);
        prev_tex.write(float4(full_tex.sample(s, uv).rgb, 1.0), gid);
        return;
    }

    float2 uv = (float2(gid) + 0.5) / float2(p.preview_w, p.preview_h);
    float2 off = 0.25 / float2(p.preview_w, p.preview_h);
    float3 c = 0.25 * (
        full_tex.sample(s, uv + float2(-off.x, -off.y)).rgb +
        full_tex.sample(s, uv + float2( off.x, -off.y)).rgb +
        full_tex.sample(s, uv + float2(-off.x,  off.y)).rgb +
        full_tex.sample(s, uv + float2( off.x,  off.y)).rgb
    );
    prev_tex.write(float4(c, 1.0), gid);
}
