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
                float rad = mw * 0.38;

                float2 dl = (uv - ml) * float2(aspect, 1.0);
                float2 dr = (uv - mr) * float2(aspect, 1.0);
                float wl = exp(-dot(dl, dl) / max(rad * rad, 1e-4));
                float wr = exp(-dot(dr, dr) / max(rad * rad, 1e-4));

                // Sample slightly lower & inward so mouth corners gently lift upward and slightly wider
                sample_uv.y += (wl + wr) * eff_smile * (mw * 0.105);
                sample_uv.x += (wl - wr) * eff_smile * (mw * 0.035) / aspect;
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

    // 3. Clean-Shaven / Beard Shadow Softening (lower face + upper lip zone)
    if (p.grooming_enabled != 0u && p.clean_shaven > 0.02 && p.face_valid != 0u) {
        float2 mouth_c = 0.5 * (float2(p.mouth_l_x, p.mouth_l_y) + float2(p.mouth_r_x, p.mouth_r_y));
        float2 chin_p = float2(p.chin_x, p.chin_y);
        float2 beard_c = mix(mouth_c, chin_p, 0.42);
        float2 b_rel = (sample_uv - beard_c) / float2(max(p.face_rx * 0.78, 0.04), max(p.face_ry * 0.44, 0.03));
        float beard_zone = exp(-dot(b_rel, b_rel) * 1.8) * smoothstep(-0.25, 0.15, sample_uv.y - (mouth_c.y - p.face_ry * 0.14));
        // Protect lips and inner mouth!
        float lip_guard = 1.0 - smoothstep(0.30, 0.65, sem.a);
        float zone_w = clamp(beard_zone * lip_guard * fg_alpha * p.clean_shaven, 0.0, 1.0);
        if (zone_w > 0.02) {
            // Sample clean upper-cheek reference skin tone (average both cheeks)
            float2 ch_l = clamp(float2(p.face_cx - p.face_rx * 0.46, p.face_cy - p.face_ry * 0.05), float2(0.0), float2(1.0));
            float2 ch_r = clamp(float2(p.face_cx + p.face_rx * 0.46, p.face_cy - p.face_ry * 0.05), float2(0.0), float2(1.0));
            float3 cheek_ref = 0.5 * (clean_tex.sample(s, ch_l).rgb + clean_tex.sample(s, ch_r).rgb);

            // Detect darker/cooler stubble pixels relative to cheek tone
            float y_c = luma(c);
            float y_ref = max(luma(cheek_ref), 0.15);
            float dark_stubble = smoothstep(0.0, 0.35, (y_ref - y_c) / y_ref);
            float3 smooth_nb = 0.25 * (
                clean_tex.sample(s, sample_uv + float2( inv_src.x * 2.5, 0.0)).rgb +
                clean_tex.sample(s, sample_uv + float2(-inv_src.x * 2.5, 0.0)).rgb +
                clean_tex.sample(s, sample_uv + float2(0.0,  inv_src.y * 2.5)).rgb +
                clean_tex.sample(s, sample_uv + float2(0.0, -inv_src.y * 2.5)).rgb
            );
            float3 shaved = mix(smooth_nb, cheek_ref * clamp(y_c / y_ref * 0.55 + 0.50, 0.68, 1.08), 0.42 + 0.40 * dark_stubble);
            c = mix(c, clamp(shaved, 0.0, 1.0), zone_w * 0.78);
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

        // Skin-specific warmth & complexion matching
        if (skin_sem > 0.05) {
            float3 ratio = clamp(ref_skin / max(float3(0.70, 0.56, 0.47), float3(0.1)), float3(0.78), float3(1.25));
            float luma_gain = clamp(mix(1.0, ref_luma / max(cur_luma, 0.24), 0.28), 0.85, 1.22);
            float3 matched_skin = clamp(c * ratio * luma_gain, 0.0, 1.0);
            c = mix(c, matched_skin, skin_sem * str * 0.65);
        }
        // Scene-wide warmth & saturation tone harmonize
        float3 warm_mul = float3(1.0 + p.ref_warmth_bias * 0.25 * str, 1.0, 1.0 - p.ref_warmth_bias * 0.25 * str);
        c = clamp(c * warm_mul, 0.0, 1.0);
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

    // 7. Virtual Wardrobe Transform (BiSeNet class 16 cloth mask — turns messy shirts into studio attire)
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
        float shading = clamp(mix(cy, fold_y, 0.65) * 1.25 + 0.18, 0.22, 1.25);
        float3 styled_cloth = clamp(target_w * shading, 0.0, 1.0);
        c = mix(c, styled_cloth, clamp(cloth_sem * p.wardrobe_intensity * 0.92, 0.0, 0.94));
    }

    // 8. 3D Studio AI Relighting (Face-Normal Key Light, Under-Eye Fill, RVM Rim Backlight, Eye Catchlights)
    if (p.relight_enabled != 0u) {
        float key_az = (p.grooming_enabled != 0u && p.ref_look_active != 0u && p.ref_look_strength > 0.15)
            ? mix(p.relight_key_azimuth, p.ref_key_azimuth, p.ref_look_strength * 0.65)
            : p.relight_key_azimuth;

        if (p.face_valid != 0u && fg_alpha > 0.1) {
            float2 f_rel = (sample_uv - float2(p.face_cx, p.face_cy)) /
                           float2(max(p.face_rx * 1.45, 0.05), max(p.face_ry * 1.45, 0.06));
            float r2 = dot(f_rel, f_rel);
            float face_falloff = exp(-r2 * 0.85) * fg_alpha;

            // Analytical 3D facial normal shifted by real head yaw/pitch
            float nx = clamp(f_rel.x + p.head_yaw * 0.012, -0.95, 0.95);
            float ny = clamp(f_rel.y - p.head_pitch * 0.012, -0.95, 0.95);
            float nz = sqrt(max(1.0 - nx * nx - ny * ny, 0.08));
            float3 N = normalize(float3(nx, ny, nz));

            // Movable Virtual Softbox Key Light
            float3 L = normalize(float3(key_az * 1.15, -0.38, 0.72));
            float ndotl = max(dot(N, L), 0.0);
            float wrap_ndotl = clamp((dot(N, L) + 0.45) / 1.45, 0.0, 1.0);

            float3 key_tint = float3(
                1.0 + p.relight_key_warmth * 0.18,
                1.0 + p.relight_key_warmth * 0.04,
                1.0 - p.relight_key_warmth * 0.20
            );
            float key_boost = p.relight_key_intensity * face_falloff * (0.14 + 0.42 * wrap_ndotl);
            // Gentle shadow side sculpting adds dimensional 3D studio depth
            float shadow_side = (1.0 - ndotl) * p.relight_key_intensity * face_falloff * 0.10;
            c = clamp(c * (1.0 + key_boost * key_tint - shadow_side), 0.0, 1.0);

            // Soft Under-Eye & Shadow Fill Lift
            if (p.relight_fill_shadows > 0.02) {
                float y_cur = luma(c);
                float dark_m = pow(1.0 - clamp(y_cur, 0.0, 1.0), 2.0) * face_falloff;
                c = clamp(c * (1.0 + p.relight_fill_shadows * 0.55 * dark_m), 0.0, 1.0);
            }

            // DSLR Softbox Iris Specular Catchlights (makes eyes sparkle on camera!)
            if (p.relight_catchlights > 0.02) {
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

        // Studio Hair & Shoulder Rim Backlight (uses RVM foreground silhouette edge!)
        if (p.relight_rim_intensity > 0.02 && p.bg_has_mask != 0u && fg_alpha > 0.05) {
            float a_in = clean_tex.sample(s, sample_uv + float2(-key_az * inv_src.x * 7.0, inv_src.y * 5.0)).a;
            float rim_edge = clamp((fg_alpha - a_in) * 1.4, 0.0, 1.0) +
                             (4.0 * fg_alpha * (1.0 - fg_alpha) * 0.55);
            float3 rim_col = mix(float3(0.75, 0.86, 1.0), float3(1.0, 0.88, 0.72), clamp(0.5 + p.relight_key_warmth * 0.5, 0.0, 1.0));
            c = clamp(c + rim_col * (rim_edge * p.relight_rim_intensity * 0.42), 0.0, 1.0);
        }
    }

    styled_tex.write(float4(c, alpha), gid);
}

// ============================================================================
// KERNEL 1C: Real-Time 60 FPS 3D SDF Raymarched Studio VTuber Avatar
// Styles: 1 = Anime Cel VTuber, 2 = 3D Studio Sculpt, 3 = Cyber Droid
// Driven live by 478-pt head yaw/pitch/roll, gaze_x/y, left/right blink, mouth_open & brow_lift!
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
inline float smin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

inline float3 rot_y(float3 p, float a) { float c = cos(a), s = sin(a); return float3(c*p.x + s*p.z, p.y, -s*p.x + c*p.z); }
inline float3 rot_x(float3 p, float a) { float c = cos(a), s = sin(a); return float3(p.x, c*p.y - s*p.z, s*p.y + c*p.z); }
inline float3 rot_z(float3 p, float a) { float c = cos(a), s = sin(a); return float3(c*p.x - s*p.y, s*p.x + c*p.y, p.z); }

// Returns (distance, material_id): 1=skin/head, 2=hair/visor, 3=shirt/body, 4=eye_sclera, 5=iris, 6=mouth/accent
inline float2 map_vtuber_scene(float3 wp, constant StudioParams& p, uint style) {
    // Gentle breathing bob
    float breath = sin(float(p.frame_counter) * 0.045) * 0.012;

    // Shoulders & Studio Torso (stationary base with subtle sway)
    float3 bp = wp - float3(0.0, -0.68 + breath, 0.04);
    float d_torso = sd_ellipsoid(bp, float3(0.56, 0.42, 0.26));
    float d_neck = sd_capsule(wp - float3(0.0, -0.24 + breath, 0.02), float3(0.0, -0.14, 0.0), float3(0.0, 0.10, 0.0), 0.115);

    // Head space rotated smoothly by user's real 3D head pose!
    float yaw = clamp(p.head_yaw, -38.0, 38.0) * 0.0174533 * (p.mirror_camera != 0u ? -1.0 : 1.0);
    float pitch = clamp(p.head_pitch, -26.0, 26.0) * 0.0174533;
    float roll = clamp(p.head_roll, -28.0, 28.0) * 0.0174533 * (p.mirror_camera != 0u ? -1.0 : 1.0);

    float3 hp = wp - float3(0.0, 0.12 + breath, 0.0);
    hp = rot_z(rot_x(rot_y(hp, -yaw), pitch), -roll);

    // Head sculpt (slightly stylized anime jaw vs rounded 3D sculpt vs sleek cyber helmet)
    float d_cranium = sd_ellipsoid(hp - float3(0.0, 0.04, 0.0), float3(0.32, 0.36, 0.31));
    float d_chin = sd_sphere(hp - float3(0.0, -0.20, 0.08), (style == 1u) ? 0.16 : 0.19);
    float d_head = smin(d_cranium, d_chin, 0.12);
    // Cute ears
    float3 ep = float3(abs(hp.x), hp.y, hp.z);
    d_head = smin(d_head, sd_ellipsoid(ep - float3(0.31, -0.02, -0.02), float3(0.055, 0.095, 0.045)), 0.03);

    float2 res = float2(d_torso, 3.0);
    if (d_neck < res.x) res = float2(d_neck, (style == 3u) ? 3.0 : 1.0);
    if (d_head < res.x) res = float2(d_head, 1.0);

    // Hair cap & flowing side locks (for Anime & Studio Sculpt) or Cyber Headset Ears (for Cyber Droid)
    if (style != 3u) {
        float sway = sin(float(p.frame_counter) * 0.05) * 0.015 + yaw * 0.06;
        float d_hair_top = sd_ellipsoid(hp - float3(0.0, 0.11, -0.04), float3(0.355, 0.34, 0.34));
        // Cut out face opening in front of hair cap
        float d_face_cut = sd_ellipsoid(hp - float3(0.0, -0.04, 0.22), float3(0.27, 0.28, 0.22));
        float d_hair = max(d_hair_top, -d_face_cut);
        // Stylish bangs & side strands
        float d_bangs = sd_capsule(hp, float3(-0.22, 0.24, 0.24), float3(0.02, 0.15, 0.30), 0.068);
        float d_bangs2 = sd_capsule(hp, float3(0.22, 0.24, 0.23), float3(0.08, 0.16, 0.30), 0.062);
        float d_side_l = sd_capsule(hp, float3(-0.32, 0.10, 0.02), float3(-0.34 + sway, -0.26, 0.05), 0.082);
        float d_side_r = sd_capsule(hp, float3( 0.32, 0.10, 0.02), float3( 0.34 + sway, -0.26, 0.05), 0.082);
        d_hair = smin(d_hair, min(min(d_bangs, d_bangs2), min(d_side_l, d_side_r)), 0.04);
        if (d_hair < res.x) res = float2(d_hair, 2.0);
    } else {
        // Sleek Cyber Droid visor band & glowing antenna fins
        float d_visor = sd_ellipsoid(hp - float3(0.0, 0.02, 0.14), float3(0.28, 0.11, 0.21));
        float d_fin = sd_capsule(ep, float3(0.32, 0.02, -0.01), float3(0.39, 0.22, -0.05), 0.032);
        if (d_visor < res.x) res = float2(d_visor, 2.0);
        if (d_fin < res.x) res = float2(d_fin, 6.0);
    }

    // Articulated Eyes + Live Blinks + Live Gaze Tracking!
    float gx = clamp(p.gaze_x, -1.0, 1.0) * 0.032 * (p.mirror_camera != 0u ? -1.0 : 1.0);
    float gy = clamp(-p.gaze_y, -1.0, 1.0) * 0.024;
    for (int side = -1; side <= 1; side += 2) {
        float open_e = (side < 0) ? clamp(p.eye_r_open, 0.08, 1.0) : clamp(p.eye_l_open, 0.08, 1.0);
        float eye_h = mix(0.012, (style == 1u) ? 0.068 : 0.052, open_e);
        float3 ec = float3(float(side) * 0.125, 0.025, 0.275);
        float d_sclera = sd_ellipsoid(hp - ec, float3(0.064, eye_h, 0.042));
        if (d_sclera < res.x) res = float2(d_sclera, 4.0);

        if (open_e > 0.22) {
            float3 ic = ec + float3(gx, gy, 0.030);
            float d_iris = sd_ellipsoid(hp - ic, float3(0.036, min(0.042, eye_h * 0.88), 0.022));
            if (d_iris < res.x) res = float2(d_iris, 5.0);
        }

        // Expressive Eyebrows driven by brow_lift
        float by = 0.115 + p.brow_lift * 0.038;
        float d_brow = sd_capsule(hp, float3(float(side)*0.075, by, 0.295), float3(float(side)*0.18, by - 0.012, 0.265), 0.014);
        if (style != 3u && d_brow < res.x) res = float2(d_brow, 2.0);
    }

    // Lip-Synced Expressive Mouth driven by mouth_open (MAR) & smile_assist!
    float m_open = clamp(p.mouth_open, 0.0, 1.0);
    float m_h = mix(0.012, 0.072, m_open);
    float m_w = mix(0.072, 0.056, m_open * 0.5) + p.smile_assist * 0.022;
    float3 mc = float3(0.0, -0.145, 0.278);
    float d_mouth = sd_ellipsoid(hp - mc, float3(m_w, m_h, 0.032));
    if (d_mouth < res.x) res = float2(d_mouth, 6.0);

    return res;
}

inline float3 calc_vtuber_normal(float3 pos, constant StudioParams& p, uint style) {
    float2 e = float2(0.0025, -0.0025);
    return normalize(
        e.xyy * map_vtuber_scene(pos + e.xyy, p, style).x +
        e.yyx * map_vtuber_scene(pos + e.yyx, p, style).x +
        e.yxy * map_vtuber_scene(pos + e.yxy, p, style).x +
        e.xxx * map_vtuber_scene(pos + e.xxx, p, style).x
    );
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

    // Subtle pan tracking user's face position
    float pan_x = (p.face_valid != 0u) ? ((p.mirror_camera != 0u ? (1.0 - p.face_cx) : p.face_cx) - 0.5) * 0.65 : 0.0;
    float pan_y = (p.face_valid != 0u) ? (0.45 - p.face_cy) * 0.45 : 0.0;

    float3 ro = float3(-pan_x, -pan_y, 2.05);
    float3 rd = normalize(float3(ndc.x * 0.58, ndc.y * 0.58, -1.0));

    float t = 0.0;
    float mat_id = 0.0;
    bool hit = false;
    uint style = p.avatar_mode;

    for (int i = 0; i < 52; i++) {
        float3 pos = ro + rd * t;
        float2 d = map_vtuber_scene(pos, p, style);
        if (d.x < 0.0025) {
            hit = true;
            mat_id = d.y;
            break;
        }
        t += d.x * 0.92;
        if (t > 4.2) break;
    }

    if (!hit) {
        avatar_tex.write(float4(0.0, 0.0, 0.0, 0.0), gid);
        return;
    }

    float3 pos = ro + rd * t;
    float3 N = calc_vtuber_normal(pos, p, style);
    float3 V = -rd;
    float3 L_key = normalize(float3(0.55 + p.relight_key_azimuth * 0.4, 0.65, 0.85));
    float3 L_rim = normalize(float3(-0.75, 0.55, -0.55));

    float ndotl = max(dot(N, L_key), 0.0);
    float rim = pow(1.0 - max(dot(N, V), 0.0), 2.8);
    float spec = pow(max(dot(reflect(-L_key, N), V), 0.0), 24.0);

    float3 base_col = float3(0.96, 0.84, 0.77);
    if (style == 1u) {
        // Anime Cel VTuber Palette (vibrant indigo hair, crisp studio hoodie, glowing eyes)
        if (mat_id == 1.0) base_col = float3(0.98, 0.85, 0.78);
        else if (mat_id == 2.0) base_col = float3(0.28, 0.34, 0.82);
        else if (mat_id == 3.0) base_col = float3(0.14, 0.16, 0.24);
        else if (mat_id == 4.0) base_col = float3(0.98, 0.99, 1.0);
        else if (mat_id == 5.0) base_col = float3(0.20, 0.55, 0.98);
        else if (mat_id == 6.0) base_col = float3(0.84, 0.42, 0.48);
    } else if (style == 2u) {
        // 3D Studio Sculpt (warm Pixar/clay studio aesthetic)
        if (mat_id == 1.0) base_col = float3(0.92, 0.76, 0.65);
        else if (mat_id == 2.0) base_col = float3(0.20, 0.14, 0.11);
        else if (mat_id == 3.0) base_col = float3(0.18, 0.22, 0.30);
        else if (mat_id == 4.0) base_col = float3(0.97, 0.97, 0.96);
        else if (mat_id == 5.0) base_col = float3(0.14, 0.24, 0.38);
        else if (mat_id == 6.0) base_col = float3(0.76, 0.38, 0.36);
    } else {
        // Cyber Droid (matte obsidian titanium + luminous cyan LED visor eyes!)
        if (mat_id == 1.0) base_col = float3(0.84, 0.87, 0.93);
        else if (mat_id == 2.0) base_col = float3(0.06, 0.08, 0.13);
        else if (mat_id == 3.0) base_col = float3(0.11, 0.13, 0.18);
        else if (mat_id == 4.0) base_col = float3(0.12, 0.88, 0.98);
        else if (mat_id == 5.0) base_col = float3(0.92, 1.0, 1.0);
        else if (mat_id == 6.0) base_col = float3(0.36, 0.45, 0.98);
    }

    float shade = (style == 1u)
        ? (0.58 + 0.46 * smoothstep(0.18, 0.32, ndotl)) // crisp 2-tone anime cel shading!
        : (0.38 + 0.66 * ndotl);

    float3 col = base_col * shade;
    // Emissive eyes on Cyber Droid & crisp anime iris specular sparkle
    if (mat_id == 5.0 || (style == 3u && (mat_id == 4.0 || mat_id == 6.0))) {
        col = base_col * 1.15 + float3(0.35) * spec;
    } else {
        col += float3(0.18, 0.22, 0.34) * max(dot(N, L_rim), 0.0) * 0.45;
        col += float3(0.55, 0.64, 1.0) * rim * 0.42;
        col += float3(0.35) * spec * ((mat_id == 2.0) ? 0.55 : 0.22);
    }

    // Crisp anti-aliased anime silhouette rim outline on Anime Cel style
    if (style == 1u) {
        float outline = smoothstep(0.72, 0.90, 1.0 - max(dot(N, V), 0.0));
        col = mix(col, float3(0.09, 0.10, 0.16), outline * 0.65);
    }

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
    float3 n_col,
    float3 s_col,
    float3 w_col,
    float3 e_col,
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
            // Rounded designer frames around each eye + nose bridge
            float2 ql = abs(rq - float2(-0.52, 0.0)) - float2(0.28, 0.21);
            float2 qr = abs(rq - float2( 0.52, 0.0)) - float2(0.28, 0.21);
            float dl = length(max(ql, float2(0.0))) + min(max(ql.x, ql.y), 0.0) - 0.11;
            float dr = length(max(qr, float2(0.0))) + min(max(qr.x, qr.y), 0.0) - 0.11;
            float d_lens = min(dl, dr);
            float d_bridge = length(max(abs(rq - float2(0.0, -0.05)) - float2(0.16, 0.028), float2(0.0)));
            float frame_m = 1.0 - smoothstep(0.0, 0.048, min(abs(d_lens), d_bridge));
            float lens_m = 1.0 - smoothstep(-0.01, 0.015, d_lens);
            float glint = smoothstep(0.25, 0.55, rq.x * 0.6 - rq.y * 0.9) * 0.16;
            col = mix(col, clamp(col * float3(0.84, 0.88, 0.96) + float3(glint), 0.0, 1.0), lens_m * 0.55);
            col = mix(col, float3(0.08, 0.09, 0.12), frame_m * 0.94);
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
    // 3: Depth-Ordered Neon Aura Halo (glows behind your head via RVM matte!)
    else if (p.creative_filter == 3u && p.face_valid != 0u) {
        float2 head_top = src_to_out_uv(float2(p.face_cx, p.face_cy - p.face_ry * 1.05), p);
        float2 d = (out_uv - head_top) * float2(aspect, 2.75);
        float ring_r = max(p.face_rx * 1.25 * max(p.gimbal_zoom, 1.0), 0.08);
        float dist_ring = abs(length(d) - ring_r);
        float glow = exp(-dist_ring * 32.0) * 1.1 + exp(-dist_ring * 8.0) * 0.35;
        // Back arc passes behind hair (1 - fg_alpha); front lower arc passes softly in front!
        float depth_vis = (out_uv.y < head_top.y) ? (1.0 - fg_alpha * 0.92) : 1.0;
        float3 halo_col = mix(float3(0.38, 0.48, 1.0), float3(0.24, 0.95, 0.88), 0.5 + 0.5 * sin(float(p.frame_counter) * 0.05));
        col = clamp(col + halo_col * glow * depth_vis, 0.0, 1.0);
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
    // 6: Golden Studio Sparkles (floating warm bokeh stars behind subject!)
    else if (p.creative_filter == 6u) {
        float bg_vis = 1.0 - fg_alpha * 0.88;
        if (bg_vis > 0.05) {
            float t = float(p.frame_counter) * 0.022;
            float sparkle = 0.0;
            for (int i = 0; i < 12; i++) {
                float fi = float(i);
                float sx = fract(sin(fi * 127.1 + 1.3) * 43758.5453);
                float sy = fract(sin(fi * 311.7 + 4.7) * 43758.5453 - t * (0.08 + 0.04 * fract(fi * 0.37)));
                float2 dd = (out_uv - float2(sx, sy)) * float2(aspect, 1.0);
                float pulse = 0.45 + 0.55 * sin(t * 2.5 + fi * 1.9);
                float star = exp(-dot(dd, dd) * 1800.0) + 0.45 * exp(-(abs(dd.x) * 95.0 + abs(dd.y) * 95.0));
                sparkle += star * pulse;
            }
            col = clamp(col + float3(1.0, 0.84, 0.48) * (sparkle * bg_vis * 0.75), 0.0, 1.0);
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
// KERNEL 5: Final 4K Studio Composite (MetalFX + VTuber 3D + Background + Creative Filters
//           + Skin-Protected CAS + 32-bit Filmic Color Grade + Dual-Cam PiP + Lower-Third)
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
    constant StudioParams& p                         [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.out_h) return;

    float2 out_uv = (float2(gid) + 0.5) / float2(p.out_w, p.out_h);

    // Split Screen: left half renders pure unprocessed camera (with matching mirror)
    uint split_x = p.out_w / 2;
    if (p.show_before_after != 0u) {
        if (abs(int(gid.x) - int(split_x)) <= int(max(1u, p.out_w / 960u))) {
            out_tex.write(float4(0.345, 0.396, 0.949, 1.0), gid);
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

    // 1. Skin-Protected FidelityFX CAS (4K optical lens acutance)
    float skin = skin_mask_srgb(c);
    float eff_sharp = p.upscale_sharpness * (1.0 - 0.65 * p.skin_protection * skin);

    if (eff_sharp > 0.005 && p.avatar_mode == 0u) {
        float3 mn = min(c, min(min(n, s_px), min(w_px, e_px)));
        float3 mx_c = max(c, max(max(n, s_px), max(w_px, e_px)));
        float3 inv_mx = 1.0 / max(mx_c, float3(1e-4));
        float3 amp = sqrt(clamp(min(mn, 1.0 - mx_c) * inv_mx, 0.0, 1.0));
        float peak = -1.0 / mix(8.0, 4.6, clamp(eff_sharp, 0.0, 1.0));
        float3 wt = amp * peak;
        c = clamp((c + (n + s_px + w_px + e_px) * wt) / (1.0 + 4.0 * wt), 0.0, 1.0);
    }

    // 2. Local Midtone Clarity
    if (p.clarity > 0.01 && p.avatar_mode == 0u) {
        uint x2m = gid.x > 2 ? gid.x - 2 : 0;
        uint x2p = gid.x + 2 < p.out_w ? gid.x + 2 : mx;
        uint y2m = gid.y > 2 ? gid.y - 2 : 0;
        uint y2p = gid.y + 2 < p.out_h ? gid.y + 2 : my;
        float3 blur = 0.25 * (
            up_tex.read(uint2(x2m, y2m)).rgb + up_tex.read(uint2(x2p, y2m)).rgb +
            up_tex.read(uint2(x2m, y2p)).rgb + up_tex.read(uint2(x2p, y2p)).rgb
        );
        float y_m = luma(c);
        float midtone_w = 4.0 * y_m * (1.0 - y_m);
        float clarity_amt = p.clarity * 0.42 * midtone_w * (1.0 - 0.55 * skin);
        c = clamp(c + (c - blur) * clarity_amt, 0.0, 1.0);
    }

    // 3. True 4K Background Compositing + VTuber 3D Avatar Replacement
    bool is_chroma_green = (p.bg_mode == 2u && p.bg_removal_style == 2u);
    float3 bg_color = render_removal_backdrop(out_uv, 0u);
    bool composite_bg = (p.bg_mode != 0u && p.bg_has_mask != 0u) || (p.avatar_mode != 0u);

    if (composite_bg) {
        if (p.bg_mode == 1u && p.bg_has_mask != 0u) {
            float2 b_uv = out_uv;
            if (p.mirror_camera != 0u) b_uv.x = 1.0 - b_uv.x;
            float aspect = float(p.src_w) / max(float(p.src_h), 1.0);
            float inv_zoom = 1.0 / max(p.gimbal_zoom, 1.0);
            float dx_n = (b_uv.x - 0.5) * inv_zoom;
            float dy_n = (b_uv.y - 0.5) * inv_zoom;
            float rx = (dx_n * aspect * p.gimbal_roll_cos - dy_n * p.gimbal_roll_sin) / aspect;
            float ry =  dx_n * aspect * p.gimbal_roll_sin + dy_n * p.gimbal_roll_cos;
            float2 src_uv = clamp(float2(p.gimbal_cx + rx, p.gimbal_cy + ry), float2(0.0), float2(1.0));
            bg_color = bokeh_tex.sample(lin_s, src_uv).rgb;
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

    // 3B. 478-pt 3D Tracked Creative Filters (Glasses, Cyber Visor, Neon Halo, Anime Ink, Hologram, Sparkle)
    if (p.creative_filter != 0u && !is_chroma_green) {
        c = apply_creative_filter(c, fg_alpha, out_uv, n, s_px, w_px, e_px, p);
    }

    // 4. 32-Bit Linear Filmic Color Grading Pipeline
    float3 lin = srgb_to_linear(c);
    lin *= exp2(p.exposure_ev);

    float3 wb = float3(
        1.0 + p.temperature * 0.25 + p.tint * 0.08,
        1.0 - p.tint * 0.14,
        1.0 - p.temperature * 0.25 + p.tint * 0.08
    );
    lin *= max(wb, float3(0.5));

    float y_lin = luma(lin);
    if (abs(p.shadows) > 0.005) {
        float sh_mask = pow(1.0 - clamp(y_lin, 0.0, 1.0), 2.4);
        lin *= (1.0 + p.shadows * 0.85 * sh_mask);
    }
    if (abs(p.highlights) > 0.005) {
        float hi_mask = smoothstep(0.35, 1.0, y_lin);
        lin *= (1.0 + p.highlights * 0.55 * hi_mask);
    }

    lin = apply_color_preset(lin, p.color_preset);
    lin = filmic_highlight_rolloff(lin);
    float3 graded = linear_to_srgb(lin);

    if (abs(p.contrast) > 0.005) {
        float pivot = 0.46;
        float slope = 1.0 + p.contrast * 0.65;
        graded = clamp((graded - pivot) * slope + pivot, 0.0, 1.0);
    }

    float y_g = luma(graded);
    float max_c = max(graded.r, max(graded.g, graded.b));
    float min_c = min(graded.r, min(graded.g, graded.b));
    float sat_local = (max_c > 1e-4) ? (max_c - min_c) / max_c : 0.0;
    float vib_boost = p.vibrance * (1.0 - sat_local) * (1.0 - 0.55 * skin);
    float total_sat = max(0.0, 1.0 + p.saturation * 0.8 + vib_boost * 0.7);
    graded = clamp(mix(float3(y_g), graded, total_sat), 0.0, 1.0);

    if (p.has_custom_lut != 0u && p.lut_intensity > 0.005) {
        constexpr sampler lut_s(filter::linear, address::clamp_to_edge, coord::normalized);
        float3 lut_c = lut_tex.sample(lut_s, graded).rgb;
        graded = mix(graded, lut_c, clamp(p.lut_intensity, 0.0, 1.0));
    }

    if (p.lens_vignette > 0.005 && !is_chroma_green) {
        float2 nuv = out_uv - 0.5;
        float r2 = dot(nuv, nuv);
        float vig = 1.0 - smoothstep(0.18, 0.68, r2) * (p.lens_vignette * 0.42);
        graded *= vig;
    }

    if (p.micro_grain > 0.005 && !is_chroma_green) {
        float g_n = hash_grain(gid, p.frame_counter);
        float mid_w = 1.0 - abs(2.0 * y_g - 1.0);
        graded = clamp(graded + g_n * (p.micro_grain * 0.028 * (0.4 + 0.6 * mid_w)), 0.0, 1.0);
    }

    if (composite_bg && is_chroma_green) {
        graded = mix(bg_color, graded, fg_alpha);
    }

    // 5. Simultaneous Dual-Camera Picture-in-Picture (PiP)
    if (p.pip_enabled != 0u && p.pip_has_frame != 0u) {
        graded = composite_pip(graded, out_uv, pip_tex, p);
    }

    // 6. Retina Broadcast Lower-Third Overlay (Bottom-Left Broadcast Safe Zone)
    if (p.lower_third_enabled != 0u && p.has_lower_third != 0u) {
        float2 lt_min = float2(0.032, 0.825);
        float2 lt_size = float2(0.42, 0.125);
        float2 luv = (out_uv - lt_min) / lt_size;
        if (luv.x >= 0.0 && luv.x <= 1.0 && luv.y >= 0.0 && luv.y <= 1.0) {
            float4 lt = lower_third_tex.sample(lin_s, luv);
            graded = mix(graded, lt.rgb, clamp(lt.a, 0.0, 1.0));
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
