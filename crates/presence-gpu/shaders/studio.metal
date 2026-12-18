#include <metal_stdlib>
using namespace metal;

struct StudioParams {
    // Frame dimensions
    uint src_w;
    uint src_h;
    uint out_w;
    uint out_h;
    uint preview_w;
    uint preview_h;

    // Frame generation & temporal denoise
    float interp_alpha;       // 0.0..1.0 (<0.55 = VT ML mid-frame, >=0.55 = current frame)
    float motion_sensitivity; // 0.5..2.0 occlusion rejection threshold
    float denoise_strength;   // 0.0..1.0 temporal + bilateral CMOS sensor denoise
    uint  frame_gen_active;   // 1 if frame generation enabled
    uint  has_vt_mid;         // 1 if Apple VideoToolbox ML midpoint frame is bound in mid_tex

    // 4K Upscaling & Cinema ISP
    float upscale_sharpness;  // 0.0..1.0 CAS acutance
    float skin_protection;    // 0.0..1.0 protects skin pores from harsh sharpening
    float micro_grain;        // 0.0..1.0 subtle cinema sensor micro-texture
    float lens_vignette;      // 0.0..1.0 subtle 35mm full-frame optical vignette

    // Studio Gimbal & Output Orientation
    float gimbal_cx;
    float gimbal_cy;
    float gimbal_zoom;
    float gimbal_roll_cos;
    float gimbal_roll_sin;
    uint  mirror_camera;      // 1 = mirror broadcast output
    uint  show_before_after;  // 1 = left raw / right presence split
    uint  loupe_4k_mode;      // 1 = 1:1 native 4K crop centered on face/frame

    // Color Grading & Camera ISP (32-bit linear filmic)
    float exposure_ev;        // -2.0 .. +2.0 EV
    float contrast;           // -1.0 .. +1.0
    float highlights;         // -1.0 .. +1.0
    float shadows;            // -1.0 .. +1.0
    float temperature;        // -1.0 (cool) .. +1.0 (warm)
    float tint;               // -1.0 (green) .. +1.0 (magenta)
    float saturation;         // -1.0 .. +1.0
    float vibrance;           // -1.0 .. +1.0
    float clarity;            //  0.0 .. +1.0 local midtone pop
    uint  color_preset;       // 0=Natural, 1=StudioWarm, 2=CinemaTeal, 3=CrispClean, 4=MoodyNoir
    float lut_intensity;      // 0.0 .. 1.0 (when 3D LUT loaded)
    uint  has_custom_lut;     // 1 if custom .cube 3D LUT is bound
    uint  frame_counter;      // for temporally-varied subtle film grain
    float face_cx;            // normalized face center for 4K Loupe
    float face_cy;

    // Background Studio Engine (Blur / Removal / Multi-Media Replacement)
    uint  bg_mode;            // 0=Off, 1=DSLR Bokeh Blur, 2=Removal Backdrop, 3=Media Replace
    uint  bg_removal_style;   // 0=StudioDark, 1=PureBlack, 2=ChromaGreen, 3=StudioLight
    float bg_blur_strength;   // 0.0..1.0 aperture bokeh radius (also softens replaced media if >0)
    float bg_edge_refine;     // 0.0..1.0 guided hair-edge refinement & edge decontamination
    float bg_light_wrap;      // 0.0..1.0 subtle ambient light wrap from replacement bg onto edges
    uint  bg_has_mask;        // 1 if person segmentation matte is valid
    uint  bg_has_media;       // 1 if replacement image/gif/video texture is uploaded
    uint  bg_media_w;         // width of replacement media texture (for aspect-fill cover crop)
    uint  bg_media_h;         // height of replacement media texture
};

struct FlowParams {
    uint  w;
    uint  h;
    uint  has_coarse;
    float max_step;
};

constant float3 LUMA_REC709 = float3(0.2126, 0.7152, 0.0722);

inline float luma(float3 c) {
    return dot(c, LUMA_REC709);
}

inline float3 srgb_to_linear(float3 c) {
    float3 lo = c / 12.92;
    float3 hi = pow(max((c + 0.055) / 1.055, float3(0.0)), float3(2.4));
    return select(hi, lo, c <= 0.04045);
}

inline float3 linear_to_srgb(float3 c) {
    c = max(c, float3(0.0));
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(c, float3(1.0 / 2.4)) - 0.055;
    return clamp(select(hi, lo, c <= 0.0031308), 0.0, 1.0);
}

inline float3 filmic_highlight_rolloff(float3 x) {
    float3 a = max(x, float3(0.0));
    float3 shoulder = 0.65 + 0.35 * tanh((a - 0.65) / 0.55);
    return select(a, shoulder, a > 0.65);
}

inline float skin_mask_srgb(float3 rgb) {
    float cb = -0.168736 * rgb.r - 0.331264 * rgb.g + 0.5 * rgb.b + 0.5;
    float cr =  0.5 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b + 0.5;
    float dcb = (cb - 0.405) / 0.115;
    float dcr = (cr - 0.595) / 0.115;
    float d2 = dcb * dcb + dcr * dcr;
    float y = luma(rgb);
    float y_valid = smoothstep(0.08, 0.22, y) * (1.0 - smoothstep(0.88, 0.98, y));
    return clamp(exp(-1.1 * d2) * y_valid, 0.0, 1.0);
}

// ============================================================================
// KERNEL 1: Build luminance pyramid (BGRA8 -> R16F, or R16F -> R16F 2x downsample)
// ============================================================================
kernel void extract_luma_half(
    texture2d<float, access::sample> src_tex [[texture(0)]],
    texture2d<float, access::write>  dst_luma [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = dst_luma.get_width();
    uint h = dst_luma.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 uv = (float2(gid) + 0.5) / float2(w, h);
    float2 texel = 0.5 / float2(w, h);

    float l = 0.25 * (
        luma(src_tex.sample(s, uv + float2(-texel.x, -texel.y)).rgb) +
        luma(src_tex.sample(s, uv + float2( texel.x, -texel.y)).rgb) +
        luma(src_tex.sample(s, uv + float2(-texel.x,  texel.y)).rgb) +
        luma(src_tex.sample(s, uv + float2( texel.x,  texel.y)).rgb)
    );
    dst_luma.write(float4(l, 0.0, 0.0, 1.0), gid);
}

kernel void downsample_luma(
    texture2d<float, access::sample> src_luma [[texture(0)]],
    texture2d<float, access::write>  dst_luma [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = dst_luma.get_width();
    uint h = dst_luma.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 uv = (float2(gid) + 0.5) / float2(w, h);
    float2 texel = 0.5 / float2(w, h);

    float l = 0.25 * (
        src_luma.sample(s, uv + float2(-texel.x, -texel.y)).r +
        src_luma.sample(s, uv + float2( texel.x, -texel.y)).r +
        src_luma.sample(s, uv + float2(-texel.x,  texel.y)).r +
        src_luma.sample(s, uv + float2( texel.x,  texel.y)).r
    );
    dst_luma.write(float4(l, 0.0, 0.0, 1.0), gid);
}

// ============================================================================
// KERNEL 2: Coarse-to-Fine Pyramid Lucas-Kanade Dense Optical Flow (RG16F)
// ============================================================================
kernel void estimate_optical_flow(
    texture2d<float, access::sample> prev_luma   [[texture(0)]],
    texture2d<float, access::sample> curr_luma   [[texture(1)]],
    texture2d<float, access::sample> coarse_flow [[texture(2)]],
    texture2d<float, access::write>  out_flow    [[texture(3)]],
    constant FlowParams& fp                      [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= fp.w || gid.y >= fp.h) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 inv_dim = 1.0 / float2(fp.w, fp.h);
    float2 uv = (float2(gid) + 0.5) * inv_dim;

    float2 flow = float2(0.0);
    if (fp.has_coarse != 0) {
        flow = coarse_flow.sample(s, uv).rg * 2.0;
    }

    for (int iter = 0; iter < 2; iter++) {
        float s_xx = 0.0, s_yy = 0.0, s_xy = 0.0;
        float s_xt = 0.0, s_yt = 0.0;

        for (int dy = -2; dy <= 2; dy++) {
            for (int dx = -2; dx <= 2; dx++) {
                float w = exp(-0.18 * float(dx * dx + dy * dy));
                float2 p_uv = uv + float2(dx, dy) * inv_dim;
                float2 w_uv = p_uv - flow * inv_dim;

                float c_val = curr_luma.sample(s, p_uv).r;
                float p_val = prev_luma.sample(s, w_uv).r;

                float ix = 0.25 * (
                    (curr_luma.sample(s, p_uv + float2(inv_dim.x, 0.0)).r -
                     curr_luma.sample(s, p_uv - float2(inv_dim.x, 0.0)).r) +
                    (prev_luma.sample(s, w_uv + float2(inv_dim.x, 0.0)).r -
                     prev_luma.sample(s, w_uv - float2(inv_dim.x, 0.0)).r)
                );
                float iy = 0.25 * (
                    (curr_luma.sample(s, p_uv + float2(0.0, inv_dim.y)).r -
                     curr_luma.sample(s, p_uv - float2(0.0, inv_dim.y)).r) +
                    (prev_luma.sample(s, w_uv + float2(0.0, inv_dim.y)).r -
                     prev_luma.sample(s, w_uv - float2(0.0, inv_dim.y)).r)
                );
                float it = c_val - p_val;

                s_xx += w * ix * ix;
                s_yy += w * iy * iy;
                s_xy += w * ix * iy;
                s_xt += w * ix * it;
                s_yt += w * iy * it;
            }
        }

        float reg = 0.0045;
        float a = s_xx + reg;
        float d = s_yy + reg;
        float b = s_xy;
        float det = a * d - b * b;

        if (det > 1e-6) {
            float2 delta = float2(
                -( d * s_xt - b * s_yt) / det,
                -(-b * s_xt + a * s_yt) / det
            );
            delta = clamp(delta, float2(-fp.max_step), float2(fp.max_step));
            flow += delta;
        }
    }

    flow = clamp(flow, float2(-32.0), float2(32.0));
    out_flow.write(float4(flow, 0.0, 1.0), gid);
}

kernel void smooth_optical_flow(
    texture2d<float, access::sample> raw_flow  [[texture(0)]],
    texture2d<float, access::sample> curr_luma [[texture(1)]],
    texture2d<float, access::write>  out_flow  [[texture(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_flow.get_width();
    uint h = out_flow.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 inv_dim = 1.0 / float2(w, h);
    float2 uv = (float2(gid) + 0.5) * inv_dim;
    float center_l = curr_luma.sample(s, uv).r;

    float2 sum_f = float2(0.0);
    float sum_w = 0.0;
    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            float2 off = uv + float2(dx, dy) * inv_dim;
            float dl = curr_luma.sample(s, off).r - center_l;
            float wt = exp(-0.22 * float(dx * dx + dy * dy) - 38.0 * dl * dl);
            sum_f += raw_flow.sample(s, off).rg * wt;
            sum_w += wt;
        }
    }
    out_flow.write(float4(sum_f / max(sum_w, 1e-5), 0.0, 1.0), gid);
}

// ============================================================================
// KERNEL 3: Apple VideoToolbox ML 60FPS Frame Selection (with Optical-Flow Fallback)
//           + Temporal/YCbCr Sensor Denoise + RGB-Guided Hair-Edge Matte Refinement
// Stores clean denoised RGB in clean_tex.rgb AND refined foreground alpha matte in clean_tex.a!
// ============================================================================
kernel void synthesize_and_denoise(
    texture2d<float, access::sample> prev_tex  [[texture(0)]],
    texture2d<float, access::sample> curr_tex  [[texture(1)]],
    texture2d<float, access::sample> mid_tex   [[texture(2)]],
    texture2d<float, access::sample> flow_tex  [[texture(3)]],
    texture2d<float, access::sample> mask_prev [[texture(4)]],
    texture2d<float, access::sample> mask_curr [[texture(5)]],
    texture2d<float, access::write>  clean_tex [[texture(6)]],
    constant StudioParams& p                   [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.src_w || gid.y >= p.src_h) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 inv_src = 1.0 / float2(p.src_w, p.src_h);
    float2 uv = (float2(gid) + 0.5) * inv_src;

    bool use_vt_mid = (p.frame_gen_active != 0u && p.has_vt_mid != 0u && p.interp_alpha < 0.55);
    bool use_flow_interp = (p.frame_gen_active != 0u && p.has_vt_mid == 0u && p.interp_alpha < 0.995);

    float2 flow_px = (use_flow_interp || p.denoise_strength > 0.01 || p.bg_mode != 0u)
        ? flow_tex.sample(s, uv).rg * 2.0
        : float2(0.0);
    float2 flow_uv = flow_px * inv_src;

    float3 result;
    float alpha_raw = 1.0;

    if (use_vt_mid) {
        // Genuine Apple Silicon VideoToolbox ML interpolated frame (t = 0.5) — zero ghosting!
        result = mid_tex.sample(s, uv).rgb;
        if (p.bg_mode != 0u && p.bg_has_mask != 0u) {
            float m_prev = mask_prev.sample(s, uv - 0.5 * flow_uv).r;
            float m_curr = mask_curr.sample(s, uv + 0.5 * flow_uv).r;
            alpha_raw = 0.5 * (m_prev + m_curr);
        }
    } else if (use_flow_interp) {
        // Automatic fallback: bidirectional motion-compensated optical flow synthesis
        float alpha = clamp(p.interp_alpha, 0.0, 1.0);
        float2 uv_prev = uv - alpha * flow_uv;
        float2 uv_curr = uv + (1.0 - alpha) * flow_uv;

        float3 c_prev = prev_tex.sample(s, uv_prev).rgb;
        float3 c_curr = curr_tex.sample(s, uv_curr).rgb;

        float diff = length(c_prev - c_curr);
        float thresh = 0.14 / max(p.motion_sensitivity, 0.25);
        float occ = smoothstep(thresh, thresh * 2.4, diff);

        float3 blended = mix(c_prev, c_curr, alpha);
        float3 snapped = (alpha < 0.5) ? prev_tex.sample(s, uv).rgb : curr_tex.sample(s, uv).rgb;
        result = mix(blended, snapped, occ * 0.85);

        if (p.bg_mode != 0u && p.bg_has_mask != 0u) {
            float m_prev = mask_prev.sample(s, uv_prev).r;
            float m_curr = mask_curr.sample(s, uv_curr).r;
            float m_blend = mix(m_prev, m_curr, alpha);
            float m_snap = (alpha < 0.5) ? mask_prev.sample(s, uv).r : mask_curr.sample(s, uv).r;
            alpha_raw = mix(m_blend, m_snap, occ * 0.85);
        }
    } else {
        result = curr_tex.sample(s, uv).rgb;
        if (p.denoise_strength > 0.01) {
            float3 prev_aligned = prev_tex.sample(s, uv - flow_uv).rgb;
            float diff = length(result - prev_aligned);
            float t_weight = p.denoise_strength * 0.34 * (1.0 - smoothstep(0.025, 0.095, diff));
            result = mix(result, prev_aligned, t_weight);
        }
        if (p.bg_mode != 0u && p.bg_has_mask != 0u) {
            // Motion-compensated temporal matte stabilization kills hair/shoulder shimmer!
            float m_curr = mask_curr.sample(s, uv).r;
            float m_prev = mask_prev.sample(s, uv - flow_uv).r;
            float m_diff = abs(m_curr - m_prev);
            float stab = 0.32 * (1.0 - smoothstep(0.08, 0.28, m_diff));
            alpha_raw = mix(m_curr, m_prev, stab);
        }
    }

    // Edge-preserving YCbCr chroma-targeted bilateral sensor cleanup
    if (p.denoise_strength > 0.02) {
        float3 center = result;
        float center_y = luma(center);
        float2 center_c = float2(center.b - center_y, center.r - center_y);

        float sigma_y = 0.024 + 0.036 * p.denoise_strength;
        float sigma_c = 0.055 + 0.095 * p.denoise_strength;
        float inv_2sy2 = 1.0 / (2.0 * sigma_y * sigma_y);
        float inv_2sc2 = 1.0 / (2.0 * sigma_c * sigma_c);

        float acc_y = center_y;
        float wy_sum = 1.0;
        float2 acc_c = center_c;
        float wc_sum = 1.0;

        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) continue;
                float2 n_uv = uv + float2(dx, dy) * inv_src;
                float3 nb = use_vt_mid
                    ? mid_tex.sample(s, n_uv).rgb
                    : (use_flow_interp
                        ? mix(prev_tex.sample(s, n_uv - p.interp_alpha * flow_uv).rgb,
                              curr_tex.sample(s, n_uv + (1.0 - p.interp_alpha) * flow_uv).rgb,
                              p.interp_alpha)
                        : curr_tex.sample(s, n_uv).rgb);

                float nb_y = luma(nb);
                float2 nb_c = float2(nb.b - nb_y, nb.r - nb_y);
                float dy_val = nb_y - center_y;
                float2 dc_val = nb_c - center_c;

                float sp_w = (dx == 0 || dy == 0) ? 0.72 : 0.48;
                float wy = sp_w * exp(-(dy_val * dy_val) * inv_2sy2) * (p.denoise_strength * 0.75);
                float wc = sp_w * exp(-(dy_val * dy_val * 0.8 + dot(dc_val, dc_val)) * inv_2sc2) * p.denoise_strength;

                acc_y += nb_y * wy;
                wy_sum += wy;
                acc_c += nb_c * wc;
                wc_sum += wc;
            }
        }

        float clean_y = acc_y / wy_sum;
        float2 clean_c = acc_c / wc_sum;
        float r_out = clean_y + clean_c.y;
        float b_out = clean_y + clean_c.x;
        float g_out = (clean_y - 0.2126 * r_out - 0.0722 * b_out) / 0.7152;
        result = clamp(float3(r_out, g_out, b_out), 0.0, 1.0);
    }

    // Joint RGB-Guided Hair-Edge Matte Refinement (snaps RVM neural matte to crisp hair/collar edges!)
    float alpha_final = alpha_raw;
    if (p.bg_mode != 0u && p.bg_has_mask != 0u && p.bg_edge_refine > 0.02) {
        if (alpha_raw > 0.015 && alpha_raw < 0.985) {
            float3 c_guide = result;
            float sum_a = 0.0;
            float sum_w = 0.0;
            float inv_2sc2 = 1.0 / (2.0 * 0.085 * 0.085);
            for (int dy = -2; dy <= 2; dy++) {
                for (int dx = -2; dx <= 2; dx++) {
                    float2 nuv = uv + float2(dx, dy) * inv_src * 1.5;
                    float3 n_col = use_vt_mid
                        ? mid_tex.sample(s, nuv).rgb
                        : curr_tex.sample(s, nuv).rgb;
                    float n_a = use_vt_mid
                        ? 0.5 * (mask_prev.sample(s, nuv).r + mask_curr.sample(s, nuv).r)
                        : mask_curr.sample(s, nuv).r;
                    float dc2 = dot(n_col - c_guide, n_col - c_guide);
                    float sp = exp(-0.18 * float(dx * dx + dy * dy));
                    float w_g = sp * exp(-dc2 * inv_2sc2);
                    sum_a += n_a * w_g;
                    sum_w += w_g;
                }
            }
            float guided_a = sum_a / max(sum_w, 1e-5);
            alpha_final = mix(alpha_raw, guided_a, clamp(p.bg_edge_refine, 0.0, 1.0));
        }
        float choke = mix(0.02, 0.09, p.bg_edge_refine);
        alpha_final = smoothstep(choke, 1.0 - choke * 0.65, alpha_final);
    }

    clean_tex.write(float4(result, alpha_final), gid);
}

// ============================================================================
// KERNEL 3C: Studio Gimbal PTZ + Mirror + Edge Despill Preparation for MetalFX 4K Scaler
// Runs at source resolution (1080p) before Apple MTLFXSpatialScaler upscales RGB -> 4K!
// ============================================================================
kernel void prepare_gimbal_frame(
    texture2d<float, access::sample> clean_tex  [[texture(0)]],
    texture2d<float, access::write>  gimbal_tex [[texture(1)]],
    constant StudioParams& p                    [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.src_w || gid.y >= p.src_h) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 uv = (float2(gid) + 0.5) / float2(p.src_w, p.src_h);
    if (p.mirror_camera != 0u) {
        uv.x = 1.0 - uv.x;
    }

    float aspect = float(p.src_w) / max(float(p.src_h), 1.0);
    float inv_zoom = 1.0 / max(p.gimbal_zoom, 1.0);
    float dx_n = (uv.x - 0.5) * inv_zoom;
    float dy_n = (uv.y - 0.5) * inv_zoom;
    float rx = (dx_n * aspect * p.gimbal_roll_cos - dy_n * p.gimbal_roll_sin) / aspect;
    float ry =  dx_n * aspect * p.gimbal_roll_sin + dy_n * p.gimbal_roll_cos;
    float2 src_uv = clamp(float2(p.gimbal_cx + rx, p.gimbal_cy + ry), float2(0.0), float2(1.0));

    float4 c4 = clean_tex.sample(s, src_uv);
    float3 rgb = c4.rgb;
    float alpha = clamp(c4.a, 0.0, 1.0);

    // Foreground edge color decontamination (Despill) before 4K MetalFX upscaling
    if (p.bg_mode >= 2u && p.bg_has_mask != 0u && p.bg_edge_refine > 0.05 &&
        alpha > 0.02 && alpha < 0.94) {
        float2 inv_s = 1.0 / float2(p.src_w, p.src_h);
        float a_r = clean_tex.sample(s, src_uv + float2( inv_s.x, 0.0)).a;
        float a_l = clean_tex.sample(s, src_uv + float2(-inv_s.x, 0.0)).a;
        float a_d = clean_tex.sample(s, src_uv + float2(0.0,  inv_s.y)).a;
        float a_u = clean_tex.sample(s, src_uv + float2(0.0, -inv_s.y)).a;
        float2 grad = float2(a_r - a_l, a_d - a_u);
        float g_len = length(grad);
        if (g_len > 0.02) {
            float2 inward = grad / g_len;
            float4 inner = clean_tex.sample(s, src_uv + inward * inv_s * 3.0);
            if (inner.a > alpha + 0.08) {
                float despill = (1.0 - alpha) * p.bg_edge_refine * 0.78;
                rgb = mix(rgb, inner.rgb, clamp(despill, 0.0, 0.82));
            }
        }
    }

    gimbal_tex.write(float4(rgb, alpha), gid);
}

// ============================================================================
// KERNEL 3B: DSLR Optical Circular Bokeh Blur (32-Tap Vogel Spiral + Foreground Occlusion Guard)
// Produces creamy f/1.4 DSLR circular bokeh balls with ZERO foreground shoulder/hair halo bleed!
// ============================================================================
kernel void dslr_bokeh_background(
    texture2d<float, access::sample> clean_tex [[texture(0)]],
    texture2d<float, access::write>  bokeh_tex [[texture(1)]],
    constant StudioParams& p                   [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint bw = bokeh_tex.get_width();
    uint bh = bokeh_tex.get_height();
    if (gid.x >= bw || gid.y >= bh) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 uv = (float2(gid) + 0.5) / float2(bw, bh);

    if (p.bg_mode != 1u || p.bg_has_mask == 0u || p.bg_blur_strength < 0.02) {
        bokeh_tex.write(clean_tex.sample(s, uv), gid);
        return;
    }

    // Golden angle Vogel spiral for true circular optical aperture disc (32 taps)
    constexpr float GOLDEN_ANGLE = 2.39996323;
    float aspect = float(bw) / max(float(bh), 1.0);
    float radius = (0.008 + 0.042 * p.bg_blur_strength);
    float2 r_uv = float2(radius / aspect, radius);

    float3 acc = float3(0.0);
    float w_sum = 0.0;

    for (int i = 0; i < 32; i++) {
        float fi = (float(i) + 0.5) / 32.0;
        float r = sqrt(fi);
        float theta = float(i) * GOLDEN_ANGLE;
        float2 off = float2(cos(theta), sin(theta)) * (r * r_uv);

        float4 samp = clean_tex.sample(s, uv + off);
        // Strictly reject foreground person pixels from bleeding halos into the blurred background!
        float bg_weight = clamp(1.0 - samp.a * 1.15, 0.0, 1.0);
        // Optical specular highlight bloom turns background lamps into glowing DSLR bokeh discs!
        float hi = max(luma(samp.rgb) - 0.68, 0.0);
        float bokeh_boost = 1.0 + hi * hi * 8.5 * p.bg_blur_strength;
        float wt = bg_weight * bokeh_boost;

        acc += samp.rgb * wt;
        w_sum += wt;
    }

    float3 out_bg = (w_sum > 0.005) ? (acc / w_sum) : clean_tex.sample(s, uv).rgb;
    bokeh_tex.write(float4(out_bg, 1.0), gid);
}

// ============================================================================
// KERNEL 4: Cinema 4K Edge-Directed Super-Resolution (12-tap EASU Lanczos)
//           + Foreground Edge Color Decontamination (Despill) + Studio Gimbal PTZ
// Outputs 4K foreground RGB + razor-sharp 4K anti-aliased alpha matte in up_tex.rgba!
// ============================================================================
inline float lanczos2_approx(float d2, float lobe) {
    float w = 0.4 * d2 - 1.0;
    float r = clamp(lobe * d2 - 1.0, -1.0, 0.0);
    return (25.0 / 16.0 * (w * w) - (25.0 / 16.0 - 1.0)) * (r * r);
}

inline void easu_accumulate(
    thread float3& acc_c,
    thread float&  acc_w,
    float2 off,
    float2 dir,
    float2 len,
    float  lobe,
    float  clip,
    float3 sample_c)
{
    float rot_x = off.x * dir.x + off.y * dir.y;
    float rot_y = off.x * (-dir.y) + off.y * dir.x;
    rot_x *= len.x;
    rot_y *= len.y;
    float d2 = min(rot_x * rot_x + rot_y * rot_y, clip);
    float w = lanczos2_approx(d2, lobe);
    acc_c += sample_c * w;
    acc_w += w;
}

kernel void cinema_upscale_easu(
    texture2d<float, access::sample> clean_tex [[texture(0)]],
    texture2d<float, access::write>  up_tex    [[texture(1)]],
    constant StudioParams& p                   [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.out_h) return;

    float2 uv = (float2(gid) + 0.5) / float2(p.out_w, p.out_h);
    if (p.mirror_camera != 0) {
        uv.x = 1.0 - uv.x;
    }

    float aspect = float(p.src_w) / max(float(p.src_h), 1.0);
    float inv_zoom = 1.0 / max(p.gimbal_zoom, 1.0);
    float dx_n = (uv.x - 0.5) * inv_zoom;
    float dy_n = (uv.y - 0.5) * inv_zoom;
    float rx = (dx_n * aspect * p.gimbal_roll_cos - dy_n * p.gimbal_roll_sin) / aspect;
    float ry =  dx_n * aspect * p.gimbal_roll_sin + dy_n * p.gimbal_roll_cos;
    float2 src_uv = clamp(float2(p.gimbal_cx + rx, p.gimbal_cy + ry), float2(0.0), float2(1.0));

    float2 src_pos = src_uv * float2(p.src_w, p.src_h) - 0.5;
    float2 base_f = floor(src_pos);
    float2 f = src_pos - base_f;
    int2 base_i = int2(base_f);

    int max_x = int(p.src_w) - 1;
    int max_y = int(p.src_h) - 1;

    auto fetch4 = [&](int ox, int oy) -> float4 {
        uint2 coord = uint2(clamp(base_i.x + ox, 0, max_x), clamp(base_i.y + oy, 0, max_y));
        return clean_tex.read(coord);
    };

    float4 b4 = fetch4( 0, -1); float4 c4 = fetch4( 1, -1);
    float4 e4 = fetch4(-1,  0); float4 f4 = fetch4( 0,  0); float4 g4 = fetch4( 1,  0); float4 h4 = fetch4( 2,  0);
    float4 i4 = fetch4(-1,  1); float4 j4 = fetch4( 0,  1); float4 k4 = fetch4( 1,  1); float4 l4 = fetch4( 2,  1);
    float4 n4 = fetch4( 0,  2); float4 o4 = fetch4( 1,  2);

    float3 b = b4.rgb, c = c4.rgb;
    float3 e = e4.rgb, ff = f4.rgb, g = g4.rgb, h = h4.rgb;
    float3 i = i4.rgb, j = j4.rgb, k = k4.rgb, l = l4.rgb;
    float3 n = n4.rgb, o = o4.rgb;

    float lb = luma(b), lc = luma(c);
    float le = luma(e), lf = luma(ff), lg = luma(g), lh = luma(h);
    float li = luma(i), lj = luma(j), lk = luma(k), ll = luma(l);
    float ln = luma(n), lo = luma(o);

    float2 dir = float2(0.0);
    float len_acc = 0.0;

    auto accum_dir = [&](float w, float l_u, float l_l, float l_c, float l_r, float l_d) {
        float dx = l_r - l_l;
        float dy = l_d - l_u;
        float d_max_x = max(abs(l_r - l_c), abs(l_c - l_l));
        float d_max_y = max(abs(l_d - l_c), abs(l_c - l_u));
        float len_x = (d_max_x > 1e-5) ? clamp(abs(l_r + l_l - 2.0 * l_c) / d_max_x, 0.0, 1.0) : 0.0;
        float len_y = (d_max_y > 1e-5) ? clamp(abs(l_d + l_u - 2.0 * l_c) / d_max_y, 0.0, 1.0) : 0.0;
        float aniso = (len_x * len_x + len_y * len_y) * 0.5;
        dir += float2(dx, dy) * w;
        len_acc += aniso * w;
    };

    accum_dir((1.0 - f.x) * (1.0 - f.y), lb, le, lf, lg, lj);
    accum_dir(       f.x  * (1.0 - f.y), lc, lf, lg, lh, lk);
    accum_dir((1.0 - f.x) *        f.y , lf, li, lj, lk, ln);
    accum_dir(       f.x  *        f.y , lg, lj, lk, ll, lo);

    float dir_r2 = dot(dir, dir);
    if (dir_r2 < 1e-6) {
        dir = float2(1.0, 0.0);
    } else {
        dir *= rsqrt(dir_r2);
    }

    float len_s = clamp(len_acc, 0.0, 1.0);
    len_s *= len_s;
    float stretch = (dir.x * dir.x + dir.y * dir.y) / max(abs(dir.x), abs(dir.y));
    float2 kernel_len = float2(
        1.0 + (stretch - 1.0) * len_s,
        1.0 - 0.5 * len_s
    );
    float lobe = 0.5 - 0.29 * len_s;
    float clip = 1.0 / lobe;

    float3 min4 = min(min(ff, g), min(j, k));
    float3 max4 = max(max(ff, g), max(j, k));

    float3 acc_c = float3(0.0);
    float acc_w = 0.0;

    easu_accumulate(acc_c, acc_w, float2( 0.0, -1.0) - f, dir, kernel_len, lobe, clip, b);
    easu_accumulate(acc_c, acc_w, float2( 1.0, -1.0) - f, dir, kernel_len, lobe, clip, c);
    easu_accumulate(acc_c, acc_w, float2(-1.0,  0.0) - f, dir, kernel_len, lobe, clip, e);
    easu_accumulate(acc_c, acc_w, float2( 0.0,  0.0) - f, dir, kernel_len, lobe, clip, ff);
    easu_accumulate(acc_c, acc_w, float2( 1.0,  0.0) - f, dir, kernel_len, lobe, clip, g);
    easu_accumulate(acc_c, acc_w, float2( 2.0,  0.0) - f, dir, kernel_len, lobe, clip, h);
    easu_accumulate(acc_c, acc_w, float2(-1.0,  1.0) - f, dir, kernel_len, lobe, clip, i);
    easu_accumulate(acc_c, acc_w, float2( 0.0,  1.0) - f, dir, kernel_len, lobe, clip, j);
    easu_accumulate(acc_c, acc_w, float2( 1.0,  1.0) - f, dir, kernel_len, lobe, clip, k);
    easu_accumulate(acc_c, acc_w, float2( 2.0,  1.0) - f, dir, kernel_len, lobe, clip, l);
    easu_accumulate(acc_c, acc_w, float2( 0.0,  2.0) - f, dir, kernel_len, lobe, clip, n);
    easu_accumulate(acc_c, acc_w, float2( 1.0,  2.0) - f, dir, kernel_len, lobe, clip, o);

    float3 upscaled = clamp(acc_c / max(acc_w, 1e-5), min4, max4);

    // Bilinearly upscaled foreground alpha matte + Foreground Edge Color Decontamination (Despill!)
    float a_top = mix(f4.a, g4.a, f.x);
    float a_bot = mix(j4.a, k4.a, f.x);
    float up_alpha = clamp(mix(a_top, a_bot, f.y), 0.0, 1.0);

    if (p.bg_mode >= 2u && p.bg_has_mask != 0u && p.bg_edge_refine > 0.05 &&
        up_alpha > 0.02 && up_alpha < 0.94) {
        // Compute alpha gradient pointing INWARD toward solid foreground hair/shoulders
        float grad_x = (g4.a - e4.a) + (k4.a - i4.a);
        float grad_y = (j4.a - b4.a) + (k4.a - c4.a);
        float g_len = sqrt(grad_x * grad_x + grad_y * grad_y);
        if (g_len > 0.02) {
            constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
            float2 inward = float2(grad_x, grad_y) / g_len;
            float2 inv_s = 1.0 / float2(p.src_w, p.src_h);
            float4 inner = clean_tex.sample(s, src_uv + inward * inv_s * 3.0);
            if (inner.a > up_alpha + 0.08) {
                float despill = (1.0 - up_alpha) * p.bg_edge_refine * 0.78;
                upscaled = mix(upscaled, inner.rgb, clamp(despill, 0.0, 0.82));
            }
        }
    }

    up_tex.write(float4(upscaled, up_alpha), gid);
}

// ============================================================================
// KERNEL 5: 4K Background Composite (DSLR Bokeh / Removal / Multi-Media Image-GIF-Video)
//           + Light Wrap + Skin-Protected 4K CAS + 32-bit Filmic Color Grading + 3D LUT + Split
// ============================================================================
inline float hash_grain(uint2 p, uint frame_id) {
    uint h = p.x * 374761393u + p.y * 668265263u + frame_id * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h = h ^ (h >> 16);
    return float(h & 0xFFFFu) / 65535.0 - 0.5;
}

inline float3 apply_color_preset(float3 lin, uint preset) {
    if (preset == 1u) {
        float y = luma(lin);
        float3 tint_hi = float3(1.045, 1.01, 0.94);
        float3 tint_lo = float3(0.98, 0.99, 1.02);
        return lin * mix(tint_lo, tint_hi, smoothstep(0.15, 0.75, y));
    } else if (preset == 2u) {
        float y = luma(lin);
        float3 shadows = float3(0.90, 1.01, 1.08);
        float3 highs   = float3(1.06, 1.01, 0.93);
        return lin * mix(shadows, highs, smoothstep(0.10, 0.72, y));
    } else if (preset == 3u) {
        return lin * float3(1.01, 1.02, 1.035) + float3(0.008);
    } else if (preset == 4u) {
        float g = dot(lin, float3(0.28, 0.60, 0.12));
        float s = pow(clamp(g, 0.0, 2.0), 1.12);
        return float3(s * 0.98, s * 0.99, s * 1.02);
    }
    return lin;
}

// Compute aspect-fill "cover" UVs so any portrait/square/ultrawide image, GIF, or video never stretches!
inline float2 cover_uv(float2 out_uv, uint out_w, uint out_h, uint media_w, uint media_h) {
    float out_aspect = float(out_w) / max(float(out_h), 1.0);
    float med_aspect = float(media_w) / max(float(media_h), 1.0);
    float2 uv = out_uv;
    if (med_aspect > out_aspect) {
        float scale = out_aspect / med_aspect;
        uv.x = (uv.x - 0.5) * scale + 0.5;
    } else {
        float scale = med_aspect / out_aspect;
        uv.y = (uv.y - 0.5) * scale + 0.5;
    }
    return clamp(uv, float2(0.0), float2(1.0));
}

inline float3 sample_replacement_media(
    texture2d<float, access::sample> media_tex,
    float2 out_uv,
    constant StudioParams& p)
{
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    // Subtle studio parallax with gimbal pan so background feels physically grounded
    float2 par_uv = out_uv + float2((p.gimbal_cx - 0.5) * 0.15, (p.gimbal_cy - 0.5) * 0.10);
    float2 m_uv = cover_uv(par_uv, p.out_w, p.out_h, p.bg_media_w, p.bg_media_h);

    if (p.bg_blur_strength < 0.02) {
        return media_tex.sample(s, m_uv).rgb;
    }

    // Optional soft DSLR depth-of-field blur on replacement photo/GIF/video!
    constexpr float GOLDEN_ANGLE = 2.39996323;
    float aspect = float(p.bg_media_w) / max(float(p.bg_media_h), 1.0);
    float rad = 0.022 * p.bg_blur_strength;
    float2 r_uv = float2(rad / aspect, rad);
    float3 acc = float3(0.0);
    for (int i = 0; i < 16; i++) {
        float r = sqrt((float(i) + 0.5) / 16.0);
        float theta = float(i) * GOLDEN_ANGLE;
        acc += media_tex.sample(s, m_uv + float2(cos(theta), sin(theta)) * (r * r_uv)).rgb;
    }
    return acc / 16.0;
}

inline float3 render_removal_backdrop(float2 uv, uint style) {
    if (style == 1u) {
        return float3(0.0, 0.0, 0.0); // Pure Black
    } else if (style == 2u) {
        return float3(0.0, 0.694, 0.251); // Broadcast Chroma Key Green (#00B140)
    } else if (style == 3u) {
        // Bright Cyclorama Studio Light
        float2 d = uv - float2(0.5, 0.42);
        float g = clamp(1.0 - dot(d, d) * 0.65, 0.72, 1.0);
        return float3(0.89, 0.90, 0.92) * g;
    }
    // Default (0): Studio Dark Architectural Slate
    float2 d = uv - float2(0.5, 0.42);
    float g = clamp(1.0 - dot(d, d) * 1.15, 0.35, 1.0);
    return float3(0.11, 0.12, 0.16) * g + float3(0.025, 0.028, 0.04);
}

kernel void cinema_cas_and_grade(
    texture2d<float, access::read>   up_tex     [[texture(0)]],
    texture2d<float, access::sample> raw_tex    [[texture(1)]],
    texture3d<float, access::sample> lut_tex    [[texture(2)]],
    texture2d<float, access::sample> bokeh_tex  [[texture(3)]],
    texture2d<float, access::sample> media_tex  [[texture(4)]],
    texture2d<float, access::write>  out_tex    [[texture(5)]],
    texture2d<float, access::sample> gimbal_tex [[texture(6)]],
    constant StudioParams& p                    [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.out_h) return;

    float2 out_uv = (float2(gid) + 0.5) / float2(p.out_w, p.out_h);

    // Split Screen: left half renders pure unprocessed camera (with matching mirror)
    uint split_x = p.out_w / 2;
    if (p.show_before_after != 0) {
        if (abs(int(gid.x) - int(split_x)) <= int(max(1u, p.out_w / 960u))) {
            out_tex.write(float4(0.345, 0.396, 0.949, 1.0), gid);
            return;
        }
        if (gid.x < split_x) {
            constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
            float2 uv = out_uv;
            if (p.mirror_camera != 0) uv.x = 1.0 - uv.x;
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

    constexpr sampler matte_s(filter::linear, address::clamp_to_edge, coord::normalized);
    float3 c = up_tex.read(gid).rgb;
    float fg_alpha = clamp(gimbal_tex.sample(matte_s, out_uv).a, 0.0, 1.0);
    float3 n = up_tex.read(uint2(gid.x, ym)).rgb;
    float3 s_px = up_tex.read(uint2(gid.x, yp)).rgb;
    float3 w_px = up_tex.read(uint2(xm, gid.y)).rgb;
    float3 e_px = up_tex.read(uint2(xp, gid.y)).rgb;

    // 1. Skin-Protected FidelityFX CAS (4K optical lens acutance on foreground person)
    float skin = skin_mask_srgb(c);
    float eff_sharp = p.upscale_sharpness * (1.0 - 0.65 * p.skin_protection * skin);

    if (eff_sharp > 0.005) {
        float3 mn = min(c, min(min(n, s_px), min(w_px, e_px)));
        float3 mx_c = max(c, max(max(n, s_px), max(w_px, e_px)));
        float3 inv_mx = 1.0 / max(mx_c, float3(1e-4));
        float3 amp = sqrt(clamp(min(mn, 1.0 - mx_c) * inv_mx, 0.0, 1.0));
        float peak = -1.0 / mix(8.0, 4.6, clamp(eff_sharp, 0.0, 1.0));
        float3 wt = amp * peak;
        c = clamp((c + (n + s_px + w_px + e_px) * wt) / (1.0 + 4.0 * wt), 0.0, 1.0);
    }

    // 2. Local Midtone Clarity
    if (p.clarity > 0.01) {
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

    // 3. True 4K Background Compositing (DSLR Bokeh / Clean Removal / Native-4K Multi-Media Replace)
    //    Chroma Green (bg_mode==2 && bg_removal_style==2) bypasses grading on the green key so OBS keys cleanly!
    bool is_chroma_green = (p.bg_mode == 2u && p.bg_removal_style == 2u);
    float3 bg_color = c;
    bool composite_bg = (p.bg_mode != 0u && p.bg_has_mask != 0u);

    if (composite_bg) {
        if (p.bg_mode == 1u) {
            // Sample DSLR circular bokeh background using exact gimbal coordinates
            constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
            float2 b_uv = out_uv;
            if (p.mirror_camera != 0) b_uv.x = 1.0 - b_uv.x;
            float aspect = float(p.src_w) / max(float(p.src_h), 1.0);
            float inv_zoom = 1.0 / max(p.gimbal_zoom, 1.0);
            float dx_n = (b_uv.x - 0.5) * inv_zoom;
            float dy_n = (b_uv.y - 0.5) * inv_zoom;
            float rx = (dx_n * aspect * p.gimbal_roll_cos - dy_n * p.gimbal_roll_sin) / aspect;
            float ry =  dx_n * aspect * p.gimbal_roll_sin + dy_n * p.gimbal_roll_cos;
            float2 src_uv = clamp(float2(p.gimbal_cx + rx, p.gimbal_cy + ry), float2(0.0), float2(1.0));
            bg_color = bokeh_tex.sample(s, src_uv).rgb;
        } else if (p.bg_mode == 2u) {
            bg_color = render_removal_backdrop(out_uv, p.bg_removal_style);
        } else if (p.bg_mode == 3u) {
            if (p.bg_has_media != 0u && p.bg_media_w > 0u && p.bg_media_h > 0u) {
                bg_color = sample_replacement_media(media_tex, out_uv, p);
            } else {
                bg_color = render_removal_backdrop(out_uv, 0u);
            }
        }

        // Hollywood Light Wrap: softly wraps replacement background edge light onto silhouette fringe!
        if (!is_chroma_green && p.bg_light_wrap > 0.01 && fg_alpha > 0.02 && fg_alpha < 0.98) {
            float edge_band = 4.0 * fg_alpha * (1.0 - fg_alpha); // peaks at silhouette edge
            float wrap_amt = edge_band * p.bg_light_wrap * 0.35;
            c = clamp(mix(c, max(c, bg_color * 0.95 + c * 0.25), wrap_amt), 0.0, 1.0);
        }

        // Composite before color grade for seamless cinematic unity (except Chroma Green key!)
        if (!is_chroma_green) {
            c = mix(bg_color, c, fg_alpha);
        }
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

    if (p.has_custom_lut != 0 && p.lut_intensity > 0.005) {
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

    // For Chroma Green key mode, composite graded person cleanly onto pure untouched #00B140 green!
    if (composite_bg && is_chroma_green) {
        graded = mix(bg_color, graded, fg_alpha);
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

    if (p.loupe_4k_mode != 0 && p.out_w > p.preview_w && p.out_h > p.preview_h) {
        float cx_n = (p.mirror_camera != 0) ? (1.0 - p.face_cx) : p.face_cx;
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
