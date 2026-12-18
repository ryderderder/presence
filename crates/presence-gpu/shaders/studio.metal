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
    float interp_alpha;       // 0.0..1.0 (0.5 = synthesized 60fps mid-frame, 1.0 = current frame)
    float motion_sensitivity; // 0.5..2.0 occlusion rejection threshold
    float denoise_strength;   // 0.0..1.0 temporal + bilateral CMOS sensor denoise
    uint  frame_gen_active;   // 1 if optical flow & interpolation enabled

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

// Smooth ACES/AgX-inspired filmic highlight rolloff (prevents harsh digital clipping)
inline float3 filmic_highlight_rolloff(float3 x) {
    // Preserves linear response below 0.65, softly compresses >0.65 like 12-bit cinema log
    float3 a = max(x, float3(0.0));
    float3 shoulder = 0.65 + 0.35 * tanh((a - 0.65) / 0.55);
    return select(a, shoulder, a > 0.65);
}

// YCbCr skin-tone probability mask (0.0 = non-skin, 1.0 = human skin)
inline float skin_mask_srgb(float3 rgb) {
    float cb = -0.168736 * rgb.r - 0.331264 * rgb.g + 0.5 * rgb.b + 0.5;
    float cr =  0.5 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b + 0.5;
    // Standard human skin ellipse in normalized YCbCr [0..1]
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

    // 4-tap box prefilter prevents aliasing in optical flow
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
// Estimates pixel displacement (vx, vy) from prev -> curr at current pyramid level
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

    // Seed with 2x upscaled coarser pyramid flow
    float2 flow = float2(0.0);
    if (fp.has_coarse != 0) {
        flow = coarse_flow.sample(s, uv).rg * 2.0;
    }

    // 2 Gauss-Newton iterations of weighted 5x5 Lucas-Kanade refinement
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

                // Symmetrized spatial gradient for stability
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

        // Tikhonov regularization prevents noise blowup in flat walls/skin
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

// Smooth optical flow field with edge-aware bilateral weights (removes blockiness)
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
// KERNEL 3: Bidirectional Motion-Compensated Frame Gen + Temporal/Bilateral Sensor Denoise
// Outputs clean RGBA16F pre-upscale cinema sensor plate at source resolution
// ============================================================================
kernel void synthesize_and_denoise(
    texture2d<float, access::sample> prev_tex  [[texture(0)]],
    texture2d<float, access::sample> curr_tex  [[texture(1)]],
    texture2d<float, access::sample> flow_tex  [[texture(2)]], // half-res flow (in half-res px)
    texture2d<float, access::write>  clean_tex [[texture(3)]],
    constant StudioParams& p                   [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.src_w || gid.y >= p.src_h) return;

    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 inv_src = 1.0 / float2(p.src_w, p.src_h);
    float2 uv = (float2(gid) + 0.5) * inv_src;

    // Flow was computed at half-res, so multiply by 2.0 to get full source pixels
    float2 flow_px = (p.frame_gen_active != 0 || p.denoise_strength > 0.01)
        ? flow_tex.sample(s, uv).rg * 2.0
        : float2(0.0);
    float2 flow_uv = flow_px * inv_src;

    float3 result;
    if (p.frame_gen_active != 0 && p.interp_alpha < 0.995) {
        // True Bidirectional Motion-Compensated Frame Synthesis (30 -> 60 FPS)
        float alpha = clamp(p.interp_alpha, 0.0, 1.0);
        float2 uv_prev = uv - alpha * flow_uv;
        float2 uv_curr = uv + (1.0 - alpha) * flow_uv;

        float3 c_prev = prev_tex.sample(s, uv_prev).rgb;
        float3 c_curr = curr_tex.sample(s, uv_curr).rgb;

        // Occlusion / disocclusion consistency check prevents ghosting on fast waving hands
        float diff = length(c_prev - c_curr);
        float thresh = 0.14 / max(p.motion_sensitivity, 0.25);
        float occ = smoothstep(thresh, thresh * 2.4, diff);

        // Smooth motion blend where consistent; snap cleanly toward closer frame on disocclusion
        float3 blended = mix(c_prev, c_curr, alpha);
        float3 snapped = (alpha < 0.5) ? prev_tex.sample(s, uv).rgb : curr_tex.sample(s, uv).rgb;
        result = mix(blended, snapped, occ * 0.85);
    } else {
        result = curr_tex.sample(s, uv).rgb;
        // Motion-compensated temporal CMOS sensor denoise (cleans low-light grain before 4K upscale!)
        if (p.denoise_strength > 0.01) {
            float3 prev_aligned = prev_tex.sample(s, uv - flow_uv).rgb;
            float diff = length(result - prev_aligned);
            float t_weight = p.denoise_strength * 0.34 * (1.0 - smoothstep(0.025, 0.095, diff));
            result = mix(result, prev_aligned, t_weight);
        }
    }

    // Edge-preserving YCbCr chroma-targeted bilateral sensor cleanup:
    // Eliminates blotchy green/purple webcam shadow chroma noise while keeping luminance edges razor-sharp!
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
                float3 nb = (p.frame_gen_active != 0 && p.interp_alpha < 0.995)
                    ? mix(prev_tex.sample(s, n_uv - p.interp_alpha * flow_uv).rgb,
                          curr_tex.sample(s, n_uv + (1.0 - p.interp_alpha) * flow_uv).rgb,
                          p.interp_alpha)
                    : curr_tex.sample(s, n_uv).rgb;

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
        // Reconstruct RGB from cleaned Y + Cb/Cr
        float r_out = clean_y + clean_c.y;
        float b_out = clean_y + clean_c.x;
        float g_out = (clean_y - 0.2126 * r_out - 0.0722 * b_out) / 0.7152;
        result = clamp(float3(r_out, g_out, b_out), 0.0, 1.0);
    }

    clean_tex.write(float4(result, 1.0), gid);
}

// ============================================================================
// KERNEL 4: Cinema 4K Edge-Directed Super-Resolution (AMD FSR-EASU-inspired 12-tap Lanczos)
// Fused with Studio Gimbal PTZ (Pan, Tilt, Zoom, Auto-Horizon Roll) + Mirror Output
// ============================================================================
inline float lanczos2_approx(float d2, float lobe) {
    // Fast negative-lobe Lanczos-2 approximation (no trig, exact zero crossings)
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
    // Rotate sample offset into local edge-aligned coordinates & stretch along edge tangent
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

    // Apply Studio Gimbal PTZ (Zoom + Pan + Auto-Horizon Roll) directly in continuous 4K coordinates!
    float aspect = float(p.src_w) / max(float(p.src_h), 1.0);
    float inv_zoom = 1.0 / max(p.gimbal_zoom, 1.0);
    float dx_n = (uv.x - 0.5) * inv_zoom;
    float dy_n = (uv.y - 0.5) * inv_zoom;
    float rx = (dx_n * aspect * p.gimbal_roll_cos - dy_n * p.gimbal_roll_sin) / aspect;
    float ry =  dx_n * aspect * p.gimbal_roll_sin + dy_n * p.gimbal_roll_cos;
    float2 src_uv = clamp(float2(p.gimbal_cx + rx, p.gimbal_cy + ry), float2(0.0), float2(1.0));

    // Continuous source pixel coordinate
    float2 src_pos = src_uv * float2(p.src_w, p.src_h) - 0.5;
    float2 base_f = floor(src_pos);
    float2 f = src_pos - base_f; // subpixel offset [0..1)
    int2 base_i = int2(base_f);

    int max_x = int(p.src_w) - 1;
    int max_y = int(p.src_h) - 1;

    auto fetch = [&](int ox, int oy) -> float3 {
        uint2 coord = uint2(clamp(base_i.x + ox, 0, max_x), clamp(base_i.y + oy, 0, max_y));
        return clean_tex.read(coord).rgb;
    };

    // 12-tap EASU cross neighborhood:
    //       b  c
    //    e  f  g  h
    //    i  j  k  l
    //       n  o
    float3 b = fetch( 0, -1); float3 c = fetch( 1, -1);
    float3 e = fetch(-1,  0); float3 ff = fetch( 0,  0); float3 g = fetch( 1,  0); float3 h = fetch( 2,  0);
    float3 i = fetch(-1,  1); float3 j = fetch( 0,  1); float3 k = fetch( 1,  1); float3 l = fetch( 2,  1);
    float3 n = fetch( 0,  2); float3 o = fetch( 1,  2);

    float lb = luma(b), lc = luma(c);
    float le = luma(e), lf = luma(ff), lg = luma(g), lh = luma(h);
    float li = luma(i), lj = luma(j), lk = luma(k), ll = luma(l);
    float ln = luma(n), lo = luma(o);

    // Estimate edge direction & anisotropy across the 4 bilinearly-weighted corners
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

    // Anti-ringing neighborhood bounds (strictly eliminates white/black edge halos!)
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
    up_tex.write(float4(upscaled, 1.0), gid);
}

// ============================================================================
// KERNEL 5: Skin-Protected 4K CAS Acutance + 32-bit Linear Filmic Color Grading + 3D LUT + Split
// ============================================================================
inline float hash_grain(uint2 p, uint frame_id) {
    uint h = p.x * 374761393u + p.y * 668265263u + frame_id * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h = h ^ (h >> 16);
    return float(h & 0xFFFFu) / 65535.0 - 0.5;
}

inline float3 apply_color_preset(float3 lin, uint preset) {
    if (preset == 1u) {
        // Studio Warm: subtle golden key-light lift + rich shadow warmth
        float y = luma(lin);
        float3 tint_hi = float3(1.045, 1.01, 0.94);
        float3 tint_lo = float3(0.98, 0.99, 1.02);
        return lin * mix(tint_lo, tint_hi, smoothstep(0.15, 0.75, y));
    } else if (preset == 2u) {
        // Cinema Teal: classic film teal shadows + warm natural skin highlights
        float y = luma(lin);
        float3 shadows = float3(0.90, 1.01, 1.08);
        float3 highs   = float3(1.06, 1.01, 0.93);
        return lin * mix(shadows, highs, smoothstep(0.10, 0.72, y));
    } else if (preset == 3u) {
        // Crisp Clean: bright Apple-keynote airy balance
        return lin * float3(1.01, 1.02, 1.035) + float3(0.008);
    } else if (preset == 4u) {
        // Moody Noir: rich editorial monochrome with silver-halide contrast
        float g = dot(lin, float3(0.28, 0.60, 0.12));
        float s = pow(clamp(g, 0.0, 2.0), 1.12);
        return float3(s * 0.98, s * 0.99, s * 1.02);
    }
    return lin;
}

kernel void cinema_cas_and_grade(
    texture2d<float, access::read>   up_tex   [[texture(0)]],
    texture2d<float, access::sample> raw_tex  [[texture(1)]],
    texture3d<float, access::sample> lut_tex  [[texture(2)]],
    texture2d<float, access::write>  out_tex  [[texture(3)]],
    constant StudioParams& p                  [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.out_h) return;

    // Split Screen: left half renders pure unprocessed camera (with matching mirror)
    uint split_x = p.out_w / 2;
    if (p.show_before_after != 0) {
        if (abs(int(gid.x) - int(split_x)) <= int(max(1u, p.out_w / 960u))) {
            out_tex.write(float4(0.345, 0.396, 0.949, 1.0), gid); // Discord Indigo divider
            return;
        }
        if (gid.x < split_x) {
            constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
            float2 uv = (float2(gid) + 0.5) / float2(p.out_w, p.out_h);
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

    float3 c = up_tex.read(gid).rgb;
    float3 n = up_tex.read(uint2(gid.x, ym)).rgb;
    float3 s_px = up_tex.read(uint2(gid.x, yp)).rgb;
    float3 w_px = up_tex.read(uint2(xm, gid.y)).rgb;
    float3 e_px = up_tex.read(uint2(xp, gid.y)).rgb;

    // 1. Skin-Protected FidelityFX CAS (4K optical lens acutance without harsh skin crunch!)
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

    // 2. Local Midtone Clarity (broad 3px studio lens micro-contrast)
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
        float midtone_w = 4.0 * y_m * (1.0 - y_m); // peaks cleanly in midtones
        float clarity_amt = p.clarity * 0.42 * midtone_w * (1.0 - 0.55 * skin);
        c = clamp(c + (c - blur) * clarity_amt, 0.0, 1.0);
    }

    // 3. 32-Bit Linear Filmic Color Grading Pipeline
    float3 lin = srgb_to_linear(c);

    // Exposure (EV in linear light)
    lin *= exp2(p.exposure_ev);

    // White Balance: Temperature (3200K-6500K cool/warm) & Tint (green/magenta)
    float3 wb = float3(
        1.0 + p.temperature * 0.25 + p.tint * 0.08,
        1.0 - p.tint * 0.14,
        1.0 - p.temperature * 0.25 + p.tint * 0.08
    );
    lin *= max(wb, float3(0.5));

    // Shadows & Highlights recovery
    float y_lin = luma(lin);
    if (abs(p.shadows) > 0.005) {
        float sh_mask = pow(1.0 - clamp(y_lin, 0.0, 1.0), 2.4);
        lin *= (1.0 + p.shadows * 0.85 * sh_mask);
    }
    if (abs(p.highlights) > 0.005) {
        float hi_mask = smoothstep(0.35, 1.0, y_lin);
        lin *= (1.0 + p.highlights * 0.55 * hi_mask);
    }

    // Curated Studio Look Preset
    lin = apply_color_preset(lin, p.color_preset);

    // Filmic Highlight Rolloff (12-bit cinema log shoulder)
    lin = filmic_highlight_rolloff(lin);

    // Back to sRGB perceptual space for S-curve contrast, vibrance, LUT, vignette
    float3 graded = linear_to_srgb(lin);

    // Filmic S-Curve Contrast (anchored at 18% middle gray ~ 0.46 sRGB)
    if (abs(p.contrast) > 0.005) {
        float pivot = 0.46;
        float slope = 1.0 + p.contrast * 0.65;
        graded = clamp((graded - pivot) * slope + pivot, 0.0, 1.0);
    }

    // Skin-Safe Vibrance + Saturation
    float y_g = luma(graded);
    float max_c = max(graded.r, max(graded.g, graded.b));
    float min_c = min(graded.r, min(graded.g, graded.b));
    float sat_local = (max_c > 1e-4) ? (max_c - min_c) / max_c : 0.0;
    float vib_boost = p.vibrance * (1.0 - sat_local) * (1.0 - 0.55 * skin);
    float total_sat = max(0.0, 1.0 + p.saturation * 0.8 + vib_boost * 0.7);
    graded = clamp(mix(float3(y_g), graded, total_sat), 0.0, 1.0);

    // Optional Custom .cube 3D LUT (trilinear hardware interpolation!)
    if (p.has_custom_lut != 0 && p.lut_intensity > 0.005) {
        constexpr sampler lut_s(filter::linear, address::clamp_to_edge, coord::normalized);
        float3 lut_c = lut_tex.sample(lut_s, graded).rgb;
        graded = mix(graded, lut_c, clamp(p.lut_intensity, 0.0, 1.0));
    }

    // Subtle 35mm Full-Frame Optical Vignette
    if (p.lens_vignette > 0.005) {
        float2 nuv = (float2(gid) + 0.5) / float2(p.out_w, p.out_h) - 0.5;
        float r2 = dot(nuv, nuv);
        float vig = 1.0 - smoothstep(0.18, 0.68, r2) * (p.lens_vignette * 0.42);
        graded *= vig;
    }

    // Whisper-fine 4K Optical Micro-Texture (eliminates flat webcam compression banding)
    if (p.micro_grain > 0.005) {
        float g_n = hash_grain(gid, p.frame_counter);
        float mid_w = 1.0 - abs(2.0 * y_g - 1.0);
        graded = clamp(graded + g_n * (p.micro_grain * 0.028 * (0.4 + 0.6 * mid_w)), 0.0, 1.0);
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
        // 1:1 Native 4K Pixel-Peep Crop centered on face (or frame center)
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

    // 4-tap supersampled box filter from 4K -> Retina preview (ultra-crisp anti-aliased preview!)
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
