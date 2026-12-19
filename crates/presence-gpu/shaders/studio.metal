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

    // 478-pt Normalized Face Geometry (0..1 source frame coordinates)
    uint  face_valid;
    float face_rx;
    float face_ry;
    float nose_x;
    float nose_y;
    float chin_x;
    float chin_y;
    float mouth_l_x;
    float mouth_l_y;
    float mouth_r_x;
    float mouth_r_y;
    float mouth_open;
    float iris_r_x;
    float iris_r_y;
    float iris_r_rad;
    float iris_l_x;
    float iris_l_y;
    float iris_l_rad;
    float eye_r_open;
    float eye_l_open;
    float gaze_x;
    float gaze_y;
    float brow_lift;
    float head_yaw;
    float head_pitch;
    float head_roll;

    // 3D Studio AI Relighting
    uint  relight_enabled;
    float relight_key_intensity;
    float relight_key_azimuth;
    float relight_key_warmth;
    float relight_rim_intensity;
    float relight_catchlights;
    float relight_fill_shadows;

    // Grooming, Expression Assist & Reference-Photo Look Transfer
    uint  grooming_enabled;
    float skin_smooth;
    float jaw_sculpt;
    float clean_shaven;
    float smile_assist;
    float teeth_eye_brighten;
    uint  ref_look_active;
    float ref_look_strength;
    float ref_skin_r;
    float ref_skin_g;
    float ref_skin_b;
    float ref_target_luma;
    float ref_key_azimuth;
    float ref_warmth_bias;
    float ref_sat_scale;

    // BiSeNet 19-Class Hair Color, Virtual Wardrobe & 3D Tracked Creative Filters
    uint  has_face_parsing;
    uint  hair_style;
    float hair_intensity;
    uint  wardrobe_style;
    float wardrobe_intensity;
    uint  creative_filter;

    // Live 60 FPS VTuber 3D Avatar, Dual-Cam PiP & Retina Lower-Third Overlay
    uint  avatar_mode;
    uint  has_custom_vrm;
    uint  pip_enabled;
    uint  pip_has_frame;
    uint  pip_corner;
    float pip_scale;
    uint  pip_w;
    uint  pip_h;
    uint  lower_third_enabled;
    uint  has_lower_third;

    // Depth Anything V2 CoreML ANE 3D Monocular Depth (1.0 = closest near lens, 0.0 = farthest wall)
    uint  has_depth;
    float depth_focus;

    // Cinema Optics (Black Pro-Mist Halation Bloom, Gaffer Subject Separation) & Neural 2x Portrait SR
    float cinema_bloom;
    float subject_separation;
    uint  neural_sr_enabled;
    uint  neural_sr_active;
    float neural_sr_x0;
    float neural_sr_y0;
    float neural_sr_x1;
    float neural_sr_y1;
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
            // Color-consistent temporal mask selection: prevents 50% double-vision ghost halos on
            // fast-moving hands and head at 60 FPS by matching mid_tex pixels to prev vs curr!
            float3 c_prev = prev_tex.sample(s, uv).rgb;
            float3 c_curr = curr_tex.sample(s, uv).rgb;
            float m_prev = mask_prev.sample(s, uv).r;
            float m_curr = mask_curr.sample(s, uv).r;
            float d_prev = length(result - c_prev);
            float d_curr = length(result - c_curr);
            float w_curr = smoothstep(-0.04, 0.04, d_prev - d_curr);
            alpha_raw = mix(m_prev, m_curr, w_curr);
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

    // Multi-Scale Edge-Preserving YCbCr Webcam Sensor Denoise & Compression-Block Cleanup
    // Aggressively crushes cheap webcam CMOS chroma blotches and shadow speckle BEFORE upscaling,
    // while keeping eyes, hair strands, glasses frames, and fabric edges crisp!
    if (p.denoise_strength > 0.02) {
        float3 center = result;
        float center_y = luma(center);
        float2 center_c = float2(center.b - center_y, center.r - center_y);

        // Adaptive noise floor: shadows on cheap webcams carry 2x more visible CMOS grain than highlights
        float shadow_boost = 1.0 + 0.85 * (1.0 - smoothstep(0.06, 0.50, center_y));
        float sigma_y = (0.028 + 0.048 * p.denoise_strength) * shadow_boost;
        float sigma_c = (0.085 + 0.145 * p.denoise_strength) * shadow_boost;
        float inv_2sy2 = 1.0 / (2.0 * sigma_y * sigma_y);
        float inv_2sc2 = 1.0 / (2.0 * sigma_c * sigma_c);

        float acc_y = center_y;
        float wy_sum = 1.0;
        float2 acc_c = center_c;
        float wc_sum = 1.0;

        // Pass A: Dense 3x3 fine-grain bilateral cleanup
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

                float sp_w = (dx == 0 || dy == 0) ? 0.82 : 0.56;
                float wy = sp_w * exp(-(dy_val * dy_val) * inv_2sy2) * (0.28 + 0.92 * p.denoise_strength);
                float wc = sp_w * exp(-(dy_val * dy_val * 0.55 + dot(dc_val, dc_val)) * inv_2sc2) * (0.45 + 1.15 * p.denoise_strength);

                acc_y += nb_y * wy;
                wy_sum += wy;
                acc_c += nb_c * wc;
                wc_sum += wc;
            }
        }

        // Pass B: Wide 8-tap ring (r=2.5px) dissolves webcam H.264/MJPEG macro-blotches & shadow mottling!
        const float2 ring[8] = {
            float2(-2.5,  0.0), float2( 2.5,  0.0), float2( 0.0, -2.5), float2( 0.0,  2.5),
            float2(-1.8, -1.8), float2( 1.8, -1.8), float2(-1.8,  1.8), float2( 1.8,  1.8)
        };
        float wide_s = smoothstep(0.15, 0.85, p.denoise_strength);
        if (wide_s > 0.01) {
            for (int k = 0; k < 8; k++) {
                float2 n_uv = uv + ring[k] * inv_src;
                float3 nb = use_vt_mid ? mid_tex.sample(s, n_uv).rgb : curr_tex.sample(s, n_uv).rgb;
                float nb_y = luma(nb);
                float2 nb_c = float2(nb.b - nb_y, nb.r - nb_y);
                float dy_val = nb_y - center_y;
                float2 dc_val = nb_c - center_c;

                float wy = 0.52 * wide_s * exp(-(dy_val * dy_val) * (inv_2sy2 * 1.15));
                float wc = 0.88 * wide_s * exp(-(dy_val * dy_val * 0.45 + dot(dc_val, dc_val)) * (inv_2sc2 * 0.85));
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

    // True He et al. (2013) Linear-Model Fast Guided Filter (alpha = a * I + b) at FULL 1080p!
    // Spans 13x13 full-res pixels (~3.5x3.5 mask texels) to snap curly hair strands, glasses rims,
    // and moving fingers to exact sub-pixel 1080p edges WITHOUT choking soft hair alpha!
    float alpha_final = alpha_raw;
    if (p.bg_mode != 0u && p.bg_has_mask != 0u && p.bg_edge_refine > 0.02) {
        if (alpha_raw > 0.008 && alpha_raw < 0.992) {
            float mean_I = 0.0;
            float mean_p = 0.0;
            float mean_Ip = 0.0;
            float mean_II = 0.0;
            float w_tot = 0.0;
            for (int dy = -2; dy <= 2; dy++) {
                for (int dx = -2; dx <= 2; dx++) {
                    float2 nuv = uv + float2(dx, dy) * inv_src * 3.0;
                    float3 n_col = use_vt_mid
                        ? mid_tex.sample(s, nuv).rgb
                        : curr_tex.sample(s, nuv).rgb;
                    float I_n = luma(n_col);
                    float p_n = mask_curr.sample(s, nuv).r;
                    if (use_vt_mid) {
                        float3 np_col = prev_tex.sample(s, nuv).rgb;
                        float3 nc_col = curr_tex.sample(s, nuv).rgb;
                        float mp_n = mask_prev.sample(s, nuv).r;
                        float wc_n = smoothstep(-0.04, 0.04, length(n_col - np_col) - length(n_col - nc_col));
                        p_n = mix(mp_n, p_n, wc_n);
                    }
                    float wt = exp(-0.14 * float(dx * dx + dy * dy));
                    mean_I  += I_n * wt;
                    mean_p  += p_n * wt;
                    mean_Ip += (I_n * p_n) * wt;
                    mean_II += (I_n * I_n) * wt;
                    w_tot   += wt;
                }
            }
            float inv_w = 1.0 / max(w_tot, 1e-5);
            mean_I  *= inv_w;
            mean_p  *= inv_w;
            mean_Ip *= inv_w;
            mean_II *= inv_w;

            float var_I = max(mean_II - mean_I * mean_I, 0.0);
            float cov_Ip = mean_Ip - mean_I * mean_p;
            float eps = 0.0018;
            float a_lin = cov_Ip / (var_I + eps);
            float b_lin = mean_p - a_lin * mean_I;
            float guided_a = clamp(a_lin * luma(result) + b_lin, 0.0, 1.0);
            alpha_final = mix(alpha_raw, guided_a, clamp(p.bg_edge_refine * 0.88, 0.0, 0.90));
        }
        // Only suppress tiny <2% residual background noise floor — preserve 100% of soft wispy hair!
        alpha_final = smoothstep(0.015, 0.985, alpha_final);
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

    // True Closed-Form Optical Background Color Unmixing + Multi-Step Inward Foreground Estimation!
    // Mathematically removes bright sunlit window / white room wall color from curly hair strands
    // BEFORE 4K MetalFX upscaling so hair has ZERO bright/grey halo over dark replacement studios!
    if (p.bg_mode >= 2u && p.bg_has_mask != 0u && p.bg_edge_refine > 0.05 &&
        alpha > 0.015 && alpha < 0.96) {
        float2 inv_s = 1.0 / float2(p.src_w, p.src_h);
        float a_r = clean_tex.sample(s, src_uv + float2( inv_s.x * 2.0, 0.0)).a;
        float a_l = clean_tex.sample(s, src_uv + float2(-inv_s.x * 2.0, 0.0)).a;
        float a_d = clean_tex.sample(s, src_uv + float2(0.0,  inv_s.y * 2.0)).a;
        float a_u = clean_tex.sample(s, src_uv + float2(0.0, -inv_s.y * 2.0)).a;
        float2 grad = float2(a_r - a_l, a_d - a_u);
        float g_len = length(grad);
        if (g_len > 0.015) {
            float2 inward = grad / g_len;
            // Search inward for pure solid foreground color (hair/shoulder)
            float3 f_in = rgb;
            bool found_fg = false;
            for (int st = 1; st <= 4; st++) {
                float4 s_in = clean_tex.sample(s, src_uv + inward * inv_s * (float(st) * 3.5));
                if (s_in.a > 0.90) {
                    f_in = s_in.rgb;
                    found_fg = true;
                    break;
                }
            }
            // Search outward for pure room background color (window/wall)
            float3 b_out = rgb;
            bool found_bg = false;
            for (int st = 1; st <= 4; st++) {
                float4 s_out = clean_tex.sample(s, src_uv - inward * inv_s * (float(st) * 3.5));
                if (s_out.a < 0.08) {
                    b_out = s_out.rgb;
                    found_bg = true;
                    break;
                }
            }
            if (found_bg && found_fg) {
                // Closed-form compositing inversion: F = (C - (1 - a) * B) / a
                float3 f_unmix = clamp((rgb - (1.0 - alpha) * b_out) / max(alpha, 0.30), 0.0, 1.0);
                // Smoothly anchor very wispy (<0.45) strands to clean inward hair color so noise never amplifies
                float3 f_clean = mix(f_unmix, f_in, smoothstep(0.65, 0.12, alpha));
                float despill_w = (1.0 - alpha) * clamp(p.bg_edge_refine, 0.0, 1.0);
                rgb = mix(rgb, f_clean, clamp(despill_w * 0.95, 0.0, 0.95));
            } else if (found_fg) {
                float despill_w = (1.0 - alpha) * clamp(p.bg_edge_refine, 0.0, 1.0) * 0.85;
                rgb = mix(rgb, f_in, clamp(despill_w, 0.0, 0.88));
            }
        }
    }

    gimbal_tex.write(float4(rgb, alpha), gid);
}

// ============================================================================
// KERNEL 3B: True Physical 3D Z-Depth DSLR Optical Circular Bokeh Blur (48-Tap IGN Vogel Spiral)
// Driven by CoreML Depth Anything V2 (ANE): Circle-of-Confusion scales physically with |z - z_focus|
// so nearby desks/chairs blur progressively while distant walls melt into f/1.2 optical bokeh!
// ============================================================================
kernel void dslr_bokeh_background(
    texture2d<float, access::sample> clean_tex [[texture(0)]],
    texture2d<float, access::write>  bokeh_tex [[texture(1)]],
    texture2d<float, access::sample> depth_tex [[texture(2)]],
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

    // Golden-angle Vogel spiral with per-pixel Interleaved Gradient Noise (IGN) phase rotation (48 taps)
    constexpr float GOLDEN_ANGLE = 2.39996323;
    float aspect = float(bw) / max(float(bh), 1.0);
    float max_radius = (0.008 + 0.044 * p.bg_blur_strength);

    // Physical thin-lens Circle-of-Confusion from Depth Anything V2!
    float z_here = 0.0;
    float coc = 1.0;
    if (p.has_depth != 0u) {
        z_here = depth_tex.sample(s, uv).r;
        float z_focus = (p.depth_focus > 0.05)
            ? p.depth_focus
            : depth_tex.sample(s, clamp(float2(p.face_cx, p.face_cy), float2(0.05), float2(0.95))).r;
        // Objects behind the focal plane defocus proportionally to optical depth delta;
        // near foreground objects slightly closer than face get gentle cinematic foreground defocus.
        float dz_behind = max(z_focus - z_here, 0.0);
        float dz_front  = max(z_here - z_focus - 0.06, 0.0) * 0.50;
        float dz = max(dz_behind, dz_front);
        // Smooth optical falloff: near chair/desk (dz ~ 0.08..0.18) blurs softly, far wall (dz > 0.35) melts into full f/1.2 bokeh!
        coc = clamp(0.14 + 0.86 * smoothstep(0.015, 0.42, dz), 0.14, 1.0);
    }

    float radius = max_radius * coc;
    float2 r_uv = float2(radius / aspect, radius);
    float ign = fract(52.9829189 * fract(dot(float2(gid), float2(0.06711056, 0.00583715))));
    float rot_phase = ign * 6.2831853;

    float3 acc = float3(0.0);
    float w_sum = 0.0;

    for (int i = 0; i < 48; i++) {
        float fi = (float(i) + 0.5) / 48.0;
        float r = sqrt(fi);
        float theta = float(i) * GOLDEN_ANGLE + rot_phase;
        float2 off = float2(cos(theta), sin(theta)) * (r * r_uv);
        float2 suv = uv + off;

        float4 samp = clean_tex.sample(s, suv);
        // Strictly reject foreground person pixels from bleeding halos into the blurred background!
        float bg_weight = clamp(1.0 - samp.a * 1.18, 0.0, 1.0);
        // Physical Z-occlusion guard: prevent sharp near-plane chair/desk edges from smearing onto blurred far walls!
        float depth_guard = 1.0;
        if (p.has_depth != 0u) {
            float z_s = depth_tex.sample(s, suv).r;
            depth_guard = 1.0 - smoothstep(0.05, 0.18, z_s - z_here) * 0.72;
        }
        // Gentle optical disc rolloff + specular highlight bokeh bloom (circular bokeh balls!)
        float disc_w = 1.0 - 0.14 * r * r;
        float hi = max(luma(samp.rgb) - 0.66, 0.0);
        float bokeh_boost = 1.0 + hi * hi * 8.5 * p.bg_blur_strength * coc;
        float wt = bg_weight * depth_guard * disc_w * bokeh_boost;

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
        // Studio Warm
        float y = luma(lin);
        float3 tint_hi = float3(1.055, 1.012, 0.925);
        float3 tint_lo = float3(0.96, 0.985, 1.025);
        return lin * mix(tint_lo, tint_hi, smoothstep(0.12, 0.72, y));
    } else if (preset == 2u) {
        // Cinema Teal & Gold
        float y = luma(lin);
        float3 shadows = float3(0.86, 1.00, 1.12);
        float3 highs   = float3(1.08, 1.015, 0.90);
        return lin * mix(shadows, highs, smoothstep(0.08, 0.68, y));
    } else if (preset == 3u) {
        // Crisp Clean
        return lin * float3(1.01, 1.02, 1.035) + float3(0.006);
    } else if (preset == 4u) {
        // Moody Noir
        float g = dot(lin, float3(0.28, 0.60, 0.12));
        float s = pow(clamp(g, 0.0, 2.0), 1.16);
        return float3(s * 0.97, s * 0.99, s * 1.03);
    } else if (preset == 5u) {
        // RED IPP2 / Netflix Cinema (Log3G10-inspired soft shoulder + velvety obsidian toe
        // + refined slate-blue shadow depth + warm golden skin/key highlights!)
        float y = max(luma(lin), 0.0);
        // 1. Subtle theatrical shadow toe compression (eliminates flat milky webcam blacks!)
        float toe = smoothstep(0.0, 0.24, y);
        float black_pull = mix(0.72, 1.0, toe);
        float3 c = lin * black_pull;
        // 2. Refined cinema split-tone (subtle cool slate-teal shadows, creamy warm highlights)
        float3 sh_tint = float3(0.89, 0.97, 1.11);
        float3 mid_tint = float3(1.02, 1.00, 0.98);
        float3 hi_tint = float3(1.065, 1.018, 0.925);
        float3 zone = mix(sh_tint, mid_tint, smoothstep(0.02, 0.30, y));
        zone = mix(zone, hi_tint, smoothstep(0.32, 0.85, y));
        c *= zone;
        // 3. Soft RED IPP2 highlight desaturation roll-off (prevents clipped digital yellow/white blobs)
        float y2 = luma(c);
        float hi_desat = smoothstep(0.62, 1.25, y2) * 0.30;
        c = mix(c, float3(y2), hi_desat);
        // 4. Gentle ACES-like theatrical highlight compression
        c = (c * (1.0 + c * 0.24)) / (1.0 + c * 0.50);
        // 5. Remove slight webcam green cast in neutral midtones
        c.g *= 0.982;
        return max(c, float3(0.0));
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
// (Final composite & preview kernels follow in studio_effects.metal)
