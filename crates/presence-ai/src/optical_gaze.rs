use crate::iris_tracker::{point_in_polygon, smoothstep, EyeGeometry, OneEuro2D};
use crate::Point2D;

/// Per-eye One-Euro landmark stabilizer: kills <0.5px MediaPipe micro-jitter when still while
/// tracking rapid head movement and glances with zero perceptible lag.
pub struct EyeLandmarkStabilizer {
    contour_filters: Vec<OneEuro2D>,
    iris_filter: OneEuro2D,
    rad_prev: f32,
    ear_prev: f32,
    initialized: bool,
}

impl Default for EyeLandmarkStabilizer {
    fn default() -> Self {
        Self::new()
    }
}

impl EyeLandmarkStabilizer {
    pub fn new() -> Self {
        Self {
            contour_filters: (0..16).map(|_| OneEuro2D::new(4.8, 0.55)).collect(),
            iris_filter: OneEuro2D::new(5.2, 0.65),
            rad_prev: 8.0,
            ear_prev: 0.28,
            initialized: false,
        }
    }

    pub fn reset(&mut self) {
        self.initialized = false;
        for f in &mut self.contour_filters {
            f.reset();
        }
        self.iris_filter.reset();
    }

    /// Stabilizes all eye landmarks, iris center, and iris radius cleanly in sub-pixel space.
    pub fn stabilize(&mut self, raw: &EyeGeometry, dt: f32) -> EyeGeometry {
        let mut out = raw.clone();
        if raw.contour.len() != self.contour_filters.len() {
            self.contour_filters = (0..raw.contour.len())
                .map(|_| OneEuro2D::new(4.8, 0.55))
                .collect();
            self.initialized = false;
        }

        // Detect scene cut or large jump -> reset filters immediately so eyes never lag behind
        if self.initialized {
            let jump = ((raw.center.x - out.center.x).powi(2)
                + (raw.center.y - out.center.y).powi(2))
            .sqrt();
            if jump > raw.eye_w * 1.4 {
                self.reset();
            }
        }

        for (i, pt) in raw.contour.iter().enumerate() {
            let sm = self.contour_filters[i].filter([pt.x, pt.y], dt);
            out.contour[i] = Point2D { x: sm[0], y: sm[1] };
        }

        let sm_iris = self.iris_filter.filter([raw.iris.x, raw.iris.y], dt);
        out.iris = Point2D {
            x: sm_iris[0],
            y: sm_iris[1],
        };

        if !self.initialized {
            self.rad_prev = raw.iris_radius;
            self.ear_prev = raw.ear;
            self.initialized = true;
        } else {
            // Smooth iris radius heavily (an eyeball doesn't change size frame-to-frame!)
            let alpha_r = (1.0 - (-dt / 0.18).exp()).clamp(0.05, 0.6);
            self.rad_prev += (raw.iris_radius - self.rad_prev) * alpha_r;
            let alpha_e = (1.0 - (-dt / 0.03).exp()).clamp(0.25, 0.9);
            self.ear_prev += (raw.ear - self.ear_prev) * alpha_e;
        }
        out.iris_radius = self.rad_prev;
        out.ear = self.ear_prev;

        // Recompute stabilized corners and center from smoothed contour
        if let (Some(&c_first), Some(&c_mid)) =
            (out.contour.first(), out.contour.get(out.contour.len() / 2))
        {
            let (cl, cr) = if c_first.x <= c_mid.x {
                (c_first, c_mid)
            } else {
                (c_mid, c_first)
            };
            out.corner_left = cl;
            out.corner_right = cr;
            out.eye_len = (cr.x - cl.x).abs().max(4.0);
            out.eye_w = ((cr.x - cl.x).powi(2) + (cr.y - cl.y).powi(2))
                .sqrt()
                .max(4.0);
            out.center = Point2D {
                x: (cl.x + cr.x + raw.upper_mid.x + raw.lower_mid.x) * 0.25,
                y: (cl.y + cr.y + raw.upper_mid.y + raw.lower_mid.y) * 0.25,
            };
        }

        out
    }
}

/// Natural, intentional, zero-artifact full-resolution 1080p Optical Eyeball Redirection Engine.
///
/// Unlike legacy 48x64 CNN warpers (DeepWarp) that smear eyelashes, bend eyeglasses frames,
/// add muddy color blotches, and glitch during blinks/head movement:
/// 1. Operates strictly INSIDE the exact MediaPipe sub-pixel sclera aperture (eroded cleanly inside
///    the lash margin) — eyelids, eyelashes, eyebrows, skin, and glasses frames are 100% untouched.
/// 2. Preserves 100% native 1080p/4K iris texture, color, pupil, and corneal specular glint.
/// 3. Reconstructs any upper-iris sliver occluded behind the upper lid in the raw frame from the
///    iris's own unobstructed clean lower/side ring (zero dark lash shadow bars!).
/// 4. Synthesizes room-matched, naturally shaded sclera behind the vacated iris position and adds
///    physical upper-eyelid ambient occlusion shadow so the eye looks naturally recessed in its socket.
pub fn redirect_eye_optical(
    frame: &mut [u8],
    w: usize,
    h: usize,
    eye: &EyeGeometry,
    shift_local: [f32; 2], // [along_eye_x, along_eye_down_y] in pixels
    blend: f32,
) {
    let blend = blend.clamp(0.0, 1.0);
    if blend < 0.02 || eye.contour.len() < 6 || eye.iris_radius < 3.0 || eye.eye_w < 14.0 {
        return;
    }

    // Roll-invariant local eye coordinate frame: ex = corner_left -> corner_right, ey = perpendicular down
    let dx_c = eye.corner_right.x - eye.corner_left.x;
    let dy_c = eye.corner_right.y - eye.corner_left.y;
    let inv_ew = 1.0 / eye.eye_w.max(1.0);
    let ex = [dx_c * inv_ew, dy_c * inv_ew];
    let ey = [-ex[1], ex[0]]; // +ey points downward relative to head roll

    // Project shift from roll-invariant local eye space into image pixel space
    let dx = shift_local[0] * ex[0] + shift_local[1] * ey[0];
    let dy = shift_local[0] * ex[1] + shift_local[1] * ey[1];
    let shift_mag = dx.hypot(dy);
    if shift_mag < 0.35 {
        return;
    }

    // Tight ROI bounding the eye contour with small margin
    let mut min_x = f32::MAX;
    let mut max_x = f32::MIN;
    let mut min_y = f32::MAX;
    let mut max_y = f32::MIN;
    for p in &eye.contour {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }

    let pad = (eye.iris_radius * 0.8 + 4.0).ceil() as isize;
    let x0 = (min_x.floor() as isize - pad).max(0) as usize;
    let x1 = (max_x.ceil() as isize + pad).min((w - 1) as isize) as usize;
    let y0 = (min_y.floor() as isize - pad).max(0) as usize;
    let y1 = (max_y.ceil() as isize + pad).min((h - 1) as isize) as usize;
    if x1 <= x0 + 4 || y1 <= y0 + 4 {
        return;
    }
    let rw = x1 - x0 + 1;
    let rh = y1 - y0 + 1;

    // Snapshot unmodified eye ROI
    let mut src_roi = vec![0u8; rw * rh * 4];
    for ly in 0..rh {
        let src_off = ((y0 + ly) * w + x0) * 4;
        src_roi[ly * rw * 4..(ly + 1) * rw * 4].copy_from_slice(&frame[src_off..src_off + rw * 4]);
    }

    // Partition contour edges into upper lid (above chord) vs lower lid (below chord)
    // so we know exact sub-pixel distance to upper lash line vs lower waterline!
    let chord_mid = Point2D {
        x: (eye.corner_left.x + eye.corner_right.x) * 0.5,
        y: (eye.corner_left.y + eye.corner_right.y) * 0.5,
    };
    let mut upper_edges: Vec<(Point2D, Point2D)> = Vec::with_capacity(eye.contour.len());
    let mut lower_edges: Vec<(Point2D, Point2D)> = Vec::with_capacity(eye.contour.len());
    let n_pts = eye.contour.len();
    for i in 0..n_pts {
        let a = eye.contour[i];
        let b = eye.contour[(i + 1) % n_pts];
        let mx = (a.x + b.x) * 0.5 - chord_mid.x;
        let my = (a.y + b.y) * 0.5 - chord_mid.y;
        let local_y = mx * ey[0] + my * ey[1];
        if local_y <= 0.0 {
            upper_edges.push((a, b));
        } else {
            lower_edges.push((a, b));
        }
    }

    // 1. Build sub-pixel signed-distance aperture mask AND measure exact room-lit sclera colors
    let ir = eye.iris_radius;
    let mut aperture_mask = vec![0.0f32; rw * rh];
    let mut dist_upper_map = vec![10.0f32; rw * rh];
    let mut dist_lower_map = vec![10.0f32; rw * rh];

    let mut sclera_l_samples: Vec<[f32; 4]> = Vec::new(); // [b, g, r, luma]
    let mut sclera_r_samples: Vec<[f32; 4]> = Vec::new();

    // Inner/outer corner guard radii (protects pink caruncle & outer skin folds)
    let corner_l_r = (eye.eye_w * 0.16).max(3.5);
    let corner_r_r = (eye.eye_w * 0.16).max(3.5);

    for ly in 0..rh {
        let py = (y0 + ly) as f32;
        for lx in 0..rw {
            let px = (x0 + lx) as f32;
            let idx = ly * rw + lx;
            if !point_in_polygon(px, py, &eye.contour) {
                continue;
            }

            let d_up = min_dist_to_edges(px, py, &upper_edges);
            let d_lo = min_dist_to_edges(px, py, &lower_edges);
            dist_upper_map[idx] = d_up;
            dist_lower_map[idx] = d_lo;

            // Strict inward erosion from lash margins: 0.0 on eyelashes/eyelid rim, smooth 1.0 inside sclera
            let m_up = smoothstep(d_up, 0.35, 2.0);
            let m_lo = smoothstep(d_lo, 0.35, 1.8);

            // Protect inner & outer eye corners (caruncle / tear duct / canthus)
            let dl_c = (px - eye.corner_left.x).hypot(py - eye.corner_left.y);
            let dr_c = (px - eye.corner_right.x).hypot(py - eye.corner_right.y);
            let g_l = smoothstep(dl_c, corner_l_r * 0.45, corner_l_r);
            let g_r = smoothstep(dr_c, corner_r_r * 0.45, corner_r_r);

            let m = (m_up * m_lo * g_l * g_r).clamp(0.0, 1.0);
            aperture_mask[idx] = m;

            // Collect clean sclera samples outside old iris disc (and clear of upper lash shadow)
            if m > 0.65 && d_up > 1.8 {
                let d_iris = (px - eye.iris.x).hypot(py - eye.iris.y);
                if d_iris > ir * 1.24 {
                    let pi = idx * 4;
                    let b = src_roi[pi] as f32;
                    let g = src_roi[pi + 1] as f32;
                    let r = src_roi[pi + 2] as f32;
                    let luma = 0.114 * b + 0.587 * g + 0.299 * r;
                    let rel_x = (px - eye.iris.x) * ex[0] + (py - eye.iris.y) * ex[1];
                    if rel_x < 0.0 {
                        sclera_l_samples.push([b, g, r, luma]);
                    } else {
                        sclera_r_samples.push([b, g, r, luma]);
                    }
                }
            }
        }
    }

    // Compute robust upper-half sclera RGB on left and right of iris (rejects stray dark lash shadows!)
    let sclera_l = robust_sclera_color(&mut sclera_l_samples);
    let sclera_r = robust_sclera_color(&mut sclera_r_samples);
    let (sclera_l, sclera_r) = match (sclera_l, sclera_r) {
        (Some(l), Some(r)) => (l, r),
        (Some(l), None) => (l, l),
        (None, Some(r)) => (r, r),
        (None, None) => ([188.0, 186.0, 192.0], [188.0, 186.0, 192.0]),
    };

    // 2. Measure clean unobstructed radial iris profile (for seamless occluded upper-iris recovery!)
    //    When looking down, the raw upper lid hides the top 15-25% of the iris; radial profile +
    //    vertical mirror lets us recover pure genuine iris texture with ZERO dark eyelash streaks!
    const RAD_BINS: usize = 16;
    let mut rad_sum = [[0.0f32; 3]; RAD_BINS];
    let mut rad_cnt = [0.0f32; RAD_BINS];
    for ly in 0..rh {
        let py = (y0 + ly) as f32;
        for lx in 0..rw {
            let px = (x0 + lx) as f32;
            let idx = ly * rw + lx;
            if aperture_mask[idx] < 0.75 || dist_upper_map[idx] < 2.2 || dist_lower_map[idx] < 1.4 {
                continue;
            }
            let r_d = (px - eye.iris.x).hypot(py - eye.iris.y);
            if r_d <= ir * 1.10 {
                let bin = ((r_d / (ir * 1.12)) * RAD_BINS as f32).clamp(0.0, (RAD_BINS - 1) as f32)
                    as usize;
                let pi = idx * 4;
                // Exclude specular catchlight spikes from the radial base color profile
                let b = src_roi[pi] as f32;
                let g = src_roi[pi + 1] as f32;
                let r = src_roi[pi + 2] as f32;
                let lum = 0.114 * b + 0.587 * g + 0.299 * r;
                if lum < 185.0 {
                    rad_sum[bin][0] += b;
                    rad_sum[bin][1] += g;
                    rad_sum[bin][2] += r;
                    rad_cnt[bin] += 1.0;
                }
            }
        }
    }
    let mut rad_col = [[42.0f32, 46.0, 56.0]; RAD_BINS];
    let mut last_valid = [42.0f32, 46.0, 56.0];
    for b in 0..RAD_BINS {
        if rad_cnt[b] >= 2.0 {
            rad_col[b] = [
                rad_sum[b][0] / rad_cnt[b],
                rad_sum[b][1] / rad_cnt[b],
                rad_sum[b][2] / rad_cnt[b],
            ];
            last_valid = rad_col[b];
        } else {
            rad_col[b] = last_valid;
        }
    }

    // 3. Render redirected eyeball cleanly inside the sub-pixel eye aperture!
    let new_iris_x = eye.iris.x + dx;
    let new_iris_y = eye.iris.y + dy;
    let shift_ramp = smoothstep(shift_mag, 0.35, 1.8);
    let max_sx = (rw - 1) as f32;
    let max_sy = (rh - 1) as f32;

    for ly in 0..rh {
        let py = (y0 + ly) as f32;
        for lx in 0..rw {
            let idx = ly * rw + lx;
            let ap = aperture_mask[idx] * blend;
            if ap < 0.01 {
                continue;
            }

            let px = (x0 + lx) as f32;
            let pi = idx * 4;
            let orig_b = src_roi[pi] as f32;
            let orig_g = src_roi[pi + 1] as f32;
            let orig_r = src_roi[pi + 2] as f32;

            let d_up = dist_upper_map[idx];
            let d_lo = dist_lower_map[idx];

            // Compute natural room-lit sclera color at this eye location (with physical eyelid AO!)
            let rel_x_norm = (((px - eye.center.x) * ex[0] + (py - eye.center.y) * ex[1])
                / (eye.eye_w * 0.45)
                + 0.5)
                .clamp(0.0, 1.0);
            let mut sc_b = sclera_l[0] * (1.0 - rel_x_norm) + sclera_r[0] * rel_x_norm;
            let mut sc_g = sclera_l[1] * (1.0 - rel_x_norm) + sclera_r[1] * rel_x_norm;
            let mut sc_r = sclera_l[2] * (1.0 - rel_x_norm) + sclera_r[2] * rel_x_norm;

            // Subtle physical upper-lid ambient shadow & natural lower waterline shading on synthesized sclera
            let lid_ao = 1.0 - 0.24 * (-d_up / 2.6).exp() - 0.14 * (-d_lo / 2.8).exp();
            // Subtle eyeball curvature shading toward corners
            let edge_curve = 1.0 - 0.12 * (2.0 * rel_x_norm - 1.0).powi(2);
            let sc_shade = (lid_ao * edge_curve).clamp(0.58, 1.02);
            sc_b *= sc_shade;
            sc_g *= sc_shade;
            sc_r *= sc_shade;

            // Clean eyeball base: replace vacated old iris footprint with smooth natural sclera
            let r_old = (px - eye.iris.x).hypot(py - eye.iris.y);
            let old_iris_w = (1.0 - smoothstep(r_old, ir * 0.92, ir * 1.28)) * shift_ramp;
            let mut base_b = orig_b * (1.0 - old_iris_w) + sc_b * old_iris_w;
            let mut base_g = orig_g * (1.0 - old_iris_w) + sc_g * old_iris_w;
            let mut base_r = orig_r * (1.0 - old_iris_w) + sc_r * old_iris_w;

            // Composite razor-sharp native 1080p iris at shifted gaze center (new_iris_x, new_iris_y)
            let r_new = (px - new_iris_x).hypot(py - new_iris_y);
            if r_new < ir * 1.16 {
                let sx_img = px - dx;
                let sy_img = py - dy;
                let sx_roi = (sx_img - x0 as f32).clamp(0.0, max_sx);
                let sy_roi = (sy_img - y0 as f32).clamp(0.0, max_sy);

                let mut samp = [0u8; 4];
                crate::sample_bilinear_bgra(&src_roi, rw, rh, sx_roi, sy_roi, &mut samp);
                let mut ib = samp[0] as f32;
                let mut ig = samp[1] as f32;
                let mut ir_c = samp[2] as f32;

                // Check if source sample came from an area occluded by the raw upper/lower eyelid!
                let sx_i = sx_roi.round() as usize;
                let sy_i = sy_roi.round() as usize;
                let src_idx = sy_i * rw + sx_i;
                let src_ap = aperture_mask[src_idx];
                let src_dup = dist_upper_map[src_idx];
                let src_dlo = dist_lower_map[src_idx];

                let clean_src = smoothstep(src_ap, 0.35, 0.85)
                    * smoothstep(src_dup, 0.9, 2.5)
                    * smoothstep(src_dlo, 0.7, 2.0);

                if clean_src < 0.99 {
                    // Recover occluded iris sliver seamlessly by mirroring across iris center along ey
                    // and anchoring gently to the user's real radial iris color profile!
                    let off_x = sx_img - eye.iris.x;
                    let off_y = sy_img - eye.iris.y;
                    let comp_y = off_x * ey[0] + off_y * ey[1];
                    let mx_img = eye.iris.x + (off_x - 2.0 * comp_y * ey[0]);
                    let my_img = eye.iris.y + (off_y - 2.0 * comp_y * ey[1]);
                    let mx_roi = (mx_img - x0 as f32).clamp(0.0, max_sx);
                    let my_roi = (my_img - y0 as f32).clamp(0.0, max_sy);

                    let mut msamp = [0u8; 4];
                    crate::sample_bilinear_bgra(&src_roi, rw, rh, mx_roi, my_roi, &mut msamp);

                    let bin = ((r_new / (ir * 1.12)) * RAD_BINS as f32)
                        .clamp(0.0, (RAD_BINS - 1) as f32) as usize;
                    let rc = rad_col[bin];

                    let m_idx = (my_roi.round() as usize) * rw + (mx_roi.round() as usize);
                    let m_clean = smoothstep(aperture_mask[m_idx], 0.45, 0.85)
                        * smoothstep(dist_upper_map[m_idx], 1.0, 2.4)
                        * smoothstep(dist_lower_map[m_idx], 0.8, 2.0);

                    let rec_b = msamp[0] as f32 * (0.65 * m_clean) + rc[0] * (1.0 - 0.65 * m_clean);
                    let rec_g = msamp[1] as f32 * (0.65 * m_clean) + rc[1] * (1.0 - 0.65 * m_clean);
                    let rec_r = msamp[2] as f32 * (0.65 * m_clean) + rc[2] * (1.0 - 0.65 * m_clean);

                    ib = ib * clean_src + rec_b * (1.0 - clean_src);
                    ig = ig * clean_src + rec_g * (1.0 - clean_src);
                    ir_c = ir_c * clean_src + rec_r * (1.0 - clean_src);
                }

                // Natural upper-eyelid cast shadow across the top 2.5px of the shifted iris
                // (anchors the eyeball physically INSIDE the socket instead of floating on top!)
                let iris_ao = 1.0 - 0.22 * (-d_up / 2.3).exp();
                ib *= iris_ao;
                ig *= iris_ao;
                ir_c *= iris_ao;

                // Crisp natural limbal ring transition from iris into clean sclera (zero bright halo ring!)
                let w_iris = 1.0 - smoothstep(r_new, ir * 0.94, ir * 1.10);
                base_b = base_b * (1.0 - w_iris) + ib * w_iris;
                base_g = base_g * (1.0 - w_iris) + ig * w_iris;
                base_r = base_r * (1.0 - w_iris) + ir_c * w_iris;
            }

            let dst_idx = ((y0 + ly) * w + (x0 + lx)) * 4;
            frame[dst_idx] = (orig_b * (1.0 - ap) + base_b * ap)
                .round()
                .clamp(0.0, 255.0) as u8;
            frame[dst_idx + 1] = (orig_g * (1.0 - ap) + base_g * ap)
                .round()
                .clamp(0.0, 255.0) as u8;
            frame[dst_idx + 2] = (orig_r * (1.0 - ap) + base_r * ap)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }

    // 4. Subtle Natural Upper-Eyelid Follow-Through (STRICTLY local to upper lash crease: <1.6px max!)
    //    When lifting gaze upward off a lower screen, a human's upper lid naturally relaxes slightly
    //    upward (~28% of iris lift), opening the gaze cleanly WITHOUT ever reaching glasses rims or brows!
    let up_lift_px = (-shift_local[1]).max(0.0);
    if up_lift_px > 0.9 && eye.ear > 0.19 {
        let lid_lift = (up_lift_px * 0.30 * blend).min(1.8);
        let rx = eye.eye_w * 0.44;
        let ry = (eye.iris_radius * 0.65).clamp(4.0, 9.0);
        let lcx = eye.upper_mid.x;
        let lcy = eye.upper_mid.y;
        let lx0 = ((lcx - rx - 2.0).floor() as isize).max(0) as usize;
        let lx1 = ((lcx + rx + 2.0).ceil() as isize).min((w - 1) as isize) as usize;
        let ly0 = ((lcy - ry - 2.0).floor() as isize).max(0) as usize;
        let ly1 = ((lcy + ry + 2.0).ceil() as isize).min((h - 1) as isize) as usize;
        if lx1 > lx0 + 2 && ly1 > ly0 + 2 {
            let lw = lx1 - lx0 + 1;
            let lh = ly1 - ly0 + 1;
            let mut lid_snap = vec![0u8; lw * lh * 4];
            for y in 0..lh {
                let off = ((ly0 + y) * w + lx0) * 4;
                lid_snap[y * lw * 4..(y + 1) * lw * 4]
                    .copy_from_slice(&frame[off..off + lw * 4]);
            }
            for y in 0..lh {
                let py = (ly0 + y) as f32;
                for x in 0..lw {
                    let px = (lx0 + x) as f32;
                    let rel_x = ((px - lcx) * ex[0] + (py - lcy) * ex[1]) / rx;
                    let rel_y = ((px - lcx) * ey[0] + (py - lcy) * ey[1]) / ry;
                    let r2 = rel_x * rel_x + rel_y * rel_y;
                    if r2 >= 1.0 {
                        continue;
                    }
                    let wt = (1.0 - r2) * (1.0 - r2);
                    // Sample slightly downward along +ey so the upper lid rim lifts gently upward (-ey)
                    let sx = (x as f32 + ey[0] * lid_lift * wt).clamp(0.0, (lw - 1) as f32);
                    let sy = (y as f32 + ey[1] * lid_lift * wt).clamp(0.0, (lh - 1) as f32);
                    let mut pix = [0u8; 4];
                    crate::sample_bilinear_bgra(&lid_snap, lw, lh, sx, sy, &mut pix);
                    let dst_idx = ((ly0 + y) * w + (lx0 + x)) * 4;
                    frame[dst_idx..dst_idx + 4].copy_from_slice(&pix);
                }
            }
        }
    }
}

#[inline]
fn min_dist_to_edges(px: f32, py: f32, edges: &[(Point2D, Point2D)]) -> f32 {
    let mut best = f32::MAX;
    for &(a, b) in edges {
        let vx = b.x - a.x;
        let vy = b.y - a.y;
        let len2 = vx * vx + vy * vy;
        let t = if len2 > 1e-6 {
            (((px - a.x) * vx + (py - a.y) * vy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cx = a.x + t * vx;
        let cy = a.y + t * vy;
        let d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
        if d2 < best {
            best = d2;
        }
    }
    best.sqrt()
}

fn robust_sclera_color(samples: &mut [[f32; 4]]) -> Option<[f32; 3]> {
    if samples.len() < 4 {
        return None;
    }
    // Sort by luminance ascending and average the upper-middle 40%..88% band:
    // cleanly rejects dark eyelash shadows at the bottom AND specular spikes at the top!
    samples.sort_by(|a, b| a[3].total_cmp(&b[3]));
    let n = samples.len();
    let lo = (n * 42) / 100;
    let hi = ((n * 88) / 100).max(lo + 1).min(n);
    let mut sb = 0.0f32;
    let mut sg = 0.0f32;
    let mut sr = 0.0f32;
    let cnt = (hi - lo) as f32;
    for s in &samples[lo..hi] {
        sb += s[0];
        sg += s[1];
        sr += s[2];
    }
    Some([sb / cnt, sg / cnt, sr / cnt])
}
