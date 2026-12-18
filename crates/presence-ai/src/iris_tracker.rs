use crate::Point2D;

/// Canonical 6-point eye contour matching dlib FP_seq + full polygon + refined iris position.
#[derive(Debug, Clone)]
pub struct EyeGeometry {
    /// True if subject's right eye (image-left in unmirrored frame).
    pub is_subject_right: bool,
    /// Full eye contour polygon in image pixel coordinates (ordered around the loop).
    pub contour: Vec<Point2D>,
    /// 6 anchor landmarks in exact DeepWarp FP_seq order:
    /// [outer_corner, upper_outer, upper_inner, inner_corner, lower_inner, lower_outer].
    pub fp6: [Point2D; 6],
    /// Leftmost corner in image coordinates.
    pub corner_left: Point2D,
    /// Rightmost corner in image coordinates.
    pub corner_right: Point2D,
    /// Upper eyelid midpoint.
    pub upper_mid: Point2D,
    /// Lower eyelid midpoint.
    pub lower_mid: Point2D,
    /// Geometric center of the eye aperture.
    pub center: Point2D,
    /// Horizontal span between corners (pixels).
    pub eye_len: f32,
    /// Euclidean eye width (pixels).
    pub eye_w: f32,
    /// Eye Aspect Ratio (height / width) for blink detection.
    pub ear: f32,
    /// Sub-pixel refined iris center (pixels).
    pub iris: Point2D,
    /// Estimated iris radius (pixels).
    pub iris_radius: f32,
}

/// One-Euro adaptive filter for jitter-free, low-latency 2D smoothing.
#[derive(Debug, Clone)]
pub struct OneEuro2D {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: [f32; 2],
    dx_prev: [f32; 2],
    initialized: bool,
}

impl OneEuro2D {
    pub fn new(min_cutoff: f32, beta: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff: 1.0,
            x_prev: [0.0; 2],
            dx_prev: [0.0; 2],
            initialized: false,
        }
    }

    pub fn reset(&mut self) {
        self.initialized = false;
    }

    pub fn filter(&mut self, value: [f32; 2], dt: f32) -> [f32; 2] {
        let dt = dt.clamp(1.0 / 120.0, 0.15);
        if !self.initialized {
            self.x_prev = value;
            self.dx_prev = [0.0; 2];
            self.initialized = true;
            return value;
        }
        let a_d = smoothing_alpha(dt, self.d_cutoff);
        let mut out = [0.0f32; 2];
        for i in 0..2 {
            let dx = (value[i] - self.x_prev[i]) / dt;
            let dx_hat = self.dx_prev[i] + a_d * (dx - self.dx_prev[i]);
            let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
            let a = smoothing_alpha(dt, cutoff);
            let x_hat = self.x_prev[i] + a * (value[i] - self.x_prev[i]);
            self.x_prev[i] = x_hat;
            self.dx_prev[i] = dx_hat;
            out[i] = x_hat;
        }
        out
    }
}

fn smoothing_alpha(dt: f32, cutoff: f32) -> f32 {
    let tau = 1.0 / (2.0 * std::f32::consts::PI * cutoff.max(1e-4));
    1.0 / (1.0 + tau / dt)
}

#[inline]
pub fn smoothstep(x: f32, lo: f32, hi: f32) -> f32 {
    let t = ((x - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Extract canonical eye geometry and refine iris center from raw eye contour points + image pixels.
pub fn analyze_eye(
    bgra: &[u8],
    w: usize,
    h: usize,
    raw_norm_pts: &[Point2D],
    vision_pupil_norm: Option<Point2D>,
    is_subject_right: bool,
) -> Option<EyeGeometry> {
    if raw_norm_pts.len() < 4 || w == 0 || h == 0 {
        return None;
    }

    let wf = w as f32;
    let hf = h as f32;
    let pts: Vec<Point2D> = raw_norm_pts
        .iter()
        .map(|p| Point2D {
            x: p.x * wf,
            y: p.y * hf,
        })
        .collect();

    // Find leftmost and rightmost corners
    let mut left_idx = 0usize;
    let mut right_idx = 0usize;
    for (i, p) in pts.iter().enumerate() {
        if p.x < pts[left_idx].x {
            left_idx = i;
        }
        if p.x > pts[right_idx].x {
            right_idx = i;
        }
    }
    let corner_left = pts[left_idx];
    let corner_right = pts[right_idx];
    let eye_len = (corner_right.x - corner_left.x).abs();
    let dx_c = corner_right.x - corner_left.x;
    let dy_c = corner_right.y - corner_left.y;
    let eye_w = (dx_c * dx_c + dy_c * dy_c).sqrt();
    if eye_len < 10.0 || eye_w < 10.0 {
        return None;
    }

    // Partition remaining points into upper lid (above chord) and lower lid (below chord)
    let mut upper: Vec<Point2D> = Vec::new();
    let mut lower: Vec<Point2D> = Vec::new();
    for (i, &p) in pts.iter().enumerate() {
        if i == left_idx || i == right_idx {
            continue;
        }
        let t = ((p.x - corner_left.x) / dx_c.max(1e-4)).clamp(0.0, 1.0);
        let chord_y = corner_left.y + t * dy_c;
        if p.y <= chord_y {
            upper.push(p);
        } else {
            lower.push(p);
        }
    }
    upper.sort_by(|a, b| a.x.total_cmp(&b.x));
    lower.sort_by(|a, b| a.x.total_cmp(&b.x));

    // Build clean clockwise contour polygon: left -> upper (L->R) -> right -> lower (R->L)
    let mut contour = Vec::with_capacity(pts.len() + 2);
    contour.push(corner_left);
    for &p in &upper {
        contour.push(p);
    }
    contour.push(corner_right);
    for &p in lower.iter().rev() {
        contour.push(p);
    }

    let upper_poly: Vec<Point2D> = std::iter::once(corner_left)
        .chain(upper.iter().copied())
        .chain(std::iter::once(corner_right))
        .collect();
    let lower_poly: Vec<Point2D> = std::iter::once(corner_left)
        .chain(lower.iter().copied())
        .chain(std::iter::once(corner_right))
        .collect();

    let upper_left = sample_polyline_x(&upper_poly, corner_left.x + dx_c * 0.33);
    let upper_mid = sample_polyline_x(&upper_poly, corner_left.x + dx_c * 0.50);
    let upper_right = sample_polyline_x(&upper_poly, corner_left.x + dx_c * 0.67);
    let lower_left = sample_polyline_x(&lower_poly, corner_left.x + dx_c * 0.33);
    let lower_mid = sample_polyline_x(&lower_poly, corner_left.x + dx_c * 0.50);
    let lower_right = sample_polyline_x(&lower_poly, corner_left.x + dx_c * 0.67);

    // Exact dlib FP_seq order expected by gaze_R.onnx and gaze_L.onnx
    let fp6 = if is_subject_right {
        // Subject's right eye (image-left): outer=left, inner=right
        [
            corner_left,
            upper_left,
            upper_right,
            corner_right,
            lower_right,
            lower_left,
        ]
    } else {
        // Subject's left eye (image-right): outer=right, inner=left (mirrored dlib [45,44,43,42,47,46])
        [
            corner_right,
            upper_right,
            upper_left,
            corner_left,
            lower_left,
            lower_right,
        ]
    };

    let eye_h = (lower_mid.y - upper_mid.y).max(0.0);
    let ear = eye_h / eye_w;
    let center = Point2D {
        x: (corner_left.x + corner_right.x + upper_mid.x + lower_mid.x) * 0.25,
        y: (corner_left.y + corner_right.y + upper_mid.y + lower_mid.y) * 0.25,
    };
    let iris_radius = (eye_w * 0.19).clamp(2.5, 22.0);

    // Sub-pixel dark-disc iris refinement inside the open eye polygon
    let dark_iris = detect_iris_center(bgra, w, h, &contour, center, eye_w, iris_radius);
    let vision_px = vision_pupil_norm.map(|p| Point2D {
        x: p.x * wf,
        y: p.y * hf,
    });

    // Fuse dark-iris pixel centroid (accurate when gazing off-axis) with Apple Vision pupil
    let iris = match (dark_iris, vision_px) {
        (Some(d), Some(v)) => Point2D {
            x: d.x * 0.68 + v.x * 0.32,
            y: d.y * 0.68 + v.y * 0.32,
        },
        (Some(d), None) => d,
        (None, Some(v)) => v,
        (None, None) => center,
    };

    Some(EyeGeometry {
        is_subject_right,
        contour,
        fp6,
        corner_left,
        corner_right,
        upper_mid,
        lower_mid,
        center,
        eye_len,
        eye_w,
        ear,
        iris,
        iris_radius,
    })
}

fn sample_polyline_x(poly: &[Point2D], target_x: f32) -> Point2D {
    if poly.is_empty() {
        return Point2D::default();
    }
    if poly.len() == 1 || target_x <= poly[0].x {
        return poly[0];
    }
    for win in poly.windows(2) {
        let a = win[0];
        let b = win[1];
        if target_x <= b.x && (b.x - a.x).abs() > 1e-4 {
            let t = ((target_x - a.x) / (b.x - a.x)).clamp(0.0, 1.0);
            return Point2D {
                x: target_x,
                y: a.y + t * (b.y - a.y),
            };
        }
    }
    *poly.last().unwrap()
}

/// Point-in-polygon test (ray casting) for eye aperture mask.
#[inline]
pub fn point_in_polygon(px: f32, py: f32, poly: &[Point2D]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = poly[i].x;
        let yi = poly[i].y;
        let xj = poly[j].x;
        let yj = poly[j].y;
        let intersect = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-7) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Detect the dark iris center strictly inside the eye aperture by contrasting against sclera brightness.
pub(crate) fn detect_iris_center(
    bgra: &[u8],
    w: usize,
    h: usize,
    contour: &[Point2D],
    fallback_center: Point2D,
    eye_w: f32,
    iris_radius: f32,
) -> Option<Point2D> {
    let mut min_x = f32::MAX;
    let mut max_x = f32::MIN;
    let mut min_y = f32::MAX;
    let mut max_y = f32::MIN;
    for p in contour {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }

    // Margin away from inner/outer corner shadows AND the dark upper lash line!
    let x_trim = eye_w * 0.14;
    let y_top_trim = ((max_y - min_y) * 0.22).clamp(1.5, 5.0);
    let x0 = ((min_x + x_trim).floor() as isize).max(0) as usize;
    let x1 = ((max_x - x_trim).ceil() as isize).min((w - 1) as isize) as usize;
    let y0 = ((min_y + y_top_trim).floor() as isize).max(0) as usize;
    let y1 = (max_y.ceil() as isize).min((h - 1) as isize) as usize;
    if x1 <= x0 + 2 || y1 <= y0 + 1 {
        return None;
    }

    // Collect luminance samples inside the eye aperture
    let mut samples: Vec<(f32, f32, f32)> = Vec::with_capacity((x1 - x0) * (y1 - y0));
    let mut lum_max = 0.0f32;
    let mut lum_min = 255.0f32;

    for y in y0..=y1 {
        let yf = y as f32;
        for x in x0..=x1 {
            let xf = x as f32;
            if !point_in_polygon(xf, yf, contour) {
                continue;
            }
            let idx = (y * w + x) * 4;
            // BGRA luminance (red channel gives sharpest iris/sclera contrast under skin tones)
            let b = bgra[idx] as f32;
            let g = bgra[idx + 1] as f32;
            let r = bgra[idx + 2] as f32;
            let lum = 0.114 * b + 0.587 * g + 0.299 * r;
            // Ignore bright specular corneal glint pixels when computing dark mass
            lum_max = lum_max.max(lum);
            lum_min = lum_min.min(lum);
            samples.push((xf, yf, lum));
        }
    }

    if samples.len() < 8 || (lum_max - lum_min) < 12.0 {
        return None;
    }

    // Dark-weight centroid using squared darkness below the 45th-percentile threshold
    let thresh = lum_min + (lum_max - lum_min) * 0.42;
    let mut w_sum = 0.0f32;
    let mut x_sum = 0.0f32;
    let mut y_sum = 0.0f32;

    for &(xf, yf, lum) in &samples {
        if lum < thresh {
            let d = (thresh - lum) / (thresh - lum_min + 1e-4);
            let weight = d * d;
            w_sum += weight;
            x_sum += xf * weight;
            y_sum += yf * weight;
        }
    }

    if w_sum < 1e-3 {
        return None;
    }

    let cx = x_sum / w_sum;
    let cy = y_sum / w_sum;

    // Sanity clamp within aperture bounds
    let max_shift_x = eye_w * 0.34;
    let max_shift_y = iris_radius * 1.4;
    Some(Point2D {
        x: cx.clamp(fallback_center.x - max_shift_x, fallback_center.x + max_shift_x),
        y: cy.clamp(fallback_center.y - max_shift_y, fallback_center.y + max_shift_y),
    })
}

/// Rigid-Iris + Seamless Sclera Stretch + Donor Sclera Synthesis engine.
/// Translates the iris disc rigidly (never smears or creates double iris) while stretching sclera cleanly.
pub fn apply_rigid_iris(
    frame: &mut [u8],
    w: usize,
    h: usize,
    eye: &EyeGeometry,
    delta: [f32; 2],
    strength: f32,
) {
    let radius = eye.iris_radius;
    if radius < 2.0 {
        return;
    }
    let openness = (eye.lower_mid.y - eye.upper_mid.y) / (2.0 * radius);
    if openness < 0.24 {
        return;
    }
    let open_fade = smoothstep(openness, 0.24, 0.42);
    let x_lo = eye.corner_left.x;
    let x_hi = eye.corner_right.x;
    if x_hi - x_lo < 2.6 * radius {
        return;
    }

    let dx_req = delta[0] * strength * open_fade;
    let dy_req = delta[1] * strength * open_fade;

    let tx = (eye.iris.x + dx_req).clamp(x_lo + 1.05 * radius, x_hi - 1.05 * radius);
    let ty = (eye.iris.y + dy_req).clamp(
        eye.upper_mid.y + 0.35 * radius,
        eye.lower_mid.y - 0.20 * radius,
    );
    let dx = tx - eye.iris.x;
    let dy = ty - eye.iris.y;
    if dx.abs() < 0.4 && dy.abs() < 0.4 {
        return;
    }

    let pad = (radius * 2.0 + 4.0) as isize;
    let mut cmin_x = f32::MAX;
    let mut cmax_x = f32::MIN;
    let mut cmin_y = f32::MAX;
    let mut cmax_y = f32::MIN;
    for p in &eye.contour {
        cmin_x = cmin_x.min(p.x);
        cmax_x = cmax_x.max(p.x);
        cmin_y = cmin_y.min(p.y);
        cmax_y = cmax_y.max(p.y);
    }
    let x0 = (cmin_x.floor() as isize - pad).max(0) as usize;
    let x1 = (cmax_x.ceil() as isize + pad).min(w as isize) as usize;
    let y0 = (cmin_y.floor() as isize - pad).max(0) as usize;
    let y1 = (cmax_y.ceil() as isize + pad).min(h as isize) as usize;
    let rw = x1.saturating_sub(x0);
    let rh = y1.saturating_sub(y0);
    if rw < 6 || rh < 6 {
        return;
    }

    // Build feathered polygon mask
    let mut mask = vec![0.0f32; rw * rh];
    for ly in 0..rh {
        let py = (y0 + ly) as f32;
        for lx in 0..rw {
            let px = (x0 + lx) as f32;
            if point_in_polygon(px, py, &eye.contour) {
                mask[ly * rw + lx] = 1.0;
            }
        }
    }
    let mask_f = box_blur_2d(&mask, rw, rh, (radius * 0.25).round().clamp(1.0, 4.0) as usize);

    // Snapshot ROI before remapping
    let mut src_roi = vec![0u8; rw * rh * 4];
    for ly in 0..rh {
        let src_off = ((y0 + ly) * w + x0) * 4;
        src_roi[ly * rw * 4..(ly + 1) * rw * 4].copy_from_slice(&frame[src_off..src_off + rw * 4]);
    }

    let pr = radius
        .min(0.8 * (tx - x_lo).max(1.0))
        .min(0.8 * (x_hi - tx).max(1.0));
    let knots_dst = [x_lo, tx - pr, tx + pr, x_hi];
    let knots_src = [x_lo, eye.iris.x - pr, eye.iris.x + pr, x_hi];

    for ly in 0..rh {
        let py = (y0 + ly) as f32;
        for lx in 0..rw {
            let m = mask_f[ly * rw + lx];
            if m < 0.005 {
                continue;
            }
            let px = (x0 + lx) as f32;
            let gx = interp_piecewise4(px, &knots_dst, &knots_src);
            let sx = (px + (gx - px) * m) - x0 as f32;
            let sy = (py - dy * m) - y0 as f32;

            let mut pix = [0u8; 4];
            crate::sample_bilinear_bgra(
                &src_roi,
                rw,
                rh,
                sx.clamp(0.0, (rw - 1) as f32),
                sy.clamp(0.0, (rh - 1) as f32),
                &mut pix,
            );
            let dst_idx = ((y0 + ly) * w + (x0 + lx)) * 4;
            frame[dst_idx..dst_idx + 4].copy_from_slice(&pix);
        }
    }

    // Subtle eyelid follow-through for vertical lift so eyes look naturally open & engaged
    if dy.abs() > 0.6 {
        let rx = eye.eye_w * 0.72;
        let ry = eye.eye_w * 0.48;
        let lid_dy = dy * 0.32;
        let cx = eye.center.x;
        let cy = eye.upper_mid.y;
        let lx0 = ((cx - rx).floor() as isize).max(0) as usize;
        let lx1 = ((cx + rx).ceil() as isize).min((w - 1) as isize) as usize;
        let ly0 = ((cy - ry).floor() as isize).max(0) as usize;
        let ly1 = ((cy + ry).ceil() as isize).min((h - 1) as isize) as usize;
        let lw = lx1 - lx0 + 1;
        let lh = ly1 - ly0 + 1;
        let mut snap = vec![0u8; lw * lh * 4];
        for y in 0..lh {
            let off = ((ly0 + y) * w + lx0) * 4;
            snap[y * lw * 4..(y + 1) * lw * 4].copy_from_slice(&frame[off..off + lw * 4]);
        }
        for y in 0..lh {
            let py = (ly0 + y) as f32;
            let ny = (py - cy) / ry;
            for x in 0..lw {
                let px = (lx0 + x) as f32;
                let nx = (px - cx) / rx;
                let r2 = nx * nx + ny * ny;
                if r2 >= 1.0 {
                    continue;
                }
                let wt = (1.0 - r2) * (1.0 - r2);
                let sy = (y as f32 - lid_dy * wt).clamp(0.0, (lh - 1) as f32);
                let mut pix = [0u8; 4];
                crate::sample_bilinear_bgra(&snap, lw, lh, x as f32, sy, &mut pix);
                let dst_idx = ((ly0 + y) * w + (lx0 + x)) * 4;
                frame[dst_idx..dst_idx + 4].copy_from_slice(&pix);
            }
        }
    }
}

#[inline]
fn interp_piecewise4(x: f32, xp: &[f32; 4], fp: &[f32; 4]) -> f32 {
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[3] {
        return fp[3];
    }
    for i in 0..3 {
        if x <= xp[i + 1] {
            let denom = (xp[i + 1] - xp[i]).max(1e-5);
            let t = (x - xp[i]) / denom;
            return fp[i] + t * (fp[i + 1] - fp[i]);
        }
    }
    fp[3]
}

/// Fast separable box blur (2 passes approximates Gaussian cleanly in microseconds on tiny eye ROIs).
pub fn box_blur_2d(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let r = radius as isize;
    let denom = (2 * radius + 1) as f32;

    // Horizontal pass
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f32;
            for k in -r..=r {
                let sx = (x as isize + k).clamp(0, (w - 1) as isize) as usize;
                sum += src[y * w + sx];
            }
            tmp[y * w + x] = sum / denom;
        }
    }
    // Vertical pass
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f32;
            for k in -r..=r {
                let sy = (y as isize + k).clamp(0, (h - 1) as isize) as usize;
                sum += tmp[sy * w + x];
            }
            dst[y * w + x] = sum / denom;
        }
    }
    dst
}
