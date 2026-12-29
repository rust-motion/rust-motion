//! Guiding-pass variance-guided edge-avoiding à-trous wavelet denoiser.
//!
//! Inspired by the architecture of Blender Cycles' `intern/cycles/integrator/denoiser_oidn.cpp`
//! (albedo + normal + depth guiding passes with optional guiding-pass prefiltering) combined with
//! the à-trous wavelet filter of Dammertz et al. (2010) and variance guidance + albedo
//! demodulation from SVGF (Schied et al. 2017).
//!
//! Pure Rust with no external C++ dependencies. All math uses deterministic `libm` / basic
//! floating-point operations so results are reproducible across thread counts (ADR 0014).

/// Auxiliary guiding buffers accumulated during primary (bounce-0) ray hits.
#[derive(Debug, Clone)]
pub struct GuideBuffers {
    /// Linear primary surface albedo per pixel (`[r, g, b]`).
    pub albedo: Vec<[f32; 3]>,
    /// World-space primary shading normal per pixel (`[0, 0, 0]` for sky/miss).
    pub normal: Vec<[f32; 3]>,
    /// Primary hit distance/depth per pixel.
    pub depth: Vec<f32>,
    /// Estimated per-pixel luminance variance (linear units squared).
    pub variance: Vec<f32>,
}

#[inline]
fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn len3(a: [f32; 3]) -> f32 {
    libm::sqrtf(dot3(a, a))
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a);
    if l > 1e-6 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

#[inline]
fn clamp_idx(x: isize, y: isize, w: usize, h: usize) -> usize {
    y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize
}

/// Optional 3×3 edge-aware prefilter for noisy guiding passes (normal + depth), matching the
/// guide-prefilter stage in Cycles' `denoiser_oidn.cpp` so high-frequency jittered DoF or bump
/// noise does not pollute edge weights.
pub fn prefilter_guides(
    normal: &[[f32; 3]],
    depth: &[f32],
    width: usize,
    height: usize,
) -> (Vec<[f32; 3]>, Vec<f32>) {
    let n = width * height;
    let mut out_n = vec![[0.0_f32; 3]; n];
    let mut out_d = vec![0.0_f32; n];
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            let n0 = normal[i];
            let d0 = depth[i];
            if len3(n0) < 0.5 {
                out_n[i] = [0.0, 0.0, 0.0];
                out_d[i] = d0;
                continue;
            }
            let (mut sn, mut sd, mut sw) = ([0.0_f32; 3], 0.0_f32, 0.0_f32);
            for dy in -1..=1_isize {
                for dx in -1..=1_isize {
                    let q = clamp_idx(x as isize + dx, y as isize + dy, width, height);
                    let nq = normal[q];
                    if len3(nq) < 0.5 {
                        continue;
                    }
                    let align = dot3(n0, nq).max(0.0);
                    let wn = libm::powf(align, 8.0);
                    let wz = libm::expf(-(d0 - depth[q]).abs() / (0.04 * d0.max(0.1) + 1e-3));
                    let w = wn * wz * if dx == 0 && dy == 0 { 2.0 } else { 1.0 };
                    sn[0] += nq[0] * w;
                    sn[1] += nq[1] * w;
                    sn[2] += nq[2] * w;
                    sd += depth[q] * w;
                    sw += w;
                }
            }
            if sw > 1e-6 {
                out_n[i] = norm3(sn);
                out_d[i] = sd / sw;
            } else {
                out_n[i] = n0;
                out_d[i] = d0;
            }
        }
    }
    (out_n, out_d)
}

/// Denoises a linear RGB beauty buffer using auxiliary albedo, normal, depth and variance guides.
///
/// When `prefilter` is true, normal and depth guides are prefiltered with [`prefilter_guides`]
/// prior to the 4-level à-trous wavelet pass.
pub fn denoise_atrous(
    beauty: &[[f32; 3]],
    guides: &GuideBuffers,
    width: usize,
    height: usize,
    prefilter: bool,
) -> Vec<[f32; 3]> {
    let n = width * height;
    debug_assert_eq!(beauty.len(), n);
    debug_assert_eq!(guides.albedo.len(), n);
    debug_assert_eq!(guides.normal.len(), n);
    debug_assert_eq!(guides.depth.len(), n);
    debug_assert_eq!(guides.variance.len(), n);

    if n == 0 {
        return Vec::new();
    }

    let (pref_n, pref_d);
    let (normal, depth): (&[[f32; 3]], &[f32]) = if prefilter {
        let (pn, pd) = prefilter_guides(&guides.normal, &guides.depth, width, height);
        pref_n = pn;
        pref_d = pd;
        (&pref_n, &pref_d)
    } else {
        (&guides.normal, &guides.depth)
    };

    // Demodulate radiance by albedo (+ small floor to protect dark/specular regions) so
    // high-contrast textures and signage glyphs stay razor sharp during filtering.
    const ALB_EPS: f32 = 0.06;
    let mut alb_safe = Vec::with_capacity(n);
    let mut cur: Vec<([f32; 3], f32)> = Vec::with_capacity(n);
    for i in 0..n {
        let b = beauty[i];
        let a = guides.albedo[i];
        let ar = if a[0].is_finite() { a[0].max(0.0) } else { 0.0 } + ALB_EPS;
        let ag = if a[1].is_finite() { a[1].max(0.0) } else { 0.0 } + ALB_EPS;
        let ab = if a[2].is_finite() { a[2].max(0.0) } else { 0.0 } + ALB_EPS;
        let safe = [ar, ag, ab];
        let demod = [
            if b[0].is_finite() {
                (b[0].max(0.0)) / ar
            } else {
                0.0
            },
            if b[1].is_finite() {
                (b[1].max(0.0)) / ag
            } else {
                0.0
            },
            if b[2].is_finite() {
                (b[2].max(0.0)) / ab
            } else {
                0.0
            },
        ];
        let scale = luma(safe).max(0.06);
        let var = if guides.variance[i].is_finite() {
            guides.variance[i].max(0.0)
        } else {
            0.0
        };
        alb_safe.push(safe);
        cur.push((demod, var / (scale * scale)));
    }

    const K: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
    let rows = height.div_ceil(threads).max(1);

    for level in 0..4 {
        let step = 1isize << level;
        let mut next = cur.clone();
        std::thread::scope(|scope| {
            for (chunk_idx, chunk) in next.chunks_mut(rows * width).enumerate() {
                let cur_ref = &cur;
                let alb_ref = &alb_safe;
                scope.spawn(move || {
                    for (j, out) in chunk.iter_mut().enumerate() {
                        let i = chunk_idx * rows * width + j;
                        let x = (i % width) as isize;
                        let y = (i / width) as isize;

                        // Smooth local variance estimate (3×3) prevents single-sample bias.
                        let mut var = 0.0_f32;
                        for dy in -1..=1_isize {
                            for dx in -1..=1_isize {
                                var += cur_ref[clamp_idx(x + dx, y + dy, width, height)].1;
                            }
                        }
                        var /= 9.0;

                        let c0 = cur_ref[i].0;
                        let l0 = luma(c0);
                        let n0 = normal[i];
                        let n0_valid = len3(n0) >= 0.5;
                        let d0 = depth[i].max(0.05);
                        let a0 = alb_ref[i];
                        let sigma_l = 2.8 * libm::sqrtf(var.max(0.0)) + 0.04;

                        let (mut sum, mut sv, mut sw) = ([0.0_f32; 3], 0.0_f32, 0.0_f32);
                        for (ky, wy) in K.iter().enumerate() {
                            for (kx, wx) in K.iter().enumerate() {
                                let q = clamp_idx(
                                    x + (kx as isize - 2) * step,
                                    y + (ky as isize - 2) * step,
                                    width,
                                    height,
                                );
                                let w = if q == i {
                                    wx * wy
                                } else {
                                    let wn = if n0_valid {
                                        let nq = normal[q];
                                        if len3(nq) < 0.5 {
                                            0.05
                                        } else {
                                            libm::powf(dot3(n0, nq).max(0.0), 32.0)
                                        }
                                    } else {
                                        1.0
                                    };
                                    let wz = libm::expf(
                                        -(d0 - depth[q]).abs() / (0.045 * d0 * step as f32 + 1e-3),
                                    );
                                    let aq = alb_ref[q];
                                    let da = (a0[0] - aq[0]).abs()
                                        + (a0[1] - aq[1]).abs()
                                        + (a0[2] - aq[2]).abs();
                                    let wa = libm::expf(-da / 0.35);
                                    let wl = libm::expf(-(l0 - luma(cur_ref[q].0)).abs() / sigma_l);
                                    wx * wy * wn * wz * wa * wl
                                };
                                let cq = cur_ref[q].0;
                                sum[0] += cq[0] * w;
                                sum[1] += cq[1] * w;
                                sum[2] += cq[2] * w;
                                sv += cur_ref[q].1 * w * w;
                                sw += w;
                            }
                        }
                        let inv = 1.0 / sw.max(1e-6);
                        *out = ([sum[0] * inv, sum[1] * inv, sum[2] * inv], sv * inv * inv);
                    }
                });
            }
        });
        cur = next;
    }

    (0..n)
        .map(|i| {
            let (c, a) = (cur[i].0, alb_safe[i]);
            [c[0] * a[0], c[1] * a[1], c[2] * a[2]]
        })
        .collect()
}

/// Converts packed GPU accumulation + auxiliary guide buffers into a denoised linear RGB buffer.
///
/// Expected layout:
/// - `accum[i]` = `[sum_r, sum_g, sum_b, _]`
/// - `guide_a[i]` = `[sum_alb_r, sum_alb_g, sum_alb_b, sum_depth]`
/// - `guide_n[i]` = `[sum_norm_x, sum_norm_y, sum_norm_z, sum_luma_sq]`
pub fn denoise_from_gpu_guides(
    accum: &[[f32; 4]],
    guide_a: &[[f32; 4]],
    guide_n: &[[f32; 4]],
    width: usize,
    height: usize,
    spp: f32,
    prefilter: bool,
) -> Vec<[f32; 3]> {
    denoise_sums(accum, guide_a, guide_n, width, height, |_| spp, prefilter)
}

/// [`denoise_from_gpu_guides`] for pixels that took different numbers of samples:
/// `samples(i)` is the number summed in pixel `i`.
pub(crate) fn denoise_sums(
    accum: &[[f32; 4]],
    guide_a: &[[f32; 4]],
    guide_n: &[[f32; 4]],
    width: usize,
    height: usize,
    samples: impl Fn(usize) -> f32,
    prefilter: bool,
) -> Vec<[f32; 3]> {
    let n = width * height;
    let mut beauty = Vec::with_capacity(n);
    let mut albedo = Vec::with_capacity(n);
    let mut normal = Vec::with_capacity(n);
    let mut depth = Vec::with_capacity(n);
    let mut variance = Vec::with_capacity(n);
    for i in 0..n {
        let inv = 1.0 / samples(i).max(1.0);
        let b = [accum[i][0] * inv, accum[i][1] * inv, accum[i][2] * inv];
        let ga = guide_a[i];
        let gn = guide_n[i];
        let mean_l = luma(b);
        let mean_l2 = gn[3] * inv;
        let var = (mean_l2 - mean_l * mean_l).max(0.0) * inv;
        beauty.push(b);
        albedo.push([ga[0] * inv, ga[1] * inv, ga[2] * inv]);
        normal.push(norm3([gn[0] * inv, gn[1] * inv, gn[2] * inv]));
        depth.push((ga[3] * inv).max(0.0));
        variance.push(var);
    }
    let guides = GuideBuffers {
        albedo,
        normal,
        depth,
        variance,
    };
    denoise_atrous(&beauty, &guides, width, height, prefilter)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 40) as f32) / (1u32 << 24) as f32
    }

    #[test]
    fn denoise_smooths_flat_noise_and_preserves_edges() {
        let (w, h) = (32usize, 16usize);
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut beauty = Vec::with_capacity(w * h);
        let mut albedo = Vec::with_capacity(w * h);
        let mut normal = Vec::with_capacity(w * h);
        let mut depth = Vec::with_capacity(w * h);
        let mut variance = Vec::with_capacity(w * h);

        for _y in 0..h {
            for x in 0..w {
                let left = x < w / 2;
                let base = if left { 0.2 } else { 0.8 };
                let noise = (lcg(&mut rng) - 0.5) * 0.14;
                let v = (base + noise).max(0.0);
                beauty.push([v, v, v]);
                albedo.push([base, base, base]);
                normal.push(if left {
                    [0.0, 1.0, 0.0]
                } else {
                    [1.0, 0.0, 0.0]
                });
                depth.push(if left { 5.0 } else { 15.0 });
                variance.push(0.01);
            }
        }

        let guides = GuideBuffers {
            albedo,
            normal,
            depth,
            variance,
        };
        let out = denoise_atrous(&beauty, &guides, w, h, true);

        let left_var = |img: &[[f32; 3]]| -> f32 {
            let mut m = 0.0_f32;
            let mut m2 = 0.0_f32;
            let mut c = 0.0_f32;
            for y in 2..h - 2 {
                for x in 2..(w / 2 - 2) {
                    let l = img[y * w + x][0];
                    m += l;
                    m2 += l * l;
                    c += 1.0;
                }
            }
            m /= c;
            (m2 / c - m * m).max(0.0)
        };
        let var_before = left_var(&beauty);
        let var_after = left_var(&out);
        assert!(
            var_after < var_before * 0.2,
            "variance should drop sharply: before={var_before:.6} after={var_after:.6}"
        );

        // Edge between x=15 (left, ~0.2) and x=16 (right, ~0.8) must remain crisp.
        let mut left_edge = 0.0_f32;
        let mut right_edge = 0.0_f32;
        for y in 2..h - 2 {
            left_edge += out[y * w + (w / 2 - 1)][0];
            right_edge += out[y * w + (w / 2)][0];
        }
        left_edge /= (h - 4) as f32;
        right_edge /= (h - 4) as f32;
        assert!(
            (right_edge - left_edge) > 0.52,
            "edge blurred: left={left_edge:.3} right={right_edge:.3}"
        );
    }

    #[test]
    fn prefilter_handles_sky_pixels_safely() {
        let (w, h) = (8usize, 8usize);
        let normal = vec![[0.0, 0.0, 0.0]; w * h];
        let depth = vec![100.0; w * h];
        let (pn, pd) = prefilter_guides(&normal, &depth, w, h);
        for (n, d) in pn.iter().zip(pd.iter()) {
            assert!(n.iter().all(|c| c.is_finite()) && d.is_finite());
        }
    }
}
