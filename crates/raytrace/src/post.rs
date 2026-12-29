//! Exposure, soft bloom, tone mapping (Khronos PBR Neutral or Blender 4.x AgX / AgX Punchy),
//! sRGB encoding with fixed-pattern dither.

use crate::math::{v3, V3};
use crate::rng::unit;

/// Tone-mapping curve applied at the end of frame development.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToneMap {
    /// Khronos PBR Neutral (default; matches the reference artwork digests).
    #[default]
    Neutral,
    /// Blender 4.x AgX (Troy Sobotka primaries inset/outset + Benjamin Wrensch sigmoid fit).
    Agx,
    /// Blender 4.x AgX with the Punchy look (stronger contrast and saturation).
    AgxPunchy,
    /// No curve: values above one are clipped and colours stay as they are, as the preview
    /// renderer draws them.
    Standard,
}

impl ToneMap {
    pub fn name(self) -> &'static str {
        match self {
            ToneMap::Neutral => "neutral",
            ToneMap::Agx => "agx",
            ToneMap::AgxPunchy => "agx_punchy",
            ToneMap::Standard => "standard",
        }
    }
}

pub struct Grade {
    pub exposure: f32,
    pub bloom: f32,
    pub vignette: f32,
    pub saturation: f32,
    pub tonemap: ToneMap,
}

/// AgX inset matrix (linear sRGB/Rec.709 -> inset working space).
const AGX_INSET: [[f32; 3]; 3] = [
    [0.842_479_06, 0.078_433_6, 0.079_223_75],
    [0.042_328_24, 0.878_468_6, 0.079_166_13],
    [0.042_375_655, 0.078_433_6, 0.879_143],
];

/// Exact inverse of [`AGX_INSET`] (outset back to linear sRGB/Rec.709).
const AGX_OUTSET: [[f32; 3]; 3] = [
    [1.196_879, -0.098_020_88, -0.099_029_75],
    [-0.052_896_85, 1.151_903_1, -0.098_961_18],
    [-0.052_971_635, -0.098_043_45, 1.151_073_7],
];

#[inline]
fn mul3(m: &[[f32; 3]; 3], c: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * c[0] + m[0][1] * c[1] + m[0][2] * c[2],
        m[1][0] * c[0] + m[1][1] * c[1] + m[1][2] * c[2],
        m[2][0] * c[0] + m[2][1] * c[1] + m[2][2] * c[2],
    ]
}

#[inline]
fn agx_contrast(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
        - 0.002_32
}

/// Minimal closed-form AgX tone map (Troy Sobotka / Blender 4.x), returning linear Rec.709 in
/// `[0, 1]`. Uses `libm` only so CPU output remains deterministic across platforms.
pub fn agx_map(rgb: [f32; 3], punchy: bool) -> [f32; 3] {
    const MIN_EV: f32 = -12.473_93;
    const MAX_EV: f32 = 4.026_069;
    let clamped = rgb.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 });
    let mut v = mul3(&AGX_INSET, clamped);
    for ch in &mut v {
        let log_v = libm::log2f((*ch).max(1e-10));
        let norm = ((log_v - MIN_EV) / (MAX_EV - MIN_EV)).clamp(0.0, 1.0);
        *ch = agx_contrast(norm).clamp(0.0, 1.0);
    }
    if punchy {
        // Blender's AgX Punchy look (power 1.35, saturation 1.4 in display-log space).
        let luma = 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
        for ch in &mut v {
            let p = libm::powf((*ch).max(0.0), 1.35);
            let s = luma + 1.4 * (p - luma);
            *ch = s.clamp(0.0, 1.0);
        }
    }
    let out = mul3(&AGX_OUTSET, v);
    // Outset operates in the 2.2-encoded AgX display space; linearize back to linear Rec.709.
    out.map(|ch| libm::powf(ch.clamp(0.0, 1.0), 2.2))
}

/// Khronos PBR Neutral tone mapper.
///
/// Ported to Rust from `PBR_Neutral/pbrNeutral.glsl` in
/// <https://github.com/KhronosGroup/ToneMapping>.
/// Copyright 2024 The Khronos Group, Inc. Licensed under the Apache License, Version 2.0
/// (<http://www.apache.org/licenses/LICENSE-2.0>).
/// Changed from the original: translated from GLSL, with the desaturation constant written inline.
fn neutral(mut c: V3) -> V3 {
    let start = 0.8 - 0.04;
    let x = c.x.min(c.y).min(c.z);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    c = c - V3::splat(offset);
    let peak = c.max_comp();
    if peak < start {
        return c;
    }
    let d = 1.0 - start;
    let new_peak = 1.0 - d * d / (peak + d - start);
    c *= new_peak / peak;
    let g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0);
    c.lerp(V3::splat(new_peak), g)
}

fn blur(src: &[V3], w: usize, h: usize, sigma: f32) -> Vec<V3> {
    let r = (sigma * 2.5) as isize;
    let k: Vec<f32> = (-r..=r)
        .map(|i| libm::expf(-((i * i) as f32) / (2.0 * sigma * sigma)))
        .collect();
    let norm: f32 = k.iter().sum();
    let pass = |src: &[V3], dx: isize, dy: isize| {
        let mut out = vec![V3::ZERO; w * h];
        for y in 0..h as isize {
            for x in 0..w as isize {
                let mut s = V3::ZERO;
                for i in -r..=r {
                    let px = (x + i * dx).clamp(0, w as isize - 1);
                    let py = (y + i * dy).clamp(0, h as isize - 1);
                    s += src[(py * w as isize + px) as usize] * k[(i + r) as usize];
                }
                out[(y * w as isize + x) as usize] = s / norm;
            }
        }
        out
    };
    pass(&pass(src, 1, 0), 0, 1)
}

/// Develops linear radiance into sRGB8 pixels (row-major, top-left origin).
pub fn develop(img: &[V3], w: usize, h: usize, g: &Grade) -> Vec<u8> {
    let exposed: Vec<V3> = img.iter().map(|&c| c * g.exposure).collect();
    let bright: Vec<V3> = exposed
        .iter()
        .map(|&c| {
            let l = c.lum();
            if l > 1.1 {
                c * (((l - 1.1) / l).min(1.0) * (4.0 / l.max(4.0)))
            } else {
                V3::ZERO
            }
        })
        .collect();
    let glow = if g.bloom > 0.0 {
        blur(&bright, w, h, w as f32 * 0.006)
    } else {
        vec![V3::ZERO; w * h]
    };
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut c = exposed[i] + glow[i] * g.bloom;
            let dx = (x as f32 + 0.5) / w as f32 - 0.5;
            let dy = (y as f32 + 0.5) / h as f32 - 0.5;
            c *= 1.0 - g.vignette * (dx * dx + dy * dy) * 2.0;
            c = match g.tonemap {
                ToneMap::Neutral => neutral(c),
                ToneMap::Agx => {
                    let m = agx_map([c.x, c.y, c.z], false);
                    v3(m[0], m[1], m[2])
                }
                ToneMap::AgxPunchy => {
                    let m = agx_map([c.x, c.y, c.z], true);
                    v3(m[0], m[1], m[2])
                }
                // Clipped by the encoding below.
                ToneMap::Standard => c,
            };
            let l = c.lum();
            c = V3::splat(l).lerp(c, g.saturation);
            let enc = |v: f32| {
                let v = v.clamp(0.0, 1.0);
                if v <= 0.003_130_8 {
                    v * 12.92
                } else {
                    1.055 * libm::powf(v, 1.0 / 2.4) - 0.055
                }
            };
            let d = v3(
                unit(11, i as u32) - unit(12, i as u32),
                unit(13, i as u32) - unit(14, i as u32),
                unit(15, i as u32) - unit(16, i as u32),
            );
            for (v, n) in [(c.x, d.x), (c.y, d.y), (c.z, d.z)] {
                out.push((enc(v) * 255.0 + 0.5 + n * 0.7).clamp(0.0, 255.0) as u8);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agx_matrices_are_inverses_and_preserve_neutral_ramps() {
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0.0_f32;
                for k in 0..3 {
                    sum += AGX_INSET[i][k] * AGX_OUTSET[k][j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (sum - want).abs() < 1e-4,
                    "product[{i}][{j}] = {sum}, want {want}"
                );
            }
        }
        let mut prev = -1.0_f32;
        for v in [0.0_f32, 0.05, 0.18, 0.5, 1.0, 2.0, 8.0, 16.0] {
            let mapped = agx_map([v, v, v], false);
            assert!(
                mapped[0].is_finite() && mapped[0] >= prev,
                "v={v} -> {mapped:?}"
            );
            assert!((mapped[0] - mapped[1]).abs() < 1e-3);
            assert!((mapped[1] - mapped[2]).abs() < 1e-3);
            prev = mapped[0];
        }
        let punchy = agx_map([2.5, 0.15, 0.05], true);
        let base = agx_map([2.5, 0.15, 0.05], false);
        assert!(punchy[0] > 0.0 && base[0] > 0.0);
        // AgX smoothly rolls off bright saturated colors instead of clipping hard to (1, 0, 0).
        assert!(base[1] > 0.05 && base[0] < 0.99);
    }
}
