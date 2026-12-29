//! Equirectangular environment maps, sampled in proportion to the light they give.
//!
//! +Z is up. The top row of the image is the zenith, the middle column looks along +Y and
//! columns to the right of it turn toward +X.
//!
//! Sampling is the usual two-dimensional inversion: a row is drawn from the sum of its texels,
//! weighted by the solid angle they cover, then a column inside it. A texel's weight is the mean
//! of the filtered map over its cell.

use crate::math::{v3, PI, V3};
use std::path::Path;

/// An image file wider or taller than this is refused before it is decoded.
const MAX_SOURCE_SIDE: u32 = 8192;

/// Larger maps are box filtered down to at most this size.
const MAX_WIDTH: usize = 2048;
const MAX_HEIGHT: usize = 1024;

/// Brighter texels are clamped to this, which is above the sun and keeps every sum finite.
const MAX_TEXEL: f32 = 1e10;

/// Why an environment map could not be loaded.
#[derive(Debug, thiserror::Error)]
pub enum EnvMapError {
    #[error("cannot read environment map {path}: {source}")]
    Read {
        path: String,
        source: image::ImageError,
    },
    #[error("an environment map needs {expected} texels, got {actual}")]
    Size { expected: usize, actual: usize },
    #[error("environment map texel {0} is negative or not finite")]
    Texel(usize),
}

/// An image of the light arriving from every direction.
#[derive(Debug, Clone)]
pub struct EnvMap {
    width: usize,
    height: usize,
    texels: Vec<V3>,
    /// Cumulative weight of the rows above each row, scaled to end at 1. `height + 1` long.
    rows: Vec<f32>,
    /// Cumulative weight of each row's texels, scaled to end at 1. `width + 1` per row.
    columns: Vec<f32>,
    /// Hash of the size and texels, for change detection.
    fingerprint: u64,
    /// Factor on every texel.
    pub intensity: f32,
    /// Turns the environment counter-clockwise about +Z, in radians.
    pub rotation: f32,
}

/// The index of the interval of a cumulative table that contains `u`, and the position of `u`
/// inside it.
fn invert(cdf: &[f32], u: f32) -> (usize, f32) {
    let mut i = cdf.partition_point(|&c| c <= u).saturating_sub(1);
    i = i.min(cdf.len() - 2);
    let span = cdf[i + 1] - cdf[i];
    let inside = if span > 0.0 {
        ((u - cdf[i]) / span).clamp(0.0, 0.999_999)
    } else {
        0.5
    };
    (i, inside)
}

/// Turns weights into a cumulative table ending at 1, and returns their sum.
fn accumulate(weights: impl Iterator<Item = f32>, out: &mut Vec<f32>) -> f32 {
    let start = out.len();
    let mut sum = 0.0f64;
    out.push(0.0);
    let values: Vec<f32> = weights.collect();
    let total: f64 = values.iter().map(|&w| f64::from(w)).sum();
    for &w in &values {
        sum += f64::from(w);
        out.push(if total > 0.0 {
            (sum / total) as f32
        } else {
            0.0
        });
    }
    if total > 0.0 {
        let last = out.len() - 1;
        out[last] = 1.0;
    }
    debug_assert_eq!(out.len() - start, values.len() + 1);
    total as f32
}

impl EnvMap {
    /// Builds a map from linear RGB texels, row by row from the zenith.
    pub fn new(width: usize, height: usize, texels: Vec<V3>) -> Result<EnvMap, EnvMapError> {
        let expected = width.saturating_mul(height);
        if expected == 0 || texels.len() != expected {
            return Err(EnvMapError::Size {
                expected,
                actual: texels.len(),
            });
        }
        if let Some(bad) = texels
            .iter()
            .position(|t| !(t.x >= 0.0 && t.y >= 0.0 && t.z >= 0.0 && t.max_comp().is_finite()))
        {
            return Err(EnvMapError::Texel(bad));
        }
        let texels = texels
            .into_iter()
            .map(|t| v3(t.x.min(MAX_TEXEL), t.y.min(MAX_TEXEL), t.z.min(MAX_TEXEL)))
            .collect();
        let (width, height, texels) = shrink(width, height, texels);
        let mut columns = Vec::with_capacity(height * (width + 1));
        let mut row_weights = Vec::with_capacity(height);
        for y in 0..height {
            let sin_theta = libm::sinf((y as f32 + 0.5) / height as f32 * PI);
            let sum = accumulate(
                (0..width).map(|x| cell_luminance(&texels, width, height, x, y)),
                &mut columns,
            );
            row_weights.push(sum * sin_theta);
        }
        let mut rows = Vec::with_capacity(height + 1);
        accumulate(row_weights.into_iter(), &mut rows);
        let words = [width as u32, height as u32].into_iter().chain(
            texels
                .iter()
                .flat_map(|t| [t.x.to_bits(), t.y.to_bits(), t.z.to_bits()]),
        );
        let fingerprint = words.fold(0xcbf2_9ce4_8422_2325u64, |hash, word| {
            (hash ^ u64::from(word)).wrapping_mul(0x0000_0100_0000_01b3)
        });
        Ok(EnvMap {
            width,
            height,
            texels,
            rows,
            columns,
            fingerprint,
            intensity: 1.0,
            rotation: 0.0,
        })
    }

    /// Loads a Radiance `.hdr` map (linear), or a PNG or JPEG (decoded from sRGB), of at most
    /// 8192 pixels a side.
    pub fn load(path: &Path) -> Result<EnvMap, EnvMapError> {
        let read = |source| EnvMapError::Read {
            path: path.display().to_string(),
            source,
        };
        let mut reader = image::ImageReader::open(path)
            .and_then(|r| r.with_guessed_format())
            .map_err(|e| read(image::ImageError::IoError(e)))?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_SOURCE_SIDE);
        limits.max_image_height = Some(MAX_SOURCE_SIDE);
        reader.limits(limits);
        let image = reader.decode().map_err(read)?;
        let linear = matches!(
            image.color(),
            image::ColorType::Rgb32F | image::ColorType::Rgba32F
        );
        let rgb = image.into_rgb32f();
        let decode = |c: f32| {
            if linear {
                c.max(0.0)
            } else if c <= 0.040_45 {
                c / 12.92
            } else {
                libm::powf((c + 0.055) / 1.055, 2.4)
            }
        };
        let (width, height) = (rgb.width() as usize, rgb.height() as usize);
        let texels = rgb
            .pixels()
            .map(|p| v3(decode(p[0]), decode(p[1]), decode(p[2])))
            .collect();
        EnvMap::new(width, height, texels)
    }

    /// Image size after any down-filtering.
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Whether the map gives any light to sample.
    pub(crate) fn has_light(&self) -> bool {
        self.intensity > 0.0 && self.rows.last().is_some_and(|&c| c > 0.0)
    }

    pub(crate) fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// Texels and the two sampling tables, for upload to the GPU.
    #[cfg(feature = "gpu")]
    pub(crate) fn tables(&self) -> (&[V3], &[f32], &[f32]) {
        (&self.texels, &self.rows, &self.columns)
    }

    /// Image coordinates of a unit direction.
    fn coords(&self, d: V3) -> (f32, f32) {
        let around = libm::atan2f(d.x, d.y) + self.rotation;
        let u = 0.5 + around / (2.0 * PI);
        let v = libm::acosf(d.z.clamp(-1.0, 1.0)) / PI;
        (u - u.floor(), v.clamp(0.0, 1.0))
    }

    fn texel(&self, x: isize, y: isize) -> V3 {
        let x = x.rem_euclid(self.width as isize) as usize;
        let y = y.clamp(0, self.height as isize - 1) as usize;
        self.texels[y * self.width + x]
    }

    /// Radiance arriving from direction `d`, bilinearly filtered.
    pub fn radiance(&self, d: V3) -> V3 {
        let (u, v) = self.coords(d);
        let x = u * self.width as f32 - 0.5;
        let y = v * self.height as f32 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (tx, ty) = (x - x0, y - y0);
        let (x0, y0) = (x0 as isize, y0 as isize);
        let top = self.texel(x0, y0).lerp(self.texel(x0 + 1, y0), tx);
        let bottom = self.texel(x0, y0 + 1).lerp(self.texel(x0 + 1, y0 + 1), tx);
        top.lerp(bottom, ty) * self.intensity
    }

    /// Solid-angle density of a texel drawn at image height `v`.
    fn density(&self, x: usize, y: usize, v: f32) -> f32 {
        let at = y * (self.width + 1) + x;
        let p = (self.rows[y + 1] - self.rows[y]) * (self.columns[at + 1] - self.columns[at]);
        let sin_theta = libm::sinf(v * PI);
        if sin_theta <= 1e-6 {
            return 0.0;
        }
        p * (self.width * self.height) as f32 / (2.0 * PI * PI * sin_theta)
    }

    /// The solid-angle density [`EnvMap::sample`] has for direction `d`.
    pub fn pdf(&self, d: V3) -> f32 {
        if !self.has_light() {
            return 0.0;
        }
        let (u, v) = self.coords(d);
        let x = ((u * self.width as f32) as usize).min(self.width - 1);
        let y = ((v * self.height as f32) as usize).min(self.height - 1);
        self.density(x, y, v)
    }

    /// Draws a direction in proportion to the light from it, with its solid-angle density.
    pub fn sample(&self, u1: f32, u2: f32) -> Option<(V3, f32)> {
        if !self.has_light() {
            return None;
        }
        let (y, ty) = invert(&self.rows, u1);
        let row = &self.columns[y * (self.width + 1)..(y + 1) * (self.width + 1)];
        let (x, tx) = invert(row, u2);
        let u = (x as f32 + tx) / self.width as f32;
        let v = (y as f32 + ty) / self.height as f32;
        let pdf = self.density(x, y, v);
        if pdf <= 0.0 {
            return None;
        }
        let around = (u - 0.5) * 2.0 * PI - self.rotation;
        let theta = v * PI;
        let st = libm::sinf(theta);
        let d = v3(
            st * libm::sinf(around),
            st * libm::cosf(around),
            libm::cosf(theta),
        );
        Some((d, pdf))
    }
}

/// The mean luminance of the bilinearly filtered map over one texel's cell. Weighting by this
/// rather than by the texel alone keeps the sampling density close to the radiance next to
/// bright texels, so their borders do not speckle.
fn cell_luminance(texels: &[V3], width: usize, height: usize, x: usize, y: usize) -> f32 {
    const KERNEL: [f32; 3] = [0.125, 0.75, 0.125];
    let mut sum = 0.0;
    for (dy, wy) in KERNEL.iter().enumerate() {
        let row = (y + dy).saturating_sub(1).min(height - 1);
        for (dx, wx) in KERNEL.iter().enumerate() {
            let column = (x + width + dx - 1) % width;
            sum += wx * wy * texels[row * width + column].lum();
        }
    }
    sum
}

/// Box filters an oversized map by the smallest whole factor that fits it.
fn shrink(width: usize, height: usize, texels: Vec<V3>) -> (usize, usize, Vec<V3>) {
    let factor = width.div_ceil(MAX_WIDTH).max(height.div_ceil(MAX_HEIGHT));
    if factor <= 1 {
        return (width, height, texels);
    }
    let (w, h) = (width.div_ceil(factor), height.div_ceil(factor));
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let mut sum = V3::ZERO;
            let mut count = 0.0f32;
            for sy in (y * factor)..((y + 1) * factor).min(height) {
                for sx in (x * factor)..((x + 1) * factor).min(width) {
                    sum += texels[sy * width + sx];
                    count += 1.0;
                }
            }
            out.push(sum * (1.0 / count));
        }
    }
    (w, h, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dim sky with one bright patch, up and to the side.
    fn patch() -> EnvMap {
        let (w, h) = (64, 32);
        let texels = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                if (40..48).contains(&x) && (8..12).contains(&y) {
                    v3(20.0, 18.0, 15.0)
                } else {
                    V3::splat(0.1)
                }
            })
            .collect();
        EnvMap::new(w, h, texels).expect("valid")
    }

    #[test]
    fn directions_follow_the_documented_orientation() {
        let (w, h) = (8, 4);
        let texels = (0..w * h)
            .map(|i| v3((i % w) as f32, (i / w) as f32, 1.0))
            .collect();
        let map = EnvMap::new(w, h, texels).expect("valid");
        // Zenith is the top row, +Y the middle column, +X to the right of it.
        assert!(map.radiance(v3(0.0, 0.0, 1.0)).y < 0.01);
        assert!(map.radiance(v3(0.0, 0.0, -1.0)).y > 2.9);
        assert!((map.radiance(v3(0.0, 1.0, 0.0)).x - 3.5).abs() < 1e-4);
        assert!((map.radiance(v3(1.0, 0.0, 0.0)).x - 5.5).abs() < 1e-4);
        let mut turned = map;
        turned.rotation = 0.5 * PI;
        // A quarter turn counter-clockwise carries the +Y column to -X.
        assert!((turned.radiance(v3(-1.0, 0.0, 0.0)).x - 3.5).abs() < 1e-4);
    }

    #[test]
    fn importance_sampling_integrates_the_map() {
        let map = patch();
        // Quadrature of the filtered radiance over the sphere.
        let (nt, np) = (400, 800);
        let mut expected = 0.0f64;
        for i in 0..nt {
            let theta = (i as f32 + 0.5) / nt as f32 * PI;
            for j in 0..np {
                let phi = (j as f32 + 0.5) / np as f32 * 2.0 * PI;
                let d = v3(
                    theta.sin() * phi.cos(),
                    theta.sin() * phi.sin(),
                    theta.cos(),
                );
                expected += f64::from(map.radiance(d).x * theta.sin());
            }
        }
        expected *= f64::from(PI / nt as f32) * f64::from(2.0 * PI / np as f32);
        let n = 1024;
        let mut got = 0.0f64;
        let mut solid_angle = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let u = |k: i32| (k as f32 + 0.5) / n as f32;
                let (d, pdf) = map.sample(u(i), u(j)).expect("has light");
                assert!(
                    (map.pdf(d) - pdf).abs() < 0.02 * pdf,
                    "{} {pdf}",
                    map.pdf(d)
                );
                got += f64::from(map.radiance(d).x / pdf);
                solid_angle += f64::from(1.0 / pdf);
            }
        }
        let count = f64::from(n * n);
        let (got, solid_angle) = (got / count, solid_angle / count);
        assert!(
            (got - expected).abs() < 0.01 * expected,
            "{got} against {expected}"
        );
        assert!(
            (solid_angle - 4.0 * f64::from(PI)).abs() < 0.2,
            "{solid_angle}"
        );
    }

    #[test]
    fn oversized_maps_are_filtered_down_without_changing_their_mean() {
        let map = EnvMap::new(4096, 2, vec![V3::splat(0.5); 8192]).expect("valid");
        assert_eq!(map.size(), (2048, 1));
        assert!((map.radiance(v3(0.0, 1.0, 0.0)).x - 0.5).abs() < 1e-6);
    }

    #[test]
    fn bad_input_is_rejected() {
        assert!(matches!(
            EnvMap::new(2, 2, vec![V3::ZERO; 3]),
            Err(EnvMapError::Size { .. })
        ));
        assert!(matches!(
            EnvMap::new(1, 1, vec![v3(f32::NAN, 0.0, 0.0)]),
            Err(EnvMapError::Texel(0))
        ));
    }

    #[test]
    fn a_radiance_file_round_trips_with_values_above_one() {
        let path = std::env::temp_dir().join(format!("rm-envmap-{}.hdr", std::process::id()));
        let pixels = vec![image::Rgb([4.0f32, 2.0, 0.5]); 4];
        let file = std::fs::File::create(&path).expect("create");
        image::codecs::hdr::HdrEncoder::new(file)
            .encode(&pixels, 2, 2)
            .expect("encode");
        let map = EnvMap::load(&path).expect("load");
        std::fs::remove_file(&path).ok();
        let c = map.radiance(v3(0.0, 1.0, 0.0));
        assert!(
            (c.x - 4.0).abs() < 0.05 && (c.z - 0.5).abs() < 0.05,
            "{c:?}"
        );
    }
}
