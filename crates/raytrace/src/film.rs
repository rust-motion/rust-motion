//! Path-traced samples before they are developed, so that several traces, such as the moments
//! of an open shutter, add up to one picture.

use crate::denoise::denoise_sums;
use crate::math::{v3, V3};
use crate::post::{develop, Grade};

/// The samples of a picture, summed per pixel.
#[derive(Debug, Clone)]
pub struct Film {
    width: usize,
    height: usize,
    /// Radiance summed per pixel, and in `w` the number of samples in the sum.
    color: Vec<[f32; 4]>,
    guides: Option<Guides>,
}

/// What the denoiser is guided by, which only the GPU backends trace: sums like the colour.
#[derive(Debug, Clone)]
pub(crate) struct Guides {
    /// Albedo and depth.
    pub albedo_depth: Vec<[f32; 4]>,
    /// Normal and squared luminance.
    pub normal_luma2: Vec<[f32; 4]>,
}

impl Film {
    pub(crate) fn new(
        width: usize,
        height: usize,
        color: Vec<[f32; 4]>,
        guides: Option<Guides>,
    ) -> Self {
        debug_assert_eq!(color.len(), width * height);
        Self {
            width,
            height,
            color,
            guides,
        }
    }

    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// The mean number of samples that a pixel took.
    #[must_use]
    pub fn mean_spp(&self) -> f64 {
        let total: f64 = self.color.iter().map(|c| f64::from(c[3])).sum();
        total / self.color.len().max(1) as f64
    }

    /// Adds the samples of `other`. The result can be denoised only if both films could.
    ///
    /// # Panics
    ///
    /// The films are of different sizes.
    pub fn add(&mut self, other: &Film) {
        assert_eq!(
            (self.width, self.height),
            (other.width, other.height),
            "films of one size add up"
        );
        add_sums(&mut self.color, &other.color);
        match (&mut self.guides, &other.guides) {
            (Some(mine), Some(theirs)) => {
                add_sums(&mut mine.albedo_depth, &theirs.albedo_depth);
                add_sums(&mut mine.normal_luma2, &theirs.normal_luma2);
            }
            _ => self.guides = None,
        }
    }

    /// The mean radiance of every pixel. `denoise` removes noise with the edge-avoiding filter;
    /// it does nothing to a film without guides, such as one traced on the CPU.
    #[must_use]
    pub fn linear(&self, denoise: bool) -> Vec<V3> {
        if let Some(guides) = self.guides.as_ref().filter(|_| denoise) {
            let clean = denoise_sums(
                &self.color,
                &guides.albedo_depth,
                &guides.normal_luma2,
                self.width,
                self.height,
                |i| self.color[i][3],
                true,
            );
            return clean.into_iter().map(|c| v3(c[0], c[1], c[2])).collect();
        }
        self.color
            .iter()
            .map(|c| {
                // Divided, not multiplied by the reciprocal: the CPU reference divides.
                let samples = c[3].max(1.0);
                let mean = |sum: f32| {
                    if sum.is_finite() {
                        (sum / samples).max(0.0)
                    } else {
                        0.0
                    }
                };
                v3(mean(c[0]), mean(c[1]), mean(c[2]))
            })
            .collect()
    }

    /// [`Film::linear`] developed to row-major RGB8.
    #[must_use]
    pub fn develop(&self, grade: &Grade, denoise: bool) -> Vec<u8> {
        develop(&self.linear(denoise), self.width, self.height, grade)
    }
}

fn add_sums(into: &mut [[f32; 4]], from: &[[f32; 4]]) {
    for (into, from) in into.iter_mut().zip(from) {
        for (a, b) in into.iter_mut().zip(from) {
            *a += b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(sum: f32, samples: f32) -> Film {
        Film::new(2, 1, vec![[sum, sum, sum, samples]; 2], None)
    }

    #[test]
    fn added_films_weigh_every_sample_alike() {
        // 4 samples of 1.0 and 12 samples of 0.0.
        let mut film = flat(4.0, 4.0);
        film.add(&flat(0.0, 12.0));
        assert_eq!(film.mean_spp(), 16.0);
        assert!(film
            .linear(false)
            .iter()
            .all(|p| *p == v3(0.25, 0.25, 0.25)));
    }

    #[test]
    fn a_pixel_is_the_mean_of_its_own_samples() {
        let color = vec![[8.0, 8.0, 8.0, 16.0], [8.0, 8.0, 8.0, 32.0]];
        let linear = Film::new(2, 1, color, None).linear(false);
        assert_eq!(linear, vec![v3(0.5, 0.5, 0.5), v3(0.25, 0.25, 0.25)]);
    }

    #[test]
    fn a_broken_sample_is_black_rather_than_spreading() {
        let color = vec![[f32::NAN, f32::INFINITY, -1.0, 1.0], [0.0; 4]];
        let linear = Film::new(2, 1, color, None).linear(false);
        assert_eq!(linear, vec![V3::ZERO; 2]);
    }

    #[test]
    #[should_panic(expected = "size")]
    fn films_of_different_sizes_do_not_add() {
        flat(1.0, 1.0).add(&Film::new(1, 1, vec![[0.0; 4]], None));
    }
}
