//! Motion blur: a frame of video is not one moment but the time that a shutter is open.

use crate::{Film, Settings};

/// The most moments that one frame is traced at.
pub const MAX_SHUTTER_STEPS: u32 = 64;

/// Moves the noise of one moment away from that of the next.
const SEED_STEP: u32 = 0x9E37_79B9;

/// A shutter that opens at the time of a frame and stays open for a part of the time to the
/// next one.
///
/// A picture through it is the mean of traces at moments spread over that time, which share
/// the samples of a pixel. It blurs whatever a host can place at a time between two frames:
/// the camera, moving nodes, and posed or morphed meshes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shutter {
    open: f32,
    steps: u32,
}

impl Shutter {
    /// A shutter open for `open` of a frame, over 0 and at most 1 (0.5 is the 180 degrees of a
    /// film camera), traced at `steps` moments, 2 to [`MAX_SHUTTER_STEPS`].
    ///
    /// # Errors
    ///
    /// `open` or `steps` is out of range.
    pub fn new(open: f32, steps: u32) -> Result<Self, String> {
        if !(open > 0.0 && open <= 1.0) {
            return Err(format!(
                "invalid 'shutter': {open} is not over 0 and at most 1"
            ));
        }
        if !(2..=MAX_SHUTTER_STEPS).contains(&steps) {
            return Err(format!(
                "invalid 'steps': {steps} is not between 2 and {MAX_SHUTTER_STEPS}"
            ));
        }
        Ok(Self { open, steps })
    }

    /// The part of a frame that the shutter is open for.
    #[must_use]
    pub fn open(&self) -> f32 {
        self.open
    }

    /// How many moments a frame is traced at.
    #[must_use]
    pub fn steps(&self) -> u32 {
        self.steps
    }

    /// The moments of one frame: when each is, in frames after the time of the frame, and the
    /// settings to trace it with.
    ///
    /// Each takes an equal share of `settings.spp`, rounded up and so at least one, with noise
    /// of its own and without a noise threshold, because a pixel that stopped early in one
    /// moment would weigh that moment less. A host holds a moment back where the picture jumps,
    /// as [`crate::Timeline::before_next_cut`] does.
    pub fn moments(&self, settings: &Settings) -> impl Iterator<Item = (f64, Settings)> {
        let base = *settings;
        let count = self.steps;
        let spp = base.spp.max(1).div_ceil(count);
        let open = f64::from(self.open);
        (0..count).map(move |i| {
            let offset = open * (f64::from(i) + 0.5) / f64::from(count);
            let moment = Settings {
                spp,
                noise: 0.0,
                seed: base.seed.wrapping_add(i.wrapping_mul(SEED_STEP)),
                ..base
            };
            (offset, moment)
        })
    }

    /// The film of one frame: `trace` at every moment, added up.
    ///
    /// # Errors
    ///
    /// The first error of `trace`.
    ///
    /// # Panics
    ///
    /// `trace` returns films of different sizes.
    pub fn expose<E>(
        &self,
        settings: &Settings,
        mut trace: impl FnMut(f64, &Settings) -> Result<Film, E>,
    ) -> Result<Film, E> {
        let mut moments = self.moments(settings);
        let (offset, first) = moments.next().expect("at least one moment");
        let mut film = trace(offset, &first)?;
        for (offset, moment) in moments {
            film.add(&trace(offset, &moment)?);
        }
        Ok(film)
    }
}
