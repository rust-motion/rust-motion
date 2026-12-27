//! Finished artworks built from the path tracer's parametric geometry.

mod hearts;
mod quill;

use crate::post::Grade;
use crate::render::Camera;
use crate::scene::Scene;

/// A ready-to-render 3D artwork: scene, camera, look grade, viewport and content seed.
pub struct Artwork {
    pub scene: Scene,
    pub camera: Camera,
    pub grade: Grade,
    pub width: usize,
    pub height: usize,
    pub seed: u32,
}

pub use hearts::HEART;

/// The `hearts` artwork: an inflated heart path tiled in brick rows in candy colours.
pub fn hearts() -> Artwork {
    hearts::artwork()
}

/// The `quill` artwork: paper quilling built from scrolled paper ribbons and packed coils.
pub fn quill() -> Artwork {
    quill::artwork()
}
