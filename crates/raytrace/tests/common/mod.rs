//! Shared fixtures for `rust-motion-raytrace` integration tests.

#![allow(dead_code)]

use rust_motion_raytrace::{art, parse_document, Artwork};

pub const HEARTS_DOC: &str = include_str!("../../../../examples/3d/hearts.json");

/// The checked-in M1 hearts document resolved to an artwork.
pub fn hearts_document_artwork() -> Artwork {
    parse_document(HEARTS_DOC)
        .expect("checked-in hearts document is valid")
        .resolve()
        .artwork
}

/// The built-in hearts artwork, the prototype reference the document must reproduce.
pub fn hearts_builtin_artwork() -> Artwork {
    art::hearts()
}
