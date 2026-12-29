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

/// A GPU session, or `None` when this machine cannot make one: it has no adapter, or no ray
/// tracing for MetalRT. Any other failure, such as a shader that does not compile, fails the
/// test, and so does a missing adapter when `RUST_MOTION_REQUIRE_GPU` is set.
#[cfg(feature = "gpu")]
pub fn session_or_skip<T>(
    what: &str,
    made: Result<T, rust_motion_raytrace::gpu::GpuError>,
) -> Option<T> {
    match made {
        Ok(session) => Some(session),
        Err(
            error @ (rust_motion_raytrace::gpu::GpuError::NoAdapter
            | rust_motion_raytrace::gpu::GpuError::Unsupported(_)),
        ) => {
            assert!(
                !std::env::var("RUST_MOTION_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0"),
                "RUST_MOTION_REQUIRE_GPU is set but {what} cannot run: {error}"
            );
            println!("SKIPPED {what}: {error}");
            None
        }
        Err(error) => panic!("{what}: {error}"),
    }
}
