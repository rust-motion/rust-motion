//! Determinism and golden tests for the CPU path tracer.

mod common;

use rust_motion_raytrace::{render_artwork, SampleOverrides, Tier};

const WIDTH: usize = 16;
const HEIGHT: usize = 20;
const SPP: u32 = 2;
const DEPTH: u32 = 2;
const SEED: u32 = 7;

fn render_with_threads(threads: usize) -> Vec<u8> {
    let artwork = common::hearts_document_artwork();
    let overrides = SampleOverrides {
        spp: Some(SPP),
        depth: Some(DEPTH),
        width: Some(WIDTH),
        height: Some(HEIGHT),
        ..SampleOverrides::default()
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
        .install(|| render_artwork(&artwork, Tier::Final, Some(SEED), overrides).rgb)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[test]
fn pixels_do_not_depend_on_thread_count_or_order() {
    let one = render_with_threads(1);
    let four = render_with_threads(4);
    let again = render_with_threads(4);
    assert_eq!(one, four);
    assert_eq!(four, again);
}

#[test]
fn small_hearts_frame_matches_its_golden_digest() {
    let rgb = render_with_threads(1);
    assert_eq!(rgb.len(), WIDTH * HEIGHT * 3);
    // Golden digest of the 16x20, 2 spp, depth 2 hearts frame. A renderer change that
    // alters pixels updates this constant in the same pull request.
    assert_eq!(
        format!("{:016x}", fnv1a(&rgb)),
        "5e377ff68d49d171",
        "pixel digest changed"
    );
}
