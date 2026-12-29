//! A `metal-rt` session that renders many scenes, as an animation or a live editor does.
#![cfg(all(target_os = "macos", feature = "metal-rt"))]

mod common;

use common::session_or_skip;

use rust_motion_raytrace::gpu::MetalRtSession;
use rust_motion_raytrace::{art, Tier};

#[test]
fn rebuilding_a_scene_does_not_keep_the_old_ones() {
    let Some(mut session) = session_or_skip("metal-rt", MetalRtSession::new()) else {
        return;
    };
    let device = metal::Device::system_default().expect("the device of the session");
    let art = art::hearts();
    let mut settings = Tier::Sketch.settings(art.width, art.height, art.seed);
    (settings.width, settings.height) = (32, 24);
    let mut rebuild = || {
        session.clear_cache();
        session
            .try_trace_cached(&art.scene, &art.camera, &settings, false)
            .expect("traces");
        device.current_allocated_size()
    };

    // What one scene takes, after the device has made what it keeps for good.
    rebuild();
    let one = rebuild();
    let mut last = one;
    for _ in 0..20 {
        last = rebuild();
    }

    assert!(
        last < one + one / 2,
        "{one} bytes for one scene, {last} after 20 more"
    );
}
