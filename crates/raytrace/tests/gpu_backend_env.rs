//! `WGPU_BACKEND` chooses the graphics API of every GPU path tracer, as it does for the
//! rasterizer. This is the only test of its binary, because it changes the environment.

#![cfg(feature = "gpu")]

use rust_motion_raytrace::gpu::bvh::{AccelBackend, GpuBvhSession};
use rust_motion_raytrace::gpu::{GpuError, GpuPreset, GpuSession};

#[test]
fn every_gpu_tracer_looks_only_at_the_apis_that_wgpu_backend_names() {
    // No native program has an adapter of the browser's API.
    std::env::set_var("WGPU_BACKEND", "webgpu");

    let bvh = GpuBvhSession::new(AccelBackend::GpuBvh);
    assert!(
        matches!(bvh, Err(GpuError::NoAdapter)),
        "gpu-bvh found an adapter anyway: {:?}",
        bvh.map(|session| session.adapter)
    );
    for preset in [
        GpuPreset::Jelly,
        GpuPreset::Glass,
        GpuPreset::Cluster,
        GpuPreset::Creature,
    ] {
        match GpuSession::for_preset(preset) {
            Err(GpuError::NoAdapter) => {}
            Err(error) => panic!("{preset:?}: {error}"),
            Ok(session) => panic!("{preset:?} found {} anyway", session.adapter()),
        }
    }
}
