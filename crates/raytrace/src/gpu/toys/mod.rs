//! Headless wgpu driver for the flower-cluster and toy-creature SDF scenes.

pub mod cluster;
pub mod creature;
pub mod gpu;
pub mod math;
pub mod post;
pub mod props;
pub mod scene;

use crate::gpu::{GpuError, GpuPreset, GpuRenderOptions, GpuRendered};

pub(super) fn render(
    preset: GpuPreset,
    options: &GpuRenderOptions,
) -> Result<GpuRendered, GpuError> {
    let width = options.width.clamp(1, 16_384) as u32;
    let height = options.height.clamp(1, 16_384) as u32;
    let mut scene = match preset {
        GpuPreset::Cluster => cluster::scene(),
        GpuPreset::Creature => creature::scene(),
        _ => unreachable!("only cluster and creature reach this module"),
    };
    scene.exposure *= options.exposure;
    let session = gpu::Gpu::new()?;
    Ok(render_with_session(
        &session,
        &scene,
        width,
        height,
        options.spp,
        options.seed,
        options.denoise,
        options.tonemap,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_with_session(
    session: &gpu::Gpu,
    scene: &scene::Scene,
    width: u32,
    height: u32,
    spp: u32,
    seed: u32,
    denoise: bool,
    tonemap: crate::post::ToneMap,
) -> GpuRendered {
    let spp = spp.max(1);
    let packed = scene.pack(width, height, seed);
    let mut accum = session.render(&packed, spp);
    if denoise {
        post::denoise(&mut accum, width as usize, height as usize);
    }
    let rgb =
        post::develop_with_tonemap(&accum, width, height, scene.exposure, scene.bloom, tonemap);
    GpuRendered {
        rgb,
        width: width as usize,
        height: height as usize,
        max_spp: spp,
        mean_spp: f64::from(spp),
        seed,
        adapter: session.adapter.clone(),
        denoised: denoise,
    }
}
