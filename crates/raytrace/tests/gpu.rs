//! GPU SDF preset tests. They run on a hardware adapter when one exists and report skip (return)
//! when the machine has no adapter, matching the repository's GPU test policy.

#![cfg(feature = "gpu")]

use rust_motion_raytrace::gpu::{self, GpuError, GpuPreset, GpuRenderOptions};
use rust_motion_raytrace::ToneMap;

fn tiny(spp: u32, denoise: bool) -> GpuRenderOptions {
    GpuRenderOptions {
        width: 12,
        height: 15,
        spp,
        seed: 7,
        exposure: 1.0,
        denoise,
        tonemap: ToneMap::Neutral,
    }
}

#[test]
fn gpu_presets_render_and_repeat_deterministically() {
    for preset in [
        GpuPreset::Jelly,
        GpuPreset::Glass,
        GpuPreset::Cluster,
        GpuPreset::Creature,
    ] {
        let options = GpuRenderOptions {
            seed: if matches!(preset, GpuPreset::Jelly | GpuPreset::Glass) {
                7
            } else {
                1
            },
            ..tiny(2, false)
        };
        let first = match gpu::render(preset, &options) {
            Ok(rendered) => rendered,
            Err(GpuError::NoAdapter) => return,
            Err(error) => panic!("{preset:?}: {error}"),
        };
        assert_eq!(first.width, 12);
        assert_eq!(first.height, 15);
        assert_eq!(first.max_spp, 2);
        assert_eq!(first.rgb.len(), 12 * 15 * 3);
        assert!(first.rgb.as_chunks::<3>().0.iter().any(|p| *p != [0, 0, 0]));
        let second = gpu::render(preset, &options).expect("second render");
        assert_eq!(
            first.rgb, second.rgb,
            "same GPU and settings give same bytes"
        );
    }
}

#[test]
fn gpu_denoise_is_rejected_for_jelly_and_glass() {
    let error = gpu::render(GpuPreset::Jelly, &tiny(1, true)).unwrap_err();
    assert!(matches!(error, GpuError::Unsupported(_)), "{error}");
    let error = gpu::render(GpuPreset::Glass, &tiny(1, true)).unwrap_err();
    assert!(matches!(error, GpuError::Unsupported(_)), "{error}");
}

#[test]
fn gpu_toy_denoise_runs() {
    let options = GpuRenderOptions {
        seed: 1,
        ..tiny(2, true)
    };
    match gpu::render(GpuPreset::Cluster, &options) {
        Ok(rendered) => {
            assert!(rendered.denoised);
            assert_eq!(rendered.rgb.len(), 12 * 15 * 3);
        }
        Err(GpuError::NoAdapter) => {}
        Err(error) => panic!("cluster denoise: {error}"),
    }
}
