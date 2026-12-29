#![cfg(feature = "gpu")]

use rust_motion_raytrace::art;
use rust_motion_raytrace::gpu::{AccelBackend, GpuBvhSession, GpuError};
use rust_motion_raytrace::render::{self, Settings};

fn mae_and_psnr(a: &[u8], b: &[u8]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut abs_sum = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (f64::from(x) - f64::from(y)) / 255.0;
        abs_sum += d.abs();
        sq_sum += d * d;
    }
    let n = a.len().max(1) as f64;
    let mae = abs_sum / n;
    let mse = (sq_sum / n).max(1e-12);
    let psnr = 10.0 * (1.0 / mse).log10();
    (mae, psnr)
}

#[test]
fn unimplemented_hardware_backends_fail_explicitly() {
    assert!(AccelBackend::GpuBvh.is_available());
    assert_eq!(
        AccelBackend::MetalRt.is_available(),
        cfg!(all(target_os = "macos", feature = "metal-rt"))
    );
    assert!(!AccelBackend::Optix.is_available());
    assert!(matches!(
        GpuBvhSession::new(AccelBackend::MetalRt),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        GpuBvhSession::new(AccelBackend::Optix),
        Err(GpuError::Unsupported(_))
    ));
}

#[test]
fn gpu_bvh_matches_cpu_oracle_on_hearts_and_quill() {
    let session = match GpuBvhSession::new(AccelBackend::GpuBvh) {
        Ok(s) => s,
        Err(GpuError::NoAdapter) => return,
        Err(e) => panic!("failed to init GpuBvhSession: {e}"),
    };

    for (name, art) in [("hearts", art::hearts()), ("quill", art::quill())] {
        let set = Settings {
            width: 108,
            height: 135,
            spp: 64,
            noise: 0.0,
            depth: 6,
            seed: art.seed,
            multi_ggx: false,
            shadow_terminator: 0.0,
            caustics: false,
        };
        let (cpu_lin, _) = render::render(&art.scene, &art.camera, &set);
        let cpu_rgb =
            rust_motion_raytrace::post::develop(&cpu_lin, set.width, set.height, &art.grade);

        let gpu_first = session
            .try_render_scene(&art.scene, &art.camera, &set, &art.grade, false)
            .expect("gpu-bvh render");
        let gpu_second = session
            .try_render_scene(&art.scene, &art.camera, &set, &art.grade, false)
            .expect("gpu-bvh repeat");
        assert_eq!(
            gpu_first.rgb, gpu_second.rgb,
            "{name}: gpu-bvh must repeat deterministically"
        );

        let (mae, psnr) = mae_and_psnr(&cpu_rgb, &gpu_first.rgb);
        eprintln!(
            "{name} gpu-bvh vs cpu oracle (108x135, 64 spp): MAE={mae:.4}, PSNR={psnr:.2} dB"
        );
        assert!(
            mae < 0.045,
            "{name}: GPU BVH diverged from CPU oracle (MAE={mae:.4}, PSNR={psnr:.2} dB)"
        );
        assert!(
            psnr > 24.0,
            "{name}: GPU BVH PSNR too low vs CPU oracle ({psnr:.2} dB)"
        );

        let gpu_dn = session
            .try_render_scene(&art.scene, &art.camera, &set, &art.grade, true)
            .expect("gpu-bvh denoise");
        assert!(gpu_dn.denoised);
        assert_eq!(gpu_dn.rgb.len(), set.width * set.height * 3);
    }
}
