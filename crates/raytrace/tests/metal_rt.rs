#![cfg(all(target_os = "macos", feature = "metal-rt"))]

use rust_motion_raytrace::art;
use rust_motion_raytrace::gpu::{AccelBackend, GpuError, MetalRtSession};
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
fn metal_rt_backend_reports_available_and_matches_cpu_oracle() {
    assert!(AccelBackend::MetalRt.is_available());
    let session = match MetalRtSession::new() {
        Ok(s) => s,
        Err(GpuError::NoAdapter | GpuError::Unsupported(_)) => return,
        Err(e) => panic!("failed to init MetalRtSession: {e}"),
    };
    eprintln!("MetalRT adapter: {}", session.adapter);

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
        };
        let (cpu_lin, _) = render::render(&art.scene, &art.camera, &set);
        let cpu_rgb =
            rust_motion_raytrace::post::develop(&cpu_lin, set.width, set.height, &art.grade);

        let rt_first = session.render_scene(&art.scene, &art.camera, &set, &art.grade, false);
        let rt_second = session.render_scene(&art.scene, &art.camera, &set, &art.grade, false);
        assert_eq!(
            rt_first.rgb, rt_second.rgb,
            "{name}: metal-rt must repeat deterministically"
        );

        let (mae, psnr) = mae_and_psnr(&cpu_rgb, &rt_first.rgb);
        eprintln!(
            "{name} metal-rt vs cpu oracle (108x135, 64 spp): MAE={mae:.4}, PSNR={psnr:.2} dB"
        );
        assert!(
            mae < 0.045,
            "{name}: MetalRT diverged from CPU oracle (MAE={mae:.4}, PSNR={psnr:.2} dB)"
        );
        assert!(
            psnr > 24.0,
            "{name}: MetalRT PSNR too low vs CPU oracle ({psnr:.2} dB)"
        );

        let rt_dn = session.render_scene(&art.scene, &art.camera, &set, &art.grade, true);
        assert!(rt_dn.denoised);
        assert_eq!(rt_dn.rgb.len(), set.width * set.height * 3);
    }
}
