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
            caustics: false,
        };
        let (cpu_lin, _) = render::render(&art.scene, &art.camera, &set);
        let cpu_rgb =
            rust_motion_raytrace::post::develop(&cpu_lin, set.width, set.height, &art.grade);

        let rt_first = session
            .try_render_scene(&art.scene, &art.camera, &set, &art.grade, false)
            .expect("metal-rt render");
        let rt_second = session
            .try_render_scene(&art.scene, &art.camera, &set, &art.grade, false)
            .expect("metal-rt repeat");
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

        let rt_dn = session
            .try_render_scene(&art.scene, &art.camera, &set, &art.grade, true)
            .expect("metal-rt denoise");
        assert!(rt_dn.denoised);
        assert_eq!(rt_dn.rgb.len(), set.width * set.height * 3);
    }
}

#[test]
fn metal_rt_persistent_cache_reuses_blas_and_tlas_across_frames() {
    let mut session = match MetalRtSession::new() {
        Ok(s) => s,
        Err(GpuError::NoAdapter | GpuError::Unsupported(_)) => return,
        Err(e) => panic!("failed to init MetalRtSession: {e}"),
    };
    let mut art = art::hearts();
    let set = Settings {
        width: 64,
        height: 80,
        spp: 16,
        noise: 0.0,
        depth: 4,
        seed: art.seed,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };

    // Frame 0: initial build (1 BLAS, 1 TLAS, 1 material upload).
    let _f0 = session
        .try_render_scene_cached(&art.scene, &art.camera, &set, &art.grade, false)
        .expect("frame 0");
    assert_eq!(session.stats().blas_rebuilds, 1);
    assert_eq!(session.stats().tlas_rebuilds, 1);
    assert_eq!(session.stats().material_uploads, 1);

    // Frames 1 & 2: camera-only orbit -> ZERO BLAS/TLAS rebuilds, ZERO material uploads!
    let mut cam1 = art.camera;
    cam1.eye.x += 0.8;
    let _f1 = session
        .try_render_scene_cached(&art.scene, &cam1, &set, &art.grade, false)
        .expect("frame 1");
    cam1.eye.x += 0.8;
    let _f2 = session
        .try_render_scene_cached(&art.scene, &cam1, &set, &art.grade, false)
        .expect("frame 2");
    assert_eq!(session.stats().blas_rebuilds, 1);
    assert_eq!(session.stats().tlas_rebuilds, 1);
    assert_eq!(session.stats().material_uploads, 1);
    assert_eq!(session.stats().camera_only_reuses, 2);

    // Frame 3: material edit -> uploads materials only, BLAS & TLAS untouched.
    let mut mat_scene = art::hearts().scene;
    let orig_t = mat_scene.instance_transform(0).unwrap();
    mat_scene.set_instance_transform(
        0,
        rust_motion_raytrace::Affine::srt(
            1.2,
            0.0,
            0.25,
            0.0,
            orig_t.t + rust_motion_raytrace::v3(0.4, 0.0, 0.0),
        ),
    );
    let _f3 = session
        .try_render_scene_cached(&mat_scene, &art.camera, &set, &art.grade, false)
        .expect("frame 3");
    assert_eq!(
        session.stats().blas_rebuilds,
        1,
        "transform-only must keep BLAS resident"
    );
    assert_eq!(
        session.stats().tlas_rebuilds,
        2,
        "transform-only must rebuild TLAS"
    );

    art.camera.eye.x += 0.1;
}
