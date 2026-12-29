//! `Settings::noise` on the GPU backends: a pixel stops once its error estimate is below the
//! threshold, as in the CPU reference.
#![cfg(feature = "gpu")]

mod common;

use common::session_or_skip;

use rust_motion_raytrace::{
    v3, Affine, Artwork, Camera, Environment, Film, Grade, Ground, Material, MeshData,
    SceneBuilder, Settings, Softbox, ToneMap, TraceBackend, Tracer, V3,
};

/// A square standing on a floor under one softbox: flat sky and floor, and a soft shadow.
fn art() -> Artwork {
    let mut builder = SceneBuilder::new();
    let mesh = builder.mesh(MeshData {
        pos: vec![
            v3(-1.0, 0.0, 0.0),
            v3(1.0, 0.0, 0.0),
            v3(1.0, 0.0, 2.0),
            v3(-1.0, 0.0, 2.0),
        ],
        nrm: vec![v3(0.0, -1.0, 0.0); 4],
        uv: Vec::new(),
        uv1: Vec::new(),
        tangent: Vec::new(),
        color: Vec::new(),
        tris: vec![([0, 1, 2], 0), ([0, 2, 3], 0)],
    });
    let red = Material {
        base: v3(0.6, 0.08, 0.05),
        ..Material::default()
    };
    builder.instance(mesh, Affine::srt(1.0, 0.0, 0.0, 0.0, V3::ZERO), vec![red]);
    let floor = Ground {
        z: 0.0,
        material: Material {
            base: v3(0.3, 0.3, 0.3),
            ..Material::default()
        },
        other: v3(0.3, 0.3, 0.3),
        gradient: v3(0.0, 0.0, 0.0),
    };
    let env = Environment::new(
        v3(0.22, 0.27, 0.36),
        v3(0.45, 0.44, 0.42),
        vec![Softbox::new(
            v3(0.6, -0.7, 0.7),
            0.35,
            0.25,
            0.0,
            v3(5.5, 5.2, 4.8),
        )],
    );
    Artwork {
        scene: builder.finish(floor, env),
        camera: Camera {
            eye: v3(2.5, -5.0, 2.5),
            target: v3(0.0, 0.0, 0.8),
            up: v3(0.0, 0.0, 1.0),
            fov: 38.0,
            aperture: 0.0,
            focus: 5.0,
        },
        grade: Grade {
            exposure: 1.0,
            bloom: 0.0,
            vignette: 0.0,
            saturation: 1.0,
            tonemap: ToneMap::Neutral,
        },
        width: 64,
        height: 48,
        seed: 7,
    }
}

fn settings(noise: f32) -> Settings {
    Settings {
        width: 64,
        height: 48,
        spp: 512,
        noise,
        depth: 4,
        seed: 7,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    }
}

/// Mean absolute difference of two pictures, in 8-bit levels.
fn difference(a: &[u8], b: &[u8]) -> f64 {
    let total: u64 = a
        .iter()
        .zip(b)
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    total as f64 / a.len() as f64
}

/// The GPU backends of this build that this machine can run.
fn gpu_backends() -> Vec<TraceBackend> {
    use rust_motion_raytrace::gpu::{AccelBackend, GpuBvhSession};
    let mut backends = Vec::new();
    let bvh = GpuBvhSession::new(AccelBackend::GpuBvh);
    if session_or_skip("gpu-bvh", bvh).is_some() {
        backends.push(TraceBackend::GpuBvh);
    }
    #[cfg(all(target_os = "macos", feature = "metal-rt"))]
    if session_or_skip("metal-rt", rust_motion_raytrace::gpu::MetalRtSession::new()).is_some() {
        backends.push(TraceBackend::MetalRt);
    }
    backends
}

#[test]
fn gpu_backends_stop_sampling_where_the_cpu_does() {
    let art = art();
    let trace = |tracer: &mut Tracer, noise, denoise| -> Film {
        tracer
            .trace(&art, &settings(noise), denoise)
            .expect("traces")
    };
    let mut cpu = Tracer::new(TraceBackend::Cpu).expect("CPU");
    let reference = trace(&mut cpu, 0.01, false).mean_spp();
    assert!(
        (96.0..400.0).contains(&reference),
        "the scene should converge early on the CPU: {reference}"
    );

    for backend in gpu_backends() {
        let mut tracer = Tracer::new(backend).expect("a backend that has just started");
        let full = trace(&mut tracer, 0.0, false);
        assert_eq!(full.mean_spp(), 512.0, "{backend:?}");
        let adaptive = trace(&mut tracer, 0.01, false);
        let mean = adaptive.mean_spp();
        assert!(
            (mean - reference).abs() < reference * 0.2,
            "{backend:?}: {mean} samples against {reference} on the CPU"
        );

        // Stopping early costs no more than tracing that few samples everywhere. The GPU
        // backends draw independent samples, so the yardstick is their own.
        for denoise in [false, true] {
            let picture = |tracer: &mut Tracer, set: &Settings| {
                tracer
                    .trace(&art, set, denoise)
                    .expect("traces")
                    .develop(&art.grade, denoise)
            };
            let full = picture(&mut tracer, &settings(0.0));
            let few = Settings {
                spp: 96,
                ..settings(0.0)
            };
            let allowed = difference(&picture(&mut tracer, &few), &full) * 1.2;
            // 96 samples are within a few levels of 512; a yardstick off by more is broken.
            assert!(allowed < 3.0, "{backend:?}, denoise {denoise}: {allowed}");
            let apart = difference(&picture(&mut tracer, &settings(0.01)), &full);
            assert!(
                apart <= allowed,
                "{backend:?}, denoise {denoise}: {apart} levels, {allowed} allowed"
            );
        }
    }
}
