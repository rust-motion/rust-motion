//! The GPU backends sample as evenly as the CPU reference: at the same number of samples a pixel
//! their pictures are about as close to the converged one.
#![cfg(feature = "gpu")]

mod common;

use common::session_or_skip;

use rust_motion_raytrace::{
    v3, Affine, Artwork, Camera, Environment, Grade, Ground, Light, Material, MeshData,
    SceneBuilder, Settings, Softbox, ToneMap, TraceBackend, Tracer, V3,
};

const WIDTH: usize = 40;
const HEIGHT: usize = 32;

/// A ball of many facets, so that the camera sees curved shading.
fn ball(radius: f32) -> MeshData {
    let (rings, sectors) = (16, 32);
    let mut data = MeshData::default();
    for i in 0..=rings {
        let theta = std::f32::consts::PI * i as f32 / rings as f32;
        for j in 0..=sectors {
            let phi = std::f32::consts::TAU * j as f32 / sectors as f32;
            let n = v3(
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            );
            data.push(n * radius, n);
        }
    }
    let row = sectors + 1;
    for i in 0..rings {
        for j in 0..sectors {
            let a = i * row + j;
            data.tri(a, a + row, a + row + 1, 0);
            data.tri(a, a + row + 1, a + 1, 0);
        }
    }
    data
}

/// Two glossy balls on a floor under a softbox and an area light, seen through a wide lens:
/// every kind of random choice that a path makes matters to some pixel.
fn art() -> Artwork {
    let mut builder = SceneBuilder::new();
    let mesh = builder.mesh(ball(0.6));
    let paint = |base, roughness, metallic| Material {
        base,
        roughness,
        metallic,
        ..Material::default()
    };
    builder.instance(
        mesh,
        Affine::srt(1.0, 0.0, 0.0, 0.0, v3(-0.65, 0.0, 0.6)),
        vec![paint(v3(0.6, 0.1, 0.08), 0.35, 0.0)],
    );
    builder.instance(
        mesh,
        Affine::srt(1.0, 0.0, 0.0, 0.0, v3(0.75, 0.5, 0.6)),
        vec![paint(v3(0.8, 0.7, 0.4), 0.3, 1.0)],
    );
    builder.light(Light::facing(
        v3(-1.5, -1.0, 2.5),
        v3(0.0, 0.0, 0.5),
        0.8,
        0.8,
        V3::splat(6.0),
    ));
    let floor = Ground {
        z: 0.0,
        material: paint(v3(0.35, 0.35, 0.35), 0.6, 0.0),
        other: v3(0.35, 0.35, 0.35),
        gradient: V3::ZERO,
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
            eye: v3(0.4, -4.6, 2.0),
            target: v3(0.0, 0.0, 0.5),
            up: v3(0.0, 0.0, 1.0),
            fov: 36.0,
            aperture: 0.12,
            focus: 4.8,
        },
        grade: Grade {
            exposure: 1.0,
            bloom: 0.0,
            vignette: 0.0,
            saturation: 1.0,
            tonemap: ToneMap::Neutral,
        },
        width: WIDTH,
        height: HEIGHT,
        seed: 7,
    }
}

fn picture(backend: TraceBackend, spp: u32, seed: u32) -> Vec<u8> {
    let art = art();
    let settings = Settings {
        width: WIDTH,
        height: HEIGHT,
        spp,
        noise: 0.0,
        depth: 4,
        seed,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    let film = Tracer::new(backend)
        .expect("backend")
        .trace(&art, &settings, false)
        .expect("trace");
    film.develop(&art.grade, false)
}

/// Root mean square error in 8-bit levels, per pixel channel and per channel of 4×4 block means.
fn errors(image: &[u8], reference: &[u8]) -> (f64, f64) {
    let difference: Vec<f64> = image
        .iter()
        .zip(reference)
        .map(|(&a, &b)| f64::from(a) - f64::from(b))
        .collect();
    let rms =
        |values: &[f64]| (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt();
    let mut blocks = vec![0.0; WIDTH / 4 * HEIGHT / 4 * 3];
    for (i, d) in difference.iter().enumerate() {
        let (x, y, channel) = (i / 3 % WIDTH, i / 3 / WIDTH, i % 3);
        blocks[(y / 4 * (WIDTH / 4) + x / 4) * 3 + channel] += d / 16.0;
    }
    (rms(&difference), rms(&blocks))
}

#[test]
fn gpu_backends_are_about_as_noisy_as_the_cpu() {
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
    if backends.is_empty() {
        return;
    }
    // The reference has its own seed, so that no backend's samples are part of it.
    let reference = picture(TraceBackend::Cpu, 4096, 1001);
    // One picture's error moves by some 15% with its seed, so several are averaged.
    let mean_errors = |backend| {
        let seeds = 7..15;
        let count = seeds.len() as f64;
        seeds.fold((0.0, 0.0), |(pixels, blocks), seed| {
            let (p, b) = errors(&picture(backend, 64, seed), &reference);
            (pixels + p / count, blocks + b / count)
        })
    };
    let (cpu, cpu_blocks) = mean_errors(TraceBackend::Cpu);
    println!("cpu: rmse {cpu:.3}, blocks {cpu_blocks:.3}");
    for backend in backends {
        let (pixels, blocks) = mean_errors(backend);
        println!("{backend:?}: rmse {pixels:.3}, blocks {blocks:.3}");
        assert!(
            pixels < 1.2 * cpu,
            "{backend:?}: error {pixels:.3} against {cpu:.3} on the CPU"
        );
        // Neighbours err independently, so block means err far less than single pixels.
        assert!(
            blocks < 0.5 * pixels,
            "{backend:?}: neighbouring errors agree, {blocks:.3} against {pixels:.3}"
        );
    }
}
