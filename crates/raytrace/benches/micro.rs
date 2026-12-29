//! Micro-benchmarks for `rust-motion-raytrace`.
//!
//! A tiny fixed render (the hearts artwork at 48x60, 2 samples per pixel, depth 2) exercises the
//! sampler, BVH traversal, shading, tone map and dither without filesystem I/O.
//!
//! Run with: `cargo bench -p rust-motion-raytrace --bench micro`

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use rust_motion_raytrace::art;
use rust_motion_raytrace::render::{render, Settings};

fn tiny_hearts_render(c: &mut Criterion) {
    let artwork = art::hearts();
    let settings = Settings {
        width: 48,
        height: 60,
        spp: 2,
        noise: 0.0,
        depth: 2,
        seed: 7,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    let mut group = c.benchmark_group("raytrace");
    group.sample_size(10);
    group.measurement_time(std::time::Duration::from_secs(1));
    group.bench_function("hearts_48x60_2spp", |b| {
        b.iter(|| {
            let (img, _) = render(&artwork.scene, &artwork.camera, &settings);
            black_box(img);
        });
    });
    group.finish();
}

criterion_group!(benches, tiny_hearts_render);
criterion_main!(benches);
