//! The glTF importer against official Khronos sample models. They are not part of the
//! repository, so these tests are ignored unless asked for:
//!
//! ```text
//! python3 scripts/samples/fetch_khronos.py
//! cargo test -p rust-motion-raytrace --test khronos_samples -- --ignored
//! ```
//!
//! `KHRONOS_SAMPLES_DIR` names another directory.

use rust_motion_raytrace::material_graph::{LoweredMaterial, UvTransform};
use rust_motion_raytrace::{load_glb, load_gltf_json, render, GltfAsset, Ground, Scene};
use rust_motion_raytrace::{Camera, Settings};
use std::path::{Path, PathBuf};

const SAMPLES: [&str; 11] = [
    "AnimatedMorphCube.glb",
    "CesiumMan.glb",
    "DamagedHelmet.glb",
    "EmissiveStrengthTest.glb",
    "Fox.glb",
    "LightsPunctualLamp.glb",
    "NormalTangentMirrorTest.glb",
    "NormalTangentTest.glb",
    "TextureTransformTest.gltf",
    "TransmissionTest.glb",
    "UnlitTest.glb",
];

fn load(file: &str) -> GltfAsset {
    let dir = std::env::var_os("KHRONOS_SAMPLES_DIR").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/khronos-samples"),
        PathBuf::from,
    );
    let path = dir.join(file);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e}; run python3 scripts/samples/fetch_khronos.py",
            path.display()
        )
    });
    let asset = if file.ends_with(".glb") {
        load_glb(&bytes)
    } else {
        load_gltf_json(std::str::from_utf8(&bytes).expect("UTF-8"))
    };
    asset.unwrap_or_else(|e| panic!("{file}: {e}"))
}

/// The materials as the GPU backends receive them.
fn lowered(asset: &GltfAsset) -> Vec<LoweredMaterial> {
    asset
        .materials
        .iter()
        .filter_map(|m| m.graph.lower_principled())
        .collect()
}

/// How many rays of a coarse grid across the default view meet the model.
fn rays_on_the_model(mut scene: Scene, camera: &Camera) -> usize {
    scene.ground = Ground::none();
    let forward = (camera.target - camera.eye).norm();
    let right = forward.cross(camera.up).norm();
    let up = right.cross(forward);
    let half = (camera.fov.to_radians() * 0.5).tan();
    let steps = (0..32).map(|i| (i as f32 + 0.5) / 16.0 - 1.0);
    let mut hits = 0;
    for y in steps.clone() {
        for x in steps.clone() {
            let ray = (forward + right * (x * half) + up * (y * half)).norm();
            hits += usize::from(scene.intersect(camera.eye, ray).is_some());
        }
    }
    hits
}

#[test]
#[ignore = "needs the Khronos sample models"]
fn every_sample_is_in_view_draws_on_the_cpu_and_is_taken_by_the_gpu_backends() {
    let settings = Settings {
        width: 64,
        height: 48,
        spp: 4,
        noise: 0.0,
        depth: 4,
        seed: 1,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    for file in SAMPLES {
        let asset = load(file);
        let scene = asset
            .build_scene(None, 0.0)
            .unwrap_or_else(|e| panic!("{file}: {e}"));
        assert!(!scene.has_unsupported_gpu_materials(), "{file}");
        let (image, _) = render(&scene, &asset.default_camera(), &settings);
        assert!(
            image
                .iter()
                .all(|p| p.x.is_finite() && p.y.is_finite() && p.z.is_finite()),
            "{file}: a pixel is not finite"
        );
        // A thirtieth of the square view at the least.
        let hits = rays_on_the_model(scene, &asset.default_camera());
        assert!(hits > 32, "{file}: only {hits} of 1024 rays meet the model");
    }
}

#[test]
#[ignore = "needs the Khronos sample models"]
fn skinned_and_morphing_samples_move() {
    for file in ["AnimatedMorphCube.glb", "CesiumMan.glb", "Fox.glb"] {
        let asset = load(file);
        let quarter = asset.animations[0].duration * 0.25;
        let (lo, hi) = asset.world_bounds_z_up(Some(0), 0.0);
        let (later_lo, later_hi) = asset.world_bounds_z_up(Some(0), quarter);
        assert!(
            (lo - later_lo).len() + (hi - later_hi).len() > 1e-4,
            "{file}: the pose did not change"
        );
    }
}

#[test]
#[ignore = "needs the Khronos sample models"]
fn each_extension_sample_keeps_what_it_tests() {
    let unlit = load("UnlitTest.glb");
    assert!(unlit.materials.iter().all(|m| m.flat.unlit));

    let emissive = load("EmissiveStrengthTest.glb");
    assert!(lowered(&emissive)
        .iter()
        .any(|m| m.emission.max_comp() > 1.0));

    let lamp = load("LightsPunctualLamp.glb");
    let scene = lamp.build_scene(None, 0.0).expect("builds");
    assert!(!scene.lights.is_empty());

    let transform = load("TextureTransformTest.gltf");
    assert!(lowered(&transform)
        .iter()
        .any(|m| m.uv_transforms[0] != UvTransform::IDENTITY));

    let glass = load("TransmissionTest.glb");
    assert!(glass
        .build_scene(None, 0.0)
        .expect("builds")
        .has_transmission());

    for file in ["NormalTangentTest.glb", "NormalTangentMirrorTest.glb"] {
        assert!(lowered(&load(file)).iter().any(|m| m.normal_tex.is_some()));
    }
    assert!(lowered(&load("DamagedHelmet.glb")).iter().all(|m| {
        m.base_color_tex.is_some()
            && m.metallic_roughness_tex.is_some()
            && m.normal_tex.is_some()
            && m.emissive_tex.is_some()
    }));
}
