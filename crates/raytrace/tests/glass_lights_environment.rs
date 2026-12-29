//! Glass, metals, cutouts, local lights and environment maps, each against a value that can be
//! worked out by hand.

mod common;

#[cfg(feature = "gpu")]
use common::session_or_skip;
#[cfg(feature = "gpu")]
use rust_motion_raytrace::gpu::GpuError;
use rust_motion_raytrace::scene::Softbox;
use rust_motion_raytrace::{
    render, v3, Affine, AlphaCutout, Camera, EnvMap, Environment, Ground, Light, Material,
    MaterialGraph, MaterialNode, MeshData, Scene, SceneBuilder, Settings, TextureImage, V3,
};

const PI: f32 = std::f32::consts::PI;

/// A rectangle `center ± u ± v`, facing `u × v`, with texture coordinates running along `u`.
fn quad(center: V3, u: V3, v: V3) -> MeshData {
    let mut data = MeshData::default();
    let n = u.cross(v).norm();
    let a = data.push_uv(center - u - v, n, [0.0, 0.0]);
    let b = data.push_uv(center + u - v, n, [1.0, 0.0]);
    let c = data.push_uv(center + u + v, n, [1.0, 1.0]);
    let d = data.push_uv(center - u + v, n, [0.0, 1.0]);
    data.tri(a, b, c, 0);
    data.tri(a, c, d, 0);
    data
}

/// A closed box of half extents `h`, faces pointing outward.
fn cuboid(h: V3) -> MeshData {
    let mut data = MeshData::default();
    let (x, y, z) = (v3(h.x, 0.0, 0.0), v3(0.0, h.y, 0.0), v3(0.0, 0.0, h.z));
    for (c, u, v) in [
        (x, y, z),
        (-x, z, y),
        (y, z, x),
        (-y, x, z),
        (z, x, y),
        (-z, y, x),
    ] {
        let face = quad(c, u, v);
        let base = data.pos.len() as u32;
        for i in 0..face.pos.len() {
            data.push_uv(face.pos[i], face.nrm[i], face.uv[i]);
        }
        for (t, slot) in face.tris {
            data.tri(base + t[0], base + t[1], base + t[2], slot);
        }
    }
    data
}

fn sphere(radius: f32, rings: u32) -> MeshData {
    let mut data = MeshData::default();
    let around = rings * 2;
    for i in 0..=rings {
        let theta = PI * i as f32 / rings as f32;
        for j in 0..=around {
            let phi = 2.0 * PI * j as f32 / around as f32;
            let n = v3(
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            );
            data.push(n * radius, n);
        }
    }
    for i in 0..rings {
        for j in 0..around {
            let a = i * (around + 1) + j;
            let b = a + around + 1;
            data.tri(a, b, b + 1, 0);
            data.tri(a, b + 1, a + 1, 0);
        }
    }
    data
}

fn matte(albedo: f32) -> Material {
    Material {
        base: V3::splat(albedo),
        roughness: 1.0,
        f0: 0.0,
        ..Material::default()
    }
}

fn glass() -> Material {
    Material {
        base: V3::splat(1.0),
        roughness: 0.02,
        transmission: 1.0,
        ..Material::default()
    }
}

fn floor(z: f32, material: Material) -> Ground {
    Ground {
        z,
        material,
        other: material.base,
        gradient: V3::ZERO,
    }
}

fn sky(radiance: f32) -> Environment {
    Environment::new(V3::splat(radiance), V3::splat(radiance), Vec::new())
}

fn camera(eye: V3, target: V3) -> Camera {
    let forward = (target - eye).norm();
    Camera {
        eye,
        target,
        up: if forward.z.abs() > 0.99 {
            v3(0.0, 1.0, 0.0)
        } else {
            v3(0.0, 0.0, 1.0)
        },
        fov: 1.0,
        aperture: 0.0,
        focus: (target - eye).len(),
    }
}

/// What is left of a matte floor's albedo seen at 45 degrees under an even sky: Schlick's term
/// for the view direction, and `1 - 1 / 21` for it averaged over the incoming light.
fn matte_under_sky() -> f32 {
    (1.0 - (1.0 - 0.5f32.sqrt()).powi(5)) * (20.0 / 21.0)
}

/// The mean radiance over a narrow view.
fn look(scene: &Scene, eye: V3, target: V3, spp: u32) -> V3 {
    look_to_depth(scene, eye, target, spp, 6)
}

fn look_to_depth(scene: &Scene, eye: V3, target: V3, spp: u32, depth: u32) -> V3 {
    let settings = Settings {
        width: 4,
        height: 4,
        spp,
        noise: 0.0,
        depth,
        seed: 1,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    let (pixels, _) = render(scene, &camera(eye, target), &settings);
    let count = pixels.len() as f32;
    pixels.into_iter().fold(V3::ZERO, |a, b| a + b) * (1.0 / count)
}

fn assert_near(got: V3, expected: V3, tolerance: f32) {
    for (g, e) in [
        (got.x, expected.x),
        (got.y, expected.y),
        (got.z, expected.z),
    ] {
        assert!(
            (g - e).abs() <= tolerance * e.max(0.02),
            "got {got:?}, expected {expected:?}"
        );
    }
}

fn place(data: MeshData, material: Material) -> (SceneBuilder, usize) {
    let mut b = SceneBuilder::new();
    let mesh = b.mesh(data);
    b.instance(
        mesh,
        Affine::srt(1.0, 0.0, 0.0, 0.0, V3::ZERO),
        vec![material],
    );
    (b, mesh)
}

#[test]
fn clear_glass_neither_adds_nor_removes_light() {
    let (b, _) = place(sphere(1.0, 48), glass());
    let scene = b.finish(Ground::none(), sky(1.0));
    // Through the middle, and near the rim where most of the light is reflected.
    for x in [0.0f32, 0.9] {
        let got = look(&scene, v3(x, -6.0, 0.0), v3(x, 0.0, 0.0), 2048);
        assert_near(got, V3::splat(1.0), 0.02);
    }
}

#[test]
fn a_glass_solid_absorbs_light_by_beer_lambert() {
    let sigma = v3(0.5, 1.0, 2.0);
    // An index of one leaves no reflection and no bending, so only absorption acts.
    let material = Material {
        ior: 1.0,
        absorption: sigma,
        ..glass()
    };
    let (b, _) = place(cuboid(v3(1.0, 0.5, 1.0)), material);
    let scene = b.finish(Ground::none(), sky(1.0));
    let got = look(&scene, v3(0.0, -6.0, 0.0), V3::ZERO, 256);
    let expected = v3((-sigma.x).exp(), (-sigma.y).exp(), (-sigma.z).exp());
    assert_near(got, expected, 0.01);
}

#[test]
fn a_thin_pane_tints_without_refracting() {
    let tint = v3(1.0, 0.5, 0.25);
    let pane = Material {
        base: tint,
        ior: 1.0,
        thin_walled: true,
        ..glass()
    };
    let (b, _) = place(quad(V3::ZERO, v3(1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0)), pane);
    let scene = b.finish(Ground::none(), sky(1.0));
    assert_near(look(&scene, v3(0.0, -6.0, 0.0), V3::ZERO, 256), tint, 0.01);
    let (from, toward) = (v3(0.0, -2.0, 0.0), v3(0.0, 1.0, 0.0));
    assert_near(scene.transmittance(from, toward, f32::MAX), tint, 1e-4);
    // An any-hit query still counts the pane, and nothing beyond `max_t` blocks.
    assert!(scene.occluded(from, toward));
    assert_near(scene.transmittance(from, toward, 1.0), V3::splat(1.0), 1e-4);
}

#[test]
fn a_thin_pane_of_glass_dims_shadow_rays_by_its_reflectance() {
    let pane = Material {
        thin_walled: true,
        ..glass()
    };
    let (b, _) = place(quad(V3::ZERO, v3(1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0)), pane);
    let scene = b.finish(Ground::none(), sky(1.0));
    let got = scene.transmittance(v3(0.0, -2.0, 0.0), v3(0.0, 1.0, 0.0), f32::MAX);
    // Both faces of a pane with 4 % reflectance pass 1 - 2 x 0.04 / 1.04 of the light.
    assert_near(got, V3::splat(1.0 - 0.08 / 1.04), 1e-4);
}

#[test]
fn a_metal_reflects_its_own_colour() {
    let base = v3(1.0, 0.6, 0.2);
    let metal = Material {
        base,
        roughness: 0.02,
        metallic: 1.0,
        ..Material::default()
    };
    let (b, _) = place(quad(V3::ZERO, v3(1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0)), metal);
    let scene = b.finish(Ground::none(), sky(1.0));
    let got = look(&scene, v3(0.0, -6.0, 0.0), V3::ZERO, 512);
    assert_near(got, base, 0.02);
}

/// A floor tile facing up whose vertex normals lean `lean` radians toward +x.
fn leaning_tile(lean: f32) -> MeshData {
    let mut data = quad(V3::ZERO, v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0));
    data.nrm = vec![v3(lean.sin(), 0.0, lean.cos()); data.pos.len()];
    data
}

/// A shading normal bent far from the surface mirrors the view into the surface itself. The
/// reflection has to stay above it, or the metal turns black there.
#[test]
fn a_metal_with_a_bent_normal_still_reflects() {
    // What is lost is the part of the reflected lobe that still points into the surface.
    for (roughness, at_least) in [(0.02, 0.98), (0.15, 0.93), (0.3, 0.88)] {
        let metal = Material {
            base: V3::splat(1.0),
            roughness,
            metallic: 1.0,
            ..Material::default()
        };
        for lean in [0.9, 1.2] {
            let (b, _) = place(leaning_tile(lean), metal);
            let scene = b.finish(Ground::none(), sky(1.0));
            // Looking straight down, and from the side that the normal leans away from.
            for eye in [v3(0.0, 0.0, 6.0), v3(-4.0, 0.0, 3.0)] {
                let got = look(&scene, eye, V3::ZERO, 512).x;
                assert!(
                    got > at_least && got < 1.02,
                    "roughness {roughness} lean {lean} from {eye:?}: {got}"
                );
            }
        }
    }
}

#[test]
fn a_metal_lets_no_light_through() {
    let metal = |transmission| Material {
        base: v3(0.9, 0.6, 0.3),
        roughness: 0.3,
        metallic: 1.0,
        transmission,
        ..Material::default()
    };
    let seen = |material| {
        let (b, _) = place(sphere(1.0, 32), material);
        let scene = b.finish(Ground::none(), sky(1.0));
        look(&scene, v3(0.0, -3.0, 0.0), V3::ZERO, 256)
    };
    assert_eq!(seen(metal(1.0)), seen(metal(0.0)));

    let shade = |material| {
        let pane = quad(V3::ZERO, v3(1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0));
        let (b, _) = place(pane, material);
        let scene = b.finish(Ground::none(), sky(1.0));
        scene.transmittance(v3(0.0, -2.0, 0.0), v3(0.0, 1.0, 0.0), f32::MAX)
    };
    assert_eq!(shade(metal(1.0)), V3::ZERO);
    let half = Material {
        metallic: 0.5,
        thin_walled: true,
        ..glass()
    };
    assert_near(shade(half), V3::splat(0.5 * (1.0 - 0.08 / 1.04)), 1e-4);
}

#[test]
fn an_unlit_surface_shows_its_colour() {
    let base = v3(0.2, 0.7, 0.4);
    let (b, _) = place(
        quad(V3::ZERO, v3(1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0)),
        Material {
            base,
            unlit: true,
            ..Material::default()
        },
    );
    let scene = b.finish(Ground::none(), sky(9.0));
    assert_near(look(&scene, v3(0.0, -6.0, 0.0), V3::ZERO, 16), base, 1e-4);
}

/// A front quad whose right half is transparent, over an opaque back quad.
fn cutout_scene() -> Scene {
    let mut b = SceneBuilder::new();
    let alpha =
        TextureImage::new(2, 1, vec![[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0]]).expect("texture");
    let texture = b.add_texture(alpha);
    let mut graph = MaterialGraph::new("leaf");
    let base = graph.push(MaterialNode::ConstantColor(v3(1.0, 0.0, 0.0)));
    let rough = graph.push(MaterialNode::ConstantFloat(1.0));
    let out = graph.push(MaterialNode::PrincipledBsdf {
        base_color: base,
        roughness: rough,
        metallic: None,
        emission: None,
        normal: None,
        sheen: 0.0,
        sss: 0.0,
        sss_radius: 0.0,
        transmission: 0.0,
        ior: 1.5,
    });
    graph.set_output(out);
    graph.cutout = Some(AlphaCutout {
        cutoff: Some(0.5),
        factor: 1.0,
        texture: Some(texture),
        transform: Default::default(),
        uv_set: 0,
    });
    let graph = b.add_material_graph(graph);
    let still = Affine::srt(1.0, 0.0, 0.0, 0.0, V3::ZERO);
    let front = b.mesh(quad(V3::ZERO, v3(1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0)));
    b.instance_with_graphs("leaf", front, still, vec![matte(0.5)], vec![Some(graph)]);
    let back = b.mesh(quad(
        v3(0.0, 1.0, 0.0),
        v3(1.0, 0.0, 0.0),
        v3(0.0, 0.0, 1.0),
    ));
    b.instance(back, still, vec![matte(0.25)]);
    b.finish(Ground::none(), sky(1.0))
}

#[test]
fn an_alpha_cutout_is_not_there_for_camera_or_shadow_rays() {
    let scene = cutout_scene();
    assert!(scene.has_cutouts());
    let forward = v3(0.0, 1.0, 0.0);
    // Texel centres: opaque at a quarter of the width, transparent at three quarters.
    let solid = scene
        .intersect(v3(-0.5, -2.0, 0.0), forward)
        .expect("opaque half");
    assert!((solid.t - 2.0).abs() < 1e-4, "{}", solid.t);
    let open = scene
        .intersect(v3(0.5, -2.0, 0.0), forward)
        .expect("back quad");
    assert!((open.t - 3.0).abs() < 1e-4, "{}", open.t);
    assert!(scene.occluded_within(v3(-0.5, -2.0, 0.0), forward, 2.5));
    assert!(!scene.occluded_within(v3(0.5, -2.0, 0.0), forward, 2.5));
}

/// The radiance of the floor under the given lights, seen from straight above.
fn lit_floor(lights: &[Light], blocker: Option<f32>, env: Environment) -> V3 {
    let mut b = SceneBuilder::new();
    if let Some(z) = blocker {
        let mesh = b.mesh(quad(v3(0.0, 0.0, z), v3(0.3, 0.0, 0.0), v3(0.0, 0.3, 0.0)));
        b.instance(
            mesh,
            Affine::srt(1.0, 0.0, 0.0, 0.0, V3::ZERO),
            vec![matte(0.0)],
        );
    }
    for &light in lights {
        b.light(light);
    }
    let scene = b.finish(floor(0.0, matte(0.5)), env);
    // From under any blocker, so that it shadows the floor without hiding it.
    look(&scene, v3(0.0, -0.4, 0.4), V3::ZERO, 4096)
}

fn point(height: f32) -> Light {
    Light::Point {
        position: v3(0.0, 0.0, height),
        intensity: v3(8.0, 4.0, 2.0),
        radius: 0.0,
        falloff: rust_motion_raytrace::Falloff::InverseSquare { range: None },
    }
}

#[test]
fn a_point_light_follows_the_inverse_square_law() {
    let got = lit_floor(&[point(2.0)], None, sky(0.0));
    assert_near(got, v3(8.0, 4.0, 2.0) * (0.5 / PI / 4.0), 0.01);
}

#[test]
fn only_what_is_between_a_surface_and_a_light_shadows_it() {
    let lit = lit_floor(&[point(2.0)], None, sky(0.0));
    let beyond = lit_floor(&[point(2.0)], Some(3.0), sky(0.0));
    assert_near(beyond, lit, 0.01);
    let between = lit_floor(&[point(2.0)], Some(1.0), sky(0.0));
    assert!(between.max_comp() < 1e-4, "{between:?}");
}

#[test]
fn a_spot_light_lights_only_its_cone() {
    let spot = |direction: V3| Light::Spot {
        position: v3(0.0, 0.0, 2.0),
        direction,
        intensity: V3::splat(8.0),
        radius: 0.0,
        falloff: rust_motion_raytrace::Falloff::InverseSquare { range: None },
        cos_inner: 0.95,
        cos_outer: 0.9,
    };
    let inside = lit_floor(&[spot(v3(0.0, 0.0, -1.0))], None, sky(0.0));
    assert_near(inside, V3::splat(8.0 * 0.5 / PI / 4.0), 0.01);
    let aside = lit_floor(&[spot(v3(1.0, 0.0, 0.0))], None, sky(0.0));
    assert_eq!(aside, V3::ZERO);
}

#[test]
fn a_directional_light_follows_the_cosine_law() {
    let toward = v3(0.0, 0.6, 0.8);
    let sun = Light::Directional {
        toward,
        irradiance: V3::splat(3.0),
        angle: 0.0,
    };
    let got = lit_floor(&[sun], None, sky(0.0));
    assert_near(got, V3::splat(3.0 * 0.8 * 0.5 / PI), 0.01);
}

#[test]
fn a_large_area_light_matches_the_rectangle_form_factor() {
    // A 4 x 4 light one metre above the point, emitting downward.
    let light = Light::Area {
        center: v3(0.0, 0.0, 1.0),
        half_u: v3(0.0, 2.0, 0.0),
        half_v: v3(2.0, 0.0, 0.0),
        radiance: V3::splat(1.0),
    };
    let got = lit_floor(&[light], None, sky(0.0));
    // The rectangle integrated directly, with Schlick's term for each incoming direction.
    let n = 1000;
    let step = 4.0 / n as f64;
    let mut irradiance = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let x = (i as f64 + 0.5) * step - 2.0;
            let y = (j as f64 + 0.5) * step - 2.0;
            let r2 = x * x + y * y + 1.0;
            let cos = 1.0 / r2.sqrt();
            irradiance += (1.0 - (1.0 - cos).powi(5)) * cos * cos / r2 * step * step;
        }
    }
    let view = 1.0 - (1.0 - 0.5f64.sqrt()).powi(5);
    let expected = (irradiance * view * 0.5 / std::f64::consts::PI) as f32;
    assert_near(got, V3::splat(expected), 0.015);
}

fn flat_map(value: V3) -> EnvMap {
    EnvMap::new(32, 16, vec![value; 512]).expect("map")
}

#[test]
fn a_uniform_environment_map_lights_a_matte_floor_by_its_albedo() {
    let value = v3(2.0, 1.0, 0.5);
    let got = lit_floor(&[], None, sky(0.0).with_map(flat_map(value)));
    assert_near(got, value * (0.5 * matte_under_sky()), 0.01);
}

#[test]
fn an_absurdly_bright_environment_map_stays_finite() {
    let got = lit_floor(&[], None, sky(0.0).with_map(flat_map(V3::splat(1e38))));
    assert!(got.max_comp().is_finite(), "{got:?}");
    assert!(got.max_comp() > 1.0, "{got:?}");
}

#[test]
fn an_environment_map_over_8192_pixels_wide_is_refused() {
    let path = std::env::temp_dir().join(format!("rm_env_{}.png", std::process::id()));
    let load = |width| {
        image::RgbImage::new(width, 1).save(&path).expect("write");
        EnvMap::load(&path)
    };
    let widest = load(8192);
    let wider = load(8193);
    std::fs::remove_file(&path).expect("remove");
    assert!(widest.is_ok(), "{widest:?}");
    let error = wider.expect_err("too wide");
    assert!(error.to_string().contains("environment map"), "{error}");
}

#[test]
fn light_through_glass_is_counted_once() {
    // A pane covering the whole sky above the floor and the camera's view of it.
    let tint = v3(0.8, 0.6, 0.4);
    let pane = Material {
        base: tint,
        ior: 1.0,
        thin_walled: true,
        ..glass()
    };
    let (b, _) = place(
        quad(
            v3(0.0, 0.0, 1.0),
            v3(1000.0, 0.0, 0.0),
            v3(0.0, 1000.0, 0.0),
        ),
        pane,
    );
    let scene = b.finish(
        floor(0.0, matte(0.5)),
        sky(0.0).with_map(flat_map(V3::splat(1.0))),
    );
    let got = look(&scene, v3(0.0, -0.4, 0.4), V3::ZERO, 4096);
    // The camera is under the pane, so the only crossing is the light's.
    assert_near(got, tint * (0.5 * matte_under_sky()), 0.01);
}

/// A mirror floor under `env` and `lights`, with or without a pane, which neither bends nor
/// reflects, between it and whatever it reflects.
fn mirror_floor(pane: bool, lights: &[Light], env: Environment, depth: u32) -> V3 {
    let clear = Material {
        ior: 1.0,
        thin_walled: true,
        ..glass()
    };
    let mirror = Material {
        base: V3::splat(0.8),
        metallic: 1.0,
        roughness: 0.02,
        ..Material::default()
    };
    let mut b = SceneBuilder::new();
    if pane {
        let mesh = b.mesh(quad(
            v3(0.0, 0.0, 1.0),
            v3(1000.0, 0.0, 0.0),
            v3(0.0, 1000.0, 0.0),
        ));
        b.instance(mesh, Affine::srt(1.0, 0.0, 0.0, 0.0, V3::ZERO), vec![clear]);
    }
    for &light in lights {
        b.light(light);
    }
    let scene = b.finish(floor(0.0, mirror), env);
    look_to_depth(&scene, v3(0.0, -0.4, 0.4), V3::ZERO, 1024, depth)
}

fn assert_a_pane_changes_no_reflection(lights: &[Light], env: impl Fn() -> Environment) {
    let open = mirror_floor(false, lights, env(), 6);
    assert!(
        open.max_comp() > 0.5,
        "the mirror must see the light: {open:?}"
    );
    assert_near(mirror_floor(true, lights, env(), 6), open, 0.02);
}

fn card(reflect_only: bool) -> Environment {
    let card = Softbox::new(v3(0.0, 1.0, 1.0), 0.5, 0.5, 0.0, V3::splat(2.0));
    let card = if reflect_only {
        card.reflection_only()
    } else {
        card
    };
    Environment::new(V3::ZERO, V3::ZERO, vec![card])
}

#[test]
fn a_mirror_keeps_the_environment_map_it_reflects_through_glass() {
    assert_a_pane_changes_no_reflection(&[], || sky(0.0).with_map(flat_map(V3::splat(1.0))));
}

#[test]
fn one_bounce_shows_an_environment_map_in_a_mirror_under_glass() {
    let env = || sky(0.0).with_map(flat_map(V3::splat(1.0)));
    let open = mirror_floor(false, &[], env(), 6);
    assert_near(mirror_floor(true, &[], env(), 1), open, 0.02);
}

#[test]
fn a_mirror_keeps_the_area_light_it_reflects_through_glass() {
    let panel = Light::Area {
        center: v3(0.0, 3.0, 3.0),
        half_u: v3(2.0, 0.0, 0.0),
        half_v: v3(0.0, -1.4, 1.4),
        radiance: V3::splat(2.0),
    };
    assert_a_pane_changes_no_reflection(&[panel], || sky(0.0));
}

#[test]
fn a_mirror_keeps_the_softbox_and_card_it_reflects_through_glass() {
    assert_a_pane_changes_no_reflection(&[], || card(false));
    assert_a_pane_changes_no_reflection(&[], || card(true));
}

#[test]
fn one_bounce_finds_all_of_an_environment_map_and_an_area_light() {
    let panel = Light::Area {
        center: v3(0.0, 0.0, 1.0),
        half_u: v3(0.0, 2.0, 0.0),
        half_v: v3(2.0, 0.0, 0.0),
        radiance: V3::splat(1.0),
    };
    let mapped = sky(0.0).with_map(flat_map(V3::splat(1.0)));
    for (lights, env) in [(vec![], mapped), (vec![panel], sky(0.0))] {
        let mut b = SceneBuilder::new();
        for light in lights {
            b.light(light);
        }
        let scene = b.finish(floor(0.0, matte(0.5)), env);
        // A floor under nothing has no second bounce to give, so depth changes nothing.
        let at = |depth| look_to_depth(&scene, v3(0.0, -0.4, 0.4), V3::ZERO, 4096, depth);
        assert_near(at(1), at(6), 0.01);
    }
}

#[test]
fn glass_shines_with_lights_no_ray_can_hit() {
    let toward = v3(0.0, 1.0, 1.0).norm();
    let (half, distance, irradiance) = (0.5f32, 5.0f32, 3.0f32);
    let sun = Light::Directional {
        toward,
        irradiance: V3::splat(irradiance),
        angle: 0.0,
    };
    let bulb = Light::Point {
        position: toward * distance,
        intensity: V3::splat(irradiance * distance * distance),
        radius: 0.0,
        falloff: rust_motion_raytrace::Falloff::InverseSquare { range: None },
    };
    // A small panel far away delivers the same irradiance, and reflected rays can find it.
    let panel = Light::Area {
        center: toward * distance,
        half_u: v3(half, 0.0, 0.0),
        half_v: v3(0.0, -1.0, 1.0).norm() * half,
        radiance: V3::splat(irradiance * distance * distance / (4.0 * half * half)),
    };
    // The GGX glint worked out for a mirror direction 45 degrees off the normal, on glass of
    // index 1.5 (4.8 to 5 % reflectance there) and roughness 0.5.
    let (cos, a2) = (0.5f32.sqrt(), 0.25f32 * 0.25);
    let shadowing = 2.0 * cos / (cos + (a2 + (1.0 - a2) * cos * cos).sqrt());
    let face = 0.0502f32;
    for thin_walled in [false, true] {
        // Both faces of a pane reflect.
        let reflectance = if thin_walled {
            2.0 * face / (1.0 + face)
        } else {
            face
        };
        let glint = irradiance * reflectance * shadowing * shadowing / (PI * a2 * 4.0 * cos);
        let seen = |light: Light, spp: u32| {
            let pane = Material {
                roughness: 0.5,
                thin_walled,
                ..glass()
            };
            let (mut b, _) = place(quad(V3::ZERO, v3(2.0, 0.0, 0.0), v3(0.0, 2.0, 0.0)), pane);
            b.light(light);
            let scene = b.finish(Ground::none(), sky(0.0));
            look(&scene, v3(0.0, -0.4, 0.4), V3::ZERO, spp)
        };
        assert_near(seen(sun, 1024), V3::splat(glint), 0.02);
        assert_near(seen(bulb, 1024), V3::splat(glint), 0.02);
        // Reflected rays find the same glint in the panel, a little dimmer for its size.
        assert_near(seen(panel, 65536), V3::splat(glint), 0.12);
    }
}

#[test]
fn a_backdrop_is_seen_by_the_camera_and_lights_nothing() {
    let backdrop = v3(0.2, 0.0, 0.8);
    let env = || sky(0.5).with_backdrop(backdrop);

    let empty = SceneBuilder::new().finish(Ground::none(), env());
    let miss = look(&empty, v3(0.0, -2.0, 1.0), v3(0.0, 0.0, 0.0), 16);
    assert_near(miss, backdrop, 1e-6);

    // The floor is lit by the sky, not by the colour behind the scene.
    let floored = SceneBuilder::new().finish(floor(0.0, matte(0.6)), env());
    let lit = look(&floored, v3(0.0, -2.0, 2.0), v3(0.0, 0.0, 0.0), 512);
    assert_near(lit, V3::splat(0.5 * 0.6 * matte_under_sky()), 0.004);

    // A mirror reflects the sky that surrounds it.
    let mirror = Material {
        base: V3::splat(1.0),
        metallic: 1.0,
        roughness: 0.02,
        ..Material::default()
    };
    let (b, _) = place(quad(V3::ZERO, v3(9.0, 0.0, 0.0), v3(0.0, 9.0, 0.0)), mirror);
    let reflection = look(
        &b.finish(Ground::none(), env()),
        v3(0.0, -2.0, 2.0),
        v3(0.0, 0.0, 0.0),
        128,
    );
    assert_near(reflection, V3::splat(0.5), 0.02);
}

#[test]
fn new_features_do_not_depend_on_thread_count() {
    let mut b = SceneBuilder::new();
    let still = Affine::srt(1.0, 0.0, 0.0, 0.0, V3::ZERO);
    let ball = b.mesh(sphere(0.5, 16));
    b.instance(ball, still, vec![glass()]);
    b.light(Light::facing(
        v3(1.0, -1.0, 2.0),
        V3::ZERO,
        0.5,
        0.5,
        V3::splat(8.0),
    ));
    b.light(point(1.5));
    let env = sky(0.2).with_map(flat_map(V3::splat(0.4)));
    let scene = b.finish(floor(-0.5, matte(0.6)), env);
    let settings = Settings {
        width: 16,
        height: 16,
        spp: 8,
        noise: 0.0,
        depth: 4,
        seed: 9,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    let cam = Camera {
        fov: 30.0,
        ..camera(v3(0.0, -4.0, 1.0), V3::ZERO)
    };
    let (many, _) = render(&scene, &cam, &settings);
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool");
    let (single, _) = one.install(|| render(&scene, &cam, &settings));
    assert_eq!(many, single);
    assert!(many.iter().all(|p| p.max_comp().is_finite()));
}

/// A sky that is dim except for one warm patch, so that environment sampling matters.
#[cfg(feature = "gpu")]
fn patch_map() -> EnvMap {
    let (w, h) = (64, 32);
    let texels = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if (20..28).contains(&x) && (6..11).contains(&y) {
                v3(9.0, 7.0, 4.0)
            } else {
                v3(0.25, 0.3, 0.45)
            }
        })
        .collect();
    EnvMap::new(w, h, texels).expect("map")
}

fn still() -> Affine {
    Affine::srt(1.0, 0.0, 0.0, 0.0, V3::ZERO)
}

/// Glass solid and pane, a metal ball and an unlit card under an environment map.
#[cfg(feature = "gpu")]
fn glass_scene() -> Scene {
    let mut b = SceneBuilder::new();
    let ball = b.mesh(sphere(0.45, 32));
    let at = |x: f32, y: f32, z: f32| Affine::srt(1.0, 0.0, 0.0, 0.0, v3(x, y, z));
    b.instance(
        ball,
        at(-0.7, 0.0, 0.0),
        vec![Material {
            base: v3(0.9, 1.0, 0.95),
            absorption: v3(1.2, 0.2, 0.4),
            ..glass()
        }],
    );
    b.instance(
        ball,
        at(0.55, 0.3, 0.0),
        vec![Material {
            base: v3(1.0, 0.75, 0.35),
            roughness: 0.2,
            metallic: 1.0,
            // Metal stays opaque whatever this says.
            transmission: 1.0,
            ..Material::default()
        }],
    );
    let pane = b.mesh(quad(
        v3(0.1, -0.7, -0.05),
        v3(0.4, 0.0, 0.0),
        v3(0.0, 0.0, 0.4),
    ));
    b.instance(
        pane,
        still(),
        vec![Material {
            base: v3(0.6, 0.8, 1.0),
            roughness: 0.05,
            thin_walled: true,
            ..glass()
        }],
    );
    let card = b.mesh(quad(
        v3(1.3, 0.6, 0.0),
        v3(0.25, 0.0, 0.0),
        v3(0.0, 0.0, 0.25),
    ));
    b.instance(
        card,
        still(),
        vec![Material {
            base: v3(0.1, 0.8, 0.3),
            unlit: true,
            ..Material::default()
        }],
    );
    b.finish(floor(-0.45, matte(0.6)), sky(0.0).with_map(patch_map()))
}

/// A floor and a block under one light of every kind.
#[cfg(feature = "gpu")]
fn lights_scene() -> Scene {
    let mut b = SceneBuilder::new();
    let block = b.mesh(cuboid(v3(0.3, 0.3, 0.4)));
    b.instance(block, still(), vec![matte(0.7)]);
    b.light(Light::Point {
        position: v3(-1.2, -0.6, 1.0),
        intensity: v3(2.0, 0.4, 0.3),
        radius: 0.1,
        falloff: rust_motion_raytrace::Falloff::InverseSquare { range: Some(6.0) },
    });
    b.light(Light::Spot {
        position: v3(1.2, -0.8, 1.5),
        direction: v3(-1.2, 0.8, -1.5).norm(),
        intensity: v3(0.4, 2.0, 0.6),
        radius: 0.0,
        falloff: rust_motion_raytrace::Falloff::Ranged {
            range: 8.0,
            decay: 2.0,
        },
        cos_inner: 0.97,
        cos_outer: 0.9,
    });
    b.light(Light::Directional {
        toward: v3(0.3, -0.4, 0.86).norm(),
        irradiance: V3::splat(0.6),
        angle: 0.05,
    });
    b.light(Light::facing(
        v3(0.0, 1.4, 1.2),
        V3::ZERO,
        1.2,
        0.6,
        v3(0.6, 0.8, 2.5),
    ));
    b.finish(floor(-0.4, matte(0.6)), sky(0.02))
}

/// A material graph of `color` that covers a share `alpha` of the rays that meet it, times the
/// alpha of an `image` (a texture and the set of coordinates it is read on).
fn blend_graph(color: V3, alpha: f32, image: Option<(usize, u32)>) -> MaterialGraph {
    let mut graph = MaterialGraph::new("blend");
    let mut base = graph.push(MaterialNode::ConstantColor(color));
    if let Some((texture, set)) = image {
        let uv = graph.push(match set {
            0 => MaterialNode::TexCoord,
            _ => MaterialNode::TexCoord1,
        });
        let texel = graph.push(MaterialNode::ImageTexture {
            texture,
            uv: Some(uv),
        });
        base = graph.push(MaterialNode::MultiplyColor { a: texel, b: base });
    }
    let rough = graph.push(MaterialNode::ConstantFloat(1.0));
    let out = graph.push(MaterialNode::PrincipledBsdf {
        base_color: base,
        roughness: rough,
        metallic: None,
        emission: None,
        normal: None,
        sheen: 0.0,
        sss: 0.0,
        sss_radius: 0.0,
        transmission: 0.0,
        ior: 1.5,
    });
    graph.set_output(out);
    graph.cutout = Some(AlphaCutout {
        cutoff: None,
        factor: alpha,
        texture: image.map(|(texture, _)| texture),
        transform: Default::default(),
        uv_set: image.map_or(0, |(_, set)| set),
    });
    graph
}

/// A [`blend_graph`] of a flat colour, added to the scene.
fn blended(b: &mut SceneBuilder, color: V3, alpha: f32) -> usize {
    b.add_material_graph(blend_graph(color, alpha, None))
}

/// An unlit [`blended`] sheet `center ± u ± v`.
fn sheet(b: &mut SceneBuilder, center: V3, u: V3, v: V3, color: V3, alpha: f32) {
    let graph = blended(b, color, alpha);
    let mesh = b.mesh(quad(center, u, v));
    let unlit = Material {
        base: color,
        unlit: true,
        ..Material::default()
    };
    b.instance_with_graphs("sheet", mesh, still(), vec![unlit], vec![Some(graph)]);
}

#[test]
fn a_blended_surface_shows_what_is_behind_it_by_its_alpha() {
    let mut b = SceneBuilder::new();
    let red = v3(1.0, 0.0, 0.0);
    let (x, z) = (v3(1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0));
    sheet(&mut b, V3::ZERO, x, z, red, 0.25);
    let scene = b.finish(Ground::none(), sky(0.5));
    let seen = look(&scene, v3(0.0, -3.0, 0.0), V3::ZERO, 4096);
    // A quarter the sheet, three quarters the sky.
    assert_near(seen, v3(0.625, 0.375, 0.375), 0.01);
}

/// A floor lit by `lights` and `env`, with a black sheet of `alpha` over it when given.
fn under_a_sheet(alpha: Option<f32>, material: Material, lights: &[Light], env: Environment) -> V3 {
    let mut b = SceneBuilder::new();
    if let Some(alpha) = alpha {
        let (x, y) = (v3(1000.0, 0.0, 0.0), v3(0.0, 1000.0, 0.0));
        sheet(&mut b, v3(0.0, 0.0, 0.6), x, y, V3::ZERO, alpha);
    }
    for &light in lights {
        b.light(light);
    }
    let scene = b.finish(floor(0.0, material), env);
    look(&scene, v3(0.0, -0.4, 0.4), V3::ZERO, 4096)
}

#[test]
fn a_blended_surface_dims_shadow_rays_by_what_it_covers() {
    let sun = Light::Directional {
        toward: v3(0.0, 0.0, 1.0),
        irradiance: V3::splat(2.0),
        angle: 0.0,
    };
    let open = under_a_sheet(None, matte(0.5), &[sun], sky(0.0));
    assert!(open.max_comp() > 0.1, "{open:?}");
    let covered = under_a_sheet(Some(0.4), matte(0.5), &[sun], sky(0.0));
    assert_near(covered, open * 0.6, 0.01);
}

/// Sampled lights and bounced rays cross the sheet by the same share, so their weights still
/// add up to one.
#[test]
fn a_blended_surface_dims_every_way_of_finding_a_light() {
    let mirror = Material {
        base: V3::splat(0.8),
        metallic: 1.0,
        roughness: 0.15,
        ..Material::default()
    };
    let area = Light::facing(v3(0.0, 1.2, 1.2), V3::ZERO, 1.0, 1.0, V3::splat(4.0));
    type Case = (&'static str, Vec<Light>, fn() -> Environment);
    let cases: [Case; 3] = [
        ("area light", vec![area], || sky(0.0)),
        ("softbox", Vec::new(), || card(false)),
        ("environment map", Vec::new(), || {
            sky(0.0).with_map(flat_map(V3::splat(0.7)))
        }),
    ];
    for (name, lights, env) in cases {
        let open = under_a_sheet(None, mirror, &lights, env());
        assert!(open.max_comp() > 0.05, "{name}: {open:?}");
        let covered = under_a_sheet(Some(0.4), mirror, &lights, env());
        assert_near(covered, open * 0.6, 0.03);
    }
}

/// A material graph of `color`, cut out where the alpha of `texture` is below one half.
#[cfg(feature = "gpu")]
fn cutout_graph(b: &mut SceneBuilder, texture: usize, color: V3) -> usize {
    let mut graph = MaterialGraph::new("cutout");
    let factor = graph.push(MaterialNode::ConstantColor(color));
    let uv = graph.push(MaterialNode::TexCoord);
    let image = graph.push(MaterialNode::ImageTexture {
        texture,
        uv: Some(uv),
    });
    let base = graph.push(MaterialNode::MultiplyColor {
        a: image,
        b: factor,
    });
    let rough = graph.push(MaterialNode::ConstantFloat(0.8));
    let out = graph.push(MaterialNode::PrincipledBsdf {
        base_color: base,
        roughness: rough,
        metallic: None,
        emission: None,
        normal: None,
        sheen: 0.0,
        sss: 0.0,
        sss_radius: 0.0,
        transmission: 0.0,
        ior: 1.5,
    });
    graph.set_output(out);
    graph.cutout = Some(AlphaCutout {
        cutoff: Some(0.5),
        factor: 1.0,
        texture: Some(texture),
        transform: Default::default(),
        uv_set: 0,
    });
    b.add_material_graph(graph)
}

/// A cutout and a pane between a light and the floor.
#[cfg(feature = "gpu")]
fn cutout_shadow_scene() -> Scene {
    let mut b = SceneBuilder::new();
    let checks: Vec<[f32; 4]> = (0..64)
        .map(|i| {
            let on = (i % 8 + i / 8) % 2 == 0;
            [1.0, 1.0, 1.0, f32::from(u8::from(on))]
        })
        .collect();
    let texture = b.add_texture(TextureImage::new(8, 8, checks).expect("texture"));
    let graph = cutout_graph(&mut b, texture, v3(0.9, 0.3, 0.2));
    let grille = b.mesh(quad(
        v3(-0.6, 0.0, 0.6),
        v3(0.5, 0.0, 0.0),
        v3(0.0, 0.5, 0.0),
    ));
    b.instance_with_graphs(
        "grille",
        grille,
        still(),
        vec![matte(0.5)],
        vec![Some(graph)],
    );
    let pane = b.mesh(quad(
        v3(0.6, 0.0, 0.6),
        v3(0.5, 0.0, 0.0),
        v3(0.0, 0.5, 0.0),
    ));
    b.instance(
        pane,
        still(),
        vec![Material {
            base: v3(0.3, 0.6, 1.0),
            thin_walled: true,
            ..glass()
        }],
    );
    b.light(Light::Directional {
        toward: v3(0.0, -0.3, 0.95).norm(),
        irradiance: V3::splat(2.5),
        angle: 0.0,
    });
    b.finish(floor(0.0, matte(0.7)), sky(0.15))
}

/// Blended sheets over a floor: one fading by its texture on the second set of coordinates and
/// its vertex colours, and one that is lit, under a sun and an area light.
#[cfg(feature = "gpu")]
fn veil_scene() -> Scene {
    let mut b = SceneBuilder::new();
    let ramp: Vec<[f32; 4]> = (0..64)
        .map(|i| [1.0, 1.0, 1.0, (i / 8) as f32 / 7.0])
        .collect();
    let texture = b.add_texture(TextureImage::new(8, 8, ramp).expect("texture"));
    let textured = b.add_material_graph(blend_graph(v3(0.9, 0.8, 0.7), 1.0, Some((texture, 1))));
    let mut data = quad(v3(-0.5, 0.0, 0.5), v3(0.45, 0.0, 0.0), v3(0.0, 0.0, 0.45));
    // The second set runs across the ramp where the first runs along it.
    data.uv1 = data.uv.iter().map(|&[u, v]| [v, u]).collect();
    data.color = vec![
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 0.4, 0.4, 1.0],
        [0.4, 1.0, 0.4, 0.5],
        [0.4, 0.4, 1.0, 0.5],
    ];
    let veil = b.mesh(data);
    b.instance_with_graphs(
        "veil",
        veil,
        still(),
        vec![matte(0.5)],
        vec![Some(textured)],
    );
    let lit = blended(&mut b, v3(0.2, 0.5, 0.9), 0.5);
    let pane = b.mesh(quad(
        v3(0.5, 0.0, 0.6),
        v3(0.4, 0.0, 0.1),
        v3(0.0, 0.45, 0.2),
    ));
    b.instance_with_graphs("pane", pane, still(), vec![matte(0.5)], vec![Some(lit)]);
    b.light(Light::Directional {
        toward: v3(0.2, -0.3, 0.93).norm(),
        irradiance: V3::splat(2.0),
        angle: 0.0,
    });
    b.light(Light::facing(
        v3(-1.0, 0.8, 1.6),
        V3::ZERO,
        0.8,
        0.8,
        v3(2.0, 2.5, 3.0),
    ));
    b.finish(floor(0.0, matte(0.7)), sky(0.2))
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_blended_surfaces() {
    assert_backends_agree("veils", &veil_scene(), &wide_camera(v3(0.0, -2.4, 1.8)));
}

/// A mirror floor seen from under a pane that covers it, with every kind of light that
/// bounced rays can find on the far side of the pane.
#[cfg(feature = "gpu")]
fn mirror_under_glass_scene() -> Scene {
    let mut b = SceneBuilder::new();
    let block = b.mesh(cuboid(v3(0.25, 0.25, 0.25)));
    b.instance(block, still(), vec![matte(0.7)]);
    let pane = b.mesh(quad(
        v3(0.0, 0.0, 1.0),
        v3(8.0, 0.0, 0.0),
        v3(0.0, 8.0, 0.0),
    ));
    b.instance(
        pane,
        still(),
        vec![Material {
            base: v3(0.9, 1.0, 0.9),
            thin_walled: true,
            ..glass()
        }],
    );
    b.light(Light::facing(
        v3(-0.8, 2.2, 2.2),
        V3::ZERO,
        1.6,
        1.0,
        v3(2.5, 1.2, 0.6),
    ));
    let card = Softbox::new(v3(0.6, 0.7, 0.6), 0.3, 0.3, 0.0, v3(0.5, 1.0, 2.0));
    let env = Environment::new(V3::ZERO, V3::ZERO, vec![card]).with_map(patch_map());
    let mirror = Material {
        base: V3::splat(0.85),
        metallic: 1.0,
        roughness: 0.08,
        ..Material::default()
    };
    b.finish(floor(-0.25, mirror), env)
}

/// A half-clear ball and a mirrored glass solid under a turned, brightened environment map.
#[cfg(feature = "gpu")]
fn turned_sky_scene() -> Scene {
    let mut b = SceneBuilder::new();
    let ball = b.mesh(sphere(0.45, 32));
    b.instance(
        ball,
        Affine::srt(1.0, 0.0, 0.0, 0.0, v3(-0.6, 0.0, 0.05)),
        vec![Material {
            base: v3(0.9, 0.6, 0.4),
            transmission: 0.5,
            ..glass()
        }],
    );
    // Mirrored in X, which turns the triangles inside out.
    let mirrored = Affine {
        c0: v3(-1.0, 0.0, 0.0),
        c1: v3(0.0, 1.0, 0.0),
        c2: v3(0.0, 0.0, 1.0),
        t: v3(0.6, 0.0, 0.05),
    };
    b.instance(
        ball,
        mirrored,
        vec![Material {
            base: v3(0.95, 1.0, 0.95),
            absorption: v3(2.0, 0.3, 0.8),
            ..glass()
        }],
    );
    b.light(Light::Directional {
        toward: v3(0.1, -0.3, 0.95).norm(),
        irradiance: V3::splat(1.5),
        angle: 0.05,
    });
    let mut map = patch_map();
    map.rotation = 2.0;
    map.intensity = 2.5;
    b.finish(floor(-0.45, matte(0.6)), sky(0.0).with_map(map))
}

/// A glass ball and pane with highlights from every light that no ray can hit.
#[cfg(feature = "gpu")]
fn glint_scene() -> Scene {
    let mut b = SceneBuilder::new();
    let ball = b.mesh(sphere(0.5, 32));
    b.instance(
        ball,
        Affine::srt(1.0, 0.0, 0.0, 0.0, v3(-0.45, 0.0, 0.1)),
        vec![Material {
            roughness: 0.3,
            ..glass()
        }],
    );
    let pane = b.mesh(quad(
        v3(0.65, 0.0, 0.1),
        v3(0.45, 0.0, 0.0),
        v3(0.0, 0.35, 0.35),
    ));
    b.instance(
        pane,
        still(),
        vec![Material {
            roughness: 0.5,
            thin_walled: true,
            ..glass()
        }],
    );
    b.light(Light::Directional {
        toward: v3(0.2, 0.5, 0.85).norm(),
        irradiance: v3(4.0, 3.0, 2.0),
        angle: 0.1,
    });
    b.light(Light::Point {
        position: v3(-1.5, -0.8, 1.2),
        intensity: v3(2.0, 6.0, 8.0),
        radius: 0.1,
        falloff: rust_motion_raytrace::Falloff::InverseSquare { range: None },
    });
    b.light(Light::Spot {
        position: v3(1.5, -0.6, 1.4),
        direction: v3(-1.2, 0.6, -1.3).norm(),
        intensity: v3(6.0, 2.0, 6.0),
        radius: 0.0,
        falloff: rust_motion_raytrace::Falloff::InverseSquare { range: None },
        cos_inner: 0.97,
        cos_outer: 0.9,
    });
    b.finish(floor(-0.45, matte(0.2)), sky(0.02))
}

/// A `gpu-bvh` render, or `None` where it refuses the features of the scene: the Windows
/// software adapter (WARP).
#[cfg(feature = "gpu")]
fn gpu_bvh_render(
    what: &str,
    session: &rust_motion_raytrace::gpu::bvh::GpuBvhSession,
    scene: &Scene,
    cam: &Camera,
    settings: &Settings,
    grade: &rust_motion_raytrace::Grade,
) -> Option<rust_motion_raytrace::gpu::GpuRendered> {
    match session.try_render_scene(scene, cam, settings, grade, false) {
        Ok(image) => Some(image),
        Err(GpuError::Unsupported(why)) if session.adapter.ends_with("(Dx12, Cpu)") => {
            println!("SKIPPED {what}: {why}");
            None
        }
        Err(error) => panic!("{what}: {error}"),
    }
}

#[cfg(feature = "gpu")]
fn assert_backends_agree(name: &str, scene: &Scene, cam: &Camera) {
    assert_backends_agree_at(name, scene, cam, 5);
}

/// Renders one scene with the CPU reference and a GPU backend and compares the developed images.
#[cfg(feature = "gpu")]
fn assert_backends_agree_at(name: &str, scene: &Scene, cam: &Camera, depth: u32) {
    use rust_motion_raytrace::gpu::bvh::{AccelBackend, GpuBvhSession};
    use rust_motion_raytrace::{develop, Grade, ToneMap};

    let settings = Settings {
        width: 40,
        height: 30,
        spp: 768,
        noise: 0.0,
        depth,
        seed: 5,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    let grade = Grade {
        exposure: 1.0,
        bloom: 0.0,
        vignette: 0.0,
        saturation: 1.0,
        tonemap: ToneMap::Neutral,
    };
    let (linear, _) = render(scene, cam, &settings);
    let cpu = develop(&linear, settings.width, settings.height, &grade);
    let check = |backend: &str, gpu: &[u8]| {
        let count = (cpu.len() / 3) as f64;
        let mut bias = [0.0f64; 3];
        let mut error = 0.0f64;
        for (i, (&a, &b)) in cpu.iter().zip(gpu).enumerate() {
            let difference = (f64::from(a) - f64::from(b)) / 255.0;
            bias[i % 3] += difference / count;
            error += difference.abs() / (count * 3.0);
        }
        println!("{name} on {backend}: mean error {error:.4}, bias {bias:?}");
        assert!(error < 0.025, "{name} on {backend}: mean error {error}");
        assert!(
            bias.iter().all(|b| b.abs() < 0.006),
            "{name} on {backend}: bias {bias:?}"
        );
    };
    let made = GpuBvhSession::new(AccelBackend::GpuBvh);
    let what = format!("{name} on gpu-bvh");
    if let Some(session) = session_or_skip(&what, made) {
        if let Some(image) = gpu_bvh_render(&what, &session, scene, cam, &settings, &grade) {
            check("gpu-bvh", &image.rgb);
        }
    }
    #[cfg(all(target_os = "macos", feature = "metal-rt"))]
    if let Some(session) = session_or_skip(
        &format!("{name} on metal-rt"),
        rust_motion_raytrace::gpu::metal_rt::MetalRtSession::new(),
    ) {
        let image = session
            .try_render_scene(scene, cam, &settings, &grade, false)
            .expect("metal-rt renders");
        check("metal-rt", &image.rgb);
    }
}

#[cfg(feature = "gpu")]
fn wide_camera(eye: V3) -> Camera {
    Camera {
        fov: 40.0,
        ..camera(eye, v3(0.0, 0.0, 0.0))
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_glass_and_environment_maps() {
    assert_backends_agree("glass", &glass_scene(), &wide_camera(v3(0.0, -3.6, 1.0)));
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_a_backdrop() {
    let paint = Material {
        base: v3(0.7, 0.3, 0.2),
        roughness: 0.4,
        ..Material::default()
    };
    let (b, _) = place(sphere(0.6, 48), paint);
    let env = sky(0.6).with_backdrop(v3(0.05, 0.3, 0.6));
    assert_backends_agree(
        "backdrop",
        &b.finish(Ground::none(), env),
        &wide_camera(v3(0.0, -3.0, 1.0)),
    );
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_local_lights() {
    assert_backends_agree("lights", &lights_scene(), &wide_camera(v3(0.0, -3.0, 2.2)));
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_cutout_and_glass_shadows() {
    assert_backends_agree(
        "cutout",
        &cutout_shadow_scene(),
        &wide_camera(v3(0.0, -2.4, 2.4)),
    );
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_mirrors_under_glass() {
    assert_backends_agree(
        "mirror",
        &mirror_under_glass_scene(),
        &wide_camera(v3(0.0, -1.6, 0.8)),
    );
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_with_a_single_bounce() {
    let eye = v3(0.0, -1.6, 0.8);
    let scene = mirror_under_glass_scene();
    assert_backends_agree_at("one bounce", &scene, &wide_camera(eye), 1);
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_with_a_turned_sky_and_mirrored_glass() {
    let scene = turned_sky_scene();
    assert_backends_agree("turned sky", &scene, &wide_camera(v3(0.0, -2.8, 1.3)));
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_metals_with_bent_normals() {
    let mut b = SceneBuilder::new();
    let tile = b.mesh(leaning_tile(1.0));
    for (x, roughness) in [(-2.1, 0.05), (0.0, 0.2), (2.1, 0.45)] {
        b.instance(
            tile,
            Affine::srt(1.0, 0.0, 0.0, 0.0, v3(x, 0.0, 0.0)),
            vec![Material {
                base: v3(0.9, 0.7, 0.4),
                roughness,
                metallic: 1.0,
                ..Material::default()
            }],
        );
    }
    let env = Environment::new(v3(0.9, 0.9, 1.0), v3(0.2, 0.15, 0.1), Vec::new());
    let scene = b.finish(Ground::none(), env);
    assert_backends_agree("bent metals", &scene, &wide_camera(v3(0.0, -4.0, 8.0)));
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_glints() {
    assert_backends_agree("glints", &glint_scene(), &wide_camera(v3(0.0, -2.6, 1.4)));
}

/// One session renders two cutout scenes from two threads, and each keeps its own holes.
#[cfg(all(target_os = "macos", feature = "metal-rt"))]
#[test]
fn metal_rt_renders_at_the_same_time_keep_their_own_cutouts() {
    use rust_motion_raytrace::gpu::metal_rt::MetalRtSession;
    use rust_motion_raytrace::{Grade, ToneMap};

    let Some(session) = session_or_skip("concurrent renders on metal-rt", MetalRtSession::new())
    else {
        return;
    };
    // A card with its left or its right half cut away.
    let scene = |left: bool| {
        let texels = (0..16)
            .map(|i| [1.0, 1.0, 1.0, f32::from(u8::from((i % 4 < 2) == left))])
            .collect();
        let mut b = SceneBuilder::new();
        let texture = b.add_texture(TextureImage::new(4, 4, texels).expect("texture"));
        let graph = cutout_graph(&mut b, texture, v3(0.9, 0.2, 0.1));
        let card = b.mesh(quad(V3::ZERO, v3(1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0)));
        b.instance_with_graphs("card", card, still(), vec![matte(0.5)], vec![Some(graph)]);
        b.finish(Ground::none(), sky(0.5))
    };
    let settings = Settings {
        width: 64,
        height: 64,
        spp: 64,
        noise: 0.0,
        depth: 2,
        seed: 3,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    let grade = Grade {
        exposure: 1.0,
        bloom: 0.0,
        vignette: 0.0,
        saturation: 1.0,
        tonemap: ToneMap::Neutral,
    };
    let cam = wide_camera(v3(0.0, -3.0, 0.0));
    let render = |scene: &Scene| {
        session
            .try_render_scene(scene, &cam, &settings, &grade, false)
            .expect("metal-rt renders")
            .rgb
    };
    let scenes = [scene(true), scene(false)];
    let alone = [render(&scenes[0]), render(&scenes[1])];
    assert_ne!(alone[0], alone[1]);
    std::thread::scope(|threads| {
        for (scene, alone) in scenes.iter().zip(&alone) {
            let render = &render;
            threads.spawn(move || {
                for _ in 0..40 {
                    assert_eq!(&render(scene), alone, "another render's cutouts were used");
                }
            });
        }
    });
}

/// A session that keeps its cache across scene changes renders what a fresh one renders.
#[cfg(all(target_os = "macos", feature = "metal-rt"))]
#[test]
fn a_reused_metal_rt_session_matches_a_fresh_one() {
    use rust_motion_raytrace::gpu::metal_rt::MetalRtSession;
    use rust_motion_raytrace::{Grade, ToneMap};

    #[derive(Clone, Copy, Debug)]
    struct Look {
        green: bool,
        mirrored_uv: bool,
        lamp: f32,
        bright_map: bool,
        holes: f32,
    }
    let scene = |look: Look| {
        // Two colours side by side, with a see-through bottom row.
        let texels = (0..16)
            .map(|i| {
                let left = i % 4 < 2;
                let color = if left {
                    [1.0, 0.1, 0.1]
                } else {
                    [0.1, 0.1, 1.0]
                };
                let [r, g, b] = color;
                let color = if look.green { [g, r, b] } else { color };
                [color[0], color[1], color[2], f32::from(u8::from(i >= 4))]
            })
            .collect();
        let mut b = SceneBuilder::new();
        let texture = b.add_texture(TextureImage::new(4, 4, texels).expect("texture"));
        let graph = cutout_graph(&mut b, texture, V3::splat(look.holes));
        let mut card = quad(v3(0.0, 0.0, 0.2), v3(0.8, 0.0, 0.0), v3(0.0, 0.0, 0.8));
        if look.mirrored_uv {
            for uv in &mut card.uv {
                uv[0] = 1.0 - uv[0];
            }
        }
        let card = b.mesh(card);
        b.instance_with_graphs("card", card, still(), vec![matte(0.5)], vec![Some(graph)]);
        b.light(Light::facing(
            v3(0.0, -1.5, 1.5),
            V3::ZERO,
            1.0,
            1.0,
            V3::splat(look.lamp),
        ));
        let map = flat_map(V3::splat(if look.bright_map { 1.0 } else { 0.2 }));
        b.finish(floor(-0.6, matte(0.6)), sky(0.0).with_map(map))
    };
    let Some(mut reused) = session_or_skip("a reused metal-rt session", MetalRtSession::new())
    else {
        return;
    };
    let settings = Settings {
        width: 48,
        height: 48,
        spp: 16,
        noise: 0.0,
        depth: 3,
        seed: 3,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    let grade = Grade {
        exposure: 1.0,
        bloom: 0.0,
        vignette: 0.0,
        saturation: 1.0,
        tonemap: ToneMap::Neutral,
    };
    let cam = wide_camera(v3(0.0, -3.0, 0.6));
    let mut look = Look {
        green: false,
        mirrored_uv: false,
        lamp: 2.0,
        bright_map: false,
        holes: 1.0,
    };
    let changes: [fn(&mut Look); 5] = [
        |l| l.green = true,
        |l| l.mirrored_uv = true,
        |l| l.lamp = 6.0,
        |l| l.bright_map = true,
        |l| l.holes = 0.9,
    ];
    let mut before = reused
        .try_render_scene_cached(&scene(look), &cam, &settings, &grade, false)
        .expect("metal-rt renders")
        .rgb;
    for change in changes {
        change(&mut look);
        let changed = scene(look);
        let kept = reused
            .try_render_scene_cached(&changed, &cam, &settings, &grade, false)
            .expect("metal-rt renders")
            .rgb;
        let fresh = reused
            .try_render_scene(&changed, &cam, &settings, &grade, false)
            .expect("metal-rt renders")
            .rgb;
        assert_ne!(fresh, before, "the change must show: {look:?}");
        assert!(kept == fresh, "the cache kept something stale: {look:?}");
        before = fresh;
    }
}

/// A bounce straight up has no heading in the environment map. The GPU returned a NaN there,
/// which blacked out the whole pixel. About one bounce in 17 million goes exactly straight up,
/// so this takes many samples; the seed is fixed.
#[cfg(feature = "gpu")]
#[test]
fn gpu_environment_lookups_survive_a_vertical_bounce() {
    use rust_motion_raytrace::gpu::bvh::{AccelBackend, GpuBvhSession};
    use rust_motion_raytrace::{Grade, ToneMap};

    let scene = SceneBuilder::new().finish(floor(0.0, matte(0.6)), sky(0.0).with_map(patch_map()));
    let settings = Settings {
        width: 640,
        height: 480,
        spp: 512,
        noise: 0.0,
        depth: 2,
        seed: 5,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    let grade = Grade {
        exposure: 1.0,
        bloom: 0.0,
        vignette: 0.0,
        saturation: 1.0,
        tonemap: ToneMap::Neutral,
    };
    let cam = wide_camera(v3(0.0, -2.0, 2.0));
    let check = |backend: &str, rgb: &[u8]| {
        let dead = rgb.chunks(3).filter(|p| p.iter().all(|&c| c < 8)).count();
        assert_eq!(dead, 0, "black pixels on a lit floor ({backend})");
    };
    let made = GpuBvhSession::new(AccelBackend::GpuBvh);
    let what = "the vertical bounce test on gpu-bvh";
    if let Some(session) = session_or_skip(what, made) {
        if let Some(image) = gpu_bvh_render(what, &session, &scene, &cam, &settings, &grade) {
            check("gpu-bvh", &image.rgb);
        }
    }
    #[cfg(all(target_os = "macos", feature = "metal-rt"))]
    if let Some(session) = session_or_skip(
        "the vertical bounce test on metal-rt",
        rust_motion_raytrace::gpu::metal_rt::MetalRtSession::new(),
    ) {
        let image = session
            .try_render_scene(&scene, &cam, &settings, &grade, false)
            .expect("metal-rt renders");
        check("metal-rt", &image.rgb);
    }
}

/// Light that fills every direction alike: an even sky over a ground that shows the same
/// radiance without being lit.
fn evenly_lit(b: SceneBuilder, radiance: f32) -> Scene {
    let ground = Material {
        base: V3::splat(radiance),
        unlit: true,
        ..matte(0.0)
    };
    b.finish(floor(-8.0, ground), sky(radiance))
}

/// Glass smooth enough to act as a mirror-like interface.
fn polished() -> Material {
    Material {
        roughness: 0.0,
        ..glass()
    }
}

/// A ball of glass of radius 1 around an index-matched core of radius 0.5. Only the outer
/// shell, one unit of it on the way through the middle, absorbs.
fn matched_core() -> Scene {
    let shell = Material {
        absorption: V3::splat(1.0),
        ..polished()
    };
    let mut b = SceneBuilder::new();
    for (radius, material) in [(1.0, shell), (0.5, polished())] {
        let mesh = b.mesh(sphere(radius, 96));
        b.instance(mesh, still(), vec![material]);
    }
    evenly_lit(b, 0.5)
}

#[test]
fn a_camera_inside_glass_sees_the_sky_compressed_into_it() {
    // Radiance over the index squared is what a ray keeps, so glass of index 1.5 holds 2.25
    // times the radiance of the air around it.
    let (b, _) = place(sphere(1.0, 96), polished());
    let got = look(&evenly_lit(b, 0.5), V3::ZERO, v3(1.0, 0.0, 0.0), 1024);
    assert_near(got, V3::splat(0.5 * 2.25), 0.02);
}

#[test]
fn a_solid_inside_another_is_in_its_medium() {
    let got = look(&matched_core(), v3(-6.0, 0.0, 0.0), V3::ZERO, 4096);
    // Matched faces cannot be seen: what is left is one pane of 4 % faces around one unit of
    // absorbing glass.
    let (f, a) = (0.04f32, (-1.0f32).exp());
    let k = 1.0 - f * f * a * a;
    let reflected = f + (1.0 - f) * (1.0 - f) * f * a * a / k;
    let passed = (1.0 - f) * (1.0 - f) * a / k;
    assert_near(got, V3::splat(0.5 * (reflected + passed)), 0.02);
}

#[test]
fn a_shadow_ray_is_absorbed_by_the_medium_it_is_in() {
    let got = matched_core().transmittance(v3(-6.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), f32::MAX);
    assert_near(got, V3::splat(0.96 * 0.96 * (-1.0f32).exp()), 0.005);
}

#[test]
fn both_ways_of_finding_a_light_agree_under_glass() {
    // A matte card sealed in a slab. A bounced ray finds an even sky by refracting out of the
    // slab; an even environment map is also sampled straight through its face.
    let card_in_glass = |env: Environment| {
        let (mut b, _) = place(cuboid(v3(50.0, 50.0, 0.5)), polished());
        let card = b.mesh(quad(V3::ZERO, v3(20.0, 0.0, 0.0), v3(0.0, 20.0, 0.0)));
        b.instance(card, still(), vec![matte(0.5)]);
        b.finish(Ground::none(), env)
    };
    let seen = |env| look(&card_in_glass(env), v3(0.0, -2.5, 2.5), V3::ZERO, 4096);
    let bounced = seen(sky(0.5));
    let sampled = seen(sky(0.0).with_map(flat_map(V3::splat(0.5))));
    // The straight sample takes the diffuse lobe a little off the angle that light arrives at.
    assert_near(sampled, bounced, 0.1);
}

/// A dense core inside a ball of tinted glass, beside a matte card sealed in a slab.
#[cfg(feature = "gpu")]
fn nested_glass_scene() -> Scene {
    let mut b = SceneBuilder::new();
    let at = |x: f32| Affine::srt(1.0, 0.0, 0.0, 0.0, v3(x, 0.0, 0.0));
    let shell = b.mesh(sphere(0.55, 48));
    let tinted = Material {
        absorption: v3(0.2, 1.2, 2.4),
        ..glass()
    };
    b.instance(shell, at(-0.6), vec![tinted]);
    let core = b.mesh(sphere(0.3, 32));
    let dense = Material {
        ior: 2.2,
        ..glass()
    };
    b.instance(core, at(-0.6), vec![dense]);
    let slab = b.mesh(cuboid(v3(0.5, 0.5, 0.25)));
    b.instance(slab, at(0.6), vec![glass()]);
    let card = b.mesh(quad(V3::ZERO, v3(0.3, 0.0, 0.0), v3(0.0, 0.3, 0.0)));
    let red = Material {
        base: v3(0.8, 0.15, 0.1),
        ..matte(0.5)
    };
    b.instance(card, at(0.6), vec![red]);
    let env = sky(0.0).with_map(patch_map());
    b.finish(floor(-0.56, matte(0.4)), env)
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_nested_glass() {
    let scene = nested_glass_scene();
    assert_backends_agree_at("nested glass", &scene, &wide_camera(v3(0.0, -3.0, 1.6)), 6);
    // From inside the tinted ball, where the sky is compressed.
    let inside = Camera {
        fov: 80.0,
        ..camera(v3(-0.6, -0.42, 0.0), v3(-0.6, 0.0, 0.0))
    };
    assert_backends_agree_at("inside glass", &scene, &inside, 6);
}

#[test]
fn a_dispersive_solid_has_an_index_for_each_colour() {
    // `KHR_materials_dispersion` puts red and blue 0.025 (ior - 1) dispersion either side of
    // the index: 1.45, 1.5 and 1.55 here. The sky seen from inside shows each, squared.
    let dispersive = Material {
        dispersion: 4.0,
        ..polished()
    };
    let (b, _) = place(sphere(1.0, 96), dispersive);
    let got = look(&evenly_lit(b, 0.5), V3::ZERO, v3(1.0, 0.0, 0.0), 8192);
    let squares = v3(1.45 * 1.45, 1.5 * 1.5, 1.55 * 1.55);
    assert_near(got, squares * 0.5, 0.02);
}

#[test]
fn dispersion_adds_no_colour_to_an_even_surrounding() {
    let dispersive = Material {
        dispersion: 4.0,
        ..polished()
    };
    let (b, _) = place(sphere(1.0, 96), dispersive);
    let scene = evenly_lit(b, 0.5);
    for x in [0.0f32, 0.8] {
        let got = look(&scene, v3(x, -6.0, 0.0), v3(x, 0.0, 0.0), 8192);
        assert_near(got, V3::splat(0.5), 0.02);
    }
}

/// A prism under the camera, thicker toward +x, whose top is level and whose bottom slopes.
fn wedge() -> MeshData {
    let mut data = MeshData::default();
    let (y, up) = (v3(0.0, 2.0, 0.0), v3(0.0, 0.0, 1.0));
    let mut add = |face: MeshData| {
        let base = data.pos.len() as u32;
        for i in 0..face.pos.len() {
            data.push_uv(face.pos[i], face.nrm[i], face.uv[i]);
        }
        for (t, slot) in face.tris {
            data.tri(base + t[0], base + t[1], base + t[2], slot);
        }
    };
    add(quad(v3(0.0, 0.0, 1.2), v3(1.0, 0.0, 0.0), y));
    add(quad(v3(0.0, 0.0, 0.9), y, v3(1.0, 0.0, -0.3)));
    add(quad(v3(1.0, 0.0, 0.9), y, up * 0.3));
    // The two triangular ends.
    for (end, order) in [(-2.0f32, [0, 2, 1]), (2.0, [0, 1, 2])] {
        let corners = [v3(-1.0, end, 1.2), v3(1.0, end, 1.2), v3(1.0, end, 0.6)];
        let n = v3(0.0, end.signum(), 0.0);
        let ids = order.map(|i: usize| data.push_uv(corners[i], n, [0.0, 0.0]));
        data.tri(ids[0], ids[1], ids[2], 0);
    }
    data
}

/// The wedge over an unlit floor that brightens toward +x.
fn over_a_wedge(dispersion: f32) -> Scene {
    let material = Material {
        dispersion,
        ..polished()
    };
    let (b, _) = place(wedge(), material);
    let ramp = Ground {
        z: -4.0,
        material: Material {
            unlit: true,
            ..matte(0.0)
        },
        other: V3::splat(1.0),
        gradient: v3(0.25, 0.0, 0.0),
    };
    b.finish(ramp, sky(0.5))
}

#[test]
fn a_dispersive_prism_bends_blue_further_than_red() {
    let seen = |dispersion| look(&over_a_wedge(dispersion), v3(0.0, 0.0, 6.0), V3::ZERO, 4096);
    let plain = seen(0.0);
    assert!((plain.x - plain.z).abs() < 1e-4, "{plain:?}");
    // Blue lands about 0.16 further up the floor than red.
    let split = seen(4.0);
    assert!(split.z - split.x > 0.03, "{split:?}");
}

/// A dispersive ball and prism over a bright ramp under a patch of sky.
#[cfg(feature = "gpu")]
fn dispersive_scene() -> Scene {
    let mut b = SceneBuilder::new();
    let gem = Material {
        dispersion: 6.0,
        ior: 1.8,
        ..glass()
    };
    let ball = b.mesh(sphere(0.55, 48));
    b.instance(
        ball,
        Affine::srt(1.0, 0.0, 0.0, 0.0, v3(-0.6, 0.0, 0.0)),
        vec![gem],
    );
    let prism = b.mesh(wedge());
    b.instance(
        prism,
        Affine::srt(0.4, 0.0, 0.0, 0.0, v3(0.6, 0.0, -0.3)),
        vec![gem],
    );
    let ramp = Ground {
        z: -0.56,
        material: matte(0.05),
        other: V3::splat(0.9),
        gradient: v3(0.5, 0.0, 0.0),
    };
    b.finish(ramp, sky(0.0).with_map(patch_map()))
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_dispersion() {
    assert_backends_agree_at(
        "dispersion",
        &dispersive_scene(),
        &wide_camera(v3(0.0, -2.4, 2.2)),
        6,
    );
}

/// The mean radiance over a narrow view, with or without caustics.
fn gaze(scene: &Scene, eye: V3, target: V3, spp: u32, depth: u32, caustics: bool) -> V3 {
    let settings = Settings {
        width: 4,
        height: 4,
        spp,
        noise: 0.0,
        depth,
        seed: 1,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics,
    };
    let (pixels, _) = render(scene, &camera(eye, target), &settings);
    let count = pixels.len() as f32;
    pixels.into_iter().fold(V3::ZERO, |a, b| a + b) * (1.0 / count)
}

/// A glass ball whose focus lies on the matte floor under it, lit from straight above.
fn ball_over_floor(panel: bool) -> Scene {
    let mut b = SceneBuilder::new();
    let ball = b.mesh(sphere(0.5, 64));
    b.instance(
        ball,
        Affine::srt(1.0, 0.0, 0.0, 0.0, v3(0.0, 0.0, 0.75)),
        vec![polished()],
    );
    let env = if panel {
        b.light(Light::Area {
            center: v3(0.0, 0.0, 8.0),
            half_u: v3(1.0, 0.0, 0.0),
            half_v: v3(0.0, -1.0, 0.0),
            radiance: V3::splat(20.0),
        });
        sky(0.0)
    } else {
        let softbox = Softbox::new(v3(0.0, 0.0, 1.0), 0.12, 0.12, 0.0, V3::splat(20.0));
        Environment::new(V3::ZERO, V3::ZERO, vec![softbox])
    };
    b.finish(floor(0.0, matte(0.5)), env)
}

#[test]
fn a_glass_ball_focuses_light_only_with_caustics() {
    // The camera sees the floor under the ball from the side, past the ball.
    let (eye, under) = (v3(0.0, -3.0, 1.5), V3::ZERO);
    let open = (v3(4.0, -3.0, 1.5), v3(4.0, 0.0, 0.0));
    for panel in [true, false] {
        for depth in [1, 6] {
            let scene = ball_over_floor(panel);
            let seen = |(eye, target), caustics| gaze(&scene, eye, target, 4096, depth, caustics);
            let straight = seen((eye, under), false);
            let focused = seen((eye, under), true);
            assert!(
                focused.x > 2.0 * straight.x,
                "panel {panel}, depth {depth}: {focused:?} against {straight:?}"
            );
            // Away from the ball there is nothing to focus.
            if depth == 6 {
                assert_near(seen(open, true), seen(open, false), 0.03);
            }
        }
    }
}

#[test]
fn caustics_change_nothing_where_glass_cannot_focus() {
    // A level slab between the floor and an even sky: bent or straight, the light is the same.
    let (mut b, _) = place(cuboid(v3(30.0, 30.0, 0.25)), polished());
    let card = b.mesh(quad(
        v3(0.0, 0.0, -1.0),
        v3(20.0, 0.0, 0.0),
        v3(0.0, 20.0, 0.0),
    ));
    b.instance(card, still(), vec![matte(0.5)]);
    let env = sky(0.0).with_map(flat_map(V3::splat(1.0)));
    let scene = b.finish(Ground::none(), env);
    let seen = |caustics| {
        gaze(
            &scene,
            v3(0.0, -2.5, 2.5),
            v3(0.0, 0.0, -1.0),
            4096,
            6,
            caustics,
        )
    };
    assert_near(seen(true), seen(false), 0.04);
}

#[test]
fn a_thin_pane_is_lit_through_the_same_way_with_caustics() {
    let pane = Material {
        thin_walled: true,
        ..polished()
    };
    let (b, _) = place(
        quad(v3(0.0, 0.0, 1.0), v3(3.0, 0.0, 0.0), v3(0.0, 3.0, 0.0)),
        pane,
    );
    let env = sky(0.0).with_map(flat_map(V3::splat(1.0)));
    let scene = b.finish(floor(0.0, matte(0.5)), env);
    let seen = |caustics| gaze(&scene, v3(0.0, -0.4, 0.4), V3::ZERO, 256, 6, caustics);
    assert_eq!(seen(true), seen(false));
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_caustics() {
    use rust_motion_raytrace::gpu::bvh::{AccelBackend, GpuBvhSession};
    use rust_motion_raytrace::{develop, Grade, ToneMap};

    // A panel and a softbox, both of which a glass ball focuses on the floor.
    let mut scene = ball_over_floor(true);
    scene.env = Environment::new(
        V3::splat(0.05),
        V3::splat(0.05),
        vec![Softbox::new(
            v3(0.6, 0.2, 1.0).norm(),
            0.2,
            0.2,
            0.0,
            v3(4.0, 3.0, 2.0),
        )],
    );
    let cam = wide_camera(v3(0.0, -3.0, 2.0));
    let settings = Settings {
        width: 40,
        height: 30,
        spp: 1536,
        noise: 0.0,
        depth: 5,
        seed: 5,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: true,
    };
    let grade = Grade {
        exposure: 1.0,
        bloom: 0.0,
        vignette: 0.0,
        saturation: 1.0,
        tonemap: ToneMap::Neutral,
    };
    let developed = |settings: &Settings| {
        let (linear, _) = render(&scene, &cam, settings);
        develop(&linear, settings.width, settings.height, &grade)
    };
    let cpu = developed(&settings);
    // The setting changes the picture, so a backend that ignored it could not match.
    let straight = developed(&Settings {
        caustics: false,
        ..settings
    });
    let apart = |a: &[u8], b: &[u8]| {
        a.iter()
            .zip(b)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() / 255.0)
            .sum::<f64>()
            / a.len() as f64
    };
    println!(
        "caustics against straight shadows: {:.4}",
        apart(&cpu, &straight)
    );
    let check = |backend: &str, gpu: &[u8]| {
        let count = cpu.len() as f64;
        let bias = cpu
            .iter()
            .zip(gpu)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)) / 255.0)
            .sum::<f64>()
            / count;
        let error = apart(&cpu, gpu);
        println!("caustics on {backend}: mean error {error:.4}, bias {bias:.4}");
        assert!(error < 0.025, "{backend}: mean error {error}");
        assert!(bias.abs() < 0.006, "{backend}: bias {bias}");
        assert!(apart(&straight, gpu) > 2.0 * error, "{backend} ignores it");
    };
    let made = GpuBvhSession::new(AccelBackend::GpuBvh);
    let what = "caustics on gpu-bvh";
    if let Some(session) = session_or_skip(what, made) {
        if let Some(image) = gpu_bvh_render(what, &session, &scene, &cam, &settings, &grade) {
            check("gpu-bvh", &image.rgb);
        }
    }
    #[cfg(all(target_os = "macos", feature = "metal-rt"))]
    if let Some(session) = session_or_skip(
        "caustics on metal-rt",
        rust_motion_raytrace::gpu::metal_rt::MetalRtSession::new(),
    ) {
        let image = session
            .try_render_scene(&scene, &cam, &settings, &grade, false)
            .expect("metal-rt renders");
        check("metal-rt", &image.rgb);
    }
}

/// Two blocks of clear glass that share the face at `x = 0`, added in the order given, with
/// nothing but an even sky around them.
fn stacked_blocks(first: f32, second: f32) -> Scene {
    let mut b = SceneBuilder::new();
    let block = b.mesh(cuboid(v3(0.5, 0.5, 0.5)));
    for x in [first, second] {
        let at = Affine::srt(1.0, 0.0, 0.0, 0.0, v3(x, 0.0, 0.0));
        b.instance(block, at, vec![polished()]);
    }
    b.finish(Ground::none(), sky(1.0))
}

#[test]
fn an_even_sky_seen_through_solids_that_share_a_face_is_unchanged() {
    for (first, second) in [(-0.5, 0.5), (0.5, -0.5)] {
        let scene = stacked_blocks(first, second);
        let got = look(&scene, v3(-6.0, 0.0, 0.0), V3::ZERO, 1024);
        assert_near(got, V3::splat(1.0), 0.02);
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_shared_faces() {
    for (first, second) in [(-0.5, 0.5), (0.5, -0.5)] {
        let scene = stacked_blocks(first, second);
        let eye = v3(-3.0, -0.6, 0.4);
        assert_backends_agree("shared faces", &scene, &wide_camera(eye));
    }
}

/// What a matte floor under an area light looks like, with a white pane of index one, blended
/// `alpha` away, between them when there is one. Such a pane cannot be seen.
fn floor_under_a_blended_pane(pane: Option<(f32, bool)>, caustics: bool) -> V3 {
    let mut b = SceneBuilder::new();
    if let Some((alpha, thin_walled)) = pane {
        let mut graph = MaterialGraph::new("pane");
        let base = graph.push(MaterialNode::ConstantColor(V3::splat(1.0)));
        let rough = graph.push(MaterialNode::ConstantFloat(0.02));
        let out = graph.push(MaterialNode::PrincipledBsdf {
            base_color: base,
            roughness: rough,
            metallic: None,
            emission: None,
            normal: None,
            sheen: 0.0,
            sss: 0.0,
            sss_radius: 0.0,
            transmission: 1.0,
            ior: 1.0,
        });
        graph.set_output(out);
        graph.cutout = Some(AlphaCutout {
            cutoff: None,
            factor: alpha,
            texture: None,
            transform: Default::default(),
            uv_set: 0,
        });
        let graph = b.add_material_graph(graph);
        let mesh = if thin_walled {
            b.mesh(quad(V3::ZERO, v3(4.0, 0.0, 0.0), v3(0.0, 4.0, 0.0)))
        } else {
            b.mesh(cuboid(v3(4.0, 4.0, 0.05)))
        };
        let material = Material {
            thin_walled,
            ior: 1.0,
            ..glass()
        };
        let at = Affine::srt(1.0, 0.0, 0.0, 0.0, v3(0.0, 0.0, 0.8));
        b.instance_with_graphs("pane", mesh, at, vec![material], vec![Some(graph)]);
    }
    b.light(Light::Area {
        center: v3(0.0, 0.0, 1.2),
        half_u: v3(3.0, 0.0, 0.0),
        half_v: v3(0.0, -3.0, 0.0),
        radiance: V3::splat(1.0),
    });
    let scene = b.finish(floor(0.0, matte(0.5)), sky(0.0));
    let settings = Settings {
        width: 4,
        height: 4,
        spp: 8192,
        noise: 0.0,
        depth: 4,
        seed: 1,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics,
    };
    let (pixels, _) = render(&scene, &camera(v3(0.0, -0.4, 0.4), V3::ZERO), &settings);
    let count = pixels.len() as f32;
    pixels.into_iter().fold(V3::ZERO, |a, b| a + b) * (1.0 / count)
}

#[test]
fn a_blended_pane_of_index_one_changes_no_floor() {
    let open = floor_under_a_blended_pane(None, false);
    for thin_walled in [true, false] {
        for caustics in [false, true] {
            for alpha in [0.1, 0.5, 1.0] {
                let got = floor_under_a_blended_pane(Some((alpha, thin_walled)), caustics);
                println!("alpha {alpha} thin {thin_walled} caustics {caustics}: {got:?}");
                assert_near(got, open, 0.02);
            }
        }
    }
}
