//! A resolved version 1 scene document, path traced: it has to show what the preview shows.

use rust_motion_rasterizer::mesh3d::Mesh3D;
use rust_motion_rasterizer::scene::Color;
use rust_motion_rasterizer::scene3d::document::{
    no_assets, render_png, resolve, ResolvedScene, Scene3DDocument,
};
use rust_motion_rasterizer::scene3d::{Material3D, Scene3DLight, Vector3};
use rust_motion_raytrace::scene_document::{artwork, from_timeline_camera, to_timeline_camera};
use rust_motion_raytrace::{
    compile_timeline_frame, develop, render, v3, Camera, CameraMotion, CameraMove, Falloff, Light,
    Settings, Shot, Tier, Timeline, TraceBackend, Tracer, V3,
};
use serde_json::{json, Value};
use std::sync::Arc;

const PI: f32 = std::f32::consts::PI;

fn resolved(document: Value) -> ResolvedScene {
    let document = Scene3DDocument::from_value(document).expect("a valid document");
    resolve(&document, &mut |path| match path {
        "wedge.glb" => Ok(Arc::new(wedge())),
        other => no_assets(other),
    })
    .expect("it resolves")
}

/// A tetrahedron with three different sides, so that no mirroring of it looks the same.
fn wedge() -> Mesh3D {
    Mesh3D {
        vertices: vec![
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.2, 0.0, 0.0),
            Vector3::new(0.0, 0.6, 0.0),
            Vector3::new(0.0, 0.0, 0.9),
        ],
        faces: vec![vec![0, 2, 1], vec![0, 1, 3], vec![0, 3, 2], vec![1, 2, 3]],
    }
}

fn linear(byte: u8) -> f32 {
    let c = f32::from(byte) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        libm::powf((c + 0.055) / 1.055, 2.4)
    }
}

/// The linear colour of every pixel of the preview.
fn preview(scene: &ResolvedScene) -> Vec<V3> {
    let picture = render_png(scene, None).expect("the preview draws");
    image::load_from_memory(&picture.png)
        .expect("a PNG")
        .to_rgb8()
        .pixels()
        .map(|p| v3(linear(p[0]), linear(p[1]), linear(p[2])))
        .collect()
}

/// The linear radiance of every pixel of the path tracer at the document's size.
fn path(scene: &ResolvedScene, spp: u32) -> Vec<V3> {
    let artwork = artwork(scene).expect("the document can be path traced");
    let settings = Settings {
        width: artwork.width,
        height: artwork.height,
        spp,
        noise: 0.0,
        depth: 4,
        seed: artwork.seed,
        multi_ggx: false,
        shadow_terminator: 0.0,
    };
    render(&artwork.scene, &artwork.camera, &settings).0
}

/// Flat colours on black, one per node: every shape, rotated and placed by relation.
fn shapes(camera: Value) -> Value {
    json!({
        "viewport": { "width": 160, "height": 90 },
        "background": "#000000",
        "camera": camera,
        "lights": [],
        "nodes": [
            { "id": "table", "shape": { "type": "box", "size": [2.0, 0.2, 1.2] },
              "material": { "color": "#0000ff" } },
            { "id": "ball", "shape": { "type": "sphere", "radius": 0.3 },
              "material": { "color": "#ff0000" },
              "place": { "on": "table", "offset": [-0.5, 0.2] } },
            { "id": "can", "shape": { "type": "cylinder", "radius": 0.2, "height": 0.5 },
              "material": { "color": "#00ff00" }, "rotation_deg": [0.0, 0.0, 30.0],
              "place": { "on": "table", "offset": [0.4, -0.2] } },
            { "id": "ring", "shape": { "type": "torus", "major_radius": 0.3, "minor_radius": 0.1 },
              "material": { "color": "#ffff00" }, "rotation_deg": [60.0, 20.0, 0.0],
              "place": { "next_to": "table", "side": "right", "gap": 0.1 } },
            { "id": "wedge", "shape": { "type": "gltf", "path": "wedge.glb" },
              "material": { "color": "#ff00ff" }, "rotation_deg": [0.0, -20.0, 0.0],
              "place": { "on": "table", "offset": [-0.1, 0.3] } }
        ]
    })
}

/// Which of the node colours a pixel mostly is.
fn colour_class(c: V3) -> u8 {
    u8::from(c.x > 0.4) | u8::from(c.y > 0.4) << 1 | u8::from(c.z > 0.4) << 2
}

fn assert_same_picture(name: &str, document: Value) {
    let scene = resolved(document);
    let (before, after) = (preview(&scene), path(&scene, 24));
    assert_eq!(before.len(), after.len());
    let painted = before.iter().filter(|&&c| colour_class(c) != 0).count();
    let differ = before
        .iter()
        .zip(&after)
        .filter(|(&a, &b)| colour_class(a) != colour_class(b))
        .count();
    assert!(painted > before.len() / 20, "{name}: only {painted} pixels");
    assert!(
        differ < before.len() / 50,
        "{name}: {differ} of {} pixels differ",
        before.len()
    );
}

#[test]
fn a_framed_document_looks_as_in_the_preview() {
    assert_same_picture("three quarter", shapes(json!({})));
}

#[test]
fn a_top_view_looks_as_in_the_preview() {
    assert_same_picture("top", shapes(json!({ "frame": { "view": "top" } })));
}

#[test]
fn an_explicit_camera_looks_as_in_the_preview() {
    let camera =
        json!({ "position": [-2.0, -0.8, 2.5], "target": [0.2, 0.1, 0.0], "fov_y_deg": 50.0 });
    assert_same_picture("from below", shapes(camera));
}

/// A grey floor seen from straight above, under the given lights.
fn floor_under(lights: Value) -> Value {
    json!({
        "viewport": { "width": 9, "height": 9 },
        "camera": { "position": [0.0, 3.0, 0.0], "target": [0.0, 0.0, 0.0], "fov_y_deg": 6.0 },
        "lights": lights,
        "nodes": [
            { "id": "floor", "shape": { "type": "plane", "width": 8.0, "depth": 8.0 },
              "material": { "color": "#bcbcbc", "roughness": 1.0 } }
        ]
    })
}

#[test]
fn lights_are_as_bright_as_in_the_preview() {
    for (name, lights) in [
        (
            "directional",
            json!([{ "type": "directional", "direction": [0.0, -1.0, 0.0] }]),
        ),
        (
            "point",
            json!([{ "type": "point", "position": [0.3, 1.0, 0.0], "range": 3.0, "intensity": 2.0 }]),
        ),
        ("ambient", json!([{ "type": "ambient", "intensity": 0.8 }])),
    ] {
        let scene = resolved(floor_under(lights));
        let centre = 4 * 9 + 4;
        let (expected, got) = (preview(&scene)[centre], path(&scene, 512)[centre]);
        assert!(
            expected.x > 0.1,
            "{name}: the preview is dark: {expected:?}"
        );
        assert!(
            (got.x - expected.x).abs() < 0.05,
            "{name}: preview {expected:?}, path traced {got:?}"
        );
    }
}

#[test]
fn lights_and_background_are_converted_to_z_up_and_radiometric_units() {
    let mut scene = resolved(json!({
        "background": "#336699",
        "lights": [
            { "type": "ambient", "color": "#ff0000", "intensity": 0.5 },
            { "type": "ambient", "color": "#00ff00", "intensity": 0.25 },
            { "type": "directional", "direction": [0.0, -1.0, 0.0], "intensity": 2.0 },
            { "type": "point", "position": [1.0, 2.0, 3.0], "range": 7.0 }
        ],
        "nodes": [ { "id": "ball", "shape": { "type": "sphere", "radius": 1.0 } } ]
    }));
    scene.scene.add_light(Scene3DLight::spot(
        Vector3::new(0.0, 4.0, 0.0),
        Vector3::new(0.0, -1.0, 0.0),
        Color::WHITE,
        1.0,
        9.0,
        20.0,
        40.0,
    ));
    let artwork = artwork(&scene).expect("path traced");
    let env = &artwork.scene.env;
    assert_eq!(
        (env.zenith, env.horizon),
        (v3(0.5, 0.25, 0.0), v3(0.5, 0.25, 0.0))
    );
    let backdrop = v3(linear(0x33), linear(0x66), linear(0x99));
    assert_eq!(env.backdrop, Some(backdrop));
    assert_eq!(
        artwork.scene.lights,
        vec![
            Light::Directional {
                toward: v3(0.0, 0.0, 1.0),
                irradiance: V3::splat(2.0 * PI),
                angle: 0.0,
            },
            Light::Point {
                position: v3(1.0, -3.0, 2.0),
                intensity: V3::splat(PI),
                radius: 0.0,
                falloff: Falloff::Ranged {
                    range: 7.0,
                    decay: 2.0
                },
            },
            Light::Spot {
                position: v3(0.0, 0.0, 4.0),
                direction: v3(0.0, 0.0, -1.0),
                intensity: V3::splat(PI),
                radius: 0.0,
                falloff: Falloff::Ranged {
                    range: 9.0,
                    decay: 2.0
                },
                cos_inner: libm::cosf(20.0f32.to_radians()),
                cos_outer: libm::cosf(40.0f32.to_radians()),
            },
        ]
    );
}

#[test]
fn a_document_without_a_background_shows_the_sky() {
    let scene = resolved(json!({
        "nodes": [ { "id": "ball", "shape": { "type": "sphere", "radius": 1.0 } } ]
    }));
    assert_eq!(
        artwork(&scene).expect("path traced").scene.env.backdrop,
        None
    );
}

#[test]
fn what_the_path_tracer_cannot_express_is_refused() {
    let translucent = resolved(json!({
        "nodes": [ { "id": "pane", "shape": { "type": "sphere", "radius": 1.0 },
                     "material": { "color": "rgba(255, 0, 0, 0.5)" } } ]
    }));
    let message = artwork(&translucent).err().expect("refused").to_string();
    assert!(message.contains("pane"), "{message}");

    let mut wire = resolved(json!({
        "nodes": [ { "id": "cage", "shape": { "type": "sphere", "radius": 1.0 } } ]
    }));
    wire.scene.nodes[0].material = Material3D::wireframe(Color::WHITE, 1.0);
    let message = artwork(&wire).err().expect("refused").to_string();
    assert!(message.contains("cage"), "{message}");
}

#[test]
fn a_camera_keeps_its_place_through_the_timeline_frame() {
    let scene = resolved(shapes(json!({})));
    let camera = artwork(&scene).expect("path traced").camera;
    let y_up = to_timeline_camera(camera);
    // The world's up, +Z in the path tracer, is +Y where camera moves are worked out.
    assert_eq!(y_up.eye, v3(camera.eye.x, camera.eye.z, -camera.eye.y));
    let back = from_timeline_camera(y_up);
    assert_eq!(
        (back.eye, back.target, back.up),
        (camera.eye, camera.target, camera.up)
    );
}

/// The camera of `document` half way through a timeline that moves it by `kind` and `amount`.
fn moved(document: Value, kind: CameraMove, amount: f32) -> (Camera, Camera) {
    let camera = artwork(&resolved(document)).expect("path traced").camera;
    let timeline = Timeline {
        duration: 1.0,
        fps: 4.0,
        loop_seamless: true,
        shots: vec![Shot {
            from: 0.0,
            to: 1.0,
            camera: Some(CameraMotion { kind, amount }),
            actions: Vec::new(),
        }],
    };
    let frame =
        compile_timeline_frame(&timeline, 1, to_timeline_camera(camera), &[]).expect("no targets");
    (camera, from_timeline_camera(frame.camera.into()))
}

fn assert_close(got: V3, expected: V3) {
    let size = expected.len().max(1.0e-3);
    assert!(
        (got - expected).len() < size * 1.0e-3,
        "{got:?} != {expected:?}"
    );
}

#[test]
fn a_still_camera_stays_where_a_small_or_top_down_document_put_it() {
    let pea = json!({
        "nodes": [ { "id": "pea", "shape": { "type": "sphere", "radius": 0.02 } } ]
    });
    let top = json!({
        "camera": { "frame": { "view": "top" } },
        "nodes": [ { "id": "ball", "shape": { "type": "sphere", "radius": 1.0 } } ]
    });
    for document in [pea, top] {
        let (before, after) = moved(document, CameraMove::Static, 0.0);
        assert_close(after.eye, before.eye);
        assert_close(after.target, before.target);
    }
}

#[test]
fn an_orbit_turns_about_the_world_up_axis() {
    let (before, after) = moved(shapes(json!({})), CameraMove::Orbit, 360.0);
    let (a, b) = (before.eye - before.target, after.eye - after.target);
    // A quarter turn: the same height and the same distance from the axis, at a right angle.
    assert!((a.z - b.z).abs() < 1.0e-3, "{a:?} {b:?}");
    assert!((a.len() - b.len()).abs() < 1.0e-3, "{a:?} {b:?}");
    assert!((a.x * b.x + a.y * b.y).abs() < 1.0e-3, "{a:?} {b:?}");
}

#[test]
fn the_cpu_tracer_renders_and_develops() {
    let art = artwork(&resolved(json!({
        "viewport": { "width": 32, "height": 24 },
        "nodes": [ { "id": "ball", "shape": { "type": "sphere", "radius": 0.5 } } ]
    })))
    .unwrap();
    let settings = Tier::Sketch.settings(32, 24, art.seed);
    let (linear, _) = render(&art.scene, &art.camera, &settings);
    let expected = develop(&linear, 32, 24, &art.grade);

    let mut tracer = Tracer::new(TraceBackend::Cpu).unwrap();

    assert_eq!(tracer.backend(), TraceBackend::Cpu);
    assert_eq!(tracer.render(&art, &settings, false).unwrap(), expected);
}

#[test]
fn a_film_develops_into_the_picture_that_render_returns() {
    let art = artwork(&resolved(json!({
        "viewport": { "width": 32, "height": 24 },
        "nodes": [ { "id": "ball", "shape": { "type": "sphere", "radius": 0.5 } } ]
    })))
    .unwrap();
    let settings = Tier::Sketch.settings(32, 24, art.seed);
    let mut tracer = Tracer::new(TraceBackend::Cpu).unwrap();

    let film = tracer.trace(&art, &settings, false).unwrap();

    assert_eq!(film.mean_spp(), f64::from(settings.spp));
    let from_film = film.develop(&art.grade, false);
    let rendered = tracer.render(&art, &settings, false).unwrap();
    // Dividing a sum by multiplication may round the other way.
    let worst = from_film
        .iter()
        .zip(&rendered)
        .map(|(a, b)| a.abs_diff(*b))
        .max();
    assert!(worst <= Some(1), "{worst:?}");
}

#[test]
fn the_best_tracer_of_this_build_renders() {
    let art = artwork(&resolved(json!({
        "viewport": { "width": 32, "height": 24 },
        "nodes": [ { "id": "ball", "shape": { "type": "sphere", "radius": 0.5 } } ]
    })))
    .unwrap();
    let settings = Tier::Sketch.settings(32, 24, art.seed);

    let mut tracer = Tracer::best();

    let denoise = tracer.backend() != TraceBackend::Cpu;
    assert_eq!(
        tracer.render(&art, &settings, denoise).unwrap().len(),
        32 * 24 * 3
    );
}

#[test]
fn backends_are_named() {
    for backend in [
        TraceBackend::Cpu,
        TraceBackend::GpuBvh,
        TraceBackend::MetalRt,
    ] {
        assert_eq!(TraceBackend::parse(backend.name()), Ok(backend));
    }
    assert!(TraceBackend::parse("raytrace")
        .unwrap_err()
        .contains("backend"));
}

#[test]
fn only_a_gpu_tracer_denoises() {
    // A small bright light next to a mirror leaves speckles that a denoiser takes out.
    let art = artwork(&resolved(json!({
        "viewport": { "width": 96, "height": 64 },
        "lights": [ { "type": "point", "position": [0.6, 0.6, 0.4], "intensity": 1.5 } ],
        "nodes": [
            { "id": "table", "shape": { "type": "box", "size": [2.0, 0.1, 1.5] } },
            { "id": "ball", "shape": { "type": "sphere", "radius": 0.3 },
              "material": { "metallic": 1.0, "roughness": 0.15 }, "place": { "on": "table" } }
        ]
    })))
    .unwrap();
    let mut settings = Tier::Final.settings(96, 64, art.seed);
    settings.spp = 4;

    let refused = Tracer::new(TraceBackend::Cpu)
        .unwrap()
        .render(&art, &settings, true)
        .unwrap_err();
    assert!(refused.contains("denoise"), "{refused}");

    let mut tracer = Tracer::best();
    if tracer.backend() != TraceBackend::Cpu {
        let raw = tracer.render(&art, &settings, false).unwrap();
        assert_ne!(tracer.render(&art, &settings, true).unwrap(), raw);
    }
}

#[test]
fn flat_colours_come_out_as_the_preview_draws_them() {
    for (background, colour) in [
        ("#202020", "#808080"),
        ("#1a1a2e", "#ff0000"),
        ("#ffffff", "#10304f"),
    ] {
        let scene = resolved(json!({
            "viewport": { "width": 32, "height": 24 },
            "background": background,
            "lights": [],
            "nodes": [ { "id": "block", "shape": { "type": "box", "size": [1.0, 1.0, 1.0] },
                         "material": { "color": colour } } ]
        }));
        let picture = render_png(&scene, None).expect("the preview draws");
        let expected = image::load_from_memory(&picture.png).unwrap().to_rgb8();
        let art = artwork(&scene).expect("path traced");
        let settings = Tier::Final.settings(32, 24, art.seed);
        let mut tracer = Tracer::new(TraceBackend::Cpu).unwrap();

        let got = tracer
            .render(&art, &Settings { spp: 8, ..settings }, false)
            .unwrap();

        // The backdrop in a corner and the block in the middle.
        for (x, y) in [(0, 0), (16, 12)] {
            let pixel = &got[(y * 32 + x) as usize * 3..][..3];
            let drawn = expected.get_pixel(x, y).0;
            assert!(
                pixel.iter().zip(drawn).all(|(&a, b)| a.abs_diff(b) <= 2),
                "{background} {colour} at {x},{y}: {pixel:?} for {drawn:?}"
            );
        }
    }
}

#[test]
fn orbiting_a_top_view_turns_the_picture() {
    let top = json!({
        "camera": { "frame": { "view": "top" } },
        "nodes": [ { "id": "bar", "shape": { "type": "box", "size": [2.0, 0.2, 0.4] } } ]
    });

    let (before, after) = moved(top, CameraMove::Orbit, 360.0);

    // A quarter turn about the vertical: the eye stays above, and the picture turns under it.
    assert_close(after.eye, before.eye);
    assert!(
        before.up.dot(after.up).abs() < 1.0e-3,
        "{before:?} {after:?}"
    );
    assert!(after.up.z.abs() < 1.0e-3, "{after:?}");
}

#[test]
fn nodes_of_one_geometry_share_a_mesh() {
    let wedge = |id: &str, x: f32, colour: &str| {
        json!({ "id": id, "shape": { "type": "gltf", "path": "wedge.glb" },
                "material": { "color": colour }, "position": [x, 0.0, 0.0] })
    };
    let traced = |nodes: Value| {
        artwork(&resolved(json!({ "nodes": nodes })))
            .expect("path traced")
            .scene
    };

    let one = traced(json!([wedge("a", 0.0, "#ff0000")]));
    let three = traced(json!([
        wedge("a", 0.0, "#ff0000"),
        wedge("b", 2.0, "#00ff00"),
        wedge("c", 4.0, "#0000ff")
    ]));

    assert_eq!(three.instance_count(), 3);
    assert_eq!(three.unique_triangles(), one.unique_triangles());
}

#[test]
fn a_clipping_plane_that_cuts_the_scene_is_refused() {
    let looking = |camera: Value| {
        resolved(json!({
            "camera": camera,
            "nodes": [ { "id": "ball", "shape": { "type": "sphere", "radius": 0.5 } } ]
        }))
    };
    let camera = json!({ "position": [0.0, 0.0, 3.0], "target": [0.0, 0.0, 0.0] });
    assert!(artwork(&looking(camera.clone())).is_ok());

    for (plane, at) in [("near", 2.8), ("far", 3.0)] {
        let mut cut = camera.clone();
        cut[plane] = json!(at);
        let message = artwork(&looking(cut)).err().expect("refused").to_string();
        assert!(message.contains(plane), "{message}");
    }
}
