//! `rust-motion scene3d render`, run as a program.

use serde_json::{json, Value};
use std::path::Path;
use std::process::{Command, Output};
#[cfg(unix)]
use std::{
    process::Stdio,
    time::{Duration, Instant},
};

fn render(dir: &Path, scene: &str) -> Output {
    std::fs::write(dir.join("scene.json"), scene).unwrap();
    Command::new(env!("CARGO_BIN_EXE_rust-motion"))
        .args(["scene3d", "render", "scene.json", "-o", "out.png"])
        .current_dir(dir)
        .output()
        .unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Whether a render was refused for want of a GPU, which the test then skips unless one is
/// required. `--json` reports it on stdout, and otherwise it is on stderr.
fn no_gpu(output: &Output) -> bool {
    let refused = [&output.stdout, &output.stderr]
        .iter()
        .any(|stream| String::from_utf8_lossy(stream).contains("no GPU adapter"));
    let required =
        std::env::var("RUST_MOTION_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
    assert!(!(refused && required), "RUST_MOTION_REQUIRE_GPU is set");
    refused
}

#[test]
fn renders_the_example_scene_to_png() {
    let dir = tempfile::tempdir().unwrap();
    let example =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/scene3d/cup-table-lamp.json");

    let output = render(dir.path(), &std::fs::read_to_string(example).unwrap());

    assert!(output.status.success(), "{}", stderr(&output));
    let picture = image::open(dir.path().join("out.png")).unwrap();
    assert_eq!((picture.width(), picture.height()), (1280, 720));
}

#[test]
fn a_broken_scene_exits_4_and_keeps_the_old_output() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("out.png"), b"old").unwrap();

    let output = render(dir.path(), r#"{"nodes": [{"id": "a"}]"#);

    assert_eq!(output.status.code(), Some(4), "{}", stderr(&output));
    assert!(stderr(&output).contains("[parse]"), "{}", stderr(&output));
    assert_eq!(std::fs::read(dir.path().join("out.png")).unwrap(), b"old");
}

#[test]
fn an_asset_outside_the_scene_folder_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let scene_dir = dir.path().join("scene");
    std::fs::create_dir(&scene_dir).unwrap();
    std::fs::write(dir.path().join("secret.glb"), b"glTF").unwrap();

    let output = render(
        &scene_dir,
        r#"{"nodes": [{"id": "a", "shape": {"type": "gltf", "path": "../secret.glb"}}]}"#,
    );

    assert_eq!(output.status.code(), Some(4), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("[asset]") && stderr(&output).contains("outside"),
        "{}",
        stderr(&output)
    );
    assert!(!scene_dir.join("out.png").exists());
}

#[test]
fn a_model_path_that_leaves_the_folder_is_refused_by_the_rule() {
    let dir = tempfile::tempdir().unwrap();
    let scene = |path: Value| {
        json!({"nodes": [{"id": "a", "shape": {"type": "gltf", "path": path}}]}).to_string()
    };
    let elsewhere = tempfile::tempdir().unwrap();
    // None of these files exists, and the refusal names the rule all the same.
    for path in [
        json!(elsewhere.path().join("nowhere/model.glb")),
        json!("../missing.glb"),
        json!("models/../../missing.glb"),
    ] {
        let output = render(dir.path(), &scene(path.clone()));

        let message = stderr(&output);
        assert_eq!(output.status.code(), Some(4), "{path}: {message}");
        assert!(
            message.contains("[asset]") && message.contains("outside"),
            "{path}: {message}"
        );
    }
}

/// A self-contained glTF of one triangle.
const TRIANGLE: &str = r#"{"asset":{"version":"2.0"},
    "buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}],
    "bufferViews":[{"buffer":0,"byteLength":36}],
    "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
    "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#;

#[test]
fn an_absolute_model_path_inside_the_scene_folder_is_drawn() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.gltf"), TRIANGLE).unwrap();
    let canonical = dir.path().canonicalize().unwrap();
    let scene = |model: &Path| {
        json!({"viewport": {"width": 64, "height": 64},
               "nodes": [{"id": "a", "shape": {"type": "gltf", "path": model}}]})
        .to_string()
    };
    // The folder as the caller wrote it, and with every link resolved.
    for (folder, model) in [
        (dir.path(), dir.path()),
        (dir.path(), canonical.as_path()),
        (canonical.as_path(), canonical.as_path()),
    ] {
        let file = folder.join("scene.json");
        std::fs::write(&file, scene(&model.join("model.gltf"))).unwrap();

        let output = Command::new(env!("CARGO_BIN_EXE_rust-motion"))
            .args(["scene3d", "render"])
            .arg(&file)
            .arg("-o")
            .arg(dir.path().join("out.png"))
            .output()
            .unwrap();

        assert!(output.status.success(), "{}", stderr(&output));
    }
    // The same from inside the folder, with the scene file named relatively.
    let output = render(dir.path(), &scene(&canonical.join("model.gltf")));
    assert!(output.status.success(), "{}", stderr(&output));
}

#[cfg(unix)]
#[test]
fn an_absolute_path_to_a_link_that_leads_out_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let elsewhere = tempfile::tempdir().unwrap();
    std::fs::write(elsewhere.path().join("model.gltf"), TRIANGLE).unwrap();
    for name in ["model.gltf", "absent.gltf"] {
        let link = dir.path().join(name);
        std::os::unix::fs::symlink(elsewhere.path().join(name), &link).unwrap();
        let scene = json!({"nodes": [{"id": "a", "shape": {"type": "gltf",
                           "path": dir.path().canonicalize().unwrap().join(name)}}]});

        let output = render(dir.path(), &scene.to_string());

        let message = stderr(&output);
        assert_eq!(output.status.code(), Some(4), "{name}: {message}");
        // The same words whether or not the target exists.
        assert!(
            message.contains("the file is outside the scene's folder"),
            "{name}: {message}"
        );
    }
}

#[cfg(unix)]
#[test]
fn a_model_that_is_not_a_regular_file_is_refused_without_reading_it() {
    let dir = tempfile::tempdir().unwrap();
    let fifo = dir.path().join("fifo.gltf");
    assert!(Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .unwrap()
        .success());
    std::fs::write(
        dir.path().join("scene.json"),
        r#"{"nodes": [{"id": "a", "shape": {"type": "gltf", "path": "fifo.gltf"}}]}"#,
    )
    .unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_rust-motion"))
        .args(["scene3d", "render", "scene.json", "-o", "out.png"])
        .current_dir(dir.path())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // Nobody ever writes to the FIFO, so a program that reads it never ends.
    let deadline = Instant::now() + Duration::from_secs(60);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() > deadline {
            child.kill().unwrap();
            panic!("still reading the FIFO after a minute");
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    let output = child.wait_with_output().unwrap();
    let message = stderr(&output);
    assert_eq!(output.status.code(), Some(4), "{message}");
    assert!(
        message.contains("[asset]") && message.contains("not a file"),
        "{message}"
    );
}

#[test]
fn json_mode_reports_the_picture_and_the_error_as_json() {
    let dir = tempfile::tempdir().unwrap();
    let run = |scene: &str| {
        std::fs::write(dir.path().join("scene.json"), scene).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_rust-motion"))
            .args(["--json", "scene3d", "render", "scene.json", "-o", "out.png"])
            .current_dir(dir.path())
            .output()
            .unwrap();
        let report: Value = serde_json::from_slice(&output.stdout).expect("JSON on stdout");
        (output.status.code(), report)
    };

    let (code, done) = run(r#"{"viewport": {"width": 64, "height": 36},
            "nodes": [{"id": "a", "shape": {"type": "sphere", "radius": 1.0}}]}"#);
    assert_eq!(code, Some(0), "{done}");
    assert_eq!(
        done,
        json!({"ok": true, "output": "out.png", "width": 64, "height": 36})
    );

    let (code, failed) = run("{");
    assert_eq!(code, Some(4), "{failed}");
    assert_eq!(failed["ok"], false);
    assert!(
        failed["error"].as_str().unwrap().starts_with("[parse]"),
        "{failed}"
    );
}

#[test]
fn a_file_that_cannot_be_read_or_written_exits_1() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("out.png")).unwrap();

    let unwritable = render(
        dir.path(),
        r#"{"nodes": [{"id": "a", "shape": {"type": "sphere", "radius": 1.0}}]}"#,
    );
    let missing = Command::new(env!("CARGO_BIN_EXE_rust-motion"))
        .args(["scene3d", "render", "nothing.json", "-o", "other.png"])
        .current_dir(dir.path())
        .output()
        .unwrap();

    assert_eq!(unwritable.status.code(), Some(1), "{}", stderr(&unwritable));
    assert!(
        stderr(&unwritable).contains("cannot write"),
        "{}",
        stderr(&unwritable)
    );
    assert_eq!(missing.status.code(), Some(1), "{}", stderr(&missing));
    assert!(
        stderr(&missing).contains("cannot read"),
        "{}",
        stderr(&missing)
    );
}

const BALL: &str = r#"{"viewport": {"width": 64, "height": 36},
    "nodes": [{"id": "a", "shape": {"type": "sphere", "radius": 1.0}}]}"#;

#[test]
fn a_version_1_scene_refuses_path_tracer_options_and_other_formats() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("scene.json"), BALL).unwrap();
    for (extra, out) in [
        (&["--spp", "4"][..], "out.png"),
        (&["--tier", "sketch"], "out.png"),
        (&["--backend", "gpu-bvh"], "out.png"),
        (&[], "out.mp4"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_rust-motion"))
            .args(["scene3d", "render", "scene.json", "-o", out])
            .args(extra)
            .current_dir(dir.path())
            .output()
            .unwrap();

        assert_eq!(
            output.status.code(),
            Some(4),
            "{extra:?} {out}: {}",
            stderr(&output)
        );
        assert!(!dir.path().join(out).exists(), "{extra:?} {out}");
    }
}

#[test]
fn a_version_1_scene_without_an_output_goes_to_the_out_folder() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("scene.json"), BALL).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_rust-motion"))
        .args(["scene3d", "render", "scene.json"])
        .current_dir(dir.path())
        .output()
        .unwrap();

    assert!(output.status.success(), "{}", stderr(&output));
    let picture = image::open(dir.path().join("out/scene.png")).unwrap();
    assert_eq!((picture.width(), picture.height()), (64, 36));
}

#[test]
fn a_version_2_document_without_its_version_is_told_so() {
    let dir = tempfile::tempdir().unwrap();

    let output = render(dir.path(), r#"{"look": "candy_pop", "nodes": []}"#);

    assert_eq!(output.status.code(), Some(4), "{}", stderr(&output));
    assert!(stderr(&output).contains("version"), "{}", stderr(&output));
    assert!(!dir.path().join("out.png").exists());
}

/// A self-contained `.gltf`: a red square facing the default camera. With `moving`, it slides
/// along x over one second.
fn square_gltf(moving: bool) -> String {
    sliding_square_gltf(moving, 1.0, 0.0)
}

/// [`square_gltf`] with a clip that lasts `seconds` and starts the square at `start_x`.
fn sliding_square_gltf(moving: bool, seconds: f32, start_x: f32) -> String {
    use base64::Engine as _;
    let mut bin = Vec::new();
    for f in [
        -1.0_f32,
        -1.0,
        0.0,
        1.0,
        -1.0,
        0.0,
        1.0,
        1.0,
        0.0,
        -1.0,
        1.0,
        0.0, // positions
        0.0,
        seconds, // times
        start_x,
        0.0,
        0.0,
        start_x + 3.0,
        0.0,
        0.0, // translations
    ] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    for i in [0_u16, 1, 2, 0, 2, 3] {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let data = base64::engine::general_purpose::STANDARD.encode(&bin);
    let animations = if moving {
        r#""animations": [{
             "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
             "samplers": [{"input": 1, "output": 2}]
           }],"#
    } else {
        ""
    };
    format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [{{"nodes": [0]}}],
          "nodes": [{{"mesh": 0}}],
          "materials": [{{"pbrMetallicRoughness": {{
             "baseColorFactor": [0.8, 0.05, 0.05, 1.0], "metallicFactor": 0.0}}}}],
          "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 3, "material": 0}}]}}],
          {animations}
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{data}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 48}},
            {{"buffer": 0, "byteOffset": 48, "byteLength": 8}},
            {{"buffer": 0, "byteOffset": 56, "byteLength": 24}},
            {{"buffer": 0, "byteOffset": 80, "byteLength": 12}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"}},
            {{"bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR"}},
            {{"bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3"}},
            {{"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"}}
          ]
        }}"#,
        bin.len()
    )
}

fn render_model(dir: &Path, model: &str, args: &[&str]) -> Output {
    std::fs::write(dir.join("model.gltf"), model).unwrap();
    Command::new(env!("CARGO_BIN_EXE_rust-motion"))
        .args(["scene3d", "render", "model.gltf"])
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap()
}

#[test]
fn a_gltf_model_is_path_traced_from_its_default_view() {
    let dir = tempfile::tempdir().unwrap();
    let output = render_model(
        dir.path(),
        &square_gltf(false),
        &[
            "--width", "64", "--height", "48", "--spp", "8", "-o", "out.png",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let picture = image::open(dir.path().join("out.png")).unwrap().to_rgb8();
    assert_eq!(picture.dimensions(), (64, 48));
    // The square fills the middle and is red.
    let centre = picture.get_pixel(32, 24).0;
    assert!(centre[0] > centre[1].saturating_add(40), "{centre:?}");
}

#[test]
fn a_gltf_animation_plays_in_the_frames() {
    let dir = tempfile::tempdir().unwrap();
    let output = render_model(
        dir.path(),
        &square_gltf(true),
        &[
            "--width", "64", "--height", "48", "--spp", "4", "--fps", "2", "-o", "frames",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    // Without --duration, one pass of the clip.
    let frame = |name: &str| {
        image::open(dir.path().join("frames").join(name))
            .unwrap()
            .to_rgb8()
    };
    assert!(!dir.path().join("frames/frame_0002.png").exists());
    let (first, second) = (frame("frame_0000.png"), frame("frame_0001.png"));
    let red = |f: &image::RgbImage, x| {
        let p = f.get_pixel(x, 24).0;
        p[0] > p[1].saturating_add(40)
    };
    assert!(red(&first, 32));
    // Half way through, the square has slid to the right. The camera stays where it was: had it
    // orbited, the square would show on the left.
    assert!(red(&second, 50) && !red(&second, 14));
}

#[test]
fn a_gltf_model_has_no_rasterizer_preview_and_a_missing_clip_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    for (args, word) in [
        (&["--renderer", "preview"][..], "preview"),
        (&["--clip", "3"][..], "clip"),
    ] {
        let mut args = args.to_vec();
        args.extend(["-o", "out.png"]);
        let output = render_model(dir.path(), &square_gltf(true), &args);
        assert_eq!(output.status.code(), Some(4), "{}", stderr(&output));
        assert!(stderr(&output).contains(word), "{}", stderr(&output));
        assert!(!dir.path().join("out.png").exists());
    }
}

#[test]
fn a_clip_longer_than_a_render_may_last_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    // One second over what --duration accepts, at a frame rate that keeps the frames few.
    let output = render_model(
        dir.path(),
        &sliding_square_gltf(true, 601.0, 0.0),
        &[
            "--width", "64", "--height", "48", "--spp", "1", "--fps", "0.01", "-o", "frames",
        ],
    );
    assert_eq!(output.status.code(), Some(4), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("--duration"),
        "{}",
        stderr(&output)
    );
    assert!(!dir.path().join("frames").exists());
}

#[test]
fn a_frame_pattern_gets_the_frames_of_the_clip() {
    let dir = tempfile::tempdir().unwrap();
    let output = render_model(
        dir.path(),
        &square_gltf(true),
        &[
            "--width",
            "64",
            "--height",
            "48",
            "--spp",
            "1",
            "--fps",
            "2",
            "-o",
            "out/shot_%04d.png",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(dir.path().join("out/shot_0001.png").exists());
    assert!(!dir.path().join("out/shot_%04d.png").exists());
}

#[test]
fn the_view_frames_the_model_where_its_clip_puts_it() {
    let dir = tempfile::tempdir().unwrap();
    let output = render_model(
        dir.path(),
        &sliding_square_gltf(true, 1.0, 40.0),
        &[
            "--width", "64", "--height", "48", "--spp", "8", "-o", "out.png",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let picture = image::open(dir.path().join("out.png")).unwrap().to_rgb8();
    let centre = picture.get_pixel(32, 24).0;
    assert!(centre[0] > centre[1].saturating_add(40), "{centre:?}");
}

#[test]
fn a_clip_is_only_for_a_model() {
    let dir = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_rust-motion"))
        .args(["scene3d", "render", "--preset", "hearts", "--clip", "3"])
        .args([
            "--width", "32", "--height", "32", "--spp", "1", "-o", "out.png",
        ])
        .current_dir(dir.path())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(4), "{}", stderr(&output));
    assert!(stderr(&output).contains("--clip"), "{}", stderr(&output));
}

#[test]
fn a_noise_threshold_stops_the_gpu_backends_early() {
    let dir = tempfile::tempdir().unwrap();
    // A still and two frames: the CLI renders them along different paths.
    for (model, out) in [
        (square_gltf(false), "out.png"),
        (square_gltf(true), "frames"),
    ] {
        let output = render_model(
            dir.path(),
            &model,
            &[
                "--backend",
                "gpu-bvh",
                "--width",
                "64",
                "--height",
                "48",
                "--spp",
                "512",
                "--noise",
                "0.05",
                "--fps",
                "2",
                "--json",
                "-o",
                out,
            ],
        );
        if no_gpu(&output) {
            return;
        }
        assert!(output.status.success(), "{}", stderr(&output));
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let mean = report["mean_spp"].as_f64().expect("mean_spp");
        assert!((96.0..300.0).contains(&mean), "{out}: {mean}");
    }
}

#[test]
fn a_node_that_comes_to_rest_is_drawn_at_rest_by_gpu_bvh() {
    let dir = tempfile::tempdir().unwrap();
    // Frames at 0, 1/3, 2/3 and 1 s: the heart floats in the second one only.
    let scene = json!({
        "version": 2,
        "viewport": { "width": 64, "height": 48 },
        "nodes": [ { "id": "a", "shape": { "type": "inflate", "outline": { "name": "heart" } } } ],
        "timeline": {
            "duration": 1.0,
            "fps": 4,
            "loop": false,
            "shots": [
                { "from": 0.0, "to": 0.5,
                  "actions": [ { "target": "a", "verb": "float", "amount": 0.6 } ] }
            ]
        }
    });
    std::fs::write(dir.path().join("scene.json"), scene.to_string()).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_rust-motion"))
        .args(["scene3d", "render", "scene.json", "-o", "frames"])
        .args(["--backend", "gpu-bvh", "--spp", "4"])
        .current_dir(dir.path())
        .output()
        .unwrap();
    if no_gpu(&output) {
        return;
    }
    assert!(output.status.success(), "{}", stderr(&output));

    let frame = |n: u32| {
        image::open(dir.path().join(format!("frames/frame_{n:04}.png")))
            .unwrap()
            .into_rgb8()
    };
    assert_ne!(frame(0), frame(1), "the heart floats");
    assert!(frame(0) == frame(3), "the heart is back where it began");
}

#[test]
fn motion_blur_smears_what_moves() {
    let dir = tempfile::tempdir().unwrap();
    // The square slides to the right: 1.5 units while the shutter of the first frame is open.
    let model = square_gltf(true);
    for backend in ["cpu", "gpu-bvh"] {
        let red_reaches = |name: &str, blur: &[&str]| {
            let mut args = vec!["--backend", backend, "--width", "128", "--height", "96"];
            args.extend_from_slice(&["--spp", "32", "--fps", "2", "-o", name]);
            args.extend_from_slice(blur);
            let output = render_model(dir.path(), &model, &args);
            if no_gpu(&output) {
                return None;
            }
            assert!(output.status.success(), "{}", stderr(&output));
            let frame = image::open(dir.path().join(name).join("frame_0000.png"))
                .unwrap()
                .into_rgb8();
            frame
                .enumerate_pixels()
                .filter(|(_, _, p)| u32::from(p[0]) > u32::from(p[1]) + 40)
                .map(|(x, _, _)| x)
                .max()
        };
        let Some(sharp) = red_reaches(&format!("sharp-{backend}"), &[]) else {
            continue;
        };
        let blurred = red_reaches(
            &format!("blurred-{backend}"),
            &["--motion-blur", "1", "--motion-steps", "4"],
        )
        .expect("the square is drawn");

        assert!(blurred >= sharp + 8, "{backend}: {sharp} then {blurred}");
    }
}

#[test]
fn motion_blur_is_refused_where_it_cannot_apply() {
    let dir = tempfile::tempdir().unwrap();
    let still = square_gltf(false);
    let moving = square_gltf(true);
    let cases: [(&str, &[&str]); 4] = [
        (&still, &["--motion-blur", "0.5", "-o", "out.png"]),
        (&moving, &["--motion-blur", "1.5", "-o", "frames"]),
        (
            &moving,
            &[
                "--motion-blur",
                "0.5",
                "--motion-steps",
                "1",
                "-o",
                "frames",
            ],
        ),
        (
            &moving,
            &["--motion-blur", "0.5", "--noise", "0.01", "-o", "frames"],
        ),
    ];
    for (model, args) in cases {
        let output = render_model(dir.path(), model, args);
        assert_eq!(
            output.status.code(),
            Some(4),
            "{args:?}: {}",
            stderr(&output)
        );
    }

    // A GPU SDF preset, and an inspection, which is of one still picture.
    let preset = |command: &str| {
        Command::new(env!("CARGO_BIN_EXE_rust-motion"))
            .args(["scene3d", command, "--preset"])
            .args(["jelly", "--motion-blur", "0.5", "--duration", "1"])
            .current_dir(dir.path())
            .output()
            .unwrap()
    };
    for command in ["render", "inspect"] {
        let output = preset(command);
        assert_eq!(output.status.code(), Some(4), "{}", stderr(&output));
        assert!(
            stderr(&output).contains("--motion-blur"),
            "{}",
            stderr(&output)
        );
    }
    assert!(!dir.path().join("frames").exists());
}

#[test]
fn a_resumed_animation_keeps_its_motion_blur() {
    let dir = tempfile::tempdir().unwrap();
    let model = square_gltf(true);
    let render = |extra: &[&str]| {
        let mut args = vec!["--width", "32", "--height", "24", "--spp", "4"];
        args.extend_from_slice(&["--fps", "2", "-o", "frames"]);
        args.extend_from_slice(extra);
        render_model(dir.path(), &model, &args)
    };

    let first = render(&["--motion-blur", "0.5"]);
    assert!(first.status.success(), "{}", stderr(&first));
    let without = render(&["--resume"]);
    assert_eq!(without.status.code(), Some(4), "{}", stderr(&without));
    let same = render(&["--motion-blur", "0.5", "--resume"]);
    assert!(same.status.success(), "{}", stderr(&same));
}

/// The columns of the pixels of `picture` that are red, from the leftmost to the rightmost.
fn red_columns(picture: &Path) -> Option<(u32, u32)> {
    let picture = image::open(picture).unwrap().into_rgb8();
    let red = picture
        .enumerate_pixels()
        .filter(|(_, _, p)| u32::from(p[0]) > u32::from(p[1]) + 40)
        .map(|(x, _, _)| x);
    Some((red.clone().min()?, red.max()?))
}

#[test]
fn a_shutter_closes_at_a_cut() {
    let dir = tempfile::tempdir().unwrap();
    // The camera pulls away, and the cut at 0.5 s puts it back. The second of the frames, at
    // 0, 1/3, 2/3 and 1 s, has a shutter that reaches past the cut.
    let scene = json!({
        "version": 2,
        "viewport": { "width": 64, "height": 48 },
        "nodes": [ { "id": "a", "shape": { "type": "inflate", "outline": { "name": "heart" } },
                     "material": { "preset": "candy", "color": "#cc1111" } } ],
        "timeline": {
            "duration": 1.0,
            "fps": 4,
            "loop": false,
            "shots": [
                { "from": 0.0, "to": 0.5, "camera": { "move": "pull_out", "amount": 3.0 } },
                { "from": 0.5, "to": 1.0 }
            ]
        }
    });
    std::fs::write(dir.path().join("scene.json"), scene.to_string()).unwrap();
    let columns = |out: &str, blur: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_rust-motion"))
            .args(["scene3d", "render", "scene.json", "--spp", "64", "-o", out])
            .args(blur)
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        red_columns(&dir.path().join(out).join("frame_0001.png")).expect("a heart")
    };

    let sharp = columns("sharp", &[]);
    let blurred = columns("blurred", &["--motion-blur", "1"]);

    // The camera only pulls further away while the shutter is open before the cut.
    assert!(
        blurred.0 + 1 >= sharp.0 && blurred.1 <= sharp.1 + 1,
        "{blurred:?} against {sharp:?}"
    );
}

#[test]
fn a_shutter_closes_where_a_clip_starts_over() {
    let dir = tempfile::tempdir().unwrap();
    // 0.12 s at 30 fps: the shutter of the last frame, at 0.1 s, would reach into a second
    // pass of the clip, where the square is back at its start.
    let model = sliding_square_gltf(true, 0.12, 0.0);
    let columns = |out: &str, blur: &[&str]| {
        let mut args = vec!["--width", "128", "--height", "96", "--spp", "16"];
        args.extend_from_slice(&["--fps", "30", "-o", out]);
        args.extend_from_slice(blur);
        let output = render_model(dir.path(), &model, &args);
        assert!(output.status.success(), "{}", stderr(&output));
        red_columns(&dir.path().join(out).join("frame_0003.png"))
    };

    let sharp = columns("sharp", &[]);
    let blurred = columns("blurred", &["--motion-blur", "1"]);

    // The square only slides to the right.
    if let Some((left, _)) = blurred {
        let (sharp_left, _) = sharp.expect("the square is only where the sharp frame has it");
        assert!(left + 1 >= sharp_left, "{blurred:?} against {sharp:?}");
    }
}

#[test]
fn caustics_are_a_choice_of_the_path_tracer() {
    let dir = tempfile::tempdir().unwrap();
    // The square as a glass solid, so that shadow rays to the softboxes cross it.
    let glass = square_gltf(false).replace(
        r#""metallicFactor": 0.0}}]"#,
        r#""metallicFactor": 0.0}, "extensions": {
              "KHR_materials_transmission": {"transmissionFactor": 1.0},
              "KHR_materials_volume": {"thicknessFactor": 0.5}}}]"#,
    );
    assert!(glass.contains("KHR_materials_volume"));
    let picture = |extra: &[&str]| {
        let mut args = vec![
            "--width", "64", "--height", "48", "--spp", "16", "-o", "out.png",
        ];
        args.extend_from_slice(extra);
        let output = render_model(dir.path(), &glass, &args);
        assert!(output.status.success(), "{}", stderr(&output));
        image::open(dir.path().join("out.png")).unwrap().to_rgb8()
    };
    assert_ne!(picture(&[]), picture(&["--caustics"]));

    // The SDF presets have an integrator of their own.
    let output = Command::new(env!("CARGO_BIN_EXE_rust-motion"))
        .args(["scene3d", "render", "--preset", "jelly", "--caustics"])
        .args(["-o", "jelly.png"])
        .current_dir(dir.path())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(4), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("--caustics"),
        "{}",
        stderr(&output)
    );
}
