//! CLI integration tests for `rust-motion scene3d`.

use image::GenericImageView;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn cli_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_rust-motion"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

fn tmp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("rust_motion_scene3d_{label}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(args: &[&str]) -> Output {
    Command::new(cli_bin())
        .current_dir(repo_root())
        .args(args)
        .output()
        .expect("rust-motion CLI executes")
}

fn tiny_document(dir: &std::path::Path) -> PathBuf {
    let path = dir.join("tiny.json");
    fs::write(
        &path,
        r#"{
            "version": 2,
            "viewport": { "width": 24, "height": 30 },
            "seed": 7,
            "look": "candy_pop",
            "nodes": [
                {
                    "id": "hearts",
                    "shape": { "type": "inflate", "outline": { "name": "heart" } },
                    "material": { "preset": "candy", "colors": { "palette": "candy", "assign": "neighbours_differ" } },
                    "arrange": { "type": "tile", "pattern": "brick", "across": 1, "spacing": "snug", "jitter": "calm", "bleed": false }
                }
            ]
        }"#,
    )
    .unwrap();
    path
}

#[test]
fn scene3d_check_and_explain_the_example_document() {
    let doc = repo_root().join("examples/3d/hearts.json");
    let output = run(&["scene3d", "check", doc.to_str().unwrap()]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("OK:"), "{stdout}");
    assert!(stdout.contains("1080x1350"), "{stdout}");

    let output = run(&["scene3d", "check", doc.to_str().unwrap(), "--json"]);
    assert!(output.status.success(), "{output:?}");
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["ok"], true);
    assert_eq!(value["valid"], true);
    assert_eq!(value["viewport"]["width"], 1080);
    assert_eq!(value["nodes"], 1);

    let output = run(&["scene3d", "explain", doc.to_str().unwrap()]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("scene3d document v2"), "{stdout}");
    assert!(stdout.contains("5x7 (35 copies)"), "{stdout}");
    assert!(stdout.contains("look: candy_pop"), "{stdout}");
}

#[test]
fn scene3d_check_rejects_unknown_names_with_exit_code_four() {
    let dir = tmp_dir("invalid");
    let path = dir.join("bad.json");
    fs::write(
        &path,
        r#"{ "version": 2, "looks": "candy_pop", "nodes": [ { "id": "a", "shape": { "type": "inflate", "outline": { "name": "heart" } } } ] }"#,
    )
    .unwrap();
    let output = run(&["scene3d", "check", path.to_str().unwrap(), "--json"]);
    assert_eq!(output.status.code(), Some(4), "{output:?}");
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["ok"], false);
    assert_eq!(value["code"], "unknown_name");
    let error = value["error"].as_str().unwrap();
    assert!(error.contains("looks"), "{error}");
    assert!(error.contains("did you mean `look`?"), "{error}");
}

#[test]
fn scene3d_render_document_writes_png() {
    let dir = tmp_dir("render");
    let doc = tiny_document(&dir);
    let out = dir.join("tiny.png");
    let output = run(&[
        "scene3d",
        "render",
        doc.to_str().unwrap(),
        "--tier",
        "final",
        "--spp",
        "1",
        "--depth",
        "2",
        "--width",
        "16",
        "--height",
        "20",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("16x20"), "{stdout}");
    assert!(stdout.contains("->"), "{stdout}");
    let image = image::open(&out).expect("PNG decodes");
    assert_eq!(image.dimensions(), (16, 20));
}

#[test]
fn scene3d_render_preset_and_json_report() {
    let dir = tmp_dir("preset");
    let out = dir.join("hearts.png");
    let output = run(&[
        "scene3d",
        "render",
        "--preset",
        "hearts",
        "--tier",
        "sketch",
        "--width",
        "12",
        "--height",
        "15",
        "--spp",
        "1",
        "--depth",
        "1",
        "--out",
        out.to_str().unwrap(),
        "--json",
    ]);
    assert!(output.status.success(), "{output:?}");
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["ok"], true);
    assert_eq!(value["name"], "hearts");
    assert_eq!(value["width"], 12);
    assert_eq!(value["height"], 15);
    assert_eq!(value["max_spp"], 1);
    assert_eq!(value["depth"], 1);
    let image = image::open(&out).expect("PNG decodes");
    assert_eq!(image.dimensions(), (12, 15));
}

#[cfg(not(feature = "gpu"))]
#[test]
fn scene3d_gpu_preset_without_gpu_feature_reports_build_needed() {
    let dir = tmp_dir("no_gpu");
    let out = dir.join("jelly.png");
    let output = run(&[
        "scene3d",
        "render",
        "--preset",
        "jelly",
        "--tier",
        "sketch",
        "--out",
        out.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(!out.exists());
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["ok"], false);
    assert_eq!(value["code"], "gpu_unavailable");
    assert!(value["error"].as_str().unwrap().contains("--features gpu"));
}

#[cfg(feature = "gpu")]
fn is_no_gpu_adapter(output: &Output) -> bool {
    if output.status.code() != Some(1) {
        return false;
    }
    serde_json::from_slice::<serde_json::Value>(&output.stdout).is_ok_and(|v| {
        v["code"] == "gpu_unavailable"
            && v["error"]
                .as_str()
                .is_some_and(|e| e.contains("no GPU adapter"))
    })
}

#[cfg(feature = "gpu")]
#[test]
fn scene3d_gpu_presets_render_tiny_images() {
    let dir = tmp_dir("gpu_presets");
    for preset in ["jelly", "glass", "cluster", "creature"] {
        let out = dir.join(format!("{preset}.png"));
        let output = run(&[
            "scene3d",
            "render",
            "--preset",
            preset,
            "--tier",
            "final",
            "--width",
            "16",
            "--height",
            "20",
            "--spp",
            "2",
            "--out",
            out.to_str().unwrap(),
            "--json",
        ]);
        if is_no_gpu_adapter(&output) {
            eprintln!("skipping {preset}: no GPU adapter on this host");
            return;
        }
        assert!(output.status.success(), "{preset}: {output:?}");
        let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(value["ok"], true);
        assert_eq!(value["device"], "gpu");
        assert_eq!(value["name"], preset);
        assert_eq!(value["width"], 16);
        assert_eq!(value["height"], 20);
        assert_eq!(value["max_spp"], 2);
        let image = image::open(&out).expect("PNG decodes");
        assert_eq!(image.dimensions(), (16, 20));
    }
}

#[cfg(feature = "gpu")]
#[test]
fn scene3d_gpu_presets_reject_cpu_only_overrides() {
    let dir = tmp_dir("gpu_validation");
    let out = dir.join("out.png");
    for extra in [
        &["--depth", "2"][..],
        &["--noise", "0.01"][..],
        &["--aperture", "2.0"][..],
    ] {
        let mut args = vec![
            "scene3d",
            "render",
            "--preset",
            "glass",
            "--out",
            out.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let output = run(&args);
        assert_eq!(output.status.code(), Some(4), "{extra:?}: {output:?}");
        assert!(!out.exists());
    }
    let output = run(&[
        "scene3d",
        "render",
        "--preset",
        "jelly",
        "--denoise",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(output.status.code(), Some(4), "{output:?}");
    assert!(!out.exists());
}

#[test]
fn scene3d_render_rejects_bad_options() {
    let dir = tmp_dir("bad_options");
    let out = dir.join("out.png");
    let output = run(&[
        "scene3d",
        "render",
        "--preset",
        "hearts",
        "--spp",
        "0",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(output.status.code(), Some(4), "{output:?}");
    assert!(!out.exists());

    let output = run(&[
        "scene3d",
        "render",
        "--preset",
        "hearts",
        "--out",
        dir.join("out.jpg").to_str().unwrap(),
    ]);
    assert_eq!(output.status.code(), Some(4), "{output:?}");
}

#[test]
fn scene3d_check_and_explain_extended_gpu_documents_on_all_builds() {
    for name in [
        "jelly",
        "glass",
        "cluster",
        "creature",
        "megacity",
        "diorama",
        "cyberdeck",
    ] {
        let doc = repo_root().join(format!("examples/3d/{name}.json"));
        let check = run(&["scene3d", "check", doc.to_str().unwrap(), "--json"]);
        assert!(check.status.success(), "{name}: {check:?}");
        let v: serde_json::Value = serde_json::from_slice(&check.stdout).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["animated"], true);
        assert_eq!(v["frames"], 48);

        let explain = run(&["scene3d", "explain", doc.to_str().unwrap()]);
        assert!(explain.status.success(), "{name}: {explain:?}");
        let stdout = String::from_utf8_lossy(&explain.stdout);
        assert!(stdout.contains("timeline:"), "{name}: {stdout}");
    }
}

#[test]
fn scene3d_cpu_animation_sequence_resume_and_mp4() {
    let dir = tmp_dir("anim_cpu");
    let seq_dir = dir.join("seq");
    let output = run(&[
        "scene3d",
        "render",
        "--preset",
        "hearts",
        "--width",
        "16",
        "--height",
        "20",
        "--spp",
        "1",
        "--depth",
        "1",
        "--duration",
        "0.2",
        "--fps",
        "10",
        "--loop",
        "--camera-move",
        "sway",
        "--out",
        seq_dir.to_str().unwrap(),
        "--json",
    ]);
    assert!(output.status.success(), "{output:?}");
    let v: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["frames"], 2);
    assert_eq!(v["rendered_frames"], 2);
    assert_eq!(v["skipped_frames"], 0);
    assert!(seq_dir.join("frame_0000.png").exists());
    assert!(seq_dir.join("frame_0001.png").exists());
    assert!(seq_dir.join("manifest.json").exists());

    // Resume skips all already-completed frames.
    let resumed = run(&[
        "scene3d",
        "render",
        "--preset",
        "hearts",
        "--width",
        "16",
        "--height",
        "20",
        "--spp",
        "1",
        "--depth",
        "1",
        "--duration",
        "0.2",
        "--fps",
        "10",
        "--loop",
        "--camera-move",
        "sway",
        "--resume",
        "--out",
        seq_dir.to_str().unwrap(),
        "--json",
    ]);
    assert!(resumed.status.success(), "{resumed:?}");
    let rv: serde_json::Value = serde_json::from_slice(&resumed.stdout).unwrap();
    assert_eq!(rv["rendered_frames"], 0);
    assert_eq!(rv["skipped_frames"], 2);

    // Mismatched settings fail cleanly on --resume.
    let mismatch = run(&[
        "scene3d",
        "render",
        "--preset",
        "hearts",
        "--width",
        "16",
        "--height",
        "20",
        "--spp",
        "2",
        "--depth",
        "1",
        "--duration",
        "0.2",
        "--fps",
        "10",
        "--loop",
        "--camera-move",
        "sway",
        "--resume",
        "--out",
        seq_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(mismatch.status.code(), Some(4), "{mismatch:?}");

    // MP4 video output encodes without ffmpeg.
    let mp4 = dir.join("hearts.mp4");
    let video = run(&[
        "scene3d",
        "render",
        "--preset",
        "hearts",
        "--width",
        "32",
        "--height",
        "32",
        "--spp",
        "1",
        "--depth",
        "1",
        "--duration",
        "0.2",
        "--fps",
        "10",
        "--loop",
        "--camera-move",
        "sway",
        "--out",
        mp4.to_str().unwrap(),
        "--json",
    ]);
    assert!(video.status.success(), "{video:?}");
    assert!(fs::metadata(&mp4).unwrap().len() > 200);
}

#[test]
fn scene3d_mp4_never_deletes_existing_user_frames_directory() {
    let dir = tmp_dir("preserve_user_dir");
    let user_dir = dir.join("movie_frames");
    fs::create_dir_all(&user_dir).unwrap();
    let sentinel = user_dir.join("keep.txt");
    fs::write(&sentinel, b"do not delete user data").unwrap();

    let mp4 = dir.join("movie.mp4");
    let output = run(&[
        "scene3d",
        "render",
        "--preset",
        "hearts",
        "--width",
        "32",
        "--height",
        "32",
        "--spp",
        "1",
        "--depth",
        "1",
        "--duration",
        "0.2",
        "--fps",
        "10",
        "--out",
        mp4.to_str().unwrap(),
        "--json",
    ]);
    assert!(output.status.success(), "{output:?}");
    assert!(
        sentinel.exists(),
        "pre-existing movie_frames/keep.txt must not be deleted"
    );
    assert_eq!(fs::read(&sentinel).unwrap(), b"do not delete user data");
}

#[test]
fn scene3d_resume_rerenders_corrupted_frame_and_enforces_scale_budget() {
    let dir = tmp_dir("resume_integrity");
    let seq_dir = dir.join("seq");
    let base_args = [
        "scene3d",
        "render",
        "--preset",
        "hearts",
        "--width",
        "16",
        "--height",
        "20",
        "--spp",
        "1",
        "--depth",
        "1",
        "--duration",
        "0.2",
        "--fps",
        "10",
        "--loop",
        "--out",
        seq_dir.to_str().unwrap(),
        "--json",
    ];
    let first = run(&base_args);
    assert!(first.status.success(), "{first:?}");

    // Corrupt frame 0 after completion.
    let f0 = seq_dir.join("frame_0000.png");
    fs::write(&f0, b"corrupted png bytes").unwrap();

    let mut resume_args = base_args.to_vec();
    resume_args.push("--resume");
    let resumed = run(&resume_args);
    assert!(resumed.status.success(), "{resumed:?}");
    let rv: serde_json::Value = serde_json::from_slice(&resumed.stdout).unwrap();
    assert_eq!(rv["rendered_frames"], 1, "corrupted frame 0 must re-render");
    assert_eq!(rv["skipped_frames"], 1, "intact frame 1 must be skipped");
    assert_eq!(
        image::open(&f0)
            .expect("re-rendered PNG decodes")
            .dimensions(),
        (16, 20)
    );

    // Extreme --scale (1080*16 = 17280) must be rejected by the final resolution budget.
    let out = dir.join("huge.png");
    let huge = run(&[
        "scene3d",
        "render",
        "--preset",
        "hearts",
        "--scale",
        "16",
        "--spp",
        "1",
        "--out",
        out.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(huge.status.code(), Some(4), "{huge:?}");
    let hv: serde_json::Value = serde_json::from_slice(&huge.stdout).unwrap();
    assert_eq!(hv["code"], "resource_limit");
    assert!(!out.exists());
}

#[cfg(feature = "gpu")]
#[test]
fn scene3d_animation_respects_gpu_bvh_backend() {
    let dir = tmp_dir("anim_gpu_bvh");
    let mp4 = dir.join("hearts_gpu_bvh.mp4");
    let output = run(&[
        "scene3d",
        "render",
        "--preset",
        "hearts",
        "--backend",
        "gpu-bvh",
        "--width",
        "32",
        "--height",
        "32",
        "--spp",
        "1",
        "--depth",
        "1",
        "--duration",
        "0.2",
        "--fps",
        "10",
        "--out",
        mp4.to_str().unwrap(),
        "--json",
    ]);
    if output.status.success() {
        let v: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
            panic!(
                "invalid json on success: {e}\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
        });
        assert_eq!(v["device"], "gpu-bvh", "{v}");
        assert_eq!(v["frames"], 2);
        assert!(v["adapter"].is_string(), "expected GPU adapter name: {v}");
        assert!(fs::metadata(&mp4).unwrap().len() > 200);
    } else {
        // Without a hardware GPU adapter or shader support, fail explicitly rather than falling back to CPU.
        let v: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
            panic!(
                "invalid json on failure (status={:?}): {e}\nstdout: {}\nstderr: {}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
        });
        assert_eq!(v["ok"], false);
        assert_ne!(v["device"], "cpu");
    }
}

#[cfg(feature = "gpu")]
#[test]
fn scene3d_gpu_editable_docs_render_still_and_mp4() {
    let dir = tmp_dir("gpu_docs");
    for name in [
        "jelly",
        "glass",
        "cluster",
        "creature",
        "megacity",
        "diorama",
        "cyberdeck",
    ] {
        let doc = repo_root().join(format!("examples/3d/{name}.json"));
        let mp4 = dir.join(format!("{name}.mp4"));
        let output = run(&[
            "scene3d",
            "render",
            doc.to_str().unwrap(),
            "--width",
            "32",
            "--height",
            "40",
            "--spp",
            "1",
            "--duration",
            "0.2",
            "--fps",
            "10",
            "--out",
            mp4.to_str().unwrap(),
            "--json",
        ]);
        if is_no_gpu_adapter(&output) {
            eprintln!("skipping {name}: no GPU adapter on this host");
            return;
        }
        assert!(output.status.success(), "{name}: {output:?}");
        let v: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["device"], "gpu");
        assert_eq!(v["frames"], 2);
        assert!(
            fs::metadata(&mp4).unwrap().len() > 200,
            "{name} mp4 too small"
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
fn scene3d_inspect_reports_quantitative_critique_json() {
    let doc = repo_root().join("examples/3d/diorama.json");
    let output = run(&[
        "scene3d",
        "inspect",
        doc.to_str().unwrap(),
        "--width",
        "120",
        "--height",
        "150",
        "--spp",
        "8",
        "--json",
    ]);
    if is_no_gpu_adapter(&output) {
        eprintln!("skipping inspect gpu test: no GPU adapter on this host");
        return;
    }
    assert!(output.status.success(), "{output:?}");
    let v: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["device"], "gpu");
    assert!(v["score"].as_u64().is_some());
    assert!(v["mean_luma"].as_f64().is_some());
    assert!(v["center_to_border_focus"].as_f64().is_some());
    assert!(v["warnings"].is_array());
}

#[test]
fn scene3d_env_map_lights_the_path_traced_scene() {
    let dir = tmp_dir("env_map");
    let doc = tiny_document(&dir);
    let map = dir.join("sky.png");
    image::RgbImage::from_fn(16, 8, |_, y| {
        if y < 4 {
            image::Rgb([20, 60, 255])
        } else {
            image::Rgb([10, 10, 10])
        }
    })
    .save(&map)
    .unwrap();
    let render = |name: &str, extra: &[&str]| {
        let out = dir.join(name);
        let mut args = vec![
            "scene3d",
            "render",
            doc.to_str().unwrap(),
            "--tier",
            "sketch",
            "--out",
            out.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let output = run(&args);
        assert!(output.status.success(), "{output:?}");
        image::open(&out).unwrap().to_rgb8().into_raw()
    };

    let plain = render("plain.png", &[]);
    let lit = render("lit.png", &["--env-map", map.to_str().unwrap()]);
    let dimmed = render(
        "dimmed.png",
        &[
            "--env-map",
            map.to_str().unwrap(),
            "--env-intensity",
            "0.2",
            "--env-rotation",
            "-90",
        ],
    );
    assert_ne!(plain, lit, "the map changes the picture");
    let sum = |pixels: &[u8]| pixels.iter().map(|&v| u64::from(v)).sum::<u64>();
    assert!(sum(&dimmed) < sum(&lit), "a dimmer map gives less light");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn scene3d_inspect_uses_the_env_map() {
    let dir = tmp_dir("env_map_inspect");
    let doc = tiny_document(&dir);
    let doc = doc.to_str().unwrap();
    let map = dir.join("white.png");
    image::RgbImage::from_pixel(16, 8, image::Rgb([255, 255, 255]))
        .save(&map)
        .unwrap();
    let luma = |what: &[&str], extra: &[&str]| {
        let mut args = vec!["scene3d", "inspect"];
        args.extend_from_slice(what);
        args.extend_from_slice(&["--width", "48", "--height", "64", "--spp", "4", "--json"]);
        args.extend_from_slice(extra);
        let output = run(&args);
        assert!(output.status.success(), "{output:?}");
        let v: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        v["mean_luma"].as_f64().unwrap()
    };
    let env = ["--env-map", map.to_str().unwrap(), "--env-intensity", "4"];
    for what in [&[doc][..], &["--preset", "hearts"][..]] {
        assert_ne!(luma(what, &[]), luma(what, &env), "{what:?}");
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn scene3d_env_map_rejects_what_it_cannot_use() {
    let dir = tmp_dir("env_map_errors");
    let doc = tiny_document(&dir);
    let doc = doc.to_str().unwrap();
    let out = dir.join("never.png");
    let out = out.to_str().unwrap();
    let broken = dir.join("broken.hdr");
    fs::write(&broken, "not an image").unwrap();
    let broken = broken.to_str().unwrap();
    let missing = dir.join("missing.hdr");
    let missing = missing.to_str().unwrap();
    let v1 = repo_root().join("examples/scene3d/cup-table-lamp.json");
    let v1 = v1.to_str().unwrap();

    for args in [
        vec!["scene3d", "render", doc, "--out", out, "--env-map", broken],
        vec!["scene3d", "render", doc, "--out", out, "--env-map", missing],
        vec![
            "scene3d",
            "render",
            doc,
            "--out",
            out,
            "--env-intensity",
            "2",
        ],
        vec!["scene3d", "render", v1, "--out", out, "--env-map", broken],
        vec![
            "scene3d",
            "render",
            "--preset",
            "glass",
            "--out",
            out,
            "--env-map",
            broken,
        ],
    ] {
        let output = run(&args);
        assert!(!output.status.success(), "{args:?}: {output:?}");
    }
    // A usable map is still refused where nothing path traces.
    let map = dir.join("white.png");
    image::RgbImage::from_pixel(16, 8, image::Rgb([255, 255, 255]))
        .save(&map)
        .unwrap();
    let map = map.to_str().unwrap();
    let gpu_doc = repo_root().join("examples/3d/diorama.json");
    let gpu_doc = gpu_doc.to_str().unwrap();
    for args in [
        vec!["scene3d", "render", gpu_doc, "--out", out, "--env-map", map],
        vec!["scene3d", "inspect", gpu_doc, "--env-map", map],
        vec!["scene3d", "inspect", "--preset", "glass", "--env-map", map],
    ] {
        let output = run(&args);
        assert!(!output.status.success(), "{args:?}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("--env-map applies to"),
            "{args:?}: {stderr}"
        );
    }
    assert!(!PathBuf::from(out).exists());
    fs::remove_dir_all(&dir).unwrap();
}

/// A version 1 scene document of one small ball seen from straight above.
fn small_top_view(dir: &std::path::Path) -> PathBuf {
    let path = dir.join("pea.json");
    fs::write(
        &path,
        r##"{
            "viewport": { "width": 48, "height": 32 },
            "background": "#204060",
            "camera": { "frame": { "view": "top", "margin": 0.2 } },
            "nodes": [
                { "id": "pea", "shape": { "type": "sphere", "radius": 0.02 },
                  "material": { "color": "#e0c040" } }
            ]
        }"##,
    )
    .unwrap();
    path
}

fn mean_difference(a: &std::path::Path, b: &std::path::Path) -> f64 {
    let (a, b) = (image::open(a).unwrap(), image::open(b).unwrap());
    assert_eq!(a.dimensions(), b.dimensions());
    let (a, b) = (a.to_rgb8(), b.to_rgb8());
    let total: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    total as f64 / a.len() as f64
}

#[test]
fn scene3d_path_renders_a_version_1_document() {
    let dir = tmp_dir("v1_path");
    let doc = small_top_view(&dir);
    let doc = doc.to_str().unwrap();
    let (preview, path) = (dir.join("preview.png"), dir.join("path.png"));

    let output = run(&["scene3d", "render", doc, "--out", preview.to_str().unwrap()]);
    assert!(output.status.success(), "{output:?}");
    let output = run(&[
        "scene3d",
        "render",
        doc,
        "--renderer",
        "path",
        "--spp",
        "16",
        "--out",
        path.to_str().unwrap(),
        "--json",
    ]);
    assert!(output.status.success(), "{output:?}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["device"], "cpu");
    assert_eq!(
        (report["width"].as_u64(), report["height"].as_u64()),
        (Some(48), Some(32))
    );
    // The same ball in the same place, lit by the same lights, on the same background.
    assert!(mean_difference(&preview, &path) < 25.0);
}

#[test]
fn scene3d_path_animation_keeps_the_framing_of_a_version_1_document() {
    let dir = tmp_dir("v1_anim");
    let doc = small_top_view(&dir);
    let doc = doc.to_str().unwrap();
    let still = dir.join("still.png");
    let frames = dir.join("frames");
    let video = dir.join("turn.mp4");
    let render = |extra: &[&str]| {
        let mut args = vec!["scene3d", "render", doc, "--renderer", "path", "--spp", "8"];
        args.extend_from_slice(extra);
        let output = run(&args);
        assert!(output.status.success(), "{output:?}");
    };
    render(&["--out", still.to_str().unwrap()]);
    render(&[
        "--duration",
        "0.1",
        "--fps",
        "20",
        "--frames-dir",
        frames.to_str().unwrap(),
        "--keep-frames",
        "--out",
        video.to_str().unwrap(),
    ]);
    assert!(fs::metadata(&video).unwrap().len() > 0);
    assert!(mean_difference(&still, &frames.join("frame_0000.png")) < 3.0);
}

#[test]
fn scene3d_renderer_option_is_checked() {
    let dir = tmp_dir("v1_options");
    let v1 = small_top_view(&dir);
    let v1 = v1.to_str().unwrap();
    let v2 = tiny_document(&dir);
    let out = dir.join("out.png");
    let out = out.to_str().unwrap();
    let refused = |args: &[&str], text: &str| {
        let output = run(args);
        assert_eq!(output.status.code(), Some(4), "{args:?}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(text), "{args:?}: {stderr}");
    };
    refused(
        &["scene3d", "render", v1, "--spp", "4", "--out", out],
        "--renderer path",
    );
    refused(
        &[
            "scene3d",
            "render",
            v2.to_str().unwrap(),
            "--renderer",
            "preview",
            "--out",
            out,
        ],
        "version 1",
    );

    let translucent = dir.join("glass.json");
    fs::write(
        &translucent,
        r#"{ "nodes": [ { "id": "pane", "shape": { "type": "sphere", "radius": 1.0 },
                          "material": { "color": "rgba(0, 0, 255, 0.5)" } } ] }"#,
    )
    .unwrap();
    refused(
        &[
            "scene3d",
            "render",
            translucent.to_str().unwrap(),
            "--renderer",
            "path",
            "--out",
            out,
        ],
        "pane",
    );
}
