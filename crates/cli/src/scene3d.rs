//! `rust-motion scene3d` — check, explain and render agent-first 3D scene documents.
//!
//! Supports still PNG output, PNG frame sequences, built-in H.264 MP4 video output (via
//! `rust_motion_rasterizer::render::NativeMp4Writer`, no external FFmpeg required), and
//! deterministic `--resume` via a hashed `manifest.json`.
//!
//! Exit codes follow the CLI contract: 0 success, 1 I/O or general failure, 2 argument errors,
//! 4 parse/validation errors. With `--json` (or `RUST_MOTION_JSON=1`), stdout is one JSON object.

use crate::args::{
    Scene3dBackend, Scene3dCameraMove, Scene3dCommands, Scene3dPreset, Scene3dRenderArgs,
    Scene3dRenderer, Scene3dTier, Scene3dToneMap, EXIT_GENERAL_ERROR, EXIT_VALIDATION_ERROR,
};
use crate::scene_document;
use rust_motion_rasterizer::render::{HwAccel, NativeMp4Writer};
#[cfg(feature = "gpu")]
use rust_motion_raytrace::FrameState;
use rust_motion_raytrace::{
    analyze_rgb, art, load_glb, load_gltf_json, parse_any_document, render_artwork,
    resolve_overrides, Affine, Artwork, CameraMotion, CameraMove, DocumentError, DocumentFamily,
    EnvMap, ExtDocument, Film, FrameReport, Grade, ParsedDocument, SampleOverrides, Scene,
    Settings, Shot, Shutter, Tier, Timeline, ToneMap, TraceBackend, Tracer,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[cfg(feature = "gpu")]
use rust_motion_raytrace::gpu::{
    self, AccelBackend, GpuBvhSession, GpuError, GpuPreset, GpuRenderOptions, GpuSession,
};

/// A failed `scene3d` invocation, printed either as JSON or as a concise stderr diagnostic.
#[derive(Debug)]
pub struct Scene3dFailure {
    pub exit_code: i32,
    pub message: String,
    pub code: Option<&'static str>,
}

impl Scene3dFailure {
    fn validation(message: impl Into<String>, code: &'static str) -> Self {
        Self {
            exit_code: EXIT_VALIDATION_ERROR,
            message: message.into(),
            code: Some(code),
        }
    }

    fn io(message: impl Into<String>) -> Self {
        Self {
            exit_code: EXIT_GENERAL_ERROR,
            message: message.into(),
            code: Some("io"),
        }
    }

    fn render(message: String) -> Self {
        Self {
            exit_code: EXIT_GENERAL_ERROR,
            message,
            code: None,
        }
    }

    fn document(input: &Path, error: DocumentError) -> Self {
        let code = match &error {
            DocumentError::Json(_) => "parse",
            DocumentError::TooLarge { .. } => "too_large",
            DocumentError::UnsupportedVersion { .. } => "unsupported_version",
            DocumentError::UnknownName { .. } => "unknown_name",
            DocumentError::MissingField { .. } => "missing_field",
            DocumentError::InvalidType { .. } | DocumentError::InvalidValue { .. } => {
                "invalid_value"
            }
            DocumentError::DuplicateId { .. } => "duplicate_id",
            DocumentError::InvalidColor { .. } => "invalid_color",
        };
        Self {
            exit_code: EXIT_VALIDATION_ERROR,
            message: format!("{}: {error}", input.display()),
            code: Some(code),
        }
    }

    /// Writes the failure to stdout (JSON) or stderr (human).
    pub fn emit(&self, json_mode: bool) {
        if json_mode {
            let payload = json!({
                "ok": false,
                "code": self.code.unwrap_or("error"),
                "error": self.message,
            });
            println!("{payload}");
        } else {
            eprintln!("error: {}", self.message);
        }
    }
}

/// Run one `rust-motion scene3d` subcommand.
pub fn run(command: &Scene3dCommands, json_mode: bool) -> Result<(), Scene3dFailure> {
    match command {
        Scene3dCommands::Check { document } => run_check(document, json_mode),
        Scene3dCommands::Explain { document } => run_explain(document, json_mode),
        Scene3dCommands::Render(args) => run_render(args, json_mode),
        Scene3dCommands::Inspect(args) => run_inspect(args, json_mode),
    }
}

fn emit_inspect_report(
    name: &str,
    device: &str,
    report: &FrameReport,
    render_s: f64,
    saved_to: Option<&Path>,
    json_mode: bool,
) {
    if json_mode {
        let warnings: Vec<_> = report
            .warnings
            .iter()
            .map(|w| {
                json!({
                    "code": w.code,
                    "message": w.message,
                    "suggestion": w.suggestion,
                })
            })
            .collect();
        let mut obj = json!({
            "ok": true,
            "name": name,
            "device": device,
            "width": report.width,
            "height": report.height,
            "score": report.score,
            "mean_luma": report.mean_luma,
            "p05_luma": report.p05_luma,
            "p50_luma": report.p50_luma,
            "p95_luma": report.p95_luma,
            "contrast_std": report.contrast_std,
            "shadow_clip_pct": report.shadow_clip_pct,
            "highlight_clip_pct": report.highlight_clip_pct,
            "mean_saturation": report.mean_saturation,
            "warmth": report.warmth,
            "center_sharpness": report.center_sharpness,
            "border_sharpness": report.border_sharpness,
            "center_to_border_focus": report.center_to_border_focus,
            "quadrant_luma": report.quadrant_luma,
            "lr_balance": report.lr_balance,
            "tb_balance": report.tb_balance,
            "warnings": warnings,
            "render_s": render_s,
        });
        if let Some(p) = saved_to {
            obj["output"] = json!(p.display().to_string());
        }
        println!("{obj}");
    } else {
        println!(
            "inspect {name} ({device}) {}x{} score={}/100 luma={:.3} (p05={:.2} p50={:.2} p95={:.2}) \
             contrast={:.3} focus_ratio={:.2} sat={:.2} lr={:+.2} time={:.2}s",
            report.width,
            report.height,
            report.score,
            report.mean_luma,
            report.p05_luma,
            report.p50_luma,
            report.p95_luma,
            report.contrast_std,
            report.center_to_border_focus,
            report.mean_saturation,
            report.lr_balance,
            render_s,
        );
        for w in &report.warnings {
            println!("  warning [{}]: {} -> {}", w.code, w.message, w.suggestion);
        }
    }
}

fn run_inspect(args: &Scene3dRenderArgs, json_mode: bool) -> Result<(), Scene3dFailure> {
    validate_render_args(args)?;
    refuse_motion_blur(args)?;
    let started = Instant::now();
    let spp = args.spp.unwrap_or(16).max(1);
    let tier = if args.width.is_some() || args.height.is_some() {
        tier_of(args.tier)
    } else {
        Tier::Sketch
    };
    let overrides = SampleOverrides {
        spp: Some(spp),
        noise: args.noise,
        depth: args.depth,
        scale: args.scale,
        width: args.width,
        height: args.height,
        tonemap: Some(tonemap_or_neutral(args.tonemap)),
        exposure: None,
        multi_ggx: args.multi_ggx.then_some(true),
        shadow_terminator: (args.shadow_terminator > 0.0).then_some(args.shadow_terminator),
        caustics: args.caustics.then_some(true),
    };

    if let Some(preset) = args.preset {
        if is_gpu_preset(preset) {
            return run_inspect_gpu_preset(args, preset, tier, overrides, started, json_mode);
        }
        let mut artwork = match preset {
            Scene3dPreset::Hearts => art::hearts(),
            Scene3dPreset::Quill => art::quill(),
            _ => unreachable!(),
        };
        let (rw, rh, _) = resolved_dimensions(
            artwork.width,
            artwork.height,
            tier,
            overrides,
            args.seed.unwrap_or(artwork.seed),
        );
        validate_render_budget(rw, rh)?;
        if let Some(map) = &args.env_map {
            apply_env_map(&mut artwork, map, args)?;
        }
        artwork.grade.exposure *= args.exposure;
        artwork.camera.aperture *= args.aperture;
        let (rendered, device_label) = match args.backend {
            Scene3dBackend::Cpu => (render_artwork(&artwork, tier, args.seed, overrides), "cpu"),
            other => (
                render_scene_gpu_bvh(&artwork, tier, args.seed, overrides, other, args.denoise)?,
                backend_label(other),
            ),
        };
        let report = analyze_rgb(&rendered.rgb, rendered.width, rendered.height);
        if let Some(out) = &args.out {
            ensure_parent_dir(out)?;
            write_png(out, &rendered.rgb, rendered.width, rendered.height)?;
        }
        emit_inspect_report(
            preset_name(preset),
            device_label,
            &report,
            started.elapsed().as_secs_f64(),
            args.out.as_deref(),
            json_mode,
        );
        return Ok(());
    }

    let path = args.document.as_ref().ok_or_else(|| {
        Scene3dFailure::validation("provide a document or --preset", "invalid_value")
    })?;
    let (_, parsed) = read_document(path)?;
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("scene");
    match parsed {
        ParsedDocument::Cpu(doc) => {
            let mut artwork = doc.resolve().artwork;
            let (rw, rh, _) = resolved_dimensions(
                artwork.width,
                artwork.height,
                tier,
                overrides,
                args.seed.unwrap_or(artwork.seed),
            );
            validate_render_budget(rw, rh)?;
            if let Some(map) = &args.env_map {
                apply_env_map(&mut artwork, map, args)?;
            }
            artwork.grade.exposure *= args.exposure;
            artwork.camera.aperture *= args.aperture;
            let (rendered, device_label) = match args.backend {
                Scene3dBackend::Cpu => {
                    (render_artwork(&artwork, tier, args.seed, overrides), "cpu")
                }
                other => (
                    render_scene_gpu_bvh(
                        &artwork,
                        tier,
                        args.seed,
                        overrides,
                        other,
                        args.denoise,
                    )?,
                    backend_label(other),
                ),
            };
            let report = analyze_rgb(&rendered.rgb, rendered.width, rendered.height);
            if let Some(out) = &args.out {
                ensure_parent_dir(out)?;
                write_png(out, &rendered.rgb, rendered.width, rendered.height)?;
            }
            emit_inspect_report(
                name,
                device_label,
                &report,
                started.elapsed().as_secs_f64(),
                args.out.as_deref(),
                json_mode,
            );
            Ok(())
        }
        ParsedDocument::Gpu(ext) => {
            if args.env_map.is_some() {
                return Err(Scene3dFailure::validation(
                    ENV_MAP_NEEDS_PATH_TRACER,
                    "invalid_value",
                ));
            }
            run_inspect_gpu_doc(args, *ext, name, tier, overrides, started, json_mode)
        }
    }
}

#[cfg(feature = "gpu")]
fn run_inspect_gpu_preset(
    args: &Scene3dRenderArgs,
    preset: Scene3dPreset,
    tier: Tier,
    overrides: SampleOverrides,
    started: Instant,
    json_mode: bool,
) -> Result<(), Scene3dFailure> {
    let seed = args.seed.unwrap_or(match preset {
        Scene3dPreset::Jelly | Scene3dPreset::Glass => 7,
        _ => 1,
    });
    let (width, height, spp) = resolved_dimensions(1080, 1350, tier, overrides, seed);
    validate_render_budget(width, height)?;
    let options = GpuRenderOptions {
        width,
        height,
        spp,
        seed,
        exposure: args.exposure,
        denoise: is_toy_preset(preset) && args.denoise,
        tonemap: tonemap_or_neutral(args.tonemap),
    };
    let session = GpuSession::for_preset(gpu_preset_of(preset)).map_err(gpu_failure)?;
    let state = FrameState::default();
    let rendered = gpu::render_preset_frame(&session, gpu_preset_of(preset), &options, &state)
        .map_err(gpu_failure)?;
    let report = analyze_rgb(&rendered.rgb, rendered.width, rendered.height);
    if let Some(out) = &args.out {
        ensure_parent_dir(out)?;
        write_png(out, &rendered.rgb, rendered.width, rendered.height)?;
    }
    emit_inspect_report(
        preset_name(preset),
        "gpu",
        &report,
        started.elapsed().as_secs_f64(),
        args.out.as_deref(),
        json_mode,
    );
    Ok(())
}

#[cfg(feature = "gpu")]
fn run_inspect_gpu_doc(
    args: &Scene3dRenderArgs,
    doc: ExtDocument,
    name: &str,
    tier: Tier,
    overrides: SampleOverrides,
    started: Instant,
    json_mode: bool,
) -> Result<(), Scene3dFailure> {
    let seed = args.seed.unwrap_or(doc.seed);
    let (width, height, spp) = resolved_dimensions(
        doc.viewport.width,
        doc.viewport.height,
        tier,
        overrides,
        seed,
    );
    validate_render_budget(width, height)?;
    let options = GpuRenderOptions {
        width,
        height,
        spp,
        seed,
        exposure: args.exposure,
        denoise: matches!(doc.family, DocumentFamily::Toys | DocumentFamily::Megacity)
            && args.denoise,
        tonemap: tonemap_or_neutral(args.tonemap),
    };
    let session = GpuSession::for_document(&doc).map_err(gpu_failure)?;
    let state = FrameState::default();
    let rendered =
        gpu::render_document_frame(&session, &doc, &options, &state).map_err(gpu_failure)?;
    let report = analyze_rgb(&rendered.rgb, rendered.width, rendered.height);
    if let Some(out) = &args.out {
        ensure_parent_dir(out)?;
        write_png(out, &rendered.rgb, rendered.width, rendered.height)?;
    }
    emit_inspect_report(
        name,
        "gpu",
        &report,
        started.elapsed().as_secs_f64(),
        args.out.as_deref(),
        json_mode,
    );
    Ok(())
}

#[cfg(not(feature = "gpu"))]
fn run_inspect_gpu_preset(
    _args: &Scene3dRenderArgs,
    preset: Scene3dPreset,
    _tier: Tier,
    _overrides: SampleOverrides,
    _started: Instant,
    _json_mode: bool,
) -> Result<(), Scene3dFailure> {
    Err(Scene3dFailure {
        exit_code: EXIT_GENERAL_ERROR,
        message: format!(
            "preset `{}` needs a GPU build: rebuild with --features gpu",
            preset_name(preset)
        ),
        code: Some("gpu_unavailable"),
    })
}

#[cfg(not(feature = "gpu"))]
fn run_inspect_gpu_doc(
    _args: &Scene3dRenderArgs,
    doc: ExtDocument,
    _name: &str,
    _tier: Tier,
    _overrides: SampleOverrides,
    _started: Instant,
    _json_mode: bool,
) -> Result<(), Scene3dFailure> {
    Err(Scene3dFailure {
        exit_code: EXIT_GENERAL_ERROR,
        message: format!(
            "document family `{}` needs a GPU build: rebuild with --features gpu",
            doc.family.name()
        ),
        code: Some("gpu_unavailable"),
    })
}

fn read_document(path: &Path) -> Result<(String, ParsedDocument), Scene3dFailure> {
    let text = fs::read_to_string(path)
        .map_err(|e| Scene3dFailure::io(format!("{}: {e}", path.display())))?;
    let parsed =
        parse_any_document(&text).map_err(|error| Scene3dFailure::document(path, error))?;
    Ok((text, parsed))
}

fn run_check(path: &Path, json_mode: bool) -> Result<(), Scene3dFailure> {
    let (_, doc) = read_document(path)?;
    let viewport = doc.viewport();
    if json_mode {
        println!(
            "{}",
            json!({
                "ok": true,
                "valid": true,
                "version": 2,
                "family": doc.family_name(),
                "viewport": {"width": viewport.width, "height": viewport.height},
                "seed": doc.seed(),
                "nodes": doc.node_count(),
                "animated": doc.timeline().is_some(),
                "frames": doc.timeline().map(Timeline::frame_count).unwrap_or(1),
            })
        );
    } else {
        let anim = match doc.timeline() {
            Some(tl) => format!(
                ", timeline {:.2}s @ {:.1}fps ({} frames)",
                tl.duration,
                tl.fps,
                tl.frame_count()
            ),
            None => String::new(),
        };
        println!(
            "OK: {} — v2 {} document, {}x{}, seed {}{anim}",
            path.display(),
            doc.family_name(),
            viewport.width,
            viewport.height,
            doc.seed()
        );
    }
    Ok(())
}

fn run_explain(path: &Path, json_mode: bool) -> Result<(), Scene3dFailure> {
    let (_, doc) = read_document(path)?;
    let explain = doc.explain();
    if json_mode {
        println!(
            "{}",
            json!({
                "ok": true,
                "input": path.display().to_string(),
                "family": doc.family_name(),
                "explain": explain,
            })
        );
    } else {
        print!("{explain}");
    }
    Ok(())
}

fn tier_of(tier: Scene3dTier) -> Tier {
    match tier {
        Scene3dTier::Sketch => Tier::Sketch,
        Scene3dTier::Preview => Tier::Preview,
        Scene3dTier::Final => Tier::Final,
    }
}

fn tier_name(tier: Scene3dTier) -> &'static str {
    match tier {
        Scene3dTier::Sketch => "sketch",
        Scene3dTier::Preview => "preview",
        Scene3dTier::Final => "final",
    }
}

fn preset_name(preset: Scene3dPreset) -> &'static str {
    match preset {
        Scene3dPreset::Hearts => "hearts",
        Scene3dPreset::Quill => "quill",
        Scene3dPreset::Jelly => "jelly",
        Scene3dPreset::Glass => "glass",
        Scene3dPreset::Cluster => "cluster",
        Scene3dPreset::Creature => "creature",
    }
}

fn is_gpu_preset(preset: Scene3dPreset) -> bool {
    matches!(
        preset,
        Scene3dPreset::Jelly
            | Scene3dPreset::Glass
            | Scene3dPreset::Cluster
            | Scene3dPreset::Creature
    )
}

fn is_toy_preset(preset: Scene3dPreset) -> bool {
    matches!(preset, Scene3dPreset::Cluster | Scene3dPreset::Creature)
}

fn camera_move_of(mv: Scene3dCameraMove) -> CameraMove {
    match mv {
        Scene3dCameraMove::Static => CameraMove::Static,
        Scene3dCameraMove::Orbit => CameraMove::Orbit,
        Scene3dCameraMove::PushIn => CameraMove::PushIn,
        Scene3dCameraMove::PullOut => CameraMove::PullOut,
        Scene3dCameraMove::TiltSweep => CameraMove::TiltSweep,
        Scene3dCameraMove::Sway => CameraMove::Sway,
    }
}

fn tonemap_of(t: Scene3dToneMap) -> ToneMap {
    match t {
        Scene3dToneMap::Neutral => ToneMap::Neutral,
        Scene3dToneMap::Agx => ToneMap::Agx,
        Scene3dToneMap::AgxPunchy => ToneMap::AgxPunchy,
        Scene3dToneMap::Standard => ToneMap::Standard,
    }
}

/// The curve of a render that has none of its own.
fn tonemap_or_neutral(tonemap: Option<Scene3dToneMap>) -> ToneMap {
    tonemap.map_or(ToneMap::Neutral, tonemap_of)
}

fn round_even(n: usize) -> usize {
    if n.is_multiple_of(2) {
        n.max(2)
    } else {
        n + 1
    }
}

/// The shutter that `--motion-blur` and `--motion-steps` describe.
fn shutter_of(args: &Scene3dRenderArgs) -> Result<Option<Shutter>, Scene3dFailure> {
    args.motion_blur
        .map(|open| Shutter::new(open, args.motion_steps.unwrap_or(MOTION_STEPS)))
        .transpose()
        .map_err(|message| {
            Scene3dFailure::validation(format!("--motion-blur: {message}"), "invalid_value")
        })
}

/// A render that `--motion-blur` cannot blur says so instead of ignoring it.
fn refuse_motion_blur(args: &Scene3dRenderArgs) -> Result<(), Scene3dFailure> {
    if args.motion_blur.is_some() {
        return Err(Scene3dFailure::validation(
            "--motion-blur applies to the frames of a path-traced animation: a document, \
             glTF model, hearts or quill with a timeline, not a still or a GPU SDF scene",
            "invalid_value",
        ));
    }
    Ok(())
}

fn validate_render_args(args: &Scene3dRenderArgs) -> Result<(), Scene3dFailure> {
    if let Some(spp) = args.spp {
        if spp == 0 || spp > 1_000_000 {
            return Err(Scene3dFailure::validation(
                "--spp must be between 1 and 1000000",
                "invalid_value",
            ));
        }
    }
    if let Some(noise) = args.noise {
        if !noise.is_finite() || noise < 0.0 {
            return Err(Scene3dFailure::validation(
                "--noise must be a finite value >= 0",
                "invalid_value",
            ));
        }
    }
    if let Some(depth) = args.depth {
        if depth == 0 || depth > 64 {
            return Err(Scene3dFailure::validation(
                "--depth must be between 1 and 64",
                "invalid_value",
            ));
        }
    }
    if let Some(scale) = args.scale {
        if !scale.is_finite() || scale <= 0.0 || scale > 16.0 {
            return Err(Scene3dFailure::validation(
                "--scale must be a finite value in (0, 16]",
                "invalid_value",
            ));
        }
    }
    for (name, value) in [("--width", args.width), ("--height", args.height)] {
        if let Some(v) = value {
            if v == 0 || v > 16_384 {
                return Err(Scene3dFailure::validation(
                    format!("{name} must be between 1 and 16384"),
                    "invalid_value",
                ));
            }
        }
    }
    if !args.exposure.is_finite() || args.exposure <= 0.0 {
        return Err(Scene3dFailure::validation(
            "--exposure must be a finite value > 0",
            "invalid_value",
        ));
    }
    if !args.aperture.is_finite() || args.aperture < 0.0 {
        return Err(Scene3dFailure::validation(
            "--aperture must be a finite value >= 0",
            "invalid_value",
        ));
    }
    if !args.shadow_terminator.is_finite() || !(0.0..=1.0).contains(&args.shadow_terminator) {
        return Err(Scene3dFailure::validation(
            "--shadow-terminator must be a finite value in [0, 1]",
            "invalid_value",
        ));
    }
    if let Some(d) = args.duration {
        if !d.is_finite() || d <= 0.0 || d > MAX_DURATION_S {
            return Err(Scene3dFailure::validation(
                "--duration must be in (0, 600] seconds",
                "invalid_value",
            ));
        }
    }
    if let Some(fps) = args.fps {
        if !fps.is_finite() || fps <= 0.0 || fps > 120.0 {
            return Err(Scene3dFailure::validation(
                "--fps must be in (0, 120]",
                "invalid_value",
            ));
        }
    }
    if shutter_of(args)?.is_some() && args.noise.is_some_and(|noise| noise > 0.0) {
        return Err(Scene3dFailure::validation(
            "--noise cannot be combined with --motion-blur, whose moments share the samples evenly",
            "invalid_value",
        ));
    }
    if args.crf > 51 {
        return Err(Scene3dFailure::validation(
            "--crf must be between 0 and 51",
            "invalid_value",
        ));
    }
    if args
        .env_intensity
        .is_some_and(|v| !v.is_finite() || v < 0.0)
    {
        return Err(Scene3dFailure::validation(
            "--env-intensity must be a finite value >= 0",
            "invalid_value",
        ));
    }
    if args.env_rotation.is_some_and(|v| !v.is_finite()) {
        return Err(Scene3dFailure::validation(
            "--env-rotation must be a finite number of degrees",
            "invalid_value",
        ));
    }
    if let Some(preset) = args.preset {
        if is_gpu_preset(preset) {
            if args.env_map.is_some() {
                return Err(Scene3dFailure::validation(
                    ENV_MAP_NEEDS_PATH_TRACER,
                    "invalid_value",
                ));
            }
            if args.noise.is_some()
                || args.depth.is_some()
                || args.multi_ggx
                || args.shadow_terminator > 0.0
                || args.caustics
            {
                return Err(Scene3dFailure::validation(
                    "--noise, --depth, --multi-ggx, --shadow-terminator and --caustics apply to CPU path-traced documents, hearts and quill; the GPU SDF presets have a fixed integrator",
                    "invalid_value",
                ));
            }
            if args.aperture != 1.0 {
                return Err(Scene3dFailure::validation(
                    "--aperture applies to CPU path-traced documents, hearts and quill; the GPU SDF presets have a fixed lens",
                    "invalid_value",
                ));
            }
            if args.denoise && !is_toy_preset(preset) {
                return Err(Scene3dFailure::validation(
                    "--denoise applies only to cluster/creature presets and toy documents",
                    "invalid_value",
                ));
            }
        } else if args.denoise && args.backend == Scene3dBackend::Cpu {
            return Err(Scene3dFailure::validation(
                "--denoise applies only to cluster/creature presets, toy/megacity documents, or --backend gpu-bvh",
                "invalid_value",
            ));
        }
    }
    Ok(())
}

/// Hard resource caps enforced on final resolved dimensions (after `--scale` and even rounding).
const MAX_RENDER_DIM: usize = 8192;
const MAX_RENDER_PIXELS: u64 = 33_554_432; // 32 Mi pixels (e.g. 8192x4096)
const MAX_ESTIMATED_BUFFER_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GiB
const RENDERER_VERSION: &str = env!("CARGO_PKG_VERSION");
/// The moments of an open shutter without `--motion-steps`.
const MOTION_STEPS: u32 = 8;

/// Checks final post-scale dimensions and estimated frame/guide buffer footprint before allocation.
fn validate_render_budget(width: usize, height: usize) -> Result<(), Scene3dFailure> {
    if width == 0 || height == 0 {
        return Err(Scene3dFailure::validation(
            format!("resolved dimensions must be positive, got {width}x{height}"),
            "invalid_value",
        ));
    }
    if width > MAX_RENDER_DIM || height > MAX_RENDER_DIM {
        return Err(Scene3dFailure::validation(
            format!(
                "resolved dimensions {width}x{height} exceed the maximum of {MAX_RENDER_DIM}px per side"
            ),
            "resource_limit",
        ));
    }
    let pixels = (width as u64).saturating_mul(height as u64);
    if pixels > MAX_RENDER_PIXELS {
        return Err(Scene3dFailure::validation(
            format!(
                "resolved frame has {pixels} pixels ({width}x{height}), exceeding the {MAX_RENDER_PIXELS} pixel budget"
            ),
            "resource_limit",
        ));
    }
    // Estimate accum (16B) + guide_a (16B) + guide_n (16B) + staging (16B) + RGB8 (3B) = 67 B/px.
    let est_bytes = pixels.saturating_mul(67);
    if est_bytes > MAX_ESTIMATED_BUFFER_BYTES {
        return Err(Scene3dFailure::validation(
            format!(
                "estimated render buffers ({} MiB) exceed the {} MiB budget",
                est_bytes / (1024 * 1024),
                MAX_ESTIMATED_BUFFER_BYTES / (1024 * 1024)
            ),
            "resource_limit",
        ));
    }
    Ok(())
}

/// Output mode inferred from `--out` and whether a timeline is active.
enum OutputTarget {
    VideoMp4 {
        video_path: PathBuf,
        frames_dir: PathBuf,
        /// Only true when this run created a fresh unique temp directory that it owns.
        owns_frames_dir: bool,
    },
    FrameSequence {
        frames_dir: PathBuf,
        pattern: Option<String>,
    },
}

fn is_video_ext(path: &Path) -> bool {
    path.extension().and_then(|s| s.to_str()).is_some_and(|e| {
        ["mp4", "m4v", "mov"]
            .iter()
            .any(|s| e.eq_ignore_ascii_case(s))
    })
}

/// The longest animation one command renders.
const MAX_DURATION_S: f64 = 600.0;

/// Whether `--out` names a frame sequence, as `frame_%04d.png` does.
fn is_frame_pattern(path: &Path) -> bool {
    let name = path.to_string_lossy();
    name.contains("%d") || name.contains("%0")
}

fn is_png_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png"))
}

fn resolve_output_target(
    args: &Scene3dRenderArgs,
    name: &str,
) -> Result<OutputTarget, Scene3dFailure> {
    let default_path = Path::new("out").join(format!("{name}.mp4"));
    let out = args.out.clone().unwrap_or(default_path);

    if is_video_ext(&out) {
        ensure_parent_dir(&out)?;
        let parent = out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let stem = out.file_stem().and_then(|s| s.to_str()).unwrap_or(name);

        let (frames_dir, owns_frames_dir) = if let Some(explicit) = &args.frames_dir {
            fs::create_dir_all(explicit)
                .map_err(|e| Scene3dFailure::io(format!("{}: {e}", explicit.display())))?;
            // Never delete a caller-provided directory.
            (explicit.clone(), false)
        } else if args.keep_frames || args.resume {
            let stable = parent.join(format!("{stem}_frames"));
            fs::create_dir_all(&stable)
                .map_err(|e| Scene3dFailure::io(format!("{}: {e}", stable.display())))?;
            (stable, false)
        } else {
            // Create a unique scratch directory owned exclusively by this run so any pre-existing
            // `<stem>_frames` directory containing user files is never touched or removed.
            let unique = create_owned_temp_dir(parent, stem)?;
            (unique, true)
        };
        return Ok(OutputTarget::VideoMp4 {
            video_path: out,
            frames_dir,
            owns_frames_dir,
        });
    }

    if is_frame_pattern(&out) {
        let parent = out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file = out
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| Scene3dFailure::validation("invalid frame pattern", "invalid_value"))?;
        fs::create_dir_all(parent)
            .map_err(|e| Scene3dFailure::io(format!("{}: {e}", parent.display())))?;
        return Ok(OutputTarget::FrameSequence {
            frames_dir: parent.to_path_buf(),
            pattern: Some(file.to_string()),
        });
    }

    if is_png_ext(&out) {
        return Err(Scene3dFailure::validation(
            format!(
                "{}: animated render cannot write one .png; use .mp4, a directory, or a pattern like frame_%04d.png",
                out.display()
            ),
            "invalid_value",
        ));
    }

    fs::create_dir_all(&out).map_err(|e| Scene3dFailure::io(format!("{}: {e}", out.display())))?;
    Ok(OutputTarget::FrameSequence {
        frames_dir: out,
        pattern: None,
    })
}

fn ensure_parent_dir(path: &Path) -> Result<(), Scene3dFailure> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir)
                .map_err(|e| Scene3dFailure::io(format!("{}: {e}", dir.display())))?;
        }
    }
    Ok(())
}

fn format_frame_name(index: u32, pattern: Option<&str>) -> String {
    if let Some(pat) = pattern {
        if let Some(pos) = pat.find('%') {
            let tail = &pat[pos + 1..];
            if let Some(dpos) = tail.find('d') {
                let width_s = &tail[..dpos];
                let width: usize = width_s.trim_start_matches('0').parse().unwrap_or(0);
                let formatted = if width > 0 {
                    format!("{index:0width$}")
                } else {
                    index.to_string()
                };
                return format!("{}{formatted}{}", &pat[..pos], &tail[dpos + 1..]);
            }
        }
    }
    format!("frame_{index:04}.png")
}

fn write_png_atomic(
    output: &Path,
    rgb: &[u8],
    width: usize,
    height: usize,
) -> Result<(), Scene3dFailure> {
    let image = image::RgbImage::from_raw(width as u32, height as u32, rgb.to_vec())
        .ok_or_else(|| Scene3dFailure::io("rendered buffer size does not match its dimensions"))?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let tmp = parent.join(format!(
        ".{}.tmp",
        output
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("frame.png")
    ));
    image
        .save_with_format(&tmp, image::ImageFormat::Png)
        .map_err(|e| Scene3dFailure::io(format!("{}: {e}", tmp.display())))?;
    fs::rename(&tmp, output).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        Scene3dFailure::io(format!("{}: {e}", output.display()))
    })
}

/// Atomically creates a new directory guaranteed not to have existed before this invocation.
fn create_owned_temp_dir(parent: &Path, stem: &str) -> Result<PathBuf, Scene3dFailure> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    for attempt in 0..32u64 {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{stem}_frames_{pid}_{nanos}_{seq}_{attempt}"));
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(Scene3dFailure::io(format!("{}: {e}", candidate.display())));
            }
        }
    }
    Err(Scene3dFailure::io(format!(
        "could not create a unique temporary frames directory under {}",
        parent.display()
    )))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn file_sha256_and_len(path: &Path) -> Option<(String, u64)> {
    let bytes = fs::read(path).ok()?;
    let len = bytes.len() as u64;
    Some((sha256_hex(&bytes), len))
}

fn write_png(output: &Path, rgb: &[u8], width: usize, height: usize) -> Result<(), Scene3dFailure> {
    write_png_atomic(output, rgb, width, height)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct FrameRecord {
    sha256: String,
    bytes: u64,
    width: usize,
    height: usize,
    backend: String,
    renderer_version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct ResumeManifest {
    version: u32,
    fingerprint: String,
    width: usize,
    height: usize,
    total_frames: u32,
    fps: f64,
    #[serde(default)]
    backend: String,
    #[serde(default)]
    renderer_version: String,
    completed_frames: Vec<u32>,
    #[serde(default)]
    frame_records: std::collections::BTreeMap<u32, FrameRecord>,
}

fn frame_matches_manifest(
    manifest: &ResumeManifest,
    frame: u32,
    frame_path: &Path,
    width: usize,
    height: usize,
    backend: &str,
) -> bool {
    if !manifest.completed_frames.contains(&frame) || !frame_path.exists() {
        return false;
    }
    let Some(record) = manifest.frame_records.get(&frame) else {
        return false;
    };
    if record.width != width
        || record.height != height
        || record.backend != backend
        || record.renderer_version != RENDERER_VERSION
    {
        return false;
    }
    let Some((digest, len)) = file_sha256_and_len(frame_path) else {
        return false;
    };
    if len != record.bytes || digest != record.sha256 {
        return false;
    }
    // Verify the PNG header dimensions match the expected frame dimensions.
    image::image_dimensions(frame_path)
        .is_ok_and(|(w, h)| w as usize == width && h as usize == height)
}

fn record_completed_frame(
    manifest: &mut ResumeManifest,
    frame: u32,
    frame_path: &Path,
    width: usize,
    height: usize,
    backend: &str,
) -> Result<(), Scene3dFailure> {
    let (sha256, bytes) = file_sha256_and_len(frame_path).ok_or_else(|| {
        Scene3dFailure::io(format!(
            "{}: could not hash written frame",
            frame_path.display()
        ))
    })?;
    if !manifest.completed_frames.contains(&frame) {
        manifest.completed_frames.push(frame);
    }
    manifest.frame_records.insert(
        frame,
        FrameRecord {
            sha256,
            bytes,
            width,
            height,
            backend: backend.to_string(),
            renderer_version: RENDERER_VERSION.to_string(),
        },
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn manifest_fingerprint(
    source_tag: &str,
    device: &str,
    width: usize,
    height: usize,
    spp: u32,
    seed: u32,
    exposure: f32,
    aperture: f32,
    denoise: bool,
    depth: Option<u32>,
    noise: Option<f32>,
    tonemap: ToneMap,
    multi_ggx: bool,
    shadow_terminator: f32,
    caustics: bool,
    shutter: Option<Shutter>,
    tl: &Timeline,
) -> String {
    let mut hasher = Sha256::new();
    let mut payload = json!({
        "renderer_version": RENDERER_VERSION,
        "source": source_tag,
        "device": device,
        "width": width,
        "height": height,
        "spp": spp,
        "seed": seed,
        "exposure": exposure,
        "aperture": aperture,
        "denoise": denoise,
        "depth": depth,
        "noise": noise,
        "tonemap": tonemap.name(),
        "multi_ggx": multi_ggx,
        "shadow_terminator": shadow_terminator,
        "duration": tl.duration,
        "fps": tl.fps,
        "loop": tl.loop_seamless,
        "shots": format!("{:?}", tl.shots),
    });
    // Added only when on, so that frames from before caustics still resume.
    if caustics {
        payload["caustics"] = json!(true);
    }
    // Added only with a shutter, so that frames from before motion blur still resume.
    if let Some(shutter) = shutter {
        payload["motion_blur"] = json!([shutter.open(), shutter.steps()]);
    }
    hasher.update(payload.to_string().as_bytes());
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn load_or_init_manifest(
    frames_dir: &Path,
    fingerprint: &str,
    backend: &str,
    width: usize,
    height: usize,
    total_frames: u32,
    fps: f64,
    resume: bool,
) -> Result<ResumeManifest, Scene3dFailure> {
    let path = frames_dir.join("manifest.json");
    if resume && path.exists() {
        let text = fs::read_to_string(&path)
            .map_err(|e| Scene3dFailure::io(format!("{}: {e}", path.display())))?;
        let manifest: ResumeManifest = serde_json::from_str(&text).map_err(|e| {
            Scene3dFailure::validation(
                format!("{}: invalid resume manifest: {e}", path.display()),
                "invalid_value",
            )
        })?;
        if manifest.fingerprint != fingerprint
            || manifest.width != width
            || manifest.height != height
            || manifest.total_frames != total_frames
            || manifest.backend != backend
            || manifest.renderer_version != RENDERER_VERSION
        {
            return Err(Scene3dFailure::validation(
                format!(
                    "{}: resume manifest does not match current document/render settings",
                    path.display()
                ),
                "resume_mismatch",
            ));
        }
        return Ok(manifest);
    }
    let manifest = ResumeManifest {
        version: 2,
        fingerprint: fingerprint.to_string(),
        width,
        height,
        total_frames,
        fps,
        backend: backend.to_string(),
        renderer_version: RENDERER_VERSION.to_string(),
        completed_frames: Vec::new(),
        frame_records: std::collections::BTreeMap::new(),
    };
    save_manifest(frames_dir, &manifest)?;
    Ok(manifest)
}

fn save_manifest(frames_dir: &Path, manifest: &ResumeManifest) -> Result<(), Scene3dFailure> {
    let path = frames_dir.join("manifest.json");
    let text = serde_json::to_string_pretty(manifest)
        .map_err(|e| Scene3dFailure::io(format!("manifest serialize error: {e}")))?;
    let tmp = frames_dir.join(".manifest.json.tmp");
    fs::write(&tmp, text).map_err(|e| Scene3dFailure::io(format!("{}: {e}", tmp.display())))?;
    fs::rename(&tmp, &path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        Scene3dFailure::io(format!("{}: {e}", path.display()))
    })
}

fn build_effective_timeline(
    doc_tl: Option<&Timeline>,
    args: &Scene3dRenderArgs,
) -> Option<Timeline> {
    let mut tl = if let Some(base) = doc_tl {
        let mut t = base.clone();
        if let Some(d) = args.duration {
            t.duration = d;
        }
        if let Some(fps) = args.fps {
            t.fps = fps;
        }
        if args.loop_seamless {
            t.loop_seamless = true;
        }
        t
    } else {
        let duration = args.duration?;
        Timeline {
            duration,
            fps: args.fps.unwrap_or(30.0),
            loop_seamless: true,
            shots: Vec::new(),
        }
    };

    if let Some(mv) = args.camera_move {
        let kind = camera_move_of(mv);
        let cam = Some(CameraMotion {
            kind,
            amount: kind.default_amount(),
        });
        if tl.shots.is_empty() {
            tl.shots.push(Shot {
                from: 0.0,
                to: tl.duration,
                camera: cam,
                actions: Vec::new(),
            });
        } else {
            for shot in &mut tl.shots {
                shot.camera = cam;
            }
        }
    } else if tl.shots.is_empty() {
        tl.shots.push(Shot {
            from: 0.0,
            to: tl.duration,
            camera: Some(CameraMotion {
                kind: CameraMove::Orbit,
                amount: 360.0,
            }),
            actions: Vec::new(),
        });
    }
    Some(tl)
}

fn encode_sequence_to_mp4(
    frames_dir: &Path,
    pattern: Option<&str>,
    video_path: &Path,
    width: usize,
    height: usize,
    total_frames: u32,
    fps: f64,
    crf: u32,
) -> Result<(), Scene3dFailure> {
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(Scene3dFailure::validation(
            format!("MP4 H.264 output requires even dimensions, got {width}x{height}"),
            "invalid_value",
        ));
    }
    let hw_accel = if cfg!(target_os = "macos") {
        HwAccel::VideoToolbox
    } else {
        HwAccel::Disabled
    };
    let mut writer = NativeMp4Writer::new(
        video_path,
        width as u32,
        height as u32,
        fps,
        crf,
        "fast",
        hw_accel,
    )
    .map_err(|e| Scene3dFailure::io(format!("MP4 encoder init failed: {e}")))?;

    for frame in 0..total_frames {
        let frame_path = frames_dir.join(format_frame_name(frame, pattern));
        let img = image::open(&frame_path)
            .map_err(|e| Scene3dFailure::io(format!("{}: {e}", frame_path.display())))?
            .to_rgb8();
        writer
            .write_rgb_frame(frame, img.as_raw())
            .map_err(|e| Scene3dFailure::io(format!("MP4 frame {frame} encode failed: {e}")))?;
    }
    writer
        .finish()
        .map_err(|e| Scene3dFailure::io(format!("MP4 finalize failed: {e}")))
}

/// Version 2 documents and presets have no preview renderer.
fn refuse_preview_renderer(args: &Scene3dRenderArgs) -> Result<(), Scene3dFailure> {
    if args.renderer == Some(Scene3dRenderer::Preview) {
        return Err(Scene3dFailure::validation(
            "--renderer preview draws version 1 scene documents; version 2 documents and presets \
             are path traced",
            "invalid_value",
        ));
    }
    Ok(())
}

fn run_render(args: &Scene3dRenderArgs, json_mode: bool) -> Result<(), Scene3dFailure> {
    validate_render_args(args)?;
    let model = args.preset.is_none() && args.document.as_deref().is_some_and(is_model_file);
    if args.clip.is_some() && !model {
        return Err(Scene3dFailure::validation(
            "--clip applies to a .glb or .gltf model",
            "invalid_value",
        ));
    }
    if let Some(preset) = args.preset {
        refuse_preview_renderer(args)?;
        if is_gpu_preset(preset) {
            return run_gpu_preset_render(args, preset, json_mode);
        }
        return run_cpu_preset_render(args, preset, json_mode);
    }
    let path = args.document.as_ref().ok_or_else(|| {
        Scene3dFailure::validation("provide a document or --preset", "invalid_value")
    })?;
    if is_model_file(path) {
        return run_model_render(args, path, json_mode);
    }
    let text = fs::read_to_string(path)
        .map_err(|e| Scene3dFailure::io(format!("cannot read {}: {e}", path.display())))?;
    if !scene_document::is_path_tracer_document(&text) {
        return match args.renderer {
            Some(Scene3dRenderer::Path) => run_scene_path_render(args, path, &text, json_mode),
            _ => run_still_render(args, path, &text, json_mode),
        };
    }
    refuse_preview_renderer(args)?;
    let (raw_text, parsed) = read_document(path)?;
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("scene")
        .to_string();
    match parsed {
        ParsedDocument::Cpu(doc) => {
            if args.denoise && args.backend == Scene3dBackend::Cpu {
                return Err(Scene3dFailure::validation(
                    "--denoise applies only to cluster/creature presets, toy/megacity documents, or --backend gpu-bvh",
                    "invalid_value",
                ));
            }
            let timeline = build_effective_timeline(doc.timeline(), args);
            let build_start = Instant::now();
            let resolved = doc.resolve();
            let build_elapsed = build_start.elapsed();
            run_cpu_render_inner(
                args,
                resolved.artwork,
                name,
                &raw_text,
                timeline,
                build_elapsed,
                WorldUp::Camera,
                None,
                json_mode,
            )
        }
        ParsedDocument::Gpu(ext) => {
            if args.env_map.is_some() {
                return Err(Scene3dFailure::validation(
                    ENV_MAP_NEEDS_PATH_TRACER,
                    "invalid_value",
                ));
            }
            if args.noise.is_some()
                || args.depth.is_some()
                || args.multi_ggx
                || args.shadow_terminator > 0.0
                || args.caustics
            {
                return Err(Scene3dFailure::validation(
                    "--noise, --depth, --multi-ggx, --shadow-terminator and --caustics apply to CPU path-traced documents, hearts and quill",
                    "invalid_value",
                ));
            }
            if args.aperture != 1.0 {
                return Err(Scene3dFailure::validation(
                    "--aperture applies to CPU path-traced documents, hearts and quill; set camera.aperture in the document instead",
                    "invalid_value",
                ));
            }
            if args.denoise
                && !matches!(ext.family, DocumentFamily::Toys | DocumentFamily::Megacity)
            {
                return Err(Scene3dFailure::validation(
                    "--denoise applies only to cluster/creature presets, toy documents, and megacity/diorama documents",
                    "invalid_value",
                ));
            }
            let timeline = build_effective_timeline(ext.timeline.as_ref(), args);
            run_gpu_doc_render(args, *ext, name, &raw_text, timeline, json_mode)
        }
    }
}

/// Path traces a version 1 scene document: a still, a frame sequence or a video.
fn run_scene_path_render(
    args: &Scene3dRenderArgs,
    path: &Path,
    text: &str,
    json_mode: bool,
) -> Result<(), Scene3dFailure> {
    if args.aperture != 1.0 {
        return Err(Scene3dFailure::validation(
            "--aperture has no effect on a version 1 scene document, whose camera has no lens",
            "invalid_value",
        ));
    }
    if args.denoise && args.backend == Scene3dBackend::Cpu {
        return Err(Scene3dFailure::validation(
            "--denoise needs --backend gpu-bvh or metal-rt",
            "invalid_value",
        ));
    }
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("scene");
    let build_start = Instant::now();
    let scene = scene_document::path_scene(text, scene_document::scene_folder(path))
        .map_err(scene_failure)?;
    let timeline = build_effective_timeline(None, args);
    run_cpu_render_inner(
        args,
        scene.artwork,
        name.to_string(),
        &scene.source_tag,
        timeline,
        build_start.elapsed(),
        WorldUp::Z,
        None,
        json_mode,
    )
}

/// The largest model file that is read.
const MAX_MODEL_BYTES: u64 = 512 * 1024 * 1024;

/// What a model is drawn at unless `--width`, `--height` or `--scale` say otherwise.
const MODEL_SIZE: (usize, usize) = (1280, 720);

/// Builds the scene of one animation frame, at `seconds` into it.
type Pose<'a> = dyn FnMut(f32) -> Result<Scene, Scene3dFailure> + 'a;

fn is_model_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("glb") || e.eq_ignore_ascii_case("gltf"))
}

/// Path traces a glTF model from its default view, with its materials and lights in the studio
/// environment. An animated model is posed at the start of its clip, or played into a video or
/// frames.
fn run_model_render(
    args: &Scene3dRenderArgs,
    path: &Path,
    json_mode: bool,
) -> Result<(), Scene3dFailure> {
    if args.renderer == Some(Scene3dRenderer::Preview) {
        return Err(Scene3dFailure::validation(
            "--renderer preview draws version 1 scene documents; a glTF model is path traced",
            "invalid_value",
        ));
    }
    if args.aperture != 1.0 {
        return Err(Scene3dFailure::validation(
            "--aperture has no effect on a glTF model, which is viewed without a lens",
            "invalid_value",
        ));
    }
    if args.denoise && args.backend == Scene3dBackend::Cpu {
        return Err(Scene3dFailure::validation(
            "--denoise needs --backend gpu-bvh or metal-rt",
            "invalid_value",
        ));
    }
    let build_start = Instant::now();
    let metadata = fs::metadata(path)
        .map_err(|e| Scene3dFailure::io(format!("cannot read {}: {e}", path.display())))?;
    if !metadata.is_file() || metadata.len() > MAX_MODEL_BYTES {
        return Err(Scene3dFailure::validation(
            format!("{}: a model is a file of at most 512 MiB", path.display()),
            "asset",
        ));
    }
    let bytes = fs::read(path)
        .map_err(|e| Scene3dFailure::io(format!("cannot read {}: {e}", path.display())))?;
    let asset = if bytes.starts_with(b"glTF") {
        load_glb(&bytes)
    } else {
        std::str::from_utf8(&bytes)
            .map_err(rust_motion_raytrace::GltfError::from)
            .and_then(load_gltf_json)
    }
    .map_err(|e| Scene3dFailure::validation(format!("{}: {e}", path.display()), "asset"))?;
    let count = asset.animations.len();
    let clip = match args.clip {
        Some(clip) if clip >= count => {
            return Err(Scene3dFailure::validation(
                format!("--clip {clip}: the model has {count} animation clips"),
                "invalid_value",
            ));
        }
        Some(clip) => Some(clip),
        None => (count > 0).then_some(0),
    };
    let posed = |seconds: f32| {
        asset
            .build_scene(clip, seconds)
            .map_err(|e| Scene3dFailure::validation(format!("{}: {e}", path.display()), "asset"))
    };
    let artwork = Artwork {
        scene: posed(0.0)?,
        camera: asset.framing_camera(clip),
        grade: Grade {
            exposure: 1.0,
            bloom: 0.0,
            vignette: 0.0,
            saturation: 1.0,
            tonemap: ToneMap::Neutral,
        },
        width: MODEL_SIZE.0,
        height: MODEL_SIZE.1,
        seed: 0,
    };

    // Writing a video or frames of an animated model plays one pass of its clip. The length
    // comes from the file, so it is held to what --duration accepts.
    let mut args = args.clone();
    let moving = args
        .out
        .as_deref()
        .is_some_and(|out| !is_png_ext(out) || is_frame_pattern(out));
    if let (Some(clip), None, true) = (clip, args.duration, moving) {
        let seconds = f64::from(asset.animations[clip].duration);
        if seconds > MAX_DURATION_S {
            return Err(Scene3dFailure::validation(
                format!(
                    "clip {clip} lasts {seconds} s, more than a render may; choose up to \
                     {MAX_DURATION_S} s with --duration"
                ),
                "invalid_value",
            ));
        }
        args.duration = (seconds > 0.0).then_some(seconds);
    }
    let mut timeline = build_effective_timeline(None, &args);
    // The clip is the motion; the camera only moves when asked to.
    if let (Some(timeline), Some(_), None) = (&mut timeline, clip, args.camera_move) {
        for shot in &mut timeline.shots {
            shot.camera = None;
        }
    }
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    let source_tag = format!("gltf:{}:clip={clip:?}", sha256_hex(&bytes));
    let mut pose = posed;
    run_cpu_render_inner(
        &args,
        artwork,
        name,
        &source_tag,
        timeline,
        build_start.elapsed(),
        WorldUp::Z,
        clip.map(|i| (&mut pose as &mut Pose<'_>, asset.animations[i].duration)),
        json_mode,
    )
}

fn scene_failure(failure: scene_document::DrawError) -> Scene3dFailure {
    Scene3dFailure {
        exit_code: EXIT_VALIDATION_ERROR,
        message: failure.message,
        code: failure.code,
    }
}

/// Draws a version 1 scene document to one PNG with the CPU rasterizer.
fn run_still_render(
    args: &Scene3dRenderArgs,
    path: &Path,
    text: &str,
    json_mode: bool,
) -> Result<(), Scene3dFailure> {
    // Every other option belongs to the path tracer, so none may differ from its default.
    let mut plain = Scene3dRenderArgs::plain(args.document.clone(), args.out.clone());
    plain.renderer = args.renderer;
    if *args != plain {
        return Err(Scene3dFailure::validation(
            "the preview of a version 1 scene document takes only --out; the other render \
             options need --renderer path",
            "invalid_value",
        ));
    }
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("scene");
    let out = args
        .out
        .clone()
        .unwrap_or_else(|| Path::new("out").join(format!("{name}.png")));
    let is_png = out
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png"));
    if !is_png {
        return Err(Scene3dFailure::validation(
            format!(
                "a version 1 scene document renders one PNG, but {} does not end in .png",
                out.display()
            ),
            "invalid_value",
        ));
    }
    let picture = scene_document::draw(text, scene_document::scene_folder(path), None)
        .map_err(scene_failure)?;
    // Drawn before anything is written, so a refused scene leaves an existing file as it was.
    ensure_parent_dir(&out)?;
    fs::write(&out, &picture.png)
        .map_err(|e| Scene3dFailure::io(format!("cannot write {}: {e}", out.display())))?;
    if json_mode {
        println!(
            "{}",
            json!({
                "ok": true,
                "output": out,
                "width": picture.width,
                "height": picture.height,
            })
        );
    } else {
        println!(
            "Wrote {} ({}x{})",
            out.display(),
            picture.width,
            picture.height
        );
    }
    Ok(())
}

fn backend_label(backend: Scene3dBackend) -> &'static str {
    match backend {
        Scene3dBackend::Cpu => "cpu",
        Scene3dBackend::GpuBvh => "gpu-bvh",
        Scene3dBackend::MetalRt => "metal-rt",
        Scene3dBackend::Optix => "optix",
    }
}

enum AnimBackendSession {
    Cpu(Tracer),
    #[cfg(feature = "gpu")]
    GpuBvh {
        session: Box<GpuBvhSession>,
        /// The flattened scene, and the instance transforms it was made from.
        flattened: Option<(Vec<Affine>, Box<rust_motion_raytrace::gpu::FlattenedScene>)>,
    },
    #[cfg(all(target_os = "macos", feature = "metal"))]
    MetalRt {
        session: rust_motion_raytrace::gpu::MetalRtSession,
    },
}

fn instance_transforms(scene: &Scene) -> Vec<Affine> {
    (0..scene.instance_count())
        .filter_map(|i| scene.instance_transform(i))
        .collect()
}

impl AnimBackendSession {
    fn new(backend: Scene3dBackend) -> Result<Self, Scene3dFailure> {
        match backend {
            Scene3dBackend::Cpu => Ok(Self::Cpu(
                Tracer::new(TraceBackend::Cpu).map_err(Scene3dFailure::render)?,
            )),
            #[cfg(feature = "gpu")]
            Scene3dBackend::GpuBvh => Ok(Self::GpuBvh {
                session: Box::new(GpuBvhSession::new(AccelBackend::GpuBvh).map_err(gpu_failure)?),
                flattened: None,
            }),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Scene3dBackend::MetalRt => {
                let session =
                    rust_motion_raytrace::gpu::MetalRtSession::new().map_err(gpu_failure)?;
                Ok(Self::MetalRt { session })
            }
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            Scene3dBackend::MetalRt => Err(Scene3dFailure {
                exit_code: EXIT_GENERAL_ERROR,
                message: "backend `metal-rt` requires macOS and --features metal".to_string(),
                code: Some("metal_rt_unavailable"),
            }),
            #[cfg(feature = "gpu")]
            Scene3dBackend::Optix => {
                let _ = GpuBvhSession::new(AccelBackend::Optix).map_err(gpu_failure)?;
                unreachable!()
            }
            #[cfg(not(feature = "gpu"))]
            Scene3dBackend::GpuBvh | Scene3dBackend::Optix => Err(Scene3dFailure {
                exit_code: EXIT_GENERAL_ERROR,
                message: format!(
                    "backend `{backend:?}` needs a GPU build: rebuild with --features gpu"
                ),
                code: Some("gpu_unavailable"),
            }),
        }
    }

    /// Forgets what was built for a scene that has been replaced by another one.
    fn scene_replaced(&mut self) {
        #[cfg(feature = "gpu")]
        if let Self::GpuBvh { flattened, .. } = self {
            *flattened = None;
        }
    }

    fn adapter(&self) -> Option<&str> {
        match self {
            Self::Cpu(_) => None,
            #[cfg(feature = "gpu")]
            Self::GpuBvh { session, .. } => Some(&session.adapter),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::MetalRt { session } => Some(&session.adapter),
        }
    }

    /// Path traces the scene as it stands. `guides` keeps what the denoiser needs.
    fn trace(
        &mut self,
        artwork: &Artwork,
        settings: &Settings,
        guides: bool,
    ) -> Result<Film, Scene3dFailure> {
        match self {
            Self::Cpu(tracer) => tracer
                .trace(artwork, settings, guides)
                .map_err(Scene3dFailure::render),
            #[cfg(feature = "gpu")]
            Self::GpuBvh { session, flattened } => {
                let transforms = instance_transforms(&artwork.scene);
                if !matches!(flattened, Some((built_for, _)) if *built_for == transforms) {
                    let scene = rust_motion_raytrace::gpu::flatten_scene(&artwork.scene);
                    *flattened = Some((transforms, Box::new(scene)));
                }
                let (_, scene) = flattened.as_ref().expect("flattened above");
                session
                    .try_trace_flattened(&artwork.scene, scene, &artwork.camera, settings, guides)
                    .map_err(gpu_render_failure)
            }
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::MetalRt { session } => session
                .try_trace_cached(&artwork.scene, &artwork.camera, settings, guides)
                .map_err(|msg| Scene3dFailure {
                    exit_code: EXIT_GENERAL_ERROR,
                    message: msg.to_string(),
                    code: Some("material_graph_unsupported"),
                }),
        }
    }
}

#[cfg(feature = "gpu")]
fn render_scene_gpu_bvh(
    artwork: &Artwork,
    tier: Tier,
    seed: Option<u32>,
    overrides: SampleOverrides,
    backend: Scene3dBackend,
    denoise: bool,
) -> Result<rust_motion_raytrace::Rendered, Scene3dFailure> {
    let (settings, grade) = resolve_overrides(artwork, tier, seed, overrides);
    let out = match backend {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        Scene3dBackend::MetalRt => {
            let session = rust_motion_raytrace::gpu::MetalRtSession::new().map_err(gpu_failure)?;
            session
                .try_render_scene(&artwork.scene, &artwork.camera, &settings, &grade, denoise)
                .map_err(|msg| Scene3dFailure {
                    exit_code: EXIT_GENERAL_ERROR,
                    message: msg.to_string(),
                    code: Some("material_graph_unsupported"),
                })?
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        Scene3dBackend::MetalRt => {
            return Err(Scene3dFailure {
                exit_code: EXIT_GENERAL_ERROR,
                message: "backend `metal-rt` requires macOS and --features metal".to_string(),
                code: Some("metal_rt_unavailable"),
            });
        }
        Scene3dBackend::GpuBvh => {
            let session = GpuBvhSession::new(AccelBackend::GpuBvh).map_err(gpu_failure)?;
            session
                .try_render_scene(&artwork.scene, &artwork.camera, &settings, &grade, denoise)
                .map_err(gpu_render_failure)?
        }
        Scene3dBackend::Optix => {
            let session = GpuBvhSession::new(AccelBackend::Optix).map_err(gpu_failure)?;
            session
                .try_render_scene(&artwork.scene, &artwork.camera, &settings, &grade, denoise)
                .map_err(gpu_render_failure)?
        }
        Scene3dBackend::Cpu => unreachable!(),
    };
    Ok(rust_motion_raytrace::Rendered {
        rgb: out.rgb,
        width: out.width,
        height: out.height,
        max_spp: out.max_spp,
        mean_spp: out.mean_spp,
        depth: settings.depth,
    })
}

#[cfg(not(feature = "gpu"))]
fn render_scene_gpu_bvh(
    _artwork: &Artwork,
    _tier: Tier,
    _seed: Option<u32>,
    _overrides: SampleOverrides,
    backend: Scene3dBackend,
    _denoise: bool,
) -> Result<rust_motion_raytrace::Rendered, Scene3dFailure> {
    Err(Scene3dFailure {
        exit_code: EXIT_GENERAL_ERROR,
        message: format!("backend `{backend:?}` needs a GPU build: rebuild with --features gpu"),
        code: Some("gpu_unavailable"),
    })
}

const ENV_MAP_NEEDS_PATH_TRACER: &str =
    "--env-map applies to CPU path-traced documents, hearts and quill";

/// Puts the `--env-map` image around the scene, and returns what identifies it.
fn apply_env_map(
    artwork: &mut Artwork,
    path: &Path,
    args: &Scene3dRenderArgs,
) -> Result<String, Scene3dFailure> {
    let bytes = fs::read(path)
        .map_err(|e| Scene3dFailure::io(format!("cannot read {}: {e}", path.display())))?;
    let mut map = EnvMap::load(path)
        .map_err(|e| Scene3dFailure::validation(e.to_string(), "invalid_value"))?;
    let degrees = args.env_rotation.unwrap_or(0.0);
    map.intensity = args.env_intensity.unwrap_or(1.0);
    map.rotation = degrees.to_radians();
    let tag = format!("env-map:{}:{}:{degrees}", sha256_hex(&bytes), map.intensity);
    artwork.scene.env.map = Some(Arc::new(map));
    Ok(tag)
}

fn run_cpu_preset_render(
    args: &Scene3dRenderArgs,
    preset: Scene3dPreset,
    json_mode: bool,
) -> Result<(), Scene3dFailure> {
    let build_start = Instant::now();
    let (artwork, name) = match preset {
        Scene3dPreset::Hearts => (art::hearts(), "hearts"),
        Scene3dPreset::Quill => (art::quill(), "quill"),
        _ => unreachable!("GPU presets dispatched above"),
    };
    let build_elapsed = build_start.elapsed();
    let timeline = build_effective_timeline(None, args);
    run_cpu_render_inner(
        args,
        artwork,
        name.to_string(),
        &format!("preset:{name}"),
        timeline,
        build_elapsed,
        WorldUp::Camera,
        None,
        json_mode,
    )
}

/// The time to pose a model at for a moment of a frame. A shutter that opened at `frame_s`
/// closes where the clip starts over or the animation ends, as it does at a cut.
fn clip_moment(frame_s: f64, moment_s: f64, clip_s: f32, end_s: f64) -> f32 {
    // How short of the end the shutter closes, which an f32 of ten minutes still tells apart.
    const MARGIN_S: f64 = 1e-3;
    // What is left of the pass that the frame is in, worked out as the clip's sampler does.
    let left = if clip_s > 1e-6 {
        f64::from(clip_s - (frame_s as f32).rem_euclid(clip_s))
    } else {
        f64::INFINITY
    };
    let open = (left.min(end_s - frame_s) - MARGIN_S).min(moment_s - frame_s);
    (frame_s + open.max(0.0)) as f32
}

/// Which way is up in the world of an artwork, for camera moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorldUp {
    /// Camera moves apply to the camera as it is (version 2 documents and presets).
    Camera,
    /// +Z, the world of a version 1 scene document.
    Z,
}

fn run_cpu_render_inner(
    args: &Scene3dRenderArgs,
    mut artwork: Artwork,
    name: String,
    source_tag: &str,
    timeline: Option<Timeline>,
    build_elapsed: std::time::Duration,
    world_up: WorldUp,
    mut pose: Option<(&mut Pose<'_>, f32)>,
    json_mode: bool,
) -> Result<(), Scene3dFailure> {
    let started = Instant::now();
    artwork.grade.exposure *= args.exposure;
    artwork.camera.aperture *= args.aperture;
    // The map is part of what a resumed animation must match, so it joins the source tag.
    let source_tag = match &args.env_map {
        Some(path) => format!("{source_tag}\n{}", apply_env_map(&mut artwork, path, args)?),
        None => source_tag.to_string(),
    };
    let source_tag = source_tag.as_str();

    let tier = tier_of(args.tier);
    let overrides = SampleOverrides {
        spp: args.spp,
        noise: args.noise,
        depth: args.depth,
        scale: args.scale,
        width: args.width,
        height: args.height,
        tonemap: args.tonemap.map(tonemap_of),
        exposure: None,
        multi_ggx: args.multi_ggx.then_some(true),
        shadow_terminator: (args.shadow_terminator > 0.0).then_some(args.shadow_terminator),
        caustics: args.caustics.then_some(true),
    };

    let (resolved_w, resolved_h, _) = resolved_dimensions(
        artwork.width,
        artwork.height,
        tier,
        overrides,
        args.seed.unwrap_or(artwork.seed),
    );
    validate_render_budget(resolved_w, resolved_h)?;

    let Some(tl) = timeline else {
        refuse_motion_blur(args)?;
        let output = args
            .out
            .clone()
            .unwrap_or_else(|| Path::new("out").join(format!("{name}.png")));
        if !is_png_ext(&output) {
            return Err(Scene3dFailure::validation(
                format!("{}: output must end with .png", output.display()),
                "invalid_value",
            ));
        }
        ensure_parent_dir(&output)?;

        let render_start = Instant::now();
        let (rendered, device_label) = match args.backend {
            Scene3dBackend::Cpu => (render_artwork(&artwork, tier, args.seed, overrides), "cpu"),
            other => (
                render_scene_gpu_bvh(&artwork, tier, args.seed, overrides, other, args.denoise)?,
                backend_label(other),
            ),
        };
        let render_elapsed = render_start.elapsed();

        let write_start = Instant::now();
        write_png(&output, &rendered.rgb, rendered.width, rendered.height)?;
        let write_elapsed = write_start.elapsed();
        let total = started.elapsed();

        if json_mode {
            println!(
                "{}",
                json!({
                    "ok": true,
                    "name": name,
                    "device": device_label,
                    "output": output.display().to_string(),
                    "width": rendered.width,
                    "height": rendered.height,
                    "tier": tier_name(args.tier),
                    "max_spp": rendered.max_spp,
                    "mean_spp": rendered.mean_spp,
                    "depth": rendered.depth,
                    "seed": args.seed.unwrap_or(artwork.seed),
                    "instances": artwork.scene.instance_count(),
                    "unique_triangles": artwork.scene.unique_triangles(),
                    "build_s": build_elapsed.as_secs_f64(),
                    "render_s": render_elapsed.as_secs_f64(),
                    "write_s": write_elapsed.as_secs_f64(),
                    "total_s": total.as_secs_f64(),
                })
            );
        } else {
            println!(
                "{name} {}x{} device={device_label} tier={} max_spp={} mean_spp={:.1} depth={} instances={} triangles={} \
                 build={:.2}s render={:.2}s write={:.2}s total={:.2}s -> {}",
                rendered.width,
                rendered.height,
                tier_name(args.tier),
                rendered.max_spp,
                rendered.mean_spp,
                rendered.depth,
                artwork.scene.instance_count(),
                artwork.scene.unique_triangles(),
                build_elapsed.as_secs_f64(),
                render_elapsed.as_secs_f64(),
                write_elapsed.as_secs_f64(),
                total.as_secs_f64(),
                output.display(),
            );
        }
        return Ok(());
    };

    // Animated CPU render path.
    let target = resolve_output_target(args, &name)?;
    let (mut base_settings_w, mut base_settings_h, base_spp) = resolved_dimensions(
        artwork.width,
        artwork.height,
        tier,
        overrides,
        args.seed.unwrap_or(artwork.seed),
    );
    let seed = args.seed.unwrap_or(artwork.seed);
    let total_frames = tl.frame_count();
    let (frames_dir, pattern, video_opt, owns_frames_dir) = match &target {
        OutputTarget::VideoMp4 {
            video_path,
            frames_dir,
            owns_frames_dir,
        } => (
            frames_dir.as_path(),
            None,
            Some(video_path.as_path()),
            *owns_frames_dir,
        ),
        OutputTarget::FrameSequence {
            frames_dir,
            pattern,
        } => (frames_dir.as_path(), pattern.as_deref(), None, false),
    };
    if video_opt.is_some() {
        if args.width.is_none() {
            base_settings_w = round_even(base_settings_w);
        }
        if args.height.is_none() {
            base_settings_h = round_even(base_settings_h);
        }
        if !base_settings_w.is_multiple_of(2) || !base_settings_h.is_multiple_of(2) {
            return Err(Scene3dFailure::validation(
                format!("MP4 H.264 output requires even dimensions, got {base_settings_w}x{base_settings_h}"),
                "invalid_value",
            ));
        }
    }
    validate_render_budget(base_settings_w, base_settings_h)?;
    rust_motion_raytrace::validate_cpu_timeline(&tl)
        .map_err(|msg| Scene3dFailure::validation(msg, "invalid_value"))?;
    let overrides = SampleOverrides {
        width: Some(base_settings_w),
        height: Some(base_settings_h),
        ..overrides
    };

    let device_label = backend_label(args.backend);
    let use_denoise = args.backend != Scene3dBackend::Cpu && args.denoise;
    let shutter = shutter_of(args)?;
    let fp = manifest_fingerprint(
        source_tag,
        device_label,
        base_settings_w,
        base_settings_h,
        base_spp,
        seed,
        args.exposure,
        args.aperture,
        use_denoise,
        overrides.depth,
        overrides.noise,
        args.tonemap.map_or(artwork.grade.tonemap, tonemap_of),
        args.multi_ggx,
        args.shadow_terminator,
        args.caustics,
        shutter,
        &tl,
    );
    let mut manifest = load_or_init_manifest(
        frames_dir,
        &fp,
        device_label,
        base_settings_w,
        base_settings_h,
        total_frames,
        tl.fps,
        args.resume,
    )?;

    let node_names_owned: Vec<String> = artwork
        .scene
        .instance_names()
        .into_iter()
        .map(String::from)
        .collect();
    let node_names: Vec<&str> = node_names_owned.iter().map(String::as_str).collect();
    rust_motion_raytrace::validate_timeline_targets(&tl, &node_names)
        .map_err(|e| Scene3dFailure::validation(e.to_string(), "unknown_target"))?;
    let mut base_transforms = instance_transforms(&artwork.scene);

    // Start the backend ONCE per animation.
    let mut anim_session = AnimBackendSession::new(args.backend)?;
    let (settings, grade) = resolve_overrides(&artwork, tier, Some(seed), overrides);

    let base_cam = match world_up {
        WorldUp::Camera => artwork.camera,
        WorldUp::Z => rust_motion_raytrace::scene_document::to_timeline_camera(artwork.camera),
    };
    let mut rendered_count = 0u32;
    let mut skipped_count = 0u32;
    let mut mean_spp_sum = 0.0;
    let render_start = Instant::now();
    for frame in 0..total_frames {
        let frame_path = frames_dir.join(format_frame_name(frame, pattern));
        if args.resume
            && frame_matches_manifest(
                &manifest,
                frame,
                &frame_path,
                base_settings_w,
                base_settings_h,
                device_label,
            )
        {
            skipped_count += 1;
            continue;
        }
        // Traces the scene as it is `position` frames from the start of the animation.
        let mut trace_at = |position: f64, settings: &Settings| {
            if let Some((pose, clip_s)) = pose.as_mut() {
                let frame_s = f64::from(frame) / tl.fps;
                let mut scene = pose(clip_moment(
                    frame_s,
                    position / tl.fps,
                    *clip_s,
                    tl.duration,
                ))?;
                // The environment may have been replaced by --env-map.
                std::mem::swap(&mut scene.env, &mut artwork.scene.env);
                artwork.scene = scene;
                base_transforms = instance_transforms(&artwork.scene);
                anim_session.scene_replaced();
            }
            let evaluated =
                rust_motion_raytrace::compile_timeline_at(&tl, position, base_cam, &node_names)
                    .map_err(|e| Scene3dFailure::validation(e.to_string(), "unknown_target"))?;
            let camera = evaluated.camera.into();
            artwork.camera = match world_up {
                WorldUp::Camera => camera,
                WorldUp::Z => rust_motion_raytrace::scene_document::from_timeline_camera(camera),
            };
            rust_motion_raytrace::apply_evaluated_nodes(
                &mut artwork.scene,
                &base_transforms,
                &evaluated,
            );
            anim_session.trace(&artwork, settings, use_denoise)
        };
        let film = match shutter {
            Some(shutter) => shutter.expose(&settings, |offset, moment| {
                let position = tl.before_next_cut(frame, f64::from(frame) + offset);
                trace_at(position, moment)
            }),
            None => trace_at(f64::from(frame), &settings),
        }?;
        write_png_atomic(
            &frame_path,
            &film.develop(&grade, use_denoise),
            film.width(),
            film.height(),
        )?;
        record_completed_frame(
            &mut manifest,
            frame,
            &frame_path,
            film.width(),
            film.height(),
            device_label,
        )?;
        save_manifest(frames_dir, &manifest)?;
        mean_spp_sum += film.mean_spp();
        rendered_count += 1;
    }
    let render_elapsed = render_start.elapsed();
    let mut encode_s = 0.0;
    let out_display = if let Some(vp) = video_opt {
        let enc_start = Instant::now();
        encode_sequence_to_mp4(
            frames_dir,
            pattern,
            vp,
            base_settings_w,
            base_settings_h,
            total_frames,
            tl.fps,
            args.crf,
        )?;
        encode_s = enc_start.elapsed().as_secs_f64();
        if owns_frames_dir {
            let _ = fs::remove_dir_all(frames_dir);
        }
        vp.display().to_string()
    } else {
        frames_dir.display().to_string()
    };
    let adapter = anim_session.adapter();
    emit_anim_summary(
        json_mode,
        &name,
        device_label,
        adapter,
        &out_display,
        base_settings_w,
        base_settings_h,
        total_frames,
        rendered_count,
        skipped_count,
        tl.fps,
        tl.duration,
        tl.loop_seamless,
        // The moments of a shutter round the samples up.
        shutter.map_or(base_spp, |shutter| {
            shutter
                .moments(&settings)
                .map(|(_, moment)| moment.spp)
                .sum()
        }),
        (rendered_count > 0).then(|| mean_spp_sum / f64::from(rendered_count)),
        seed,
        use_denoise,
        render_elapsed.as_secs_f64(),
        encode_s,
        started.elapsed().as_secs_f64(),
    );
    Ok(())
}

fn resolved_dimensions(
    base_w: usize,
    base_h: usize,
    tier: Tier,
    overrides: SampleOverrides,
    seed: u32,
) -> (usize, usize, u32) {
    let mut settings = tier.settings(base_w, base_h, seed);
    if let Some(scale) = overrides.scale {
        let scale = scale.max(0.01);
        settings.width = ((base_w as f32 * scale).round() as usize).max(1);
        settings.height = ((base_h as f32 * scale).round() as usize).max(1);
    }
    if let Some(w) = overrides.width {
        settings.width = w.max(1);
    }
    if let Some(h) = overrides.height {
        settings.height = h.max(1);
    }
    if let Some(spp) = overrides.spp {
        settings.spp = spp.max(1);
    }
    (settings.width, settings.height, settings.spp)
}

#[allow(clippy::too_many_arguments)]
fn emit_anim_summary(
    json_mode: bool,
    name: &str,
    device: &str,
    adapter: Option<&str>,
    output: &str,
    width: usize,
    height: usize,
    total_frames: u32,
    rendered_frames: u32,
    skipped_frames: u32,
    fps: f64,
    duration: f64,
    loop_seamless: bool,
    max_spp: u32,
    mean_spp: Option<f64>,
    seed: u32,
    denoised: bool,
    render_s: f64,
    encode_s: f64,
    total_s: f64,
) {
    if json_mode {
        let mut obj = json!({
            "ok": true,
            "name": name,
            "device": device,
            "output": output,
            "width": width,
            "height": height,
            "frames": total_frames,
            "rendered_frames": rendered_frames,
            "skipped_frames": skipped_frames,
            "fps": fps,
            "duration_s": duration,
            "loop": loop_seamless,
            "max_spp": max_spp,
            "mean_spp": mean_spp,
            "seed": seed,
            "denoised": denoised,
            "render_s": render_s,
            "encode_s": encode_s,
            "total_s": total_s,
        });
        if let Some(ad) = adapter {
            obj["adapter"] = json!(ad);
        }
        println!("{obj}");
    } else {
        let mean_spp = mean_spp.map_or_else(String::new, |mean| format!(" mean_spp={mean:.1}"));
        println!(
            "{name} {width}x{height} frames={total_frames} (rendered={rendered_frames} skipped={skipped_frames}) \
             fps={fps:.1} duration={duration:.2}s loop={loop_seamless} max_spp={max_spp}{mean_spp} device={device} \
             render={render_s:.2}s encode={encode_s:.2}s total={total_s:.2}s -> {output}"
        );
    }
}

#[cfg(feature = "gpu")]
fn gpu_preset_of(preset: Scene3dPreset) -> GpuPreset {
    match preset {
        Scene3dPreset::Jelly => GpuPreset::Jelly,
        Scene3dPreset::Glass => GpuPreset::Glass,
        Scene3dPreset::Cluster => GpuPreset::Cluster,
        Scene3dPreset::Creature => GpuPreset::Creature,
        _ => unreachable!("only GPU presets reach this mapping"),
    }
}

#[cfg(feature = "gpu")]
fn gpu_failure(error: GpuError) -> Scene3dFailure {
    match error {
        GpuError::NoAdapter => Scene3dFailure {
            exit_code: EXIT_GENERAL_ERROR,
            message: error.to_string(),
            code: Some("gpu_unavailable"),
        },
        GpuError::Device(_) => Scene3dFailure {
            exit_code: EXIT_GENERAL_ERROR,
            message: error.to_string(),
            code: Some("gpu_error"),
        },
        GpuError::Unsupported(_) => Scene3dFailure::validation(error.to_string(), "invalid_value"),
    }
}

/// A scene that `gpu-bvh` cannot draw keeps the code it had; other failures are GPU failures.
#[cfg(feature = "gpu")]
fn gpu_render_failure(error: GpuError) -> Scene3dFailure {
    match error {
        GpuError::Unsupported(message) => Scene3dFailure {
            exit_code: EXIT_GENERAL_ERROR,
            message: message.to_string(),
            code: Some("material_graph_unsupported"),
        },
        other => gpu_failure(other),
    }
}

#[cfg(feature = "gpu")]
fn run_gpu_preset_render(
    args: &Scene3dRenderArgs,
    preset: Scene3dPreset,
    json_mode: bool,
) -> Result<(), Scene3dFailure> {
    let name = preset_name(preset);
    let default_seed = match preset {
        Scene3dPreset::Jelly | Scene3dPreset::Glass => 7,
        _ => 1,
    };
    let seed = args.seed.unwrap_or(default_seed);
    let denoise = is_toy_preset(preset) && (args.denoise || args.tier == Scene3dTier::Preview);
    let timeline = build_effective_timeline(None, args);
    run_gpu_common(
        args,
        name,
        &format!("preset:{name}"),
        1080,
        1350,
        seed,
        denoise,
        timeline,
        GpuRenderKind::Preset(gpu_preset_of(preset)),
        json_mode,
    )
}

#[cfg(feature = "gpu")]
fn run_gpu_doc_render(
    args: &Scene3dRenderArgs,
    doc: ExtDocument,
    name: String,
    raw_text: &str,
    timeline: Option<Timeline>,
    json_mode: bool,
) -> Result<(), Scene3dFailure> {
    let seed = args.seed.unwrap_or(doc.seed);
    let denoise = (doc.family == DocumentFamily::Toys
        && (args.denoise || args.tier == Scene3dTier::Preview))
        || (doc.family == DocumentFamily::Megacity && args.denoise);
    let (w, h) = (doc.viewport.width, doc.viewport.height);
    run_gpu_common(
        args,
        &name,
        raw_text,
        w,
        h,
        seed,
        denoise,
        timeline,
        GpuRenderKind::Doc(Box::new(doc)),
        json_mode,
    )
}

#[cfg(feature = "gpu")]
enum GpuRenderKind {
    Preset(GpuPreset),
    Doc(Box<ExtDocument>),
}

#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn run_gpu_common(
    args: &Scene3dRenderArgs,
    name: &str,
    source_tag: &str,
    base_w: usize,
    base_h: usize,
    seed: u32,
    denoise: bool,
    timeline: Option<Timeline>,
    kind: GpuRenderKind,
    json_mode: bool,
) -> Result<(), Scene3dFailure> {
    refuse_motion_blur(args)?;
    let started = Instant::now();
    let tier = tier_of(args.tier);
    let overrides = SampleOverrides {
        spp: args.spp,
        noise: None,
        depth: None,
        scale: args.scale,
        width: args.width,
        height: args.height,
        tonemap: Some(tonemap_or_neutral(args.tonemap)),
        exposure: None,
        multi_ggx: None,
        shadow_terminator: None,
        caustics: None,
    };
    let (mut width, mut height, spp) = resolved_dimensions(base_w, base_h, tier, overrides, seed);
    let is_mp4 = timeline.is_some() && args.out.as_deref().map(is_video_ext).unwrap_or(true);
    if is_mp4 {
        if args.width.is_none() {
            width = round_even(width);
        }
        if args.height.is_none() {
            height = round_even(height);
        }
    }
    validate_render_budget(width, height)?;
    let options = GpuRenderOptions {
        width,
        height,
        spp,
        seed,
        exposure: args.exposure,
        denoise,
        tonemap: tonemap_or_neutral(args.tonemap),
    };
    let session = match &kind {
        GpuRenderKind::Preset(p) => GpuSession::for_preset(*p),
        GpuRenderKind::Doc(d) => GpuSession::for_document(d),
    }
    .map_err(gpu_failure)?;

    let Some(tl) = timeline else {
        let output = args
            .out
            .clone()
            .unwrap_or_else(|| Path::new("out").join(format!("{name}.png")));
        if !is_png_ext(&output) {
            return Err(Scene3dFailure::validation(
                format!("{}: output must end with .png", output.display()),
                "invalid_value",
            ));
        }
        ensure_parent_dir(&output)?;
        let state = FrameState::default();
        let render_start = Instant::now();
        let rendered = match &kind {
            GpuRenderKind::Preset(p) => gpu::render_preset_frame(&session, *p, &options, &state),
            GpuRenderKind::Doc(d) => gpu::render_document_frame(&session, d, &options, &state),
        }
        .map_err(gpu_failure)?;
        let render_elapsed = render_start.elapsed();
        let write_start = Instant::now();
        write_png(&output, &rendered.rgb, rendered.width, rendered.height)?;
        let write_elapsed = write_start.elapsed();
        let total = started.elapsed();

        if json_mode {
            println!(
                "{}",
                json!({
                    "ok": true,
                    "name": name,
                    "device": "gpu",
                    "adapter": rendered.adapter,
                    "output": output.display().to_string(),
                    "width": rendered.width,
                    "height": rendered.height,
                    "tier": tier_name(args.tier),
                    "max_spp": rendered.max_spp,
                    "mean_spp": rendered.max_spp as f64,
                    "seed": seed,
                    "denoised": rendered.denoised,
                    "render_s": render_elapsed.as_secs_f64(),
                    "write_s": write_elapsed.as_secs_f64(),
                    "total_s": total.as_secs_f64(),
                })
            );
        } else {
            println!(
                "{name} {}x{} tier={} max_spp={} mean_spp={:.1} seed={} denoised={} adapter=\"{}\" \
                 render={:.2}s write={:.2}s total={:.2}s -> {}",
                rendered.width,
                rendered.height,
                tier_name(args.tier),
                rendered.max_spp,
                rendered.max_spp as f64,
                seed,
                rendered.denoised,
                rendered.adapter,
                render_elapsed.as_secs_f64(),
                write_elapsed.as_secs_f64(),
                total.as_secs_f64(),
                output.display(),
            );
        }
        return Ok(());
    };

    let target = resolve_output_target(args, name)?;
    let total_frames = tl.frame_count();
    let (frames_dir, pattern, video_opt, owns_frames_dir) = match &target {
        OutputTarget::VideoMp4 {
            video_path,
            frames_dir,
            owns_frames_dir,
        } => (
            frames_dir.as_path(),
            None,
            Some(video_path.as_path()),
            *owns_frames_dir,
        ),
        OutputTarget::FrameSequence {
            frames_dir,
            pattern,
        } => (frames_dir.as_path(), pattern.as_deref(), None, false),
    };
    if video_opt.is_some() && (!width.is_multiple_of(2) || !height.is_multiple_of(2)) {
        return Err(Scene3dFailure::validation(
            format!("MP4 H.264 output requires even dimensions, got {width}x{height}"),
            "invalid_value",
        ));
    }

    let fp = manifest_fingerprint(
        source_tag,
        "gpu",
        width,
        height,
        spp,
        seed,
        args.exposure,
        1.0,
        denoise,
        None,
        None,
        tonemap_or_neutral(args.tonemap),
        false,
        0.0,
        false,
        None,
        &tl,
    );
    let mut manifest = load_or_init_manifest(
        frames_dir,
        &fp,
        "gpu",
        width,
        height,
        total_frames,
        tl.fps,
        args.resume,
    )?;

    let mut rendered_count = 0u32;
    let mut skipped_count = 0u32;
    let render_start = Instant::now();
    for frame in 0..total_frames {
        let frame_path = frames_dir.join(format_frame_name(frame, pattern));
        if args.resume
            && frame_matches_manifest(&manifest, frame, &frame_path, width, height, "gpu")
        {
            skipped_count += 1;
            continue;
        }
        let state = tl.evaluate(frame);
        let rendered = match &kind {
            GpuRenderKind::Preset(p) => gpu::render_preset_frame(&session, *p, &options, &state),
            GpuRenderKind::Doc(d) => gpu::render_document_frame(&session, d, &options, &state),
        }
        .map_err(gpu_failure)?;
        write_png_atomic(&frame_path, &rendered.rgb, rendered.width, rendered.height)?;
        record_completed_frame(
            &mut manifest,
            frame,
            &frame_path,
            rendered.width,
            rendered.height,
            "gpu",
        )?;
        save_manifest(frames_dir, &manifest)?;
        rendered_count += 1;
    }
    let render_elapsed = render_start.elapsed();
    let mut encode_s = 0.0;
    let out_display = if let Some(vp) = video_opt {
        let enc_start = Instant::now();
        encode_sequence_to_mp4(
            frames_dir,
            pattern,
            vp,
            width,
            height,
            total_frames,
            tl.fps,
            args.crf,
        )?;
        encode_s = enc_start.elapsed().as_secs_f64();
        if owns_frames_dir {
            let _ = fs::remove_dir_all(frames_dir);
        }
        vp.display().to_string()
    } else {
        frames_dir.display().to_string()
    };

    emit_anim_summary(
        json_mode,
        name,
        "gpu",
        Some(session.adapter()),
        &out_display,
        width,
        height,
        total_frames,
        rendered_count,
        skipped_count,
        tl.fps,
        tl.duration,
        tl.loop_seamless,
        spp,
        // The SDF integrators take every sample.
        (rendered_count > 0).then(|| f64::from(spp)),
        seed,
        denoise,
        render_elapsed.as_secs_f64(),
        encode_s,
        started.elapsed().as_secs_f64(),
    );
    Ok(())
}

#[cfg(not(feature = "gpu"))]
fn run_gpu_preset_render(
    _args: &Scene3dRenderArgs,
    preset: Scene3dPreset,
    _json_mode: bool,
) -> Result<(), Scene3dFailure> {
    Err(Scene3dFailure {
        exit_code: EXIT_GENERAL_ERROR,
        message: format!(
            "preset `{}` needs a GPU build: rebuild with --features gpu",
            preset_name(preset)
        ),
        code: Some("gpu_unavailable"),
    })
}

#[cfg(not(feature = "gpu"))]
fn run_gpu_doc_render(
    _args: &Scene3dRenderArgs,
    doc: ExtDocument,
    _name: String,
    _raw_text: &str,
    _timeline: Option<Timeline>,
    _json_mode: bool,
) -> Result<(), Scene3dFailure> {
    Err(Scene3dFailure {
        exit_code: EXIT_GENERAL_ERROR,
        message: format!(
            "document family `{}` needs a GPU build: rebuild with --features gpu",
            doc.family.name()
        ),
        code: Some("gpu_unavailable"),
    })
}
