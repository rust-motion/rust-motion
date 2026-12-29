//! Agent-first 3D rendering: words in, path-traced frames out.
//!
//! The crate is the engine's CPU reference path tracer. A [`document::Document`]
//! (version 2 JSON, milestone M1 subset) resolves to an [`art::Artwork`]:
//! parametric geometry, materials, softbox lights, a thin-lens camera and a
//! look. The integrator traces GGX coat + Lambert with next-event estimation and
//! multiple importance sampling, and [`post::develop`] applies bloom, Khronos PBR
//! Neutral tone mapping, vignette, saturation, sRGB encoding and fixed dither.
//!
//! Determinism: every transcendental goes through `libm`, the sampler is
//! Owen-scrambled Sobol with integer hashing, and each pixel depends only on its
//! own samples. Bytes therefore match across thread counts and band sizes.
//!
//! Credits: the tone mapper is translated from Khronos PBR Neutral
//! (<https://github.com/KhronosGroup/ToneMapping>, Apache-2.0); the inflation
//! solver follows Baran and Lehtinen, "Notes on Inflating Curves" (2009); the
//! integrator follows standard published GGX/visible-normal/MIS methods. See the
//! module docs for the exact references.

pub mod anim_clip;
pub mod art;
pub mod denoise;
pub mod depsgraph;
mod dielectric;
pub mod document;
pub mod document_ext;
pub mod envmap;
pub mod eval;
pub mod film;
pub mod gltf;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod lights;
pub mod material_graph;
pub mod math;
pub mod post;
pub mod render;
pub mod rig;
pub mod scene;
#[cfg(feature = "scene-document")]
pub mod scene_document;
pub mod shutter;
pub mod timeline;
pub mod tracer;
pub mod volume;

mod bvh;
mod inflate;
pub mod inspect;
mod rng;

pub use anim_clip::{
    validate_keyframe_times, AnimationClip, AnimationLayer, AnimationMixer, BlendMode, ClipSample,
    Interpolation, KeyframeCurve, MorphWeightCurve, Quat, QuatCurve, SparseTrsPose, TargetId,
    TransformTrack, TrsPose,
};
pub use art::Artwork;
pub use depsgraph::{DepsGraphStats, DirtyFlags, SceneDepsGraph, SceneSignature};
pub use document::{
    parse_any_document, parse_document, Document, DocumentError, ParsedDocument, ResolvedDocument,
    Viewport,
};
pub use document_ext::{DocumentFamily, ExtDocument};
pub use envmap::{EnvMap, EnvMapError};
pub use eval::{
    apply_evaluated_nodes, compile_timeline_at, compile_timeline_frame, validate_timeline_targets,
    CameraPose, EvalError, EvaluatedFrame, EvaluatedSceneIr, MaterialParams, NodePose,
    NodeTransform,
};
pub use film::Film;
pub use gltf::{
    load_glb, load_gltf_json, GltfAsset, GltfError, GltfLight, GltfLightKind, GltfMaterial,
    GltfMesh, GltfNode, GltfPrimitive,
};
pub use inspect::{analyze_rgb, FrameReport, InspectWarning};
pub use lights::{Falloff, Light};
pub use material_graph::{
    AlphaCutout, AlphaMode, ColorChannel, LoweredMaterial, MaterialError, MaterialGraph,
    MaterialNode, NodeRef, SocketType, SocketValue, SurfaceSample, TextureImage, UvTransform,
    WrapMode,
};
pub use math::{hex, v3, Affine, V3};
pub use post::{agx_map, develop, Grade, ToneMap};
pub use render::{render, Camera, Settings, Tier};
pub use rig::{
    apply_morph_targets, apply_skinning, mat4_identity, mat4_inverse_transpose_vector, mat4_mul,
    mat4_transform_point, mat4_transform_vector, retarget_pose, solve_fabrik_ik, BoneMap,
    IkSolution, Joint, MorphTarget, Skeleton, SkeletonError, SkinVertex,
};
pub use scene::{Environment, Ground, Hit, Material, MeshData, Scene, SceneBuilder, Softbox};
pub use shutter::{Shutter, MAX_SHUTTER_STEPS};
pub use timeline::{Action, ActionVerb, CameraMotion, CameraMove, FrameState, Shot, Timeline};
pub use tracer::{TraceBackend, Tracer};

/// A rendered RGB8 frame and the sample settings that produced it.
#[derive(Debug, Clone)]
pub struct Rendered {
    /// Row-major RGB8 pixels, top-left origin.
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
    /// Upper bound on samples per pixel.
    pub max_spp: u32,
    /// Mean samples per pixel actually traced (adaptive stopping).
    pub mean_spp: f64,
    pub depth: u32,
}

/// Applies camera and global motion modifiers from a [`FrameState`] to a CPU path-tracer camera.
///
/// Covers `orbit`/`push_in`/`pull_out`/`tilt_sweep`/`sway` camera moves as well as `spin`, `bob`,
/// `sway`, `pulse`, `breathe`, `wobble` and `float` action verbs via equivalent camera-space
/// motion so CPU timeline renders never silently ignore an authored verb.
pub fn apply_camera_frame_state(camera: &mut Camera, state: &FrameState) {
    let offset = camera.eye - camera.target;
    let dist = offset.len().max(1e-4);
    let base_around = libm::atan2f(offset.x, offset.z);
    let base_above = libm::asinf((offset.y / dist).clamp(-1.0, 1.0));
    let wobble = if state.wobble_amp > 0.0 {
        libm::sinf(state.wobble_phase) * state.wobble_amp
    } else {
        0.0
    };
    let float_y = if state.float_amp > 0.0 {
        libm::sinf(state.float_phase) * state.float_amp
    } else {
        0.0
    };
    // Pulse/breathe scale maps inversely onto camera distance so the subject grows/shrinks
    // consistently without mutating the shared BVH geometry.
    let scale_dist = 1.0 / state.scale.max(0.25);
    let new_dist = (dist * state.cam_dist_scale.max(0.25) * scale_dist).max(0.5);
    let new_around =
        base_around + (state.cam_around_deg + state.spin_deg + state.sway_deg).to_radians();
    let new_above =
        (base_above + (state.cam_above_deg + wobble * 6.0).to_radians()).clamp(-1.35, 1.35);
    let (sa, ca) = (libm::sinf(new_around), libm::cosf(new_around));
    let (se, ce) = (libm::sinf(new_above), libm::cosf(new_above));
    camera.target.y += state.bob_y + float_y;
    camera.eye = camera.target + v3(sa * ce * new_dist, se * new_dist, ca * ce * new_dist);
    camera.focus = new_dist;
}

/// Validates that a CPU [`Timeline`] only uses verbs supported by the CPU path tracer.
/// Currently all [`ActionVerb`] variants are applied by [`apply_camera_frame_state`].
pub fn validate_cpu_timeline(_timeline: &Timeline) -> Result<(), &'static str> {
    Ok(())
}

/// The settings and grade that draw `artwork` at `tier`: the tier's defaults, the artwork's
/// grade and seed, and what `overrides` replaces.
#[must_use]
pub fn resolve_overrides(
    artwork: &Artwork,
    tier: Tier,
    seed: Option<u32>,
    overrides: SampleOverrides,
) -> (Settings, Grade) {
    let width = artwork.width;
    let height = artwork.height;
    let mut settings = tier.settings(width, height, seed.unwrap_or(artwork.seed));
    if let Some(spp) = overrides.spp {
        settings.spp = spp.max(1);
    }
    if let Some(noise) = overrides.noise {
        settings.noise = noise.max(0.0);
    }
    if let Some(depth) = overrides.depth {
        settings.depth = depth.max(1);
    }
    if let Some(scale) = overrides.scale {
        let scale = scale.max(0.01);
        settings.width = ((width as f32 * scale).round() as usize).max(1);
        settings.height = ((height as f32 * scale).round() as usize).max(1);
    }
    if let Some(width) = overrides.width {
        settings.width = width.max(1);
    }
    if let Some(height) = overrides.height {
        settings.height = height.max(1);
    }
    if let Some(multi_ggx) = overrides.multi_ggx {
        settings.multi_ggx = multi_ggx;
    }
    if let Some(shadow_terminator) = overrides.shadow_terminator {
        settings.shadow_terminator = shadow_terminator.clamp(0.0, 1.0);
    }
    if let Some(caustics) = overrides.caustics {
        settings.caustics = caustics;
    }
    let mut grade = Grade {
        exposure: artwork.grade.exposure,
        bloom: artwork.grade.bloom,
        vignette: artwork.grade.vignette,
        saturation: artwork.grade.saturation,
        tonemap: overrides.tonemap.unwrap_or(artwork.grade.tonemap),
    };
    if let Some(exposure) = overrides.exposure {
        grade.exposure *= exposure;
    }
    (settings, grade)
}

/// Renders an artwork at the given tier, applying optional sample overrides.
pub fn render_artwork(
    artwork: &Artwork,
    tier: Tier,
    seed: Option<u32>,
    overrides: SampleOverrides,
) -> Rendered {
    let (settings, grade) = resolve_overrides(artwork, tier, seed, overrides);
    let (img, mean_spp) = render::render(&artwork.scene, &artwork.camera, &settings);
    let rgb = post::develop(&img, settings.width, settings.height, &grade);
    Rendered {
        rgb,
        width: settings.width,
        height: settings.height,
        max_spp: settings.spp,
        mean_spp,
        depth: settings.depth,
    }
}

/// Optional CLI/host sample settings that override a tier's defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SampleOverrides {
    pub spp: Option<u32>,
    pub noise: Option<f32>,
    pub depth: Option<u32>,
    pub scale: Option<f32>,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub tonemap: Option<ToneMap>,
    pub exposure: Option<f32>,
    pub multi_ggx: Option<bool>,
    pub shadow_terminator: Option<f32>,
    pub caustics: Option<bool>,
}
