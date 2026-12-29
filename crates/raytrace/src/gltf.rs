//! Universal pure-Rust glTF 2.0 (`.gltf` JSON + binary `.glb`) scene and animation importer.
//!
//! Targets `rust-motion-raytrace`'s native [`MeshData`], [`MaterialGraph`], [`TextureImage`],
//! [`Skeleton`], [`MorphTarget`], [`AnimationClip`] and [`Scene`] types without coupling to the
//! rasterizer. All parsing enforces explicit per-item and cumulative resource limits, validates
//! hierarchy acyclicity, and returns typed [`GltfError`] values rather than panicking.

use crate::anim_clip::{
    validate_keyframe_times, AnimationClip, ClipSample, Interpolation, KeyframeCurve,
    MorphWeightCurve, Quat, QuatCurve, TargetId, TransformTrack, TrsPose,
};
use crate::lights::{Falloff, Light};
use crate::material_graph::{
    AlphaCutout, AlphaMode, ColorChannel, MaterialGraph, MaterialNode, TextureImage, UvTransform,
    WrapMode,
};
use crate::math::{v3, Affine, V3};
use crate::render::Camera;
use crate::rig::{
    apply_morph_targets, apply_skinning, mat4_identity, mat4_inverse_transpose_vector, mat4_mul,
    mat4_transform_point, Joint, MorphTarget, Skeleton, SkinVertex,
};
use crate::scene::{Environment, Ground, Material, MeshData, Scene, SceneBuilder, Softbox};
use base64::Engine as _;
use serde::Deserialize;
use std::cell::OnceCell;
use std::collections::{BTreeMap, VecDeque};
use std::io::Cursor;
use std::sync::Arc;
use thiserror::Error;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION_2: u32 = 2;
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const GLB_CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const MAX_BUFFER_BYTES: usize = 128 * 1024 * 1024;
const MAX_TOTAL_DECODED_BYTES: usize = 256 * 1024 * 1024;
/// Buffers, textures and morph targets together. Texels are kept as four floats, so this holds
/// sixteen 2048x2048 textures.
const MAX_TOTAL_ASSET_BYTES: usize = 1024 * 1024 * 1024;
const MAX_ACCESSOR_COUNT: usize = 2_000_000;
const MAX_TOTAL_VERTICES: usize = 2_000_000;
const MAX_TOTAL_INDICES: usize = 12_000_000;
const MAX_EVALUATED_VERTICES: usize = 4_000_000;
const MAX_EVALUATED_TRIANGLES: usize = 8_000_000;
const MAX_EVALUATED_BYTES: usize = 512 * 1024 * 1024;
const MAX_NODES: usize = 16_384;
/// Every surface point samples every light, so a scene cannot have very many.
const MAX_LIGHTS: usize = 256;
/// The luminous efficacy that turns the file's candela and lux into the tracer's intensities,
/// as Blender's glTF importer does.
const LUMENS_PER_WATT: f32 = 683.0;
const MAX_PRIMITIVES: usize = 4_096;
const MAX_TRIANGLES: usize = 4_000_000;
const MAX_TEXTURE_DIM: u32 = 4096;

const MODE_TRIANGLES: u32 = 4;

const COMP_I8: u32 = 5120;
const COMP_U8: u32 = 5121;
const COMP_I16: u32 = 5122;
const COMP_U16: u32 = 5123;
const COMP_U32: u32 = 5125;
const COMP_F32: u32 = 5126;

const WRAP_CLAMP_TO_EDGE: u32 = 33071;
const WRAP_MIRRORED_REPEAT: u32 = 33648;
const WRAP_REPEAT: u32 = 10497;

/// Typed errors returned when loading or evaluating a glTF 2.0 / GLB asset.
#[derive(Debug, Error)]
pub enum GltfError {
    #[error("invalid GLB header: {0}")]
    InvalidGlbHeader(&'static str),
    #[error("unsupported GLB version {0} (expected 2)")]
    UnsupportedGlbVersion(u32),
    #[error("unsupported glTF asset version {0:?} (expected 2.0)")]
    UnsupportedAssetVersion(String),
    #[error("required glTF extension is not supported: {0}")]
    UnsupportedExtension(String),
    #[error("unsupported primitive mode {0} (only TRIANGLES=4 is supported)")]
    UnsupportedPrimitiveMode(u32),
    #[error("invalid glTF JSON: {0}")]
    InvalidJson(#[from] serde_json::Error),
    #[error("invalid glTF UTF-8 JSON chunk: {0}")]
    InvalidUtf8(#[from] std::str::Utf8Error),
    #[error("invalid base64 data URI in buffer {index}: {reason}")]
    InvalidDataUri { index: usize, reason: String },
    #[error("external buffer URI in buffer {index} is not supported: {uri}")]
    UnsupportedUri { index: usize, uri: String },
    #[error("missing binary buffer data for buffer {0}")]
    MissingBuffer(usize),
    #[error("buffer view {0} out of range")]
    InvalidBufferView(usize),
    #[error("accessor {index} is invalid: {reason}")]
    InvalidAccessor { index: usize, reason: String },
    #[error("invalid animation curve in animation {index}: {reason}")]
    InvalidAnimation { index: usize, reason: String },
    #[error("invalid texture image {index}: {reason}")]
    InvalidImage { index: usize, reason: String },
    #[error("resource limit exceeded: {0}")]
    LimitExceeded(&'static str),
    #[error("scene has an invalid reference: {0}")]
    InvalidReference(String),
    #[error("scene node hierarchy contains a cycle")]
    CycleDetected,
    #[error("invalid light {index}: {reason}")]
    InvalidLight { index: usize, reason: &'static str },
}

/// One imported PBR material with both a typed [`MaterialGraph`] and a flat [`Material`].
#[derive(Debug, Clone)]
pub struct GltfMaterial {
    pub name: String,
    pub base_color: V3,
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: V3,
    pub base_color_texture: Option<usize>,
    pub metallic_roughness_texture: Option<usize>,
    pub occlusion_texture: Option<usize>,
    pub occlusion_strength: f32,
    pub normal_texture: Option<usize>,
    pub normal_scale: f32,
    pub emissive_texture: Option<usize>,
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
    pub flat: Material,
    pub graph: MaterialGraph,
}

/// One imported triangle primitive together with optional skinning and morph target data.
#[derive(Debug, Clone)]
pub struct GltfPrimitive {
    pub mesh: MeshData,
    pub material_index: Option<usize>,
    pub skin_vertices: Vec<SkinVertex>,
    pub morph_targets: Vec<MorphTarget>,
    pub default_morph_weights: Vec<f32>,
}

/// A named glTF mesh containing one or more primitives.
#[derive(Debug, Clone)]
pub struct GltfMesh {
    pub name: String,
    pub primitives: Vec<GltfPrimitive>,
}

/// A node in the glTF scene hierarchy.
#[derive(Debug, Clone)]
pub struct GltfNode {
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub local_rest: TrsPose,
    pub mesh: Option<usize>,
    pub skin: Option<usize>,
    /// The `KHR_lights_punctual` light at this node, an index into [`GltfAsset::lights`].
    pub light: Option<usize>,
}

/// A light of `KHR_lights_punctual`, in the file's photometric units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GltfLight {
    pub kind: GltfLightKind,
    /// Linear colour.
    pub color: V3,
    /// Lux for a directional light, candela for a point or spot light.
    pub intensity: f32,
    /// How far a point or spot light reaches; without it, without end.
    pub range: Option<f32>,
}

/// Where a [`GltfLight`] shines.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GltfLightKind {
    Directional,
    Point,
    /// A cone with these half angles in radians.
    Spot {
        inner: f32,
        outer: f32,
    },
}

/// A fully parsed, self-contained glTF 2.0 / GLB asset.
#[derive(Debug, Clone)]
pub struct GltfAsset {
    pub nodes: Vec<GltfNode>,
    /// Validated topological order over `0..nodes.len()` (parents strictly before children).
    pub topo_order: Vec<usize>,
    pub roots: Vec<usize>,
    pub meshes: Vec<GltfMesh>,
    pub materials: Vec<GltfMaterial>,
    /// Decoded textures shared via [`Arc`] so [`Self::build_scene`] never clones texel buffers.
    pub textures: Vec<Arc<TextureImage>>,
    pub skins: Vec<Skeleton>,
    /// Original glTF node index for every joint in each skin (preserves intermediate ancestors).
    pub skin_joint_nodes: Vec<Vec<usize>>,
    /// Inverse bind matrices matching `skin_joint_nodes`.
    pub skin_inverse_binds: Vec<Vec<[f32; 16]>>,
    pub animations: Vec<AnimationClip>,
    pub lights: Vec<GltfLight>,
}

// --- Raw serde glTF 2.0 schema subset ---

#[derive(Deserialize, Default)]
struct RawGltf {
    #[serde(default)]
    asset: Option<RawAsset>,
    #[serde(default, rename = "extensionsRequired")]
    extensions_required: Vec<String>,
    #[serde(default)]
    extensions: RawLightsExtensions,
    #[serde(default)]
    scene: Option<usize>,
    #[serde(default)]
    scenes: Vec<RawScene>,
    #[serde(default)]
    nodes: Vec<RawNode>,
    #[serde(default)]
    meshes: Vec<RawMesh>,
    #[serde(default)]
    materials: Vec<RawMaterial>,
    #[serde(default)]
    textures: Vec<RawTexture>,
    #[serde(default)]
    images: Vec<RawImage>,
    #[serde(default)]
    samplers: Vec<RawSampler>,
    #[serde(default)]
    skins: Vec<RawSkin>,
    #[serde(default)]
    animations: Vec<RawAnimation>,
    #[serde(default)]
    accessors: Vec<RawAccessor>,
    #[serde(default, rename = "bufferViews")]
    buffer_views: Vec<RawBufferView>,
    #[serde(default)]
    buffers: Vec<RawBuffer>,
}

#[derive(Deserialize, Default)]
struct RawAsset {
    #[serde(default)]
    version: String,
}

#[derive(Deserialize, Default)]
struct RawScene {
    #[serde(default)]
    nodes: Vec<usize>,
}

#[derive(Deserialize, Default)]
struct RawNode {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    children: Vec<usize>,
    #[serde(default)]
    mesh: Option<usize>,
    #[serde(default)]
    skin: Option<usize>,
    #[serde(default)]
    matrix: Option<[f32; 16]>,
    #[serde(default)]
    translation: Option<[f32; 3]>,
    #[serde(default)]
    rotation: Option<[f32; 4]>,
    #[serde(default)]
    scale: Option<[f32; 3]>,
    #[serde(default)]
    extensions: RawNodeExtensions,
}

#[derive(Deserialize, Default)]
struct RawMesh {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    primitives: Vec<RawPrimitive>,
    #[serde(default)]
    weights: Vec<f32>,
}

#[derive(Deserialize, Default)]
struct RawPrimitive {
    #[serde(default)]
    attributes: BTreeMap<String, usize>,
    #[serde(default)]
    indices: Option<usize>,
    #[serde(default)]
    material: Option<usize>,
    #[serde(default)]
    mode: Option<u32>,
    #[serde(default)]
    targets: Vec<BTreeMap<String, usize>>,
}

#[derive(Deserialize, Default)]
struct RawLightsExtensions {
    #[serde(default, rename = "KHR_lights_punctual")]
    punctual: Option<RawLights>,
}

#[derive(Deserialize, Default)]
struct RawLights {
    #[serde(default)]
    lights: Vec<RawLight>,
}

#[derive(Deserialize, Default)]
struct RawLight {
    #[serde(default, rename = "type")]
    kind: String,
    #[serde(default)]
    color: Option<[f32; 3]>,
    #[serde(default)]
    intensity: Option<f32>,
    #[serde(default)]
    range: Option<f32>,
    #[serde(default)]
    spot: Option<RawSpot>,
}

#[derive(Deserialize, Default)]
struct RawSpot {
    #[serde(default, rename = "innerConeAngle")]
    inner: Option<f32>,
    #[serde(default, rename = "outerConeAngle")]
    outer: Option<f32>,
}

#[derive(Deserialize, Default)]
struct RawNodeExtensions {
    #[serde(default, rename = "KHR_lights_punctual")]
    punctual: Option<RawNodeLight>,
}

#[derive(Deserialize)]
struct RawNodeLight {
    light: usize,
}

fn light_of(index: usize, raw: &RawLight) -> Result<GltfLight, GltfError> {
    let invalid = |reason| GltfError::InvalidLight { index, reason };
    let color = raw.color.unwrap_or([1.0; 3]);
    if !color.iter().all(|c| c.is_finite() && *c >= 0.0) {
        return Err(invalid("color must not be negative"));
    }
    let intensity = raw.intensity.unwrap_or(1.0);
    if !(intensity.is_finite() && intensity >= 0.0) {
        return Err(invalid("intensity must not be negative"));
    }
    if raw.range.is_some_and(|r| !(r.is_finite() && r > 0.0)) {
        return Err(invalid("range must be greater than zero"));
    }
    let kind = match raw.kind.as_str() {
        "directional" => GltfLightKind::Directional,
        "point" => GltfLightKind::Point,
        "spot" => {
            let spot = raw
                .spot
                .as_ref()
                .ok_or_else(|| invalid("a spot light needs a spot object"))?;
            let inner = spot.inner.unwrap_or(0.0);
            let outer = spot.outer.unwrap_or(std::f32::consts::FRAC_PI_4);
            // The extension wants inner < outer, but Blender writes them equal for a spot
            // without blend, and every backend draws that as a hard edge.
            if !(inner >= 0.0 && inner <= outer && outer <= std::f32::consts::FRAC_PI_2) {
                return Err(invalid("the cone needs 0 <= inner <= outer <= pi/2"));
            }
            GltfLightKind::Spot { inner, outer }
        }
        _ => return Err(invalid("the type is not directional, point or spot")),
    };
    Ok(GltfLight {
        kind,
        color: v3(color[0], color[1], color[2]),
        intensity,
        range: raw.range,
    })
}

/// The tracer's form of a light at a node with the world matrix `world`: it shines along the
/// node's -z, whatever the node's scale.
fn placed_light(light: &GltfLight, world: &[f32; 16]) -> Option<Light> {
    let position = y_up_to_z_up(v3(world[12], world[13], world[14]));
    let forward = y_up_to_z_up(v3(-world[8], -world[9], -world[10]));
    let length = forward.len();
    let direction = (length > 1e-12).then(|| forward * (1.0 / length));
    let intensity = light.color * (light.intensity / LUMENS_PER_WATT);
    let falloff = Falloff::InverseSquare { range: light.range };
    Some(match light.kind {
        GltfLightKind::Directional => Light::Directional {
            toward: -direction?,
            irradiance: intensity,
            angle: 0.0,
        },
        GltfLightKind::Point => Light::Point {
            position,
            intensity,
            radius: 0.0,
            falloff,
        },
        GltfLightKind::Spot { inner, outer } => Light::Spot {
            position,
            direction: direction?,
            intensity,
            radius: 0.0,
            falloff,
            cos_inner: libm::cosf(inner),
            cos_outer: libm::cosf(outer),
        },
    })
}

#[derive(Deserialize, Default)]
struct RawTextureInfo {
    index: usize,
    #[serde(default, rename = "texCoord")]
    tex_coord: Option<u32>,
    #[serde(default)]
    extensions: RawTextureExtensions,
}

#[derive(Deserialize, Default)]
struct RawNormalTextureInfo {
    index: usize,
    #[serde(default, rename = "texCoord")]
    tex_coord: Option<u32>,
    #[serde(default = "default_one")]
    scale: f32,
    #[serde(default)]
    extensions: RawTextureExtensions,
}

#[derive(Deserialize, Default)]
struct RawTextureExtensions {
    #[serde(default, rename = "KHR_texture_transform")]
    transform: Option<RawTextureTransform>,
}

#[derive(Deserialize, Default)]
struct RawTextureTransform {
    #[serde(default)]
    offset: Option<[f32; 2]>,
    #[serde(default)]
    rotation: Option<f32>,
    #[serde(default)]
    scale: Option<[f32; 2]>,
    #[serde(default, rename = "texCoord")]
    tex_coord: Option<u32>,
}

/// Where one texture slot is read: the transform on it and the set of coordinates, 0 or 1.
/// Sets past the second are not read. A transform that moves its texture to one of those is
/// skipped, or refused when the file requires it.
fn placement_of(
    set: Option<u32>,
    ext: &RawTextureExtensions,
    required: bool,
) -> Result<(UvTransform, u32), GltfError> {
    let set = set.filter(|&set| set < 2).unwrap_or(0);
    let Some(raw) = &ext.transform else {
        return Ok((UvTransform::IDENTITY, set));
    };
    if let Some(other) = raw.tex_coord.filter(|&set| set >= 2) {
        if required {
            return Err(GltfError::UnsupportedExtension(format!(
                "KHR_texture_transform with texCoord {other}"
            )));
        }
        return Ok((UvTransform::IDENTITY, set));
    }
    let finite = |v: &[f32; 2]| v.iter().all(|x| x.is_finite());
    let transform = UvTransform {
        offset: raw.offset.filter(finite).unwrap_or([0.0, 0.0]),
        rotation: raw.rotation.filter(|r| r.is_finite()).unwrap_or(0.0),
        scale: raw.scale.filter(finite).unwrap_or([1.0, 1.0]),
    };
    Ok((transform, raw.tex_coord.unwrap_or(set)))
}

fn default_one() -> f32 {
    1.0
}

#[derive(Deserialize, Default)]
struct RawOcclusionTextureInfo {
    index: usize,
    #[serde(default = "default_one")]
    strength: f32,
}

#[derive(Deserialize, Default)]
struct RawMaterial {
    #[serde(default)]
    name: Option<String>,
    #[serde(default, rename = "pbrMetallicRoughness")]
    pbr: Option<RawPbr>,
    #[serde(default, rename = "normalTexture")]
    normal_texture: Option<RawNormalTextureInfo>,
    #[serde(default, rename = "occlusionTexture")]
    occlusion_texture: Option<RawOcclusionTextureInfo>,
    #[serde(default, rename = "emissiveTexture")]
    emissive_texture: Option<RawTextureInfo>,
    #[serde(default, rename = "emissiveFactor")]
    emissive_factor: Option<[f32; 3]>,
    #[serde(default, rename = "alphaMode")]
    alpha_mode: Option<String>,
    #[serde(default, rename = "alphaCutoff")]
    alpha_cutoff: Option<f32>,
    #[serde(default, rename = "doubleSided")]
    double_sided: bool,
    #[serde(default)]
    extensions: RawMaterialExtensions,
}

#[derive(Deserialize, Default)]
struct RawMaterialExtensions {
    #[serde(default, rename = "KHR_materials_transmission")]
    transmission: Option<RawTransmission>,
    #[serde(default, rename = "KHR_materials_ior")]
    ior: Option<RawIor>,
    #[serde(default, rename = "KHR_materials_volume")]
    volume: Option<RawVolume>,
    #[serde(default, rename = "KHR_materials_dispersion")]
    dispersion: Option<RawDispersion>,
    #[serde(default, rename = "KHR_materials_emissive_strength")]
    emissive_strength: Option<RawEmissiveStrength>,
    /// The extension has no properties; its presence is what counts.
    #[serde(default, rename = "KHR_materials_unlit")]
    unlit: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize, Default)]
struct RawEmissiveStrength {
    #[serde(default, rename = "emissiveStrength")]
    strength: Option<f32>,
}

#[derive(Deserialize, Default)]
struct RawTransmission {
    #[serde(default, rename = "transmissionFactor")]
    factor: f32,
    #[serde(default, rename = "transmissionTexture")]
    texture: Option<RawTextureInfo>,
}

#[derive(Deserialize, Default)]
struct RawIor {
    #[serde(default)]
    ior: Option<f32>,
}

#[derive(Deserialize, Default)]
struct RawDispersion {
    #[serde(default)]
    dispersion: f32,
}

#[derive(Deserialize, Default)]
struct RawVolume {
    #[serde(default, rename = "thicknessFactor")]
    thickness: f32,
    #[serde(default, rename = "attenuationDistance")]
    attenuation_distance: Option<f32>,
    #[serde(default, rename = "attenuationColor")]
    attenuation_color: Option<[f32; 3]>,
}

/// The glass part of a material: what `KHR_materials_transmission`, `_ior`, `_volume` and
/// `_dispersion` say.
struct Glass {
    transmission: f32,
    ior: f32,
    dispersion: f32,
    absorption: V3,
    thin_walled: bool,
}

fn glass_of(ext: &RawMaterialExtensions) -> Glass {
    // A transmission texture picks out which parts are glass. Without it the whole surface
    // would turn to glass, so a textured material stays opaque.
    let transmission = match &ext.transmission {
        Some(t) if t.texture.is_none() && t.factor.is_finite() => t.factor.clamp(0.0, 1.0),
        _ => 0.0,
    };
    let ior = ext
        .ior
        .as_ref()
        .and_then(|i| i.ior)
        .filter(|i| i.is_finite() && *i >= 1.0)
        .unwrap_or(1.5);
    let solid = ext.volume.as_ref().filter(|v| v.thickness > 0.0);
    let absorption = solid
        .and_then(|v| {
            let distance = v
                .attenuation_distance
                .filter(|d| *d > 0.0 && d.is_finite())?;
            let [r, g, b] = v.attenuation_color.unwrap_or([1.0; 3]);
            let sigma = |c: f32| -libm::logf(c.clamp(1e-4, 1.0)) / distance;
            Some(v3(sigma(r), sigma(g), sigma(b)))
        })
        .unwrap_or(V3::ZERO);
    let dispersion = solid
        .and(ext.dispersion.as_ref())
        .map(|d| d.dispersion)
        .filter(|d| d.is_finite())
        .map_or(0.0, |d| d.max(0.0));
    Glass {
        transmission,
        ior,
        dispersion,
        absorption,
        thin_walled: solid.is_none(),
    }
}

/// Extensions a document may list in `extensionsRequired`.
const SUPPORTED_EXTENSIONS: &[&str] = &[
    "KHR_lights_punctual",
    "KHR_materials_dispersion",
    "KHR_materials_emissive_strength",
    "KHR_materials_ior",
    "KHR_materials_transmission",
    "KHR_materials_unlit",
    "KHR_materials_volume",
    "KHR_texture_transform",
];

#[derive(Deserialize, Default)]
struct RawPbr {
    #[serde(default, rename = "baseColorFactor")]
    base_color_factor: Option<[f32; 4]>,
    #[serde(default, rename = "baseColorTexture")]
    base_color_texture: Option<RawTextureInfo>,
    #[serde(default, rename = "metallicRoughnessTexture")]
    metallic_roughness_texture: Option<RawTextureInfo>,
    #[serde(default, rename = "metallicFactor")]
    metallic_factor: Option<f32>,
    #[serde(default, rename = "roughnessFactor")]
    roughness_factor: Option<f32>,
}

#[derive(Deserialize, Default)]
struct RawTexture {
    #[serde(default)]
    source: Option<usize>,
    #[serde(default)]
    sampler: Option<usize>,
}

#[derive(Deserialize, Default)]
struct RawImage {
    #[serde(default)]
    uri: Option<String>,
    #[serde(default, rename = "bufferView")]
    buffer_view: Option<usize>,
}

#[derive(Deserialize, Default)]
struct RawSampler {
    #[serde(default, rename = "wrapS")]
    wrap_s: Option<u32>,
    #[serde(default, rename = "wrapT")]
    wrap_t: Option<u32>,
}

#[derive(Deserialize, Default)]
struct RawSkin {
    #[serde(default)]
    joints: Vec<usize>,
    #[serde(default, rename = "inverseBindMatrices")]
    inverse_bind_matrices: Option<usize>,
}

#[derive(Deserialize, Default)]
struct RawAnimation {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    channels: Vec<RawAnimChannel>,
    #[serde(default)]
    samplers: Vec<RawAnimSampler>,
}

#[derive(Deserialize)]
struct RawAnimChannel {
    sampler: usize,
    target: RawAnimTarget,
}

#[derive(Deserialize)]
struct RawAnimTarget {
    node: Option<usize>,
    path: String,
}

#[derive(Deserialize)]
struct RawAnimSampler {
    input: usize,
    output: usize,
    #[serde(default)]
    interpolation: Option<String>,
}

#[derive(Deserialize)]
struct RawAccessorSparse {
    count: usize,
    indices: RawAccessorSparseIndices,
    values: RawAccessorSparseValues,
}

#[derive(Deserialize)]
struct RawAccessorSparseIndices {
    #[serde(rename = "bufferView")]
    buffer_view: usize,
    #[serde(default, rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "componentType")]
    component_type: u32,
}

#[derive(Deserialize)]
struct RawAccessorSparseValues {
    #[serde(rename = "bufferView")]
    buffer_view: usize,
    #[serde(default, rename = "byteOffset")]
    byte_offset: usize,
}

#[derive(Deserialize)]
struct RawAccessor {
    #[serde(default, rename = "bufferView")]
    buffer_view: Option<usize>,
    #[serde(default, rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "componentType")]
    component_type: u32,
    #[serde(default)]
    normalized: bool,
    count: usize,
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    sparse: Option<RawAccessorSparse>,
}

#[derive(Deserialize)]
struct RawBufferView {
    buffer: usize,
    #[serde(default, rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "byteLength")]
    byte_length: usize,
    #[serde(default, rename = "byteStride")]
    byte_stride: Option<usize>,
}

#[derive(Deserialize, Default)]
struct RawBuffer {
    #[serde(default, rename = "byteLength")]
    byte_length: usize,
    #[serde(default)]
    uri: Option<String>,
}

/// Loads a glTF 2.0 JSON document whose buffers are embedded as `data:` base64 URIs.
pub fn load_gltf_json(json: &str) -> Result<GltfAsset, GltfError> {
    let raw: RawGltf = serde_json::from_str(json)?;
    let mut buffers = Vec::with_capacity(raw.buffers.len());
    let mut total_bytes = 0usize;
    for (idx, buf) in raw.buffers.iter().enumerate() {
        let Some(uri) = buf.uri.as_deref() else {
            return Err(GltfError::MissingBuffer(idx));
        };
        let bytes = decode_data_uri(idx, uri)?;
        if bytes.len() > MAX_BUFFER_BYTES {
            return Err(GltfError::LimitExceeded("buffer exceeds 128 MiB cap"));
        }
        total_bytes = total_bytes
            .checked_add(bytes.len())
            .ok_or(GltfError::LimitExceeded("cumulative buffer size overflow"))?;
        if total_bytes > MAX_TOTAL_DECODED_BYTES {
            return Err(GltfError::LimitExceeded(
                "cumulative decoded buffers exceed 256 MiB cap",
            ));
        }
        if bytes.len() < buf.byte_length {
            return Err(GltfError::MissingBuffer(idx));
        }
        buffers.push(bytes);
    }
    parse_raw_gltf(&raw, &buffers, total_bytes)
}

/// Loads a binary glTF 2.0 (`.glb`) container.
pub fn load_glb(bytes: &[u8]) -> Result<GltfAsset, GltfError> {
    if bytes.len() < 12 {
        return Err(GltfError::InvalidGlbHeader("truncated 12-byte header"));
    }
    let magic = read_u32_le(bytes, 0)?;
    if magic != GLB_MAGIC {
        return Err(GltfError::InvalidGlbHeader("bad magic bytes"));
    }
    let version = read_u32_le(bytes, 4)?;
    if version != GLB_VERSION_2 {
        return Err(GltfError::UnsupportedGlbVersion(version));
    }
    let declared_len = read_u32_le(bytes, 8)? as usize;
    if declared_len > bytes.len() || declared_len < 12 {
        return Err(GltfError::InvalidGlbHeader("declared length out of bounds"));
    }
    if declared_len > MAX_BUFFER_BYTES {
        return Err(GltfError::LimitExceeded("GLB exceeds 128 MiB cap"));
    }

    let mut offset = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<Vec<u8>> = None;

    while offset < declared_len {
        if offset + 8 > declared_len {
            return Err(GltfError::InvalidGlbHeader("truncated chunk header"));
        }
        let chunk_len = read_u32_le(bytes, offset)? as usize;
        let chunk_type = read_u32_le(bytes, offset + 4)?;
        let start = offset + 8;
        let end = start
            .checked_add(chunk_len)
            .ok_or(GltfError::InvalidGlbHeader("chunk length overflow"))?;
        if end > declared_len {
            return Err(GltfError::InvalidGlbHeader("chunk exceeds declared length"));
        }
        let slice = &bytes[start..end];
        match chunk_type {
            GLB_CHUNK_JSON if json_chunk.is_none() => json_chunk = Some(slice),
            GLB_CHUNK_BIN if bin_chunk.is_none() => bin_chunk = Some(slice.to_vec()),
            _ => {}
        }
        offset = end;
    }

    let json_bytes = json_chunk.ok_or(GltfError::InvalidGlbHeader("missing JSON chunk"))?;
    let json_str = std::str::from_utf8(json_bytes)?.trim_end_matches([' ', '\0']);
    let raw: RawGltf = serde_json::from_str(json_str)?;

    let mut buffers = Vec::with_capacity(raw.buffers.len());
    let mut total_bytes = 0usize;
    for (idx, buf) in raw.buffers.iter().enumerate() {
        let data = if idx == 0 && buf.uri.is_none() {
            bin_chunk.take().ok_or(GltfError::MissingBuffer(0))?
        } else if let Some(uri) = buf.uri.as_deref() {
            let decoded = decode_data_uri(idx, uri)?;
            if decoded.len() > MAX_BUFFER_BYTES {
                return Err(GltfError::LimitExceeded("buffer exceeds 128 MiB cap"));
            }
            decoded
        } else {
            return Err(GltfError::MissingBuffer(idx));
        };
        total_bytes = total_bytes
            .checked_add(data.len())
            .ok_or(GltfError::LimitExceeded("cumulative buffer size overflow"))?;
        if total_bytes > MAX_TOTAL_DECODED_BYTES {
            return Err(GltfError::LimitExceeded(
                "cumulative decoded buffers exceed 256 MiB cap",
            ));
        }
        if data.len() < buf.byte_length {
            return Err(GltfError::MissingBuffer(idx));
        }
        buffers.push(data);
    }
    parse_raw_gltf(&raw, &buffers, total_bytes)
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, GltfError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or(GltfError::InvalidGlbHeader("truncated u32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn decode_data_uri(index: usize, uri: &str) -> Result<Vec<u8>, GltfError> {
    if !uri.starts_with("data:") {
        return Err(GltfError::UnsupportedUri {
            index,
            uri: uri.to_string(),
        });
    }
    let Some((header, payload)) = uri.split_once(',') else {
        return Err(GltfError::InvalidDataUri {
            index,
            reason: "missing comma separator".to_string(),
        });
    };
    if !header.contains(";base64") {
        return Err(GltfError::InvalidDataUri {
            index,
            reason: "only base64 data URIs are supported".to_string(),
        });
    }
    base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|e| GltfError::InvalidDataUri {
            index,
            reason: e.to_string(),
        })
}

fn map_wrap_mode(wrap: Option<u32>) -> WrapMode {
    match wrap.unwrap_or(WRAP_REPEAT) {
        WRAP_CLAMP_TO_EDGE => WrapMode::ClampToEdge,
        WRAP_MIRRORED_REPEAT => WrapMode::MirroredRepeat,
        _ => WrapMode::Repeat,
    }
}

fn decode_image_bytes(
    idx: usize,
    raw_bytes: &[u8],
    is_srgb: bool,
    wrap_u: WrapMode,
    wrap_v: WrapMode,
    total_decoded_bytes: &mut usize,
) -> Result<Arc<TextureImage>, GltfError> {
    let remaining_budget = MAX_TOTAL_ASSET_BYTES.saturating_sub(*total_decoded_bytes);
    if remaining_budget == 0 {
        return Err(GltfError::LimitExceeded(
            "cumulative asset memory exceeds 1 GiB cap",
        ));
    }
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_TEXTURE_DIM);
    limits.max_image_height = Some(MAX_TEXTURE_DIM);
    limits.max_alloc = Some(remaining_budget as u64);

    // Inspect dimensions and apply decoder limits BEFORE decoding full pixel buffers.
    let mut reader = image::ImageReader::new(Cursor::new(raw_bytes))
        .with_guessed_format()
        .map_err(|e| GltfError::InvalidImage {
            index: idx,
            reason: e.to_string(),
        })?;
    reader.limits(limits);
    let (w, h) = reader
        .into_dimensions()
        .map_err(|e| GltfError::InvalidImage {
            index: idx,
            reason: e.to_string(),
        })?;
    if w == 0 || h == 0 || w > MAX_TEXTURE_DIM || h > MAX_TEXTURE_DIM {
        return Err(GltfError::LimitExceeded(
            "decoded texture exceeds 4096px dimension cap",
        ));
    }
    let float_rgba_bytes = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(std::mem::size_of::<[f32; 4]>()))
        .ok_or(GltfError::LimitExceeded("texture allocation overflow"))?;
    let next_total = total_decoded_bytes
        .checked_add(float_rgba_bytes)
        .ok_or(GltfError::LimitExceeded("cumulative asset memory overflow"))?;
    if next_total > MAX_TOTAL_ASSET_BYTES {
        return Err(GltfError::LimitExceeded(
            "cumulative asset memory exceeds 1 GiB cap",
        ));
    }

    let mut decode_limits = image::Limits::default();
    decode_limits.max_image_width = Some(MAX_TEXTURE_DIM);
    decode_limits.max_image_height = Some(MAX_TEXTURE_DIM);
    decode_limits.max_alloc = Some(remaining_budget as u64);
    let mut decoder_reader = image::ImageReader::new(Cursor::new(raw_bytes))
        .with_guessed_format()
        .map_err(|e| GltfError::InvalidImage {
            index: idx,
            reason: e.to_string(),
        })?;
    decoder_reader.limits(decode_limits);
    let img = decoder_reader
        .decode()
        .map_err(|e| GltfError::InvalidImage {
            index: idx,
            reason: e.to_string(),
        })?;
    *total_decoded_bytes = next_total;

    let rgba = img.to_rgba8();
    let mut tex = if is_srgb {
        TextureImage::from_srgb_rgba8(w as usize, h as usize, rgba.as_raw())
    } else {
        TextureImage::from_linear_rgba8(w as usize, h as usize, rgba.as_raw())
    }
    .ok_or_else(|| GltfError::InvalidImage {
        index: idx,
        reason: "failed to construct TextureImage".to_string(),
    })?;
    tex.wrap_u = wrap_u;
    tex.wrap_v = wrap_v;
    Ok(Arc::new(tex))
}

fn validate_and_toposort_nodes(nodes: &mut [GltfNode]) -> Result<Vec<usize>, GltfError> {
    let n = nodes.len();
    for parent_idx in 0..n {
        let children = nodes[parent_idx].children.clone();
        for child_idx in children {
            if child_idx >= n {
                return Err(GltfError::InvalidReference(format!(
                    "node {parent_idx} references missing child {child_idx}"
                )));
            }
            if child_idx == parent_idx {
                return Err(GltfError::CycleDetected);
            }
            if let Some(existing) = nodes[child_idx].parent {
                return Err(GltfError::InvalidReference(format!(
                    "node {child_idx} has multiple parents ({existing} and {parent_idx})"
                )));
            }
            nodes[child_idx].parent = Some(parent_idx);
        }
    }

    let mut indegree = vec![0usize; n];
    for node in nodes.iter() {
        for &c in &node.children {
            indegree[c] += 1;
        }
    }
    let mut queue: VecDeque<usize> = indegree
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| if d == 0 { Some(i) } else { None })
        .collect();
    let mut order = Vec::with_capacity(n);
    while let Some(u) = queue.pop_front() {
        order.push(u);
        for &c in &nodes[u].children {
            indegree[c] -= 1;
            if indegree[c] == 0 {
                queue.push_back(c);
            }
        }
    }
    if order.len() != n {
        return Err(GltfError::CycleDetected);
    }
    Ok(order)
}

fn parse_raw_gltf(
    raw: &RawGltf,
    buffers: &[Vec<u8>],
    mut total_decoded_bytes: usize,
) -> Result<GltfAsset, GltfError> {
    if let Some(asset) = &raw.asset {
        if !asset.version.is_empty() && asset.version != "2.0" {
            return Err(GltfError::UnsupportedAssetVersion(asset.version.clone()));
        }
    }
    if let Some(ext) = raw
        .extensions_required
        .iter()
        .find(|ext| !SUPPORTED_EXTENSIONS.contains(&ext.as_str()))
    {
        return Err(GltfError::UnsupportedExtension(ext.clone()));
    }
    // The extension is supported without its texture; a file that requires it cannot do
    // without what the texture says.
    let requires_transmission = raw
        .extensions_required
        .iter()
        .any(|ext| ext == "KHR_materials_transmission");
    if requires_transmission
        && raw.materials.iter().any(|m| {
            m.extensions
                .transmission
                .as_ref()
                .is_some_and(|t| t.texture.is_some())
        })
    {
        return Err(GltfError::UnsupportedExtension(
            "KHR_materials_transmission with a transmissionTexture".to_string(),
        ));
    }
    if raw.nodes.len() > MAX_NODES {
        return Err(GltfError::LimitExceeded("node count exceeds limit"));
    }

    // 1. Nodes, parent validation, and topological order (rejects cycles/multi-parent).
    let mut nodes = Vec::with_capacity(raw.nodes.len());
    for (idx, rn) in raw.nodes.iter().enumerate() {
        let local_rest = if let Some(m) = rn.matrix {
            decompose_mat4(&m)
        } else {
            TrsPose {
                translation: rn.translation.map_or(V3::ZERO, |t| v3(t[0], t[1], t[2])),
                rotation: rn
                    .rotation
                    .map_or(Quat::IDENTITY, |r| Quat::from_xyzw(r[0], r[1], r[2], r[3])),
                scale: rn.scale.map_or(v3(1.0, 1.0, 1.0), |s| v3(s[0], s[1], s[2])),
            }
        };
        nodes.push(GltfNode {
            name: rn.name.clone().unwrap_or_else(|| format!("node_{idx}")),
            parent: None,
            children: rn.children.clone(),
            local_rest,
            mesh: rn.mesh,
            skin: rn.skin,
            light: rn.extensions.punctual.as_ref().map(|p| p.light),
        });
    }
    let topo_order = validate_and_toposort_nodes(&mut nodes)?;

    let raw_lights = raw
        .extensions
        .punctual
        .as_ref()
        .map_or(&[][..], |p| &p.lights);
    if raw_lights.len() > MAX_NODES {
        return Err(GltfError::LimitExceeded("light count exceeds limit"));
    }
    let lights = raw_lights
        .iter()
        .enumerate()
        .map(|(index, light)| light_of(index, light))
        .collect::<Result<Vec<_>, _>>()?;
    for (idx, node) in nodes.iter().enumerate() {
        if let Some(light) = node.light.filter(|&l| l >= lights.len()) {
            return Err(GltfError::InvalidReference(format!(
                "node {idx} references missing light {light}"
            )));
        }
    }

    let roots = if let Some(scene_idx) = raw.scene {
        raw.scenes
            .get(scene_idx)
            .ok_or_else(|| GltfError::InvalidReference(format!("scene {scene_idx} missing")))?
            .nodes
            .clone()
    } else if let Some(first) = raw.scenes.first() {
        first.nodes.clone()
    } else {
        (0..nodes.len())
            .filter(|&i| nodes[i].parent.is_none())
            .collect()
    };
    for &r in &roots {
        if r >= nodes.len() {
            return Err(GltfError::InvalidReference(format!(
                "scene root node {r} missing"
            )));
        }
    }

    // 2. Determine texture color spaces (sRGB for baseColor/emissive, linear for data maps).
    let mut is_srgb_tex = vec![true; raw.textures.len()];
    for rm in &raw.materials {
        if let Some(nt) = &rm.normal_texture {
            if let Some(slot) = is_srgb_tex.get_mut(nt.index) {
                *slot = false;
            }
        }
        if let Some(ot) = &rm.occlusion_texture {
            if let Some(slot) = is_srgb_tex.get_mut(ot.index) {
                *slot = false;
            }
        }
        if let Some(pbr) = &rm.pbr {
            if let Some(mr) = &pbr.metallic_roughness_texture {
                if let Some(slot) = is_srgb_tex.get_mut(mr.index) {
                    *slot = false;
                }
            }
        }
    }
    let mut textures = Vec::with_capacity(raw.textures.len());
    for (ti, rt) in raw.textures.iter().enumerate() {
        let Some(img_idx) = rt.source else {
            return Err(GltfError::InvalidImage {
                index: ti,
                reason: "texture has no source image".to_string(),
            });
        };
        let raw_img = raw
            .images
            .get(img_idx)
            .ok_or_else(|| GltfError::InvalidImage {
                index: ti,
                reason: format!("missing image {img_idx}"),
            })?;
        let sampler = rt.sampler.and_then(|si| raw.samplers.get(si));
        let wrap_u = map_wrap_mode(sampler.and_then(|s| s.wrap_s));
        let wrap_v = map_wrap_mode(sampler.and_then(|s| s.wrap_t));

        let owned_uri_bytes;
        let img_bytes: &[u8] = if let Some(uri) = raw_img.uri.as_deref() {
            owned_uri_bytes = decode_data_uri(img_idx, uri)?;
            &owned_uri_bytes
        } else if let Some(bv_idx) = raw_img.buffer_view {
            let bv = raw
                .buffer_views
                .get(bv_idx)
                .ok_or(GltfError::InvalidBufferView(bv_idx))?;
            let buf = buffers
                .get(bv.buffer)
                .ok_or(GltfError::MissingBuffer(bv.buffer))?;
            let end = bv
                .byte_offset
                .checked_add(bv.byte_length)
                .ok_or(GltfError::InvalidBufferView(bv_idx))?;
            buf.get(bv.byte_offset..end)
                .ok_or(GltfError::InvalidBufferView(bv_idx))?
        } else {
            return Err(GltfError::InvalidImage {
                index: img_idx,
                reason: "image has neither uri nor bufferView".to_string(),
            });
        };
        let decoded = decode_image_bytes(
            img_idx,
            img_bytes,
            is_srgb_tex[ti],
            wrap_u,
            wrap_v,
            &mut total_decoded_bytes,
        )?;
        textures.push(decoded);
    }

    // 3. Materials (both flat Material and typed MaterialGraph connected to textures).
    let requires_transform = raw
        .extensions_required
        .iter()
        .any(|ext| ext == "KHR_texture_transform");
    let materials = raw
        .materials
        .iter()
        .enumerate()
        .map(|(idx, rm)| build_material(idx, rm, textures.len(), requires_transform))
        .collect::<Result<Vec<_>, _>>()?;

    // 4. Meshes & primitives with cumulative vertex/index/triangle budgets.
    let reader = AccessorReader {
        accessors: &raw.accessors,
        buffer_views: &raw.buffer_views,
        buffers,
    };
    let mut prim_count = 0usize;
    let mut tri_count = 0usize;
    let mut total_verts = 0usize;
    let mut total_indices = 0usize;
    let mut meshes = Vec::with_capacity(raw.meshes.len());
    for (m_idx, rm) in raw.meshes.iter().enumerate() {
        let mut prims = Vec::with_capacity(rm.primitives.len());
        for rp in &rm.primitives {
            prim_count += 1;
            if prim_count > MAX_PRIMITIVES {
                return Err(GltfError::LimitExceeded("primitive count exceeds limit"));
            }
            let mode = rp.mode.unwrap_or(MODE_TRIANGLES);
            if mode != MODE_TRIANGLES {
                return Err(GltfError::UnsupportedPrimitiveMode(mode));
            }
            let Some(&pos_acc) = rp.attributes.get("POSITION") else {
                continue;
            };
            let pos = reader.read_vec3(pos_acc)?;
            total_verts = total_verts
                .checked_add(pos.len())
                .ok_or(GltfError::LimitExceeded("vertex count overflow"))?;
            if total_verts > MAX_TOTAL_VERTICES {
                return Err(GltfError::LimitExceeded(
                    "cumulative vertex count exceeds limit",
                ));
            }
            let nrm = match rp.attributes.get("NORMAL") {
                Some(&acc) => reader.read_vec3(acc)?,
                None => Vec::new(),
            };
            let uv = match rp.attributes.get("TEXCOORD_0") {
                Some(&acc) => reader.read_vec2(acc)?,
                None => Vec::new(),
            };
            let uv1 = match rp.attributes.get("TEXCOORD_1") {
                Some(&acc) => reader.read_vec2(acc)?,
                None => Vec::new(),
            };
            let color = match rp.attributes.get("COLOR_0") {
                Some(&acc) => reader.read_color(acc)?,
                None => Vec::new(),
            };
            let tangent = match rp.attributes.get("TANGENT") {
                Some(&acc) => reader.read_vec4(acc)?,
                None => Vec::new(),
            };
            let indices = match rp.indices {
                Some(acc) => reader.read_indices(acc)?,
                None => (0..pos.len() as u32).collect(),
            };
            total_indices = total_indices
                .checked_add(indices.len())
                .ok_or(GltfError::LimitExceeded("index count overflow"))?;
            if total_indices > MAX_TOTAL_INDICES {
                return Err(GltfError::LimitExceeded(
                    "cumulative index count exceeds limit",
                ));
            }

            let vertex_count = pos.len();
            let mut mesh_data = MeshData {
                pos,
                nrm: if nrm.len() == vertex_count {
                    nrm
                } else {
                    vec![v3(0.0, 1.0, 0.0); vertex_count]
                },
                uv: if uv.len() == vertex_count {
                    uv
                } else {
                    Vec::new()
                },
                uv1: if uv1.len() == vertex_count {
                    uv1
                } else {
                    Vec::new()
                },
                color: if color.len() == vertex_count {
                    color
                } else {
                    Vec::new()
                },
                tangent: if tangent.len() == vertex_count {
                    tangent
                } else {
                    Vec::new()
                },
                tris: Vec::new(),
            };

            let tris_in_prim = indices.len() / 3;
            tri_count += tris_in_prim;
            if tri_count > MAX_TRIANGLES {
                return Err(GltfError::LimitExceeded("triangle count exceeds limit"));
            }
            for &[a, b, c] in indices.as_chunks::<3>().0 {
                if (a as usize) >= mesh_data.pos.len()
                    || (b as usize) >= mesh_data.pos.len()
                    || (c as usize) >= mesh_data.pos.len()
                {
                    return Err(GltfError::InvalidReference(format!(
                        "mesh {m_idx} triangle index out of bounds"
                    )));
                }
                mesh_data.tri(a, b, c, 0);
            }
            if !rp.attributes.contains_key("NORMAL") {
                compute_flat_normals(&mut mesh_data);
            }
            if mesh_data.tangent.is_empty() {
                mesh_data.compute_tangents_on(normal_set(&materials, rp.material));
            }

            let skin_vertices = match (
                rp.attributes.get("JOINTS_0"),
                rp.attributes.get("WEIGHTS_0"),
            ) {
                (Some(&j_acc), Some(&w_acc)) => {
                    let joints = reader.read_joints(j_acc)?;
                    let weights = reader.read_vec4(w_acc)?;
                    joints
                        .into_iter()
                        .zip(weights)
                        .map(|(joints, weights)| SkinVertex { joints, weights })
                        .collect()
                }
                _ => Vec::new(),
            };

            let mut morph_targets = Vec::with_capacity(rp.targets.len());
            for (t_idx, target_map) in rp.targets.iter().enumerate() {
                let pos_deltas = match target_map.get("POSITION") {
                    Some(&acc) => reader.read_vec3(acc)?,
                    None => vec![V3::ZERO; mesh_data.pos.len()],
                };
                let nrm_deltas = match target_map.get("NORMAL") {
                    Some(&acc) => reader.read_vec3(acc)?,
                    None => Vec::new(),
                };
                total_decoded_bytes = total_decoded_bytes
                    .checked_add((pos_deltas.len() + nrm_deltas.len()) * std::mem::size_of::<V3>())
                    .ok_or(GltfError::LimitExceeded("morph target memory overflow"))?;
                if total_decoded_bytes > MAX_TOTAL_ASSET_BYTES {
                    return Err(GltfError::LimitExceeded(
                        "cumulative asset memory exceeds 1 GiB cap",
                    ));
                }
                morph_targets.push(MorphTarget {
                    name: format!("target_{t_idx}"),
                    pos_deltas,
                    nrm_deltas,
                });
            }

            prims.push(GltfPrimitive {
                mesh: mesh_data,
                material_index: rp.material,
                skin_vertices,
                morph_targets,
                default_morph_weights: rm.weights.clone(),
            });
        }
        meshes.push(GltfMesh {
            name: rm.name.clone().unwrap_or_else(|| format!("mesh_{m_idx}")),
            primitives: prims,
        });
    }

    // 5. Skins -> Skeletons + original node index mapping (preserves non-joint ancestors).
    let mut skins = Vec::with_capacity(raw.skins.len());
    let mut skin_joint_nodes = Vec::with_capacity(raw.skins.len());
    let mut skin_inverse_binds = Vec::with_capacity(raw.skins.len());
    for rs in &raw.skins {
        // Joints are distinct nodes, so a longer list is not a skeleton.
        if rs.joints.len() > MAX_NODES {
            return Err(GltfError::LimitExceeded("skin joint count exceeds limit"));
        }
        let inv_binds = match rs.inverse_bind_matrices {
            Some(acc) => reader.read_mat4(acc)?,
            None => vec![mat4_identity(); rs.joints.len()],
        };
        let mut node_to_joint = BTreeMap::new();
        for (ji, &ni) in rs.joints.iter().enumerate() {
            if ni >= nodes.len() {
                return Err(GltfError::InvalidReference(format!(
                    "skin references missing joint node {ni}"
                )));
            }
            node_to_joint.insert(ni, ji);
        }
        let joints = rs
            .joints
            .iter()
            .enumerate()
            .map(|(ji, &ni)| {
                let n = &nodes[ni];
                let parent = n.parent.and_then(|p| node_to_joint.get(&p).copied());
                Joint {
                    name: n.name.clone(),
                    parent,
                    local_rest: n.local_rest,
                    inverse_bind: inv_binds.get(ji).copied().unwrap_or_else(mat4_identity),
                }
            })
            .collect();
        let ib_padded = (0..rs.joints.len())
            .map(|ji| inv_binds.get(ji).copied().unwrap_or_else(mat4_identity))
            .collect();
        skins.push(Skeleton { joints });
        skin_joint_nodes.push(rs.joints.clone());
        skin_inverse_binds.push(ib_padded);
    }

    // Validate that every active vertex JOINTS_0 reference points to a valid joint in the
    // bound skin instead of silently clamping out-of-range indices during skinning.
    for (ni, node) in nodes.iter().enumerate() {
        let (Some(mi), Some(si)) = (node.mesh, node.skin) else {
            continue;
        };
        let skin = skins.get(si).ok_or_else(|| {
            GltfError::InvalidReference(format!("node {ni} references missing skin {si}"))
        })?;
        let joint_count = skin.joints.len();
        let mesh = meshes.get(mi).ok_or_else(|| {
            GltfError::InvalidReference(format!("node {ni} references missing mesh {mi}"))
        })?;
        for (pi, prim) in mesh.primitives.iter().enumerate() {
            for (vi, sv) in prim.skin_vertices.iter().enumerate() {
                for k in 0..4 {
                    if sv.weights[k] > 0.0 && (sv.joints[k] as usize) >= joint_count {
                        return Err(GltfError::InvalidReference(format!(
                            "node {ni} mesh {mi} prim {pi} vertex {vi} joint index {} out of range (skin {si} has {joint_count} joints)",
                            sv.joints[k]
                        )));
                    }
                }
            }
        }
    }

    // 6. Animations -> AnimationClips keyed by stable TargetId::Node(node_idx).
    let mut animations = Vec::with_capacity(raw.animations.len());
    for (a_idx, ra) in raw.animations.iter().enumerate() {
        let mut tracks_map: BTreeMap<usize, TransformTrack> = BTreeMap::new();
        let mut duration = 0.0_f32;
        for ch in &ra.channels {
            let Some(node_idx) = ch.target.node else {
                continue;
            };
            if node_idx >= nodes.len() {
                return Err(GltfError::InvalidReference(format!(
                    "animation {a_idx} references missing node {node_idx}"
                )));
            }
            let sampler = ra.samplers.get(ch.sampler).ok_or_else(|| {
                GltfError::InvalidReference(format!(
                    "animation {a_idx} references missing sampler {}",
                    ch.sampler
                ))
            })?;
            let times = reader.read_scalars(sampler.input)?;
            validate_keyframe_times(&times).map_err(|reason| GltfError::InvalidAnimation {
                index: a_idx,
                reason: reason.to_string(),
            })?;
            if let Some(&last_t) = times.last() {
                duration = duration.max(last_t);
            }
            let interpolation = match sampler.interpolation.as_deref() {
                Some("STEP") => Interpolation::Step,
                Some("CUBICSPLINE") => Interpolation::CubicSpline,
                _ => Interpolation::Linear,
            };
            let expected_keys = if interpolation == Interpolation::CubicSpline {
                times.len().checked_mul(3).unwrap_or(0)
            } else {
                times.len()
            };
            let entry = tracks_map
                .entry(node_idx)
                .or_insert_with(|| TransformTrack::new(TargetId::Node(node_idx)));
            match ch.target.path.as_str() {
                "translation" => {
                    let values = reader.read_vec3(sampler.output)?;
                    if values.len() != expected_keys {
                        return Err(GltfError::InvalidAnimation {
                            index: a_idx,
                            reason: format!(
                                "translation count {} != expected {expected_keys}",
                                values.len()
                            ),
                        });
                    }
                    entry.translation = Some(KeyframeCurve {
                        times,
                        values,
                        interpolation,
                    });
                }
                "rotation" => {
                    // Keep raw unnormalized `[x, y, z, w]` so CUBICSPLINE tangents are intact.
                    let values = reader.read_vec4(sampler.output)?;
                    if values.len() != expected_keys {
                        return Err(GltfError::InvalidAnimation {
                            index: a_idx,
                            reason: format!(
                                "rotation count {} != expected {expected_keys}",
                                values.len()
                            ),
                        });
                    }
                    entry.rotation = Some(QuatCurve {
                        times,
                        values,
                        interpolation,
                    });
                }
                "scale" => {
                    let values = reader.read_vec3(sampler.output)?;
                    if values.len() != expected_keys {
                        return Err(GltfError::InvalidAnimation {
                            index: a_idx,
                            reason: format!(
                                "scale count {} != expected {expected_keys}",
                                values.len()
                            ),
                        });
                    }
                    entry.scale = Some(KeyframeCurve {
                        times,
                        values,
                        interpolation,
                    });
                }
                "weights" => {
                    let values = reader.read_scalars(sampler.output)?;
                    if expected_keys == 0 || values.len() % expected_keys != 0 {
                        return Err(GltfError::InvalidAnimation {
                            index: a_idx,
                            reason: "weights output length is not a multiple of key count"
                                .to_string(),
                        });
                    }
                    let target_count = values.len().checked_div(expected_keys).unwrap_or(0);
                    entry.weights = Some(MorphWeightCurve {
                        times,
                        target_count,
                        values,
                        interpolation,
                    });
                }
                _ => {}
            }
        }
        animations.push(AnimationClip {
            name: ra.name.clone().unwrap_or_else(|| format!("clip_{a_idx}")),
            duration,
            tracks: tracks_map.into_values().collect(),
        });
    }

    Ok(GltfAsset {
        nodes,
        topo_order,
        roots,
        meshes,
        materials,
        textures,
        skins,
        skin_joint_nodes,
        skin_inverse_binds,
        animations,
        lights,
    })
}

fn build_material(
    idx: usize,
    rm: &RawMaterial,
    texture_count: usize,
    requires_transform: bool,
) -> Result<GltfMaterial, GltfError> {
    let pbr = rm.pbr.as_ref();
    let bc = pbr.and_then(|p| p.base_color_factor).unwrap_or([1.0; 4]);
    let base_color = v3(bc[0], bc[1], bc[2]);
    let metallic = pbr
        .and_then(|p| p.metallic_factor)
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);
    let roughness_factor = pbr
        .and_then(|p| p.roughness_factor)
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);
    let roughness = roughness_factor.max(0.02);
    // An unlit material shows its base colour and ignores everything about lighting.
    let unlit = rm.extensions.unlit.is_some();
    let ef = rm.emissive_factor.unwrap_or([0.0, 0.0, 0.0]);
    let strength = rm
        .extensions
        .emissive_strength
        .as_ref()
        .and_then(|e| e.strength)
        .filter(|s| s.is_finite() && *s >= 0.0)
        .unwrap_or(1.0);
    let emissive = if unlit {
        V3::ZERO
    } else {
        v3(ef[0], ef[1], ef[2]) * strength
    };
    let name = rm.name.clone().unwrap_or_else(|| format!("material_{idx}"));

    let bc_tex = pbr
        .and_then(|p| p.base_color_texture.as_ref())
        .map(|t| t.index);
    let mr_tex = pbr
        .and_then(|p| p.metallic_roughness_texture.as_ref())
        .map(|t| t.index);
    let occ_tex = rm.occlusion_texture.as_ref().map(|t| t.index);
    let occ_strength = rm.occlusion_texture.as_ref().map_or(1.0, |t| t.strength);
    let nrm_tex = rm.normal_texture.as_ref().map(|t| t.index);
    let nrm_scale = rm.normal_texture.as_ref().map_or(1.0, |t| t.scale);
    let em_tex = rm
        .emissive_texture
        .as_ref()
        .filter(|_| !unlit)
        .map(|t| t.index);
    let alpha_mode = match rm.alpha_mode.as_deref() {
        Some("MASK") => AlphaMode::Mask {
            cutoff: rm.alpha_cutoff.unwrap_or(0.5).clamp(0.0, 1.0),
        },
        Some("BLEND") => AlphaMode::Blend,
        _ => AlphaMode::Opaque,
    };

    for (label, opt) in [
        ("baseColorTexture", bc_tex),
        ("metallicRoughnessTexture", mr_tex),
        ("occlusionTexture", occ_tex),
        ("normalTexture", nrm_tex),
        ("emissiveTexture", em_tex),
    ] {
        if let Some(ti) = opt {
            if ti >= texture_count {
                return Err(GltfError::InvalidReference(format!(
                    "material {idx} {label} references missing texture {ti}"
                )));
            }
        }
    }

    let info = |t: Option<&RawTextureInfo>| match t {
        Some(t) => placement_of(t.tex_coord, &t.extensions, requires_transform),
        None => Ok((UvTransform::IDENTITY, 0)),
    };
    let bc_place = info(pbr.and_then(|p| p.base_color_texture.as_ref()))?;
    let mr_place = info(pbr.and_then(|p| p.metallic_roughness_texture.as_ref()))?;
    let nrm_place = match &rm.normal_texture {
        Some(t) => placement_of(t.tex_coord, &t.extensions, requires_transform)?,
        None => (UvTransform::IDENTITY, 0),
    };
    let em_place = info(rm.emissive_texture.as_ref())?;

    let mut graph = MaterialGraph::new(name.clone());
    let sets = [
        graph.push(MaterialNode::TexCoord),
        graph.push(MaterialNode::TexCoord1),
    ];
    let mut placed = |(transform, set): (UvTransform, u32)| {
        let uv = sets[usize::from(set == 1)];
        if transform == UvTransform::IDENTITY {
            uv
        } else {
            graph.push(MaterialNode::TransformUv { uv, transform })
        }
    };
    let (bc_uv, mr_uv, nrm_uv, em_uv) = (
        placed(bc_place),
        placed(mr_place),
        placed(nrm_place),
        placed(em_place),
    );
    let factor_c = graph.push(MaterialNode::ConstantColor(base_color));
    let n_bc = match bc_tex {
        Some(ti) => {
            let tex = graph.push(MaterialNode::ImageTexture {
                texture: ti,
                uv: Some(bc_uv),
            });
            graph.push(MaterialNode::MultiplyColor {
                a: tex,
                b: factor_c,
            })
        }
        None => factor_c,
    };
    // A factor scales its texture channel, or stands alone without a texture.
    let mut scalar = |factor: f32, channel: ColorChannel| {
        let factor = graph.push(MaterialNode::ConstantFloat(factor));
        match mr_tex {
            Some(ti) => {
                let texel = graph.push(MaterialNode::ChannelSelect {
                    texture: ti,
                    channel,
                    uv: Some(mr_uv),
                });
                graph.push(MaterialNode::MultiplyFloat {
                    a: texel,
                    b: factor,
                })
            }
            None => factor,
        }
    };
    let n_r = scalar(roughness_factor, ColorChannel::G);
    let n_m = scalar(metallic, ColorChannel::B);
    let em_factor = graph.push(MaterialNode::ConstantColor(emissive));
    let n_e = match em_tex {
        Some(ti) => {
            let tex = graph.push(MaterialNode::ImageTexture {
                texture: ti,
                uv: Some(em_uv),
            });
            graph.push(MaterialNode::MultiplyColor {
                a: tex,
                b: em_factor,
            })
        }
        None => em_factor,
    };
    let glass = if unlit {
        glass_of(&RawMaterialExtensions::default())
    } else {
        glass_of(&rm.extensions)
    };
    let n_normal = nrm_tex.filter(|_| !unlit).map(|ti| {
        graph.push(MaterialNode::NormalMap {
            texture: ti,
            strength: nrm_scale,
            uv: Some(nrm_uv),
        })
    });
    let out = graph.push(MaterialNode::PrincipledBsdf {
        base_color: n_bc,
        roughness: n_r,
        metallic: Some(n_m),
        emission: Some(n_e),
        normal: n_normal,
        sheen: 0.0,
        sss: 0.0,
        sss_radius: 0.0,
        transmission: glass.transmission,
        ior: glass.ior,
    });
    graph.set_output(out);
    let cutoff = match alpha_mode {
        AlphaMode::Opaque => None,
        AlphaMode::Mask { cutoff } => Some(Some(cutoff)),
        AlphaMode::Blend => Some(None),
    };
    if let Some(cutoff) = cutoff {
        graph.cutout = Some(AlphaCutout {
            cutoff,
            factor: bc[3],
            texture: bc_tex,
            transform: bc_place.0,
            uv_set: bc_place.1,
        });
    }

    let flat = Material {
        base: base_color,
        roughness,
        f0: ((glass.ior - 1.0) / (glass.ior + 1.0)).powi(2),
        metallic,
        transmission: glass.transmission,
        ior: glass.ior,
        absorption: glass.absorption,
        dispersion: glass.dispersion,
        thin_walled: glass.thin_walled,
        unlit,
        glow: 0.0,
        grain: 0.0,
        sheen: 0.0,
        sss: 0.0,
        sss_radius: 0.0,
    };

    Ok(GltfMaterial {
        name,
        base_color,
        metallic,
        roughness,
        emissive,
        base_color_texture: bc_tex,
        metallic_roughness_texture: mr_tex,
        occlusion_texture: occ_tex,
        occlusion_strength: occ_strength,
        normal_texture: nrm_tex,
        normal_scale: nrm_scale,
        emissive_texture: em_tex,
        alpha_mode,
        double_sided: rm.double_sided,
        flat,
        graph,
    })
}

/// The coordinate set that the normal map of a primitive's material is read on.
fn normal_set(materials: &[GltfMaterial], material: Option<usize>) -> u32 {
    material
        .and_then(|i| materials.get(i))
        .map_or(0, |m| m.graph.normal_uv_set())
}

/// Decomposes a column-major 4×4 matrix into TRS while preserving signed (mirrored) scale.
fn decompose_mat4(m: &[f32; 16]) -> TrsPose {
    let translation = v3(m[12], m[13], m[14]);
    let c0 = v3(m[0], m[1], m[2]);
    let c1 = v3(m[4], m[5], m[6]);
    let c2 = v3(m[8], m[9], m[10]);
    let mut sx = c0.len().max(1e-6);
    let sy = c1.len().max(1e-6);
    let sz = c2.len().max(1e-6);
    // Preserve handedness: negative determinant mirrors one scale axis so R remains proper SO(3).
    let det = c0.dot(c1.cross(c2));
    if det < 0.0 {
        sx = -sx;
    }
    let (r00, r01, r02) = (m[0] / sx, m[4] / sy, m[8] / sz);
    let (r10, r11, r12) = (m[1] / sx, m[5] / sy, m[9] / sz);
    let (r20, r21, r22) = (m[2] / sx, m[6] / sy, m[10] / sz);
    let trace = r00 + r11 + r22;
    let rotation = if trace > 0.0 {
        let s = libm::sqrtf(trace + 1.0) * 2.0;
        Quat::from_xyzw((r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, 0.25 * s)
    } else if r00 > r11 && r00 > r22 {
        let s = libm::sqrtf(1.0 + r00 - r11 - r22) * 2.0;
        Quat::from_xyzw(0.25 * s, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s)
    } else if r11 > r22 {
        let s = libm::sqrtf(1.0 + r11 - r00 - r22) * 2.0;
        Quat::from_xyzw((r01 + r10) / s, 0.25 * s, (r12 + r21) / s, (r02 - r20) / s)
    } else {
        let s = libm::sqrtf(1.0 + r22 - r00 - r11) * 2.0;
        Quat::from_xyzw((r02 + r20) / s, (r12 + r21) / s, 0.25 * s, (r10 - r01) / s)
    };
    TrsPose {
        translation,
        rotation,
        scale: v3(sx, sy, sz),
    }
}

fn compute_flat_normals(mesh: &mut MeshData) {
    let mut acc = vec![V3::ZERO; mesh.pos.len()];
    for &(tri, _) in &mesh.tris {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let n = (mesh.pos[b] - mesh.pos[a]).cross(mesh.pos[c] - mesh.pos[a]);
        acc[a] += n;
        acc[b] += n;
        acc[c] += n;
    }
    mesh.nrm = acc
        .into_iter()
        .map(|n| {
            if n.len() > 1e-8 {
                n.norm()
            } else {
                v3(0.0, 1.0, 0.0)
            }
        })
        .collect();
}

/// Converts a glTF `+Y`-up point/vector into the raytracer's `+Z`-up right-handed frame:
/// `(x, y, z) -> (x, -z, y)`.
#[inline]
fn y_up_to_z_up(v: V3) -> V3 {
    v3(v.x, -v.z, v.y)
}

/// Converts a column-major glTF `+Y`-up 4×4 matrix into a raytracer `+Z`-up [`Affine`]:
/// `B * M`, where `B(x, y, z) = (x, -z, y)`.
#[inline]
fn mat4_to_z_up_affine(m: &[f32; 16]) -> Affine {
    Affine {
        c0: y_up_to_z_up(v3(m[0], m[1], m[2])),
        c1: y_up_to_z_up(v3(m[4], m[5], m[6])),
        c2: y_up_to_z_up(v3(m[8], m[9], m[10])),
        t: y_up_to_z_up(v3(m[12], m[13], m[14])),
    }
}

fn default_material() -> Material {
    Material {
        base: v3(0.78, 0.78, 0.80),
        roughness: 0.45,
        f0: 0.04,
        glow: 0.0,
        grain: 0.0,
        sheen: 0.0,
        sss: 0.0,
        sss_radius: 0.0,
        ..Material::default()
    }
}

impl GltfAsset {
    /// Returns all node indices reachable from `self.roots` (the active scene).
    pub fn reachable_nodes(&self) -> Vec<usize> {
        let mut seen = vec![false; self.nodes.len()];
        let mut stack = self.roots.clone();
        let mut out = Vec::new();
        while let Some(ni) = stack.pop() {
            if ni >= self.nodes.len() || seen[ni] {
                continue;
            }
            seen[ni] = true;
            out.push(ni);
            for &c in &self.nodes[ni].children {
                if !seen[c] {
                    stack.push(c);
                }
            }
        }
        out
    }

    /// Evaluates world matrices (in glTF `+Y`-up space) iteratively in topological order.
    /// Applies sparse animation channels onto each node's `local_rest` so rotation-only
    /// animations preserve rest translation and scale.
    pub fn evaluate_world_matrices(&self, sample: Option<&ClipSample>) -> Vec<[f32; 16]> {
        let n = self.nodes.len();
        let mut globals = vec![mat4_identity(); n];
        for &idx in &self.topo_order {
            let node = &self.nodes[idx];
            let pose = match sample.and_then(|s| s.poses.get(&TargetId::Node(idx))) {
                Some(sparse) => sparse.apply_onto(node.local_rest),
                None => node.local_rest,
            };
            let lm = pose.to_mat4();
            globals[idx] = match node.parent {
                Some(p) if p < n && p != idx => mat4_mul(&globals[p], &lm),
                _ => lm,
            };
        }
        globals
    }

    fn pose(&self, clip: Option<usize>, time_s: f32) -> Posed {
        let sample = clip
            .and_then(|i| self.animations.get(i))
            .map(|c| c.sample_at(time_s, true));
        Posed {
            globals: self.evaluate_world_matrices(sample.as_ref()),
            skins: vec![OnceCell::new(); self.skin_joint_nodes.len()],
            sample,
        }
    }

    /// Morph weights of node `ni`'s primitive: the clip's when it animates them.
    fn morph_weights<'a>(ni: usize, prim: &'a GltfPrimitive, posed: &'a Posed) -> &'a [f32] {
        posed
            .sample
            .as_ref()
            .and_then(|s| s.morph_weights.get(&TargetId::Node(ni)))
            .map_or(&prim.default_morph_weights, Vec::as_slice)
    }

    /// The skin that moves node `ni`'s primitive.
    fn skin_of(&self, ni: usize, prim: &GltfPrimitive) -> Option<usize> {
        let si = self.nodes[ni].skin?;
        let known = si < self.skin_joint_nodes.len() && si < self.skin_inverse_binds.len();
        (known && !prim.skin_vertices.is_empty()).then_some(si)
    }

    /// Whether morph targets or a skin move the primitive's vertices among themselves, so that
    /// the node's matrix alone does not place it.
    fn is_deformed(&self, ni: usize, prim: &GltfPrimitive, posed: &Posed) -> bool {
        let morphed =
            !prim.morph_targets.is_empty() && !Self::morph_weights(ni, prim, posed).is_empty();
        morphed || self.skin_of(ni, prim).is_some()
    }

    /// Positions and normals of a deformed primitive in glTF (`+Y`-up) world space: morphed,
    /// then skinned, or moved by the node's matrix when it has no skin.
    fn deform(&self, ni: usize, prim: &GltfPrimitive, posed: &Posed) -> (Vec<V3>, Vec<V3>) {
        let mut pos = prim.mesh.pos.clone();
        let mut nrm = prim.mesh.nrm.clone();
        let weights = Self::morph_weights(ni, prim, posed);
        if !prim.morph_targets.is_empty() && !weights.is_empty() {
            (pos, nrm) = apply_morph_targets(&pos, &nrm, &prim.morph_targets, weights);
        }
        if let Some(si) = self.skin_of(ni, prim) {
            // Full scene-graph skinning matrices (preserves non-joint intermediate ancestors).
            // Once per skin: a mesh may have thousands of primitives.
            let mats = posed.skins[si].get_or_init(|| {
                self.skin_joint_nodes[si]
                    .iter()
                    .zip(&self.skin_inverse_binds[si])
                    .map(|(&joint, inverse)| mat4_mul(&posed.globals[joint], inverse))
                    .collect()
            });
            (pos, nrm) = apply_skinning(&pos, &nrm, &prim.skin_vertices, mats);
        } else {
            let world = posed.globals[ni];
            for p in &mut pos {
                *p = mat4_transform_point(&world, *p);
            }
            for n in &mut nrm {
                *n = mat4_inverse_transpose_vector(&world, *n);
            }
        }
        (pos, nrm)
    }

    /// Computes world-space `(min, max)` bounds in `+Z`-up space for nodes reachable from the
    /// active scene, as posed by the clip: morph targets and skins included.
    pub fn world_bounds_z_up(&self, clip: Option<usize>, time_s: f32) -> (V3, V3) {
        let posed = self.pose(clip, time_s);
        let mut lo = v3(f32::MAX, f32::MAX, f32::MAX);
        let mut hi = v3(f32::MIN, f32::MIN, f32::MIN);
        for ni in self.reachable_nodes() {
            let node = &self.nodes[ni];
            let Some(mi) = node.mesh else { continue };
            let Some(mesh) = self.meshes.get(mi) else {
                continue;
            };
            for prim in &mesh.primitives {
                let mut hold = |p: V3| {
                    let p = y_up_to_z_up(p);
                    lo = lo.min(p);
                    hi = hi.max(p);
                };
                if self.is_deformed(ni, prim, &posed) {
                    let (pos, _) = self.deform(ni, prim, &posed);
                    pos.into_iter().for_each(&mut hold);
                } else {
                    let world = posed.globals[ni];
                    for &p in &prim.mesh.pos {
                        hold(mat4_transform_point(&world, p));
                    }
                }
            }
        }
        if lo.x > hi.x {
            (v3(-0.5, -0.5, 0.0), v3(0.5, 0.5, 1.0))
        } else {
            (lo, hi)
        }
    }

    /// Computes a framing [`Camera`] pointing at the asset's bounding box in `+Z`-up space.
    pub fn default_camera(&self) -> Camera {
        self.framing_camera(None)
    }

    /// [`Self::default_camera`] for the first frame of a clip, which may place the model away
    /// from its rest pose.
    pub fn framing_camera(&self, clip: Option<usize>) -> Camera {
        let (center, radius) = framing(self.world_bounds_z_up(clip, 0.0));
        let dist = radius * 3.0;
        Camera {
            eye: center + v3(dist * 0.65, -dist * 0.9, dist * 0.45),
            target: center,
            up: v3(0.0, 0.0, 1.0),
            fov: 38.0,
            aperture: 0.0,
            focus: dist,
        }
    }

    /// Builds a renderable ray-traced [`Scene`] in `+Z`-up space from the active scene roots:
    /// - Only nodes reachable from `self.roots` are instantiated.
    /// - Rigid primitives share mesh handles (`BTreeMap<(mesh_idx, prim_idx), mesh_id>`).
    /// - Skinned primitives use full scene-graph `globals[joint_node_idx] * inverse_bind[ji]`,
    ///   preserving intermediate non-joint ancestor transforms.
    /// - Decoded [`TextureImage`]s and validated [`MaterialGraph`]s are attached directly to
    ///   `Scene` so the CPU path tracer evaluates UVs, textures, normal maps and emission.
    pub fn build_scene(&self, clip: Option<usize>, time_s: f32) -> Result<Scene, GltfError> {
        let posed = self.pose(clip, time_s);

        let mut builder = SceneBuilder::new();
        for tex in &self.textures {
            builder.add_shared_texture(Arc::clone(tex));
        }
        let mut graph_ids: Vec<Option<usize>> = Vec::with_capacity(self.materials.len());
        for mat in &self.materials {
            if mat.graph.validate(self.textures.len()).is_ok() {
                graph_ids.push(Some(builder.add_material_graph(mat.graph.clone())));
            } else {
                graph_ids.push(None);
            }
        }

        let mut shared_meshes: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut eval_verts = 0usize;
        let mut eval_tris = 0usize;
        let mut eval_bytes = 0usize;

        let mut lit = 0usize;
        for ni in self.reachable_nodes() {
            let node = &self.nodes[ni];
            let light = node.light.and_then(|l| self.lights.get(l));
            if let Some(light) = light.and_then(|l| placed_light(l, &posed.globals[ni])) {
                lit += 1;
                if lit > MAX_LIGHTS {
                    return Err(GltfError::LimitExceeded("light count exceeds limit"));
                }
                builder.light(light);
            }
            let Some(mi) = node.mesh else { continue };
            let mesh = self.meshes.get(mi).ok_or_else(|| {
                GltfError::InvalidReference(format!("node {ni} references missing mesh {mi}"))
            })?;
            let world = posed.globals[ni];
            let first_part = builder.next_instance();

            for (pi, prim) in mesh.primitives.iter().enumerate() {
                let mat = prim
                    .material_index
                    .and_then(|idx| self.materials.get(idx))
                    .map_or_else(default_material, |m| m.flat);
                let g_opt = prim
                    .material_index
                    .and_then(|idx| graph_ids.get(idx).copied())
                    .flatten();
                let mat_graphs = if g_opt.is_some() {
                    vec![g_opt]
                } else {
                    Vec::new()
                };

                if !self.is_deformed(ni, prim, &posed) {
                    // Shared mesh instancing for rigid primitives.
                    let mesh_id = *shared_meshes.entry((mi, pi)).or_insert_with(|| {
                        let mut data = prim.mesh.clone();
                        if data.tangent.is_empty() {
                            data.compute_tangents_on(normal_set(
                                &self.materials,
                                prim.material_index,
                            ));
                        }
                        builder.mesh(data)
                    });
                    let to_world = mat4_to_z_up_affine(&world);
                    builder.instance_with_graphs(
                        format!("{}_prim_{pi}", node.name),
                        mesh_id,
                        to_world,
                        vec![mat],
                        mat_graphs,
                    );
                } else {
                    // Deformed primitive (morph + skinning): enforce cumulative evaluated budget.
                    eval_verts = eval_verts
                        .checked_add(prim.mesh.pos.len())
                        .ok_or(GltfError::LimitExceeded("evaluated vertex count overflow"))?;
                    eval_tris = eval_tris.checked_add(prim.mesh.tris.len()).ok_or(
                        GltfError::LimitExceeded("evaluated triangle count overflow"),
                    )?;
                    let prim_bytes = prim
                        .mesh
                        .pos
                        .len()
                        .saturating_mul(std::mem::size_of::<V3>() * 2 + 48)
                        .saturating_add(prim.mesh.tris.len().saturating_mul(16));
                    eval_bytes = eval_bytes
                        .checked_add(prim_bytes)
                        .ok_or(GltfError::LimitExceeded("evaluated scene memory overflow"))?;
                    if eval_verts > MAX_EVALUATED_VERTICES
                        || eval_tris > MAX_EVALUATED_TRIANGLES
                        || eval_bytes > MAX_EVALUATED_BYTES
                    {
                        return Err(GltfError::LimitExceeded(
                            "evaluated deformed scene exceeds budget",
                        ));
                    }
                    let (mut pos, mut nrm) = self.deform(ni, prim, &posed);
                    for p in &mut pos {
                        *p = y_up_to_z_up(*p);
                    }
                    for n in &mut nrm {
                        *n = y_up_to_z_up(*n).norm();
                    }
                    let mut data = MeshData {
                        pos,
                        nrm,
                        uv: prim.mesh.uv.clone(),
                        uv1: prim.mesh.uv1.clone(),
                        color: prim.mesh.color.clone(),
                        tangent: Vec::new(),
                        tris: prim.mesh.tris.clone(),
                    };
                    data.compute_tangents_on(normal_set(&self.materials, prim.material_index));
                    let mesh_id = builder.mesh(data);
                    builder.instance_with_graphs(
                        format!("{}_prim_{pi}", node.name),
                        mesh_id,
                        Affine::srt(1.0, 0.0, 0.0, 0.0, V3::ZERO),
                        vec![mat],
                        mat_graphs,
                    );
                }
            }
            // A closed glass solid may be split between the primitives of its mesh.
            builder.join_solid(first_part);
        }

        // The floor is where the clip starts, so that an animation moves over it instead of
        // dragging it along, and the ramp across it is sized like the default view.
        let first_frame = self.world_bounds_z_up(clip, 0.0);
        let ramp = 0.15 / framing(first_frame).1;
        let ground = Ground {
            z: first_frame.0.z,
            material: Material {
                base: v3(0.24, 0.25, 0.28),
                roughness: 0.72,
                f0: 0.04,
                glow: 0.0,
                grain: 0.0,
                sheen: 0.0,
                sss: 0.0,
                sss_radius: 0.0,
                ..Material::default()
            },
            other: v3(0.16, 0.17, 0.20),
            gradient: v3(ramp, ramp, 0.0),
        };
        let env = Environment::new(
            v3(0.22, 0.27, 0.36),
            v3(0.45, 0.44, 0.42),
            vec![
                Softbox::new(v3(0.6, -0.7, 0.7), 0.35, 0.25, 0.0, v3(5.5, 5.2, 4.8)),
                Softbox::new(v3(-0.75, -0.35, 0.4), 0.4, 0.3, 0.0, v3(1.8, 2.1, 2.7)),
                Softbox::new(v3(0.1, 0.85, 0.5), 0.45, 0.2, 0.0, v3(2.8, 2.6, 2.4)),
            ],
        );
        Ok(builder.finish(ground, env))
    }
}

/// The asset posed at one time of a clip.
struct Posed {
    sample: Option<ClipSample>,
    /// World matrix of every node.
    globals: Vec<[f32; 16]>,
    /// Joint matrices of every skin, computed when a primitive first needs them.
    skins: Vec<OnceCell<Vec<[f32; 16]>>>,
}

/// Centre and radius of bounds, which the view and the ground are sized by. A model smaller
/// than a centimetre is framed as one.
fn framing((lo, hi): (V3, V3)) -> (V3, f32) {
    ((lo + hi) * 0.5, ((hi - lo).len() * 0.5).max(0.01))
}

struct AccessorReader<'a> {
    accessors: &'a [RawAccessor],
    buffer_views: &'a [RawBufferView],
    buffers: &'a [Vec<u8>],
}

impl<'a> AccessorReader<'a> {
    fn slice_info(
        &self,
        index: usize,
        expected_components: usize,
    ) -> Result<(&'a [u8], usize, usize, u32, bool, usize), GltfError> {
        let acc = self
            .accessors
            .get(index)
            .ok_or_else(|| GltfError::InvalidAccessor {
                index,
                reason: "index out of range".to_string(),
            })?;
        if acc.count > MAX_ACCESSOR_COUNT {
            return Err(GltfError::LimitExceeded("accessor count exceeds limit"));
        }
        let comps = match acc.kind.as_str() {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            other => {
                return Err(GltfError::InvalidAccessor {
                    index,
                    reason: format!("unsupported type {other}"),
                })
            }
        };
        if comps != expected_components {
            return Err(GltfError::InvalidAccessor {
                index,
                reason: format!("expected {expected_components} components, got {comps}"),
            });
        }
        let comp_bytes = match acc.component_type {
            COMP_I8 | COMP_U8 => 1,
            COMP_I16 | COMP_U16 => 2,
            COMP_U32 | COMP_F32 => 4,
            other => {
                return Err(GltfError::InvalidAccessor {
                    index,
                    reason: format!("unsupported componentType {other}"),
                })
            }
        };
        let bv_idx = acc.buffer_view.ok_or_else(|| GltfError::InvalidAccessor {
            index,
            reason: "sparse/missing bufferView unsupported".to_string(),
        })?;
        let bv = self
            .buffer_views
            .get(bv_idx)
            .ok_or(GltfError::InvalidBufferView(bv_idx))?;
        let buf = self
            .buffers
            .get(bv.buffer)
            .ok_or(GltfError::MissingBuffer(bv.buffer))?;
        let elem_bytes = comps * comp_bytes;
        let stride = bv.byte_stride.unwrap_or(elem_bytes);
        if stride < elem_bytes {
            return Err(GltfError::InvalidAccessor {
                index,
                reason: "bufferView stride smaller than element".to_string(),
            });
        }
        let start = bv.byte_offset.checked_add(acc.byte_offset).ok_or_else(|| {
            GltfError::InvalidAccessor {
                index,
                reason: "offset overflow".to_string(),
            }
        })?;
        let bv_end = bv
            .byte_offset
            .checked_add(bv.byte_length)
            .ok_or(GltfError::InvalidBufferView(bv_idx))?;
        if bv_end > buf.len() || start > bv_end {
            return Err(GltfError::InvalidBufferView(bv_idx));
        }
        if acc.count > 0 {
            let needed = (acc.count - 1)
                .checked_mul(stride)
                .and_then(|s| s.checked_add(elem_bytes))
                .ok_or_else(|| GltfError::InvalidAccessor {
                    index,
                    reason: "byte span overflow".to_string(),
                })?;
            if start.checked_add(needed).is_none_or(|end| end > bv_end) {
                return Err(GltfError::InvalidAccessor {
                    index,
                    reason: "accessor exceeds bufferView".to_string(),
                });
            }
        }
        Ok((
            &buf[start..bv_end],
            acc.count,
            stride,
            acc.component_type,
            acc.normalized,
            comp_bytes,
        ))
    }

    fn read_component_f32(slice: &[u8], comp_type: u32, normalized: bool) -> f32 {
        match comp_type {
            COMP_F32 => f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
            COMP_U8 => {
                let v = f32::from(slice[0]);
                if normalized {
                    v / 255.0
                } else {
                    v
                }
            }
            COMP_I8 => {
                let v = f32::from(slice[0] as i8);
                if normalized {
                    (v / 127.0).max(-1.0)
                } else {
                    v
                }
            }
            COMP_U16 => {
                let v = f32::from(u16::from_le_bytes([slice[0], slice[1]]));
                if normalized {
                    v / 65535.0
                } else {
                    v
                }
            }
            COMP_I16 => {
                let v = f32::from(i16::from_le_bytes([slice[0], slice[1]]));
                if normalized {
                    (v / 32767.0).max(-1.0)
                } else {
                    v
                }
            }
            COMP_U32 => u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as f32,
            _ => 0.0,
        }
    }

    fn resolve_buffer_slice(
        &self,
        bv_idx: usize,
        byte_offset: usize,
        count: usize,
        elem_bytes: usize,
        acc_index: usize,
    ) -> Result<(&'a [u8], usize), GltfError> {
        let bv = self
            .buffer_views
            .get(bv_idx)
            .ok_or(GltfError::InvalidBufferView(bv_idx))?;
        let buf = self
            .buffers
            .get(bv.buffer)
            .ok_or(GltfError::MissingBuffer(bv.buffer))?;
        let stride = bv.byte_stride.unwrap_or(elem_bytes);
        if stride < elem_bytes {
            return Err(GltfError::InvalidAccessor {
                index: acc_index,
                reason: "bufferView stride smaller than element".to_string(),
            });
        }
        let start =
            bv.byte_offset
                .checked_add(byte_offset)
                .ok_or_else(|| GltfError::InvalidAccessor {
                    index: acc_index,
                    reason: "offset overflow".to_string(),
                })?;
        let bv_end = bv
            .byte_offset
            .checked_add(bv.byte_length)
            .ok_or(GltfError::InvalidBufferView(bv_idx))?;
        if bv_end > buf.len() || start > bv_end {
            return Err(GltfError::InvalidBufferView(bv_idx));
        }
        if count > 0 {
            let needed = (count - 1)
                .checked_mul(stride)
                .and_then(|s| s.checked_add(elem_bytes))
                .ok_or_else(|| GltfError::InvalidAccessor {
                    index: acc_index,
                    reason: "byte span overflow".to_string(),
                })?;
            if start.checked_add(needed).is_none_or(|end| end > bv_end) {
                return Err(GltfError::InvalidAccessor {
                    index: acc_index,
                    reason: "accessor exceeds bufferView".to_string(),
                });
            }
        }
        Ok((&buf[start..bv_end], stride))
    }

    /// Reads an accessor's raw element bytes into a dense tightly-packed buffer when `sparse` is
    /// present (supports both base+sparse overrides and zero-initialized sparse-only accessors).
    fn materialize_sparse_f32s(
        &self,
        index: usize,
        expected_components: usize,
    ) -> Result<Vec<f32>, GltfError> {
        let acc = self
            .accessors
            .get(index)
            .ok_or_else(|| GltfError::InvalidAccessor {
                index,
                reason: "index out of range".to_string(),
            })?;
        if acc.count > MAX_ACCESSOR_COUNT {
            return Err(GltfError::LimitExceeded("accessor count exceeds limit"));
        }
        let comps = match acc.kind.as_str() {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            other => {
                return Err(GltfError::InvalidAccessor {
                    index,
                    reason: format!("unsupported type {other}"),
                })
            }
        };
        if comps != expected_components {
            return Err(GltfError::InvalidAccessor {
                index,
                reason: format!("expected {expected_components} components, got {comps}"),
            });
        }
        let comp_bytes = match acc.component_type {
            COMP_I8 | COMP_U8 => 1,
            COMP_I16 | COMP_U16 => 2,
            COMP_U32 | COMP_F32 => 4,
            other => {
                return Err(GltfError::InvalidAccessor {
                    index,
                    reason: format!("unsupported componentType {other}"),
                })
            }
        };
        let elem_bytes = comps * comp_bytes;
        let mut out = vec![0.0_f32; acc.count * comps];
        if let Some(bv_idx) = acc.buffer_view {
            let (data, stride) =
                self.resolve_buffer_slice(bv_idx, acc.byte_offset, acc.count, elem_bytes, index)?;
            for i in 0..acc.count {
                let base = i * stride;
                for c in 0..comps {
                    out[i * comps + c] = Self::read_component_f32(
                        &data[base + c * comp_bytes..],
                        acc.component_type,
                        acc.normalized,
                    );
                }
            }
        }
        if let Some(sparse) = &acc.sparse {
            if sparse.count > acc.count {
                return Err(GltfError::InvalidAccessor {
                    index,
                    reason: "sparse count exceeds accessor count".to_string(),
                });
            }
            let idx_bytes = match sparse.indices.component_type {
                COMP_U8 => 1,
                COMP_U16 => 2,
                COMP_U32 => 4,
                other => {
                    return Err(GltfError::InvalidAccessor {
                        index,
                        reason: format!("unsupported sparse index componentType {other}"),
                    })
                }
            };
            let (idx_data, idx_stride) = self.resolve_buffer_slice(
                sparse.indices.buffer_view,
                sparse.indices.byte_offset,
                sparse.count,
                idx_bytes,
                index,
            )?;
            let (val_data, val_stride) = self.resolve_buffer_slice(
                sparse.values.buffer_view,
                sparse.values.byte_offset,
                sparse.count,
                elem_bytes,
                index,
            )?;
            for s in 0..sparse.count {
                let ib = &idx_data[s * idx_stride..];
                let dst_i = match sparse.indices.component_type {
                    COMP_U8 => usize::from(ib[0]),
                    COMP_U16 => usize::from(u16::from_le_bytes([ib[0], ib[1]])),
                    COMP_U32 => u32::from_le_bytes([ib[0], ib[1], ib[2], ib[3]]) as usize,
                    _ => unreachable!(),
                };
                if dst_i >= acc.count {
                    return Err(GltfError::InvalidAccessor {
                        index,
                        reason: format!("sparse index {dst_i} out of range (count={})", acc.count),
                    });
                }
                let vb = s * val_stride;
                for c in 0..comps {
                    out[dst_i * comps + c] = Self::read_component_f32(
                        &val_data[vb + c * comp_bytes..],
                        acc.component_type,
                        acc.normalized,
                    );
                }
            }
        }
        Ok(out)
    }

    fn read_scalars(&self, index: usize) -> Result<Vec<f32>, GltfError> {
        if self
            .accessors
            .get(index)
            .is_some_and(|a| a.sparse.is_some() || a.buffer_view.is_none())
        {
            return self.materialize_sparse_f32s(index, 1);
        }
        let (data, count, stride, ct, norm, _) = self.slice_info(index, 1)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(Self::read_component_f32(&data[i * stride..], ct, norm));
        }
        Ok(out)
    }

    fn read_vec2(&self, index: usize) -> Result<Vec<[f32; 2]>, GltfError> {
        if self
            .accessors
            .get(index)
            .is_some_and(|a| a.sparse.is_some() || a.buffer_view.is_none())
        {
            let flat = self.materialize_sparse_f32s(index, 2)?;
            return Ok(flat.as_chunks::<2>().0.to_vec());
        }
        let (data, count, stride, ct, norm, cb) = self.slice_info(index, 2)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = i * stride;
            out.push([
                Self::read_component_f32(&data[base..], ct, norm),
                Self::read_component_f32(&data[base + cb..], ct, norm),
            ]);
        }
        Ok(out)
    }

    fn read_vec3(&self, index: usize) -> Result<Vec<V3>, GltfError> {
        if self
            .accessors
            .get(index)
            .is_some_and(|a| a.sparse.is_some() || a.buffer_view.is_none())
        {
            let flat = self.materialize_sparse_f32s(index, 3)?;
            return Ok(flat
                .as_chunks::<3>()
                .0
                .iter()
                .map(|&[x, y, z]| v3(x, y, z))
                .collect());
        }
        let (data, count, stride, ct, norm, cb) = self.slice_info(index, 3)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = i * stride;
            out.push(v3(
                Self::read_component_f32(&data[base..], ct, norm),
                Self::read_component_f32(&data[base + cb..], ct, norm),
                Self::read_component_f32(&data[base + 2 * cb..], ct, norm),
            ));
        }
        Ok(out)
    }

    /// `COLOR_0`: three or four components in `[0, 1]`; with three, alpha is one.
    fn read_color(&self, index: usize) -> Result<Vec<[f32; 4]>, GltfError> {
        let unit = |v: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                1.0
            }
        };
        let three = self.accessors.get(index).is_some_and(|a| a.kind == "VEC3");
        Ok(if three {
            let colors = self.read_vec3(index)?;
            colors
                .iter()
                .map(|c| [unit(c.x), unit(c.y), unit(c.z), 1.0])
                .collect()
        } else {
            let colors = self.read_vec4(index)?;
            colors.iter().map(|c| c.map(unit)).collect()
        })
    }

    fn read_vec4(&self, index: usize) -> Result<Vec<[f32; 4]>, GltfError> {
        if self
            .accessors
            .get(index)
            .is_some_and(|a| a.sparse.is_some() || a.buffer_view.is_none())
        {
            let flat = self.materialize_sparse_f32s(index, 4)?;
            return Ok(flat.as_chunks::<4>().0.to_vec());
        }
        let (data, count, stride, ct, norm, cb) = self.slice_info(index, 4)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = i * stride;
            out.push([
                Self::read_component_f32(&data[base..], ct, norm),
                Self::read_component_f32(&data[base + cb..], ct, norm),
                Self::read_component_f32(&data[base + 2 * cb..], ct, norm),
                Self::read_component_f32(&data[base + 3 * cb..], ct, norm),
            ]);
        }
        Ok(out)
    }

    fn read_mat4(&self, index: usize) -> Result<Vec<[f32; 16]>, GltfError> {
        let (data, count, stride, ct, norm, cb) = self.slice_info(index, 16)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = i * stride;
            let mut m = [0.0_f32; 16];
            for (k, slot) in m.iter_mut().enumerate() {
                *slot = Self::read_component_f32(&data[base + k * cb..], ct, norm);
            }
            out.push(m);
        }
        Ok(out)
    }

    fn read_indices(&self, index: usize) -> Result<Vec<u32>, GltfError> {
        let (data, count, stride, ct, _, _) = self.slice_info(index, 1)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let s = &data[i * stride..];
            let v = match ct {
                COMP_U8 => u32::from(s[0]),
                COMP_U16 => u32::from(u16::from_le_bytes([s[0], s[1]])),
                COMP_U32 => u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                other => {
                    return Err(GltfError::InvalidAccessor {
                        index,
                        reason: format!("unsupported index componentType {other}"),
                    })
                }
            };
            out.push(v);
        }
        Ok(out)
    }

    fn read_joints(&self, index: usize) -> Result<Vec<[u16; 4]>, GltfError> {
        let (data, count, stride, ct, _, cb) = self.slice_info(index, 4)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = i * stride;
            let mut j = [0u16; 4];
            for (k, slot) in j.iter_mut().enumerate() {
                let s = &data[base + k * cb..];
                *slot = match ct {
                    COMP_U8 => u16::from(s[0]),
                    COMP_U16 => u16::from_le_bytes([s[0], s[1]]),
                    other => {
                        return Err(GltfError::InvalidAccessor {
                            index,
                            reason: format!("unsupported JOINTS_0 componentType {other}"),
                        })
                    }
                };
            }
            out.push(j);
        }
        Ok(out)
    }
}
