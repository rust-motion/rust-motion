//! Universal pure-Rust glTF 2.0 (`.gltf` JSON + binary `.glb`) scene and animation importer.
//!
//! Targets `rust-motion-raytrace`'s native [`MeshData`], [`MaterialGraph`], [`Skeleton`],
//! [`MorphTarget`], [`AnimationClip`] and [`Scene`] types without coupling to the rasterizer.
//! All parsing enforces explicit size/count limits and returns typed [`GltfError`] values rather
//! than panicking on malformed input.

use crate::anim_clip::{
    AnimationClip, ClipSample, Interpolation, KeyframeCurve, MorphWeightCurve, Quat,
    TransformTrack, TrsPose,
};
use crate::material_graph::{MaterialGraph, MaterialNode};
use crate::math::{v3, Affine, V3};
use crate::render::Camera;
use crate::rig::{
    apply_morph_targets, apply_skinning, mat4_identity, mat4_mul, mat4_transform_point,
    mat4_transform_vector, Joint, MorphTarget, Skeleton, SkinVertex,
};
use crate::scene::{Environment, Ground, Material, MeshData, Scene, SceneBuilder, Softbox};
use base64::Engine as _;
use serde::Deserialize;
use std::collections::BTreeMap;
use thiserror::Error;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION_2: u32 = 2;
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const GLB_CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const MAX_BUFFER_BYTES: usize = 128 * 1024 * 1024;
const MAX_ACCESSOR_COUNT: usize = 2_000_000;
const MAX_NODES: usize = 16_384;
const MAX_PRIMITIVES: usize = 4_096;
const MAX_TRIANGLES: usize = 4_000_000;

const MODE_TRIANGLES: u32 = 4;

const COMP_I8: u32 = 5120;
const COMP_U8: u32 = 5121;
const COMP_I16: u32 = 5122;
const COMP_U16: u32 = 5123;
const COMP_U32: u32 = 5125;
const COMP_F32: u32 = 5126;

/// Typed errors returned when loading or evaluating a glTF 2.0 / GLB asset.
#[derive(Debug, Error)]
pub enum GltfError {
    #[error("invalid GLB header: {0}")]
    InvalidGlbHeader(&'static str),
    #[error("unsupported GLB version {0} (expected 2)")]
    UnsupportedGlbVersion(u32),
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
    #[error("resource limit exceeded: {0}")]
    LimitExceeded(&'static str),
    #[error("scene has an invalid reference: {0}")]
    InvalidReference(String),
}

/// One imported PBR material with both a typed [`MaterialGraph`] and a flat [`Material`].
#[derive(Debug, Clone)]
pub struct GltfMaterial {
    pub name: String,
    pub base_color: V3,
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: V3,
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
}

/// A fully parsed, self-contained glTF 2.0 / GLB asset.
#[derive(Debug, Clone)]
pub struct GltfAsset {
    pub nodes: Vec<GltfNode>,
    pub roots: Vec<usize>,
    pub meshes: Vec<GltfMesh>,
    pub materials: Vec<GltfMaterial>,
    pub skins: Vec<Skeleton>,
    pub animations: Vec<AnimationClip>,
}

// --- Raw serde glTF 2.0 schema subset ---

#[derive(Deserialize, Default)]
struct RawGltf {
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
struct RawMaterial {
    #[serde(default)]
    name: Option<String>,
    #[serde(default, rename = "pbrMetallicRoughness")]
    pbr: Option<RawPbr>,
    #[serde(default, rename = "emissiveFactor")]
    emissive_factor: Option<[f32; 3]>,
}

#[derive(Deserialize, Default)]
struct RawPbr {
    #[serde(default, rename = "baseColorFactor")]
    base_color_factor: Option<[f32; 4]>,
    #[serde(default, rename = "metallicFactor")]
    metallic_factor: Option<f32>,
    #[serde(default, rename = "roughnessFactor")]
    roughness_factor: Option<f32>,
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
    for (idx, buf) in raw.buffers.iter().enumerate() {
        let Some(uri) = buf.uri.as_deref() else {
            return Err(GltfError::MissingBuffer(idx));
        };
        let bytes = decode_data_uri(idx, uri)?;
        if bytes.len() > MAX_BUFFER_BYTES {
            return Err(GltfError::LimitExceeded("buffer exceeds 128 MiB cap"));
        }
        if bytes.len() < buf.byte_length {
            return Err(GltfError::MissingBuffer(idx));
        }
        buffers.push(bytes);
    }
    parse_raw_gltf(&raw, &buffers)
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
    for (idx, buf) in raw.buffers.iter().enumerate() {
        if idx == 0 && buf.uri.is_none() {
            let chunk = bin_chunk.take().ok_or(GltfError::MissingBuffer(0))?;
            if chunk.len() < buf.byte_length {
                return Err(GltfError::MissingBuffer(0));
            }
            buffers.push(chunk);
        } else if let Some(uri) = buf.uri.as_deref() {
            let decoded = decode_data_uri(idx, uri)?;
            if decoded.len() > MAX_BUFFER_BYTES {
                return Err(GltfError::LimitExceeded("buffer exceeds 128 MiB cap"));
            }
            if decoded.len() < buf.byte_length {
                return Err(GltfError::MissingBuffer(idx));
            }
            buffers.push(decoded);
        } else {
            return Err(GltfError::MissingBuffer(idx));
        }
    }
    parse_raw_gltf(&raw, &buffers)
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

fn parse_raw_gltf(raw: &RawGltf, buffers: &[Vec<u8>]) -> Result<GltfAsset, GltfError> {
    if raw.nodes.len() > MAX_NODES {
        return Err(GltfError::LimitExceeded("node count exceeds limit"));
    }

    // 1. Nodes and parent links.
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
        });
    }
    for parent_idx in 0..nodes.len() {
        let children = nodes[parent_idx].children.clone();
        for child_idx in children {
            if child_idx >= nodes.len() {
                return Err(GltfError::InvalidReference(format!(
                    "node {parent_idx} references missing child {child_idx}"
                )));
            }
            if nodes[child_idx].parent.is_none() {
                nodes[child_idx].parent = Some(parent_idx);
            }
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

    // 2. Materials (both flat Material and typed MaterialGraph).
    let materials = raw
        .materials
        .iter()
        .enumerate()
        .map(|(idx, rm)| build_material(idx, rm))
        .collect::<Vec<_>>();

    // 3. Meshes & primitives.
    let reader = AccessorReader {
        accessors: &raw.accessors,
        buffer_views: &raw.buffer_views,
        buffers,
    };
    let mut prim_count = 0usize;
    let mut tri_count = 0usize;
    let mut meshes = Vec::with_capacity(raw.meshes.len());
    for (m_idx, rm) in raw.meshes.iter().enumerate() {
        let mut prims = Vec::with_capacity(rm.primitives.len());
        for rp in &rm.primitives {
            prim_count += 1;
            if prim_count > MAX_PRIMITIVES {
                return Err(GltfError::LimitExceeded("primitive count exceeds limit"));
            }
            if rp.mode.unwrap_or(MODE_TRIANGLES) != MODE_TRIANGLES {
                continue;
            }
            let Some(&pos_acc) = rp.attributes.get("POSITION") else {
                continue;
            };
            let pos = reader.read_vec3(pos_acc)?;
            let nrm = match rp.attributes.get("NORMAL") {
                Some(&acc) => reader.read_vec3(acc)?,
                None => Vec::new(),
            };
            let uv = match rp.attributes.get("TEXCOORD_0") {
                Some(&acc) => reader.read_vec2(acc)?,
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
            if !mesh_data.uv.is_empty() && mesh_data.tangent.is_empty() {
                mesh_data.compute_tangents();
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

    // 4. Skins -> Skeletons.
    let mut skins = Vec::with_capacity(raw.skins.len());
    for rs in &raw.skins {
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
        skins.push(Skeleton { joints });
    }

    // 5. Animations -> AnimationClips.
    let mut animations = Vec::with_capacity(raw.animations.len());
    for (a_idx, ra) in raw.animations.iter().enumerate() {
        let mut tracks_map: BTreeMap<String, TransformTrack> = BTreeMap::new();
        let mut duration = 0.0_f32;
        for ch in &ra.channels {
            let Some(node_idx) = ch.target.node else {
                continue;
            };
            let node = nodes.get(node_idx).ok_or_else(|| {
                GltfError::InvalidReference(format!(
                    "animation {a_idx} references missing node {node_idx}"
                ))
            })?;
            let sampler = ra.samplers.get(ch.sampler).ok_or_else(|| {
                GltfError::InvalidReference(format!(
                    "animation {a_idx} references missing sampler {}",
                    ch.sampler
                ))
            })?;
            let times = reader.read_scalars(sampler.input)?;
            if let Some(&last_t) = times.last() {
                if last_t.is_finite() {
                    duration = duration.max(last_t);
                }
            }
            let interpolation = match sampler.interpolation.as_deref() {
                Some("STEP") => Interpolation::Step,
                Some("CUBICSPLINE") => Interpolation::CubicSpline,
                _ => Interpolation::Linear,
            };
            let entry = tracks_map
                .entry(node.name.clone())
                .or_insert_with(|| TransformTrack {
                    target: node.name.clone(),
                    ..Default::default()
                });
            match ch.target.path.as_str() {
                "translation" => {
                    let values = reader.read_vec3(sampler.output)?;
                    entry.translation = Some(KeyframeCurve {
                        times,
                        values,
                        interpolation,
                    });
                }
                "rotation" => {
                    let raw_q = reader.read_vec4(sampler.output)?;
                    let values = raw_q
                        .into_iter()
                        .map(|q| Quat::from_xyzw(q[0], q[1], q[2], q[3]))
                        .collect();
                    entry.rotation = Some(KeyframeCurve {
                        times,
                        values,
                        interpolation,
                    });
                }
                "scale" => {
                    let values = reader.read_vec3(sampler.output)?;
                    entry.scale = Some(KeyframeCurve {
                        times,
                        values,
                        interpolation,
                    });
                }
                "weights" => {
                    let values = reader.read_scalars(sampler.output)?;
                    let per_key = if interpolation == Interpolation::CubicSpline {
                        times.len().saturating_mul(3)
                    } else {
                        times.len()
                    };
                    let target_count = values.len().checked_div(per_key).unwrap_or(0);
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
        roots,
        meshes,
        materials,
        skins,
        animations,
    })
}

fn build_material(idx: usize, rm: &RawMaterial) -> GltfMaterial {
    let pbr = rm.pbr.as_ref();
    let bc = pbr
        .and_then(|p| p.base_color_factor)
        .unwrap_or([0.8, 0.8, 0.8, 1.0]);
    let base_color = v3(bc[0], bc[1], bc[2]);
    let metallic = pbr
        .and_then(|p| p.metallic_factor)
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);
    let roughness = pbr
        .and_then(|p| p.roughness_factor)
        .unwrap_or(1.0)
        .clamp(0.02, 1.0);
    let ef = rm.emissive_factor.unwrap_or([0.0, 0.0, 0.0]);
    let emissive = v3(ef[0], ef[1], ef[2]);
    let name = rm.name.clone().unwrap_or_else(|| format!("material_{idx}"));

    let mut graph = MaterialGraph::new(name.clone());
    let n_bc = graph.push(MaterialNode::ConstantColor(base_color));
    let n_r = graph.push(MaterialNode::ConstantFloat(roughness));
    let n_m = graph.push(MaterialNode::ConstantFloat(metallic));
    let n_e = graph.push(MaterialNode::ConstantColor(emissive));
    let out = graph.push(MaterialNode::PrincipledBsdf {
        base_color: n_bc,
        roughness: n_r,
        metallic: Some(n_m),
        emission: Some(n_e),
        normal: None,
        sheen: 0.0,
        sss: 0.0,
        sss_radius: 0.0,
        transmission: 0.0,
        ior: 1.5,
    });
    graph.set_output(out);

    let f0 = 0.04 * (1.0 - metallic) + base_color.lum().clamp(0.04, 1.0) * metallic;
    let flat = Material {
        base: base_color,
        roughness,
        f0,
        glow: emissive.lum().clamp(0.0, 4.0),
        grain: 0.0,
        sheen: 0.0,
        sss: 0.0,
        sss_radius: 0.0,
    };

    GltfMaterial {
        name,
        base_color,
        metallic,
        roughness,
        emissive,
        flat,
        graph,
    }
}

fn decompose_mat4(m: &[f32; 16]) -> TrsPose {
    let translation = v3(m[12], m[13], m[14]);
    let sx = v3(m[0], m[1], m[2]).len().max(1e-6);
    let sy = v3(m[4], m[5], m[6]).len().max(1e-6);
    let sz = v3(m[8], m[9], m[10]).len().max(1e-6);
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
    }
}

impl GltfAsset {
    /// Evaluates world matrices (in glTF `+Y`-up space) for every node at `sample`.
    pub fn evaluate_world_matrices(&self, sample: Option<&ClipSample>) -> Vec<[f32; 16]> {
        let n = self.nodes.len();
        let mut locals = Vec::with_capacity(n);
        for node in &self.nodes {
            let pose = sample
                .and_then(|s| s.poses.get(&node.name))
                .copied()
                .unwrap_or(node.local_rest);
            locals.push(pose);
        }
        let mut globals = vec![mat4_identity(); n];
        let mut done = vec![false; n];
        for i in 0..n {
            self.eval_node_global(i, &locals, &mut globals, &mut done);
        }
        globals
    }

    fn eval_node_global(
        &self,
        idx: usize,
        locals: &[TrsPose],
        globals: &mut [[f32; 16]],
        done: &mut [bool],
    ) {
        if done[idx] {
            return;
        }
        let lm = locals[idx].to_mat4();
        globals[idx] = match self.nodes[idx].parent {
            Some(p) if p < self.nodes.len() && p != idx => {
                self.eval_node_global(p, locals, globals, done);
                mat4_mul(&globals[p], &lm)
            }
            _ => lm,
        };
        done[idx] = true;
    }

    /// Computes world-space `(min, max)` bounds in the raytracer's `+Z`-up coordinate frame.
    pub fn world_bounds_z_up(&self, clip: Option<usize>, time_s: f32) -> (V3, V3) {
        let sample = clip
            .and_then(|i| self.animations.get(i))
            .map(|c| c.sample_at(time_s, true));
        let globals = self.evaluate_world_matrices(sample.as_ref());
        let mut lo = v3(f32::MAX, f32::MAX, f32::MAX);
        let mut hi = v3(f32::MIN, f32::MIN, f32::MIN);
        for (ni, node) in self.nodes.iter().enumerate() {
            let Some(mi) = node.mesh else { continue };
            let Some(mesh) = self.meshes.get(mi) else {
                continue;
            };
            let world = globals[ni];
            for prim in &mesh.primitives {
                for &p in &prim.mesh.pos {
                    let wp = y_up_to_z_up(mat4_transform_point(&world, p));
                    lo = lo.min(wp);
                    hi = hi.max(wp);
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
        let (lo, hi) = self.world_bounds_z_up(None, 0.0);
        let center = (lo + hi) * 0.5;
        let radius = ((hi - lo).len() * 0.5).max(0.25);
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

    /// Builds a renderable ray-traced [`Scene`] in `+Z`-up space, optionally evaluating animation
    /// `clip` at `time_s` (morph targets + skeletal linear-blend skinning + node transforms).
    pub fn build_scene(&self, clip: Option<usize>, time_s: f32) -> Result<Scene, GltfError> {
        let sample = clip
            .and_then(|i| self.animations.get(i))
            .map(|c| c.sample_at(time_s, true));
        let globals = self.evaluate_world_matrices(sample.as_ref());

        let mut builder = SceneBuilder::new();
        let mut min_z = f32::MAX;

        for (ni, node) in self.nodes.iter().enumerate() {
            let Some(mi) = node.mesh else { continue };
            let mesh = self.meshes.get(mi).ok_or_else(|| {
                GltfError::InvalidReference(format!("node {ni} references missing mesh {mi}"))
            })?;
            let world = globals[ni];
            let local_poses: Option<Vec<TrsPose>> = node.skin.and_then(|si| {
                self.skins.get(si).map(|skel| {
                    skel.joints
                        .iter()
                        .map(|j| {
                            sample
                                .as_ref()
                                .and_then(|s| s.poses.get(&j.name))
                                .copied()
                                .unwrap_or(j.local_rest)
                        })
                        .collect()
                })
            });

            for (pi, prim) in mesh.primitives.iter().enumerate() {
                let mut pos = prim.mesh.pos.clone();
                let mut nrm = prim.mesh.nrm.clone();

                // 1. Apply morph targets before skinning.
                if !prim.morph_targets.is_empty() {
                    let weights = sample
                        .as_ref()
                        .and_then(|s| s.morph_weights.get(&node.name))
                        .map(Vec::as_slice)
                        .unwrap_or(&prim.default_morph_weights);
                    if !weights.is_empty() {
                        (pos, nrm) = apply_morph_targets(&pos, &nrm, &prim.morph_targets, weights);
                    }
                }

                // 2. Apply skeletal skinning (or rigid/affine node transform).
                let is_skinned =
                    node.skin.is_some() && !prim.skin_vertices.is_empty() && local_poses.is_some();
                if is_skinned {
                    let si = node.skin.unwrap_or(0);
                    let skel = &self.skins[si];
                    let skin_mats = skel.skinning_matrices(local_poses.as_deref().unwrap_or(&[]));
                    (pos, nrm) = apply_skinning(&pos, &nrm, &prim.skin_vertices, &skin_mats);
                } else {
                    for p in &mut pos {
                        *p = mat4_transform_point(&world, *p);
                    }
                    for n in &mut nrm {
                        *n = mat4_transform_vector(&world, *n).norm();
                    }
                }

                // 3. Convert glTF +Y up to raytracer +Z up.
                for p in &mut pos {
                    *p = y_up_to_z_up(*p);
                    if p.z < min_z {
                        min_z = p.z;
                    }
                }
                for n in &mut nrm {
                    *n = y_up_to_z_up(*n).norm();
                }

                let mut data = MeshData {
                    pos,
                    nrm,
                    uv: prim.mesh.uv.clone(),
                    tangent: Vec::new(),
                    tris: prim.mesh.tris.clone(),
                };
                if !data.uv.is_empty() {
                    data.compute_tangents();
                }
                let mat = prim
                    .material_index
                    .and_then(|idx| self.materials.get(idx))
                    .map_or_else(default_material, |m| m.flat);
                let mesh_id = builder.mesh(data);
                builder.instance_named(
                    format!("{}_prim_{pi}", node.name),
                    mesh_id,
                    Affine::srt(1.0, 0.0, 0.0, 0.0, V3::ZERO),
                    vec![mat],
                );
            }
        }

        let ground_z = if min_z.is_finite() { min_z } else { 0.0 };
        let ground = Ground {
            z: ground_z,
            material: Material {
                base: v3(0.24, 0.25, 0.28),
                roughness: 0.72,
                f0: 0.04,
                glow: 0.0,
                grain: 0.0,
                sheen: 0.0,
                sss: 0.0,
                sss_radius: 0.0,
            },
            other: v3(0.16, 0.17, 0.20),
            gradient: v3(0.15, 0.15, 0.0),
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

    fn read_scalars(&self, index: usize) -> Result<Vec<f32>, GltfError> {
        let (data, count, stride, ct, norm, _) = self.slice_info(index, 1)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(Self::read_component_f32(&data[i * stride..], ct, norm));
        }
        Ok(out)
    }

    fn read_vec2(&self, index: usize) -> Result<Vec<[f32; 2]>, GltfError> {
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

    fn read_vec4(&self, index: usize) -> Result<Vec<[f32; 4]>, GltfError> {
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
