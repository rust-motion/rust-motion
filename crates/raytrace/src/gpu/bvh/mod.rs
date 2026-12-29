//! Unified GPU triangle BVH acceleration and compute path tracer (`wgpu 22`).
//!
//! Flattens any CPU reference [`Scene`] (TLAS + per-mesh SAH BLAS trees, triangles, smooth
//! normals, instances, materials, softboxes and ground plane) into GPU buffers and traces it with
//! an iterative WGSL stack-based BVH path tracer on Metal, Vulkan or Direct3D 12.
//!
//! The [`AccelBackend`] enum provides a clean boundary for future native hardware RT backends
//! (`MetalRt` via `MTLAccelerationStructure`, `Optix` via CUDA/OptiX) without changing callers.
//! Per ADR 0014, the CPU path tracer remains the reference oracle.

use crate::film::{Film, Guides};
use crate::gpu::{GpuError, GpuRendered};
use crate::material_graph::{AlphaMode, LoweredMaterial, UvTransform, WrapMode};
use crate::math::{PI, V3};
use crate::post::Grade;
use crate::render::{Camera, Settings};
use crate::scene::{Material, MeshData, Scene};
use bytemuck::{Pod, Zeroable};
use shader::Features;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use wgpu::util::{BufferInitDescriptor, DeviceExt};

mod shader;

/// Samples traced per compute dispatch batch for progressive accumulation and responsive scheduling.
const BVH_BATCH: u32 = 16;

/// The size of the accumulation buffer: a sum per pixel, and with a noise threshold the pixel's
/// error estimate after all of them.
fn accum_bytes(set: &Settings) -> u64 {
    let sums = set.width.max(1) as u64 * set.height.max(1) as u64 * 16;
    if set.noise > 0.0 {
        sums * 2
    } else {
        sums
    }
}
const MAX_SOFTBOXES: usize = 16;

/// Hardware/software ray-tracing acceleration backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccelBackend {
    /// Cross-vendor WGSL SAH-BVH compute path tracer on `wgpu 22` (Metal, Vulkan, DX12).
    GpuBvh,
    /// Reserved for native Apple Silicon `MTLAccelerationStructure` (`MetalRT`) hardware RT.
    MetalRt,
    /// Reserved for NVIDIA OptiX hardware RT.
    Optix,
}

impl AccelBackend {
    /// Reports whether this backend is compiled and executable in the current build.
    pub fn is_available(self) -> bool {
        match self {
            AccelBackend::GpuBvh => true,
            AccelBackend::MetalRt => cfg!(all(target_os = "macos", feature = "metal-rt")),
            AccelBackend::Optix => false,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            AccelBackend::GpuBvh => "gpu-bvh",
            AccelBackend::MetalRt => "metal-rt",
            AccelBackend::Optix => "optix",
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBvhNode {
    bmin_start: [f32; 4], // bmin.xyz, bitcast(start)
    bmax_count: [f32; 4], // bmax.xyz, bitcast(count)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTri {
    v0_mat: [f32; 4],
    e1_pad: [f32; 4],
    e2_pad: [f32; 4],
    n0_pad: [f32; 4],
    n1_pad: [f32; 4],
    n2_pad: [f32; 4],
    uv0_uv1: [f32; 4],
    uv2_pad: [f32; 4],
    t0: [f32; 4],
    t1: [f32; 4],
    t2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuInstance {
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
    t: [f32; 4],
    meta: [u32; 4], // node_offset, tri_offset, mat_offset, solid
}

/// One material slot as both shaders (`Material` in WGSL, `RtMaterial` in MSL) read it.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuMaterial {
    base_rough: [f32; 4],               // base.rgb, roughness
    props: [f32; 4],                    // f0, glow, grain, sheen
    emission_metal: [f32; 4],           // emission.rgb, metallic
    tex_ids: [i32; 4], // base_color, metallic_roughness, normal, emissive (-1 = none)
    tex_params: [f32; 4], // normal_scale, alpha_factor, bit i = slot i reads set 1, dispersion
    pub(crate) extra: [f32; 4], // metallic, transmission, ior, flags (1 thin walled, 2 unlit)
    pub(crate) absorb_cutoff: [f32; 4], // absorption.rgb, alpha cutoff (0 = opaque, -1 = blend)
    // Where each texture slot lies (base colour, metallic-roughness, normal, emissive):
    uv_mat: [[f32; 4]; 4], // m00, m01, m10, m11
    uv_off: [[f32; 4]; 2], // the offsets of slots 0 and 1, then 2 and 3
    normal_turn: [f32; 4], // m00, m01, m10, m11 applied to a normal map's x and y
}

/// The GPU form of one material slot: the flat material, overridden by the lowered graph.
pub(crate) fn gpu_material(m: &Material, lowered: Option<LoweredMaterial>) -> GpuMaterial {
    let flags = f32::from(u8::from(m.thin_walled) | (u8::from(m.unlit) << 1));
    let absorption = [m.absorption.x, m.absorption.y, m.absorption.z];
    let Some(lm) = lowered else {
        return GpuMaterial {
            base_rough: [m.base.x, m.base.y, m.base.z, m.roughness],
            props: [m.f0, m.glow, m.grain, m.sheen],
            emission_metal: [0.0, 0.0, 0.0, m.metallic],
            tex_ids: [-1; 4],
            tex_params: [1.0, 1.0, 0.0, m.dispersion],
            extra: [m.metallic, m.transmission, m.ior, flags],
            absorb_cutoff: [absorption[0], absorption[1], absorption[2], 0.0],
            uv_mat: [UvTransform::IDENTITY.matrix(); 4],
            uv_off: [[0.0; 4]; 2],
            normal_turn: UvTransform::IDENTITY.normal_turn(),
        };
    };
    let cutoff = match lm.alpha_mode {
        AlphaMode::Mask { cutoff } => cutoff,
        AlphaMode::Opaque => 0.0,
        AlphaMode::Blend => -1.0,
    };
    let sets = (0..).zip(lm.uv_sets).fold(0u32, |bits, (slot, set)| {
        bits | (u32::from(set == 1) << slot)
    });
    GpuMaterial {
        base_rough: [
            lm.base_color.x,
            lm.base_color.y,
            lm.base_color.z,
            lm.roughness,
        ],
        props: [lm.f0, 0.0, 0.0, lm.sheen],
        emission_metal: [lm.emission.x, lm.emission.y, lm.emission.z, lm.metallic],
        tex_ids: [
            lm.base_color_tex.map_or(-1, |i| i as i32),
            lm.metallic_roughness_tex.map_or(-1, |i| i as i32),
            lm.normal_tex.map_or(-1, |i| i as i32),
            lm.emissive_tex.map_or(-1, |i| i as i32),
        ],
        tex_params: [lm.normal_scale, lm.alpha_factor, sets as f32, m.dispersion],
        extra: [lm.metallic, lm.transmission, lm.ior, flags],
        absorb_cutoff: [absorption[0], absorption[1], absorption[2], cutoff],
        uv_mat: lm.uv_transforms.map(|t| t.matrix()),
        uv_off: {
            let [a, b, c, d] = lm.uv_transforms.map(|t| t.offset);
            [[a[0], a[1], b[0], b[1]], [c[0], c[1], d[0], d[1]]]
        },
        normal_turn: lm.uv_transforms[2].normal_turn(),
    }
}

/// Where the lights and the environment map lie in the texture data buffer, and what the
/// shaders need to know about the scene.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuSceneTables {
    /// light_offset, light_count, has_transmission, coverage bits (1 cutout or blend,
    /// 2 blend)
    pub scene: [u32; 4],
    /// texel_offset, rows_offset, columns_offset, has_light
    pub env_tables: [u32; 4],
    /// width, height, has_map, bounced_rays_find_lights
    pub env_size: [u32; 4],
    /// intensity, rotation, caustics (0/1), 0
    pub env_map: [f32; 4],
}

impl GpuSceneTables {
    /// The tables for a render of `scene` with `set`, which says whether glass may focus light
    /// and so whether bounced rays have the softboxes to find.
    pub(crate) fn under(mut self, set: &Settings, scene: &Scene) -> Self {
        if set.caustics {
            self.env_map[2] = 1.0;
            self.env_size[3] |= u32::from(!scene.env.boxes.is_empty());
        }
        self
    }
}

/// Appends the scene's lights and environment tables to the texture data buffer.
pub(crate) fn append_scene_tables(buf: &mut Vec<[f32; 4]>, scene: &Scene) -> GpuSceneTables {
    let mut out = GpuSceneTables {
        scene: [
            buf.len() as u32,
            scene.lights.len() as u32,
            u32::from(scene.has_transmission()),
            scene.coverage_bits(),
        ],
        env_tables: [0; 4],
        env_size: [1, 1, 0, u32::from(scene.bounced_rays_find_lights())],
        env_map: [1.0, 0.0, 0.0, 0.0],
    };
    for light in &scene.lights {
        buf.extend_from_slice(&bytemuck::cast::<[f32; 16], [[f32; 4]; 4]>(light.words()));
    }
    if let Some(map) = &scene.env.map {
        let (texels, rows, columns) = map.tables();
        let (width, height) = map.size();
        let texel_offset = buf.len() as u32;
        buf.extend(texels.iter().map(|t| [t.x, t.y, t.z, 0.0]));
        let pack = |buf: &mut Vec<[f32; 4]>, values: &[f32]| {
            let offset = buf.len() as u32;
            buf.extend(values.chunks(4).map(|c| {
                let mut v = [0.0; 4];
                v[..c.len()].copy_from_slice(c);
                v
            }));
            offset
        };
        let rows_offset = pack(buf, rows);
        let columns_offset = pack(buf, columns);
        out.env_tables = [
            texel_offset,
            rows_offset,
            columns_offset,
            u32::from(map.has_light()),
        ];
        out.env_size = [width as u32, height as u32, 1, out.env_size[3]];
        out.env_map = [map.intensity, map.rotation, 0.0, 0.0];
    }
    out
}

/// The ground height as the shaders take it; "no ground" is a plane no ray reaches.
pub(crate) fn gpu_ground_z(z: f32) -> f32 {
    if z.is_finite() {
        z
    } else {
        -1.0e32
    }
}

fn wrap_code(w: WrapMode) -> u32 {
    match w {
        WrapMode::Repeat => 0,
        WrapMode::ClampToEdge => 1,
        WrapMode::MirroredRepeat => 2,
    }
}

/// Shared texture atlas packer used by both `gpu-bvh` (WGSL) and `metal-rt` (MSL).
pub(crate) fn pack_texture_atlas(scene: &Scene) -> (Vec<[f32; 4]>, Vec<[u32; 4]>) {
    let mut atlas: Vec<[f32; 4]> = Vec::new();
    let mut table: Vec<[u32; 4]> = Vec::with_capacity(scene.textures.len());
    for tex in &scene.textures {
        let offset = atlas.len() as u32;
        atlas.extend_from_slice(&tex.data);
        let wrap = wrap_code(tex.wrap_u) | (wrap_code(tex.wrap_v) << 8);
        table.push([offset, tex.width as u32, tex.height as u32, wrap]);
    }
    if atlas.is_empty() {
        atlas.push([1.0, 1.0, 1.0, 1.0]);
    }
    if table.is_empty() {
        table.push([0, 1, 1, 0]);
    }
    (atlas, table)
}

/// Packs texture descriptors and texels into a single storage buffer (`[descriptors..., texels...]`)
/// so `gpu-bvh` stays strictly within WebGPU's default 8-storage-buffer-per-stage limit.
fn pack_combined_tex_buffer(atlas: &[[f32; 4]], table: &[[u32; 4]]) -> Vec<[f32; 4]> {
    let header_len = table.len() as u32;
    let mut buf = Vec::with_capacity(table.len() + atlas.len());
    for &[off, w, h, wrap] in table {
        buf.push([
            f32::from_bits(off + header_len),
            f32::from_bits(w),
            f32::from_bits(h),
            f32::from_bits(wrap),
        ]);
    }
    buf.extend_from_slice(atlas);
    buf
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSoftbox {
    dir_hu: [f32; 4],
    u_hv: [f32; 4],
    v_weight: [f32; 4],
    rad_flags: [f32; 4],
}

impl Default for GpuSoftbox {
    fn default() -> Self {
        Self {
            dir_hu: [0.0; 4],
            u_hv: [0.0; 4],
            v_weight: [0.0; 4],
            rad_flags: [0.0; 4],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams {
    size: [u32; 4],
    cfg: [u32; 4],
    flags: [f32; 4],
    tables: GpuSceneTables,
    cam_eye: [f32; 4],
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    backdrop: [f32; 4],
    ground_other: [f32; 4],
    ground_grad: [f32; 4],
    ground_base: [f32; 4],
    ground_props: [f32; 4],
    ground_extra: [f32; 4],
    ground_absorb_cutoff: [f32; 4],
    boxes: [GpuSoftbox; MAX_SOFTBOXES],
}

/// The backdrop as the shaders take it: its colour, and whether there is one.
pub(super) fn backdrop_uniform(colour: Option<V3>) -> [f32; 4] {
    match colour {
        Some(c) => [c.x, c.y, c.z, 1.0],
        None => [0.0; 4],
    }
}

/// Flattened CPU representation of a [`Scene`] ready for GPU upload.
pub struct FlattenedScene {
    nodes: Vec<GpuBvhNode>,
    tris: Vec<GpuTri>,
    instances: Vec<GpuInstance>,
    materials: Vec<GpuMaterial>,
    tex_combined: Vec<[f32; 4]>,
    tables: GpuSceneTables,
    boxes: [GpuSoftbox; MAX_SOFTBOXES],
    box_count: u32,
    has_instances: bool,
    pub tlas_nodes: usize,
    pub blas_nodes: usize,
    pub tri_count: usize,
    pub instance_count: usize,
}

/// A triangle's vertex colours and second texture coordinates as the shaders read them from the
/// texture data: the corners' colours, then their coordinates and whether there are any. `None`
/// for a mesh with neither colours nor a second set.
fn attribute_block(data: &MeshData, corners: [usize; 3]) -> Option<[[f32; 4]; 5]> {
    let whole = |len: usize| len == data.pos.len();
    let colored = whole(data.color.len());
    if !colored && !whole(data.uv1.len()) {
        return None;
    }
    let [c0, c1, c2] = corners.map(|i| if colored { data.color[i] } else { [1.0; 4] });
    let second = data.uv_set(1);
    let [a, b, c] = corners.map(|i| second.map_or([0.0, 0.0], |uv| uv[i]));
    Some([
        c0,
        c1,
        c2,
        [a[0], a[1], b[0], b[1]],
        [c[0], c[1], f32::from(u8::from(second.is_some())), 0.0],
    ])
}

/// Flattens a CPU [`Scene`] into contiguous GPU-aligned TLAS/BLAS buffers.
pub fn flatten_scene(scene: &Scene) -> FlattenedScene {
    let mut nodes: Vec<GpuBvhNode> = Vec::new();
    let mut tris: Vec<GpuTri> = Vec::new();
    let mut instances: Vec<GpuInstance> = Vec::new();
    let mut materials: Vec<GpuMaterial> = Vec::new();

    // TLAS nodes live at the start of `nodes` (root index = 0).
    let tlas_src = scene.tlas.nodes();
    let tlas_nodes = tlas_src.len();
    for n in tlas_src {
        nodes.push(GpuBvhNode {
            bmin_start: [
                n.bounds.min.x,
                n.bounds.min.y,
                n.bounds.min.z,
                f32::from_bits(n.start),
            ],
            bmax_count: [
                n.bounds.max.x,
                n.bounds.max.y,
                n.bounds.max.z,
                f32::from_bits(n.count),
            ],
        });
    }

    // Triangles with vertex colours or a second set of coordinates keep them after the texels.
    let (tex_atlas, tex_table) = pack_texture_atlas(scene);
    let mut tex_combined = pack_combined_tex_buffer(&tex_atlas, &tex_table);

    // Append each unique mesh's BLAS nodes and reordered triangles once.
    let mut mesh_node_offsets = Vec::with_capacity(scene.meshes.len());
    let mut mesh_tri_offsets = Vec::with_capacity(scene.meshes.len());
    for mesh in &scene.meshes {
        let node_off = nodes.len() as u32;
        let tri_off = tris.len() as u32;
        mesh_node_offsets.push(node_off);
        mesh_tri_offsets.push(tri_off);

        for n in mesh.bvh.nodes() {
            nodes.push(GpuBvhNode {
                bmin_start: [
                    n.bounds.min.x,
                    n.bounds.min.y,
                    n.bounds.min.z,
                    f32::from_bits(n.start),
                ],
                bmax_count: [
                    n.bounds.max.x,
                    n.bounds.max.y,
                    n.bounds.max.z,
                    f32::from_bits(n.count),
                ],
            });
        }
        for tri in &mesh.tris {
            let (idx, slot) = mesh.data.tris[tri.source as usize];
            let (i0, i1, i2) = (idx[0] as usize, idx[1] as usize, idx[2] as usize);
            let n0 = mesh.data.nrm[i0];
            let n1 = mesh.data.nrm[i1];
            let n2 = mesh.data.nrm[i2];
            let has_uv = mesh.data.uv.len() == mesh.data.pos.len();
            let uv0 = if has_uv { mesh.data.uv[i0] } else { [0.0, 0.0] };
            let uv1 = if has_uv { mesh.data.uv[i1] } else { [0.0, 0.0] };
            let uv2 = if has_uv { mesh.data.uv[i2] } else { [0.0, 0.0] };
            let has_tan = mesh.data.tangent.len() == mesh.data.pos.len();
            let t0 = if has_tan {
                mesh.data.tangent[i0]
            } else {
                [1.0, 0.0, 0.0, 1.0]
            };
            let t1 = if has_tan {
                mesh.data.tangent[i1]
            } else {
                [1.0, 0.0, 0.0, 1.0]
            };
            let t2 = if has_tan {
                mesh.data.tangent[i2]
            } else {
                [1.0, 0.0, 0.0, 1.0]
            };
            // Where this triangle's colours lie; zero for none, since descriptors come first.
            let attributes = attribute_block(&mesh.data, [i0, i1, i2]).map_or(0, |block| {
                let at = tex_combined.len() as u32;
                tex_combined.extend(block);
                at
            });
            tris.push(GpuTri {
                v0_mat: [tri.v0.x, tri.v0.y, tri.v0.z, slot as f32],
                e1_pad: [tri.e1.x, tri.e1.y, tri.e1.z, f32::from_bits(attributes)],
                e2_pad: [tri.e2.x, tri.e2.y, tri.e2.z, 0.0],
                n0_pad: [n0.x, n0.y, n0.z, 0.0],
                n1_pad: [n1.x, n1.y, n1.z, 0.0],
                n2_pad: [n2.x, n2.y, n2.z, 0.0],
                uv0_uv1: [uv0[0], uv0[1], uv1[0], uv1[1]],
                uv2_pad: [
                    uv2[0],
                    uv2[1],
                    f32::from(has_uv as u8),
                    f32::from(has_tan as u8),
                ],
                t0,
                t1,
                t2,
            });
        }
    }

    // Store instances already ordered by `tlas.order` so leaf ranges index directly.
    for &inst_id in &scene.tlas.order {
        let inst = &scene.instances[inst_id as usize];
        let mat_off = materials.len() as u32;
        for (slot, m) in inst.materials.iter().enumerate() {
            materials.push(gpu_material(m, scene.lowered_material_for(inst, slot)));
        }
        let o = &inst.to_object;
        instances.push(GpuInstance {
            c0: [o.c0.x, o.c0.y, o.c0.z, 0.0],
            c1: [o.c1.x, o.c1.y, o.c1.z, 0.0],
            c2: [o.c2.x, o.c2.y, o.c2.z, 0.0],
            t: [o.t.x, o.t.y, o.t.z, 0.0],
            meta: [
                mesh_node_offsets[inst.mesh],
                mesh_tri_offsets[inst.mesh],
                mat_off,
                inst.solid,
            ],
        });
    }

    let has_instances = !instances.is_empty();
    let blas_nodes = nodes.len().saturating_sub(tlas_nodes);
    let tri_count = tris.len();
    let instance_count = instances.len();

    // WGSL storage arrays must be non-empty when bound.
    if nodes.is_empty() {
        nodes.push(GpuBvhNode {
            bmin_start: [0.0; 4],
            bmax_count: [0.0; 4],
        });
    }
    if tris.is_empty() {
        tris.push(GpuTri {
            v0_mat: [0.0; 4],
            e1_pad: [0.0; 4],
            e2_pad: [0.0; 4],
            n0_pad: [0.0; 4],
            n1_pad: [0.0; 4],
            n2_pad: [0.0; 4],
            uv0_uv1: [0.0; 4],
            uv2_pad: [0.0; 4],
            t0: [1.0, 0.0, 0.0, 1.0],
            t1: [1.0, 0.0, 0.0, 1.0],
            t2: [1.0, 0.0, 0.0, 1.0],
        });
    }
    if instances.is_empty() {
        instances.push(GpuInstance {
            c0: [1.0, 0.0, 0.0, 0.0],
            c1: [0.0, 1.0, 0.0, 0.0],
            c2: [0.0, 0.0, 1.0, 0.0],
            t: [0.0; 4],
            meta: [0; 4],
        });
    }
    if materials.is_empty() {
        materials.push(gpu_material(&Material::default(), None));
    }
    let tables = append_scene_tables(&mut tex_combined, scene);

    let mut boxes = [GpuSoftbox::default(); MAX_SOFTBOXES];
    let box_count = scene.env.boxes.len().min(MAX_SOFTBOXES);
    for (i, (b, &w)) in scene
        .env
        .boxes
        .iter()
        .zip(&scene.env.weights)
        .take(box_count)
        .enumerate()
    {
        boxes[i] = GpuSoftbox {
            dir_hu: [b.dir.x, b.dir.y, b.dir.z, b.hu],
            u_hv: [b.u.x, b.u.y, b.u.z, b.hv],
            v_weight: [b.v.x, b.v.y, b.v.z, w],
            rad_flags: [
                b.radiance.x,
                b.radiance.y,
                b.radiance.z,
                if b.reflect_only { 1.0 } else { 0.0 },
            ],
        };
    }

    FlattenedScene {
        nodes,
        tris,
        instances,
        materials,
        tex_combined,
        tables,
        boxes,
        box_count: box_count as u32,
        has_instances,
        tlas_nodes,
        blas_nodes,
        tri_count,
        instance_count,
    }
}

/// Reusable GPU BVH ray-tracing session. It compiles `bvh_pt.wgsl` once for each set of
/// features that its scenes use, when a scene first needs it.
pub struct GpuBvhSession {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: Mutex<HashMap<Features, Arc<wgpu::ComputePipeline>>>,
    /// The Windows software adapter, whose shader compiler crashes on some optional parts.
    warp: bool,
    pub adapter: String,
    pub backend: AccelBackend,
}

impl GpuBvhSession {
    pub fn new(backend: AccelBackend) -> Result<Self, GpuError> {
        if backend != AccelBackend::GpuBvh {
            return Err(GpuError::Unsupported(
                "GpuBvhSession only implements AccelBackend::GpuBvh; use MetalRtSession for native MetalRT",
            ));
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .ok_or(GpuError::NoAdapter)?;
        let info = adapter.get_info();
        // Geometry and textures go in storage buffers, which the defaults cap at 128 MiB.
        let available = adapter.limits();
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: available.max_storage_buffer_binding_size,
            max_buffer_size: available.max_buffer_size,
            ..wgpu::Limits::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("raytrace_bvh_device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| GpuError::Device(e.to_string()))?;

        Ok(Self {
            device,
            queue,
            pipelines: Mutex::default(),
            warp: info.backend == wgpu::Backend::Dx12 && info.device_type == wgpu::DeviceType::Cpu,
            adapter: format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type),
            backend,
        })
    }

    /// The pipeline with these features, compiled on first use.
    fn pipeline(&self, features: Features) -> Result<Arc<wgpu::ComputePipeline>, GpuError> {
        if self.warp && !features.compiles_on_warp() {
            return Err(GpuError::Unsupported(
                "gpu-bvh cannot render glass, environment maps or cutouts on the Windows \
                 software adapter (WARP); use --backend cpu",
            ));
        }
        let mut pipelines = self
            .pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(pipeline) = pipelines.get(&features) {
            return Ok(Arc::clone(pipeline));
        }
        self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bvh_pt"),
                source: wgpu::ShaderSource::Wgsl(features.source().into()),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("bvh_pt_pipeline"),
                layout: None,
                module: &module,
                entry_point: "main",
                compilation_options: Default::default(),
                cache: None,
            });
        let val_err = pollster::block_on(self.device.pop_error_scope());
        let int_err = pollster::block_on(self.device.pop_error_scope());
        if let Some(err) = val_err.or(int_err) {
            return Err(GpuError::Device(format!("bvh_pt pipeline error: {err}")));
        }
        let pipeline = Arc::new(pipeline);
        pipelines.insert(features, Arc::clone(&pipeline));
        Ok(pipeline)
    }

    /// Traces a CPU [`Scene`] on the GPU BVH path tracer, returning an explicit error when the
    /// scene uses custom [`crate::MaterialGraph`] topologies not lowerable to WGSL (ADR 0014).
    pub fn try_render_scene(
        &self,
        scene: &Scene,
        cam: &Camera,
        set: &Settings,
        grade: &Grade,
        denoise: bool,
    ) -> Result<GpuRendered, GpuError> {
        let flat = flatten_scene(scene);
        self.try_render_flattened(scene, &flat, cam, set, grade, denoise)
    }

    /// Traces a pre-flattened scene, failing explicitly on unsupported custom [`crate::MaterialGraph`].
    pub fn try_render_flattened(
        &self,
        scene: &Scene,
        flat: &FlattenedScene,
        cam: &Camera,
        set: &Settings,
        grade: &Grade,
        denoise: bool,
    ) -> Result<GpuRendered, GpuError> {
        let film = self.try_trace_flattened(scene, flat, cam, set, denoise)?;
        Ok(GpuRendered {
            rgb: film.develop(grade, denoise),
            width: film.width(),
            height: film.height(),
            max_spp: set.spp.max(1),
            mean_spp: film.mean_spp(),
            seed: set.seed,
            adapter: self.adapter.clone(),
            denoised: denoise,
        })
    }

    /// Traces `scene` into a [`Film`] that is not yet developed, so that several traces add up
    /// to one picture. `guides` keeps what the denoiser needs.
    pub fn try_trace_scene(
        &self,
        scene: &Scene,
        cam: &Camera,
        set: &Settings,
        guides: bool,
    ) -> Result<Film, GpuError> {
        self.try_trace_flattened(scene, &flatten_scene(scene), cam, set, guides)
    }

    /// [`Self::try_trace_scene`] for a pre-flattened scene.
    pub fn try_trace_flattened(
        &self,
        scene: &Scene,
        flat: &FlattenedScene,
        cam: &Camera,
        set: &Settings,
        guides: bool,
    ) -> Result<Film, GpuError> {
        if scene.has_unsupported_gpu_materials() {
            return Err(GpuError::Unsupported(
                "gpu-bvh backend does not support this custom MaterialGraph topology; use --backend cpu",
            ));
        }
        let limits = self.device.limits();
        let largest = [
            std::mem::size_of_val(flat.nodes.as_slice()),
            std::mem::size_of_val(flat.tris.as_slice()),
            std::mem::size_of_val(flat.instances.as_slice()),
            std::mem::size_of_val(flat.materials.as_slice()),
            std::mem::size_of_val(flat.tex_combined.as_slice()),
        ]
        .into_iter()
        .max()
        .unwrap_or(0) as u64;
        if largest > u64::from(limits.max_storage_buffer_binding_size)
            || largest > limits.max_buffer_size
        {
            return Err(GpuError::Unsupported(
                "gpu-bvh: the scene is larger than the adapter's storage buffer binding size; \
                 use --backend cpu or metal-rt",
            ));
        }
        if accum_bytes(set) > u64::from(limits.max_storage_buffer_binding_size)
            || accum_bytes(set) > limits.max_buffer_size
        {
            return Err(GpuError::Unsupported(
                "gpu-bvh: the picture is larger than the adapter's storage buffer binding size; \
                 render a smaller size, without a noise threshold, or with --backend cpu",
            ));
        }
        let pipeline = self.pipeline(Features::of(&flat.tables))?;
        Ok(self.trace(&pipeline, scene, flat, cam, set, guides))
    }

    /// Traces a CPU [`Scene`] on the GPU BVH path tracer and applies the exact same CPU
    /// [`develop`] post pipeline (plus optional guiding-pass denoising via [`crate::denoise`]).
    #[deprecated(
        note = "use try_render_scene to fail explicitly on unsupported MaterialGraph scenes"
    )]
    pub fn render_scene(
        &self,
        scene: &Scene,
        cam: &Camera,
        set: &Settings,
        grade: &Grade,
        denoise: bool,
    ) -> GpuRendered {
        let flat = flatten_scene(scene);
        #[allow(deprecated)]
        self.render_flattened(scene, &flat, cam, set, grade, denoise)
    }

    /// Traces a pre-flattened scene (avoids re-uploading static geometry across camera frames).
    ///
    /// # Panics
    ///
    /// When [`Self::try_render_flattened`] would fail.
    #[deprecated(
        note = "use try_render_flattened to fail explicitly on unsupported MaterialGraph scenes"
    )]
    pub fn render_flattened(
        &self,
        scene: &Scene,
        flat: &FlattenedScene,
        cam: &Camera,
        set: &Settings,
        grade: &Grade,
        denoise: bool,
    ) -> GpuRendered {
        self.try_render_flattened(scene, flat, cam, set, grade, denoise)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    #[allow(clippy::too_many_arguments)]
    fn trace(
        &self,
        pipeline: &wgpu::ComputePipeline,
        scene: &Scene,
        flat: &FlattenedScene,
        cam: &Camera,
        set: &Settings,
        guides: bool,
    ) -> Film {
        let width = set.width.max(1) as u32;
        let height = set.height.max(1) as u32;
        let spp = set.spp.max(1);

        let forward = (cam.target - cam.eye).norm();
        let right = forward.cross(cam.up).norm();
        let up = right.cross(forward);
        let half = libm::tanf(cam.fov * PI / 360.0);
        let aspect = set.width as f32 / set.height as f32;

        let gm = &scene.ground.material;
        let mut params = GpuParams {
            size: [width, height, 0, spp],
            cfg: [
                set.depth.max(1),
                set.seed,
                flat.box_count,
                u32::from(flat.has_instances),
            ],
            flags: [
                if set.multi_ggx { 1.0 } else { 0.0 },
                set.shadow_terminator,
                gpu_ground_z(scene.ground.z),
                set.noise.max(0.0),
            ],
            tables: flat.tables.under(set, scene),
            cam_eye: [cam.eye.x, cam.eye.y, cam.eye.z, half],
            cam_fwd: [forward.x, forward.y, forward.z, cam.aperture],
            cam_right: [right.x, right.y, right.z, cam.focus],
            cam_up: [up.x, up.y, up.z, aspect],
            sky_zenith: [
                scene.env.zenith.x,
                scene.env.zenith.y,
                scene.env.zenith.z,
                0.0,
            ],
            sky_horizon: [
                scene.env.horizon.x,
                scene.env.horizon.y,
                scene.env.horizon.z,
                0.0,
            ],
            backdrop: backdrop_uniform(scene.env.backdrop),
            ground_other: [
                scene.ground.other.x,
                scene.ground.other.y,
                scene.ground.other.z,
                0.0,
            ],
            ground_grad: [
                scene.ground.gradient.x,
                scene.ground.gradient.y,
                scene.ground.gradient.z,
                0.0,
            ],
            ground_base: [gm.base.x, gm.base.y, gm.base.z, gm.roughness],
            ground_props: [gm.f0, gm.glow, gm.grain, gm.sheen],
            ground_extra: [
                gm.metallic,
                gm.transmission,
                gm.ior,
                f32::from(u8::from(gm.thin_walled) | (u8::from(gm.unlit) << 1)),
            ],
            ground_absorb_cutoff: [gm.absorption.x, gm.absorption.y, gm.absorption.z, 0.0],
            boxes: flat.boxes,
        };

        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bvh_params"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let nodes_buf = self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some("bvh_nodes"),
            contents: bytemuck::cast_slice(&flat.nodes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let tris_buf = self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some("bvh_tris"),
            contents: bytemuck::cast_slice(&flat.tris),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let inst_buf = self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some("bvh_instances"),
            contents: bytemuck::cast_slice(&flat.instances),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mat_buf = self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some("bvh_materials"),
            contents: bytemuck::cast_slice(&flat.materials),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let tex_buf = self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some("bvh_textures"),
            contents: bytemuck::cast_slice(&flat.tex_combined),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let out_size = u64::from(width) * u64::from(height) * 16;
        let accum = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bvh_accum"),
            size: accum_bytes(set),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let guide_a_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bvh_guide_a"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let guide_n_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bvh_guide_n"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bvh_staging"),
            size: out_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tris_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: inst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: accum.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: guide_a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: guide_n_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: tex_buf.as_entire_binding(),
                },
            ],
        });

        let mut done = 0u32;
        while done < spp {
            let count = BVH_BATCH.min(spp - done);
            params.size = [width, height, done, count];
            self.queue
                .write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
            }
            self.queue.submit([enc.finish()]);
            self.device.poll(wgpu::Maintain::Wait);
            done += count;
        }

        let read_vec4 = |buf: &wgpu::Buffer| -> Vec<[f32; 4]> {
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(buf, 0, &staging, 0, out_size);
            self.queue.submit([enc.finish()]);
            let slice = staging.slice(..);
            slice.map_async(wgpu::MapMode::Read, |r| r.expect("readback failed"));
            self.device.poll(wgpu::Maintain::Wait);
            let out: Vec<[f32; 4]> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
            staging.unmap();
            out
        };

        let color = read_vec4(&accum);
        let guides = guides.then(|| Guides {
            albedo_depth: read_vec4(&guide_a_buf),
            normal_luma2: read_vec4(&guide_n_buf),
        });
        Film::new(width as usize, height as usize, color, guides)
    }
}
