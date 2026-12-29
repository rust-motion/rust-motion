//! Native Apple Silicon MetalRT (`MTLAccelerationStructure` + `metal::raytracing::intersector`)
//! hardware ray-tracing backend with persistent BLAS/TLAS caching driven by [`SceneDepsGraph`].
//!
//! Uses `metal = "0.33"` directly on macOS so Apple Silicon RT cores execute BVH traversal and
//! ray-triangle intersection in silicon:
//! - Camera-only changes reuse vertex buffers, material buffers, BLAS and TLAS verbatim.
//! - Material-only changes upload only `rt_mat_buf` (BLAS stays resident; TLAS too unless an
//!   instance gains or loses an alpha cutout).
//! - Light and environment changes upload only `scene_data_buf`.
//! - Texture changes upload only the atlas.
//! - Transform-only changes update instance buffers and rebuild/refit TLAS only (BLAS stays
//!   resident).
//! - Geometry changes rebuild BLAS and TLAS.
//!
//! Per ADR 0014, the CPU path tracer remains the reference oracle.

use crate::depsgraph::{DepsGraphStats, DirtyFlags, SceneDepsGraph};
use crate::film::{Film, Guides};
use crate::gpu::bvh::{
    append_scene_tables, backdrop_uniform, gpu_ground_z, gpu_material, pack_texture_atlas,
    GpuMaterial, GpuSceneTables,
};
use crate::gpu::{GpuError, GpuRendered};
use crate::material_graph::TextureImage;
use crate::math::PI;
use crate::post::Grade;
use crate::render::{Camera, Settings};
use crate::scene::Scene;
use metal::objc::rc::autoreleasepool;
use metal::{
    AccelerationStructure, AccelerationStructureGeometryDescriptor,
    AccelerationStructureTriangleGeometryDescriptor, Array, Buffer, CommandQueue, CompileOptions,
    ComputePipelineDescriptor, ComputePipelineState, Device, FunctionHandle,
    InstanceAccelerationStructureDescriptor, IntersectionFunctionTable,
    IntersectionFunctionTableDescriptor, LinkedFunctions,
    MTLAccelerationStructureInstanceDescriptor, MTLAccelerationStructureInstanceOptions,
    MTLAttributeFormat, MTLIndexType, MTLResourceOptions, MTLResourceUsage, MTLSize,
    PrimitiveAccelerationStructureDescriptor,
};
use std::sync::Arc;

/// Samples traced per Metal compute batch.
const METAL_RT_BATCH: u32 = 32;
const MAX_SOFTBOXES: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct RtInstance {
    c0: [f32; 4], // w: 1 when the mesh has texture coordinates
    c1: [f32; 4],
    c2: [f32; 4],
    offsets: [u32; 4], // idx_offset, vtx_offset, tri_mat_offset, mat_offset
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RtSoftbox {
    dir_hu: [f32; 4],
    u_hv: [f32; 4],
    v_weight: [f32; 4],
    rad_flags: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtParams {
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
    boxes: [RtSoftbox; MAX_SOFTBOXES],
}

/// A shared buffer holding `data`, long enough for one element even when `data` is empty (Metal
/// requires that of a bound argument); bytes past the data are zero.
fn buffer_from_slice<T>(device: &Device, data: &[T]) -> Buffer {
    let len = std::mem::size_of_val(data);
    let size = len.max(std::mem::size_of::<T>()).max(16);
    let buffer = device.new_buffer(size as u64, MTLResourceOptions::StorageModeShared);
    // SAFETY: the new StorageModeShared buffer holds `size >= len` writable bytes that nothing
    // else refers to yet, and `data` holds `len` readable bytes.
    unsafe {
        let contents = buffer.contents().cast::<u8>();
        std::ptr::write_bytes(contents, 0, size);
        std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), contents, len);
    }
    buffer
}

fn pack_materials(scene: &Scene) -> Vec<GpuMaterial> {
    scene
        .instances
        .iter()
        .flat_map(|inst| {
            inst.materials
                .iter()
                .enumerate()
                .map(|(slot, m)| gpu_material(m, scene.lowered_material_for(inst, slot)))
        })
        .collect()
}

/// The lights and environment tables, in a buffer of their own.
fn pack_scene_data(scene: &Scene) -> (Vec<[f32; 4]>, GpuSceneTables) {
    let mut data = Vec::new();
    let tables = append_scene_tables(&mut data, scene);
    (data, tables)
}

/// Which instances have an alpha cutout, and so must call the intersection function.
fn cutout_flags(scene: &Scene) -> Vec<bool> {
    scene.instances.iter().map(|i| i.has_cutout).collect()
}

/// Whether the atlas built from `cached` still holds what `textures` say. A shared texture is
/// known to be the same; otherwise the texels are compared, which costs little beside tracing.
fn same_textures(cached: &[Arc<TextureImage>], textures: &[Arc<TextureImage>]) -> bool {
    cached.len() == textures.len()
        && cached
            .iter()
            .zip(textures)
            .all(|(a, b)| Arc::ptr_eq(a, b) || a == b)
}

fn pack_instances(
    scene: &Scene,
    mesh_meta: &[(u32, u32, u32, usize)],
) -> (
    Vec<MTLAccelerationStructureInstanceDescriptor>,
    Vec<RtInstance>,
) {
    let mut inst_descs = Vec::with_capacity(scene.instances.len());
    let mut rt_instances = Vec::with_capacity(scene.instances.len());
    let mut mat_off = 0u32;
    for inst in &scene.instances {
        let (idx_off, vtx_off, tm_off, _) = mesh_meta[inst.mesh];
        let w = &inst.to_world;
        inst_descs.push(MTLAccelerationStructureInstanceDescriptor {
            transformation_matrix: [
                [w.c0.x, w.c0.y, w.c0.z],
                [w.c1.x, w.c1.y, w.c1.z],
                [w.c2.x, w.c2.y, w.c2.z],
                [w.t.x, w.t.y, w.t.z],
            ],
            options: MTLAccelerationStructureInstanceOptions::DisableTriangleCulling
                | if inst.has_cutout {
                    MTLAccelerationStructureInstanceOptions::NonOpaque
                } else {
                    MTLAccelerationStructureInstanceOptions::Opaque
                },
            mask: 0xff,
            intersection_function_table_offset: 0,
            acceleration_structure_index: inst.mesh as u32,
        });
        let inv = &inst.to_object;
        let data = &scene.meshes[inst.mesh].data;
        let has_uv = |set| f32::from(u8::from(data.uv_set(set).is_some()));
        rt_instances.push(RtInstance {
            c0: [inv.c0.x, inv.c0.y, inv.c0.z, has_uv(0)],
            c1: [inv.c1.x, inv.c1.y, inv.c1.z, has_uv(1)],
            c2: [inv.c2.x, inv.c2.y, inv.c2.z, f32::from_bits(inst.solid)],
            offsets: [idx_off, vtx_off, tm_off, mat_off],
        });
        mat_off += inst.materials.len() as u32;
    }
    (inst_descs, rt_instances)
}

/// Persistent GPU acceleration structures and buffers kept alive across frames.
struct MetalRtCache {
    pos_buf: Buffer,
    nrm_buf: Buffer,
    uv_buf: Buffer,
    tan_buf: Buffer,
    uv1_buf: Buffer,
    color_buf: Buffer,
    idx_buf: Buffer,
    tri_mat_buf: Buffer,
    mesh_meta: Vec<(u32, u32, u32, usize)>,
    blases: Vec<AccelerationStructure>,
    inst_desc_buf: Buffer,
    rt_inst_buf: Buffer,
    rt_mat_buf: Buffer,
    tex_atlas_buf: Buffer,
    tex_table_buf: Buffer,
    /// The textures in the atlas.
    textures: Vec<Arc<TextureImage>>,
    scene_data_buf: Buffer,
    tables: GpuSceneTables,
    cutout_flags: Vec<bool>,
    tlas: AccelerationStructure,
    tlas_size: u64,
    scratch: Buffer,
    has_instances: bool,
    // Reusable output buffers keyed by pixel count.
    out_pixels: usize,
    accum_buf: Buffer,
    guide_a_buf: Buffer,
    guide_n_buf: Buffer,
    params_buf: Buffer,
    /// Holds `cutout_intersection`; this cache's buffers are bound into it before every render.
    cutout_table: IntersectionFunctionTable,
}

/// Reusable Apple Silicon hardware ray-tracing session (`MTLAccelerationStructure`).
///
/// Retains hardware BLAS/TLAS acceleration structures and geometry/material/output buffers across
/// calls via [`SceneDepsGraph`] so camera orbits and material edits skip rebuilds entirely.
pub struct MetalRtSession {
    device: Device,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
    /// `cutout_intersection`, for the function table of each cache.
    cutout: FunctionHandle,
    depsgraph: SceneDepsGraph,
    /// Boxed to keep the session small for callers that hold it in an enum.
    cache: Option<Box<MetalRtCache>>,
    pub adapter: String,
}

impl MetalRtSession {
    pub fn new() -> Result<Self, GpuError> {
        let device = Device::system_default().ok_or(GpuError::NoAdapter)?;
        if !device.supports_raytracing() {
            return Err(GpuError::Unsupported(
                "system Metal device does not support hardware ray tracing (MTLAccelerationStructure)",
            ));
        }
        let adapter = format!("{} (MetalRT hardware)", device.name());
        let queue = device.new_command_queue();
        let options = CompileOptions::new();
        let lib = device
            .new_library_with_source(include_str!("metal_rt.msl"), &options)
            .map_err(GpuError::Device)?;
        let func = lib
            .get_function("metal_rt_main", None)
            .map_err(GpuError::Device)?;
        let cutout = lib
            .get_function("cutout_intersection", None)
            .map_err(GpuError::Device)?;
        let linked = LinkedFunctions::new();
        linked.set_functions(&[&cutout]);
        let descriptor = ComputePipelineDescriptor::new();
        descriptor.set_compute_function(Some(&func));
        descriptor.set_linked_functions(&linked);
        let pipeline = device
            .new_compute_pipeline_state(&descriptor)
            .map_err(GpuError::Device)?;
        let cutout = pipeline
            .function_handle_with_function(&cutout)
            .ok_or_else(|| GpuError::Device("no handle for cutout_intersection".to_owned()))?
            .to_owned();
        Ok(Self {
            device,
            queue,
            pipeline,
            cutout,
            depsgraph: SceneDepsGraph::new(),
            cache: None,
            adapter,
        })
    }

    /// Returns incremental rebuild counters tracked by the internal [`SceneDepsGraph`].
    pub fn stats(&self) -> DepsGraphStats {
        self.depsgraph.stats
    }

    /// Drops cached hardware acceleration structures, forcing a full rebuild on the next render.
    pub fn clear_cache(&mut self) {
        self.cache = None;
        self.depsgraph.invalidate();
    }

    /// Fallible variant of [`Self::render_scene`] that rejects scenes using custom
    /// [`crate::MaterialGraph`] topologies not lowerable to MSL (ADR 0014).
    pub fn try_render_scene(
        &self,
        scene: &Scene,
        cam: &Camera,
        set: &Settings,
        grade: &Grade,
        denoise: bool,
    ) -> Result<GpuRendered, &'static str> {
        if scene.has_unsupported_gpu_materials() {
            return Err(
                "metal-rt backend does not support this custom MaterialGraph topology; use --backend cpu",
            );
        }
        #[allow(deprecated)]
        Ok(self.render_scene(scene, cam, set, grade, denoise))
    }

    /// Fallible variant of [`Self::render_scene_cached`] that rejects scenes using custom
    /// [`crate::MaterialGraph`] topologies not lowerable to MSL (ADR 0014).
    pub fn try_render_scene_cached(
        &mut self,
        scene: &Scene,
        cam: &Camera,
        set: &Settings,
        grade: &Grade,
        denoise: bool,
    ) -> Result<GpuRendered, &'static str> {
        let film = self.try_trace_cached(scene, cam, set, denoise)?;
        Ok(self.rendered(&film, set, grade, denoise))
    }

    /// Traces `scene` into a [`Film`] that is not yet developed, so that several traces add up
    /// to one picture, reusing what [`Self::try_render_scene_cached`] cached. `guides` keeps
    /// what the denoiser needs.
    pub fn try_trace_cached(
        &mut self,
        scene: &Scene,
        cam: &Camera,
        set: &Settings,
        guides: bool,
    ) -> Result<Film, &'static str> {
        if scene.has_unsupported_gpu_materials() {
            return Err(
                "metal-rt backend does not support this custom MaterialGraph topology; use --backend cpu",
            );
        }
        Ok(self.trace(scene, cam, set, guides))
    }

    fn rendered(&self, film: &Film, set: &Settings, grade: &Grade, denoise: bool) -> GpuRendered {
        GpuRendered {
            rgb: film.develop(grade, denoise),
            width: film.width(),
            height: film.height(),
            max_spp: set.spp.max(1),
            mean_spp: film.mean_spp(),
            seed: set.seed,
            adapter: self.adapter.clone(),
            denoised: denoise,
        }
    }

    /// Convenience one-shot wrapper for callers that only hold `&self`.
    /// Prefer [`Self::try_render_scene_cached`] for multi-frame animations and interactive orbits.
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
        assert!(
            !scene.has_unsupported_gpu_materials(),
            "metal-rt backend does not support this custom MaterialGraph topology; call try_render_scene or use --backend cpu"
        );
        let mut temp = Self {
            device: self.device.clone(),
            queue: self.queue.clone(),
            pipeline: self.pipeline.clone(),
            cutout: self.cutout.clone(),
            depsgraph: SceneDepsGraph::new(),
            cache: None,
            adapter: self.adapter.clone(),
        };
        #[allow(deprecated)]
        temp.render_scene_cached(scene, cam, set, grade, denoise)
    }

    /// Builds or incrementally updates persistent hardware BLAS/TLAS acceleration structures for
    /// `scene` according to [`SceneDepsGraph`] dirty flags, then traces `cam` on Apple Silicon RT
    /// cores and finishes with the CPU reference [`develop`] post pipeline (plus optional
    /// guiding-pass denoising via [`crate::denoise`]).
    #[deprecated(
        note = "use try_render_scene_cached to fail explicitly on unsupported MaterialGraph scenes"
    )]
    pub fn render_scene_cached(
        &mut self,
        scene: &Scene,
        cam: &Camera,
        set: &Settings,
        grade: &Grade,
        denoise: bool,
    ) -> GpuRendered {
        let film = self
            .try_trace_cached(scene, cam, set, denoise)
            .unwrap_or_else(|e| panic!("{e}"));
        self.rendered(&film, set, grade, denoise)
    }

    fn trace(&mut self, scene: &Scene, cam: &Camera, set: &Settings, guides: bool) -> Film {
        // Command buffers, encoders and the arrays of a build are autoreleased and hold what
        // they refer to, and the threads that render have no pool of their own: without this
        // one every scene that was ever built would stay in memory.
        autoreleasepool(|| self.trace_in_pool(scene, cam, set, guides))
    }

    fn trace_in_pool(&mut self, scene: &Scene, cam: &Camera, set: &Settings, guides: bool) -> Film {
        let width = set.width.max(1) as u32;
        let height = set.height.max(1) as u32;
        let spp = set.spp.max(1);
        let n_pixels = (width as usize) * (height as usize);
        let out_bytes = (n_pixels * 16) as u64;

        let flags = if self.cache.is_none() {
            self.depsgraph.invalidate();
            self.depsgraph.evaluate(scene)
        } else {
            self.depsgraph.evaluate(scene)
        };

        self.sync_cache(scene, flags, n_pixels, out_bytes);
        let cache = self.cache.as_mut().expect("cache populated by sync_cache");
        // With a noise threshold the pixels' error estimates lie after their sums.
        let accum_bytes = if set.noise > 0.0 {
            out_bytes * 2
        } else {
            out_bytes
        };
        if cache.accum_buf.length() < accum_bytes {
            cache.accum_buf = self
                .device
                .new_buffer(accum_bytes, MTLResourceOptions::StorageModeShared);
        }

        let forward = (cam.target - cam.eye).norm();
        let right = forward.cross(cam.up).norm();
        let up = right.cross(forward);
        let half = libm::tanf(cam.fov * PI / 360.0);
        let aspect = set.width as f32 / set.height as f32;

        let mut boxes = [RtSoftbox::default(); MAX_SOFTBOXES];
        let box_count = scene.env.boxes.len().min(MAX_SOFTBOXES);
        for (i, (b, &w)) in scene
            .env
            .boxes
            .iter()
            .zip(&scene.env.weights)
            .take(box_count)
            .enumerate()
        {
            boxes[i] = RtSoftbox {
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

        let gm = &scene.ground.material;
        let ground = gpu_material(gm, None);
        let mut tables = cache.tables;
        tables.scene[2] = u32::from(scene.has_transmission());
        tables.scene[3] = scene.coverage_bits();
        let tables = tables.under(set, scene);
        let mut params = RtParams {
            size: [width, height, 0, spp],
            cfg: [
                set.depth.max(1),
                set.seed,
                box_count as u32,
                u32::from(cache.has_instances),
            ],
            flags: [
                if set.multi_ggx { 1.0 } else { 0.0 },
                set.shadow_terminator,
                gpu_ground_z(scene.ground.z),
                set.noise.max(0.0),
            ],
            tables,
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
            ground_extra: ground.extra,
            ground_absorb_cutoff: ground.absorb_cutoff,
            boxes,
        };

        let table_buffers = [
            &cache.idx_buf,
            &cache.uv_buf,
            &cache.tri_mat_buf,
            &cache.rt_inst_buf,
            &cache.rt_mat_buf,
            &cache.tex_atlas_buf,
            &cache.tex_table_buf,
            &cache.uv1_buf,
            &cache.color_buf,
        ];
        for (index, buffer) in (0u64..).zip(table_buffers) {
            cache.cutout_table.set_buffer(index, Some(buffer), 0);
        }

        let grid = MTLSize::new(width.into(), height.into(), 1);
        let tg = MTLSize::new(8, 8, 1);

        let mut done = 0u32;
        while done < spp {
            let count = METAL_RT_BATCH.min(spp - done);
            params.size = [width, height, done, count];
            // SAFETY: `params_buf` is StorageModeShared with size `size_of::<RtParams>()`,
            // and the previous batch's command buffer has completed before we overwrite it.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    &params as *const RtParams as *const u8,
                    cache.params_buf.contents() as *mut u8,
                    std::mem::size_of::<RtParams>(),
                );
            }
            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pipeline);
            enc.set_buffer(0, Some(&cache.params_buf), 0);
            enc.set_acceleration_structure(1, Some(cache.tlas.as_ref()));
            enc.set_buffer(2, Some(&cache.pos_buf), 0);
            enc.set_buffer(3, Some(&cache.nrm_buf), 0);
            enc.set_buffer(4, Some(&cache.idx_buf), 0);
            enc.set_buffer(5, Some(&cache.tri_mat_buf), 0);
            enc.set_buffer(6, Some(&cache.rt_inst_buf), 0);
            enc.set_buffer(7, Some(&cache.rt_mat_buf), 0);
            enc.set_buffer(8, Some(&cache.accum_buf), 0);
            enc.set_buffer(9, Some(&cache.guide_a_buf), 0);
            enc.set_buffer(10, Some(&cache.guide_n_buf), 0);
            enc.set_buffer(11, Some(&cache.uv_buf), 0);
            enc.set_buffer(12, Some(&cache.tan_buf), 0);
            enc.set_buffer(13, Some(&cache.tex_atlas_buf), 0);
            enc.set_buffer(14, Some(&cache.tex_table_buf), 0);
            enc.set_buffer(15, Some(&cache.scene_data_buf), 0);
            enc.set_intersection_function_table(16, Some(&cache.cutout_table));
            enc.set_buffer(17, Some(&cache.uv1_buf), 0);
            enc.set_buffer(18, Some(&cache.color_buf), 0);
            for blas in &cache.blases {
                enc.use_resource(blas.as_ref(), MTLResourceUsage::Read);
            }
            enc.dispatch_threads(grid, tg);
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            done += count;
        }

        // SAFETY: All command buffers completed before reading StorageModeShared buffers;
        // each buffer holds `n_pixels` packed `[f32; 4]` elements.
        let read_vec4 = |buf: &Buffer| -> Vec<[f32; 4]> {
            unsafe {
                let ptr = buf.contents() as *const [f32; 4];
                std::slice::from_raw_parts(ptr, n_pixels).to_vec()
            }
        };

        let color = read_vec4(&cache.accum_buf);
        let guides = guides.then(|| Guides {
            albedo_depth: read_vec4(&cache.guide_a_buf),
            normal_luma2: read_vec4(&cache.guide_n_buf),
        });
        Film::new(width as usize, height as usize, color, guides)
    }

    fn sync_cache(&mut self, scene: &Scene, flags: DirtyFlags, n_pixels: usize, out_bytes: u64) {
        if self.cache.is_none() || flags.needs_blas_rebuild() {
            self.cache = Some(Box::new(self.build_full_cache(scene, n_pixels, out_bytes)));
            return;
        }
        let cache = self.cache.as_mut().expect("cache exists");
        if !same_textures(&cache.textures, &scene.textures) {
            let (atlas, table) = pack_texture_atlas(scene);
            cache.tex_atlas_buf = buffer_from_slice(&self.device, &atlas);
            cache.tex_table_buf = buffer_from_slice(&self.device, &table);
        }
        cache.textures.clone_from(&scene.textures);
        if cache.out_pixels != n_pixels {
            cache.accum_buf = self
                .device
                .new_buffer(out_bytes, MTLResourceOptions::StorageModeShared);
            cache.guide_a_buf = self
                .device
                .new_buffer(out_bytes, MTLResourceOptions::StorageModeShared);
            cache.guide_n_buf = self
                .device
                .new_buffer(out_bytes, MTLResourceOptions::StorageModeShared);
            cache.out_pixels = n_pixels;
        }

        if flags.needs_material_upload() {
            let rt_materials = pack_materials(scene);
            let mat_bytes = std::mem::size_of_val(rt_materials.as_slice()) as u64;
            if mat_bytes > 0 && mat_bytes <= cache.rt_mat_buf.length() {
                // SAFETY: `rt_mat_buf` is StorageModeShared and no command buffer is in flight.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        rt_materials.as_ptr() as *const u8,
                        cache.rt_mat_buf.contents() as *mut u8,
                        mat_bytes as usize,
                    );
                }
            } else {
                cache.rt_mat_buf = buffer_from_slice(&self.device, &rt_materials);
            }
        }

        if flags.contains(DirtyFlags::LIGHTS) {
            let (data, tables) = pack_scene_data(scene);
            cache.scene_data_buf = buffer_from_slice(&self.device, &data);
            cache.tables = tables;
        }

        let cutouts = cutout_flags(scene);
        if flags.needs_tlas_rebuild() || cutouts != cache.cutout_flags {
            cache.cutout_flags = cutouts;
            let (inst_descs, rt_instances) = pack_instances(scene, &cache.mesh_meta);
            let has_instances = !scene.instances.is_empty();
            cache.inst_desc_buf = buffer_from_slice(&self.device, &inst_descs);
            cache.rt_inst_buf = buffer_from_slice(&self.device, &rt_instances);
            cache.has_instances = has_instances;

            let tlas_desc = InstanceAccelerationStructureDescriptor::descriptor();
            let blas_refs: Vec<&metal::AccelerationStructureRef> =
                cache.blases.iter().map(|b| b.as_ref()).collect();
            let blas_arr = Array::<AccelerationStructure>::from_slice(&blas_refs);
            tlas_desc.set_instanced_acceleration_structures(blas_arr);
            tlas_desc.set_instance_descriptor_buffer(&cache.inst_desc_buf);
            tlas_desc.set_instance_count(scene.instances.len() as u64);
            tlas_desc.set_instance_descriptor_stride(std::mem::size_of::<
                MTLAccelerationStructureInstanceDescriptor,
            >() as u64);
            let tlas_sizes = self
                .device
                .acceleration_structure_sizes_with_descriptor(tlas_desc.as_ref());
            if tlas_sizes.acceleration_structure_size > cache.tlas_size {
                let new_size = tlas_sizes.acceleration_structure_size.max(256);
                cache.tlas = self.device.new_acceleration_structure_with_size(new_size);
                cache.tlas_size = new_size;
            }
            if tlas_sizes.build_scratch_buffer_size > cache.scratch.length() {
                cache.scratch = self.device.new_buffer(
                    tlas_sizes.build_scratch_buffer_size.max(256),
                    MTLResourceOptions::StorageModePrivate,
                );
            }
            if has_instances {
                let cmd = self.queue.new_command_buffer();
                let enc = cmd.new_acceleration_structure_command_encoder();
                enc.build_acceleration_structure(
                    cache.tlas.as_ref(),
                    tlas_desc.as_ref(),
                    &cache.scratch,
                    0,
                );
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
            }
        }
    }

    fn build_full_cache(&self, scene: &Scene, n_pixels: usize, out_bytes: u64) -> MetalRtCache {
        let mut all_pos: Vec<[f32; 4]> = Vec::new();
        let mut all_nrm: Vec<[f32; 4]> = Vec::new();
        let mut all_uv: Vec<[f32; 2]> = Vec::new();
        let mut all_tan: Vec<[f32; 4]> = Vec::new();
        let mut all_uv1: Vec<[f32; 2]> = Vec::new();
        let mut all_color: Vec<[f32; 4]> = Vec::new();
        let mut all_idx: Vec<u32> = Vec::new();
        let mut all_tri_mat: Vec<u32> = Vec::new();
        let mut mesh_meta: Vec<(u32, u32, u32, usize)> = Vec::with_capacity(scene.meshes.len());

        for mesh in &scene.meshes {
            let vtx_off = all_pos.len() as u32;
            let idx_off = all_idx.len() as u32;
            let tm_off = all_tri_mat.len() as u32;
            let has_uv = mesh.data.uv.len() == mesh.data.pos.len();
            let has_tan = mesh.data.tangent.len() == mesh.data.pos.len();
            let has_color = mesh.data.color.len() == mesh.data.pos.len();
            // A mesh without a second set of coordinates reads its first one there.
            let second = mesh.data.uv_set(1);
            for (vi, (&p, &n)) in mesh.data.pos.iter().zip(&mesh.data.nrm).enumerate() {
                all_uv1.push(second.map_or([0.0, 0.0], |uv| uv[vi]));
                all_color.push(if has_color {
                    mesh.data.color[vi]
                } else {
                    [1.0; 4]
                });
                all_pos.push([p.x, p.y, p.z, 1.0]);
                all_nrm.push([n.x, n.y, n.z, 0.0]);
                all_uv.push(if has_uv { mesh.data.uv[vi] } else { [0.0, 0.0] });
                all_tan.push(if has_tan {
                    mesh.data.tangent[vi]
                } else {
                    [1.0, 0.0, 0.0, 1.0]
                });
            }
            for &(tri, slot) in &mesh.data.tris {
                all_idx.push(tri[0]);
                all_idx.push(tri[1]);
                all_idx.push(tri[2]);
                all_tri_mat.push(u32::from(slot));
            }
            mesh_meta.push((idx_off, vtx_off, tm_off, mesh.data.tris.len()));
        }

        let pos_buf = buffer_from_slice(&self.device, &all_pos);
        let nrm_buf = buffer_from_slice(&self.device, &all_nrm);
        let uv_buf = buffer_from_slice(&self.device, &all_uv);
        let tan_buf = buffer_from_slice(&self.device, &all_tan);
        let uv1_buf = buffer_from_slice(&self.device, &all_uv1);
        let color_buf = buffer_from_slice(&self.device, &all_color);
        let idx_buf = buffer_from_slice(&self.device, &all_idx);
        let tri_mat_buf = buffer_from_slice(&self.device, &all_tri_mat);
        let (tex_atlas, tex_table) = pack_texture_atlas(scene);
        let tex_atlas_buf = buffer_from_slice(&self.device, &tex_atlas);
        let tex_table_buf = buffer_from_slice(&self.device, &tex_table);
        let (scene_data, tables) = pack_scene_data(scene);
        let scene_data_buf = buffer_from_slice(&self.device, &scene_data);

        let mut blases: Vec<AccelerationStructure> = Vec::with_capacity(scene.meshes.len());
        let mut blas_descs: Vec<PrimitiveAccelerationStructureDescriptor> =
            Vec::with_capacity(scene.meshes.len());
        let mut max_scratch: u64 = 1024;
        for &(idx_off, vtx_off, _, tri_count) in &mesh_meta {
            let geom = AccelerationStructureTriangleGeometryDescriptor::descriptor();
            geom.set_vertex_buffer(Some(&pos_buf));
            geom.set_vertex_buffer_offset(u64::from(vtx_off) * 16);
            geom.set_vertex_stride(16);
            geom.set_vertex_format(MTLAttributeFormat::Float3);
            geom.set_index_buffer(Some(&idx_buf));
            geom.set_index_buffer_offset(u64::from(idx_off) * 4);
            geom.set_index_type(MTLIndexType::UInt32);
            geom.set_triangle_count(tri_count as u64);
            geom.set_opaque(true);

            let geom_arr =
                Array::<AccelerationStructureGeometryDescriptor>::from_slice(&[geom.as_ref()]);
            let prim_desc = PrimitiveAccelerationStructureDescriptor::descriptor();
            prim_desc.set_geometry_descriptors(geom_arr);

            let sizes = self
                .device
                .acceleration_structure_sizes_with_descriptor(prim_desc.as_ref());
            let blas = self
                .device
                .new_acceleration_structure_with_size(sizes.acceleration_structure_size.max(256));
            max_scratch = max_scratch.max(sizes.build_scratch_buffer_size);
            blases.push(blas);
            blas_descs.push(prim_desc);
        }

        let (inst_descs, rt_instances) = pack_instances(scene, &mesh_meta);
        let rt_materials = pack_materials(scene);
        let has_instances = !scene.instances.is_empty();
        let inst_desc_buf = buffer_from_slice(&self.device, &inst_descs);
        let rt_inst_buf = buffer_from_slice(&self.device, &rt_instances);
        let rt_mat_buf = buffer_from_slice(&self.device, &rt_materials);

        let tlas_desc = InstanceAccelerationStructureDescriptor::descriptor();
        let blas_refs: Vec<&metal::AccelerationStructureRef> =
            blases.iter().map(|b| b.as_ref()).collect();
        let blas_arr = Array::<AccelerationStructure>::from_slice(&blas_refs);
        tlas_desc.set_instanced_acceleration_structures(blas_arr);
        tlas_desc.set_instance_descriptor_buffer(&inst_desc_buf);
        tlas_desc.set_instance_count(scene.instances.len() as u64);
        tlas_desc.set_instance_descriptor_stride(std::mem::size_of::<
            MTLAccelerationStructureInstanceDescriptor,
        >() as u64);
        let tlas_sizes = self
            .device
            .acceleration_structure_sizes_with_descriptor(tlas_desc.as_ref());
        let tlas_size = tlas_sizes.acceleration_structure_size.max(256);
        let tlas = self.device.new_acceleration_structure_with_size(tlas_size);
        max_scratch = max_scratch.max(tlas_sizes.build_scratch_buffer_size);
        let scratch = self
            .device
            .new_buffer(max_scratch.max(256), MTLResourceOptions::StorageModePrivate);

        if !blases.is_empty() {
            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_acceleration_structure_command_encoder();
            for (blas, desc) in blases.iter().zip(&blas_descs) {
                enc.build_acceleration_structure(blas.as_ref(), desc.as_ref(), &scratch, 0);
            }
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
        }
        if has_instances {
            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_acceleration_structure_command_encoder();
            enc.build_acceleration_structure(tlas.as_ref(), tlas_desc.as_ref(), &scratch, 0);
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
        }

        let accum_buf = self
            .device
            .new_buffer(out_bytes, MTLResourceOptions::StorageModeShared);
        let guide_a_buf = self
            .device
            .new_buffer(out_bytes, MTLResourceOptions::StorageModeShared);
        let guide_n_buf = self
            .device
            .new_buffer(out_bytes, MTLResourceOptions::StorageModeShared);
        let params_buf = self.device.new_buffer(
            std::mem::size_of::<RtParams>() as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let table_descriptor = IntersectionFunctionTableDescriptor::new();
        table_descriptor.set_function_count(1);
        let cutout_table = self
            .pipeline
            .new_intersection_function_table_with_descriptor(&table_descriptor);
        cutout_table.set_function(&self.cutout, 0);

        MetalRtCache {
            cutout_table,
            pos_buf,
            nrm_buf,
            uv_buf,
            tan_buf,
            uv1_buf,
            color_buf,
            idx_buf,
            tri_mat_buf,
            mesh_meta,
            blases,
            inst_desc_buf,
            rt_inst_buf,
            rt_mat_buf,
            tex_atlas_buf,
            tex_table_buf,
            textures: scene.textures.clone(),
            scene_data_buf,
            tables,
            cutout_flags: cutout_flags(scene),
            tlas,
            tlas_size,
            scratch,
            has_instances,
            out_pixels: n_pixels,
            accum_buf,
            guide_a_buf,
            guide_n_buf,
            params_buf,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_buffer_is_padded_with_zeros_not_with_what_follows_the_data() {
        let Some(device) = Device::system_default() else {
            eprintln!("SKIPPED: no Metal device");
            return;
        };
        let data = [u32::MAX; 4];
        let buffer = buffer_from_slice(&device, &data[..1]);
        // SAFETY: the buffer is StorageModeShared and at least 16 bytes long.
        let words = unsafe { std::slice::from_raw_parts(buffer.contents() as *const u32, 4) };
        assert_eq!(words, [u32::MAX, 0, 0, 0]);

        let empty: [[u32; 16]; 0] = [];
        assert_eq!(buffer_from_slice(&device, &empty).length(), 64);
    }
}
