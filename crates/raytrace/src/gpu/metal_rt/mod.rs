//! Native Apple Silicon MetalRT (`MTLAccelerationStructure` + `metal::raytracing::intersector`)
//! hardware ray-tracing backend with persistent BLAS/TLAS caching driven by [`SceneDepsGraph`].
//!
//! Uses `metal = "0.33"` directly on macOS so Apple Silicon RT cores execute BVH traversal and
//! ray-triangle intersection in silicon:
//! - Camera-only changes reuse vertex buffers, material buffers, BLAS and TLAS verbatim.
//! - Material-only changes upload only `rt_mat_buf` (BLAS and TLAS stay resident).
//! - Transform-only changes update instance buffers and rebuild/refit TLAS only (BLAS stays
//!   resident).
//! - Geometry changes rebuild BLAS and TLAS.
//!
//! Per ADR 0014, the CPU path tracer remains the reference oracle.

use crate::depsgraph::{DepsGraphStats, DirtyFlags, SceneDepsGraph};
use crate::gpu::{GpuError, GpuRendered};
use crate::math::{v3, PI, V3};
use crate::post::{develop, Grade};
use crate::render::{Camera, Settings};
use crate::scene::Scene;
use metal::{
    AccelerationStructure, AccelerationStructureGeometryDescriptor,
    AccelerationStructureTriangleGeometryDescriptor, Array, Buffer, CommandQueue, CompileOptions,
    ComputePipelineState, Device, InstanceAccelerationStructureDescriptor,
    MTLAccelerationStructureInstanceDescriptor, MTLAccelerationStructureInstanceOptions,
    MTLAttributeFormat, MTLIndexType, MTLResourceOptions, MTLResourceUsage, MTLSize,
    PrimitiveAccelerationStructureDescriptor,
};
use std::ffi::c_void;

/// Samples traced per Metal compute batch.
const METAL_RT_BATCH: u32 = 32;
const MAX_SOFTBOXES: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct RtInstance {
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
    offsets: [u32; 4], // idx_offset, vtx_offset, tri_mat_offset, mat_offset
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtMaterial {
    base_rough: [f32; 4],
    props: [f32; 4],
    emission_metal: [f32; 4],
    tex_ids: [i32; 4],
    tex_params: [f32; 4],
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
    cam_eye: [f32; 4],
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    ground_other: [f32; 4],
    ground_grad: [f32; 4],
    ground_base: [f32; 4],
    ground_props: [f32; 4],
    boxes: [RtSoftbox; MAX_SOFTBOXES],
}

fn buffer_from_slice<T>(device: &Device, data: &[T]) -> Buffer {
    let bytes = std::mem::size_of_val(data).max(16) as u64;
    if data.is_empty() {
        return device.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
    }
    device.new_buffer_with_data(
        data.as_ptr() as *const c_void,
        bytes,
        MTLResourceOptions::StorageModeShared,
    )
}

fn pack_materials(scene: &Scene) -> Vec<RtMaterial> {
    let mut rt_materials: Vec<RtMaterial> = Vec::new();
    for inst in &scene.instances {
        for (slot, m) in inst.materials.iter().enumerate() {
            if let Some(lm) = scene.lowered_material_for(inst, slot) {
                rt_materials.push(RtMaterial {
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
                    tex_params: [lm.normal_scale, 0.0, 0.0, 0.0],
                });
            } else {
                rt_materials.push(RtMaterial {
                    base_rough: [m.base.x, m.base.y, m.base.z, m.roughness],
                    props: [m.f0, m.glow, m.grain, m.sheen],
                    emission_metal: [0.0; 4],
                    tex_ids: [-1; 4],
                    tex_params: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }
    }
    rt_materials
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
                | MTLAccelerationStructureInstanceOptions::Opaque,
            mask: 0xff,
            intersection_function_table_offset: 0,
            acceleration_structure_index: inst.mesh as u32,
        });
        let inv = &inst.to_object;
        rt_instances.push(RtInstance {
            c0: [inv.c0.x, inv.c0.y, inv.c0.z, 0.0],
            c1: [inv.c1.x, inv.c1.y, inv.c1.z, 0.0],
            c2: [inv.c2.x, inv.c2.y, inv.c2.z, 0.0],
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
    idx_buf: Buffer,
    tri_mat_buf: Buffer,
    mesh_meta: Vec<(u32, u32, u32, usize)>,
    blases: Vec<AccelerationStructure>,
    inst_desc_buf: Buffer,
    rt_inst_buf: Buffer,
    rt_mat_buf: Buffer,
    tex_atlas_buf: Buffer,
    tex_table_buf: Buffer,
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
}

/// Reusable Apple Silicon hardware ray-tracing session (`MTLAccelerationStructure`).
///
/// Retains hardware BLAS/TLAS acceleration structures and geometry/material/output buffers across
/// calls via [`SceneDepsGraph`] so camera orbits and material edits skip rebuilds entirely.
pub struct MetalRtSession {
    device: Device,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
    depsgraph: SceneDepsGraph,
    cache: Option<MetalRtCache>,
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
        let pipeline = device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(GpuError::Device)?;
        Ok(Self {
            device,
            queue,
            pipeline,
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
        if scene.has_unsupported_gpu_materials() {
            return Err(
                "metal-rt backend does not support this custom MaterialGraph topology; use --backend cpu",
            );
        }
        #[allow(deprecated)]
        Ok(self.render_scene_cached(scene, cam, set, grade, denoise))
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
        assert!(
            !scene.has_unsupported_gpu_materials(),
            "metal-rt backend does not support this custom MaterialGraph topology; call try_render_scene_cached or use --backend cpu"
        );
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
        let cache = self.cache.as_ref().expect("cache populated by sync_cache");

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
                scene.ground.z,
                0.0,
            ],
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
            boxes,
        };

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

        let raw = read_vec4(&cache.accum_buf);
        let linear: Vec<V3> = if denoise {
            let ga = read_vec4(&cache.guide_a_buf);
            let gn = read_vec4(&cache.guide_n_buf);
            let clean = crate::denoise::denoise_from_gpu_guides(
                &raw,
                &ga,
                &gn,
                width as usize,
                height as usize,
                spp as f32,
                true,
            );
            clean.into_iter().map(|c| v3(c[0], c[1], c[2])).collect()
        } else {
            let inv = 1.0 / spp as f32;
            raw.into_iter()
                .map(|c| {
                    v3(
                        if c[0].is_finite() {
                            (c[0] * inv).max(0.0)
                        } else {
                            0.0
                        },
                        if c[1].is_finite() {
                            (c[1] * inv).max(0.0)
                        } else {
                            0.0
                        },
                        if c[2].is_finite() {
                            (c[2] * inv).max(0.0)
                        } else {
                            0.0
                        },
                    )
                })
                .collect()
        };

        let rgb = develop(&linear, width as usize, height as usize, grade);
        GpuRendered {
            rgb,
            width: width as usize,
            height: height as usize,
            max_spp: spp,
            seed: set.seed,
            adapter: self.adapter.clone(),
            denoised: denoise,
        }
    }

    fn sync_cache(&mut self, scene: &Scene, flags: DirtyFlags, n_pixels: usize, out_bytes: u64) {
        if self.cache.is_none() || flags.needs_blas_rebuild() {
            self.cache = Some(self.build_full_cache(scene, n_pixels, out_bytes));
            return;
        }
        let cache = self.cache.as_mut().expect("cache exists");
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

        if flags.needs_tlas_rebuild() {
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
        let mut all_idx: Vec<u32> = Vec::new();
        let mut all_tri_mat: Vec<u32> = Vec::new();
        let mut mesh_meta: Vec<(u32, u32, u32, usize)> = Vec::with_capacity(scene.meshes.len());

        for mesh in &scene.meshes {
            let vtx_off = all_pos.len() as u32;
            let idx_off = all_idx.len() as u32;
            let tm_off = all_tri_mat.len() as u32;
            let has_uv = mesh.data.uv.len() == mesh.data.pos.len();
            let has_tan = mesh.data.tangent.len() == mesh.data.pos.len();
            for (vi, (&p, &n)) in mesh.data.pos.iter().zip(&mesh.data.nrm).enumerate() {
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
        let idx_buf = buffer_from_slice(&self.device, &all_idx);
        let tri_mat_buf = buffer_from_slice(&self.device, &all_tri_mat);
        let (tex_atlas, tex_table) = crate::gpu::bvh::pack_texture_atlas(scene);
        let tex_atlas_buf = buffer_from_slice(&self.device, &tex_atlas);
        let tex_table_buf = buffer_from_slice(&self.device, &tex_table);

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

        MetalRtCache {
            pos_buf,
            nrm_buf,
            uv_buf,
            tan_buf,
            idx_buf,
            tri_mat_buf,
            mesh_meta,
            blases,
            inst_desc_buf,
            rt_inst_buf,
            rt_mat_buf,
            tex_atlas_buf,
            tex_table_buf,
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
