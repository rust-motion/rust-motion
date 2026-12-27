//! Native Apple Silicon MetalRT (`MTLAccelerationStructure` + `metal::raytracing::intersector`)
//! hardware ray-tracing backend.
//!
//! Uses `metal = "0.33"` directly on macOS so Apple Silicon RT cores execute BVH traversal and
//! ray-triangle intersection in silicon. Per ADR 0014, the CPU path tracer remains the reference
//! oracle.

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

/// Reusable Apple Silicon hardware ray-tracing session (`MTLAccelerationStructure`).
pub struct MetalRtSession {
    device: Device,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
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
            adapter,
        })
    }

    /// Builds hardware BLAS + TLAS acceleration structures for `scene` and traces it on Apple
    /// Silicon RT cores, finishing with the CPU reference [`develop`] post pipeline (and optional
    /// guiding-pass denoising via [`crate::denoise`]).
    pub fn render_scene(
        &self,
        scene: &Scene,
        cam: &Camera,
        set: &Settings,
        grade: &Grade,
        denoise: bool,
    ) -> GpuRendered {
        let width = set.width.max(1) as u32;
        let height = set.height.max(1) as u32;
        let spp = set.spp.max(1);

        // 1. Pack vertex positions, smooth normals, triangle indices and per-triangle material slots.
        let mut all_pos: Vec<[f32; 4]> = Vec::new();
        let mut all_nrm: Vec<[f32; 4]> = Vec::new();
        let mut all_idx: Vec<u32> = Vec::new();
        let mut all_tri_mat: Vec<u32> = Vec::new();
        let mut mesh_meta: Vec<(u32, u32, u32, usize)> = Vec::with_capacity(scene.meshes.len());

        for mesh in &scene.meshes {
            let vtx_off = all_pos.len() as u32;
            let idx_off = all_idx.len() as u32;
            let tm_off = all_tri_mat.len() as u32;
            for (&p, &n) in mesh.data.pos.iter().zip(&mesh.data.nrm) {
                all_pos.push([p.x, p.y, p.z, 1.0]);
                all_nrm.push([n.x, n.y, n.z, 0.0]);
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
        let idx_buf = buffer_from_slice(&self.device, &all_idx);
        let tri_mat_buf = buffer_from_slice(&self.device, &all_tri_mat);

        // 2. Build one hardware BLAS per unique mesh.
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

        // 3. Build instance descriptors and metadata table (matching scene.instances order).
        let mut inst_descs: Vec<MTLAccelerationStructureInstanceDescriptor> =
            Vec::with_capacity(scene.instances.len());
        let mut rt_instances: Vec<RtInstance> = Vec::with_capacity(scene.instances.len());
        let mut rt_materials: Vec<RtMaterial> = Vec::new();

        for inst in &scene.instances {
            let (idx_off, vtx_off, tm_off, _) = mesh_meta[inst.mesh];
            let mat_off = rt_materials.len() as u32;
            for m in &inst.materials {
                rt_materials.push(RtMaterial {
                    base_rough: [m.base.x, m.base.y, m.base.z, m.roughness],
                    props: [m.f0, m.glow, m.grain, m.sheen],
                });
            }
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
        }

        let has_instances = !scene.instances.is_empty();
        let inst_desc_buf = buffer_from_slice(&self.device, &inst_descs);
        let rt_inst_buf = buffer_from_slice(&self.device, &rt_instances);
        let rt_mat_buf = buffer_from_slice(&self.device, &rt_materials);

        // 4. Build hardware TLAS over all instances referencing the BLAS array.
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
        let tlas = self
            .device
            .new_acceleration_structure_with_size(tlas_sizes.acceleration_structure_size.max(256));
        max_scratch = max_scratch.max(tlas_sizes.build_scratch_buffer_size);
        let scratch = self
            .device
            .new_buffer(max_scratch.max(256), MTLResourceOptions::StorageModePrivate);

        // Encode BLAS builds first, then TLAS build.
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

        // 5. Prepare params + output buffers in unified shared memory.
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
                u32::from(has_instances),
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

        let n_pixels = (width as usize) * (height as usize);
        let out_bytes = (n_pixels * 16) as u64;
        let accum_buf = self
            .device
            .new_buffer(out_bytes, MTLResourceOptions::StorageModeShared);
        let guide_a_buf = self
            .device
            .new_buffer(out_bytes, MTLResourceOptions::StorageModeShared);
        let guide_n_buf = self
            .device
            .new_buffer(out_bytes, MTLResourceOptions::StorageModeShared);

        // 6. Dispatch progressive batches on Apple Silicon hardware RT cores.
        let params_buf = self.device.new_buffer(
            std::mem::size_of::<RtParams>() as u64,
            MTLResourceOptions::StorageModeShared,
        );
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
                    params_buf.contents() as *mut u8,
                    std::mem::size_of::<RtParams>(),
                );
            }
            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pipeline);
            enc.set_buffer(0, Some(&params_buf), 0);
            enc.set_acceleration_structure(1, Some(tlas.as_ref()));
            enc.set_buffer(2, Some(&pos_buf), 0);
            enc.set_buffer(3, Some(&nrm_buf), 0);
            enc.set_buffer(4, Some(&idx_buf), 0);
            enc.set_buffer(5, Some(&tri_mat_buf), 0);
            enc.set_buffer(6, Some(&rt_inst_buf), 0);
            enc.set_buffer(7, Some(&rt_mat_buf), 0);
            enc.set_buffer(8, Some(&accum_buf), 0);
            enc.set_buffer(9, Some(&guide_a_buf), 0);
            enc.set_buffer(10, Some(&guide_n_buf), 0);
            // Critical: mark every referenced BLAS resident for indirect hardware traversal.
            for blas in &blases {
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

        let raw = read_vec4(&accum_buf);
        let linear: Vec<V3> = if denoise {
            let ga = read_vec4(&guide_a_buf);
            let gn = read_vec4(&guide_n_buf);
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
}
