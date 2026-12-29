//! Headless wgpu driver for the jelly and glass SDF scenes.

pub mod post;
pub mod scene;

use crate::gpu::{GpuError, GpuPreset, GpuRenderOptions, GpuRendered};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    size: [u32; 4],
    tile: [u32; 4],
    cam_pos: [f32; 4],
    cam_target: [f32; 4],
    cam_lens: [f32; 4],
    spec_norm: [f32; 4],
}

/// Samples per GPU pass. Fixed so the output does not depend on host settings; 8 matches the
/// README pictures' batch setting.
const BATCH: u32 = 8;
/// Rows per GPU pass. The prototypes verified that band height does not change the output.
const BAND: u32 = 135;

/// Reusable GPU pipeline for rendering one or many frames of jelly or glass without recompiling.
pub(super) struct JellyGlassSession {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    spec_norm: [f32; 4],
    pub adapter: String,
}

impl JellyGlassSession {
    pub fn new(shader_body: &str) -> Result<Self, GpuError> {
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
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| GpuError::Device(e.to_string()))?;

        let source = format!("{}\n{}", include_str!("common.wgsl"), shader_body);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tracer"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tracer"),
            layout: None,
            module: &module,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            device,
            queue,
            pipeline,
            spec_norm: post::spectral_normalization(),
            adapter: format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type),
        })
    }

    pub fn render_scene(
        &self,
        built: &scene::Scene,
        width: u32,
        height: u32,
        spp: u32,
        seed: u32,
        tonemap: crate::post::ToneMap,
    ) -> GpuRendered {
        let pixels = (width * height) as u64;
        let accum_size = pixels * 16;
        let accum = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accum"),
            size: accum_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: accum_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: accum.as_entire_binding(),
            },
        ];
        let extra_buffer = if let Some(jcfg) = &built.jelly_cfg {
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("jelly_cfg"),
                size: std::mem::size_of::<scene::JellyConfig>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue
                .write_buffer(&buffer, 0, bytemuck::bytes_of(jcfg));
            Some(buffer)
        } else if !built.shapes.is_empty() {
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("shapes"),
                size: std::mem::size_of_val(built.shapes.as_slice()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue
                .write_buffer(&buffer, 0, bytemuck::cast_slice(&built.shapes));
            Some(buffer)
        } else {
            None
        };
        if let Some(buffer) = &extra_buffer {
            entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: buffer.as_entire_binding(),
            });
        }
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });

        let spp = spp.max(1);
        let mut done = 0;
        while done < spp {
            let count = BATCH.min(spp - done);
            let mut y = 0;
            while y < height {
                let y1 = (y + BAND).min(height);
                let params = Params {
                    size: [width, height, done, count],
                    tile: [y, y1, seed, built.shapes.len() as u32],
                    cam_pos: built.cam_pos,
                    cam_target: built.cam_target,
                    cam_lens: [built.tan_half_fov, 0.0, 0.0, 0.0],
                    spec_norm: self.spec_norm,
                };
                self.queue
                    .write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
                let mut encoder = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(width.div_ceil(8), (y1 - y).div_ceil(8), 1);
                }
                self.queue.submit(Some(encoder.finish()));
                self.device.poll(wgpu::Maintain::Wait);
                y = y1;
            }
            done += count;
        }

        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&accum, 0, &staging, 0, accum_size);
        self.queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map failed"));
        self.device.poll(wgpu::Maintain::Wait);
        let data: Vec<[f32; 4]> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        let rgb = post::finish_with_tonemap(&data, width, height, spp, &built.look, tonemap);

        GpuRendered {
            rgb,
            width: width as usize,
            height: height as usize,
            max_spp: spp,
            mean_spp: f64::from(spp),
            seed,
            adapter: self.adapter.clone(),
            denoised: false,
        }
    }
}

pub(super) fn render(
    preset: GpuPreset,
    options: &GpuRenderOptions,
) -> Result<GpuRendered, GpuError> {
    let name = match preset {
        GpuPreset::Jelly => "jelly",
        GpuPreset::Glass => "glass",
        _ => unreachable!("only jelly and glass reach this module"),
    };
    let width = options.width.clamp(1, 16_384) as u32;
    let height = options.height.clamp(1, 16_384) as u32;
    let mut built = scene::build(name, width, height);
    built.look.exposure *= options.exposure;
    let session = JellyGlassSession::new(built.shader)?;
    Ok(session.render_scene(
        &built,
        width,
        height,
        options.spp,
        options.seed,
        options.tonemap,
    ))
}
