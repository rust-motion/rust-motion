//! Headless wgpu drivers for the progressive path-traced `megacity`, `diorama` and `cyberdeck`
//! worlds, with a shared 7-level HDR bloom pyramid, chromatic halation, subtle lens chromatic
//! aberration and Blender 4.x `AgX` / `AgX Punchy` tone mapping.

pub mod signage;

use crate::gpu::{GpuError, GpuRendered};
use crate::post::{agx_map, ToneMap};
use bytemuck::{Pod, Zeroable};
use wgpu::util::{BufferInitDescriptor, DeviceExt};

/// Samples traced per GPU dispatch pass for progressive accumulation.
const MEGACITY_BATCH: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MegacityParams {
    pub size: [u32; 4],    // width, height, first_sample, sample_count
    pub mode: [u32; 4],    // style (0=day, 1=diorama_night), signage_count, seed, frame
    pub cam: [f32; 4],     // yaw_rad, pitch_rad, dist, fov_tan
    pub scene: [f32; 4],   // density, height_scale, bridge_level, time_s
    pub fx: [f32; 4],      // waterfall_amt, mist_amt, greenery_amt, traffic_amt
    pub col_fog: [f32; 4], // fog rgb, fog_density
    pub col_key: [f32; 4], // key light rgb, key_power
    pub col_acc: [f32; 4], // accent neon rgb, exposure
    pub focus: [f32; 4],   // focus_dist, aperture_radius, tilt_slope, 0
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CyberdeckParams {
    pub size: [u32; 4],   // width, height, frame, seed
    pub mode: [u32; 4],   // monitor_count, flags, 0, 0
    pub scene: [f32; 4],  // time_s, cloud_density, grid_glow, scanlines
    pub color: [f32; 4],  // grid rgb, exposure
    pub accent: [f32; 4], // console phosphor rgb, 0
}

/// Reusable GPU pipeline for megacity or cyberdeck multi-frame rendering.
pub struct WorldSession {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    pub adapter: String,
}

impl WorldSession {
    pub fn megacity() -> Result<Self, GpuError> {
        Self::new("megacity", include_str!("megacity.wgsl"))
    }

    pub fn cyberdeck() -> Result<Self, GpuError> {
        Self::new("cyberdeck", include_str!("cyberdeck.wgsl"))
    }

    fn new(label: &str, wgsl: &str) -> Result<Self, GpuError> {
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
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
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
            adapter: format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type),
        })
    }

    /// Progressively accumulates `total_spp` samples across `MEGACITY_BATCH`-sample GPU passes.
    #[allow(clippy::too_many_arguments)]
    pub fn render_megacity(
        &self,
        base_params: &MegacityParams,
        total_spp: u32,
        atlas: &signage::SignageAtlas,
        exposure: f32,
        bloom: f32,
        halation: f32,
        tonemap: ToneMap,
        denoise: bool,
    ) -> GpuRendered {
        let [width, height, _, _] = base_params.size;
        let seed = base_params.mode[2];
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("megacity_params"),
            size: std::mem::size_of::<MegacityParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("signage_atlas"),
            size: wgpu::Extent3d {
                width: atlas.width,
                height: atlas.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas.rgba,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(atlas.width * 4),
                rows_per_image: Some(atlas.height),
            },
            wgpu::Extent3d {
                width: atlas.width,
                height: atlas.height,
                depth_or_array_layers: 1,
            },
        );
        let tex_view = tex.create_view(&Default::default());
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let out_size = u64::from(width) * u64::from(height) * 16;
        let accum = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world_accum"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let guide_a_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world_guide_a"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let guide_n_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world_guide_n"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world_staging"),
            size: out_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: accum.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: guide_a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: guide_n_buf.as_entire_binding(),
                },
            ],
        });

        let spp = total_spp.max(1);
        let mut done = 0u32;
        while done < spp {
            let count = MEGACITY_BATCH.min(spp - done);
            let mut params = *base_params;
            params.size = [width, height, done, count];
            self.queue
                .write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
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
        let data = read_vec4(&accum);

        let rgb = if denoise {
            let ga = read_vec4(&guide_a_buf);
            let gn = read_vec4(&guide_n_buf);
            let clean = crate::denoise::denoise_from_gpu_guides(
                &data,
                &ga,
                &gn,
                width as usize,
                height as usize,
                spp as f32,
                true,
            );
            develop_world_cinema_linear(
                &clean,
                width as usize,
                height as usize,
                exposure,
                bloom,
                halation,
                0.0014,
                tonemap,
            )
        } else {
            develop_world_cinema(
                &data,
                width as usize,
                height as usize,
                spp as f32,
                exposure,
                bloom,
                halation,
                0.0014,
                tonemap,
            )
        };
        drop(staging);
        GpuRendered {
            rgb,
            width: width as usize,
            height: height as usize,
            max_spp: spp,
            mean_spp: f64::from(spp),
            seed,
            adapter: self.adapter.clone(),
            denoised: denoise,
        }
    }

    pub fn render_cyberdeck(
        &self,
        params: &CyberdeckParams,
        exposure: f32,
        bloom: f32,
        tonemap: ToneMap,
    ) -> GpuRendered {
        let [width, height, _, seed] = params.size;
        let uniform = self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some("cyberdeck_params"),
            contents: bytemuck::bytes_of(params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let out_size = u64::from(width) * u64::from(height) * 16;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cyberdeck_out"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world_staging"),
            size: out_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_size);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("readback failed"));
        self.device.poll(wgpu::Maintain::Wait);
        let data: Vec<[f32; 4]> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        drop(staging);

        let rgb = develop_world_cinema(
            &data,
            width as usize,
            height as usize,
            1.0,
            exposure,
            bloom,
            0.22,
            0.0018,
            tonemap,
        );
        GpuRendered {
            rgb,
            width: width as usize,
            height: height as usize,
            max_spp: 1,
            mean_spp: 1.0,
            seed,
            adapter: self.adapter.clone(),
            denoised: false,
        }
    }
}

#[derive(Clone)]
struct HdrImage {
    w: usize,
    h: usize,
    px: Vec<[f32; 3]>,
}

impl HdrImage {
    fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            px: vec![[0.0; 3]; w * h],
        }
    }
    fn get(&self, x: isize, y: isize) -> [f32; 3] {
        let cx = x.clamp(0, self.w as isize - 1) as usize;
        let cy = y.clamp(0, self.h as isize - 1) as usize;
        self.px[cy * self.w + cx]
    }
    fn bilinear(&self, x: f32, y: f32) -> [f32; 3] {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (ix, iy) = (x0 as isize, y0 as isize);
        let mut out = [0.0; 3];
        for (dx, dy, wt) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            let p = self.get(ix + dx, iy + dy);
            out[0] += p[0] * wt;
            out[1] += p[1] * wt;
            out[2] += p[2] * wt;
        }
        out
    }
}

fn downsample_tent(src: &HdrImage) -> HdrImage {
    let mut out = HdrImage::new((src.w / 2).max(1), (src.h / 2).max(1));
    for y in 0..out.h {
        for x in 0..out.w {
            let cx = x as f32 * 2.0 + 0.5;
            let cy = y as f32 * 2.0 + 0.5;
            let mut acc = [0.0; 3];
            for (dx, dy, wt) in [
                (0.0, 0.0, 0.5),
                (-1.0, -1.0, 0.125),
                (1.0, -1.0, 0.125),
                (-1.0, 1.0, 0.125),
                (1.0, 1.0, 0.125),
            ] {
                let p = src.bilinear(cx + dx, cy + dy);
                acc[0] += p[0] * wt;
                acc[1] += p[1] * wt;
                acc[2] += p[2] * wt;
            }
            out.px[y * out.w + x] = acc;
        }
    }
    out
}

/// Shared 7-level HDR bloom pyramid (same multi-octave kernel used by `jelly` and `glass`).
fn bloom_pyramid(src: &HdrImage, threshold: f32) -> HdrImage {
    let mut bright = src.clone();
    for p in &mut bright.px {
        let l = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(1e-5);
        let k = (l - threshold).max(0.0) / l;
        p[0] = (p[0] * k).clamp(0.0, 10.0);
        p[1] = (p[1] * k).clamp(0.0, 10.0);
        p[2] = (p[2] * k).clamp(0.0, 10.0);
    }
    let mut levels = vec![downsample_tent(&bright)];
    for _ in 0..6 {
        levels.push(downsample_tent(levels.last().expect("level")));
    }
    let weights = [0.30_f32, 0.24, 0.18, 0.13, 0.09, 0.06, 0.05];
    let mut out = HdrImage::new(src.w, src.h);
    for (level, wt) in levels.iter().zip(weights) {
        let sx = level.w as f32 / src.w as f32;
        let sy = level.h as f32 / src.h as f32;
        let r = 0.75;
        for y in 0..out.h {
            for x in 0..out.w {
                let cx = (x as f32 + 0.5) * sx - 0.5;
                let cy = (y as f32 + 0.5) * sy - 0.5;
                let mut acc = [0.0; 3];
                for (dx, dy) in [(-r, -r), (r, -r), (-r, r), (r, r)] {
                    let p = level.bilinear(cx + dx, cy + dy);
                    acc[0] += p[0] * 0.25;
                    acc[1] += p[1] * 0.25;
                    acc[2] += p[2] * 0.25;
                }
                let o = &mut out.px[y * out.w + x];
                o[0] += acc[0] * wt;
                o[1] += acc[1] * wt;
                o[2] += acc[2] * wt;
            }
        }
    }
    out
}

/// Cinema-grade HDR post-processing: 7-level bloom pyramid, warm film halation, subtle radial
/// chromatic aberration, vignette, Blender 4.x `AgX` / `Neutral` tone map and ordered dither.
#[allow(clippy::too_many_arguments)]
fn develop_world_cinema_linear(
    linear: &[[f32; 3]],
    w: usize,
    h: usize,
    exposure: f32,
    bloom_amt: f32,
    halation_amt: f32,
    ca_amt: f32,
    tonemap: ToneMap,
) -> Vec<u8> {
    let mut img = HdrImage::new(w, h);
    for (dst, src) in img.px.iter_mut().zip(linear) {
        for c in 0..3 {
            let v = src[c] * exposure;
            dst[c] = if v.is_finite() { v.max(0.0) } else { 0.0 };
        }
    }
    finish_world_cinema(img, w, h, bloom_amt, halation_amt, ca_amt, tonemap)
}

#[allow(clippy::too_many_arguments)]
fn develop_world_cinema(
    data: &[[f32; 4]],
    w: usize,
    h: usize,
    norm_spp: f32,
    exposure: f32,
    bloom_amt: f32,
    halation_amt: f32,
    ca_amt: f32,
    tonemap: ToneMap,
) -> Vec<u8> {
    let inv_spp = exposure / norm_spp.max(1.0);
    let mut img = HdrImage::new(w, h);
    for (dst, src) in img.px.iter_mut().zip(data) {
        for c in 0..3 {
            let v = src[c] * inv_spp;
            dst[c] = if v.is_finite() { v.max(0.0) } else { 0.0 };
        }
    }
    finish_world_cinema(img, w, h, bloom_amt, halation_amt, ca_amt, tonemap)
}

fn finish_world_cinema(
    mut img: HdrImage,
    w: usize,
    h: usize,
    bloom_amt: f32,
    halation_amt: f32,
    ca_amt: f32,
    tonemap: ToneMap,
) -> Vec<u8> {
    let halo = if bloom_amt > 0.0 || halation_amt > 0.0 {
        bloom_pyramid(&img, 0.72)
    } else {
        HdrImage::new(w, h)
    };

    // Subtle red-orange film halation sampled from the bright bloom pyramid.
    if bloom_amt > 0.0 || halation_amt > 0.0 {
        for (p, b) in img.px.iter_mut().zip(&halo.px) {
            let lum_b = 0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2];
            p[0] += b[0] * bloom_amt + lum_b * halation_amt * 0.55;
            p[1] += b[1] * bloom_amt + lum_b * halation_amt * 0.14;
            p[2] += b[2] * bloom_amt + lum_b * halation_amt * 0.05;
        }
    }

    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let fy = y as f32;
        let vy = (fy + 0.5) / h as f32 - 0.5;
        for x in 0..w {
            let fx = x as f32;
            let vx = (fx + 0.5) / w as f32 - 0.5;
            let r2 = vx * vx + vy * vy;
            let raw = if ca_amt > 0.0 {
                // Subtle lateral chromatic aberration toward the frame corners.
                let ox = vx * r2 * ca_amt * w as f32 * 4.0;
                let oy = vy * r2 * ca_amt * h as f32 * 4.0;
                let cr = img.bilinear(fx + ox, fy + oy)[0];
                let cg = img.px[y * w + x][1];
                let cb = img.bilinear(fx - ox, fy - oy)[2];
                [cr, cg, cb]
            } else {
                img.px[y * w + x]
            };
            let vig = 1.0 - 0.26 * r2 * 2.0;
            let shaded = raw.map(|v| (v * vig).max(0.0));
            let mapped = match tonemap {
                ToneMap::Agx => agx_map(shaded, false),
                ToneMap::AgxPunchy => agx_map(shaded, true),
                ToneMap::Neutral => neutral_map(shaded),
                ToneMap::Standard => shaded,
            };
            let n = (52.982_918 * (0.067_110_56 * fx + 0.005_837_15 * fy).fract()).fract() - 0.5;
            for ch in mapped {
                out.push((srgb(ch) * 255.0 + 0.5 + n * 0.75).clamp(0.0, 255.0) as u8);
            }
        }
    }
    out
}

fn neutral_map(c: [f32; 3]) -> [f32; 3] {
    let start = 0.76_f32;
    let peak = c[0].max(c[1]).max(c[2]);
    if peak < start {
        return c;
    }
    let d = 1.0 - start;
    let new_peak = 1.0 - d * d / (peak + d - start);
    let g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0);
    c.map(|v| v * (new_peak / peak) * (1.0 - g) + new_peak * g)
}

fn srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}
