//! GPU path tracers for the four SDF artworks: jelly, glass, flower cluster and toy creature.
//!
//! The CPU path tracer in this crate remains the reference oracle (ADR 0014); these GPU kernels
//! are the engine ports of the standalone prototype renderers in `examples/3d-art` and are
//! tested for parity against those prototypes on a hardware adapter. Pixel bytes can vary between
//! GPU vendors and driver versions.
//!
//! Third-party code and formulas follow the notices in the prototypes and in
//! `crates/raytrace/THIRD_PARTY.md`.

pub mod bvh;
mod jelly_glass;
#[cfg(all(target_os = "macos", feature = "metal-rt"))]
pub mod metal_rt;
mod toys;
mod worlds;

pub use bvh::{flatten_scene, AccelBackend, FlattenedScene, GpuBvhSession};
#[cfg(all(target_os = "macos", feature = "metal-rt"))]
pub use metal_rt::MetalRtSession;

use crate::document_ext::{
    CreatureNode, DocumentFamily, ExtDocument, ExtLook, GlassFormKind, GlassNode, ToyFinish,
    ToyKind, ToyNode, ToyPattern,
};
use crate::timeline::FrameState;
use jelly_glass::scene::{CameraAdjust, Form as GlassForm, GlassSpec, JellyConfig};
use thiserror::Error;
use toys::math::{v3, Rng, Xf, M3, V3};
use toys::props;
use toys::scene::{
    gloss, paint, Finish, Lens, Obj, Paint, Pattern, Scene as ToyScene, Softbox, Studio,
};

/// A wgpu instance for the path tracers. As in the rasterizer, `WGPU_BACKEND` chooses the
/// graphics API, and only the primary ones are looked at without it.
fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::util::backend_bits_from_env().unwrap_or(wgpu::Backends::PRIMARY),
        // DirectX 12 compiles with FXC, which can take minutes on the whole of the BVH
        // shader. `WGPU_DX12_COMPILER=dxc` asks for DXC, where its libraries can be loaded.
        dx12_shader_compiler: wgpu::util::dx12_shader_compiler_from_env().unwrap_or_default(),
        ..Default::default()
    })
}

/// Which GPU artwork preset to trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuPreset {
    Jelly,
    Glass,
    Cluster,
    Creature,
}

/// Options for a GPU artwork render. Tiers have already been converted to concrete sizes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuRenderOptions {
    pub width: usize,
    pub height: usize,
    pub spp: u32,
    pub seed: u32,
    /// Multiplier on the preset look's exposure.
    pub exposure: f32,
    /// Edge-avoiding denoiser (cluster and creature only).
    pub denoise: bool,
    /// Tone-mapping curve (defaults to `ToneMap::Neutral` for exact preset parity).
    pub tonemap: crate::post::ToneMap,
}

/// A rendered GPU frame.
#[derive(Debug, Clone)]
pub struct GpuRendered {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub max_spp: u32,
    /// The mean number of samples per pixel; less than `max_spp` where sampling stopped early.
    pub mean_spp: f64,
    pub seed: u32,
    pub adapter: String,
    pub denoised: bool,
}

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no GPU adapter is available for the software-distance-field path tracer")]
    NoAdapter,
    #[error("could not create the GPU device: {0}")]
    Device(String),
    #[error("{0}")]
    Unsupported(&'static str),
}

/// Reusable GPU pipeline session for single frames or multi-frame animations.
pub struct GpuSession {
    inner: GpuSessionInner,
}

enum GpuSessionInner {
    JellyGlass(jelly_glass::JellyGlassSession),
    Toys(toys::gpu::Gpu),
    Megacity(worlds::WorldSession, worlds::signage::SignageAtlas),
    Cyberdeck(worlds::WorldSession),
}

impl GpuSession {
    pub fn for_preset(preset: GpuPreset) -> Result<Self, GpuError> {
        let inner = match preset {
            GpuPreset::Jelly => GpuSessionInner::JellyGlass(jelly_glass::JellyGlassSession::new(
                include_str!("jelly_glass/jelly.wgsl"),
            )?),
            GpuPreset::Glass => GpuSessionInner::JellyGlass(jelly_glass::JellyGlassSession::new(
                include_str!("jelly_glass/glass.wgsl"),
            )?),
            GpuPreset::Cluster | GpuPreset::Creature => {
                GpuSessionInner::Toys(toys::gpu::Gpu::new()?)
            }
        };
        Ok(Self { inner })
    }

    pub fn for_document(doc: &ExtDocument) -> Result<Self, GpuError> {
        match doc.family {
            DocumentFamily::Jelly => Self::for_preset(GpuPreset::Jelly),
            DocumentFamily::Glass => Self::for_preset(GpuPreset::Glass),
            DocumentFamily::Toys | DocumentFamily::Cpu => Self::for_preset(GpuPreset::Cluster),
            DocumentFamily::Megacity => {
                let labels = doc
                    .megacity
                    .as_ref()
                    .map(|m| m.signage.as_slice())
                    .unwrap_or(&[]);
                let atlas = worlds::signage::build_atlas(labels);
                Ok(Self {
                    inner: GpuSessionInner::Megacity(worlds::WorldSession::megacity()?, atlas),
                })
            }
            DocumentFamily::Cyberdeck => Ok(Self {
                inner: GpuSessionInner::Cyberdeck(worlds::WorldSession::cyberdeck()?),
            }),
        }
    }

    pub fn adapter(&self) -> &str {
        match &self.inner {
            GpuSessionInner::JellyGlass(s) => &s.adapter,
            GpuSessionInner::Toys(s) => &s.adapter,
            GpuSessionInner::Megacity(s, _) | GpuSessionInner::Cyberdeck(s) => &s.adapter,
        }
    }
}

/// Renders one of the four SDF artworks on the GPU.
pub fn render(preset: GpuPreset, options: &GpuRenderOptions) -> Result<GpuRendered, GpuError> {
    match preset {
        GpuPreset::Jelly | GpuPreset::Glass => {
            if options.denoise {
                return Err(GpuError::Unsupported(
                    "denoise is only available for cluster and creature; jelly and glass have no denoiser",
                ));
            }
            jelly_glass::render(preset, options)
        }
        GpuPreset::Cluster | GpuPreset::Creature => toys::render(preset, options),
    }
}

/// Renders one animated frame of a built-in GPU preset using a reusable [`GpuSession`].
pub fn render_preset_frame(
    session: &GpuSession,
    preset: GpuPreset,
    options: &GpuRenderOptions,
    state: &FrameState,
) -> Result<GpuRendered, GpuError> {
    let width = options.width.clamp(1, 16_384) as u32;
    let height = options.height.clamp(1, 16_384) as u32;
    let spp = options.spp.max(1);
    let cam = CameraAdjust {
        around_deg: state.cam_around_deg,
        above_deg: state.cam_above_deg,
        distance_scale: state.cam_dist_scale,
        fov_y_deg: None,
        aperture_scale: None,
    };

    match (&session.inner, preset) {
        (GpuSessionInner::JellyGlass(s), GpuPreset::Jelly) => {
            if options.denoise {
                return Err(GpuError::Unsupported(
                    "denoise is only available for cluster and creature; jelly and glass have no denoiser",
                ));
            }
            let mut jcfg = JellyConfig::default();
            apply_frame_to_jelly(&mut jcfg, state);
            let built = jelly_glass::scene::build_jelly(jcfg, options.exposure, None, None, cam);
            Ok(s.render_scene(&built, width, height, spp, options.seed, options.tonemap))
        }
        (GpuSessionInner::JellyGlass(s), GpuPreset::Glass) => {
            if options.denoise {
                return Err(GpuError::Unsupported(
                    "denoise is only available for cluster and creature; jelly and glass have no denoiser",
                ));
            }
            let mut built = jelly_glass::scene::build("glass", width, height);
            built.look.exposure *= options.exposure;
            jelly_glass::scene::apply_camera_adjust(
                &mut built.cam_pos,
                &mut built.cam_target,
                &mut built.tan_half_fov,
                cam,
            );
            apply_frame_to_glass_shapes(&mut built.shapes, state);
            Ok(s.render_scene(&built, width, height, spp, options.seed, options.tonemap))
        }
        (GpuSessionInner::Toys(s), GpuPreset::Cluster | GpuPreset::Creature) => {
            let (mut scene, hero_limit) = match preset {
                GpuPreset::Cluster => (toys::cluster::scene(), None),
                GpuPreset::Creature => (toys::creature::scene(), Some(7)),
                _ => unreachable!(),
            };
            scene.exposure *= options.exposure;
            apply_frame_to_toys(&mut scene, state, hero_limit);
            Ok(toys::render_with_session(
                s,
                &scene,
                width,
                height,
                spp,
                options.seed,
                options.denoise,
                options.tonemap,
            ))
        }
        _ => Err(GpuError::Unsupported(
            "GPU session does not match requested preset",
        )),
    }
}

/// Renders one frame of an editable extended v2 document using a reusable [`GpuSession`].
pub fn render_document_frame(
    session: &GpuSession,
    doc: &ExtDocument,
    options: &GpuRenderOptions,
    state: &FrameState,
) -> Result<GpuRendered, GpuError> {
    let width = options.width.clamp(1, 16_384) as u32;
    let height = options.height.clamp(1, 16_384) as u32;
    let spp = options.spp.max(1);
    let cam = CameraAdjust {
        around_deg: doc.camera.around_deg + state.cam_around_deg,
        above_deg: doc.camera.above_deg + state.cam_above_deg,
        distance_scale: doc.camera.distance_scale * state.cam_dist_scale,
        fov_y_deg: doc.camera.fov_y_deg,
        aperture_scale: doc.camera.aperture_scale,
    };

    match (&session.inner, doc.family) {
        (GpuSessionInner::JellyGlass(s), DocumentFamily::Jelly) => {
            if options.denoise {
                return Err(GpuError::Unsupported(
                    "denoise is only available for cluster and creature; jelly and glass have no denoiser",
                ));
            }
            let mut jcfg = JellyConfig::default();
            if let Some((_, j)) = &doc.jelly {
                jcfg.shape = [j.height, j.flutes as f32, j.twist, j.ior];
                jcfg.opts = [
                    j.pearls as f32,
                    if j.show_cherry { 1.0 } else { 0.0 },
                    if j.show_rim { 1.0 } else { 0.0 },
                    0.0,
                ];
                jcfg.env_ctrl[3] = j.pearl_size;
                if let Some(base) = j.base_color {
                    let c = srgb_hex_to_lin(base);
                    jcfg.tint_a[0] = c[0];
                    jcfg.tint_a[1] = c[1];
                    jcfg.tint_a[2] = c[2];
                    let top = j.top_color.map(srgb_hex_to_lin).unwrap_or([
                        (1.0 - c[0]).clamp(0.1, 1.0),
                        (c[1] * 0.4 + 0.15).clamp(0.05, 1.0),
                        (c[2] * 0.6 + 0.35).clamp(0.1, 1.0),
                    ]);
                    jcfg.tint_b = [top[0], top[1], top[2], 1.0];
                } else if let Some(top) = j.top_color {
                    let c = srgb_hex_to_lin(top);
                    jcfg.tint_b = [c[0], c[1], c[2], 1.0];
                }
                if let Some(ch) = j.cherry_color {
                    let c = srgb_hex_to_lin(ch);
                    jcfg.cherry = [c[0], c[1], c[2], 1.0];
                }
            }
            apply_frame_to_jelly(&mut jcfg, state);
            let built = jelly_glass::scene::build_jelly(jcfg, options.exposure, None, None, cam);
            Ok(s.render_scene(&built, width, height, spp, options.seed, options.tonemap))
        }
        (GpuSessionInner::JellyGlass(s), DocumentFamily::Glass) => {
            if options.denoise {
                return Err(GpuError::Unsupported(
                    "denoise is only available for cluster and creature; jelly and glass have no denoiser",
                ));
            }
            let items = build_glass_items(&doc.glass_nodes, doc.seed);
            let mut built = jelly_glass::scene::build_glass_custom(
                &items,
                width,
                height,
                options.exposure,
                None,
                None,
                cam,
            );
            apply_frame_to_glass_shapes(&mut built.shapes, state);
            Ok(s.render_scene(&built, width, height, spp, options.seed, options.tonemap))
        }
        (GpuSessionInner::Toys(s), DocumentFamily::Toys) => {
            let mut scene = build_toys_scene(doc, options.seed);
            let hero_limit = doc
                .creature
                .as_ref()
                .map(|c| if c.prop_lollipop { 7 } else { 5 });
            scene.exposure *= options.exposure;
            scene.lens.around += cam.around_deg;
            scene.lens.above = (scene.lens.above + cam.above_deg).clamp(-75.0, 75.0);
            scene.lens.distance = (scene.lens.distance * cam.distance_scale.max(0.25)).max(1.0);
            if let Some(fov) = cam.fov_y_deg {
                scene.lens.fov_y = fov;
            }
            if let Some(ap) = cam.aperture_scale {
                scene.lens.aperture *= ap;
            }
            apply_frame_to_toys(&mut scene, state, hero_limit);
            Ok(toys::render_with_session(
                s,
                &scene,
                width,
                height,
                spp,
                options.seed,
                options.denoise,
                options.tonemap,
            ))
        }
        (GpuSessionInner::Megacity(s, atlas), DocumentFamily::Megacity) => {
            let m = doc
                .megacity
                .as_ref()
                .ok_or(GpuError::Unsupported("missing megacity node"))?;
            let is_night = m.night_diorama;
            let yaw = (doc.camera.around_deg + state.cam_around_deg).to_radians();
            let pitch = (doc.camera.above_deg + state.cam_above_deg)
                .clamp(8.0, 75.0)
                .to_radians();
            let dist = (if is_night { 36.0 } else { 42.0 })
                * doc.camera.distance_scale
                * state.cam_dist_scale;
            let fov = doc
                .camera
                .fov_y_deg
                .unwrap_or(if is_night { 30.0 } else { 32.0 });
            let fog = srgb_hex_to_lin(m.fog_color);
            let acc = srgb_hex_to_lin(m.accent_color);
            let key = if is_night {
                [0.45, 0.62, 0.85, 0.85]
            } else {
                [0.98, 0.96, 0.88, 1.15]
            };
            let params = worlds::MegacityParams {
                size: [width, height, 0, spp],
                mode: [u32::from(is_night), atlas.count, options.seed, state.frame],
                cam: [yaw, pitch, dist.max(8.0), (fov * 0.5).to_radians().tan()],
                scene: [m.density, m.height_scale, m.bridge_level, state.time_s],
                fx: [
                    if m.waterfall { 1.0 } else { 0.0 },
                    m.mist,
                    m.greenery,
                    m.traffic,
                ],
                col_fog: [fog[0], fog[1], fog[2], if is_night { 0.022 } else { 0.017 }],
                col_key: key,
                col_acc: [acc[0], acc[1], acc[2], options.exposure],
                // Tuned thin-lens tilt-shift DoF: silky bokeh without smearing hero signage.
                focus: [
                    dist * 0.96,
                    if is_night { 0.11 } else { 0.08 } * doc.camera.aperture_scale.unwrap_or(1.0),
                    0.0,
                    0.0,
                ],
            };
            let bloom = if is_night { 0.48 } else { 0.24 };
            let halation = if is_night { 0.24 } else { 0.08 };
            let exposure = doc.look.default_exposure() * options.exposure;
            Ok(s.render_megacity(
                &params,
                spp,
                atlas,
                exposure,
                bloom,
                halation,
                options.tonemap,
                options.denoise,
            ))
        }
        (GpuSessionInner::Cyberdeck(s), DocumentFamily::Cyberdeck) => {
            let d = doc
                .cyberdeck
                .as_ref()
                .ok_or(GpuError::Unsupported("missing cyberdeck node"))?;
            let grid = srgb_hex_to_lin(d.grid_color);
            let console = srgb_hex_to_lin(d.console_color);
            let params = worlds::CyberdeckParams {
                size: [width, height, state.frame, options.seed],
                mode: [8, 0, 0, 0],
                scene: [state.time_s, d.cloud_density, d.grid_glow, d.scanlines],
                color: [grid[0], grid[1], grid[2], options.exposure],
                accent: [console[0], console[1], console[2], 0.0],
            };
            let exposure = doc.look.default_exposure() * options.exposure;
            Ok(s.render_cyberdeck(&params, exposure, 0.48, options.tonemap))
        }
        _ => Err(GpuError::Unsupported(
            "GPU session does not match document family",
        )),
    }
}

fn srgb_hex_to_lin(hex: u32) -> [f32; 3] {
    let f = |c: u32| {
        let c = (c & 0xff) as f32 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    [f(hex >> 16), f(hex >> 8), f(hex)]
}

fn apply_frame_to_jelly(jcfg: &mut JellyConfig, state: &FrameState) {
    jcfg.opts[3] = state.wobble_phase;
    jcfg.tint_a[3] = state.wobble_amp;
    jcfg.env_ctrl[0] = (state.spin_deg + state.sway_deg).to_radians();
    jcfg.env_ctrl[1] = state.bob_y;
    jcfg.env_ctrl[2] = state.scale.max(0.25);
}

fn apply_frame_to_glass_shapes(shapes: &mut [jelly_glass::scene::Shape], state: &FrameState) {
    let has_motion = state.spin_deg != 0.0
        || state.bob_y != 0.0
        || state.sway_deg != 0.0
        || state.float_amp > 0.0;
    if !has_motion {
        return;
    }
    let _ = shapes.len();
    // Apply smooth per-shape float/spin/bob by rotating axes and offsetting positions safely.
    for (i, sh) in shapes.iter_mut().enumerate() {
        let bytes = bytemuck::bytes_of_mut(sh);
        let floats: &mut [f32] = bytemuck::cast_slice_mut(bytes);
        let fi = i as f32;
        let phase = state.float_phase + fi * 1.13;
        let bob = state.bob_y + state.float_amp * phase.sin();
        let spin = (state.spin_deg + state.sway_deg * (phase * 0.5).sin()).to_radians();
        let (s, c) = spin.sin_cos();
        // floats[0..4] = pos_bound, floats[4..8] = ax, floats[8..12] = ay, floats[12..16] = az
        floats[1] += bob;
        if spin != 0.0 {
            for base in [4usize, 8usize, 12usize] {
                let x = floats[base];
                let z = floats[base + 2];
                floats[base] = c * x + s * z;
                floats[base + 2] = -s * x + c * z;
            }
        }
    }
}

fn apply_frame_to_toys(scene: &mut ToyScene, state: &FrameState, hero_limit: Option<usize>) {
    // Camera moves were already added when building custom scenes; for presets, add them here
    // only when non-zero (keeps preset default identical).
    let spin_rad = state.spin_deg + state.sway_deg;
    let has_obj_motion = spin_rad != 0.0 || state.bob_y != 0.0 || state.float_amp > 0.0;
    if state.cam_around_deg != 0.0 || state.cam_above_deg != 0.0 || state.cam_dist_scale != 1.0 {
        scene.lens.around += state.cam_around_deg;
        scene.lens.above = (scene.lens.above + state.cam_above_deg).clamp(-75.0, 75.0);
        scene.lens.distance = (scene.lens.distance * state.cam_dist_scale.max(0.25)).max(1.0);
    }
    if !has_obj_motion {
        return;
    }
    let count = hero_limit
        .unwrap_or(scene.objects.len())
        .min(scene.objects.len());
    for (i, obj) in scene.objects.iter_mut().take(count).enumerate() {
        if !obj.casts_shadow {
            continue;
        }
        // Creature hero parts share one unified bob/sway phase so eyes, ears and lollipop never drift apart.
        let phase = if hero_limit.is_some() {
            state.float_phase
        } else {
            state.float_phase + i as f32 * 0.85
        };
        let dy = state.bob_y + state.float_amp * phase.sin() * 0.5;
        let yaw = if hero_limit.is_some() {
            spin_rad
        } else {
            spin_rad + state.sway_deg * 0.35 * phase.cos()
        };
        let turn = M3::ry(yaw);
        let p = obj.xf.p + v3(0.0, dy, 0.0);
        obj.xf = Xf::new(p, turn.mul(obj.xf.r));
    }
}

fn build_glass_items(nodes: &[GlassNode], seed: u32) -> Vec<GlassSpec> {
    let mut rng = Rng(u64::from(seed).wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1));
    let mut specs = Vec::new();
    let total: usize = nodes.iter().map(|n| n.count).sum();
    let mut idx = 0usize;

    for node in nodes {
        for k in 0..node.count {
            let form = match node.form {
                GlassFormKind::Orb => GlassForm::Orb {
                    radius: 0.44 * node.size,
                },
                GlassFormKind::Torus => GlassForm::Torus {
                    major: 0.34 * node.size,
                    minor: 0.125 * node.size,
                },
                GlassFormKind::Cube => GlassForm::Cube {
                    half: [0.32 * node.size; 3],
                    corner: 0.055 * node.size,
                },
                GlassFormKind::Gem => GlassForm::Gem {
                    size: 0.42 * node.size,
                },
                GlassFormKind::Capsule => GlassForm::Capsule {
                    half: 0.38 * node.size,
                    radius: 0.21 * node.size,
                },
                GlassFormKind::TwistBar => GlassForm::TwistBar {
                    half_width: 0.22 * node.size,
                    half_height: 0.58 * node.size,
                    twist: 2.1,
                },
                GlassFormKind::Coil => GlassForm::Coil {
                    radius: 0.26 * node.size,
                    tube: 0.08 * node.size,
                    pitch: 0.25 * node.size,
                    turns: 2.0,
                },
                GlassFormKind::Knot => GlassForm::Knot {
                    major: 0.72 * node.size,
                    offset: 0.26 * node.size,
                    tube: 0.165 * node.size,
                },
                GlassFormKind::WavyRing => GlassForm::WavyRing {
                    major: 0.48 * node.size,
                    minor: 0.14 * node.size,
                    waves: 5.0,
                    amplitude: 0.10 * node.size,
                },
                GlassFormKind::FlutedOrb => GlassForm::FlutedOrb {
                    radius: 0.46 * node.size,
                    depth: 0.05 * node.size,
                    flutes: 10.0,
                    twist: 1.5,
                },
            };
            let at = if total == 1 {
                [0.0, 0.0]
            } else {
                let t = ((idx as f32 + 0.5) / total as f32).sqrt();
                let angle = idx as f32 * 2.399_963 + 0.6;
                [
                    angle.cos() * t * node.spread,
                    angle.sin() * t * node.spread * 0.92,
                ]
            };
            let depth = if total == 1 {
                0.0
            } else {
                rng.range(-node.depth_spread, node.depth_spread)
            };
            let turn = [
                rng.range(-35.0, 65.0),
                rng.range(-45.0, 45.0),
                rng.range(-45.0, 45.0),
            ];
            let absorb = node
                .palette
                .as_ref()
                .map(|pal| pal[k % pal.len()])
                .unwrap_or(node.absorb);
            specs.push(GlassSpec {
                form,
                at,
                depth,
                turn,
                absorb,
                dispersion: node.dispersion,
                coating: node.coating,
            });
            idx += 1;
        }
    }
    // Relax overlapping glass items in normalized (at.x, at.y) space so gems never clip
    // through the central hero knot (anchored when item 0 is a single center node).
    if specs.len() > 1 {
        let approx_r: Vec<f32> = nodes
            .iter()
            .flat_map(|n| {
                let base = match n.form {
                    GlassFormKind::Knot => 0.44,
                    GlassFormKind::Orb | GlassFormKind::FlutedOrb => 0.24,
                    GlassFormKind::Gem | GlassFormKind::WavyRing => 0.26,
                    _ => 0.22,
                };
                std::iter::repeat_n(base * n.size, n.count)
            })
            .collect();
        let anchor_first = nodes.first().is_some_and(|n| n.count == 1);
        for _ in 0..80 {
            for i in 0..specs.len() {
                for j in (i + 1)..specs.len() {
                    let dx = specs[j].at[0] - specs[i].at[0];
                    let dy = specs[j].at[1] - specs[i].at[1];
                    let dist = (dx * dx + dy * dy).sqrt().max(1e-4);
                    let want = approx_r[i] + approx_r[j] + 0.06;
                    if dist < want {
                        let push = (want - dist) * 0.35 / dist;
                        let (px, py) = (dx * push, dy * push);
                        if !(anchor_first && i == 0) {
                            specs[i].at[0] -= px * 0.5;
                            specs[i].at[1] -= py * 0.5;
                        }
                        specs[j].at[0] += px * if anchor_first && i == 0 { 1.0 } else { 0.5 };
                        specs[j].at[1] += py * if anchor_first && i == 0 { 1.0 } else { 0.5 };
                    }
                }
            }
            for (i, sp) in specs.iter_mut().enumerate() {
                if anchor_first && i == 0 {
                    continue;
                }
                sp.at[0] = sp.at[0].clamp(-0.88, 0.88);
                sp.at[1] = sp.at[1].clamp(-0.88, 0.88);
            }
        }
    }
    specs
}

fn toy_finish(f: ToyFinish) -> Finish {
    match f {
        ToyFinish::Gloss => Finish::Gloss,
        ToyFinish::Vinyl => Finish::Vinyl,
        ToyFinish::Chrome => Finish::Chrome,
        ToyFinish::Pearl => Finish::Pearl,
        ToyFinish::Jelly => Finish::Jelly,
        ToyFinish::Lamp => Finish::Lamp,
    }
}

fn toy_paint(node: &ToyNode, color: u32) -> Paint {
    let mut p = paint(color, toy_finish(node.finish));
    p = match node.pattern {
        ToyPattern::Plain => p,
        ToyPattern::Stripes { color: c, scale: s } => p.with(Pattern::Stripes(s), c),
        ToyPattern::Dots { color: c, scale: s } => p.with(Pattern::Dots(s), c),
        ToyPattern::Swirl { color: c, scale: s } => p.with(Pattern::Swirl(s), c),
        ToyPattern::Segments { color: c, scale: s } => p.with(Pattern::Segments(s), c),
    };
    p
}

fn build_toy_obj(node: &ToyNode, k: usize) -> (Obj, f32) {
    let pick = |offset: usize, fallback: u32| -> u32 {
        if let Some(c) = node.color {
            if offset == 0 {
                return c;
            }
        }
        if let Some(c2) = node.color2 {
            if offset == 1 {
                return c2;
            }
        }
        if !node.palette.is_empty() {
            node.palette[(k + offset) % node.palette.len()]
        } else {
            fallback
        }
    };
    let c1 = pick(0, 0xffb30f);
    let c2 = pick(1, 0xff7416);
    let c3 = pick(2, 0xffdc33);
    let r = node.size;
    let obj = match node.kind {
        ToyKind::Flower => {
            props::flower(r, node.petals, toy_paint(node, c1), gloss(c2), node.smile)
        }
        ToyKind::Rosette => props::rosette(r, toy_paint(node, c1), gloss(c2), gloss(c3)),
        ToyKind::Daisy => props::daisy(r, node.petals, toy_paint(node, c1), gloss(c2)),
        ToyKind::Block => props::block(r, toy_paint(node, c1)),
        ToyKind::Heart => props::heart(r, toy_paint(node, c1)),
        ToyKind::Star => props::star(r, toy_paint(node, c1)),
        ToyKind::Ring => props::ring(r, toy_paint(node, c1)),
        ToyKind::Swirl => props::swirl(r, c1, c2),
        ToyKind::Spring => props::spring(r, toy_paint(node, c1)),
        ToyKind::Ball => props::ball(r, toy_paint(node, c1)),
        ToyKind::Pill => props::pill(r, toy_paint(node, c1), gloss(c2)),
        ToyKind::JellyDrop => props::jelly(r, c1),
        ToyKind::JellyBlock => props::jelly_block(r, c1),
    };
    (obj, r)
}

fn build_toys_scene(doc: &ExtDocument, seed: u32) -> ToyScene {
    if let Some(c) = &doc.creature {
        let style = creature_style_from_node(c, &doc.backdrop.colors);
        let mut s = toys::creature::scene_styled(&style);
        if let Some(&bg1) = doc.backdrop.colors.first() {
            s.studio.floor = bg1;
            if let Some(&bg2) = doc.backdrop.colors.get(1) {
                s.studio.wall = bg2;
            }
        }
        return s;
    }

    let mut items = Vec::new();
    let mut spread = 1.0f32;
    let mut loose_items = Vec::new();
    for node in &doc.toy_nodes {
        spread = spread.max(node.spread);
        for k in 0..node.count {
            let (obj, r) = build_toy_obj(node, k);
            items.push(toys::cluster::Item {
                obj,
                r,
                p: V3::ZERO,
            });
        }
        for k in 0..node.loose {
            let col = if !node.palette.is_empty() {
                node.palette[(k + 3) % node.palette.len()]
            } else {
                node.color.unwrap_or(0xff3d8f)
            };
            loose_items.push(props::ball(0.16 + (k % 3) as f32 * 0.04, gloss(col)));
        }
    }
    let half = v3(2.25 * spread, 2.65 * spread, 0.9 * spread);
    let mut objects =
        toys::cluster::bouquet(items, v3(0.0, 2.7, 0.0), half, u64::from(seed).max(1));
    let mut rng = Rng(u64::from(seed).wrapping_mul(17).max(3));
    for (i, obj) in loose_items.into_iter().enumerate() {
        // Place loose accent pieces around the outer rim of the bouquet so they frame the flowers
        // instead of blocking faces.
        let angle = i as f32 * 2.399_963 + rng.range(-0.25, 0.25);
        let radial = rng.range(1.12, 1.32);
        let p = v3(
            angle.cos() * half.x * radial,
            2.7 + angle.sin() * half.y * radial * 0.85,
            rng.range(-1.4, 0.4),
        );
        objects.push(obj.place(Xf::new(
            p,
            M3::ypr(rng.range(-40.0, 40.0), -20.0, rng.range(-30.0, 30.0)),
        )));
    }

    let (floor, wall) = match doc.backdrop.colors.as_slice() {
        [a, b] => (*a, *b),
        [a] => (*a, *a),
        _ => match doc.look {
            ExtLook::TwilightBokeh => (0xe8aeb2, 0x8e74ab),
            _ => (0xfbe9e4, 0xf8e4ec),
        },
    };
    ToyScene {
        objects,
        studio: Studio {
            floor,
            wall,
            floor_rough: 0.16,
            floor_f0: 0.045,
            cove_start: 9.0,
            cove_radius: 4.0,
            sky: 0xfff6f0,
            horizon: 0xf7e3e0,
            ground: 0xc9a8a4,
            ambient: 0.68,
            strips: 1.8,
            lift: 0.22,
            lights: vec![
                Softbox {
                    around: -36.0,
                    above: 54.0,
                    distance: 12.0,
                    size: (6.0, 6.0),
                    color: 0xfff2e4,
                    power: 5.0,
                },
                Softbox {
                    around: 68.0,
                    above: 12.0,
                    distance: 11.0,
                    size: (2.6, 7.0),
                    color: 0xe4ecff,
                    power: 1.5,
                },
                Softbox {
                    around: 155.0,
                    above: 42.0,
                    distance: 9.0,
                    size: (6.0, 2.5),
                    color: 0xffd9ec,
                    power: 2.6,
                },
            ],
        },
        lens: Lens {
            target: v3(0.0, 2.55, 0.0),
            around: 0.0,
            above: 7.0,
            distance: 16.5,
            fov_y: 23.5,
            aperture: 0.13,
            focus_on: v3(0.0, 2.7, 1.0),
        },
        exposure: doc.look.default_exposure(),
        bloom: 0.025,
    }
}

fn creature_style_from_node(c: &CreatureNode, bg: &[u32]) -> toys::creature::CreatureStyle {
    toys::creature::CreatureStyle {
        skin: c.skin,
        skin_deep: c.skin_deep,
        belly: c.belly,
        blush: c.blush,
        ear: c.ear,
        bead: c.bead,
        prop_lollipop: c.prop_lollipop,
        lollipop_a: c.lollipop_a,
        lollipop_b: c.lollipop_b,
        heart_badge: c.heart_badge,
        badge_color: c.badge_color,
        bokeh_count: c.bokeh_count,
        floor: bg.first().copied().unwrap_or(0xe8aeb2),
        wall: bg.get(1).copied().unwrap_or(0x8e74ab),
    }
}
