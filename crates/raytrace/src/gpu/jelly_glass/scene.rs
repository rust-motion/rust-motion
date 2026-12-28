//! What goes where, turned into numbers: cameras, shapes and looks per scene.

use bytemuck::{Pod, Zeroable};

use super::post::Look;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Shape {
    pos_bound: [f32; 4],
    ax: [f32; 4],
    ay: [f32; 4],
    az: [f32; 4],
    dims: [f32; 4],
    tint: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct JellyConfig {
    /// height (1.50), lobes (14.0), twist (0.62), ior (1.36)
    pub shape: [f32; 4],
    /// pearl_count (9.0), show_cherry (1.0), show_rim (1.0), wobble_phase (0.0)
    pub opts: [f32; 4],
    /// base_rgb (foot), wobble_amp (0.0)
    pub tint_a: [f32; 4],
    /// top_rgb (crown), use_custom_tint (0.0 = classic rainbow)
    pub tint_b: [f32; 4],
    /// cherry_rgb, use_custom_cherry (0.0 = classic ruby)
    pub cherry: [f32; 4],
    /// spin_rad (0.0), bob_y (0.0), pulse_scale (1.0), pearl_size (1.0)
    pub env_ctrl: [f32; 4],
}

impl Default for JellyConfig {
    fn default() -> Self {
        Self {
            shape: [1.50, 14.0, 0.62, 1.36],
            opts: [9.0, 1.0, 1.0, 0.0],
            tint_a: [0.02, 0.85, 0.80, 0.0],
            tint_b: [1.00, 0.16, 0.50, 0.0],
            cherry: [0.36, 0.0, 0.008, 0.0],
            env_ctrl: [0.0, 0.0, 1.0, 1.0],
        }
    }
}

pub struct Scene {
    pub shader: &'static str,
    pub shapes: Vec<Shape>,
    pub jelly_cfg: Option<JellyConfig>,
    pub cam_pos: [f32; 4],
    pub cam_target: [f32; 4],
    pub tan_half_fov: f32,
    pub look: Look,
}

/// Optional camera orbit adjustment applied relative to the scene's default lens.
#[derive(Clone, Copy, Debug, Default)]
pub struct CameraAdjust {
    pub around_deg: f32,
    pub above_deg: f32,
    pub distance_scale: f32,
    pub fov_y_deg: Option<f32>,
    pub aperture_scale: Option<f32>,
}

pub fn apply_camera_adjust(
    cam_pos: &mut [f32; 4],
    cam_target: &mut [f32; 4],
    tan_half_fov: &mut f32,
    adj: CameraAdjust,
) {
    let target = [cam_target[0], cam_target[1], cam_target[2]];
    let dx = cam_pos[0] - target[0];
    let dy = cam_pos[1] - target[1];
    let dz = cam_pos[2] - target[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
    let base_around = dx.atan2(dz);
    let base_above = (dy / dist).clamp(-1.0, 1.0).asin();
    let dist_scale = if adj.distance_scale > 0.0 {
        adj.distance_scale
    } else {
        1.0
    };
    let new_dist = (dist * dist_scale).max(0.5);
    let new_around = base_around + adj.around_deg.to_radians();
    let new_above = (base_above + adj.above_deg.to_radians()).clamp(-1.35, 1.35);
    let (sa, ca) = new_around.sin_cos();
    let (se, ce) = new_above.sin_cos();
    cam_pos[0] = target[0] + sa * ce * new_dist;
    cam_pos[1] = target[1] + se * new_dist;
    cam_pos[2] = target[2] + ca * ce * new_dist;
    if let Some(scale) = adj.aperture_scale {
        cam_pos[3] *= scale.max(0.0);
    }
    cam_target[3] *= dist_scale;
    if let Some(fov) = adj.fov_y_deg {
        *tan_half_fov = (fov.clamp(5.0, 100.0) * 0.5).to_radians().tan();
    }
}

pub fn build(name: &str, width: u32, height: u32) -> Scene {
    match name {
        "jelly" => jelly(),
        "glass" => glass(width as f32 / height as f32),
        other => panic!("unknown scene {other}"),
    }
}

pub fn build_jelly(
    jelly_cfg: JellyConfig,
    exposure_mult: f32,
    bloom_strength: Option<f32>,
    vignette: Option<f32>,
    cam: CameraAdjust,
) -> Scene {
    let mut s = jelly();
    s.jelly_cfg = Some(jelly_cfg);
    s.look.exposure *= exposure_mult;
    if let Some(b) = bloom_strength {
        s.look.bloom_strength = b;
    }
    if let Some(v) = vignette {
        s.look.vignette = v;
    }
    if jelly_cfg.opts[1] < 0.5 {
        s.look.hero_glint_id = None;
    }
    apply_camera_adjust(&mut s.cam_pos, &mut s.cam_target, &mut s.tan_half_fov, cam);
    s
}

#[derive(Clone, Copy, Debug)]
pub struct GlassSpec {
    pub form: Form,
    pub at: [f32; 2],
    pub depth: f32,
    pub turn: [f32; 3],
    pub absorb: [f32; 3],
    pub dispersion: f32,
    pub coating: f32,
}

pub fn build_glass_custom(
    items: &[GlassSpec],
    width: u32,
    height: u32,
    exposure_mult: f32,
    bloom_strength: Option<f32>,
    vignette: Option<f32>,
    cam: CameraAdjust,
) -> Scene {
    let aspect = width as f32 / height.max(1) as f32;
    let eye_z = 11.0_f32;
    let mut tan_half_fov = (14.0_f32).to_radians().tan();
    let shapes = items
        .iter()
        .map(|it| {
            let (kind, dims, bound) = it.form.encode();
            let half_h = tan_half_fov * (eye_z - it.depth);
            let pos = [it.at[0] * half_h * aspect, it.at[1] * half_h, it.depth];
            let ax = rotate([1.0, 0.0, 0.0], it.turn);
            let ay = rotate([0.0, 1.0, 0.0], it.turn);
            let az = rotate([0.0, 0.0, 1.0], it.turn);
            Shape {
                pos_bound: [pos[0], pos[1], pos[2], bound + 0.02],
                ax: [ax[0], ax[1], ax[2], kind],
                ay: [ay[0], ay[1], ay[2], 0.0],
                az: [az[0], az[1], az[2], it.coating],
                dims,
                tint: [it.absorb[0], it.absorb[1], it.absorb[2], it.dispersion],
            }
        })
        .collect();
    let mut cam_pos = [0.0, 0.0, eye_z, 0.040];
    let mut cam_target = [0.0, 0.0, 0.0, eye_z - 0.1];
    apply_camera_adjust(&mut cam_pos, &mut cam_target, &mut tan_half_fov, cam);
    Scene {
        shader: include_str!("glass.wgsl"),
        shapes,
        jelly_cfg: None,
        cam_pos,
        cam_target,
        tan_half_fov,
        look: Look {
            exposure: 1.15 * exposure_mult,
            bloom_threshold: 0.9,
            bloom_strength: bloom_strength.unwrap_or(0.35),
            hero_glint_id: None,
            hero_glint_size: 0.5,
            extra_glints: 4,
            vignette: vignette.unwrap_or(0.14),
        },
    }
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn jelly() -> Scene {
    let eye = [0.0, 2.75, 7.65];
    let aim = [0.0, 1.03, 0.0];
    let focus = distance(eye, [0.0, 1.55, 0.55]);
    Scene {
        shader: include_str!("jelly.wgsl"),
        shapes: Vec::new(),
        jelly_cfg: Some(JellyConfig::default()),
        cam_pos: [eye[0], eye[1], eye[2], 0.040],
        cam_target: [aim[0], aim[1], aim[2], focus],
        tan_half_fov: (15.0_f32).to_radians().tan(),
        look: Look {
            exposure: 0.96,
            bloom_threshold: 0.50,
            bloom_strength: 0.62,
            hero_glint_id: Some(2),
            hero_glint_size: 1.35,
            extra_glints: 3,
            vignette: 0.10,
        },
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Form {
    Orb {
        radius: f32,
    },
    Torus {
        major: f32,
        minor: f32,
    },
    Cube {
        half: [f32; 3],
        corner: f32,
    },
    Gem {
        size: f32,
    },
    Capsule {
        half: f32,
        radius: f32,
    },
    TwistBar {
        half_width: f32,
        half_height: f32,
        twist: f32,
    },
    Coil {
        radius: f32,
        tube: f32,
        pitch: f32,
        turns: f32,
    },
    Knot {
        major: f32,
        offset: f32,
        tube: f32,
    },
    WavyRing {
        major: f32,
        minor: f32,
        waves: f32,
        amplitude: f32,
    },
    FlutedOrb {
        radius: f32,
        depth: f32,
        flutes: f32,
        twist: f32,
    },
}

impl Form {
    fn encode(self) -> (f32, [f32; 4], f32) {
        match self {
            Form::Orb { radius } => (0.0, [radius, 0.0, 0.0, 0.0], radius),
            Form::Torus { major, minor } => (1.0, [major, minor, 0.0, 0.0], major + minor),
            Form::Cube { half, corner } => (
                2.0,
                [half[0], half[1], half[2], corner],
                (half[0].powi(2) + half[1].powi(2) + half[2].powi(2)).sqrt(),
            ),
            Form::Gem { size } => (3.0, [size, 0.012, 0.0, 0.0], size * 1.27),
            Form::Capsule { half, radius } => (4.0, [half, radius, 0.0, 0.0], half + radius),
            Form::TwistBar {
                half_width,
                half_height,
                twist,
            } => (
                5.0,
                [half_width, half_height, twist, 0.07],
                (2.0 * half_width.powi(2) + half_height.powi(2)).sqrt(),
            ),
            Form::Coil {
                radius,
                tube,
                pitch,
                turns,
            } => (
                6.0,
                [radius, tube, pitch, turns],
                (radius.powi(2) + (pitch * turns).powi(2)).sqrt() + tube,
            ),
            Form::Knot {
                major,
                offset,
                tube,
            } => (7.0, [major, offset, tube, 0.0], major + offset + tube),
            Form::WavyRing {
                major,
                minor,
                waves,
                amplitude,
            } => (
                8.0,
                [major, minor, waves, amplitude],
                ((major + minor).powi(2) + (amplitude + minor).powi(2)).sqrt(),
            ),
            Form::FlutedOrb {
                radius,
                depth,
                flutes,
                twist,
            } => (9.0, [radius, depth, flutes, twist], radius + depth),
        }
    }
}

struct Item {
    form: Form,
    /// Position in the frame, -1..1 on both axes, and depth towards the viewer.
    at: [f32; 2],
    depth: f32,
    /// Degrees around x, then y, then z.
    turn: [f32; 3],
    /// Absorption colour per unit length.
    absorb: [f32; 3],
    dispersion: f32,
    coating: f32,
}

fn rotate(v: [f32; 3], turn: [f32; 3]) -> [f32; 3] {
    let [rx, ry, rz] = turn.map(f32::to_radians);
    let (s, c) = rx.sin_cos();
    let v = [v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]];
    let (s, c) = ry.sin_cos();
    let v = [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]];
    let (s, c) = rz.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]
}

fn glass(aspect: f32) -> Scene {
    const CLEAR: [f32; 3] = [0.03, 0.025, 0.015];
    const ICE: [f32; 3] = [0.20, 0.08, 0.02];
    const LILAC: [f32; 3] = [0.10, 0.20, 0.03];
    const AMBER: [f32; 3] = [0.02, 0.10, 0.32];
    const ROSE: [f32; 3] = [0.02, 0.24, 0.10];
    const MINT: [f32; 3] = [0.22, 0.02, 0.10];

    let item = |form, at, depth, turn, absorb, dispersion, coating| Item {
        form,
        at,
        depth,
        turn,
        absorb,
        dispersion,
        coating,
    };
    let items = [
        item(
            Form::Knot {
                major: 0.82,
                offset: 0.30,
                tube: 0.185,
            },
            [0.02, 0.04],
            0.0,
            [68.0, 12.0, -14.0],
            CLEAR,
            1.0,
            0.16,
        ),
        item(
            Form::Orb { radius: 0.54 },
            [-0.62, 0.66],
            0.1,
            [0.0, 0.0, 0.0],
            CLEAR,
            1.0,
            0.0,
        ),
        item(
            Form::Cube {
                half: [0.41, 0.41, 0.41],
                corner: 0.07,
            },
            [0.62, 0.62],
            0.0,
            [34.0, 42.0, 14.0],
            ICE,
            1.0,
            0.0,
        ),
        item(
            Form::Coil {
                radius: 0.27,
                tube: 0.085,
                pitch: 0.27,
                turns: 2.0,
            },
            [0.04, 0.73],
            -0.4,
            [14.0, 0.0, -68.0],
            LILAC,
            1.0,
            0.45,
        ),
        item(
            Form::Capsule {
                half: 0.40,
                radius: 0.23,
            },
            [-0.77, 0.19],
            0.2,
            [20.0, 0.0, 38.0],
            ROSE,
            1.0,
            0.0,
        ),
        item(
            Form::Gem { size: 0.45 },
            [0.72, 0.11],
            0.1,
            [18.0, 28.0, 8.0],
            CLEAR,
            1.3,
            0.0,
        ),
        item(
            Form::FlutedOrb {
                radius: 0.50,
                depth: 0.055,
                flutes: 10.0,
                twist: 1.5,
            },
            [-0.68, -0.31],
            0.0,
            [18.0, 0.0, -16.0],
            AMBER,
            1.0,
            0.0,
        ),
        item(
            Form::TwistBar {
                half_width: 0.25,
                half_height: 0.66,
                twist: 2.1,
            },
            [0.69, -0.45],
            0.1,
            [8.0, 20.0, -24.0],
            CLEAR,
            1.0,
            0.30,
        ),
        item(
            Form::WavyRing {
                major: 0.52,
                minor: 0.15,
                waves: 5.0,
                amplitude: 0.11,
            },
            [-0.07, -0.69],
            0.3,
            [62.0, 0.0, 10.0],
            MINT,
            1.0,
            0.0,
        ),
        item(
            Form::Torus {
                major: 0.30,
                minor: 0.115,
            },
            [-0.73, -0.77],
            -0.2,
            [52.0, 24.0, 30.0],
            CLEAR,
            1.0,
            0.35,
        ),
        item(
            Form::Orb { radius: 0.19 },
            [0.43, -0.82],
            1.0,
            [0.0, 0.0, 0.0],
            ICE,
            1.0,
            0.0,
        ),
        item(
            Form::Orb { radius: 0.13 },
            [-0.29, 0.43],
            1.3,
            [0.0, 0.0, 0.0],
            ROSE,
            1.0,
            0.0,
        ),
        item(
            Form::Orb { radius: 0.24 },
            [0.36, 0.38],
            -1.8,
            [0.0, 0.0, 0.0],
            CLEAR,
            1.0,
            0.3,
        ),
        item(
            Form::Orb { radius: 0.10 },
            [0.83, -0.15],
            1.6,
            [0.0, 0.0, 0.0],
            LILAC,
            1.0,
            0.0,
        ),
        item(
            Form::Cube {
                half: [0.17, 0.17, 0.17],
                corner: 0.035,
            },
            [-0.34, -0.40],
            -1.4,
            [40.0, 30.0, 20.0],
            CLEAR,
            1.0,
            0.0,
        ),
        item(
            Form::Cube {
                half: [0.11, 0.11, 0.11],
                corner: 0.025,
            },
            [0.83, 0.87],
            -0.6,
            [20.0, 50.0, 40.0],
            AMBER,
            1.0,
            0.0,
        ),
    ];

    let eye_z = 11.0_f32;
    let tan_half_fov = (14.0_f32).to_radians().tan();
    let shapes = items
        .iter()
        .map(|it| {
            let (kind, dims, bound) = it.form.encode();
            let half_h = tan_half_fov * (eye_z - it.depth);
            let pos = [it.at[0] * half_h * aspect, it.at[1] * half_h, it.depth];
            let ax = rotate([1.0, 0.0, 0.0], it.turn);
            let ay = rotate([0.0, 1.0, 0.0], it.turn);
            let az = rotate([0.0, 0.0, 1.0], it.turn);
            Shape {
                pos_bound: [pos[0], pos[1], pos[2], bound + 0.02],
                ax: [ax[0], ax[1], ax[2], kind],
                ay: [ay[0], ay[1], ay[2], 0.0],
                az: [az[0], az[1], az[2], it.coating],
                dims,
                tint: [it.absorb[0], it.absorb[1], it.absorb[2], it.dispersion],
            }
        })
        .collect();

    Scene {
        shader: include_str!("glass.wgsl"),
        shapes,
        jelly_cfg: None,
        cam_pos: [0.0, 0.0, eye_z, 0.040],
        cam_target: [0.0, 0.0, 0.0, eye_z - 0.1],
        tan_half_fov,
        look: Look {
            exposure: 1.15,
            bloom_threshold: 0.9,
            bloom_strength: 0.35,
            hero_glint_id: None,
            hero_glint_size: 0.5,
            extra_glints: 4,
            vignette: 0.14,
        },
    }
}
