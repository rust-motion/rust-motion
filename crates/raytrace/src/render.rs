//! Path tracer: GGX coat over Lambert, metals and rough glass, next-event estimation on
//! softboxes, environment maps and local lights with MIS, thin-lens camera.
//!
//! Published methods used here: Schlick's Fresnel approximation (1994), the GGX distribution and
//! its Smith masking term (Walter et al., "Microfacet Models for Refraction through Rough
//! Surfaces", 2007), sampling of the visible normals (Heitz, "Sampling the GGX Distribution of
//! Visible Normals", 2018; see `visible_normal`) and the power heuristic for multiple importance
//! sampling (Veach, "Robust Monte Carlo Methods for Light Transport Simulation", 1997).

use crate::dielectric::{self, Media};
use crate::math::{basis, v3, PI, V3};
use crate::rng::Sampler;
use crate::scene::{Hit, Material, Scene, Shadow};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub eye: V3,
    pub target: V3,
    pub up: V3,
    /// Vertical field of view in degrees.
    pub fov: f32,
    pub aperture: f32,
    pub focus: f32,
}

/// Render tier. A tier is a host setting, never stored in a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// Long side at most 480 pixels, one sample per pixel, direct light only.
    Sketch,
    /// Half scale, 32 samples per pixel with an error estimate stopping rule.
    Preview,
    /// Full viewport, 512 samples per pixel.
    Final,
}

impl Tier {
    /// The device scale applied to the document viewport for this tier.
    pub fn scale(self, width: usize, height: usize) -> f32 {
        match self {
            Tier::Sketch => {
                let long = width.max(height).max(1) as f32;
                (480.0 / long).min(1.0)
            }
            Tier::Preview => 0.5,
            Tier::Final => 1.0,
        }
    }

    /// Builds the tier's default settings for a viewport and content seed.
    pub fn settings(self, width: usize, height: usize, seed: u32) -> Settings {
        let scale = self.scale(width, height);
        let scaled = |n: usize| ((n as f32 * scale).round() as usize).max(1);
        let (spp, noise, depth) = match self {
            Tier::Sketch => (1, 0.0, 1),
            Tier::Preview => (32, 0.02, 6),
            Tier::Final => (512, 0.0, 6),
        };
        Settings {
            width: scaled(width),
            height: scaled(height),
            spp,
            noise,
            depth,
            seed,
            multi_ggx: false,
            shadow_terminator: 0.0,
            caustics: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub width: usize,
    pub height: usize,
    /// Upper bound; a pixel stops earlier once its error estimate is below `noise`.
    pub spp: u32,
    pub noise: f32,
    pub depth: u32,
    pub seed: u32,
    /// Enable Turquin / Blender Cycles `multi_ggx` energy compensation on rough microfacets.
    pub multi_ggx: bool,
    /// Shadow terminator smoothing/offset factor in `[0, 1]` (inspired by Cycles'
    /// `shadow_terminator_geometry_offset`). 0 disables it.
    pub shadow_terminator: f32,
    /// Lets glass solids focus light: past one, area lights, softboxes and the environment map
    /// are found only by rays that bend through it, which is noisier. Otherwise shadow rays go
    /// straight through glass.
    pub caustics: bool,
}

fn fresnel(f0: f32, c: f32) -> f32 {
    let m = (1.0 - c).clamp(0.0, 1.0);
    let m2 = m * m;
    f0 + (1.0 - f0) * m2 * m2 * m
}

fn fresnel_rgb(f0: V3, c: f32) -> V3 {
    let m = (1.0 - c).clamp(0.0, 1.0);
    let m2 = m * m;
    f0 + (V3::splat(1.0) - f0) * (m2 * m2 * m)
}

/// The shading normal `ns`, tilted back toward the surface's own `ng` as far as it takes for the
/// mirror direction of the view `v` to leave the surface.
///
/// A smooth or mapped normal far from `ng` mirrors `v` below the surface, where the path has to
/// end; on a metal, which has no diffuse part, that shows as a dark rim. `v` and `ng` are on the
/// same side.
fn reflecting_normal(ng: V3, ns: V3, v: V3, roughness: f32) -> V3 {
    let mirror = ns * (2.0 * v.dot(ns)) - v;
    // How far above the surface the mirror direction has to be. A rough surface reflects in a
    // wider lobe, so its middle has to clear the surface by more; never by more than the view
    // does, and not so much that the normals of rough metals go flat.
    let lobe = (roughness * roughness).max(0.002);
    let floor = (4.0 * lobe).clamp(0.02, 0.25).min(0.9 * ng.dot(v)).max(0.0);
    if mirror.dot(ng) >= floor {
        return ns;
    }
    let along = mirror - ng * mirror.dot(ng);
    let length = along.len();
    if length <= 1e-6 {
        return ng;
    }
    let raised = along * ((1.0 - floor * floor).sqrt() / length) + ng * floor;
    // The half vector mirrors `v` onto `raised`.
    (v + raised).norm()
}

/// Specular reflectance at normal incidence, per channel: a metal reflects its own colour.
fn specular_f0(m: &Material) -> V3 {
    V3::splat(m.f0).lerp(m.base, m.metallic.clamp(0.0, 1.0))
}

/// Probability of sampling the specular lobe.
fn specular_probability(m: &Material, v: V3) -> f32 {
    let dielectric = (fresnel(m.f0, v.z) * 3.0 + 0.12).clamp(0.15, 0.8);
    if m.metallic > 0.0 {
        dielectric + (0.95 - dielectric) * m.metallic.min(1.0)
    } else {
        dielectric
    }
}

fn d_ggx(nh: f32, a2: f32) -> f32 {
    let d = nh * nh * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d)
}

fn g1(nx: f32, a2: f32) -> f32 {
    2.0 * nx / (nx + (a2 + (1.0 - a2) * nx * nx).sqrt())
}

/// BSDF value times cosine (diffuse part, specular part) and the sampling density, for
/// directions in the local frame.
fn eval(m: &Material, spec_p: f32, v: V3, l: V3) -> (V3, V3, f32) {
    if l.z <= 0.0 || v.z <= 0.0 {
        return (V3::ZERO, V3::ZERO, 0.0);
    }
    let a = (m.roughness * m.roughness).max(0.002);
    let a2 = a * a;
    let h = (v + l).norm();
    let d = d_ggx(h.z, a2);
    let (gv, gl) = (g1(v.z, a2), g1(l.z, a2));
    let spec = if m.metallic > 0.0 {
        fresnel_rgb(specular_f0(m), v.dot(h).max(0.0)) * (d * gv * gl / (4.0 * v.z))
    } else {
        let f = fresnel(m.f0, v.dot(h).max(0.0));
        V3::splat(d * f * gv * gl / (4.0 * v.z))
    };
    let keep = (1.0 - fresnel(m.f0, v.z)) * (1.0 - fresnel(m.f0, l.z));
    let mut diff = m.base * (keep * l.z / PI);
    if m.metallic > 0.0 {
        diff *= 1.0 - m.metallic.min(1.0);
    }
    let pdf = spec_p * d * gv / (4.0 * v.z) + (1.0 - spec_p) * l.z / PI;
    (diff, spec, pdf)
}

/// A GGX micronormal drawn from the distribution of normals visible from `v`, in the local frame
/// where z is the surface normal. `a` is the GGX width.
///
/// GGX is the distribution of normals of an ellipsoid with semi-axes (1, 1, `a`). Scaling
/// directions by (`a`, `a`, 1) turns that ellipsoid into a unit hemisphere. A mirror sphere
/// spreads a parallel beam evenly over all directions, because the area it shows to the beam,
/// `(v.h) dh`, is a quarter of the reflected solid angle. So the reflections off the upper
/// hemisphere are uniform on the spherical cap `o.z > -v.z`: sample that cap, take the half
/// vector and scale it back. Dupuy and Benyoub (2023) use the same property; this is written
/// from the geometry.
///
/// The reflection of `v` about the result has density `D(h) G1(v) / (4 v.z)`, which is the
/// specular term of the density in `eval`.
fn visible_normal(v: V3, a: f32, u1: f32, u2: f32) -> V3 {
    // The view direction as the hemisphere sees it.
    let s = v3(a * v.x, a * v.y, v.z).norm();
    // Uniform on a sphere means uniform in height.
    let z = 1.0 - u1 * (1.0 + s.z);
    let r = ((1.0 - z) * (1.0 + z)).max(0.0).sqrt();
    let phi = 2.0 * PI * u2;
    let h = s + v3(r * libm::cosf(phi), r * libm::sinf(phi), z);
    // A normal goes back with the inverse transpose of the scaling.
    v3(a * h.x, a * h.y, h.z.max(1e-6)).norm()
}

fn sample_dir(m: &Material, spec_p: f32, v: V3, pick: f32, x: f32, y: f32) -> V3 {
    if pick < spec_p {
        let a = (m.roughness * m.roughness).max(0.002);
        let h = visible_normal(v, a, x, y);
        h * (2.0 * v.dot(h)) - v
    } else {
        let r = x.sqrt();
        let phi = 2.0 * PI * y;
        v3(
            r * libm::cosf(phi),
            r * libm::sinf(phi),
            (1.0 - x).max(0.0).sqrt(),
        )
    }
}

fn power_heuristic(a: f32, b: f32) -> f32 {
    a * a / (a * a + b * b)
}

fn clamp_lum(c: V3, max: f32) -> V3 {
    let l = c.lum();
    if l > max {
        c * (max / l)
    } else {
        c
    }
}

/// Deterministic 16×16 directional albedo table `E(cos_theta, alpha)` for single-scatter GGX
/// with `F0 = 1`, built from our own `visible_normal` + `g1` estimator.
/// Used for Turquin (2019) / Blender Cycles `multi_ggx` energy compensation.
fn ggx_dir_albedo(ndv: f32, alpha: f32) -> f32 {
    use std::sync::OnceLock;
    const N: usize = 16;
    static TABLE: OnceLock<[[f32; N]; N]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut grid = [[1.0_f32; N]; N];
        for (ia, row) in grid.iter_mut().enumerate() {
            let a = (0.045 + (ia as f32 / (N - 1) as f32) * 0.955).clamp(0.045, 1.0);
            let a2 = a * a;
            for (iv, cell) in row.iter_mut().enumerate() {
                let vz = ((iv as f32 + 0.5) / N as f32).clamp(0.01, 1.0);
                let v = v3((1.0 - vz * vz).max(0.0).sqrt(), 0.0, vz);
                let mut sum = 0.0_f32;
                let samples = 12usize;
                for sy in 0..samples {
                    for sx in 0..samples {
                        let u1 = (sx as f32 + 0.5) / samples as f32;
                        let u2 = (sy as f32 + 0.5) / samples as f32;
                        let h = visible_normal(v, a, u1, u2);
                        let l = h * (2.0 * v.dot(h)) - v;
                        if l.z > 0.0 {
                            sum += g1(l.z, a2);
                        }
                    }
                }
                *cell = (sum / (samples * samples) as f32).clamp(0.05, 1.0);
            }
        }
        grid
    });
    let u = ndv.clamp(0.0, 1.0) * (N - 1) as f32;
    let w = ((alpha - 0.045) / 0.955).clamp(0.0, 1.0) * (N - 1) as f32;
    let (u0, u1) = (u.floor() as usize, (u.ceil() as usize).min(N - 1));
    let (w0, w1) = (w.floor() as usize, (w.ceil() as usize).min(N - 1));
    let (fu, fw) = (u - u0 as f32, w - w0 as f32);
    let e0 = table[w0][u0] * (1.0 - fu) + table[w0][u1] * fu;
    let e1 = table[w1][u0] * (1.0 - fu) + table[w1][u1] * fu;
    e0 * (1.0 - fw) + e1 * fw
}

/// Grazing-angle retroreflective microfiber sheen lobe (Charlie / Estevez & Kulla 2017
/// approximation inspired by Blender Cycles' `closure/bsdf_sheen.h`).
#[inline]
fn eval_sheen(m: &Material, v: V3, l: V3) -> V3 {
    if m.sheen <= 0.0 || v.z <= 0.0 || l.z <= 0.0 {
        return V3::ZERO;
    }
    let h = (v + l).norm();
    let alpha = (m.roughness * m.roughness).clamp(0.08, 1.0);
    let inv_a = 1.0 / alpha;
    let sin2h = (1.0 - h.z * h.z).max(0.0);
    let ndf = (2.0 + inv_a) * libm::powf(sin2h, 0.5 * inv_a) / (2.0 * PI);
    // Soft visibility denominator keeping grazing energy strictly bounded.
    let vis = 1.0 / (4.0 * (l.z + v.z - l.z * v.z).max(0.15));
    let sheen_tint = m.base.lerp(V3::splat(1.0), 0.72);
    sheen_tint * (m.sheen.clamp(0.0, 1.0) * ndf * vis * l.z)
}

fn eval_with_opts(m: &Material, spec_p: f32, v: V3, l: V3, multi_ggx: bool) -> (V3, V3, f32) {
    let (mut diff, mut spec, pdf) = eval(m, spec_p, v, l);
    if multi_ggx && l.z > 0.0 && v.z > 0.0 {
        let a = (m.roughness * m.roughness).max(0.002);
        let ev = ggx_dir_albedo(v.z, a);
        if m.metallic > 0.0 {
            spec *= V3::splat(1.0) + specular_f0(m) * ((1.0 - ev) / ev.max(0.05));
        } else {
            let ms = 1.0 + m.f0 * (1.0 - ev) / ev.max(0.05);
            spec *= ms;
        }
    }
    if m.sheen > 0.0 && l.z > 0.0 && v.z > 0.0 {
        let sheen = eval_sheen(m, v, l);
        let keep = 1.0 - m.sheen.clamp(0.0, 1.0) * (1.0 - v.z).powi(3) * 0.45;
        diff = diff * keep + sheen;
    }
    (diff, spec, pdf)
}

/// Deterministic bounded random-walk subsurface scattering step for translucent solids
/// (skin, wax, candy, jelly). Returns `(exit_pos, exit_normal, attenuation)`.
fn random_walk_sss(
    scene: &Scene,
    entry_p: V3,
    entry_ng: V3,
    albedo: V3,
    radius: f32,
    s: &mut Sampler,
) -> (V3, V3, V3) {
    let mfp = radius.max(0.005);
    let mut pos = entry_p - entry_ng * (mfp * 0.18);
    let mut dir = -entry_ng;
    let mut atten = V3::splat(1.0);
    // Absorption shaped by albedo so deeper walks warm/saturate like real wax or skin.
    let step_tint = v3(
        albedo.x.clamp(0.08, 0.99),
        albedo.y.clamp(0.08, 0.99),
        albedo.z.clamp(0.08, 0.99),
    );
    for _ in 0..4 {
        let u = (1.0 - s.next1()).clamp(1e-4, 1.0);
        let dist = (-libm::logf(u) * mfp).min(mfp * 2.5);
        let (x, y) = s.next2();
        let phi = 2.0 * PI * y;
        let cz = 1.0 - 2.0 * x;
        let sz = (1.0 - cz * cz).max(0.0).sqrt();
        let (tx, ty) = basis(dir);
        dir = (tx * (sz * libm::cosf(phi)) + ty * (sz * libm::sinf(phi)) + dir * cz).norm();
        // Check if the random walk emerges through a nearby surface boundary.
        if let Some(exit) = scene.intersect(pos, dir) {
            if exit.t <= dist && exit.t > 1e-4 {
                atten *= v3(
                    libm::powf(step_tint.x, 0.35 + exit.t / mfp * 0.2),
                    libm::powf(step_tint.y, 0.35 + exit.t / mfp * 0.2),
                    libm::powf(step_tint.z, 0.35 + exit.t / mfp * 0.2),
                );
                let out_n = if exit.ng.dot(entry_ng) >= 0.0 {
                    exit.ng
                } else {
                    -exit.ng
                };
                return (exit.p + out_n * (1e-4 + exit.t * 2e-6), out_n, atten);
            }
        }
        pos += dir * dist;
        atten *= v3(
            libm::powf(step_tint.x, 0.22),
            libm::powf(step_tint.y, 0.22),
            libm::powf(step_tint.z, 0.22),
        );
    }
    // Project back toward the entry plane when walk finishes inside the volume.
    let exit_p = entry_p + (pos - entry_p) * 0.25 + entry_ng * 2e-4;
    (exit_p, entry_ng, atten)
}

/// Glass interfaces a path may cross on top of its `depth` bounces.
const MAX_GLASS_EVENTS: u32 = 16;

/// Where a path goes after meeting glass, in the local frame of the surface.
struct GlassBounce {
    l: V3,
    weight: V3,
    reflected: bool,
}

/// Reflectance of a rough glass interface for red, green and blue, whose indices `eta` gives.
fn glass_fresnel(m: &Material, eta: V3, cos: f32) -> V3 {
    let one = |eta| {
        let reflectance = dielectric::fresnel(cos, eta);
        if m.thin_walled {
            dielectric::thin_pane_fresnel(reflectance)
        } else {
            reflectance
        }
    };
    v3(one(eta.x), one(eta.y), one(eta.z))
}

/// Light that a rough glass surface reflects from `l` toward `v`, times the cosine, for
/// directions in the local frame: the integral of what [`sample_glass`] samples.
fn glass_reflection(m: &Material, eta: V3, v: V3, l: V3) -> V3 {
    let a = (m.roughness * m.roughness).max(0.002);
    let a2 = a * a;
    let h = (v + l).norm();
    let shape = d_ggx(h.z, a2) * g1(v.z, a2) * g1(l.z, a2) / (4.0 * v.z);
    glass_fresnel(m, eta, v.dot(h)) * shape
}

/// Which colours a path still carries, as far as refraction is concerned.
#[derive(Clone, Copy, PartialEq)]
enum Colour {
    /// All three, which have met no dispersive interface.
    White,
    /// One, chosen where the path first bent by colour.
    Only(usize),
}

fn channel(v: V3, at: usize) -> f32 {
    [v.x, v.y, v.z][at]
}

/// Reflects or refracts at a rough glass interface, chosen by its Fresnel reflectance. `eta` is
/// the index on the incoming side over the index on the far side, for red, green and blue.
///
/// Reflection keeps every colour. Refraction by a dispersive interface bends each its own way,
/// so a white path goes on with one of them, three times as strong.
fn sample_glass(
    m: &Material,
    eta: V3,
    colour: &mut Colour,
    front_face: bool,
    v: V3,
    s: &mut Sampler,
) -> Option<GlassBounce> {
    let a = (m.roughness * m.roughness).max(0.002);
    let (x, y) = s.next2();
    let h = visible_normal(v, a, x, y);
    let dispersive = eta.x != eta.z;
    let at = match *colour {
        Colour::Only(at) => at,
        Colour::White if dispersive => ((s.next1() * 3.0) as usize).min(2),
        Colour::White => 1,
    };
    let reflectance = glass_fresnel(m, eta, v.dot(h));
    // A white path reflects as often as its three colours do on average.
    let chance = match *colour {
        Colour::White if dispersive => (reflectance.x + reflectance.y + reflectance.z) / 3.0,
        _ => channel(reflectance, at),
    };
    let reflected = s.next1() < chance;
    let (l, tint) = if reflected {
        (dielectric::reflect(v, h), reflectance / chance)
    } else if m.thin_walled {
        (dielectric::through_pane(dielectric::reflect(v, h)), m.base)
    } else {
        // The colour tints light once, on its way into the solid.
        let mut tint = if front_face { m.base } else { V3::splat(1.0) };
        tint *= (1.0 - channel(reflectance, at)) / (1.0 - chance);
        if dispersive && *colour == Colour::White {
            *colour = Colour::Only(at);
            let only = |k| if k == at { 3.0 } else { 0.0 };
            tint *= v3(only(0), only(1), only(2));
        }
        (dielectric::refract(v, h, channel(eta, at))?, tint)
    };
    if reflected != (l.z > 0.0) || l.z == 0.0 {
        return None;
    }
    Some(GlassBounce {
        l,
        weight: tint * g1(l.z.abs(), a * a),
        reflected,
    })
}

fn trace(
    scene: &Scene,
    mut o: V3,
    mut d: V3,
    s: &mut Sampler,
    depth: u32,
    multi_ggx: bool,
    shadow_terminator: f32,
    caustics: bool,
) -> V3 {
    let mut out = V3::ZERO;
    let mut through = V3::splat(1.0);
    // Throughput through the specular lobe of the last surface bounce: what reflection-only
    // cards light, and what a sampled light found past glass may still add.
    let mut glossy = V3::splat(1.0);
    let mut last_pdf = 0.0;
    // Surface bounces taken, which `depth` limits, and glass interfaces met.
    let (mut bounce, mut glass_events) = (0u32, 0u32);
    // Whether this ray came from the camera or from glass, so that no light sample competes
    // with what it finds.
    let mut specular = true;
    // Whether the ray left a lit surface, and whether it has crossed glass since. Shadow rays
    // go straight through glass with the diffuse share of the sampled lights, so only the
    // specular share of such a light is left for the bent ray to add.
    let (mut lit_vertex, mut behind_glass) = (false, false);
    // Whether any of that glass was solid, so that it bent the ray.
    let mut behind_solid = false;
    // The glass solids the ray is inside of, and what the indices have scaled the throughput
    // by: radiance over the index squared is what a ray keeps, so the scale is the square of
    // the index that the path started in over the one that it is in now. It is worked out
    // from the media rather than built up crossing by crossing, so that a surface that the ray
    // misses, such as a face that two solids share, cannot brighten or darken the sky.
    let mut media = Media::default();
    let mut squeeze = 1.0f32;
    // The index that the camera is in, which a path learns by leaving a solid that it never
    // entered, and whether it has entered one.
    let (mut started_in, mut entered) = (1.0f32, false);
    let mut colour = Colour::White;
    // Light samples at the last bounce share their weight with a bounced ray, so a path goes
    // one segment further to find what they sampled, and nothing else.
    // With caustics, a softbox past a solid is one of those lights.
    let found_by_rays =
        scene.bounced_rays_find_lights() || (caustics && !scene.env.boxes.is_empty());
    let segments = depth + u32::from(depth > 0 && found_by_rays);
    while bounce < segments && glass_events <= MAX_GLASS_EVENTS {
        let closing = bounce == depth;
        let found = scene.intersect(o, d);
        // With caustics, nothing samples the lights past a solid, so a ray that bent there
        // finds them in full.
        let bent = caustics && behind_solid;
        let counted = lit_vertex && behind_glass && !bent;
        // Area lights are found by bounced rays, never by the camera itself.
        if !scene.lights.is_empty() && bounce + glass_events > 0 {
            let path = if counted { glossy } else { through };
            let reach = found.as_ref().map_or(f32::MAX, |h| h.t);
            for light in &scene.lights {
                let Some((t, radiance, pdf)) = light.hit(o, d) else {
                    continue;
                };
                if t >= reach {
                    continue;
                }
                let w = if specular {
                    1.0
                } else {
                    power_heuristic(last_pdf, pdf)
                };
                let c = path * radiance * dielectric::absorb(media.sigma(), t) * w;
                out += if bounce > 1 { clamp_lum(c, 6.0) } else { c };
            }
        }
        let hit: Hit = match found {
            Some(h) => h,
            None => {
                // The sky is in the air, whatever the ray still counts itself inside of.
                let air = started_in * started_in / squeeze;
                through *= air;
                glossy *= air;
                // A camera ray that hits nothing shows the colour behind the scene.
                if bounce + glass_events == 0 {
                    if let Some(backdrop) = scene.env.backdrop {
                        out += backdrop;
                        break;
                    }
                }
                let mut l = match &scene.env.map {
                    None if closing => V3::ZERO,
                    None => scene.env.sky_radiance(d),
                    Some(map) => {
                        let w = if specular || !map.has_light() {
                            1.0
                        } else {
                            power_heuristic(last_pdf, map.pdf(d))
                        };
                        map.radiance(d) * w
                    }
                };
                let (lit, card) = if closing && !(lit_vertex && bent) {
                    (V3::ZERO, V3::ZERO)
                } else {
                    scene.env.box_radiance(d)
                };
                let mut c = V3::ZERO;
                if lit.max_comp() > 0.0 || card.max_comp() > 0.0 {
                    let w = if specular {
                        1.0
                    } else {
                        power_heuristic(last_pdf, scene.env.pdf(d))
                    };
                    if counted {
                        c += glossy * (lit * w);
                    } else {
                        l += lit * w;
                    }
                    c += glossy * (card * w);
                }
                // Nothing samples the gradient sky, so glass does not change what it adds.
                let path = if counted && scene.env.map.is_some() {
                    glossy
                } else {
                    through
                };
                c += path * l;
                out += if bounce > 1 { clamp_lum(c, 6.0) } else { c };
                break;
            }
        };
        let m = hit.material;
        let left = dielectric::absorb(media.absorption(&hit), hit.t);
        through *= left;
        glossy *= left;
        let w = -d;
        // A metal has nothing but its reflection, which a bent normal must not lose.
        let n = if m.metallic > 0.0 {
            reflecting_normal(hit.ng, hit.ns, w, m.roughness)
        } else {
            hit.ns
        };
        let (tx, ty) = basis(n);
        let mut v = v3(w.dot(tx), w.dot(ty), w.dot(n));
        if v.z < 1e-4 {
            v.z = 1e-4;
            v = v.norm();
        }
        if !closing && hit.emission.max_comp() > 0.0 {
            out += through * hit.emission;
        }
        if m.unlit {
            if !closing {
                out += through * m.base;
            }
            break;
        }
        if !closing && m.glow > 0.0 {
            // Brightens the grazing rim with the object's own colour.
            let rim = 1.0 - v.z;
            out += through * m.base * (m.glow * (0.25 + rim * rim));
        }
        if m.transmission > 0.0 && (m.transmission >= 1.0 || s.next1() < m.transmission) {
            let eta = media.eta(&hit);
            // The outside of glass also shines with the lights no reflected ray can hit.
            if !closing && (m.thin_walled || hit.front_face) {
                let start = hit.p + hit.ng * (1e-4 + hit.t * 2e-6);
                for light in scene.lights.iter().filter(|light| !light.hittable()) {
                    let u = if light.needs_random() {
                        s.next2()
                    } else {
                        (0.0, 0.0)
                    };
                    let Some(sample) = light.sample(start, u) else {
                        continue;
                    };
                    let l = v3(sample.dir.dot(tx), sample.dir.dot(ty), sample.dir.dot(n));
                    if l.z <= 0.0 || sample.dir.dot(hit.ng) <= 0.0 {
                        continue;
                    }
                    let value = sample.value * glass_reflection(&m, eta, v, l);
                    if value.max_comp() <= 1e-6 {
                        continue;
                    }
                    let pass = match scene.shadow(start, sample.dir, sample.distance, media) {
                        Some(Shadow::Clear(pass) | Shadow::Glass(pass, _)) => pass,
                        None => continue,
                    };
                    let c = through * value * pass;
                    out += if bounce > 0 { clamp_lum(c, 6.0) } else { c };
                }
            }
            let Some(next) = sample_glass(&m, eta, &mut colour, hit.front_face, v, s) else {
                break;
            };
            d = (tx * next.l.x + ty * next.l.y + n * next.l.z).norm();
            if next.reflected != (d.dot(hit.ng) > 0.0) {
                break;
            }
            let step = hit.ng * (1e-4 + hit.t * 2e-6);
            o = if next.reflected {
                hit.p + step
            } else {
                hit.p - step
            };
            through *= next.weight;
            glossy *= next.weight;
            if !next.reflected && !m.thin_walled {
                // A path that was white is squeezed as much as the colour it goes on with.
                let at = match colour {
                    Colour::Only(at) => at,
                    Colour::White => 1,
                };
                if !hit.front_face && !entered && !media.holds(hit.solid) {
                    started_in = channel(dielectric::indices(&m), at);
                }
                entered |= hit.front_face;
                media.cross(&hit);
                let ratio = started_in / channel(media.ior(), at);
                let scale = ratio * ratio;
                through *= scale / squeeze;
                glossy *= scale / squeeze;
                squeeze = scale;
            }
            behind_glass |= !next.reflected;
            behind_solid |= !next.reflected && !m.thin_walled;
            specular = true;
            glass_events += 1;
            if glass_events > 4 {
                let q = (through.max_comp() / squeeze).min(0.95);
                if s.next1() >= q {
                    break;
                }
                through *= 1.0 / q;
                glossy *= 1.0 / q;
            }
            continue;
        }
        if closing {
            break;
        }
        let spec_p = specular_probability(&m, v);
        let start = hit.p + hit.ng * (1e-4 + hit.t * 2e-6);

        // Whether a light direction is above the surface, in the local frame, how much of it the
        // shadow terminator keeps and where its shadow ray starts.
        let facing = |ld: V3| -> Option<(V3, f32, V3)> {
            let l = v3(ld.dot(tx), ld.dot(ty), ld.dot(n));
            let ng_dot = ld.dot(hit.ng);
            // Cycles-style shadow terminator softening when shading normal faces light across a
            // curving low-poly silhouette.
            let term_w = if shadow_terminator > 0.0 {
                let slope = (1.0 - hit.ng.dot(hit.ns).clamp(0.0, 1.0)).max(0.0);
                let cut = -shadow_terminator * slope * 0.65;
                if ng_dot <= cut {
                    0.0
                } else if ng_dot <= 0.0 {
                    ((ng_dot - cut) / (-cut).max(1e-5)).clamp(0.0, 1.0)
                } else {
                    1.0
                }
            } else if ng_dot > 0.0 {
                1.0
            } else {
                0.0
            };
            if l.z <= 0.0 || term_w <= 0.0 {
                return None;
            }
            let term_lift = if shadow_terminator > 0.0 && ng_dot < 0.15 {
                let slope = (1.0 - hit.ng.dot(hit.ns).clamp(0.0, 1.0)).max(0.0);
                shadow_terminator * slope * 0.012
            } else {
                0.0
            };
            Some((l, term_w, start + hit.ng * term_lift))
        };
        let limit = |c: V3| if bounce > 0 { clamp_lum(c, 6.0) } else { c };

        // Direct light from the softboxes.
        {
            let pick = s.next1();
            let (x, y) = s.next2();
            if !scene.env.boxes.is_empty() {
                let ld = scene.env.sample(pick, x, y);
                if let Some((l, term_w, shadow_start)) = facing(ld) {
                    let (diff, spec, bp) = eval_with_opts(&m, spec_p, v, l, multi_ggx);
                    let lp = scene.env.pdf(ld);
                    let (lit, card) = scene.env.box_radiance(ld);
                    let value = ((diff + spec) * lit + spec * card) * term_w;
                    if lp > 0.0 && value.max_comp() > 1e-6 {
                        match scene.shadow(shadow_start, ld, f32::MAX, media) {
                            Some(Shadow::Clear(pass)) => {
                                let weight = power_heuristic(lp, bp) / lp;
                                out += limit(through * value * pass * weight);
                            }
                            // Straight through glass only the diffuse share is taken; the
                            // bounced ray, which bends, finds the specular one.
                            Some(Shadow::Glass(pass, solid)) if !(caustics && solid) => {
                                out += limit(through * (diff * lit * term_w) * pass * (1.0 / lp));
                            }
                            Some(Shadow::Glass(..)) | None => {}
                        }
                    }
                }
            }
        }

        // Direct light from the environment map.
        if let Some(map) = scene.env.map.as_ref().filter(|map| map.has_light()) {
            let (x, y) = s.next2();
            if let Some((ld, lp)) = map.sample(x, y) {
                if let Some((l, term_w, shadow_start)) = facing(ld) {
                    let (diff, spec, bp) = eval_with_opts(&m, spec_p, v, l, multi_ggx);
                    let value = (diff + spec) * map.radiance(ld) * term_w;
                    if value.max_comp() > 1e-6 {
                        match scene.shadow(shadow_start, ld, f32::MAX, media) {
                            Some(Shadow::Clear(pass)) => {
                                let weight = power_heuristic(lp, bp) / lp;
                                out += limit(through * value * pass * weight);
                            }
                            Some(Shadow::Glass(pass, solid)) if !(caustics && solid) => {
                                let value = diff * map.radiance(ld) * term_w;
                                out += limit(through * value * pass * (1.0 / lp));
                            }
                            Some(Shadow::Glass(..)) | None => {}
                        }
                    }
                }
            }
        }

        // Direct light from the local lights.
        for light in &scene.lights {
            let u = if light.needs_random() {
                s.next2()
            } else {
                (0.0, 0.0)
            };
            let Some(sample) = light.sample(start, u) else {
                continue;
            };
            let Some((l, term_w, shadow_start)) = facing(sample.dir) else {
                continue;
            };
            let (diff, spec, bp) = eval_with_opts(&m, spec_p, v, l, multi_ggx);
            let value = (diff + spec) * sample.value * term_w;
            if value.max_comp() <= 1e-6 {
                continue;
            }
            match scene.shadow(shadow_start, sample.dir, sample.distance, media) {
                Some(Shadow::Clear(pass)) => {
                    let w = sample.pdf.map_or(1.0, |lp| power_heuristic(lp, bp));
                    out += limit(through * value * pass * w);
                }
                Some(Shadow::Glass(pass, solid))
                    if !(caustics && solid && sample.pdf.is_some()) =>
                {
                    // A light that bounced rays can hit leaves its specular share to them.
                    let value = if sample.pdf.is_some() {
                        diff * sample.value * term_w
                    } else {
                        value
                    };
                    out += limit(through * value * pass);
                }
                Some(Shadow::Glass(..)) | None => {}
            }
        }

        let pick = s.next1();
        let (x, y) = s.next2();
        if m.sss > 0.0 && pick < m.sss.clamp(0.0, 1.0) * (1.0 - spec_p) {
            let (exit_p, exit_n, atten) =
                random_walk_sss(scene, hit.p, hit.ng, m.base, m.sss_radius, s);
            let (etx, ety) = basis(exit_n);
            let r = x.sqrt();
            let phi = 2.0 * PI * y;
            let lz = (1.0 - x).max(0.0).sqrt();
            d = (etx * (r * libm::cosf(phi)) + ety * (r * libm::sinf(phi)) + exit_n * lz).norm();
            through *= atten;
            glossy = V3::ZERO;
            o = exit_p;
            last_pdf = (lz / PI).max(1e-4);
            if bounce >= 2 {
                let q = (through.max_comp() / squeeze).min(0.95);
                if s.next1() >= q {
                    break;
                }
                through *= 1.0 / q;
            }
        } else {
            let l = sample_dir(&m, spec_p, v, pick, x, y);
            let (diff, spec, pdf) = eval_with_opts(&m, spec_p, v, l, multi_ggx);
            if pdf <= 1e-8 {
                break;
            }
            glossy = through * (spec / pdf);
            through *= (diff + spec) / pdf;
            d = (tx * l.x + ty * l.y + n * l.z).norm();
            if d.dot(hit.ng) <= 0.0 {
                break;
            }
            o = start;
            last_pdf = pdf;
            if bounce >= 2 {
                let q = (through.max_comp() / squeeze).min(0.95);
                if s.next1() >= q {
                    break;
                }
                through *= 1.0 / q;
                glossy *= 1.0 / q;
            }
        }
        specular = false;
        lit_vertex = true;
        behind_glass = false;
        behind_solid = false;
        bounce += 1;
    }
    out
}

/// Linear radiance per pixel. Each pixel depends only on its own samples, so the thread count and
/// scheduling order cannot change the result.
pub fn render(scene: &Scene, cam: &Camera, set: &Settings) -> (Vec<V3>, f64) {
    let pixels = render_sums(scene, cam, set);
    let total: u64 = pixels.iter().map(|p| u64::from(p.1)).sum();
    let mean = total as f64 / pixels.len() as f64;
    let image = pixels
        .into_iter()
        .map(|(sum, used)| sum / used as f32)
        .collect();
    (image, mean)
}

/// [`render`] before the division: every pixel's summed radiance and how many samples it is.
pub(crate) fn render_sums(scene: &Scene, cam: &Camera, set: &Settings) -> Vec<(V3, u32)> {
    let forward = (cam.target - cam.eye).norm();
    let right = forward.cross(cam.up).norm();
    let up = right.cross(forward);
    let half = libm::tanf(cam.fov * PI / 360.0);
    let aspect = set.width as f32 / set.height as f32;
    let mut img = vec![(V3::ZERO, 0u32); set.width * set.height];
    img.par_chunks_mut(set.width)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, px) in row.iter_mut().enumerate() {
                let pixel = (y * set.width + x) as u32;
                let mut sum = V3::ZERO;
                // Sum and sum of squares of a perceptual brightness, for the error estimate.
                let (mut m1, mut m2) = (0.0f32, 0.0f32);
                let mut used = 0;
                for i in 0..set.spp {
                    let mut s = Sampler::new(set.seed, pixel, i);
                    let (jx, jy) = s.next2();
                    // Tent filter.
                    let tent = |u: f32| {
                        if u < 0.5 {
                            (2.0 * u).sqrt() - 1.0
                        } else {
                            1.0 - (2.0 - 2.0 * u).sqrt()
                        }
                    };
                    let sx = (x as f32 + 0.5 + tent(jx) * 0.75) / set.width as f32 * 2.0 - 1.0;
                    let sy = 1.0 - (y as f32 + 0.5 + tent(jy) * 0.75) / set.height as f32 * 2.0;
                    let mut d = (forward + right * (sx * half * aspect) + up * (sy * half)).norm();
                    let mut o = cam.eye;
                    if cam.aperture > 0.0 {
                        let focus = o + d * (cam.focus / d.dot(forward));
                        let (a, b) = s.next2();
                        let r = a.sqrt() * cam.aperture;
                        let phi = 2.0 * PI * b;
                        o += right * (r * libm::cosf(phi)) + up * (r * libm::sinf(phi));
                        d = (focus - o).norm();
                    }
                    let c = trace(
                        scene,
                        o,
                        d,
                        &mut s,
                        set.depth,
                        set.multi_ggx,
                        set.shadow_terminator,
                        set.caustics,
                    );
                    sum += c;
                    let l = c.lum().min(4.0);
                    let l = (l / (1.0 + l)).sqrt();
                    m1 += l;
                    m2 += l * l;
                    used = i + 1;
                    if used >= 96 && used % 32 == 0 {
                        let n = used as f32;
                        let var = (m2 / n - (m1 / n) * (m1 / n)).max(0.0);
                        if (var / n).sqrt() < set.noise {
                            break;
                        }
                    }
                }
                *px = (sum, used);
            }
        });
    img
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Material;

    fn view(theta: f32, phi: f32) -> V3 {
        v3(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        )
    }

    /// Midpoint rule over the upper hemisphere in (theta, phi).
    fn integrate<const N: usize>(f: impl Fn(V3) -> [f64; N]) -> [f64; N] {
        let (nt, np) = (1500, 1500);
        let (dt, dp) = (0.5 * PI / nt as f32, 2.0 * PI / np as f32);
        let mut sum = [0.0; N];
        for i in 0..nt {
            let theta = (i as f32 + 0.5) * dt;
            for j in 0..np {
                let d = view(theta, (j as f32 + 0.5) * dp);
                let weight = f64::from(theta.sin() * dt * dp);
                for (s, value) in sum.iter_mut().zip(f(d)) {
                    *s += value * weight;
                }
            }
        }
        sum
    }

    fn moments(h: V3) -> [f64; 7] {
        [1.0, h.x, h.y, h.z, h.x * h.x, h.y * h.y, h.x * h.z].map(f64::from)
    }

    #[test]
    fn visible_normals_follow_their_density() {
        for a in [0.09f32, 0.25, 0.64, 1.0] {
            for theta in [0.0f32, 0.5, 1.2, 1.5] {
                let v = view(theta, 0.7);
                let a2 = a * a;
                // D_v(h) = G1(v) (v.h) D(h) / v.z
                let expected = integrate(|h| {
                    let density = g1(v.z, a2) * v.dot(h).max(0.0) * d_ggx(h.z, a2) / v.z;
                    moments(h).map(|m| m * f64::from(density))
                });
                assert!((expected[0] - 1.0).abs() < 2e-3, "{a} {theta} {expected:?}");
                let n = 512;
                let mut sampled = [0.0; 7];
                for i in 0..n {
                    for j in 0..n {
                        let u = |k: i32| (k as f32 + 0.5) / n as f32;
                        let h = visible_normal(v, a, u(i), u(j));
                        for (s, m) in sampled.iter_mut().zip(moments(h)) {
                            *s += m / f64::from(n * n);
                        }
                    }
                }
                for (s, e) in sampled.iter().zip(expected) {
                    assert!(
                        (s - e).abs() < 3e-3,
                        "a {a} theta {theta}: {sampled:?} {expected:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn sampled_estimator_matches_quadrature() {
        for (roughness, f0, theta) in [
            (0.3, 0.04, 0.2),
            (0.45, 0.5, 1.0),
            (0.7, 0.04, 1.4),
            (1.0, 0.9, 0.7),
        ] {
            let m = Material {
                base: v3(0.8, 0.5, 0.2),
                roughness,
                f0,
                glow: 0.0,
                grain: 0.0,
                sheen: 0.0,
                sss: 0.0,
                sss_radius: 0.0,
                ..Material::default()
            };
            let v = view(theta, 2.1);
            let spec_p = 0.4;
            let [expected] = integrate(|l| {
                let (diff, spec, _) = eval(&m, spec_p, v, l);
                [f64::from(diff.x + spec.x)]
            });
            let n = 1 << 18;
            let mut sum = 0.0f64;
            for i in 0..n {
                let mut s = Sampler::new(1, 0, i);
                let pick = s.next1();
                let (x, y) = s.next2();
                let l = sample_dir(&m, spec_p, v, pick, x, y);
                let (diff, spec, pdf) = eval(&m, spec_p, v, l);
                if pdf > 0.0 {
                    sum += f64::from((diff.x + spec.x) / pdf);
                }
            }
            let got = sum / f64::from(n);
            assert!(
                (got - expected).abs() < 3e-3 * expected,
                "roughness {roughness} theta {theta}: {got} against {expected}"
            );
        }
    }

    #[test]
    fn multi_ggx_restores_lost_energy_at_high_roughness() {
        let m = Material {
            base: v3(0.0, 0.0, 0.0),
            roughness: 0.9,
            f0: 1.0,
            glow: 0.0,
            grain: 0.0,
            sheen: 0.0,
            sss: 0.0,
            sss_radius: 0.0,
            ..Material::default()
        };
        let v = view(0.6, 0.3);
        let [single] = integrate(|l| [f64::from(eval_with_opts(&m, 0.8, v, l, false).1.x)]);
        let [multi] = integrate(|l| [f64::from(eval_with_opts(&m, 0.8, v, l, true).1.x)]);
        assert!(
            multi > single,
            "multi={multi} should exceed single={single}"
        );
        assert!(
            multi > 0.80 && multi <= 1.25,
            "multi albedo out of range: {multi}"
        );
    }

    #[test]
    fn sheen_boosts_grazing_reflectance() {
        let base_mat = Material {
            base: v3(0.45, 0.12, 0.18),
            roughness: 0.65,
            f0: 0.04,
            glow: 0.0,
            grain: 0.0,
            sheen: 0.0,
            sss: 0.0,
            sss_radius: 0.0,
            ..Material::default()
        };
        let sheen_mat = Material {
            sheen: 1.0,
            ..base_mat
        };
        // Retroreflective grazing configuration (l near v): microfiber normals lie near the
        // tangent plane (h ≈ v), so Charlie sheen peaks strongly at silhouettes like velvet.
        let v = view(1.32, 0.0);
        let l = view(1.32, 0.08);
        let d0 = eval_with_opts(&base_mat, 0.2, v, l, false).0;
        let d1 = eval_with_opts(&sheen_mat, 0.2, v, l, false).0;
        assert!(
            d1.lum() > d0.lum() * 1.15,
            "grazing sheen should boost reflectance: base={d0:?} sheen={d1:?}"
        );
        // Straight-on (v = l = n) microfiber sheen vanishes cleanly without darkening base color.
        let vn = view(0.0, 0.0);
        let dn0 = eval_with_opts(&base_mat, 0.2, vn, vn, false).0;
        let dn1 = eval_with_opts(&sheen_mat, 0.2, vn, vn, false).0;
        assert!(
            (dn1.lum() - dn0.lum()).abs() < 1e-5,
            "normal-incidence sheen should vanish: base={dn0:?} sheen={dn1:?}"
        );
    }

    #[test]
    fn random_walk_sss_is_finite_and_energy_bounded() {
        let scene = crate::art::hearts().scene;
        let mut s = Sampler::new(7, 42, 3);
        for i in 0..32 {
            let p = v3(0.0, 0.0, 0.25);
            let n = v3(0.0, 0.0, 1.0);
            let (ep, en, att) = random_walk_sss(&scene, p, n, v3(0.95, 0.45, 0.40), 0.08, &mut s);
            assert!(
                ep.x.is_finite() && ep.y.is_finite() && ep.z.is_finite(),
                "iter {i}: non-finite pos {ep:?}"
            );
            assert!(
                en.len() > 0.5 && en.x.is_finite(),
                "iter {i}: invalid normal {en:?}"
            );
            assert!(
                att.max_comp() <= 1.0001 && att.x >= 0.0 && att.y >= 0.0 && att.z >= 0.0,
                "iter {i}: bad attenuation {att:?}"
            );
        }
    }
}
