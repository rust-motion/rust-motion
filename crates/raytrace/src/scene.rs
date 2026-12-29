//! Instanced triangle meshes over a ground plane, lit by softboxes, local lights and a sky that
//! is a gradient or an environment map.

use crate::bvh::{Aabb, Bvh};
use crate::dielectric::{self, Media};
use crate::envmap::EnvMap;
use crate::lights::Light;
#[cfg(feature = "gpu")]
use crate::material_graph::LoweredMaterial;
use crate::material_graph::{MaterialGraph, TextureImage};
use crate::math::{v3, Affine, V3};
use crate::rng::hash2;
use std::sync::Arc;

/// A flat surface description. Construct one from [`Material::default`] and override fields.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Material {
    pub base: V3,
    pub roughness: f32,
    /// Normal-incidence reflectance of the dielectric surface.
    pub f0: f32,
    /// Light that leaks through thin, curved parts: a cheap stand-in for subsurface scattering.
    pub glow: f32,
    /// Paper-fibre albedo variation.
    pub grain: f32,
    /// Retroreflective microfiber cloth/velvet sheen weight in `[0, 1]` (inspired by Cycles'
    /// `closure/bsdf_sheen.h`).
    pub sheen: f32,
    /// Random-walk subsurface scattering blend weight in `[0, 1]` (skin, wax, jelly).
    pub sss: f32,
    /// Mean free path / scattering radius for random-walk subsurface scattering (world units).
    pub sss_radius: f32,
    /// Metal weight in `[0, 1]`: a metal reflects `base` as its specular colour and has no
    /// diffuse part.
    pub metallic: f32,
    /// Fraction of the surface that behaves as glass, in `[0, 1]`. `base` tints the light that
    /// passes through.
    pub transmission: f32,
    /// Index of refraction used by the glass part.
    pub ior: f32,
    /// How much the index of a glass solid differs between colours, as glTF's
    /// `KHR_materials_dispersion` gives it: 20 over the Abbe number, so that red and blue lie
    /// `(ior - 1) * 0.025 * dispersion` either side of `ior`. Zero bends every colour alike.
    pub dispersion: f32,
    /// Absorption coefficient per metre inside a glass solid (Beer-Lambert); zero is clear.
    pub absorption: V3,
    /// A glass surface with no volume behind it, such as a window pane: light passes straight
    /// through without refracting or being absorbed. Glass without this is the surface of a
    /// closed solid.
    pub thin_walled: bool,
    /// Shows `base` as it is, taking no light from the scene.
    pub unlit: bool,
}

impl Default for Material {
    fn default() -> Self {
        Material {
            base: V3::splat(0.5),
            roughness: 0.5,
            f0: 0.04,
            glow: 0.0,
            grain: 0.0,
            sheen: 0.0,
            sss: 0.0,
            sss_radius: 0.0,
            metallic: 0.0,
            transmission: 0.0,
            ior: 1.5,
            dispersion: 0.0,
            absorption: V3::ZERO,
            thin_walled: false,
            unlit: false,
        }
    }
}

/// A shadow ray that was not blocked.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Shadow {
    /// Nothing in the way but blended surfaces, which leave this fraction. A bounced ray meets
    /// them by the same share, so it finds the light just as often.
    Clear(V3),
    /// Glass among what is in the way, which lets this fraction through. The flag says that
    /// some of it is solid, which would have bent the light.
    Glass(V3, bool),
}

/// How a ray meets blended surfaces.
#[derive(Clone, Copy, PartialEq)]
enum Meet {
    /// By a random share of the rays equal to their alpha, as a path does.
    ByChance,
    /// Every time, to be weighed by the alpha, as a shadow ray does.
    Always,
}

/// A uniform number in `[0, 1)` for one ray meeting one triangle, so that whether it meets a
/// blended surface depends neither on the order a tree finds it in nor on threads.
fn ray_random(o: V3, d: V3, instance: usize, tri: u32) -> f32 {
    let h = [o.x, o.y, o.z, d.x, d.y, d.z]
        .into_iter()
        .fold(hash2(instance as u32, tri), |h, x| hash2(h, x.to_bits()));
    (h >> 8) as f32 / 16_777_216.0
}

/// Surfaces a shadow ray may cross before it counts as blocked.
const MAX_SHADOW_INTERFACES: usize = 16;

/// Trilinear value noise in [0, 1].
fn noise(p: V3) -> f32 {
    let (fx, fy, fz) = (p.x.floor(), p.y.floor(), p.z.floor());
    let (tx, ty, tz) = (p.x - fx, p.y - fy, p.z - fz);
    let at = |i: i32, j: i32, k: i32| {
        // Grazing floor hits can land at huge world coordinates; wrapping addition is the
        // same in release and debug builds and never panics.
        let x = (fx as i32).wrapping_add(i) as u32;
        let y = (fy as i32).wrapping_add(j) as u32;
        let z = (fz as i32).wrapping_add(k) as u32;
        let h = hash2(x, hash2(y, z));
        (h >> 8) as f32 / 16_777_216.0
    };
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x = |j, k| mix(at(0, j, k), at(1, j, k), tx);
    mix(mix(x(0, 0), x(1, 0), ty), mix(x(0, 1), x(1, 1), ty), tz)
}

/// Metal lets no light through: only the dielectric share of a surface can transmit.
fn opaque_where_metal(mut material: Material) -> Material {
    material.transmission *= 1.0 - material.metallic.clamp(0.0, 1.0);
    material
}

fn grained(mut m: Material, p: V3) -> Material {
    if m.grain > 0.0 {
        let n = noise(p * 95.0) * 0.6 + noise(p * 260.0) * 0.4;
        if n.is_finite() {
            m.base *= 1.0 + m.grain * (n - 0.5);
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::v3;

    #[test]
    fn grained_noise_handles_extreme_world_coordinates() {
        let m = Material {
            base: v3(0.5, 0.5, 0.5),
            roughness: 0.5,
            f0: 0.04,
            glow: 0.0,
            grain: 0.3,
            sheen: 0.0,
            sss: 0.0,
            sss_radius: 0.0,
            ..Material::default()
        };
        for p in [
            v3(0.0, 0.0, 0.0),
            v3(1.0e20, -1.0e20, 0.0),
            v3(f32::MAX, f32::MIN, 0.0),
        ] {
            let out = grained(m, p);
            assert!(
                out.base.x.is_finite() && out.base.y.is_finite() && out.base.z.is_finite(),
                "{p:?} -> {:?}",
                out.base
            );
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct MeshData {
    pub pos: Vec<V3>,
    pub nrm: Vec<V3>,
    /// Optional per-vertex UV coordinates (`TEXCOORD_0`). Empty for legacy procedural meshes.
    pub uv: Vec<[f32; 2]>,
    /// Optional secondary UV coordinates (`TEXCOORD_1`). Empty for legacy procedural meshes.
    pub uv1: Vec<[f32; 2]>,
    /// Optional per-vertex tangent vector `(tx, ty, tz, handedness)`.
    pub tangent: Vec<[f32; 4]>,
    /// Optional linear per-vertex colour and alpha (`COLOR_0`), which multiply the material's.
    /// Empty means white.
    pub color: Vec<[f32; 4]>,
    /// Vertex indices and a material slot per triangle.
    pub tris: Vec<([u32; 3], u16)>,
}

impl MeshData {
    pub fn push(&mut self, p: V3, n: V3) -> u32 {
        self.pos.push(p);
        self.nrm.push(n);
        self.pos.len() as u32 - 1
    }
    pub fn push_uv(&mut self, p: V3, n: V3, uv: [f32; 2]) -> u32 {
        let id = self.push(p, n);
        if self.uv.len() < id as usize {
            self.uv.resize(id as usize, [0.0, 0.0]);
        }
        self.uv.push(uv);
        id
    }
    pub fn tri(&mut self, a: u32, b: u32, c: u32, mat: u16) {
        self.tris.push(([a, b, c], mat));
    }
    /// The texture coordinates of set 0 or 1. A mesh without a second set reads the first.
    pub(crate) fn uv_set(&self, set: u32) -> Option<&[[f32; 2]]> {
        let whole = |uv: &Vec<[f32; 2]>| uv.len() == self.pos.len();
        if set == 1 && whole(&self.uv1) {
            Some(&self.uv1)
        } else {
            whole(&self.uv).then_some(&self.uv)
        }
    }

    /// Computes deterministic per-vertex orthogonalized tangents from positions, normals and UVs.
    /// Does nothing when UV coordinates are absent.
    ///
    /// The tangent points along increasing u, and `cross(normal, tangent) * w` points up in the
    /// image (toward decreasing v), as glTF's `TANGENT` does.
    pub fn compute_tangents(&mut self) {
        self.compute_tangents_on(0);
    }

    /// [`Self::compute_tangents`] from the texture coordinates of set 0 or 1.
    pub(crate) fn compute_tangents_on(&mut self, set: u32) {
        let n = self.pos.len();
        let Some(uv) = self.uv_set(set).filter(|_| n != 0 && self.nrm.len() == n) else {
            return;
        };
        let mut tan1 = vec![V3::ZERO; n];
        let mut tan2 = vec![V3::ZERO; n];
        for &(tri, _) in &self.tris {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= n || i1 >= n || i2 >= n {
                continue;
            }
            let e1 = self.pos[i1] - self.pos[i0];
            let e2 = self.pos[i2] - self.pos[i0];
            let du1 = uv[i1][0] - uv[i0][0];
            let dv1 = uv[i1][1] - uv[i0][1];
            let du2 = uv[i2][0] - uv[i0][0];
            let dv2 = uv[i2][1] - uv[i0][1];
            let det = du1 * dv2 - du2 * dv1;
            if det.abs() < 1e-8 {
                continue;
            }
            let inv = 1.0 / det;
            let sdir = (e1 * dv2 - e2 * dv1) * inv;
            let tdir = (e2 * du1 - e1 * du2) * inv;
            tan1[i0] += sdir;
            tan1[i1] += sdir;
            tan1[i2] += sdir;
            tan2[i0] += tdir;
            tan2[i1] += tdir;
            tan2[i2] += tdir;
        }
        self.tangent.clear();
        self.tangent.reserve(n);
        for i in 0..n {
            let nrm = self.nrm[i].norm();
            let t = tan1[i];
            let ortho = t - nrm * nrm.dot(t);
            if ortho.len() > 1e-6 {
                let u = ortho.norm();
                let w = if nrm.cross(t).dot(tan2[i]) < 0.0 {
                    1.0
                } else {
                    -1.0
                };
                self.tangent.push([u.x, u.y, u.z, w]);
            } else {
                let (b0, _) = crate::math::basis(nrm);
                self.tangent.push([b0.x, b0.y, b0.z, 1.0]);
            }
        }
    }
}

pub(crate) struct Tri {
    pub v0: V3,
    pub e1: V3,
    pub e2: V3,
    pub source: u32,
}

pub struct Mesh {
    pub(crate) data: MeshData,
    pub(crate) tris: Vec<Tri>,
    pub(crate) bvh: Bvh,
    bounds: Aabb,
}

impl Mesh {
    pub fn new(data: MeshData) -> Mesh {
        let boxes: Vec<Aabb> = data
            .tris
            .iter()
            .map(|(t, _)| {
                let mut b = Aabb::EMPTY;
                for &i in t {
                    b.grow(data.pos[i as usize]);
                }
                b
            })
            .collect();
        let bvh = Bvh::build(&boxes, 4);
        let mut bounds = Aabb::EMPTY;
        for b in &boxes {
            bounds.merge(b);
        }
        let tris = bvh
            .order
            .iter()
            .map(|&s| {
                let t = data.tris[s as usize].0;
                let v0 = data.pos[t[0] as usize];
                Tri {
                    v0,
                    e1: data.pos[t[1] as usize] - v0,
                    e2: data.pos[t[2] as usize] - v0,
                    source: s,
                }
            })
            .collect();
        Mesh {
            data,
            tris,
            bvh,
            bounds,
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Returns (t, triangle, u, v) of the nearest hit, or the first one when `any` is set.
    /// Hits for which `accept(source triangle, u, v)` is false are passed through.
    fn hit(
        &self,
        o: V3,
        d: V3,
        t_max: f32,
        any: bool,
        accept: impl Fn(u32, f32, f32) -> bool,
    ) -> Option<(f32, usize, f32, f32)> {
        let mut best = None;
        self.bvh.walk(o, d, t_max, |first, count, mut t_max| {
            for (i, tri) in (first..).zip(&self.tris[first..first + count]) {
                // Ray-triangle test of Möller and Trumbore ("Fast, Minimum Storage Ray-Triangle
                // Intersection", 1997), with a small tolerance on the edges.
                let p = d.cross(tri.e2);
                let det = tri.e1.dot(p);
                if det == 0.0 {
                    continue;
                }
                let inv = 1.0 / det;
                let s = o - tri.v0;
                let u = s.dot(p) * inv;
                if !(-1e-6..=1.000_001).contains(&u) {
                    continue;
                }
                let q = s.cross(tri.e1);
                let v = d.dot(q) * inv;
                if v < -1e-6 || u + v > 1.000_001 {
                    continue;
                }
                let t = tri.e2.dot(q) * inv;
                if t > 0.0 && t < t_max && accept(tri.source, u, v) {
                    t_max = t;
                    best = Some((t, i, u, v));
                    if any {
                        return -1.0;
                    }
                }
            }
            t_max
        });
        best
    }
}

pub(crate) struct Instance {
    pub mesh: usize,
    pub name: String,
    pub to_world: Affine,
    pub to_object: Affine,
    pub materials: Vec<Material>,
    /// Optional per-material-slot index into [`Scene::material_graphs`]. Empty for legacy
    /// procedural scenes so M1 golden digests and overhead stay unchanged.
    pub material_graphs: Vec<Option<usize>>,
    /// Whether any slot is an alpha cutout, so that intersection has to test the texture.
    pub has_cutout: bool,
    /// The glass solid that this instance is a part of: the index of its first instance.
    pub solid: u32,
}

/// A rectangular softbox infinitely far away, with a soft edge.
pub struct Softbox {
    pub dir: V3,
    pub u: V3,
    pub v: V3,
    /// Half extents on the tangent plane at distance one.
    pub hu: f32,
    pub hv: f32,
    pub radiance: V3,
    /// Shows up in reflections but lights no diffuse surface (a studio "highlight card").
    pub reflect_only: bool,
}

impl Softbox {
    pub fn new(dir: V3, hu: f32, hv: f32, roll: f32, radiance: V3) -> Softbox {
        let dir = dir.norm();
        let up = if dir.z.abs() < 0.99 {
            v3(0.0, 0.0, 1.0)
        } else {
            v3(0.0, 1.0, 0.0)
        };
        let u = up.cross(dir).norm();
        let v = dir.cross(u);
        let (s, c) = (libm::sinf(roll), libm::cosf(roll));
        Softbox {
            dir,
            u: u * c + v * s,
            v: v * c - u * s,
            hu,
            hv,
            radiance,
            reflect_only: false,
        }
    }

    pub fn reflection_only(self) -> Softbox {
        Softbox {
            reflect_only: true,
            ..self
        }
    }

    fn radiance_at(&self, w: V3) -> V3 {
        let c = w.dot(self.dir);
        if c <= 0.0 {
            return V3::ZERO;
        }
        let a = w.dot(self.u) / (c * self.hu);
        let b = w.dot(self.v) / (c * self.hv);
        if a.abs() >= 1.0 || b.abs() >= 1.0 {
            return V3::ZERO;
        }
        // Superellipse with a soft rim: rounded catch-lights instead of hard rectangles.
        let (a2, b2) = (a * a, b * b);
        let t = ((1.0 - a2 * a2 - b2 * b2) * 1.8).clamp(0.0, 1.0);
        self.radiance * (t * t * (3.0 - 2.0 * t))
    }

    fn pdf(&self, w: V3) -> f32 {
        let c = w.dot(self.dir);
        if c <= 0.0 {
            return 0.0;
        }
        let a = w.dot(self.u) / (c * self.hu);
        let b = w.dot(self.v) / (c * self.hv);
        if a.abs() >= 1.0 || b.abs() >= 1.0 {
            return 0.0;
        }
        1.0 / (4.0 * self.hu * self.hv * c * c * c)
    }

    fn sample(&self, x: f32, y: f32) -> V3 {
        (self.dir + self.u * ((x * 2.0 - 1.0) * self.hu) + self.v * ((y * 2.0 - 1.0) * self.hv))
            .norm()
    }
}

pub struct Environment {
    /// Sky colour toward +Z and toward the horizon.
    pub zenith: V3,
    pub horizon: V3,
    pub boxes: Vec<Softbox>,
    pub(crate) weights: Vec<f32>,
    /// An environment map that replaces the gradient sky.
    pub map: Option<Arc<EnvMap>>,
    /// The colour behind the scene: what a camera ray sees when it hits nothing. It lights
    /// nothing and no surface reflects it. `None` shows the sky.
    pub backdrop: Option<V3>,
}

impl Environment {
    pub fn new(zenith: V3, horizon: V3, boxes: Vec<Softbox>) -> Environment {
        let power: Vec<f32> = boxes
            .iter()
            .map(|b| b.radiance.lum() * b.hu * b.hv / (1.0 + b.hu * b.hv))
            .collect();
        let total: f32 = power.iter().sum();
        Environment {
            zenith,
            horizon,
            weights: power.iter().map(|p| p / total).collect(),
            boxes,
            map: None,
            backdrop: None,
        }
    }

    /// Shows a flat colour behind the scene without changing how it is lit.
    pub fn with_backdrop(self, colour: V3) -> Environment {
        Environment {
            backdrop: Some(colour),
            ..self
        }
    }

    /// Replaces the gradient sky with an environment map.
    pub fn with_map(self, map: impl Into<Arc<EnvMap>>) -> Environment {
        Environment {
            map: Some(map.into()),
            ..self
        }
    }

    fn sky(&self, w: V3) -> V3 {
        let t = w.z.clamp(0.0, 1.0);
        self.horizon.lerp(self.zenith, t)
    }

    /// The sky alone: the environment map when there is one, else the gradient.
    pub fn sky_radiance(&self, w: V3) -> V3 {
        match &self.map {
            Some(map) => map.radiance(w),
            None => self.sky(w),
        }
    }

    /// The softboxes, which are also sampled directly, split into (lighting, reflection only).
    pub fn box_radiance(&self, w: V3) -> (V3, V3) {
        let (mut all, mut reflect) = (V3::ZERO, V3::ZERO);
        for b in &self.boxes {
            if b.reflect_only {
                reflect += b.radiance_at(w);
            } else {
                all += b.radiance_at(w);
            }
        }
        (all, reflect)
    }

    pub fn pdf(&self, w: V3) -> f32 {
        self.boxes
            .iter()
            .zip(&self.weights)
            .map(|(b, p)| p * b.pdf(w))
            .sum()
    }

    pub fn sample(&self, pick: f32, x: f32, y: f32) -> V3 {
        let mut acc = 0.0;
        for (b, p) in self.boxes.iter().zip(&self.weights) {
            acc += p;
            if pick < acc {
                return b.sample(x, y);
            }
        }
        self.boxes[self.boxes.len() - 1].sample(x, y)
    }
}

pub struct Ground {
    pub z: f32,
    pub material: Material,
    /// Optional second colour blended across the plane along `gradient`.
    pub other: V3,
    pub gradient: V3,
}

impl Ground {
    /// No ground plane: rays that miss the instances reach the sky.
    pub fn none() -> Ground {
        Ground {
            // No ray reaches a plane this far down.
            z: f32::NEG_INFINITY,
            material: Material::default(),
            other: V3::ZERO,
            gradient: V3::ZERO,
        }
    }
}

pub struct Hit {
    pub t: f32,
    pub p: V3,
    /// Geometric and shading normals, both facing the ray.
    pub ng: V3,
    pub ns: V3,
    pub uv: [f32; 2],
    pub tangent: [f32; 4],
    /// Whether the ray arrived on the side the triangle faces (from outside a closed solid).
    pub front_face: bool,
    pub material_slot: u16,
    /// The solid that was hit: the index of its first instance, in the order instances were
    /// added, and `u32::MAX` for the ground. Instances that are parts of one glass solid, as
    /// the primitives of one glTF mesh are, share it.
    pub solid: u32,
    /// Direct surface emission from a [`MaterialGraph`] (zero for legacy flat materials).
    pub emission: V3,
    pub material: Material,
}

pub struct Scene {
    pub(crate) meshes: Vec<Mesh>,
    pub(crate) instances: Vec<Instance>,
    pub(crate) tlas: Bvh,
    pub(crate) material_graphs: Vec<MaterialGraph>,
    pub(crate) textures: Vec<Arc<TextureImage>>,
    pub ground: Ground,
    pub env: Environment,
    /// Local lights, sampled from every surface point.
    pub lights: Vec<Light>,
    /// Whether any instance has a glass part.
    transmissive: bool,
    /// Whether any instance has a blended surface.
    blends: bool,
}

pub struct SceneBuilder {
    pub meshes: Vec<Mesh>,
    instances: Vec<Instance>,
    material_graphs: Vec<MaterialGraph>,
    textures: Vec<Arc<TextureImage>>,
    lights: Vec<Light>,
}

impl Default for SceneBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneBuilder {
    pub fn new() -> SceneBuilder {
        SceneBuilder {
            meshes: Vec::new(),
            instances: Vec::new(),
            material_graphs: Vec::new(),
            textures: Vec::new(),
            lights: Vec::new(),
        }
    }
    /// Adds a local light.
    pub fn light(&mut self, light: Light) {
        self.lights.push(light);
    }
    pub fn mesh(&mut self, data: MeshData) -> usize {
        self.meshes.push(Mesh::new(data));
        self.meshes.len() - 1
    }
    /// Registers a texture shared by [`MaterialGraph`]s in this scene.
    pub fn add_texture(&mut self, texture: TextureImage) -> usize {
        self.add_shared_texture(Arc::new(texture))
    }
    /// Registers an [`Arc`]-shared texture without copying texel buffers.
    pub fn add_shared_texture(&mut self, texture: Arc<TextureImage>) -> usize {
        self.textures.push(texture);
        self.textures.len() - 1
    }
    /// Registers a [`MaterialGraph`] evaluated at ray intersection time on the CPU path tracer.
    pub fn add_material_graph(&mut self, graph: MaterialGraph) -> usize {
        self.material_graphs.push(graph);
        self.material_graphs.len() - 1
    }
    pub fn instance(&mut self, mesh: usize, to_world: Affine, materials: Vec<Material>) {
        let name = format!("instance_{}", self.instances.len());
        self.instance_named(name, mesh, to_world, materials);
    }
    pub fn instance_named(
        &mut self,
        name: impl Into<String>,
        mesh: usize,
        to_world: Affine,
        materials: Vec<Material>,
    ) {
        self.instance_with_graphs(name, mesh, to_world, materials, Vec::new());
    }
    /// Adds a named instance with optional per-slot [`MaterialGraph`] indices.
    pub fn instance_with_graphs(
        &mut self,
        name: impl Into<String>,
        mesh: usize,
        to_world: Affine,
        materials: Vec<Material>,
        material_graphs: Vec<Option<usize>>,
    ) {
        self.instances.push(Instance {
            mesh,
            name: name.into(),
            to_world,
            to_object: to_world.inverse(),
            materials,
            material_graphs,
            has_cutout: false,
            solid: self.instances.len() as u32,
        });
    }
    /// The index that the next instance will have.
    pub(crate) fn next_instance(&self) -> usize {
        self.instances.len()
    }
    /// Makes the instances from `first` on parts of one solid, as the primitives of one glTF
    /// mesh are: a ray may enter through one and leave through another.
    pub(crate) fn join_solid(&mut self, first: usize) {
        for instance in self.instances.iter_mut().skip(first) {
            instance.solid = first as u32;
        }
    }
    pub fn finish(mut self, ground: Ground, env: Environment) -> Scene {
        let graphs = &self.material_graphs;
        for inst in &mut self.instances {
            inst.has_cutout = inst
                .material_graphs
                .iter()
                .flatten()
                .any(|&g| graphs.get(g).is_some_and(|g| g.cutout.is_some()));
        }
        let transmissive = self.instances.iter().any(|inst| {
            inst.materials.iter().any(|m| m.transmission > 0.0)
                || inst
                    .material_graphs
                    .iter()
                    .flatten()
                    .any(|&g| graphs.get(g).is_some_and(MaterialGraph::transmits))
        });
        let blends = self.instances.iter().any(|inst| {
            inst.material_graphs.iter().flatten().any(|&g| {
                graphs
                    .get(g)
                    .and_then(|g| g.cutout)
                    .is_some_and(|c| c.cutoff.is_none())
            })
        });
        let boxes: Vec<Aabb> = self
            .instances
            .iter()
            .map(|i| {
                let b = self.meshes[i.mesh].bounds;
                let mut w = Aabb::EMPTY;
                for k in 0..8 {
                    w.grow(i.to_world.point(v3(
                        if k & 1 == 0 { b.min.x } else { b.max.x },
                        if k & 2 == 0 { b.min.y } else { b.max.y },
                        if k & 4 == 0 { b.min.z } else { b.max.z },
                    )));
                }
                w
            })
            .collect();
        Scene {
            tlas: Bvh::build(&boxes, 2),
            meshes: self.meshes,
            instances: self.instances,
            material_graphs: self.material_graphs,
            textures: self.textures,
            ground,
            env,
            lights: self.lights,
            transmissive,
            blends,
        }
    }
}

impl Scene {
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    pub fn unique_triangles(&self) -> usize {
        self.meshes.iter().map(Mesh::triangle_count).sum()
    }

    /// Returns `true` if any instance slot in this scene evaluates a [`MaterialGraph`].
    pub fn has_material_graphs(&self) -> bool {
        self.instances
            .iter()
            .any(|inst| inst.material_graphs.iter().any(Option::is_some))
    }

    /// Returns `true` if any active [`MaterialGraph`] in this scene cannot be lowered to a GPU
    /// [`LoweredMaterial`] descriptor for WGSL/MSL (`gpu-bvh` / `metal-rt`).
    pub fn has_unsupported_gpu_materials(&self) -> bool {
        for inst in &self.instances {
            for gid in inst.material_graphs.iter().flatten() {
                let Some(graph) = self.material_graphs.get(*gid) else {
                    return true;
                };
                if graph.lower_principled().is_none() {
                    return true;
                }
            }
        }
        false
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn lowered_material_for(
        &self,
        inst: &Instance,
        slot: usize,
    ) -> Option<LoweredMaterial> {
        let gid = inst.material_graphs.get(slot).copied().flatten()?;
        self.material_graphs.get(gid)?.lower_principled()
    }

    /// Whether any surface in the scene lets light through.
    pub fn has_transmission(&self) -> bool {
        self.transmissive || self.ground.material.transmission > 0.0
    }

    /// Whether any surface in the scene has an alpha cutout or is blended.
    pub fn has_cutouts(&self) -> bool {
        self.instances.iter().any(|i| i.has_cutout)
    }

    /// Whether any surface in the scene is blended.
    pub fn has_blending(&self) -> bool {
        self.blends
    }

    /// What the shaders need to know about coverage: bit 0 for cutouts or blended surfaces,
    /// bit 1 for blended surfaces.
    #[cfg(feature = "gpu")]
    pub(crate) fn coverage_bits(&self) -> u32 {
        u32::from(self.has_cutouts()) | (u32::from(self.blends) << 1)
    }

    /// Whether a light sample at a surface shares its weight with a bounced ray: there is an
    /// environment map with light in it, or an area light.
    pub(crate) fn bounced_rays_find_lights(&self) -> bool {
        self.env.map.as_ref().is_some_and(|map| map.has_light())
            || self.lights.iter().any(Light::hittable)
    }

    /// How much of the surface is there at `(u, v)` of source triangle `tri`: one or zero for
    /// a cutout, and the alpha of a blended surface.
    fn coverage(&self, inst: &Instance, mesh: &Mesh, tri: u32, u: f32, v: f32) -> f32 {
        if !inst.has_cutout {
            return 1.0;
        }
        let (idx, slot) = mesh.data.tris[tri as usize];
        let Some(cutout) = inst
            .material_graphs
            .get(slot as usize)
            .copied()
            .flatten()
            .and_then(|g| self.material_graphs.get(g))
            .and_then(|g| g.cutout)
        else {
            return 1.0;
        };
        let w = 1.0 - u - v;
        let mut alpha = cutout.factor;
        if let Some(texture) = cutout.texture.and_then(|t| self.textures.get(t)) {
            if let Some(uv) = mesh.data.uv_set(cutout.uv_set) {
                let [a, b, c] = idx.map(|i| uv[i as usize]);
                let [s, t] = cutout.transform.apply([
                    a[0] * w + b[0] * u + c[0] * v,
                    a[1] * w + b[1] * u + c[1] * v,
                ]);
                alpha *= texture.sample(s, t)[3];
            }
        }
        if mesh.data.color.len() == mesh.data.pos.len() {
            let [a, b, c] = idx.map(|i| mesh.data.color[i as usize][3]);
            alpha *= a * w + b * u + c * v;
        }
        match cutout.cutoff {
            Some(cutoff) => f32::from(u8::from(alpha >= cutoff)),
            None => alpha.clamp(0.0, 1.0),
        }
    }

    /// Whether the ray `(o, d)` meets the surface at `(u, v)` of a triangle of instance `id`.
    #[allow(clippy::too_many_arguments)]
    fn meets(&self, meet: Meet, (o, d): (V3, V3), id: usize, tri: u32, u: f32, v: f32) -> bool {
        let inst = &self.instances[id];
        let alpha = self.coverage(inst, &self.meshes[inst.mesh], tri, u, v);
        alpha >= 1.0 || (alpha > 0.0 && (meet == Meet::Always || ray_random(o, d, id, tri) < alpha))
    }

    /// Returns the stable name of each instance in order.
    pub fn instance_names(&self) -> Vec<&str> {
        self.instances.iter().map(|i| i.name.as_str()).collect()
    }

    /// Returns the current world transform of instance `index`.
    pub fn instance_transform(&self, index: usize) -> Option<Affine> {
        self.instances.get(index).map(|i| i.to_world)
    }

    /// Updates an instance's world transform and rebuilds the lightweight TLAS (BLAS untouched).
    pub fn set_instance_transform(&mut self, index: usize, to_world: Affine) {
        if let Some(inst) = self.instances.get_mut(index) {
            inst.to_world = to_world;
            inst.to_object = to_world.inverse();
            self.rebuild_tlas();
        }
    }

    /// Updates all instance transforms from a slice of `(index, Affine)` pairs and rebuilds the
    /// TLAS once.
    pub fn set_instance_transforms(&mut self, updates: &[(usize, Affine)]) {
        let mut changed = false;
        for &(index, to_world) in updates {
            if let Some(inst) = self.instances.get_mut(index) {
                inst.to_world = to_world;
                inst.to_object = to_world.inverse();
                changed = true;
            }
        }
        if changed {
            self.rebuild_tlas();
        }
    }

    /// Rebuilds the top-level BVH from current instance transforms (leaves mesh BLAS intact).
    pub fn rebuild_tlas(&mut self) {
        let boxes: Vec<Aabb> = self
            .instances
            .iter()
            .map(|i| {
                let b = self.meshes[i.mesh].bounds;
                let mut w = Aabb::EMPTY;
                for k in 0..8 {
                    w.grow(i.to_world.point(v3(
                        if k & 1 == 0 { b.min.x } else { b.max.x },
                        if k & 2 == 0 { b.min.y } else { b.max.y },
                        if k & 4 == 0 { b.min.z } else { b.max.z },
                    )));
                }
                w
            })
            .collect();
        self.tlas = Bvh::build(&boxes, 2);
    }

    /// The nearest surface on the ray. A blended surface is there for a random share of the
    /// rays equal to its alpha.
    pub fn intersect(&self, o: V3, d: V3) -> Option<Hit> {
        self.nearest(o, d, Meet::ByChance).map(|(hit, _)| hit)
    }

    /// The nearest surface on the ray, and how much of it is there.
    fn nearest(&self, o: V3, d: V3, meet: Meet) -> Option<(Hit, f32)> {
        let mut t_ground = f32::MAX;
        if d.z < 0.0 && o.z > self.ground.z {
            t_ground = (self.ground.z - o.z) / d.z;
        }
        let mut best: Option<(f32, usize, usize, f32, f32)> = None;
        self.tlas.walk(o, d, t_ground, |first, count, mut t_max| {
            for i in first..first + count {
                let id = self.tlas.order[i] as usize;
                let inst = &self.instances[id];
                let (lo, ld) = (inst.to_object.point(o), inst.to_object.vector(d));
                let mesh = &self.meshes[inst.mesh];
                let accept = |tri, u, v| self.meets(meet, (o, d), id, tri, u, v);
                if let Some((t, tri, u, v)) = mesh.hit(lo, ld, t_max, false, accept) {
                    t_max = t;
                    best = Some((t, id, tri, u, v));
                }
            }
            t_max
        });
        if let Some((t, id, tri, u, v)) = best {
            let inst = &self.instances[id];
            let mesh = &self.meshes[inst.mesh];
            let tri = &mesh.tris[tri];
            let (idx, slot) = mesh.data.tris[tri.source as usize];
            let w0 = 1.0 - u - v;
            let (i0, i1, i2) = (idx[0] as usize, idx[1] as usize, idx[2] as usize);
            let n = mesh.data.nrm[i0] * w0 + mesh.data.nrm[i1] * u + mesh.data.nrm[i2] * v;
            let mut ng = inst.to_object.transpose_vector(tri.e1.cross(tri.e2)).norm();
            let mut ns = inst.to_object.transpose_vector(n).norm();
            // A mirrored instance turns its triangles inside out.
            let facing = ng.dot(d) <= 0.0;
            let front_face = facing == (inst.to_world.determinant() >= 0.0);
            if !facing {
                ng = -ng;
            }
            if ns.dot(ng) < 0.0 {
                ns = -ns;
            }
            let uv_on = |set| {
                mesh.data.uv_set(set).map_or([0.0, 0.0], |uv| {
                    [
                        uv[i0][0] * w0 + uv[i1][0] * u + uv[i2][0] * v,
                        uv[i0][1] * w0 + uv[i1][1] * u + uv[i2][1] * v,
                    ]
                })
            };
            let (uv, uv1) = (uv_on(0), uv_on(1));
            let tangent = if mesh.data.tangent.len() == mesh.data.pos.len() {
                let t0 = mesh.data.tangent[i0];
                let t1 = mesh.data.tangent[i1];
                let t2 = mesh.data.tangent[i2];
                let tv = v3(
                    t0[0] * w0 + t1[0] * u + t2[0] * v,
                    t0[1] * w0 + t1[1] * u + t2[1] * v,
                    t0[2] * w0 + t1[2] * u + t2[2] * v,
                );
                let tw = inst.to_world.vector(tv).norm();
                let sign = if inst.to_world.determinant() < 0.0 {
                    -t0[3]
                } else {
                    t0[3]
                };
                [tw.x, tw.y, tw.z, sign]
            } else {
                let (b0, _) = crate::math::basis(ns);
                [b0.x, b0.y, b0.z, 1.0]
            };
            let hit_p = o + d * t;
            let mut material = grained(inst.materials[slot as usize], hit_p);
            let mut emission = V3::ZERO;
            if let Some(Some(gid)) = inst.material_graphs.get(slot as usize) {
                if let Some(graph) = self.material_graphs.get(*gid) {
                    let ndv = ns.dot(-d).clamp(0.0, 1.0);
                    if let Ok(sample) =
                        graph.evaluate_surface_sets([uv, uv1], ns, tangent, ndv, &self.textures)
                    {
                        material.base = sample.base_color;
                        material.roughness = sample.roughness;
                        material.f0 = sample.f0;
                        material.metallic = sample.metallic;
                        material.transmission = sample.transmission;
                        material.ior = sample.ior;
                        material.glow = 0.0;
                        material.sheen = sample.sheen;
                        material.sss = sample.sss;
                        material.sss_radius = sample.sss_radius;
                        emission = sample.emission;
                        let mut perturbed = sample.normal.norm();
                        if perturbed.dot(ng) < 0.0 {
                            perturbed = -perturbed;
                        }
                        ns = perturbed;
                    }
                }
            }
            if mesh.data.color.len() == mesh.data.pos.len() {
                let [a, b, c] = [i0, i1, i2].map(|i| mesh.data.color[i]);
                let tint = |k: usize| a[k] * w0 + b[k] * u + c[k] * v;
                material.base *= v3(tint(0), tint(1), tint(2));
            }
            let covered = self.coverage(inst, mesh, tri.source, u, v);
            let hit = Hit {
                t,
                p: hit_p,
                ng,
                ns,
                uv,
                tangent,
                front_face,
                material_slot: slot,
                solid: inst.solid,
                emission,
                material: opaque_where_metal(material),
            };
            return Some((hit, covered));
        }
        if t_ground < f32::MAX {
            let p = o + d * t_ground;
            let n = v3(0.0, 0.0, 1.0);
            let mut material = self.ground.material;
            // A plane is not a solid that colours could spread in.
            material.dispersion = 0.0;
            let k = (p.dot(self.ground.gradient) + 0.5).clamp(0.0, 1.0);
            material.base = material
                .base
                .lerp(self.ground.other, k * k * (3.0 - 2.0 * k));
            let hit = Hit {
                t: t_ground,
                p,
                ng: n,
                ns: n,
                uv: [p.x, p.y],
                tangent: [1.0, 0.0, 0.0, 1.0],
                front_face: d.z <= 0.0,
                material_slot: 0,
                solid: u32::MAX,
                emission: V3::ZERO,
                material: opaque_where_metal(grained(material, p)),
            };
            return Some((hit, 1.0));
        }
        None
    }

    pub fn occluded(&self, o: V3, d: V3) -> bool {
        self.occluded_within(o, d, f32::MAX)
    }

    /// Whether anything lies on the ray closer than `max_t`.
    pub fn occluded_within(&self, o: V3, d: V3, max_t: f32) -> bool {
        if d.z < 0.0 && o.z > self.ground.z && (self.ground.z - o.z) / d.z < max_t {
            return true;
        }
        let mut blocked = false;
        self.tlas.walk(o, d, max_t, |first, count, t_max| {
            for i in first..first + count {
                let id = self.tlas.order[i] as usize;
                let inst = &self.instances[id];
                let (lo, ld) = (inst.to_object.point(o), inst.to_object.vector(d));
                let mesh = &self.meshes[inst.mesh];
                let accept = |tri, u, v| self.meets(Meet::ByChance, (o, d), id, tri, u, v);
                if mesh.hit(lo, ld, t_max, true, accept).is_some() {
                    blocked = true;
                    return -1.0;
                }
            }
            t_max
        });
        blocked
    }

    /// The fraction of light that reaches `o` along `d` from `max_t` away.
    ///
    /// Blended surfaces take their alpha's share. Glass is treated as letting light straight
    /// through, tinted and dimmed by its reflectance and absorption, which leaves out
    /// refraction and caustics.
    pub fn transmittance(&self, o: V3, d: V3, max_t: f32) -> V3 {
        match self.shadow(o, d, max_t, Media::default()) {
            Some(Shadow::Clear(pass) | Shadow::Glass(pass, _)) => pass,
            None => V3::ZERO,
        }
    }

    /// What a shadow ray finds before `max_t`, starting inside `media`. `None` means it is
    /// blocked.
    pub(crate) fn shadow(&self, o: V3, d: V3, max_t: f32, mut media: Media) -> Option<Shadow> {
        if !self.has_transmission() && !self.blends {
            let clear = !self.occluded_within(o, d, max_t);
            return clear.then_some(Shadow::Clear(V3::splat(1.0)));
        }
        let mut through = V3::splat(1.0);
        // Whether glass was crossed, and whether any of it was solid.
        let (mut glass, mut solid) = (false, false);
        let (mut origin, mut left) = (o, max_t);
        for _ in 0..MAX_SHADOW_INTERFACES {
            let found = self
                .nearest(origin, d, Meet::Always)
                .filter(|(hit, _)| hit.t < left);
            let Some((hit, covered)) = found else {
                // A light inside a solid is reached through it.
                if left < f32::MAX {
                    through *= dielectric::absorb(media.sigma(), left);
                }
                return Some(if glass {
                    Shadow::Glass(through, solid)
                } else {
                    Shadow::Clear(through)
                });
            };
            let m = hit.material;
            through *= dielectric::absorb(media.absorption(&hit), hit.t);
            let step = 1e-4 + hit.t * 2e-6;
            let mut covered = covered;
            // Glass that is partly there is there or not by chance, as it is for a path.
            // Weighing it by its alpha would send a part of one ray through glass and the rest
            // past it, and only one of the two can share its light with a bounced ray.
            if m.transmission > 0.0 && covered < 1.0 {
                if ray_random(origin, d, hit.solid as usize, u32::MAX) >= covered {
                    origin = hit.p - hit.ng * step;
                    left -= hit.t;
                    continue;
                }
                covered = 1.0;
            }
            // What gets past the part of the surface that is there.
            let mut past = V3::ZERO;
            if m.transmission > 0.0 {
                let cos = d.dot(hit.ns).abs();
                // A straight line takes its angle to be the one on the rarer side, and
                // every colour to bend as green does.
                let eta = media.eta(&hit).y;
                let mut reflectance = dielectric::fresnel(cos, eta.min(1.0 / eta));
                past = V3::splat(m.transmission.min(1.0));
                if m.thin_walled {
                    reflectance = dielectric::thin_pane_fresnel(reflectance);
                    past *= m.base;
                } else if hit.front_face {
                    past *= m.base;
                }
                past *= 1.0 - reflectance;
                glass = true;
                solid |= !m.thin_walled;
                media.cross(&hit);
            } else if covered >= 1.0 {
                return None;
            }
            through *= V3::splat(1.0 - covered) + past * covered;
            if through.max_comp() <= 1e-4 {
                return None;
            }
            origin = hit.p - hit.ng * step;
            left -= hit.t;
        }
        None
    }
}
