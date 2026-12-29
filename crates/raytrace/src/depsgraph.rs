//! Lightweight dependency graph and dirty-flag tracking for incremental 3D scene evaluation.
//!
//! Inspired by Blender's `depsgraph` (`source/blender/depsgraph/intern/eval/deg_eval.cc`) and
//! Bevy's dirty transform propagation (`bevy_transform/systems.rs`), scaled to Rust Motion's
//! path-tracing and GPU acceleration backends (`GpuBvh`, `MetalRt`).
//!
//! Comparing a scene's [`SceneSignature`] against the previously evaluated frame classifies
//! changes into exact [`DirtyFlags`] so backends skip redundant work:
//! - camera-only change -> reuse BLAS, TLAS and material buffers verbatim
//! - material-only change -> update material buffer only
//! - transform-only change -> update instance buffers and TLAS only (BLAS stays resident)
//! - geometry change -> rebuild affected BLAS and TLAS

use crate::material_graph::{MaterialGraph, UvTransform};
use crate::math::V3;
use crate::scene::{Material, Scene};
use std::ops::{BitOr, BitOrAssign};

/// Bitmask of subsystems that changed since the last evaluated frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DirtyFlags(u32);

impl DirtyFlags {
    pub const NONE: Self = Self(0);
    pub const CAMERA: Self = Self(1 << 0);
    pub const MATERIALS: Self = Self(1 << 1);
    pub const TRANSFORMS: Self = Self(1 << 2);
    pub const GEOMETRY: Self = Self(1 << 3);
    pub const LIGHTS: Self = Self(1 << 4);
    pub const ALL: Self = Self(0b1_1111);

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn needs_blas_rebuild(self) -> bool {
        self.contains(Self::GEOMETRY)
    }

    #[inline]
    pub const fn needs_tlas_rebuild(self) -> bool {
        self.contains(Self::GEOMETRY) || self.contains(Self::TRANSFORMS)
    }

    #[inline]
    pub const fn needs_material_upload(self) -> bool {
        self.contains(Self::GEOMETRY) || self.contains(Self::MATERIALS)
    }
}

impl BitOr for DirtyFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for DirtyFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Deterministic content fingerprint split by subsystem (geometry, transforms, materials, lights).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneSignature {
    pub geometry_hash: u64,
    pub transforms_hash: u64,
    pub materials_hash: u64,
    pub lights_hash: u64,
    pub mesh_count: usize,
    pub instance_count: usize,
    pub total_triangles: usize,
}

#[inline]
fn fnv_u64(hash: &mut u64, v: u64) {
    for b in v.to_le_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

#[inline]
fn fnv_f32(hash: &mut u64, v: f32) {
    // Normalize -0.0 to +0.0 so equivalent transforms produce identical hashes.
    let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
    fnv_u64(hash, u64::from(bits));
}

fn fnv_material(hash: &mut u64, m: &Material) {
    fnv_v3(hash, m.base);
    fnv_v3(hash, m.absorption);
    for value in [
        m.roughness,
        m.f0,
        m.glow,
        m.grain,
        m.sheen,
        m.sss,
        m.sss_radius,
        m.metallic,
        m.transmission,
        m.ior,
        m.dispersion,
    ] {
        fnv_f32(hash, value);
    }
    fnv_u64(hash, u64::from(m.thin_walled) | (u64::from(m.unlit) << 1));
}

/// The parts of a material graph that reach the backends: the cutout and what the graph lowers
/// to. A graph that does not lower is only traced by the CPU, which keeps no cache.
fn fnv_graph(hash: &mut u64, graph: &MaterialGraph) {
    if let Some(cutout) = graph.cutout {
        fnv_u64(hash, u64::from(cutout.cutoff.is_some()) + 1);
        fnv_f32(hash, cutout.cutoff.unwrap_or(0.0));
        fnv_u64(hash, u64::from(cutout.uv_set));
        fnv_f32(hash, cutout.factor);
        fnv_u64(hash, cutout.texture.map_or(0, |t| t as u64 + 1));
        fnv_transform(hash, cutout.transform);
    }
    let Some(lowered) = graph.lower_principled() else {
        fnv_u64(hash, 0);
        return;
    };
    fnv_v3(hash, lowered.base_color);
    fnv_v3(hash, lowered.emission);
    for value in [
        lowered.roughness,
        lowered.metallic,
        lowered.f0,
        lowered.transmission,
        lowered.ior,
        lowered.normal_scale,
        lowered.sheen,
        lowered.sss,
        lowered.sss_radius,
    ] {
        fnv_f32(hash, value);
    }
    for texture in [
        lowered.base_color_tex,
        lowered.metallic_roughness_tex,
        lowered.normal_tex,
        lowered.emissive_tex,
    ] {
        fnv_u64(hash, texture.map_or(0, |t| t as u64 + 1));
    }
    for transform in lowered.uv_transforms {
        fnv_transform(hash, transform);
    }
    for set in lowered.uv_sets {
        fnv_u64(hash, u64::from(set));
    }
}

fn fnv_transform(hash: &mut u64, t: UvTransform) {
    for value in [t.offset[0], t.offset[1], t.rotation, t.scale[0], t.scale[1]] {
        fnv_f32(hash, value);
    }
}

#[inline]
fn fnv_v3(hash: &mut u64, v: V3) {
    fnv_f32(hash, v.x);
    fnv_f32(hash, v.y);
    fnv_f32(hash, v.z);
}

impl SceneSignature {
    /// Computes subsystem hashes for `scene` deterministically.
    pub fn of(scene: &Scene) -> Self {
        const BASIS: u64 = 0xcbf2_9ce4_8422_2325;
        let mut geom_h = BASIS;
        let mut total_tris = 0usize;

        for mesh in &scene.meshes {
            fnv_u64(&mut geom_h, mesh.data.pos.len() as u64);
            fnv_u64(&mut geom_h, mesh.data.tris.len() as u64);
            total_tris += mesh.data.tris.len();
            // Sample full topology/positions for exact geometry change detection.
            for &p in &mesh.data.pos {
                fnv_v3(&mut geom_h, p);
            }
            for &n in &mesh.data.nrm {
                fnv_v3(&mut geom_h, n);
            }
            for set in [&mesh.data.uv, &mesh.data.uv1] {
                fnv_u64(&mut geom_h, set.len() as u64);
                for &uv in set {
                    fnv_f32(&mut geom_h, uv[0]);
                    fnv_f32(&mut geom_h, uv[1]);
                }
            }
            fnv_u64(&mut geom_h, mesh.data.color.len() as u64);
            for &c in &mesh.data.color {
                for value in c {
                    fnv_f32(&mut geom_h, value);
                }
            }
            fnv_u64(&mut geom_h, mesh.data.tangent.len() as u64);
            for &t in &mesh.data.tangent {
                for value in t {
                    fnv_f32(&mut geom_h, value);
                }
            }
            for &(tri, slot) in &mesh.data.tris {
                fnv_u64(&mut geom_h, u64::from(tri[0]));
                fnv_u64(&mut geom_h, u64::from(tri[1]));
                fnv_u64(&mut geom_h, u64::from(tri[2]));
                fnv_u64(&mut geom_h, u64::from(slot));
            }
        }

        let mut xform_h = BASIS;
        let mut mat_h = BASIS;
        for inst in &scene.instances {
            fnv_u64(&mut xform_h, inst.mesh as u64);
            fnv_v3(&mut xform_h, inst.to_world.c0);
            fnv_v3(&mut xform_h, inst.to_world.c1);
            fnv_v3(&mut xform_h, inst.to_world.c2);
            fnv_v3(&mut xform_h, inst.to_world.t);

            fnv_u64(&mut mat_h, inst.materials.len() as u64);
            for m in &inst.materials {
                fnv_material(&mut mat_h, m);
            }
            for graph in &inst.material_graphs {
                match graph.and_then(|g| scene.material_graphs.get(g)) {
                    Some(graph) => fnv_graph(&mut mat_h, graph),
                    None => fnv_u64(&mut mat_h, 0),
                }
            }
        }

        fnv_material(&mut mat_h, &scene.ground.material);
        fnv_v3(&mut mat_h, scene.ground.other);
        fnv_v3(&mut mat_h, scene.ground.gradient);
        fnv_f32(&mut mat_h, scene.ground.z);

        let mut light_h = BASIS;
        fnv_v3(&mut light_h, scene.env.zenith);
        fnv_v3(&mut light_h, scene.env.horizon);
        fnv_u64(&mut light_h, scene.env.boxes.len() as u64);
        for b in &scene.env.boxes {
            fnv_v3(&mut light_h, b.dir);
            fnv_f32(&mut light_h, b.hu);
            fnv_f32(&mut light_h, b.hv);
            fnv_v3(&mut light_h, b.radiance);
            fnv_u64(&mut light_h, u64::from(b.reflect_only));
        }
        if let Some(map) = &scene.env.map {
            fnv_u64(&mut light_h, map.fingerprint());
            fnv_f32(&mut light_h, map.intensity);
            fnv_f32(&mut light_h, map.rotation);
        }
        fnv_u64(&mut light_h, scene.lights.len() as u64);
        for light in &scene.lights {
            for word in light.words() {
                fnv_f32(&mut light_h, word);
            }
        }

        Self {
            geometry_hash: geom_h,
            transforms_hash: xform_h,
            materials_hash: mat_h,
            lights_hash: light_h,
            mesh_count: scene.meshes.len(),
            instance_count: scene.instances.len(),
            total_triangles: total_tris,
        }
    }

    /// Computes minimal [`DirtyFlags`] separating `self` (previous) from `next`.
    pub fn diff(&self, next: &Self) -> DirtyFlags {
        let mut flags = DirtyFlags::NONE;
        if self.geometry_hash != next.geometry_hash
            || self.mesh_count != next.mesh_count
            || self.total_triangles != next.total_triangles
        {
            flags |= DirtyFlags::GEOMETRY;
        }
        if self.transforms_hash != next.transforms_hash
            || self.instance_count != next.instance_count
        {
            flags |= DirtyFlags::TRANSFORMS;
        }
        if self.materials_hash != next.materials_hash {
            flags |= DirtyFlags::MATERIALS;
        }
        if self.lights_hash != next.lights_hash {
            flags |= DirtyFlags::LIGHTS;
        }
        flags
    }
}

/// Evaluation counters tracked by [`SceneDepsGraph`] for verification and profiling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DepsGraphStats {
    pub eval_count: u64,
    pub blas_rebuilds: u64,
    pub tlas_rebuilds: u64,
    pub material_uploads: u64,
    pub camera_only_reuses: u64,
}

/// Tracks the last evaluated [`SceneSignature`] and records minimal rebuild actions.
#[derive(Debug, Default)]
pub struct SceneDepsGraph {
    last: Option<SceneSignature>,
    pub stats: DepsGraphStats,
}

impl SceneDepsGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluates `scene` against the previously cached signature and returns the minimal
    /// [`DirtyFlags`] describing what downstream renderers must update.
    pub fn evaluate(&mut self, scene: &Scene) -> DirtyFlags {
        let sig = SceneSignature::of(scene);
        let flags = match self.last {
            None => DirtyFlags::ALL,
            Some(prev) => prev.diff(&sig),
        };
        self.last = Some(sig);
        self.stats.eval_count += 1;
        if flags.needs_blas_rebuild() {
            self.stats.blas_rebuilds += 1;
        }
        if flags.needs_tlas_rebuild() {
            self.stats.tlas_rebuilds += 1;
        }
        if flags.needs_material_upload() {
            self.stats.material_uploads += 1;
        }
        if !flags.needs_blas_rebuild() && !flags.needs_tlas_rebuild() {
            self.stats.camera_only_reuses += 1;
        }
        flags
    }

    /// Clears cached state, forcing a full rebuild on the next [`Self::evaluate`].
    pub fn invalidate(&mut self) {
        self.last = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::art;
    use crate::material_graph::{AlphaCutout, MaterialNode};
    use crate::math::{v3, Affine};

    #[test]
    fn a_change_inside_a_material_graph_marks_materials_dirty() {
        let mut scene = art::hearts().scene;
        scene.material_graphs.push(MaterialGraph::default());
        scene.instances[0].material_graphs = vec![Some(scene.material_graphs.len() - 1)];
        let mut dg = SceneDepsGraph::new();
        dg.evaluate(&scene);
        assert!(dg.evaluate(&scene).is_empty());

        let cutout = |cutoff, uv_set| {
            Some(AlphaCutout {
                cutoff,
                factor: 1.0,
                texture: None,
                transform: UvTransform::IDENTITY,
                uv_set,
            })
        };
        for changed in [
            cutout(Some(0.5), 0),
            cutout(None, 0),
            cutout(Some(0.0), 0),
            cutout(Some(0.0), 1),
        ] {
            scene.material_graphs.last_mut().expect("graph").cutout = changed;
            assert!(
                dg.evaluate(&scene).contains(DirtyFlags::MATERIALS),
                "{changed:?}"
            );
        }
    }

    /// The GPU sessions upload a mesh again only when its signature says that it changed.
    #[test]
    fn new_colours_or_second_coordinates_mark_the_geometry_dirty() {
        let mut scene = art::hearts().scene;
        let count = scene.meshes[0].data.pos.len();
        let mut dg = SceneDepsGraph::new();
        dg.evaluate(&scene);
        scene.meshes[0].data.color = vec![[1.0; 4]; count];
        assert!(dg.evaluate(&scene).contains(DirtyFlags::GEOMETRY));
        scene.meshes[0].data.color[0] = [1.0, 0.0, 0.0, 1.0];
        assert!(dg.evaluate(&scene).contains(DirtyFlags::GEOMETRY));
        scene.meshes[0].data.uv1 = vec![[0.5, 0.5]; count];
        assert!(dg.evaluate(&scene).contains(DirtyFlags::GEOMETRY));
    }

    #[test]
    fn a_change_of_dispersion_marks_materials_dirty() {
        let mut scene = art::hearts().scene;
        let mut dg = SceneDepsGraph::new();
        dg.evaluate(&scene);
        scene.instances[0].materials[0].dispersion = 0.5;
        assert!(dg.evaluate(&scene).contains(DirtyFlags::MATERIALS));
    }

    #[test]
    fn a_moved_texture_marks_materials_dirty() {
        let graph_at = |offset| {
            let mut graph = MaterialGraph::new("placed");
            let uv = graph.push(MaterialNode::TexCoord);
            let uv = graph.push(MaterialNode::TransformUv {
                uv,
                transform: UvTransform {
                    offset: [offset, 0.0],
                    ..UvTransform::IDENTITY
                },
            });
            let base = graph.push(MaterialNode::ImageTexture {
                texture: 0,
                uv: Some(uv),
            });
            let rough = graph.push(MaterialNode::ConstantFloat(0.5));
            let out = graph.push(MaterialNode::PrincipledBsdf {
                base_color: base,
                roughness: rough,
                metallic: None,
                emission: None,
                normal: None,
                sheen: 0.0,
                sss: 0.0,
                sss_radius: 0.0,
                transmission: 0.0,
                ior: 1.5,
            });
            graph.set_output(out);
            graph
        };
        let mut scene = art::hearts().scene;
        scene.material_graphs.push(graph_at(0.0));
        scene.instances[0].material_graphs = vec![Some(scene.material_graphs.len() - 1)];
        let mut dg = SceneDepsGraph::new();
        dg.evaluate(&scene);
        assert!(dg.evaluate(&scene).is_empty());

        *scene.material_graphs.last_mut().expect("graph") = graph_at(0.5);
        assert!(dg.evaluate(&scene).contains(DirtyFlags::MATERIALS));
    }

    #[test]
    fn texture_coordinates_are_part_of_the_geometry() {
        let mut scene = art::hearts().scene;
        let count = scene.meshes[0].data.pos.len();
        scene.meshes[0].data.uv = vec![[0.0, 0.0]; count];
        let mut dg = SceneDepsGraph::new();
        dg.evaluate(&scene);

        scene.meshes[0].data.uv[0] = [1.0, 0.0];
        assert!(dg.evaluate(&scene).contains(DirtyFlags::GEOMETRY));
    }

    #[test]
    fn depsgraph_classifies_camera_material_transform_and_geometry_changes() {
        let mut scene = art::hearts().scene;
        let mut dg = SceneDepsGraph::new();

        // First evaluation rebuilds everything.
        let f0 = dg.evaluate(&scene);
        assert_eq!(f0, DirtyFlags::ALL);
        assert_eq!(dg.stats.blas_rebuilds, 1);
        assert_eq!(dg.stats.tlas_rebuilds, 1);

        // Camera-only frame: zero scene changes, full BVH/BLAS/TLAS reuse.
        let f1 = dg.evaluate(&scene);
        assert!(f1.is_empty());
        assert!(!f1.needs_blas_rebuild());
        assert!(!f1.needs_tlas_rebuild());
        assert!(!f1.needs_material_upload());
        assert_eq!(dg.stats.camera_only_reuses, 1);

        // Material-only change: uploads materials, keeps BLAS and TLAS intact.
        scene.instances[0].materials[0].base = v3(0.1, 0.9, 0.2);
        let f2 = dg.evaluate(&scene);
        assert!(f2.contains(DirtyFlags::MATERIALS));
        assert!(!f2.needs_blas_rebuild());
        assert!(!f2.needs_tlas_rebuild());
        assert_eq!(dg.stats.material_uploads, 2);

        // Transform-only change: rebuilds TLAS, keeps BLAS resident.
        let orig = scene.instances[0].to_world;
        scene.set_instance_transform(
            0,
            Affine::srt(1.1, 0.0, 0.2, 0.0, orig.t + v3(0.5, 0.0, 0.0)),
        );
        let f3 = dg.evaluate(&scene);
        assert!(f3.contains(DirtyFlags::TRANSFORMS));
        assert!(!f3.needs_blas_rebuild());
        assert!(f3.needs_tlas_rebuild());
        assert_eq!(dg.stats.blas_rebuilds, 1);
        assert_eq!(dg.stats.tlas_rebuilds, 2);
    }
}
