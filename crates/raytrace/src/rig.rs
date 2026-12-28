//! Skeletal hierarchy, linear-blend skinning, morph targets, FABRIK IK and motion retargeting.
//!
//! Inspired by Godot's `Skeleton3D`, `FABRIK3D` (`fabr_ik_3d.cpp`) and `RetargetModifier3D`
//! (`retarget_modifier_3d.cpp`). Pure deterministic Rust using `libm` only.

use crate::anim_clip::{Quat, TrsPose};
use crate::math::{v3, V3};
use std::collections::{BTreeMap, VecDeque};
use thiserror::Error;

/// Structural validation errors for a [`Skeleton`] hierarchy.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SkeletonError {
    #[error("joint {0} references itself as parent")]
    SelfParent(usize),
    #[error("joint {joint} references missing parent {parent}")]
    ParentOutOfRange { joint: usize, parent: usize },
    #[error("skeleton hierarchy contains a cycle")]
    CycleDetected,
}

/// Multiplies two column-major 4×4 matrices (`a * b`).
pub fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0_f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = (0..4).map(|k| a[k * 4 + row] * b[col * 4 + k]).sum();
        }
    }
    out
}

pub fn mat4_identity() -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

#[inline]
pub fn mat4_transform_point(m: &[f32; 16], p: V3) -> V3 {
    v3(
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
    )
}

#[inline]
pub fn mat4_transform_vector(m: &[f32; 16], v: V3) -> V3 {
    v3(
        m[0] * v.x + m[4] * v.y + m[8] * v.z,
        m[1] * v.x + m[5] * v.y + m[9] * v.z,
        m[2] * v.x + m[6] * v.y + m[10] * v.z,
    )
}

/// Transforms a surface normal by the unnormalized inverse-transpose `(M⁻¹)ᵀ` of `m`'s upper
/// 3×3 block so weighted multi-bone blends preserve exact relative scaling before normalizing.
#[inline]
pub fn mat4_inverse_transpose_vector_raw(m: &[f32; 16], n: V3) -> V3 {
    let c0 = v3(m[0], m[1], m[2]);
    let c1 = v3(m[4], m[5], m[6]);
    let c2 = v3(m[8], m[9], m[10]);
    let cof0 = c1.cross(c2);
    let cof1 = c2.cross(c0);
    let cof2 = c0.cross(c1);
    let det = c0.dot(cof0);
    if !det.is_finite() || det.abs() < 1e-12 {
        return n;
    }
    (cof0 * n.x + cof1 * n.y + cof2 * n.z) * (1.0 / det)
}

/// Transforms a surface normal by the inverse-transpose (cofactor matrix) of `m`'s upper 3×3
/// block, staying accurate under non-uniform and mirrored bone/node scales.
#[inline]
pub fn mat4_inverse_transpose_vector(m: &[f32; 16], n: V3) -> V3 {
    mat4_inverse_transpose_vector_raw(m, n).norm()
}

/// One joint (bone) in a [`Skeleton`].
#[derive(Debug, Clone, PartialEq)]
pub struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    pub local_rest: TrsPose,
    pub inverse_bind: [f32; 16],
}

/// Skeletal hierarchy supporting FK pose propagation and GPU/CPU skinning matrix generation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Skeleton {
    pub joints: Vec<Joint>,
}

impl Skeleton {
    /// Validates parent links and returns a topological evaluation order (parents before children).
    /// Rejects self-parenting, out-of-range parents, and cycles.
    pub fn validate(&self) -> Result<Vec<usize>, SkeletonError> {
        let n = self.joints.len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indegree = vec![0usize; n];
        for (idx, j) in self.joints.iter().enumerate() {
            if let Some(p) = j.parent {
                if p == idx {
                    return Err(SkeletonError::SelfParent(idx));
                }
                if p >= n {
                    return Err(SkeletonError::ParentOutOfRange {
                        joint: idx,
                        parent: p,
                    });
                }
                children[p].push(idx);
                indegree[idx] += 1;
            }
        }
        let mut queue: VecDeque<usize> = indegree
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| if d == 0 { Some(i) } else { None })
            .collect();
        let mut order = Vec::with_capacity(n);
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &v in &children[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    queue.push_back(v);
                }
            }
        }
        if order.len() != n {
            return Err(SkeletonError::CycleDetected);
        }
        Ok(order)
    }

    /// Evaluates global joint transforms iteratively in validated topological order.
    pub fn evaluate_fk_checked(
        &self,
        local_poses: &[TrsPose],
    ) -> Result<Vec<[f32; 16]>, SkeletonError> {
        let order = self.validate()?;
        Ok(self.evaluate_fk_ordered(&order, local_poses))
    }

    /// Evaluates global joint transforms (Forward Kinematics) from optional per-joint local poses.
    /// Iterative Kahn topological order guarantees no stack overflow even if a caller constructs a
    /// cyclic skeleton directly.
    pub fn evaluate_fk(&self, local_poses: &[TrsPose]) -> Vec<[f32; 16]> {
        let order = self.validate().unwrap_or_else(|_| {
            // Safe fallback order for malformed cyclic skeletons: evaluate each joint locally.
            Vec::new()
        });
        if order.is_empty() && !self.joints.is_empty() {
            return self
                .joints
                .iter()
                .enumerate()
                .map(|(i, j)| {
                    local_poses
                        .get(i)
                        .copied()
                        .unwrap_or(j.local_rest)
                        .to_mat4()
                })
                .collect();
        }
        self.evaluate_fk_ordered(&order, local_poses)
    }

    fn evaluate_fk_ordered(&self, order: &[usize], local_poses: &[TrsPose]) -> Vec<[f32; 16]> {
        let n = self.joints.len();
        let mut globals = vec![mat4_identity(); n];
        for &idx in order {
            let j = &self.joints[idx];
            let local = local_poses.get(idx).copied().unwrap_or(j.local_rest);
            let local_m = local.to_mat4();
            globals[idx] = match j.parent {
                Some(p) if p < n && p != idx => mat4_mul(&globals[p], &local_m),
                _ => local_m,
            };
        }
        globals
    }

    /// Computes `global[i] * inverse_bind[i]` matrices used by linear-blend skinning.
    pub fn skinning_matrices(&self, local_poses: &[TrsPose]) -> Vec<[f32; 16]> {
        let globals = self.evaluate_fk(local_poses);
        globals
            .iter()
            .zip(&self.joints)
            .map(|(g, j)| mat4_mul(g, &j.inverse_bind))
            .collect()
    }

    /// Finds a joint index by name.
    pub fn joint_index(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }
}

/// Up to 4 bone influences per vertex (glTF 2.0 `JOINTS_0` / `WEIGHTS_0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkinVertex {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

/// Applies deterministic linear-blend skinning (LBS) to positions and normals.
pub fn apply_skinning(
    rest_pos: &[V3],
    rest_nrm: &[V3],
    skin_verts: &[SkinVertex],
    skin_mats: &[[f32; 16]],
) -> (Vec<V3>, Vec<V3>) {
    let n = rest_pos.len();
    let mut out_pos = Vec::with_capacity(n);
    let mut out_nrm = Vec::with_capacity(n);
    for i in 0..n {
        let p = rest_pos[i];
        let nm = rest_nrm.get(i).copied().unwrap_or(v3(0.0, 0.0, 1.0));
        let Some(sv) = skin_verts.get(i) else {
            out_pos.push(p);
            out_nrm.push(nm);
            continue;
        };
        let wsum: f32 = sv.weights.iter().copied().sum();
        if wsum <= 1e-6 || skin_mats.is_empty() {
            out_pos.push(p);
            out_nrm.push(nm);
            continue;
        }
        let mut bp = V3::ZERO;
        let mut bn = V3::ZERO;
        let mut used_weight = 0.0_f32;
        for k in 0..4 {
            let w = sv.weights[k] / wsum;
            if w <= 0.0 {
                continue;
            }
            let ji = sv.joints[k] as usize;
            let Some(skin_mat) = skin_mats.get(ji) else {
                continue;
            };
            bp += mat4_transform_point(skin_mat, p) * w;
            bn += mat4_inverse_transpose_vector_raw(skin_mat, nm) * w;
            used_weight += w;
        }
        if used_weight <= 1e-6 {
            out_pos.push(p);
            out_nrm.push(nm);
        } else {
            out_pos.push(bp / used_weight);
            out_nrm.push(bn.norm());
        }
    }
    (out_pos, out_nrm)
}

/// A blend-shape / morph target storing per-vertex position and optional normal deltas.
#[derive(Debug, Clone, PartialEq)]
pub struct MorphTarget {
    pub name: String,
    pub pos_deltas: Vec<V3>,
    pub nrm_deltas: Vec<V3>,
}

/// Applies weighted morph targets onto rest positions and normals before skinning.
pub fn apply_morph_targets(
    rest_pos: &[V3],
    rest_nrm: &[V3],
    targets: &[MorphTarget],
    weights: &[f32],
) -> (Vec<V3>, Vec<V3>) {
    let mut pos = rest_pos.to_vec();
    let mut nrm = rest_nrm.to_vec();
    for (target, &w) in targets.iter().zip(weights) {
        if w.abs() <= 1e-6 {
            continue;
        }
        for (p, d) in pos.iter_mut().zip(&target.pos_deltas) {
            *p += *d * w;
        }
        for (n, d) in nrm.iter_mut().zip(&target.nrm_deltas) {
            *n += *d * w;
        }
    }
    for n in &mut nrm {
        *n = n.norm();
    }
    (pos, nrm)
}

/// Result of [`solve_fabrik_ik`].
#[derive(Debug, Clone, PartialEq)]
pub struct IkSolution {
    pub positions: Vec<V3>,
    pub iterations: usize,
    pub error: f32,
}

/// Solves a chain Inverse Kinematics problem using FABRIK (Aristidou & Lasenby 2011; mirrors
/// Godot's `fabr_ik_3d.cpp`). Preserves segment lengths while keeping `positions[0]` pinned.
pub fn solve_fabrik_ik(
    joint_positions: &[V3],
    target: V3,
    tolerance: f32,
    max_iterations: usize,
) -> IkSolution {
    let n = joint_positions.len();
    if n <= 1 {
        return IkSolution {
            positions: joint_positions.to_vec(),
            iterations: 0,
            error: joint_positions.first().map_or(0.0, |p| (*p - target).len()),
        };
    }

    let root = joint_positions[0];
    let lengths: Vec<f32> = (0..n - 1)
        .map(|i| (joint_positions[i + 1] - joint_positions[i]).len())
        .collect();
    let total_len: f32 = lengths.iter().sum();
    let mut pts = joint_positions.to_vec();

    // Unreachable target: stretch straight along the root->target ray.
    let dist_to_target = (target - root).len();
    if dist_to_target >= total_len {
        let dir = (target - root).norm();
        for i in 0..n - 1 {
            pts[i + 1] = pts[i] + dir * lengths[i];
        }
        return IkSolution {
            error: (pts[n - 1] - target).len(),
            positions: pts,
            iterations: 1,
        };
    }

    let mut iters = 0;
    let tol = tolerance.max(1e-5);
    while iters < max_iterations {
        let err = (pts[n - 1] - target).len();
        if err <= tol {
            break;
        }
        // Forward reaching from tip to root.
        pts[n - 1] = target;
        for i in (0..n - 1).rev() {
            let dir = (pts[i] - pts[i + 1]).norm();
            pts[i] = pts[i + 1] + dir * lengths[i];
        }
        // Backward reaching from pinned root to tip.
        pts[0] = root;
        for i in 0..n - 1 {
            let dir = (pts[i + 1] - pts[i]).norm();
            pts[i + 1] = pts[i] + dir * lengths[i];
        }
        iters += 1;
    }

    IkSolution {
        error: (pts[n - 1] - target).len(),
        positions: pts,
        iterations: iters,
    }
}

/// Bone name mapping for cross-skeleton motion retargeting (`source_joint -> target_joint`).
#[derive(Debug, Clone, Default)]
pub struct BoneMap {
    pub mapping: BTreeMap<String, String>,
}

impl BoneMap {
    pub fn insert(&mut self, source: impl Into<String>, target: impl Into<String>) {
        self.mapping.insert(source.into(), target.into());
    }
}

/// Retargets local joint rotation deltas from a `source` skeleton pose onto a `target` skeleton
/// (preserving the target skeleton's own bone lengths and rest orientations, mirroring Godot's
/// `retarget_modifier_3d.cpp`).
pub fn retarget_pose(
    source: &Skeleton,
    source_local: &[TrsPose],
    target: &Skeleton,
    bone_map: &BoneMap,
) -> Vec<TrsPose> {
    let mut out: Vec<TrsPose> = target.joints.iter().map(|j| j.local_rest).collect();
    for (src_name, dst_name) in &bone_map.mapping {
        let (Some(si), Some(ti)) = (source.joint_index(src_name), target.joint_index(dst_name))
        else {
            continue;
        };
        let src_rest_q = source.joints[si].local_rest.rotation;
        let src_cur_q = source_local.get(si).map_or(src_rest_q, |p| p.rotation);
        // Delta rotation relative to source rest pose, applied onto target rest pose.
        let delta_q = (src_cur_q * src_rest_q.conjugate()).norm();
        let dst_rest_q: Quat = target.joints[ti].local_rest.rotation;
        out[ti].rotation = (delta_q * dst_rest_q).norm();
    }
    out
}
