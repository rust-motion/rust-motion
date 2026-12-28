//! Keyframe animation clips, quaternion math, interpolation (`STEP`, `LINEAR`, `CUBICSPLINE`)
//! and multi-layer blending inspired by Godot's `AnimationMixer` and Bevy's `bevy_animation`.
//!
//! - Uses [`TargetId`] so glTF nodes are keyed by stable index rather than non-unique names.
//! - Uses [`SparseTrsPose`] so rotation-only (or translation/scale-only) animations preserve the
//!   target's rest transform on un-animated channels.
//! - Stores `CUBICSPLINE` quaternion samples as raw `[f32; 4]` values so incoming/outgoing
//!   derivative tangents are never normalized; only the final evaluated rotation is normalized.
//!
//! All transcendental math goes through `libm` so evaluation is bit-reproducible across platforms.

use crate::math::{v3, V3};
use std::collections::{BTreeMap, BTreeSet};

/// Stable target identifier for animation tracks and evaluated pose maps.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TargetId {
    /// Stable node index (e.g. glTF 2.0 node index; immune to duplicate or missing names).
    Node(usize),
    /// Human-readable target name for hand-authored clips and rigs.
    Name(String),
}

impl From<&str> for TargetId {
    fn from(s: &str) -> Self {
        Self::Name(s.to_string())
    }
}

impl From<String> for TargetId {
    fn from(s: String) -> Self {
        Self::Name(s)
    }
}

impl From<usize> for TargetId {
    fn from(idx: usize) -> Self {
        Self::Node(idx)
    }
}

/// Deterministic unit quaternion `[x, y, z, w]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    /// Constructs a normalized rotation quaternion from `(x, y, z, w)`.
    pub fn from_xyzw(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }.norm()
    }

    pub fn from_axis_angle(axis: V3, angle_rad: f32) -> Self {
        let a = axis.norm();
        let half = angle_rad * 0.5;
        let s = libm::sinf(half);
        let c = libm::cosf(half);
        Self {
            x: a.x * s,
            y: a.y * s,
            z: a.z * s,
            w: c,
        }
        .norm()
    }

    pub fn from_euler_xyz(rx: f32, ry: f32, rz: f32) -> Self {
        let qx = Self::from_axis_angle(v3(1.0, 0.0, 0.0), rx);
        let qy = Self::from_axis_angle(v3(0.0, 1.0, 0.0), ry);
        let qz = Self::from_axis_angle(v3(0.0, 0.0, 1.0), rz);
        (qy * qx * qz).norm()
    }

    pub fn norm(self) -> Self {
        let l = libm::sqrtf(self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w);
        if l > 1e-8 && l.is_finite() {
            Self {
                x: self.x / l,
                y: self.y / l,
                z: self.z / l,
                w: self.w / l,
            }
        } else {
            Self::IDENTITY
        }
    }

    pub fn conjugate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w
    }

    /// Shortest-path spherical linear interpolation.
    pub fn slerp(self, mut b: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let mut d = self.dot(b);
        if d < 0.0 {
            d = -d;
            b = Self {
                x: -b.x,
                y: -b.y,
                z: -b.z,
                w: -b.w,
            };
        }
        if d > 0.9995 {
            return Self {
                x: self.x + (b.x - self.x) * t,
                y: self.y + (b.y - self.y) * t,
                z: self.z + (b.z - self.z) * t,
                w: self.w + (b.w - self.w) * t,
            }
            .norm();
        }
        let theta = libm::acosf(d.clamp(-1.0, 1.0));
        let sin_t = libm::sinf(theta).max(1e-6);
        let w0 = libm::sinf((1.0 - t) * theta) / sin_t;
        let w1 = libm::sinf(t * theta) / sin_t;
        Self {
            x: self.x * w0 + b.x * w1,
            y: self.y * w0 + b.y * w1,
            z: self.z * w0 + b.z * w1,
            w: self.w * w0 + b.w * w1,
        }
        .norm()
    }

    pub fn rotate_vec(self, v: V3) -> V3 {
        let qv = v3(self.x, self.y, self.z);
        let t = qv.cross(v) * 2.0;
        v + t * self.w + qv.cross(t)
    }

    pub fn to_mat4(self) -> [f32; 16] {
        let (x, y, z, w) = (self.x, self.y, self.z, self.w);
        let (xx, yy, zz) = (x * x, y * y, z * z);
        let (xy, xz, yz) = (x * y, x * z, y * z);
        let (wx, wy, wz) = (w * x, w * y, w * z);
        [
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy + wz),
            2.0 * (xz - wy),
            0.0,
            2.0 * (xy - wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz + wx),
            0.0,
            2.0 * (xz + wy),
            2.0 * (yz - wx),
            1.0 - 2.0 * (xx + yy),
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]
    }
}

impl std::ops::Mul for Quat {
    type Output = Self;

    fn mul(self, r: Self) -> Self {
        Self {
            x: self.w * r.x + self.x * r.w + self.y * r.z - self.z * r.y,
            y: self.w * r.y - self.x * r.z + self.y * r.w + self.z * r.x,
            z: self.w * r.z + self.x * r.y - self.y * r.x + self.z * r.w,
            w: self.w * r.w - self.x * r.x - self.y * r.y - self.z * r.z,
        }
    }
}

/// Decomposed Translation / Rotation / Scale pose (glTF 2.0 node convention).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrsPose {
    pub translation: V3,
    pub rotation: Quat,
    pub scale: V3,
}

impl Default for TrsPose {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl TrsPose {
    pub const IDENTITY: Self = Self {
        translation: V3::ZERO,
        rotation: Quat::IDENTITY,
        scale: v3(1.0, 1.0, 1.0),
    };

    /// Column-major 4×4 matrix representing `T * R * S` (supports signed/negative scale).
    pub fn to_mat4(self) -> [f32; 16] {
        let mut m = self.rotation.to_mat4();
        m[0] *= self.scale.x;
        m[1] *= self.scale.x;
        m[2] *= self.scale.x;
        m[4] *= self.scale.y;
        m[5] *= self.scale.y;
        m[6] *= self.scale.y;
        m[8] *= self.scale.z;
        m[9] *= self.scale.z;
        m[10] *= self.scale.z;
        m[12] = self.translation.x;
        m[13] = self.translation.y;
        m[14] = self.translation.z;
        m
    }

    pub fn blend(self, other: Self, weight: f32) -> Self {
        let w = weight.clamp(0.0, 1.0);
        Self {
            translation: self.translation.lerp(other.translation, w),
            rotation: self.rotation.slerp(other.rotation, w),
            scale: self.scale.lerp(other.scale, w),
        }
    }

    /// Applies `delta` additively scaled by `weight` around `self`.
    pub fn add_delta(self, delta: Self, weight: f32) -> Self {
        let w = weight.clamp(0.0, 1.0);
        Self {
            translation: self.translation + delta.translation * w,
            rotation: (Quat::IDENTITY.slerp(delta.rotation, w) * self.rotation).norm(),
            scale: v3(
                self.scale.x * (1.0 + (delta.scale.x - 1.0) * w),
                self.scale.y * (1.0 + (delta.scale.y - 1.0) * w),
                self.scale.z * (1.0 + (delta.scale.z - 1.0) * w),
            ),
        }
    }
}

/// Sparse TRS pose where omitted channels stay `None` and preserve the node's rest transform.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SparseTrsPose {
    pub translation: Option<V3>,
    pub rotation: Option<Quat>,
    pub scale: Option<V3>,
}

impl SparseTrsPose {
    pub fn is_empty(&self) -> bool {
        self.translation.is_none() && self.rotation.is_none() && self.scale.is_none()
    }

    /// Overwrites only the present channels on `rest`, leaving omitted channels untouched.
    pub fn apply_onto(self, rest: TrsPose) -> TrsPose {
        TrsPose {
            translation: self.translation.unwrap_or(rest.translation),
            rotation: self.rotation.unwrap_or(rest.rotation),
            scale: self.scale.unwrap_or(rest.scale),
        }
    }

    /// Blends only the present channels toward this pose on top of `base`.
    pub fn blend_onto(self, base: TrsPose, weight: f32) -> TrsPose {
        let w = weight.clamp(0.0, 1.0);
        TrsPose {
            translation: match self.translation {
                Some(t) => base.translation.lerp(t, w),
                None => base.translation,
            },
            rotation: match self.rotation {
                Some(r) => base.rotation.slerp(r, w),
                None => base.rotation,
            },
            scale: match self.scale {
                Some(s) => base.scale.lerp(s, w),
                None => base.scale,
            },
        }
    }

    /// Applies only the present channels additively on top of `base` (relative to identity delta).
    pub fn add_delta_onto(self, base: TrsPose, weight: f32) -> TrsPose {
        let w = weight.clamp(0.0, 1.0);
        TrsPose {
            translation: match self.translation {
                Some(t) => base.translation + t * w,
                None => base.translation,
            },
            rotation: match self.rotation {
                Some(r) => (Quat::IDENTITY.slerp(r, w) * base.rotation).norm(),
                None => base.rotation,
            },
            scale: match self.scale {
                Some(s) => v3(
                    base.scale.x * (1.0 + (s.x - 1.0) * w),
                    base.scale.y * (1.0 + (s.y - 1.0) * w),
                    base.scale.z * (1.0 + (s.z - 1.0) * w),
                ),
                None => base.scale,
            },
        }
    }
}

/// Keyframe interpolation mode matching glTF 2.0 animation samplers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    Step,
    #[default]
    Linear,
    CubicSpline,
}

/// A sampled `V3` keyframe curve storing `times` and either 1 value per keyframe (`Step`/`Linear`)
/// or 3 values per keyframe (`in_tangent, value, out_tangent`) for `CubicSpline`.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyframeCurve<T: Copy> {
    pub times: Vec<f32>,
    pub values: Vec<T>,
    pub interpolation: Interpolation,
}

/// A quaternion keyframe curve preserving raw unnormalized `[x, y, z, w]` derivative tangents
/// for `CUBICSPLINE` interpolation (glTF 2.0 §3.9.3.3). Only the final evaluated quaternion is
/// normalized.
#[derive(Debug, Clone, PartialEq)]
pub struct QuatCurve {
    pub times: Vec<f32>,
    pub values: Vec<[f32; 4]>,
    pub interpolation: Interpolation,
}

fn find_segment(times: &[f32], t: f32) -> (usize, usize, f32, f32) {
    if times.len() <= 1 || t <= times[0] {
        return (0, 0, 0.0, 0.0);
    }
    let last = times.len() - 1;
    if t >= times[last] {
        return (last, last, 0.0, 0.0);
    }
    let mut lo = 0;
    let mut hi = last;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if times[mid] <= t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let dt = (times[hi] - times[lo]).max(1e-6);
    let u = ((t - times[lo]) / dt).clamp(0.0, 1.0);
    (lo, hi, u, dt)
}

#[inline]
fn hermite(p0: f32, m0: f32, p1: f32, m1: f32, u: f32, dt: f32) -> f32 {
    let u2 = u * u;
    let u3 = u2 * u;
    (2.0 * u3 - 3.0 * u2 + 1.0) * p0
        + (u3 - 2.0 * u2 + u) * dt * m0
        + (-2.0 * u3 + 3.0 * u2) * p1
        + (u3 - u2) * dt * m1
}

/// Validates that `times` are finite and monotonically non-decreasing.
pub fn validate_keyframe_times(times: &[f32]) -> Result<(), &'static str> {
    let mut prev = f32::NEG_INFINITY;
    for &t in times {
        if !t.is_finite() {
            return Err("keyframe timestamp is not finite");
        }
        if t < prev {
            return Err("keyframe timestamps must be non-decreasing");
        }
        prev = t;
    }
    Ok(())
}

impl KeyframeCurve<V3> {
    pub fn sample(&self, t: f32) -> Option<V3> {
        if self.times.is_empty() || self.values.is_empty() {
            return None;
        }
        let (i0, i1, u, dt) = find_segment(&self.times, t);
        match self.interpolation {
            Interpolation::Step => Some(self.values[i0.min(self.values.len() - 1)]),
            Interpolation::Linear => {
                let a = self.values[i0.min(self.values.len() - 1)];
                let b = self.values[i1.min(self.values.len() - 1)];
                Some(a.lerp(b, u))
            }
            Interpolation::CubicSpline => {
                if self.values.len() < self.times.len() * 3 {
                    let a = self.values[i0.min(self.values.len() - 1)];
                    let b = self.values[i1.min(self.values.len() - 1)];
                    return Some(a.lerp(b, u));
                }
                let p0 = self.values[i0 * 3 + 1];
                let m0 = self.values[i0 * 3 + 2];
                let m1 = self.values[i1 * 3];
                let p1 = self.values[i1 * 3 + 1];
                Some(v3(
                    hermite(p0.x, m0.x, p1.x, m1.x, u, dt),
                    hermite(p0.y, m0.y, p1.y, m1.y, u, dt),
                    hermite(p0.z, m0.z, p1.z, m1.z, u, dt),
                ))
            }
        }
    }
}

impl QuatCurve {
    /// Creates a `Step` or `Linear` quaternion curve from unit quaternions.
    pub fn from_quats(times: Vec<f32>, quats: Vec<Quat>, interpolation: Interpolation) -> Self {
        let values = quats.into_iter().map(|q| [q.x, q.y, q.z, q.w]).collect();
        Self {
            times,
            values,
            interpolation,
        }
    }

    pub fn sample(&self, t: f32) -> Option<Quat> {
        if self.times.is_empty() || self.values.is_empty() {
            return None;
        }
        let (i0, i1, u, dt) = find_segment(&self.times, t);
        match self.interpolation {
            Interpolation::Step => {
                let q = self.values[i0.min(self.values.len() - 1)];
                Some(Quat::from_xyzw(q[0], q[1], q[2], q[3]))
            }
            Interpolation::Linear => {
                let qa = self.values[i0.min(self.values.len() - 1)];
                let qb = self.values[i1.min(self.values.len() - 1)];
                let a = Quat::from_xyzw(qa[0], qa[1], qa[2], qa[3]);
                let b = Quat::from_xyzw(qb[0], qb[1], qb[2], qb[3]);
                Some(a.slerp(b, u))
            }
            Interpolation::CubicSpline => {
                if self.values.len() < self.times.len() * 3 {
                    let qa = self.values[i0.min(self.values.len() - 1)];
                    let qb = self.values[i1.min(self.values.len() - 1)];
                    let a = Quat::from_xyzw(qa[0], qa[1], qa[2], qa[3]);
                    let b = Quat::from_xyzw(qb[0], qb[1], qb[2], qb[3]);
                    return Some(a.slerp(b, u));
                }
                // Tangents `m0` and `m1` are derivative vectors and MUST stay unnormalized.
                let p0 = self.values[i0 * 3 + 1];
                let m0 = self.values[i0 * 3 + 2];
                let m1 = self.values[i1 * 3];
                let p1 = self.values[i1 * 3 + 1];
                Some(Quat::from_xyzw(
                    hermite(p0[0], m0[0], p1[0], m1[0], u, dt),
                    hermite(p0[1], m0[1], p1[1], m1[1], u, dt),
                    hermite(p0[2], m0[2], p1[2], m1[2], u, dt),
                    hermite(p0[3], m0[3], p1[3], m1[3], u, dt),
                ))
            }
        }
    }
}

/// Morph target weight curve (`values` has `times.len() * target_count` entries for `Step`/`Linear`).
#[derive(Debug, Clone, PartialEq)]
pub struct MorphWeightCurve {
    pub times: Vec<f32>,
    pub target_count: usize,
    pub values: Vec<f32>,
    pub interpolation: Interpolation,
}

impl MorphWeightCurve {
    pub fn sample(&self, t: f32) -> Vec<f32> {
        let tc = self.target_count;
        if tc == 0 || self.times.is_empty() || self.values.len() < tc {
            return Vec::new();
        }
        let (i0, i1, u, dt) = find_segment(&self.times, t);
        let mut out = vec![0.0; tc];
        match self.interpolation {
            Interpolation::Step => {
                let start = (i0 * tc).min(self.values.len() - tc);
                out.copy_from_slice(&self.values[start..start + tc]);
            }
            Interpolation::Linear => {
                let s0 = (i0 * tc).min(self.values.len() - tc);
                let s1 = (i1 * tc).min(self.values.len() - tc);
                for k in 0..tc {
                    out[k] = self.values[s0 + k] + (self.values[s1 + k] - self.values[s0 + k]) * u;
                }
            }
            Interpolation::CubicSpline => {
                let stride = tc * 3;
                if self.values.len() < self.times.len() * stride {
                    let s0 = (i0 * tc).min(self.values.len() - tc);
                    out.copy_from_slice(&self.values[s0..s0 + tc]);
                } else {
                    for k in 0..tc {
                        let p0 = self.values[i0 * stride + tc + k];
                        let m0 = self.values[i0 * stride + 2 * tc + k];
                        let m1 = self.values[i1 * stride + k];
                        let p1 = self.values[i1 * stride + tc + k];
                        out[k] = hermite(p0, m0, p1, m1, u, dt);
                    }
                }
            }
        }
        out
    }
}

/// Keyframe channels targeting one stable [`TargetId`].
#[derive(Debug, Clone, PartialEq)]
pub struct TransformTrack {
    pub target: TargetId,
    pub translation: Option<KeyframeCurve<V3>>,
    pub rotation: Option<QuatCurve>,
    pub scale: Option<KeyframeCurve<V3>>,
    pub weights: Option<MorphWeightCurve>,
}

impl TransformTrack {
    pub fn new(target: TargetId) -> Self {
        Self {
            target,
            translation: None,
            rotation: None,
            scale: None,
            weights: None,
        }
    }
}

/// A named animation clip containing per-target tracks.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub tracks: Vec<TransformTrack>,
}

/// Sampled sparse output of one [`AnimationClip`] at a time `t`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClipSample {
    pub poses: BTreeMap<TargetId, SparseTrsPose>,
    pub morph_weights: BTreeMap<TargetId, Vec<f32>>,
}

impl AnimationClip {
    pub fn sample_at(&self, time_s: f32, looping: bool) -> ClipSample {
        let t = if self.duration > 1e-6 {
            if looping {
                time_s.rem_euclid(self.duration)
            } else {
                time_s.clamp(0.0, self.duration)
            }
        } else {
            0.0
        };
        let mut poses = BTreeMap::new();
        let mut morph_weights = BTreeMap::new();
        for track in &self.tracks {
            let pose = SparseTrsPose {
                translation: track.translation.as_ref().and_then(|c| c.sample(t)),
                rotation: track.rotation.as_ref().and_then(|c| c.sample(t)),
                scale: track.scale.as_ref().and_then(|c| c.sample(t)),
            };
            if !pose.is_empty() {
                poses.insert(track.target.clone(), pose);
            }
            if let Some(wc) = &track.weights {
                morph_weights.insert(track.target.clone(), wc.sample(t));
            }
        }
        ClipSample {
            poses,
            morph_weights,
        }
    }
}

/// How an [`AnimationLayer`] combines with the layers beneath it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlendMode {
    #[default]
    Override,
    Additive,
}

/// One weighted clip layer inside an [`AnimationMixer`].
#[derive(Debug, Clone)]
pub struct AnimationLayer {
    pub clip: AnimationClip,
    pub weight: f32,
    pub blend_mode: BlendMode,
    pub speed: f32,
    pub phase_offset: f32,
    pub looping: bool,
    /// Optional set of target IDs affected by this layer (e.g. upper-body bone mask).
    pub node_mask: Option<BTreeSet<TargetId>>,
}

/// Multi-layer animation blender / crossfader (inspired by Godot's `AnimationMixer`).
#[derive(Debug, Clone, Default)]
pub struct AnimationMixer {
    pub layers: Vec<AnimationLayer>,
}

impl AnimationMixer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluates all layers on top of explicit `rest_poses` so un-animated channels preserve
    /// rest translation/rotation/scale.
    pub fn evaluate_with_rest(
        &self,
        time_s: f32,
        rest_poses: &BTreeMap<TargetId, TrsPose>,
    ) -> (BTreeMap<TargetId, TrsPose>, BTreeMap<TargetId, Vec<f32>>) {
        let mut out_poses: BTreeMap<TargetId, TrsPose> = rest_poses.clone();
        let mut out_weights: BTreeMap<TargetId, Vec<f32>> = BTreeMap::new();

        for layer in &self.layers {
            let w = layer.weight.clamp(0.0, 1.0);
            if w <= 1e-6 {
                continue;
            }
            let sample = layer
                .clip
                .sample_at(time_s * layer.speed + layer.phase_offset, layer.looping);
            for (target, sparse) in sample.poses {
                if let Some(mask) = &layer.node_mask {
                    if !mask.contains(&target) {
                        continue;
                    }
                }
                let base = out_poses.get(&target).copied().unwrap_or(TrsPose::IDENTITY);
                let next = match layer.blend_mode {
                    BlendMode::Override => sparse.blend_onto(base, w),
                    BlendMode::Additive => sparse.add_delta_onto(base, w),
                };
                out_poses.insert(target, next);
            }
            for (target, weights) in sample.morph_weights {
                if let Some(mask) = &layer.node_mask {
                    if !mask.contains(&target) {
                        continue;
                    }
                }
                let entry = out_weights
                    .entry(target)
                    .or_insert_with(|| vec![0.0; weights.len()]);
                if entry.len() < weights.len() {
                    entry.resize(weights.len(), 0.0);
                }
                for (dst, &src) in entry.iter_mut().zip(&weights) {
                    *dst = match layer.blend_mode {
                        BlendMode::Override => *dst + (src - *dst) * w,
                        BlendMode::Additive => *dst + src * w,
                    };
                }
            }
        }
        (out_poses, out_weights)
    }

    /// Evaluates all layers into a sparse [`ClipSample`] (omitted channels remain `None`).
    pub fn evaluate(&self, time_s: f32) -> ClipSample {
        let mut out_poses: BTreeMap<TargetId, SparseTrsPose> = BTreeMap::new();
        let mut out_weights: BTreeMap<TargetId, Vec<f32>> = BTreeMap::new();

        for layer in &self.layers {
            let w = layer.weight.clamp(0.0, 1.0);
            if w <= 1e-6 {
                continue;
            }
            let sample = layer
                .clip
                .sample_at(time_s * layer.speed + layer.phase_offset, layer.looping);
            for (target, sparse) in sample.poses {
                if let Some(mask) = &layer.node_mask {
                    if !mask.contains(&target) {
                        continue;
                    }
                }
                let entry = out_poses.entry(target).or_default();
                if let Some(t) = sparse.translation {
                    let base = entry.translation.unwrap_or(V3::ZERO);
                    entry.translation = Some(match layer.blend_mode {
                        BlendMode::Override => base.lerp(t, w),
                        BlendMode::Additive => base + t * w,
                    });
                }
                if let Some(r) = sparse.rotation {
                    let base = entry.rotation.unwrap_or(Quat::IDENTITY);
                    entry.rotation = Some(match layer.blend_mode {
                        BlendMode::Override => base.slerp(r, w),
                        BlendMode::Additive => (Quat::IDENTITY.slerp(r, w) * base).norm(),
                    });
                }
                if let Some(s) = sparse.scale {
                    let base = entry.scale.unwrap_or(v3(1.0, 1.0, 1.0));
                    entry.scale = Some(match layer.blend_mode {
                        BlendMode::Override => base.lerp(s, w),
                        BlendMode::Additive => v3(
                            base.x * (1.0 + (s.x - 1.0) * w),
                            base.y * (1.0 + (s.y - 1.0) * w),
                            base.z * (1.0 + (s.z - 1.0) * w),
                        ),
                    });
                }
            }
            for (target, weights) in sample.morph_weights {
                if let Some(mask) = &layer.node_mask {
                    if !mask.contains(&target) {
                        continue;
                    }
                }
                let entry = out_weights
                    .entry(target)
                    .or_insert_with(|| vec![0.0; weights.len()]);
                if entry.len() < weights.len() {
                    entry.resize(weights.len(), 0.0);
                }
                for (dst, &src) in entry.iter_mut().zip(&weights) {
                    *dst = match layer.blend_mode {
                        BlendMode::Override => *dst + (src - *dst) * w,
                        BlendMode::Additive => *dst + src * w,
                    };
                }
            }
        }
        ClipSample {
            poses: out_poses,
            morph_weights: out_weights,
        }
    }
}
