//! Keyframe animation clips, quaternion math, interpolation (`STEP`, `LINEAR`, `CUBICSPLINE`)
//! and multi-layer blending inspired by Godot's `AnimationMixer` and Bevy's `bevy_animation`.
//!
//! All transcendental math goes through `libm` so evaluation is bit-reproducible across platforms.

use crate::math::{v3, V3};
use std::collections::{BTreeMap, BTreeSet};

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
        if l > 1e-8 {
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

    /// Column-major 4×4 matrix representing `T * R * S`.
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

/// Keyframe interpolation mode matching glTF 2.0 animation samplers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    Step,
    #[default]
    Linear,
    CubicSpline,
}

/// A sampled keyframe curve storing `times` and either 1 value per keyframe (`Step`/`Linear`)
/// or 3 values per keyframe (`in_tangent, value, out_tangent`) for `CubicSpline`.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyframeCurve<T: Copy> {
    pub times: Vec<f32>,
    pub values: Vec<T>,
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

fn hermite(p0: f32, m0: f32, p1: f32, m1: f32, u: f32, dt: f32) -> f32 {
    let u2 = u * u;
    let u3 = u2 * u;
    (2.0 * u3 - 3.0 * u2 + 1.0) * p0
        + (u3 - 2.0 * u2 + u) * dt * m0
        + (-2.0 * u3 + 3.0 * u2) * p1
        + (u3 - u2) * dt * m1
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

impl KeyframeCurve<Quat> {
    pub fn sample(&self, t: f32) -> Option<Quat> {
        if self.times.is_empty() || self.values.is_empty() {
            return None;
        }
        let (i0, i1, u, dt) = find_segment(&self.times, t);
        match self.interpolation {
            Interpolation::Step => Some(self.values[i0.min(self.values.len() - 1)].norm()),
            Interpolation::Linear => {
                let a = self.values[i0.min(self.values.len() - 1)];
                let b = self.values[i1.min(self.values.len() - 1)];
                Some(a.slerp(b, u))
            }
            Interpolation::CubicSpline => {
                if self.values.len() < self.times.len() * 3 {
                    let a = self.values[i0.min(self.values.len() - 1)];
                    let b = self.values[i1.min(self.values.len() - 1)];
                    return Some(a.slerp(b, u));
                }
                let p0 = self.values[i0 * 3 + 1];
                let m0 = self.values[i0 * 3 + 2];
                let m1 = self.values[i1 * 3];
                let p1 = self.values[i1 * 3 + 1];
                Some(
                    Quat {
                        x: hermite(p0.x, m0.x, p1.x, m1.x, u, dt),
                        y: hermite(p0.y, m0.y, p1.y, m1.y, u, dt),
                        z: hermite(p0.z, m0.z, p1.z, m1.z, u, dt),
                        w: hermite(p0.w, m0.w, p1.w, m1.w, u, dt),
                    }
                    .norm(),
                )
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

/// Keyframe channels targeting one named node or joint.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TransformTrack {
    pub target: String,
    pub translation: Option<KeyframeCurve<V3>>,
    pub rotation: Option<KeyframeCurve<Quat>>,
    pub scale: Option<KeyframeCurve<V3>>,
    pub weights: Option<MorphWeightCurve>,
}

/// A named animation clip containing per-target tracks.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub tracks: Vec<TransformTrack>,
}

/// Sampled output of one [`AnimationClip`] at a time `t`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClipSample {
    pub poses: BTreeMap<String, TrsPose>,
    pub morph_weights: BTreeMap<String, Vec<f32>>,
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
            if track.translation.is_some() || track.rotation.is_some() || track.scale.is_some() {
                let pose = TrsPose {
                    translation: track
                        .translation
                        .as_ref()
                        .and_then(|c| c.sample(t))
                        .unwrap_or(V3::ZERO),
                    rotation: track
                        .rotation
                        .as_ref()
                        .and_then(|c| c.sample(t))
                        .unwrap_or(Quat::IDENTITY),
                    scale: track
                        .scale
                        .as_ref()
                        .and_then(|c| c.sample(t))
                        .unwrap_or(v3(1.0, 1.0, 1.0)),
                };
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
    /// Optional set of target names affected by this layer (e.g. upper-body bone mask).
    pub node_mask: Option<BTreeSet<String>>,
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

    /// Evaluates all layers into blended per-target TRS poses and morph weights.
    pub fn evaluate(&self, time_s: f32) -> ClipSample {
        let mut out_poses: BTreeMap<String, TrsPose> = BTreeMap::new();
        let mut out_weights: BTreeMap<String, Vec<f32>> = BTreeMap::new();

        for layer in &self.layers {
            let w = layer.weight.clamp(0.0, 1.0);
            if w <= 1e-6 {
                continue;
            }
            let sample = layer
                .clip
                .sample_at(time_s * layer.speed + layer.phase_offset, layer.looping);
            for (name, pose) in sample.poses {
                if let Some(mask) = &layer.node_mask {
                    if !mask.contains(&name) {
                        continue;
                    }
                }
                let entry = out_poses.entry(name).or_insert(TrsPose::IDENTITY);
                *entry = match layer.blend_mode {
                    BlendMode::Override => entry.blend(pose, w),
                    BlendMode::Additive => entry.add_delta(pose, w),
                };
            }
            for (name, weights) in sample.morph_weights {
                if let Some(mask) = &layer.node_mask {
                    if !mask.contains(&name) {
                        continue;
                    }
                }
                let entry = out_weights
                    .entry(name)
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
