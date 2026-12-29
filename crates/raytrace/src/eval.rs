//! Unified Scene Evaluation IR and per-target animation intent compiler.
//!
//! Bridges the architecture gap identified between ADR 0013 (`SceneNode::Scene3D` rasterizer) and
//! ADR 0014 (`rust-motion-raytrace` path tracer), inspired by Blender's evaluated depsgraph state
//! (`source/blender/animrig/` + `depsgraph/`), Godot's `AnimationMixer` and Bevy's typed animation
//! graphs:
//!
//! - [`EvaluatedFrame`] holds **per-target** node transforms (`nodes: BTreeMap<String, NodeTransform>`),
//!   camera pose, and frame timing — never conflating object animations with camera fakes.
//! - [`compile_timeline_frame`] compiles high-level [`ActionVerb`] intents into real per-target
//!   world-space transforms (`translation`, `rotation_xyz_rad`, `scale`). Unknown targets fail
//!   explicitly with [`EvalError::UnknownTarget`] instead of silently doing nothing.
//! - [`EvaluatedSceneIr`] is the backend-neutral immutable snapshot that both rasterizer and
//!   path-tracing backends can consume for a given frame time.

use crate::math::{v3, Affine, V3};
use crate::render::Camera;
use crate::scene::Scene;
use crate::timeline::{ActionVerb, CameraMove, Timeline};
use std::collections::BTreeMap;
use std::f32::consts::TAU;
use thiserror::Error;

/// Errors returned while compiling or applying an animation timeline to a scene.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum EvalError {
    #[error("animation target `{target}` does not match any scene node (known: {available})")]
    UnknownTarget { target: String, available: String },
}

/// World-space delta transform evaluated for a single scene node at one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeTransform {
    pub translation: V3,
    pub rotation_xyz_rad: V3,
    pub scale: V3,
}

impl Default for NodeTransform {
    fn default() -> Self {
        Self {
            translation: V3::ZERO,
            rotation_xyz_rad: V3::ZERO,
            scale: V3::splat(1.0),
        }
    }
}

impl NodeTransform {
    /// Returns true when this transform is the identity transform within float tolerance.
    pub fn is_identity(&self) -> bool {
        self.translation.len() < 1e-6
            && self.rotation_xyz_rad.len() < 1e-6
            && (self.scale - V3::splat(1.0)).len() < 1e-6
    }

    /// Applies this delta transform around a base instance [`Affine`], preserving its local
    /// pivot (translation center) so `pulse`, `breathe`, `spin`, `sway` and `wobble` act directly
    /// on the object itself — updating shadows, occlusion and reflections accurately.
    pub fn apply_to(&self, base: Affine) -> Affine {
        let sx = self.scale.x.max(0.05);
        let sy = self.scale.y.max(0.05);
        let sz = self.scale.z.max(0.05);
        let (sxr, cxr) = (
            libm::sinf(self.rotation_xyz_rad.x),
            libm::cosf(self.rotation_xyz_rad.x),
        );
        let (syr, cyr) = (
            libm::sinf(self.rotation_xyz_rad.y),
            libm::cosf(self.rotation_xyz_rad.y),
        );
        let (szr, czr) = (
            libm::sinf(self.rotation_xyz_rad.z),
            libm::cosf(self.rotation_xyz_rad.z),
        );
        let rot = |p: V3| {
            let p = v3(p.x * sx, p.y * sy, p.z * sz);
            let p = v3(czr * p.x - szr * p.y, szr * p.x + czr * p.y, p.z);
            let p = v3(p.x, cxr * p.y - sxr * p.z, sxr * p.y + cxr * p.z);
            v3(cyr * p.x + syr * p.z, p.y, -syr * p.x + cyr * p.z)
        };
        Affine {
            c0: rot(base.c0),
            c1: rot(base.c1),
            c2: rot(base.c2),
            t: base.t + self.translation,
        }
    }
}

/// Backend-neutral camera pose snapshot for one evaluated frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraPose {
    pub eye: V3,
    pub target: V3,
    pub up: V3,
    pub fov_deg: f32,
    pub aperture: f32,
    pub focus: f32,
}

impl From<Camera> for CameraPose {
    fn from(c: Camera) -> Self {
        Self {
            eye: c.eye,
            target: c.target,
            up: c.up,
            fov_deg: c.fov,
            aperture: c.aperture,
            focus: c.focus,
        }
    }
}

impl From<CameraPose> for Camera {
    fn from(p: CameraPose) -> Self {
        Self {
            eye: p.eye,
            target: p.target,
            up: p.up,
            fov: p.fov_deg,
            aperture: p.aperture,
            focus: p.focus,
        }
    }
}

/// Backend-neutral evaluated material parameters (shared subset across rasterizer & path tracer).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialParams {
    pub base_color: V3,
    pub roughness: f32,
    pub f0: f32,
    pub emissive_rim: f32,
    pub sheen: f32,
    pub sss: f32,
}

/// Backend-neutral pose of one resolved scene node inside [`EvaluatedSceneIr`].
#[derive(Debug, Clone, PartialEq)]
pub struct NodePose {
    pub name: String,
    pub mesh_index: usize,
    pub transform: Affine,
    pub primary_material: Option<MaterialParams>,
}

/// Immutable per-frame snapshot shared between rasterization (ADR 0013) and path tracing
/// (ADR 0014) backends.
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluatedSceneIr {
    pub frame: u32,
    pub total_frames: u32,
    pub time_s: f32,
    pub camera: CameraPose,
    pub nodes: Vec<NodePose>,
}

impl EvaluatedSceneIr {
    /// Captures a backend-neutral snapshot from a path-tracer [`Scene`] and [`Camera`].
    pub fn from_raytrace_scene(
        scene: &Scene,
        camera: Camera,
        frame: u32,
        total_frames: u32,
        time_s: f32,
    ) -> Self {
        let nodes = scene
            .instances
            .iter()
            .map(|inst| NodePose {
                name: inst.name.clone(),
                mesh_index: inst.mesh,
                transform: inst.to_world,
                primary_material: inst.materials.first().map(|m| MaterialParams {
                    base_color: m.base,
                    roughness: m.roughness,
                    f0: m.f0,
                    emissive_rim: m.glow,
                    sheen: m.sheen,
                    sss: m.sss,
                }),
            })
            .collect();
        Self {
            frame,
            total_frames,
            time_s,
            camera: CameraPose::from(camera),
            nodes,
        }
    }
}

/// Per-target evaluated animation state for one frame.
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluatedFrame {
    pub frame: u32,
    pub total_frames: u32,
    pub u: f32,
    pub time_s: f32,
    pub camera: CameraPose,
    /// Per-instance world-space delta transforms keyed by instance name.
    pub nodes: BTreeMap<String, NodeTransform>,
}

fn target_matches_name(target: &str, node_name: &str) -> bool {
    target == node_name
        || node_name
            .strip_prefix(target)
            .is_some_and(|rest| rest.starts_with('_'))
}

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Validates that every action target in `timeline` matches `"all"`, `"*"`, `"camera"`, or at
/// least one named node in `node_names`.
pub fn validate_timeline_targets(
    timeline: &Timeline,
    node_names: &[&str],
) -> Result<(), EvalError> {
    for shot in &timeline.shots {
        for action in &shot.actions {
            let t = action.target.as_str();
            if matches!(t, "all" | "*" | "camera") {
                continue;
            }
            if !node_names.iter().any(|n| target_matches_name(t, n)) {
                let mut known = vec!["all", "camera"];
                known.extend_from_slice(node_names);
                known.truncate(12);
                return Err(EvalError::UnknownTarget {
                    target: t.to_string(),
                    available: known.join(", "),
                });
            }
        }
    }
    Ok(())
}

/// Compiles a [`Timeline`] at `frame` into a true per-target [`EvaluatedFrame`].
///
/// Camera moves adjust `camera`; object actions (`spin`, `bob`, `sway`, `pulse`, `wobble`,
/// `float`, `breathe`) emit real world-space [`NodeTransform`] deltas on matching scene nodes
/// instead of faking motion with the camera.
pub fn compile_timeline_frame(
    timeline: &Timeline,
    frame: u32,
    base_camera: Camera,
    node_names: &[&str],
) -> Result<EvaluatedFrame, EvalError> {
    compile_timeline_at(timeline, f64::from(frame), base_camera, node_names)
}

/// [`compile_timeline_frame`] for a time between frames, which motion blur is traced at: 1.5 is
/// half way from frame 1 to frame 2.
pub fn compile_timeline_at(
    timeline: &Timeline,
    frame: f64,
    base_camera: Camera,
    node_names: &[&str],
) -> Result<EvaluatedFrame, EvalError> {
    validate_timeline_targets(timeline, node_names)?;

    let (u, t) = timeline.sample_time_at(frame);
    let mut cam_around_deg = 0.0_f32;
    let mut cam_above_deg = 0.0_f32;
    let mut cam_dist_scale = 1.0_f32;
    let mut nodes: BTreeMap<String, NodeTransform> = BTreeMap::new();

    for shot in &timeline.shots {
        if t < shot.from || (t >= shot.to && !(shot.to >= timeline.duration && t <= shot.to)) {
            continue;
        }
        let span = (shot.to - shot.from).max(1e-6);
        let local_u = if timeline.loop_seamless {
            ((t - shot.from) / span).clamp(0.0, 1.0) as f32
        } else {
            smoothstep(((t - shot.from) / span).clamp(0.0, 1.0) as f32)
        };
        let phase = local_u * TAU;

        if let Some(cam) = shot.camera {
            match cam.kind {
                CameraMove::Static => {}
                CameraMove::Orbit => cam_around_deg += cam.amount * local_u,
                CameraMove::PushIn => {
                    let k = if timeline.loop_seamless {
                        0.5 - 0.5 * libm::cosf(phase)
                    } else {
                        local_u
                    };
                    cam_dist_scale *= (1.0 - cam.amount * k).max(0.25);
                }
                CameraMove::PullOut => {
                    let k = if timeline.loop_seamless {
                        0.5 - 0.5 * libm::cosf(phase)
                    } else {
                        local_u
                    };
                    cam_dist_scale *= (1.0 + cam.amount * k).max(0.25);
                }
                CameraMove::TiltSweep => {
                    let k = if timeline.loop_seamless {
                        libm::sinf(phase)
                    } else {
                        local_u * 2.0 - 1.0
                    };
                    cam_above_deg += cam.amount * k;
                }
                CameraMove::Sway => {
                    cam_around_deg += cam.amount * libm::sinf(phase);
                    cam_above_deg += cam.amount * 0.25 * libm::sinf(phase * 2.0);
                }
            }
        }

        for action in &shot.actions {
            let c = action.cycles.max(1) as f32;
            let a_phase = local_u * c * TAU;
            if action.target == "camera" {
                match action.verb {
                    ActionVerb::Spin => cam_around_deg += action.amount * local_u * c,
                    ActionVerb::Sway => cam_around_deg += action.amount * libm::sinf(a_phase),
                    ActionVerb::Bob | ActionVerb::Float => {
                        cam_above_deg += action.amount * 15.0 * libm::sinf(a_phase);
                    }
                    ActionVerb::Pulse => {
                        cam_dist_scale *= (1.0 - action.amount * libm::sinf(a_phase)).max(0.25);
                    }
                    ActionVerb::Breathe => {
                        cam_dist_scale *=
                            (1.0 - action.amount * (0.5 - 0.5 * libm::cosf(a_phase))).max(0.25);
                    }
                    ActionVerb::Wobble => {
                        cam_above_deg += action.amount * 6.0 * libm::sinf(a_phase);
                    }
                }
                continue;
            }

            let apply_all = matches!(action.target.as_str(), "all" | "*");
            for &name in node_names {
                if !apply_all && !target_matches_name(&action.target, name) {
                    continue;
                }
                let entry = nodes.entry(name.to_string()).or_default();
                match action.verb {
                    ActionVerb::Spin => {
                        entry.rotation_xyz_rad.z += (action.amount * local_u * c).to_radians();
                    }
                    ActionVerb::Bob => {
                        entry.translation.y += action.amount * libm::sinf(a_phase);
                    }
                    ActionVerb::Sway => {
                        entry.rotation_xyz_rad.z +=
                            (action.amount * libm::sinf(a_phase)).to_radians();
                    }
                    ActionVerb::Pulse => {
                        let s = (1.0 + action.amount * libm::sinf(a_phase)).max(0.25);
                        entry.scale *= s;
                    }
                    ActionVerb::Wobble => {
                        let a = action.amount.abs() * 0.35;
                        entry.rotation_xyz_rad.x += a * libm::sinf(a_phase);
                        entry.rotation_xyz_rad.y += a * libm::cosf(a_phase);
                    }
                    ActionVerb::Float => {
                        entry.translation.z += action.amount * libm::sinf(a_phase);
                    }
                    ActionVerb::Breathe => {
                        let s = (1.0 + action.amount * (0.5 - 0.5 * libm::cosf(a_phase))).max(0.25);
                        entry.scale *= s;
                    }
                }
            }
        }
    }

    // Apply camera move only.
    let offset = base_camera.eye - base_camera.target;
    let dist = offset.len().max(1e-4);
    let base_around = libm::atan2f(offset.x, offset.z);
    let base_above = libm::asinf((offset.y / dist).clamp(-1.0, 1.0));
    // A move brings the camera no closer than 0.5 and tilts it no further than 1.35 radians,
    // unless it starts there: a small scene and a top view keep their framing.
    let closest = if dist >= 0.5 { 0.5 } else { dist * 0.25 };
    let new_dist = (dist * cam_dist_scale.max(0.25)).max(closest);
    let new_around = base_around + cam_around_deg.to_radians();
    let tilt = base_above.abs().max(1.35);
    let new_above = (base_above + cam_above_deg.to_radians()).clamp(-tilt, tilt);
    let (sa, ca) = (libm::sinf(new_around), libm::cosf(new_around));
    let (se, ce) = (libm::sinf(new_above), libm::cosf(new_above));
    let mut camera = CameraPose::from(base_camera);
    camera.eye = camera.target + v3(sa * ce * new_dist, se * new_dist, ca * ce * new_dist);
    camera.focus = new_dist;
    // The camera turns about the vertical as a whole. Without its up direction turning too, a
    // view from straight above would not change.
    let turn = cam_around_deg.to_radians();
    let (st, ct) = (libm::sinf(turn), libm::cosf(turn));
    let up = camera.up;
    camera.up = v3(up.x * ct + up.z * st, up.y, up.z * ct - up.x * st);

    Ok(EvaluatedFrame {
        frame: frame.max(0.0) as u32,
        total_frames: timeline.frame_count(),
        u: u as f32,
        time_s: t as f32,
        camera,
        nodes,
    })
}

/// Applies per-node world-space transforms from `frame` onto `scene` starting from
/// `base_transforms`, rebuilding the lightweight TLAS once only when at least one node moved.
pub fn apply_evaluated_nodes(
    scene: &mut Scene,
    base_transforms: &[Affine],
    frame: &EvaluatedFrame,
) -> usize {
    let mut updates = Vec::new();
    for (idx, inst) in scene.instances.iter().enumerate() {
        let Some(&base) = base_transforms.get(idx) else {
            continue;
        };
        if let Some(delta) = frame.nodes.get(&inst.name) {
            if !delta.is_identity() {
                updates.push((idx, delta.apply_to(base)));
                continue;
            }
        }
        // Reset back to base transform if previously moved.
        updates.push((idx, base));
    }
    let moved = frame.nodes.values().filter(|d| !d.is_identity()).count();
    scene.set_instance_transforms(&updates);
    moved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::art;
    use crate::timeline::{Action, Shot};

    #[test]
    fn targeted_object_action_moves_only_target_and_keeps_camera_still() {
        let mut scene = art::hearts().scene;
        let base_cam = art::hearts().camera;
        let base_xforms: Vec<Affine> = scene.instances.iter().map(|i| i.to_world).collect();
        let names_owned: Vec<String> = scene
            .instance_names()
            .iter()
            .map(|s| s.to_string())
            .collect();
        let names: Vec<&str> = names_owned.iter().map(String::as_str).collect();
        assert!(names.len() >= 2);

        let tl = Timeline {
            duration: 2.0,
            fps: 10.0,
            loop_seamless: true,
            shots: vec![Shot {
                from: 0.0,
                to: 2.0,
                camera: None,
                actions: vec![Action {
                    target: names[0].to_string(),
                    verb: ActionVerb::Pulse,
                    amount: 0.25,
                    cycles: 1,
                }],
            }],
        };

        // At quarter phase sin(pi/2) = 1.0 -> target scales by 1.25x, others unchanged, camera still.
        let frame = compile_timeline_frame(&tl, 5, base_cam, &names).expect("compile");
        assert!((frame.camera.eye - base_cam.eye).len() < 1e-5);
        assert!(frame.nodes.contains_key(names[0]));
        assert!(!frame.nodes.contains_key(names[1]));

        let moved = apply_evaluated_nodes(&mut scene, &base_xforms, &frame);
        assert_eq!(moved, 1);
        assert!(
            (scene.instances[0].to_world.c0.len() - base_xforms[0].c0.len() * 1.25).abs() < 1e-4
        );
        assert!((scene.instances[1].to_world.c0.len() - base_xforms[1].c0.len()).abs() < 1e-5);

        let ir = EvaluatedSceneIr::from_raytrace_scene(&scene, frame.camera.into(), 5, 20, 0.5);
        assert_eq!(ir.nodes.len(), scene.instance_count());
    }

    #[test]
    fn unknown_target_is_rejected_with_typed_error() {
        let tl = Timeline {
            duration: 1.0,
            fps: 10.0,
            loop_seamless: true,
            shots: vec![Shot {
                from: 0.0,
                to: 1.0,
                camera: None,
                actions: vec![Action {
                    target: "nonexistent_prop".to_string(),
                    verb: ActionVerb::Bob,
                    amount: 0.2,
                    cycles: 1,
                }],
            }],
        };
        let err =
            compile_timeline_frame(&tl, 0, art::hearts().camera, &["hearts", "quill"]).unwrap_err();
        assert!(matches!(err, EvalError::UnknownTarget { .. }));
    }
}
