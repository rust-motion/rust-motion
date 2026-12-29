//! Animation timeline model shared by version 2 scene documents and CLI preset motion.
//!
//! Time is described with seconds, loop mode, shots, camera moves and action verbs — never raw
//! per-frame coordinates or keyframe matrices.

use std::f32::consts::TAU;

/// Default frame rate when omitted.
pub const DEFAULT_FPS: f64 = 30.0;
/// Largest timeline duration accepted, in seconds.
pub const MAX_DURATION_SECS: f64 = 600.0;
/// Largest frame rate accepted.
pub const MAX_FPS: f64 = 120.0;

/// Built-in camera motion verbs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CameraMove {
    #[default]
    Static,
    Orbit,
    PushIn,
    PullOut,
    TiltSweep,
    Sway,
}

impl CameraMove {
    pub fn name(self) -> &'static str {
        match self {
            CameraMove::Static => "static",
            CameraMove::Orbit => "orbit",
            CameraMove::PushIn => "push_in",
            CameraMove::PullOut => "pull_out",
            CameraMove::TiltSweep => "tilt_sweep",
            CameraMove::Sway => "sway",
        }
    }

    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "static" | "none" => Some(CameraMove::Static),
            "orbit" | "turntable" => Some(CameraMove::Orbit),
            "push_in" | "push-in" => Some(CameraMove::PushIn),
            "pull_out" | "pull-out" => Some(CameraMove::PullOut),
            "tilt_sweep" | "tilt-sweep" => Some(CameraMove::TiltSweep),
            "sway" => Some(CameraMove::Sway),
            _ => None,
        }
    }

    pub fn default_amount(self) -> f32 {
        match self {
            CameraMove::Static => 0.0,
            CameraMove::Orbit => 360.0,
            CameraMove::PushIn => 0.28,
            CameraMove::PullOut => 0.28,
            CameraMove::TiltSweep => 12.0,
            CameraMove::Sway => 10.0,
        }
    }

    pub const KNOWN: &'static [&'static str] = &[
        "static",
        "orbit",
        "push_in",
        "pull_out",
        "tilt_sweep",
        "sway",
    ];
}

/// Built-in object action verbs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionVerb {
    Spin,
    Bob,
    Sway,
    Pulse,
    Wobble,
    Float,
    Breathe,
}

impl ActionVerb {
    pub fn name(self) -> &'static str {
        match self {
            ActionVerb::Spin => "spin",
            ActionVerb::Bob => "bob",
            ActionVerb::Sway => "sway",
            ActionVerb::Pulse => "pulse",
            ActionVerb::Wobble => "wobble",
            ActionVerb::Float => "float",
            ActionVerb::Breathe => "breathe",
        }
    }

    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "spin" => Some(ActionVerb::Spin),
            "bob" => Some(ActionVerb::Bob),
            "sway" => Some(ActionVerb::Sway),
            "pulse" => Some(ActionVerb::Pulse),
            "wobble" => Some(ActionVerb::Wobble),
            "float" => Some(ActionVerb::Float),
            "breathe" => Some(ActionVerb::Breathe),
            _ => None,
        }
    }

    pub fn default_amount(self) -> f32 {
        match self {
            ActionVerb::Spin => 360.0,
            ActionVerb::Bob => 0.14,
            ActionVerb::Sway => 8.0,
            ActionVerb::Pulse => 0.08,
            ActionVerb::Wobble => 0.45,
            ActionVerb::Float => 0.18,
            ActionVerb::Breathe => 0.05,
        }
    }

    pub const KNOWN: &'static [&'static str] =
        &["spin", "bob", "sway", "pulse", "wobble", "float", "breathe"];
}

/// A camera move within a shot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraMotion {
    pub kind: CameraMove,
    pub amount: f32,
}

impl Default for CameraMotion {
    fn default() -> Self {
        Self {
            kind: CameraMove::Static,
            amount: 0.0,
        }
    }
}

/// One object action within a shot.
#[derive(Debug, Clone, PartialEq)]
pub struct Action {
    pub target: String,
    pub verb: ActionVerb,
    pub amount: f32,
    pub cycles: u32,
}

/// One time segment of a timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    pub from: f64,
    pub to: f64,
    pub camera: Option<CameraMotion>,
    pub actions: Vec<Action>,
}

/// A parsed animation timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct Timeline {
    pub duration: f64,
    pub fps: f64,
    pub loop_seamless: bool,
    pub shots: Vec<Shot>,
}

impl Timeline {
    /// Total frame count (`round(duration * fps)`, at least 1).
    pub fn frame_count(&self) -> u32 {
        ((self.duration * self.fps).round() as u32).max(1)
    }

    /// Evaluates the normalized time (`0..1`) and seconds for `frame`.
    pub fn sample_time(&self, frame: u32) -> (f64, f64) {
        self.sample_time_at(f64::from(frame))
    }

    /// [`Timeline::sample_time`] for a time between frames: 1.5 is half way from frame 1 to
    /// frame 2. A seamless loop goes round past its end; any other timeline stops at its last
    /// frame.
    pub fn sample_time_at(&self, frame: f64) -> (f64, f64) {
        let total = self.frame_count();
        if total <= 1 {
            return (0.0, 0.0);
        }
        let u = if self.loop_seamless {
            frame.rem_euclid(f64::from(total)) / f64::from(total)
        } else {
            frame.clamp(0.0, f64::from(total - 1)) / f64::from(total - 1)
        };
        (u, u * self.duration)
    }

    /// `position`, a time between frames, held before the first cut after `frame`. Where a shot
    /// starts or ends the camera and the nodes jump, and a shutter that opened with the frame
    /// does not reach past that.
    pub fn before_next_cut(&self, frame: u32, position: f64) -> f64 {
        let total = self.frame_count();
        let (_, now) = self.sample_time(frame);
        let cut = self
            .shots
            .iter()
            .flat_map(|shot| [shot.from, shot.to])
            .filter(|&at| at > now && at < self.duration)
            .fold(f64::INFINITY, f64::min);
        if total <= 1 || !cut.is_finite() {
            return position;
        }
        let span = if self.loop_seamless { total } else { total - 1 };
        let last = cut / self.duration * f64::from(span) - 1e-6;
        position.min(last.max(f64::from(frame)))
    }

    /// Evaluates the combined camera and motion state at `frame`.
    pub fn evaluate(&self, frame: u32) -> FrameState {
        let (u, t) = self.sample_time(frame);
        let mut state = FrameState {
            frame,
            total_frames: self.frame_count(),
            u: u as f32,
            time_s: t as f32,
            loop_seamless: self.loop_seamless,
            cam_around_deg: 0.0,
            cam_above_deg: 0.0,
            cam_dist_scale: 1.0,
            spin_deg: 0.0,
            bob_y: 0.0,
            sway_deg: 0.0,
            scale: 1.0,
            wobble_amp: 0.0,
            wobble_phase: 0.0,
            float_amp: 0.0,
            float_phase: 0.0,
        };

        for shot in &self.shots {
            if t < shot.from || (t >= shot.to && !(shot.to >= self.duration && t <= shot.to)) {
                continue;
            }
            let span = (shot.to - shot.from).max(1e-6);
            let local_u = if self.loop_seamless {
                ((t - shot.from) / span).clamp(0.0, 1.0) as f32
            } else {
                smoothstep(((t - shot.from) / span).clamp(0.0, 1.0) as f32)
            };
            let phase = local_u * TAU;

            if let Some(cam) = shot.camera {
                match cam.kind {
                    CameraMove::Static => {}
                    CameraMove::Orbit => {
                        state.cam_around_deg += cam.amount * local_u;
                    }
                    CameraMove::PushIn => {
                        let k = if self.loop_seamless {
                            0.5 - 0.5 * phase.cos()
                        } else {
                            local_u
                        };
                        state.cam_dist_scale *= (1.0 - cam.amount * k).max(0.25);
                    }
                    CameraMove::PullOut => {
                        let k = if self.loop_seamless {
                            0.5 - 0.5 * phase.cos()
                        } else {
                            local_u
                        };
                        state.cam_dist_scale *= (1.0 + cam.amount * k).max(0.25);
                    }
                    CameraMove::TiltSweep => {
                        let k = if self.loop_seamless {
                            phase.sin()
                        } else {
                            local_u * 2.0 - 1.0
                        };
                        state.cam_above_deg += cam.amount * k;
                    }
                    CameraMove::Sway => {
                        state.cam_around_deg += cam.amount * phase.sin();
                        state.cam_above_deg += cam.amount * 0.25 * (phase * 2.0).sin();
                    }
                }
            }

            for action in &shot.actions {
                let c = action.cycles.max(1) as f32;
                let a_phase = local_u * c * TAU;
                match action.verb {
                    ActionVerb::Spin => {
                        state.spin_deg += action.amount * local_u * c;
                    }
                    ActionVerb::Bob => {
                        state.bob_y += action.amount * a_phase.sin();
                    }
                    ActionVerb::Sway => {
                        state.sway_deg += action.amount * a_phase.sin();
                    }
                    ActionVerb::Pulse => {
                        state.scale *= (1.0 + action.amount * a_phase.sin()).max(0.25);
                    }
                    ActionVerb::Wobble => {
                        state.wobble_amp = state.wobble_amp.max(action.amount.abs());
                        state.wobble_phase = a_phase;
                    }
                    ActionVerb::Float => {
                        state.float_amp = state.float_amp.max(action.amount.abs());
                        state.float_phase = a_phase;
                    }
                    ActionVerb::Breathe => {
                        state.scale *=
                            (1.0 + action.amount * (0.5 - 0.5 * a_phase.cos())).max(0.25);
                    }
                }
            }
        }
        state
    }
}

/// Evaluated motion modifiers for one animation frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameState {
    pub frame: u32,
    pub total_frames: u32,
    pub u: f32,
    pub time_s: f32,
    pub loop_seamless: bool,
    pub cam_around_deg: f32,
    pub cam_above_deg: f32,
    pub cam_dist_scale: f32,
    pub spin_deg: f32,
    pub bob_y: f32,
    pub sway_deg: f32,
    pub scale: f32,
    pub wobble_amp: f32,
    pub wobble_phase: f32,
    pub float_amp: f32,
    pub float_phase: f32,
}

impl Default for FrameState {
    fn default() -> Self {
        Self {
            frame: 0,
            total_frames: 1,
            u: 0.0,
            time_s: 0.0,
            loop_seamless: true,
            cam_around_deg: 0.0,
            cam_above_deg: 0.0,
            cam_dist_scale: 1.0,
            spin_deg: 0.0,
            bob_y: 0.0,
            sway_deg: 0.0,
            scale: 1.0,
            wobble_amp: 0.0,
            wobble_phase: 0.0,
            float_amp: 0.0,
            float_phase: 0.0,
        }
    }
}

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seamless_loop_wraps_smoothly_and_repeats_phase() {
        let timeline = Timeline {
            duration: 2.0,
            fps: 10.0,
            loop_seamless: true,
            shots: vec![Shot {
                from: 0.0,
                to: 2.0,
                camera: Some(CameraMotion {
                    kind: CameraMove::Orbit,
                    amount: 360.0,
                }),
                actions: vec![Action {
                    target: "all".to_string(),
                    verb: ActionVerb::Bob,
                    amount: 0.2,
                    cycles: 1,
                }],
            }],
        };
        assert_eq!(timeline.frame_count(), 20);
        let f0 = timeline.evaluate(0);
        let f10 = timeline.evaluate(10);
        let f20 = timeline.evaluate(20);
        assert_eq!(f0.cam_around_deg, 0.0);
        assert!((f10.cam_around_deg - 180.0).abs() < 1e-4);
        assert_eq!(f20.cam_around_deg, 0.0);
        assert!((f0.bob_y - f20.bob_y).abs() < 1e-6);
    }

    #[test]
    fn camera_and_action_words_round_trip() {
        for word in CameraMove::KNOWN {
            assert_eq!(CameraMove::parse(word).unwrap().name(), *word);
        }
        for word in ActionVerb::KNOWN {
            assert_eq!(ActionVerb::parse(word).unwrap().name(), *word);
        }
    }

    #[test]
    fn every_action_verb_moves_cpu_camera_state() {
        let base_cam = crate::Camera {
            eye: crate::v3(0.0, 0.0, 15.0),
            target: crate::v3(0.0, 0.0, 0.0),
            up: crate::v3(0.0, 1.0, 0.0),
            fov: 21.0,
            aperture: 0.0,
            focus: 15.0,
        };
        for word in ActionVerb::KNOWN {
            let verb = ActionVerb::parse(word).unwrap();
            let tl = Timeline {
                duration: 2.0,
                fps: 10.0,
                loop_seamless: true,
                shots: vec![Shot {
                    from: 0.0,
                    to: 2.0,
                    camera: None,
                    actions: vec![Action {
                        target: "all".to_string(),
                        verb,
                        amount: verb.default_amount(),
                        cycles: 1,
                    }],
                }],
            };
            let mut moved = false;
            for frame in 0..tl.frame_count() {
                let mut cam = base_cam;
                crate::apply_camera_frame_state(&mut cam, &tl.evaluate(frame));
                let delta = (cam.eye - base_cam.eye).len() + (cam.target - base_cam.target).len();
                if delta > 1e-3 {
                    moved = true;
                    break;
                }
            }
            assert!(moved, "ActionVerb::{verb:?} produced no CPU camera change");
        }
    }
}
