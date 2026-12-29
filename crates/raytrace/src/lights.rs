//! Local lights: directional, point, spot and rectangular area lights.
//!
//! Each light is sampled directly from every surface point (next-event estimation). Area lights
//! are also found by the rays that bounce off surfaces, so the two are combined by multiple
//! importance sampling; the others have no size a ray could hit. No light blocks other light,
//! and none is seen by the camera itself.

use crate::math::{basis, v3, PI, V3};

/// How the light of a point or spot light weakens with distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Falloff {
    /// Physical inverse square, optionally brought to zero at `range`, as in
    /// `KHR_lights_punctual`. A spot cone fades with the square of its ramp.
    InverseSquare { range: Option<f32> },
    /// `(1 - distance / range)^decay`, the falloff of `Scene3D` lights. A spot cone fades
    /// linearly.
    Ranged { range: f32, decay: f32 },
}

impl Falloff {
    /// The factor on the light's intensity at `distance`.
    pub fn at(self, distance: f32) -> f32 {
        match self {
            Falloff::InverseSquare { range } => {
                let window = match range {
                    Some(r) if r > 0.0 => {
                        let q = (distance / r) * (distance / r);
                        (1.0 - q * q).clamp(0.0, 1.0)
                    }
                    _ => 1.0,
                };
                window / (distance * distance).max(1e-6)
            }
            Falloff::Ranged { range, decay } => {
                if range <= 0.0 || distance >= range {
                    0.0
                } else {
                    libm::powf(1.0 - distance / range, decay)
                }
            }
        }
    }
}

/// A light in the scene. Colours are linear.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Light {
    /// Parallel light such as the sun.
    Directional {
        /// Unit vector from the scene toward the light.
        toward: V3,
        /// Irradiance on a surface facing the light.
        irradiance: V3,
        /// Angular radius in radians; above zero it softens shadows.
        angle: f32,
    },
    Point {
        position: V3,
        /// Irradiance at distance one (before any ranged falloff).
        intensity: V3,
        /// Radius of the emitter; above zero it softens shadows.
        radius: f32,
        falloff: Falloff,
    },
    Spot {
        position: V3,
        /// Unit vector the light points along.
        direction: V3,
        intensity: V3,
        radius: f32,
        falloff: Falloff,
        /// Cosine of the half angle inside which the cone is at full strength.
        cos_inner: f32,
        /// Cosine of the half angle outside which there is no light.
        cos_outer: f32,
    },
    /// A rectangle emitting from the side that `half_u × half_v` points to.
    Area {
        center: V3,
        half_u: V3,
        half_v: V3,
        /// Radiance of the emitting surface.
        radiance: V3,
    },
}

/// A direction toward a light, drawn from a surface point.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LightSample {
    pub dir: V3,
    /// Distance a shadow ray has to be clear for.
    pub distance: f32,
    /// Incoming light. Multiply by the BSDF times cosine to get the outgoing radiance.
    pub value: V3,
    /// Solid-angle density, for lights that bounced rays can also find.
    pub pdf: Option<f32>,
}

fn disk(center: V3, axis: V3, radius: f32, u1: f32, u2: f32) -> V3 {
    let (t, b) = basis(axis);
    let r = radius * u1.sqrt();
    let phi = 2.0 * PI * u2;
    center + t * (r * libm::cosf(phi)) + b * (r * libm::sinf(phi))
}

/// The direction and distance from `p` to a point of a spherical emitter, and the distance to its
/// centre.
fn toward_emitter(p: V3, center: V3, radius: f32, u: (f32, f32)) -> Option<(V3, f32, f32)> {
    let to_center = center - p;
    let center_distance = to_center.len();
    if center_distance <= 1e-6 {
        return None;
    }
    let target = if radius > 0.0 {
        disk(
            center,
            to_center * (1.0 / center_distance),
            radius,
            u.0,
            u.1,
        )
    } else {
        center
    };
    let to = target - p;
    let distance = to.len();
    if distance <= 1e-6 {
        return None;
    }
    Some((to * (1.0 / distance), distance, center_distance))
}

impl Light {
    /// Whether a ray can run into the light, which then shares the work of finding it with
    /// [`Light::sample`].
    pub(crate) fn hittable(&self) -> bool {
        matches!(self, Light::Area { .. })
    }

    /// Whether [`Light::sample`] uses its random numbers.
    pub(crate) fn needs_random(&self) -> bool {
        match self {
            Light::Directional { angle, .. } => *angle > 0.0,
            Light::Point { radius, .. } | Light::Spot { radius, .. } => *radius > 0.0,
            Light::Area { .. } => true,
        }
    }

    /// Samples the light as seen from `p`. `None` when it cannot reach `p`.
    pub(crate) fn sample(&self, p: V3, u: (f32, f32)) -> Option<LightSample> {
        match *self {
            Light::Directional {
                toward,
                irradiance,
                angle,
            } => {
                let dir = if angle > 0.0 {
                    let cos_t = 1.0 - u.0 * (1.0 - libm::cosf(angle));
                    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
                    let phi = 2.0 * PI * u.1;
                    let (t, b) = basis(toward);
                    t * (sin_t * libm::cosf(phi)) + b * (sin_t * libm::sinf(phi)) + toward * cos_t
                } else {
                    toward
                };
                Some(LightSample {
                    dir: dir.norm(),
                    distance: f32::MAX,
                    value: irradiance,
                    pdf: None,
                })
            }
            Light::Point {
                position,
                intensity,
                radius,
                falloff,
            } => {
                let (dir, distance, center_distance) = toward_emitter(p, position, radius, u)?;
                let value = intensity * falloff.at(center_distance);
                (value.max_comp() > 0.0).then_some(LightSample {
                    dir,
                    distance,
                    value,
                    pdf: None,
                })
            }
            Light::Spot {
                position,
                direction,
                intensity,
                radius,
                falloff,
                cos_inner,
                cos_outer,
            } => {
                let (dir, distance, center_distance) = toward_emitter(p, position, radius, u)?;
                let cos_angle = -dir.dot(direction);
                if cos_angle < cos_outer {
                    return None;
                }
                let mut cone = if cos_inner > cos_outer {
                    ((cos_angle - cos_outer) / (cos_inner - cos_outer)).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                if matches!(falloff, Falloff::InverseSquare { .. }) {
                    cone *= cone;
                }
                let value = intensity * (falloff.at(center_distance) * cone);
                (value.max_comp() > 0.0).then_some(LightSample {
                    dir,
                    distance,
                    value,
                    pdf: None,
                })
            }
            Light::Area {
                center,
                half_u,
                half_v,
                radiance,
            } => {
                let target = center + half_u * (2.0 * u.0 - 1.0) + half_v * (2.0 * u.1 - 1.0);
                let to = target - p;
                let distance = to.len();
                if distance <= 1e-6 {
                    return None;
                }
                let dir = to * (1.0 / distance);
                let cross = half_u.cross(half_v);
                let area = 4.0 * cross.len();
                if area <= 0.0 {
                    return None;
                }
                let cos_light = -dir.dot(cross.norm());
                if cos_light <= 1e-6 {
                    return None;
                }
                let pdf = distance * distance / (area * cos_light);
                Some(LightSample {
                    dir,
                    // Stop short of the light's own plane.
                    distance: distance * 0.999,
                    value: radiance * (1.0 / pdf),
                    pdf: Some(pdf),
                })
            }
        }
    }

    /// Where the ray `o + t d` meets the emitting side of an area light: distance, radiance and
    /// the density [`Light::sample`] would have had for this direction.
    pub(crate) fn hit(&self, o: V3, d: V3) -> Option<(f32, V3, f32)> {
        let Light::Area {
            center,
            half_u,
            half_v,
            radiance,
        } = *self
        else {
            return None;
        };
        let cross = half_u.cross(half_v);
        let area = 4.0 * cross.len();
        if area <= 0.0 {
            return None;
        }
        let n = cross.norm();
        let cos_light = -d.dot(n);
        if cos_light <= 1e-6 {
            return None;
        }
        let t = (o - center).dot(n) / cos_light;
        if t <= 1e-4 {
            return None;
        }
        // Coordinates of the hit in the rectangle's own axes, which need not be orthogonal.
        let q = o + d * t - center;
        let denom = cross.dot(cross);
        let a = q.cross(half_v).dot(cross) / denom;
        let b = half_u.cross(q).dot(cross) / denom;
        if a.abs() > 1.0 || b.abs() > 1.0 {
            return None;
        }
        Some((t, radiance, t * t / (area * cos_light)))
    }

    /// A stable list of the numbers that define the light, for change detection and GPU upload.
    pub(crate) fn words(&self) -> [f32; 16] {
        let mut w = [0.0f32; 16];
        let mut put = |at: usize, v: V3| {
            w[at] = v.x;
            w[at + 1] = v.y;
            w[at + 2] = v.z;
        };
        let falloff_words = |f: Falloff| match f {
            Falloff::InverseSquare { range } => (0.0, range.unwrap_or(0.0), 0.0),
            Falloff::Ranged { range, decay } => (1.0, range, decay),
        };
        match *self {
            Light::Directional {
                toward,
                irradiance,
                angle,
            } => {
                put(0, toward);
                put(4, irradiance);
                w[3] = 0.0;
                w[7] = angle;
            }
            Light::Point {
                position,
                intensity,
                radius,
                falloff,
            } => {
                put(0, position);
                put(4, intensity);
                let (model, range, decay) = falloff_words(falloff);
                w[3] = 1.0;
                w[7] = radius;
                w[12] = model;
                w[13] = range;
                w[14] = decay;
            }
            Light::Spot {
                position,
                direction,
                intensity,
                radius,
                falloff,
                cos_inner,
                cos_outer,
            } => {
                put(0, position);
                put(4, intensity);
                put(8, direction);
                let (model, range, decay) = falloff_words(falloff);
                w[3] = 2.0;
                w[7] = radius;
                w[11] = cos_inner;
                w[15] = cos_outer;
                w[12] = model;
                w[13] = range;
                w[14] = decay;
            }
            Light::Area {
                center,
                half_u,
                half_v,
                radiance,
            } => {
                put(0, center);
                put(4, radiance);
                put(8, half_u);
                put(12, half_v);
                w[3] = 3.0;
            }
        }
        w
    }

    /// An area light facing from `center` toward `target`.
    pub fn facing(center: V3, target: V3, width: f32, height: f32, radiance: V3) -> Light {
        let n = (target - center).norm();
        let up = if n.z.abs() < 0.99 {
            v3(0.0, 0.0, 1.0)
        } else {
            v3(0.0, 1.0, 0.0)
        };
        let u = up.cross(n).norm();
        let v = n.cross(u);
        Light::Area {
            center,
            half_u: u * (width * 0.5),
            half_v: v * (height * 0.5),
            radiance,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falloff_models_match_their_definitions() {
        let physical = Falloff::InverseSquare { range: None };
        assert!((physical.at(2.0) - 0.25).abs() < 1e-6);
        let windowed = Falloff::InverseSquare { range: Some(4.0) };
        assert!((windowed.at(2.0) - (1.0 - 0.0625) * 0.25).abs() < 1e-6);
        assert_eq!(windowed.at(4.0), 0.0);
        let ranged = Falloff::Ranged {
            range: 4.0,
            decay: 2.0,
        };
        assert!((ranged.at(1.0) - 0.5625).abs() < 1e-6);
        assert_eq!(ranged.at(5.0), 0.0);
    }

    #[test]
    fn an_area_light_hit_and_its_sample_report_the_same_density() {
        let light = Light::facing(v3(0.0, 0.0, 2.0), V3::ZERO, 1.0, 0.5, V3::splat(3.0));
        let p = v3(0.3, -0.2, 0.0);
        for u in [(0.1, 0.2), (0.5, 0.5), (0.9, 0.7)] {
            let s = light.sample(p, u).expect("faces the point");
            let (t, radiance, pdf) = light.hit(p, s.dir).expect("sampled direction hits");
            assert!((t - s.distance / 0.999).abs() < 1e-4);
            let sampled = s.pdf.expect("area lights have a density");
            assert!((pdf - sampled).abs() < 1e-3 * sampled, "{pdf} {sampled}");
            assert!((radiance.x - 3.0).abs() < 1e-6);
        }
        // The back of the light emits nothing.
        assert!(light.hit(v3(0.0, 0.0, 4.0), v3(0.0, 0.0, -1.0)).is_none());
        assert!(light.sample(v3(0.0, 0.0, 4.0), (0.5, 0.5)).is_none());
    }
}
