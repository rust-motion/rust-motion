//! Glass: the interface between two dielectrics.
//!
//! Exact unpolarized Fresnel reflectance and Snell refraction. The interface is rough in the
//! same way as the coat of an opaque surface, and the sampled direction is weighted as in
//! Walter et al., "Microfacet Models for Refraction through Rough Surfaces" (2007).

use crate::math::{v3, V3};
use crate::scene::{Hit, Material};

/// Glass solids that a ray can be inside of at once. A ray that enters a further one stays in
/// the medium that it was in.
const MAX_MEDIA: usize = 4;

/// The index of refraction of a material for red, green and blue, never below one. A
/// dispersive solid puts red and blue either side of `ior`, as `KHR_materials_dispersion`
/// does; a thin wall bends nothing and so disperses nothing.
pub(crate) fn indices(m: &Material) -> V3 {
    let spread = if m.thin_walled {
        0.0
    } else {
        (m.ior - 1.0).max(0.0) * 0.025 * m.dispersion.max(0.0)
    };
    v3(
        (m.ior - spread).max(1.0),
        m.ior.max(1.0),
        (m.ior + spread).max(1.0),
    )
}

#[derive(Debug, Clone, Copy, Default)]
struct Medium {
    solid: u32,
    ior: V3,
    absorption: V3,
}

/// `a / b`, channel by channel.
fn ratio(a: V3, b: V3) -> V3 {
    v3(a.x / b.x, a.y / b.y, a.z / b.z)
}

/// The glass solids that a ray is inside of, in the order it entered them. The one entered
/// last is what the ray travels through.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Media {
    list: [Medium; MAX_MEDIA],
    len: usize,
}

impl Media {
    fn innermost(&self) -> Option<&Medium> {
        self.list[..self.len].last()
    }

    /// The index of each colour that the ray travels in.
    pub(crate) fn ior(&self) -> V3 {
        self.innermost().map_or(V3::splat(1.0), |m| m.ior)
    }

    /// What the medium of the ray absorbs.
    pub(crate) fn sigma(&self) -> V3 {
        self.innermost().map_or(V3::ZERO, |m| m.absorption)
    }

    fn find(&self, solid: u32) -> Option<usize> {
        self.list[..self.len].iter().rposition(|m| m.solid == solid)
    }

    /// Whether the ray is inside `solid`, as far as it knows.
    pub(crate) fn holds(&self, solid: u32) -> bool {
        self.find(solid).is_some()
    }

    fn remove(&mut self, at: usize) {
        self.list.copy_within(at + 1..self.len, at);
        self.len -= 1;
    }

    /// What absorbs light on the way to `hit`. A ray that leaves a solid it never entered, as
    /// one from a camera inside it does, was in that solid.
    pub(crate) fn absorption(&self, hit: &Hit) -> V3 {
        let m = &hit.material;
        match self.innermost() {
            Some(medium) => medium.absorption,
            None if m.transmission > 0.0 && !m.thin_walled && !hit.front_face => m.absorption,
            None => V3::ZERO,
        }
    }

    /// The index on the side of `hit` that the ray arrives from over the index on the far side,
    /// for red, green and blue.
    pub(crate) fn eta(&self, hit: &Hit) -> V3 {
        let own = indices(&hit.material);
        if hit.material.thin_walled || hit.front_face {
            return ratio(self.ior(), own);
        }
        match self.find(hit.solid) {
            Some(at) => {
                let mut outside = *self;
                outside.remove(at);
                ratio(self.ior(), outside.ior())
            }
            None => ratio(own, self.ior()),
        }
    }

    /// Takes the ray through the interface at `hit`.
    pub(crate) fn cross(&mut self, hit: &Hit) {
        if hit.material.thin_walled {
            return;
        }
        if !hit.front_face {
            if let Some(at) = self.find(hit.solid) {
                self.remove(at);
            }
        } else if self.len < MAX_MEDIA {
            self.list[self.len] = Medium {
                solid: hit.solid,
                ior: indices(&hit.material),
                absorption: hit.material.absorption,
            };
            self.len += 1;
        }
    }
}

/// Reflectance of an interface for light meeting it at `cos_i` to the normal, where `eta` is the
/// index on the incident side divided by the index on the far side. It is 1 beyond the critical
/// angle.
pub(crate) fn fresnel(cos_i: f32, eta: f32) -> f32 {
    let c = cos_i.clamp(0.0, 1.0);
    let sin2_t = eta * eta * (1.0 - c * c);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let ct = (1.0 - sin2_t).sqrt();
    let rs = (eta * c - ct) / (eta * c + ct);
    let rp = (c - eta * ct) / (c + eta * ct);
    0.5 * (rs * rs + rp * rp)
}

/// Reflectance of a thin pane, counting the reflections between its two faces.
pub(crate) fn thin_pane_fresnel(single: f32) -> f32 {
    2.0 * single / (1.0 + single)
}

/// The mirror image of `v` about the micronormal `h`.
pub(crate) fn reflect(v: V3, h: V3) -> V3 {
    h * (2.0 * v.dot(h)) - v
}

/// The direction light takes through the interface. `v` points back along the incoming ray and
/// `h` is on its side of the surface. `None` means total internal reflection.
pub(crate) fn refract(v: V3, h: V3, eta: f32) -> Option<V3> {
    let c = v.dot(h);
    let sin2_t = eta * eta * (1.0 - c * c).max(0.0);
    if sin2_t >= 1.0 {
        return None;
    }
    let ct = (1.0 - sin2_t).sqrt();
    Some((h * (eta * c - ct) - v * eta).norm())
}

/// Mirrors a direction through the surface plane of the local frame, which is what two parallel
/// faces do to a reflected direction.
pub(crate) fn through_pane(r: V3) -> V3 {
    v3(r.x, r.y, -r.z)
}

/// Fraction of light left after `distance` inside a medium that absorbs `sigma` per metre.
pub(crate) fn absorb(sigma: V3, distance: f32) -> V3 {
    v3(
        libm::expf(-sigma.x * distance),
        libm::expf(-sigma.y * distance),
        libm::expf(-sigma.z * distance),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_incidence_reflectance_matches_the_closed_form() {
        for ior in [1.0f32, 1.33, 1.5, 2.42] {
            let expected = ((ior - 1.0) / (ior + 1.0)).powi(2);
            assert!((fresnel(1.0, 1.0 / ior) - expected).abs() < 1e-6, "{ior}");
            assert!((fresnel(1.0, ior) - expected).abs() < 1e-6, "{ior}");
        }
    }

    #[test]
    fn leaving_glass_beyond_the_critical_angle_reflects_everything() {
        // sin(critical) = 1 / 1.5, so cos(critical) is about 0.745.
        assert_eq!(fresnel(0.70, 1.5), 1.0);
        assert!(refract(v3(0.714, 0.0, 0.70), v3(0.0, 0.0, 1.0), 1.5).is_none());
        assert!(fresnel(0.80, 1.5) < 1.0);
    }

    #[test]
    fn refraction_obeys_snells_law() {
        let n = v3(0.0, 0.0, 1.0);
        let v = v3(0.6, 0.0, 0.8);
        let t = refract(v, n, 1.0 / 1.5).expect("enters glass");
        // sin(theta_t) = sin(theta_i) / 1.5, on the opposite side.
        assert!(
            (t.x + 0.4).abs() < 1e-6 && t.y.abs() < 1e-6 && t.z < 0.0,
            "{t:?}"
        );
        let straight = refract(v, n, 1.0).expect("no interface");
        assert!((straight + v).len() < 1e-6);
    }
}
