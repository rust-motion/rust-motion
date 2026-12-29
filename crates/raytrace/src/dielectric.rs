//! Glass: the interface between two dielectrics.
//!
//! Exact unpolarized Fresnel reflectance and Snell refraction. The interface is rough in the
//! same way as the coat of an opaque surface, and the sampled direction is weighted as in
//! Walter et al., "Microfacet Models for Refraction through Rough Surfaces" (2007).

use crate::math::{v3, V3};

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
