//! Volumetric light transport primitives inspired by Blender Cycles'
//! `intern/cycles/kernel/integrator/shade_volume.h`:
//!
//! - Henyey-Greenstein anisotropic phase function
//! - Equiangular importance sampling along a ray segment near a point/spot light
//! - Power-heuristic MIS combining distance (exponential) and equiangular sampling
//! - Unbiased Woodcock (delta) tracking / null-scattering free-flight sampling for heterogeneous
//!   participating media
//!
//! All math uses `libm` only so CPU results remain deterministic across platforms (ADR 0014).

use std::f32::consts::PI;

/// Henyey-Greenstein phase function `p(cos_theta, g)` (integrates to 1 over the unit sphere).
#[inline]
pub fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g = g.clamp(-0.99, 0.99);
    let g2 = g * g;
    let denom = (1.0 + g2 - 2.0 * g * cos_theta).max(1e-6);
    (1.0 - g2) / (4.0 * PI * denom * libm::sqrtf(denom))
}

/// Equiangular sampling along `[t0, t1]` for a light at perpendicular distance `d` and signed
/// projection `delta` from `ro` along unit ray direction `rd`.
/// Returns `(t, pdf)`.
#[inline]
pub fn sample_equiangular(t0: f32, t1: f32, delta: f32, d: f32, u: f32) -> (f32, f32) {
    let d_safe = d.max(1e-4);
    let theta_a = libm::atanf((t0 - delta) / d_safe);
    let theta_b = libm::atanf((t1 - delta) / d_safe);
    let span = (theta_b - theta_a).max(1e-6);
    let t = delta + d_safe * libm::tanf(theta_a + u.clamp(0.0, 1.0) * span);
    let t_clamped = t.clamp(t0, t1);
    let pdf = d_safe / ((span) * (d_safe * d_safe + (t_clamped - delta) * (t_clamped - delta)));
    (t_clamped, pdf)
}

/// PDF of [`sample_equiangular`] at distance `t` along `[t0, t1]`.
#[inline]
pub fn equiangular_pdf(t0: f32, t1: f32, delta: f32, d: f32, t: f32) -> f32 {
    if t < t0 || t > t1 {
        return 0.0;
    }
    let d_safe = d.max(1e-4);
    let theta_a = libm::atanf((t0 - delta) / d_safe);
    let theta_b = libm::atanf((t1 - delta) / d_safe);
    let span = (theta_b - theta_a).max(1e-6);
    d_safe / (span * (d_safe * d_safe + (t - delta) * (t - delta)))
}

/// Distance (exponential) importance sampling along `[0, t_max]` for constant extinction `sigma_t`.
#[inline]
pub fn sample_distance(sigma_t: f32, t_max: f32, u: f32) -> (f32, f32, bool) {
    if sigma_t <= 1e-6 {
        return (t_max, 1.0, false);
    }
    let t = -libm::logf((1.0 - u.clamp(0.0, 0.999_999)).max(1e-6)) / sigma_t;
    if t < t_max {
        let pdf = sigma_t * libm::expf(-sigma_t * t);
        (t, pdf, true)
    } else {
        (t_max, libm::expf(-sigma_t * t_max), false)
    }
}

/// Veach power heuristic (`beta = 2`) combining two sampling PDFs (e.g. equiangular and distance).
#[inline]
pub fn mis_power(a: f32, b: f32) -> f32 {
    let a2 = a * a;
    let b2 = b * b;
    let denom = a2 + b2;
    if denom <= 0.0 {
        0.0
    } else {
        a2 / denom
    }
}

/// Unbiased Woodcock (delta) tracking / null-scattering transmittance estimator through a
/// heterogeneous medium with density function `density(t) <= majorant` on `[0, t_max]`.
///
/// Returns `true` if the ray escaped unoccluded (transmittance sample = 1), or `false` if it
/// interacted with a real medium particle (transmittance sample = 0).
pub fn woodcock_escaped<F, R>(t_max: f32, majorant: f32, density: F, mut next_u: R) -> (bool, f32)
where
    F: Fn(f32) -> f32,
    R: FnMut() -> f32,
{
    if majorant <= 1e-6 || t_max <= 0.0 {
        return (true, t_max);
    }
    let mut t = 0.0_f32;
    for _ in 0..256 {
        let u1 = (1.0 - next_u()).clamp(1e-6, 1.0);
        t += -libm::logf(u1) / majorant;
        if t >= t_max {
            return (true, t_max);
        }
        let p_real = (density(t) / majorant).clamp(0.0, 1.0);
        if next_u() < p_real {
            return (false, t);
        }
    }
    (true, t_max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 40) as f32) / (1u32 << 24) as f32
    }

    #[test]
    fn henyey_greenstein_integrates_to_one() {
        let n = 4096;
        for g in [-0.6_f32, 0.0, 0.45, 0.8] {
            let mut sum = 0.0_f64;
            for i in 0..n {
                let mu = -1.0 + 2.0 * (i as f32 + 0.5) / n as f32;
                sum += f64::from(henyey_greenstein(mu, g))
                    * 2.0
                    * std::f64::consts::PI
                    * (2.0 / f64::from(n));
            }
            assert!((sum - 1.0).abs() < 1e-3, "g={g}: integral={sum}");
        }
    }

    #[test]
    fn equiangular_pdf_integrates_to_one() {
        let (t0, t1, delta, d) = (0.0_f32, 12.0, 4.5, 1.2);
        let n = 4096;
        let dt = (t1 - t0) / n as f32;
        let mut sum = 0.0_f64;
        for i in 0..n {
            let t = t0 + (i as f32 + 0.5) * dt;
            sum += f64::from(equiangular_pdf(t0, t1, delta, d, t) * dt);
        }
        assert!((sum - 1.0).abs() < 2e-3, "integral={sum}");
        let (ts, pdf) = sample_equiangular(t0, t1, delta, d, 0.5);
        assert!(ts >= t0 && ts <= t1 && pdf > 0.0);
    }

    #[test]
    fn woodcock_null_scattering_matches_analytic_transmittance() {
        // Heterogeneous linearly varying density sigma(t) = 0.08 * t on [0, 5]:
        // integral = 0.04 * 25 = 1.0 -> exact transmittance = exp(-1.0) = 0.36788.
        let t_max = 5.0_f32;
        let majorant = 0.5_f32;
        let exact = (-0.04_f32 * t_max * t_max).exp();
        let mut rng = 0x1234_5678_9abc_def0_u64;
        let trials = 20_000;
        let mut escaped = 0usize;
        for _ in 0..trials {
            if woodcock_escaped(t_max, majorant, |t| 0.08 * t, || lcg(&mut rng)).0 {
                escaped += 1;
            }
        }
        let est = escaped as f32 / trials as f32;
        assert!(
            (est - exact).abs() < 0.015,
            "woodcock={est:.4} exact={exact:.4}"
        );
    }
}
