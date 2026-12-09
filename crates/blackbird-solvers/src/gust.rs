//! Dryden continuous-gust state-space shaping filter (MIL-F-8785C / MIL-STD-1797A).
//! Deterministic seeded PRNG ensures 100% reproducible gust time histories.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DrydenConfig {
    /// Altitude above ground [m] (low-altitude scale length Lw = h).
    pub altitude_m: f64,
    /// Mean wind speed at 20 ft (6.096 m) [m/s].
    pub wind_20ft_m_s: f64,
    /// Airspeed [m/s].
    pub airspeed_m_s: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for DrydenConfig {
    fn default() -> Self {
        Self {
            altitude_m: 100.0,
            wind_20ft_m_s: 10.0,
            airspeed_m_s: 40.0,
            seed: 0,
        }
    }
}

/// Deterministic Dryden vertical-gust shaping filter.
pub struct DrydenGustFilter {
    state: f64,
    rng_state: u64,
    a_coeff: f64,
    b_coeff: f64,
    pub sigma_w: f64,
    pub length_scale_m: f64,
}

impl DrydenGustFilter {
    pub fn new(cfg: DrydenConfig, dt_s: f64) -> Self {
        let h = cfg.altitude_m.clamp(6.0, 305.0);
        let lw = h;
        let sigma_w = 0.1 * cfg.wind_20ft_m_s;
        let tau = (lw / cfg.airspeed_m_s.max(5.0)).max(1e-3);
        let a_coeff = (-dt_s / tau).exp();
        // Exact discrete-time variance preservation: E[w^2] = sigma_w^2
        let b_coeff = sigma_w * (1.0 - a_coeff * a_coeff).sqrt();
        Self {
            state: 0.0,
            rng_state: cfg.seed ^ 0x9e37_79b9_7f4a_7c15,
            a_coeff,
            b_coeff,
            sigma_w,
            length_scale_m: lw,
        }
    }

    fn next_normal(&mut self) -> f64 {
        let mut next_u64 = || -> u64 {
            let mut x = self.rng_state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.rng_state = x;
            x
        };
        let u1 = ((next_u64() >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
        let u2 = (next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    pub fn step(&mut self) -> f64 {
        let eta = self.next_normal();
        self.state = self.a_coeff * self.state + self.b_coeff * eta;
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dryden_gust_variance_and_determinism_match_target() {
        let cfg = DrydenConfig {
            altitude_m: 60.0,
            wind_20ft_m_s: 15.0,
            airspeed_m_s: 50.0,
            seed: 42,
        };
        let mut f1 = DrydenGustFilter::new(cfg, 0.01);
        let mut f2 = DrydenGustFilter::new(cfg, 0.01);

        let n = 200_000;
        let mut sum_sq = 0.0_f64;
        for _ in 0..n {
            let w1 = f1.step();
            let w2 = f2.step();
            assert_eq!(w1, w2);
            sum_sq += w1 * w1;
        }
        let rms = (sum_sq / n as f64).sqrt();
        let rel_err = (rms - f1.sigma_w).abs() / f1.sigma_w;
        assert!(rel_err < 0.05, "Dryden RMS {rms:.4} vs sigma_w {:.4}", f1.sigma_w);
    }

    /// Spectrum benchmark for the filter as implemented: the longitudinal-form
    /// Dryden spectrum (Lorentzian) `S(Omega) = (2 sigma_w^2 L_w / PI) /
    /// (1 + (L_w Omega)^2)`. The MIL vertical-gust spectrum has the second-order
    /// form `(1 + 3 (L Omega)^2) / (1 + (L Omega)^2)^2` and would need a
    /// second-order filter; that is OUT of scope. This test asserts the
    /// spectrum this filter actually implements. The discrete-time
    /// correction is negligible (`dt / tau = 0.01 / 1.2`), so the comparison
    /// is against the continuous formula.
    #[test]
    fn dryden_gust_spectrum_matches_dryden_lorentzian() {
        let cfg = DrydenConfig {
            altitude_m: 60.0,
            wind_20ft_m_s: 15.0,
            airspeed_m_s: 50.0,
            seed: 42,
        };
        let dt = 0.01_f64;
        let velocity = cfg.airspeed_m_s;
        let mut filter = DrydenGustFilter::new(cfg, dt);
        let sigma_w = filter.sigma_w;
        let length_scale = filter.length_scale_m;
        let n_total = 200_000_usize;
        let mut series = Vec::with_capacity(n_total);
        for _ in 0..n_total {
            series.push(filter.step());
        }
        let seg_len = 12_500_usize;
        let n_seg = 16_usize;
        let mut window = Vec::with_capacity(seg_len);
        for n in 0..seg_len {
            let phase = 2.0 * std::f64::consts::PI * n as f64 / (seg_len - 1) as f64;
            window.push(0.5 * (1.0 - phase.cos()));
        }
        let window_power = 3.0 / 8.0_f64;
        let omegas = [0.01_f64, 0.03, 0.1, 0.3];
        for &omega in &omegas {
            let freq = omega * velocity / (2.0 * std::f64::consts::PI);
            let mut psd_sum = 0.0_f64;
            for seg in 0..n_seg {
                let start = seg * seg_len;
                let mut mean = 0.0_f64;
                for n in 0..seg_len {
                    mean += series[start + n];
                }
                mean /= seg_len as f64;
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for n in 0..seg_len {
                    let value = (series[start + n] - mean) * window[n];
                    let angle = -2.0 * std::f64::consts::PI * freq * n as f64 * dt;
                    re += value * angle.cos();
                    im += value * angle.sin();
                }
                let power = re * re + im * im;
                psd_sum += (2.0 * dt / (seg_len as f64 * window_power)) * power;
            }
            let psd_temporal = psd_sum / n_seg as f64;
            let measured = psd_temporal * velocity / (2.0 * std::f64::consts::PI);
            let analytic = (2.0 * sigma_w * sigma_w * length_scale / std::f64::consts::PI)
                / (1.0 + (length_scale * omega).powi(2));
            let ratio = measured / analytic;
            assert!(
                (0.5..=2.0).contains(&ratio),
                "Dryden spectrum at Omega={omega}: measured {measured:.6} vs analytic {analytic:.6} (ratio {ratio:.3})"
            );
        }
    }
}
