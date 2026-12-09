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
}
