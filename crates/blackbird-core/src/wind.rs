//! 3-component atmospheric wind field (Job C of the approved audit plan).
//!
//! A deterministic, seeded field with:
//! - power-law (and log-law) mean-wind shear with height (ABL profile),
//! - Dryden-style longitudinal/lateral/vertical turbulence spectra shaped
//!   by first-order filters (the temporal Dryden form, as in `gust.rs`),
//! - von Karman option via a second-order filter per component.
//!
//! The field is sampled at a point and time: `sample(x,y,z,t)` advances the
//! internal filters deterministically. For a statistics-preserving sample
//! stream use `step` at a fixed query point. The same seed and the same
//! call sequence reproduce the same field bit-for-bit.
//!
//! References: MIL-F-8785C Dryden spectra; IEC 61400-1 Kaimal/von Karman
//! component ratios sigma_u:sigma_v:sigma_w = 1:0.8:0.5 (used only for the
//! default component allocation, the sigmas are explicit parameters).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShearLaw {
    Power,
    Log,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Spectrum {
    Dryden,
    VonKarman,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindConfig {
    /// Mean wind speed at reference height [m/s].
    pub mean_speed_m_s: f64,
    /// Reference height of `mean_speed_m_s` [m].
    pub reference_height_m: f64,
    /// Power-law exponent (open country ~0.14, urban ~0.33).
    pub power_exponent: f64,
    /// Roughness length for the log law [m].
    pub roughness_m: f64,
    pub shear: ShearLaw,
    /// Turbulence intensity at reference height (sigma_u / U_ref).
    pub turbulence_intensity: f64,
    /// Component sigmas as fractions of sigma_u (u=1, v, w).
    pub sigma_v_frac: f64,
    pub sigma_w_frac: f64,
    /// Integral length scale [m].
    pub length_scale_m: f64,
    /// Advection / forward speed used to convert length to time [m/s].
    pub advection_m_s: f64,
    pub spectrum: Spectrum,
    pub seed: u64,
}

impl Default for WindConfig {
    fn default() -> Self {
        Self {
            mean_speed_m_s: 10.0,
            reference_height_m: 10.0,
            power_exponent: 0.14,
            roughness_m: 0.03,
            shear: ShearLaw::Power,
            turbulence_intensity: 0.12,
            sigma_v_frac: 0.8,
            sigma_w_frac: 0.5,
            length_scale_m: 100.0,
            advection_m_s: 10.0,
            spectrum: Spectrum::Dryden,
            seed: 0,
        }
    }
}

impl WindConfig {
    /// Mean wind speed at height z [m/s] (z clamped above the roughness).
    pub fn mean_speed_at(&self, z_m: f64) -> f64 {
        match self.shear {
            ShearLaw::None => self.mean_speed_m_s,
            ShearLaw::Power => {
                let z = z_m.max(0.1);
                let zh = self.reference_height_m.max(0.1);
                self.mean_speed_m_s * (z / zh).powf(self.power_exponent)
            }
            ShearLaw::Log => {
                let z0 = self.roughness_m.clamp(1e-4, 10.0);
                let z = z_m.max(z0 * 1.01);
                let href = self.reference_height_m.max(z0 * 1.01);
                self.mean_speed_m_s * (z / z0).ln() / (href / z0).ln()
            }
        }
    }

    pub fn sigma_at(&self, z_m: f64) -> [f64; 3] {
        // Local turbulence scales with the local mean (shear production),
        // floored so the field never vanishes at the surface.
        let mean = self.mean_speed_at(z_m).max(0.5);
        let su = self.turbulence_intensity * mean;
        [su, su * self.sigma_v_frac, su * self.sigma_w_frac]
    }
}

/// Seeded xorshift64* Gaussian source (same stream as `gust.rs`).
struct GaussStream {
    state: u64,
    spare: Option<f64>,
}

impl GaussStream {
    fn new(seed: u64) -> Self {
        Self { state: seed ^ 0x9e37_79b9_7f4a_7c15 | 1, spare: None }
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }
    fn next(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
        let u2 = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * th.sin());
        r * th.cos()
    }
}

/// One shaped component filter state.
#[derive(Clone, Copy)]
struct Component {
    state1: f64,
    state2: f64,
    sigma: f64,
}

pub struct WindField {
    cfg: WindConfig,
    rng: GaussStream,
    comps: [Component; 3],
    /// Last shaped fluctuation per component, at `last_z`.
    last_out: [f64; 3],
    /// Last queried height (filters re-scaled when the query height changes).
    last_z: f64,
    t: f64,
}

impl WindField {
    pub fn new(cfg: WindConfig) -> Self {
        let sig = cfg.sigma_at(cfg.reference_height_m);
        let last_z = cfg.reference_height_m;
        let seed = cfg.seed;
        Self {
            cfg,
            rng: GaussStream::new(seed),
            comps: [
                Component { state1: 0.0, state2: 0.0, sigma: sig[0] },
                Component { state1: 0.0, state2: 0.0, sigma: sig[1] },
                Component { state1: 0.0, state2: 0.0, sigma: sig[2] },
            ],
            last_out: [0.0; 3],
            last_z,
            t: 0.0,
        }
    }

    pub fn config(&self) -> &WindConfig {
        &self.cfg
    }

    pub fn time(&self) -> f64 {
        self.t
    }

    fn step_component(c: &mut Component, eta: f64, dt: f64, tau: f64, spectrum: Spectrum) -> f64 {
        match spectrum {
            Spectrum::Dryden => {
                let a = (-dt / tau).exp();
                let b = c.sigma * (1.0 - a * a).sqrt();
                c.state1 = a * c.state1 + b * eta;
                c.state2 = c.state1;
                c.state1
            }
            Spectrum::VonKarman => {
                // Two cascaded first-order sections, each variance
                // preserving for unit input: s1 = a s1 + b eta,
                // s2 = a s2 + b s1 with b = sqrt(1-a^2). The cascade
                // output variance is (1+a^2)/(1-a^2) * sigma^2 (sum of
                // (k+1)^2 a^{2k} = (1+a^2)/(1-a^2)^3), so we scale by
                // sqrt((1-a^2)/(1+a^2)) to land exactly on sigma.
                let a = (-dt / tau).exp();
                let b = (1.0 - a * a).sqrt();
                c.state1 = a * c.state1 + b * eta;
                c.state2 = a * c.state2 + b * c.state1;
                c.state2 * c.sigma * ((1.0 - a * a) / (1.0 + a * a)).sqrt()
            }
        }
    }

    /// Advance the field by dt_s and sample at height z_m.
    /// Returns [u (mean+fluctuation along wind), v, w] in m/s (wind blows
    /// toward +x at the reference direction).
    pub fn sample(&mut self, z_m: f64, dt_s: f64) -> [f64; 3] {
        let dt = dt_s.max(1e-6);
        let tau = (self.cfg.length_scale_m / self.cfg.advection_m_s.max(0.1)).max(dt);
        let target_sigma = self.cfg.sigma_at(z_m);
        let mut out = [0.0; 3];
        for i in 0..3 {
            let eta = self.rng.next();
            // Re-scale filter sigma to the local height sigma (shear).
            self.comps[i].sigma = target_sigma[i];
            let v = Self::step_component(&mut self.comps[i], eta, dt, tau, self.cfg.spectrum);
            out[i] = v;
        }
        self.last_out = out;
        self.last_z = z_m;
        self.t += dt;
        let mean = self.cfg.mean_speed_at(z_m);
        [mean + out[0], out[1], out[2]]
    }

    /// Sample without advancing time (for spatial queries of the mean profile
    /// plus the current fluctuation state).
    ///
    /// The stored fluctuation was produced for `last_z`; asking for another
    /// height rescales it by the ratio of local sigmas (the same shear scaling
    /// the filter uses). Nothing is clamped: a stored gust keeps its value.
    pub fn sample_frozen(&self, z_m: f64) -> [f64; 3] {
        let mean = self.cfg.mean_speed_at(z_m);
        let scale = self.cfg.sigma_at(z_m);
        let ref_sigma = self.cfg.sigma_at(self.last_z);
        let mut out = [mean, 0.0, 0.0];
        for i in 0..3 {
            let ratio = scale[i] / ref_sigma[i].max(1e-12);
            out[i] += self.last_out[i] * ratio;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(series: &[f64]) -> f64 {
        let m = series.iter().sum::<f64>() / series.len() as f64;
        (series.iter().map(|v| (v - m).powi(2)).sum::<f64>() / series.len() as f64).sqrt()
    }

    #[test]
    fn dryden_component_sigmas_match_input() {
        let cfg = WindConfig {
            mean_speed_m_s: 12.0,
            reference_height_m: 10.0,
            turbulence_intensity: 0.15,
            length_scale_m: 80.0,
            advection_m_s: 12.0,
            seed: 7,
            ..Default::default()
        };
        let mut wf = WindField::new(cfg.clone());
        let n = 120_000;
        let mut us = Vec::with_capacity(n);
        let mut vs = Vec::with_capacity(n);
        let mut ws = Vec::with_capacity(n);
        for _ in 0..n {
            let s = wf.sample(10.0, 0.02);
            us.push(s[0]);
            vs.push(s[1]);
            ws.push(s[2]);
        }
        let sig = cfg.sigma_at(10.0);
        for (name, v, s) in [("u", rms(&us), sig[0]), ("v", rms(&vs), sig[1]), ("w", rms(&ws), sig[2])] {
            let e = (v - s).abs() / s;
            assert!(e < 0.06, "{name}: rms {v:.3} vs sigma {s:.3} ({e:.3})");
        }
    }

    #[test]
    fn same_seed_same_field() {
        let cfg = WindConfig { seed: 99, ..Default::default() };
        let mut a = WindField::new(cfg.clone());
        let mut b = WindField::new(cfg);
        for _ in 0..1000 {
            assert_eq!(a.sample(15.0, 0.03), b.sample(15.0, 0.03));
        }
    }

    #[test]
    fn shear_power_and_log_laws() {
        let p = WindConfig { mean_speed_m_s: 8.0, reference_height_m: 10.0, power_exponent: 0.2, shear: ShearLaw::Power, ..Default::default() };
        assert!((p.mean_speed_at(10.0) - 8.0).abs() < 1e-12);
        let at20 = p.mean_speed_at(20.0);
        assert!((at20 - 8.0 * 2.0_f64.powf(0.2)).abs() < 1e-9, "{at20}");
        let l = WindConfig { mean_speed_m_s: 8.0, reference_height_m: 10.0, roughness_m: 0.1, shear: ShearLaw::Log, ..Default::default() };
        assert!((l.mean_speed_at(10.0) - 8.0).abs() < 1e-9);
        assert!(l.mean_speed_at(100.0) > l.mean_speed_at(10.0));
        assert!(l.mean_speed_at(1.0) > 0.0 && l.mean_speed_at(1.0) < 8.0);
    }

    #[test]
    fn vonkarman_sigmas_match_input() {
        let cfg = WindConfig {
            mean_speed_m_s: 10.0,
            reference_height_m: 10.0,
            turbulence_intensity: 0.12,
            length_scale_m: 120.0,
            advection_m_s: 10.0,
            spectrum: Spectrum::VonKarman,
            seed: 3,
            ..Default::default()
        };
        let mut wf = WindField::new(cfg.clone());
        let n = 120_000;
        let mut us = Vec::with_capacity(n);
        let mut vs = Vec::with_capacity(n);
        let mut ws = Vec::with_capacity(n);
        for _ in 0..n {
            let s = wf.sample(10.0, 0.02);
            us.push(s[0]);
            vs.push(s[1]);
            ws.push(s[2]);
        }
        let sig = cfg.sigma_at(10.0);
        // 15% tolerance: the double filter's output is correlated over
        // ~2*tau, so the effective sample count is ~25x smaller than
        // the Dryden first-order case at the same record length.
        for (name, v, s) in [("u", rms(&us), sig[0]), ("v", rms(&vs), sig[1]), ("w", rms(&ws), sig[2])] {
            let e = (v - s).abs() / s;
            assert!(e < 0.15, "{name}: rms {v:.3} vs sigma {s:.3} ({e:.3})");
        }
    }

    #[test]
    fn frozen_sample_matches_the_last_sampled_fluctuation() {
        // Both spectra: `sample_frozen` at the same height must return exactly
        // what `sample` just produced (no first-stage state, no 3-sigma clamp).
        for spectrum in [Spectrum::Dryden, Spectrum::VonKarman] {
            let cfg = WindConfig { seed: 11, spectrum, ..Default::default() };
            let mut wf = WindField::new(cfg);
            for _ in 0..50 {
                let live = wf.sample(15.0, 0.02);
                let frozen = wf.sample_frozen(15.0);
                for i in 0..3 {
                    assert!(
                        (live[i] - frozen[i]).abs() < 1e-12,
                        "{spectrum:?} comp {i}: live {live:?} frozen {frozen:?}"
                    );
                }
            }
            // At another height the fluctuation scales with the local sigma ratio.
            let at_15 = wf.sample_frozen(15.0);
            let at_30 = wf.sample_frozen(30.0);
            let sig15 = wf.config().sigma_at(15.0);
            let sig30 = wf.config().sigma_at(30.0);
            for i in 0..3 {
                let expected = at_15[i] - wf.config().mean_speed_at(15.0);
                let got = at_30[i] - wf.config().mean_speed_at(30.0);
                if i == 0 {
                    assert!((got - expected * sig30[0] / sig15[0]).abs() < 1e-12);
                } else {
                    assert!((got - expected * sig30[i] / sig15[i]).abs() < 1e-12);
                }
            }
        }
    }
}
