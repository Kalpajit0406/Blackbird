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

/// Smallest airspeed the Dryden filter is integrated at.
///
/// The shaping time constant is `Lw / V`, so it grows without bound as the
/// airspeed falls and the tabulated low-speed assumptions stop holding. The
/// filter used to apply this floor silently, which changed the gust bandwidth
/// of a slow aircraft without saying so.
pub const MIN_DRYDEN_AIRSPEED_M_S: f64 = 5.0;

/// Lowest altitude the MIL-F-8785C scale length `Lw = h` covers (10 ft).
pub const MIN_DRYDEN_ALTITUDE_M: f64 = 3.05;

/// Highest altitude the `Lw = h` branch covers (1000 ft). Above it the standard
/// holds `Lw` fixed, which this filter does not model, so it is clamped there
/// and `altitude_clamped` says so.
pub const MAX_DRYDEN_ALTITUDE_M: f64 = 304.8;

/// A gust-filter input that cannot be integrated.
#[derive(Debug, thiserror::Error)]
pub enum GustError {
    #[error("{field}: {message}")]
    Invalid {
        /// The field that was refused.
        field: &'static str,
        /// What is wrong and what to do.
        message: String,
    },
}

/// Deterministic Dryden vertical-gust shaping filter.
#[derive(Debug)]
pub struct DrydenGustFilter {
    state: f64,
    rng_state: u64,
    a_coeff: f64,
    b_coeff: f64,
    pub sigma_w: f64,
    pub length_scale_m: f64,
    /// True when the requested altitude was outside the `Lw = h` band and was
    /// clamped to its edge. The filter is still usable; the caller should not
    /// read the result as a solve at the altitude it asked for.
    pub altitude_clamped: bool,
}

impl DrydenGustFilter {
    /// Builds the filter, refusing inputs the standard does not cover.
    ///
    /// `dt_s` used to be taken on trust: a zero step collapsed the filter to a
    /// constant zero signal, and a negative step made `exp(-dt/tau) > 1`, an
    /// unstable filter that grew without bound. The airspeed floor was applied
    /// silently; it is now an error that names the field.
    pub fn new(cfg: DrydenConfig, dt_s: f64) -> Result<Self, GustError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(GustError::Invalid {
                field: "dt_s",
                message: format!(
                    "{dt_s} is not a positive, finite number of seconds; the shaping filter is discrete in dt"
                ),
            });
        }
        if !cfg.airspeed_m_s.is_finite() || cfg.airspeed_m_s < MIN_DRYDEN_AIRSPEED_M_S {
            return Err(GustError::Invalid {
                field: "airspeed_m_s",
                message: format!(
                    "{} m/s is below the {MIN_DRYDEN_AIRSPEED_M_S} m/s floor; the Dryden time constant Lw/V diverges at low speed",
                    cfg.airspeed_m_s
                ),
            });
        }
        if !cfg.altitude_m.is_finite() || cfg.altitude_m < 0.0 {
            return Err(GustError::Invalid {
                field: "altitude_m",
                message: format!("{} m is negative or not finite", cfg.altitude_m),
            });
        }
        if !cfg.wind_20ft_m_s.is_finite() || cfg.wind_20ft_m_s < 0.0 {
            return Err(GustError::Invalid {
                field: "wind_20ft_m_s",
                message: format!(
                    "{} m/s is negative or not finite; the RMS gust speed is 0.1 times this",
                    cfg.wind_20ft_m_s
                ),
            });
        }
        let inside = (MIN_DRYDEN_ALTITUDE_M..=MAX_DRYDEN_ALTITUDE_M).contains(&cfg.altitude_m);
        let h = cfg
            .altitude_m
            .clamp(MIN_DRYDEN_ALTITUDE_M, MAX_DRYDEN_ALTITUDE_M);
        let lw = h;
        let sigma_w = 0.1 * cfg.wind_20ft_m_s;
        // `lw >= MIN_DRYDEN_ALTITUDE_M` and `airspeed >= MIN_DRYDEN_AIRSPEED_M_S`
        // are both enforced above, so the Dryden time constant is a positive
        // number and needs no floor. The old `.max(1e-3)` shortened the gust
        // correlation time for any fast (but legal) airspeed instead of saying
        // the input was out of range, which quietly made the turbulence more
        // broadband than the model states.
        let tau = lw / cfg.airspeed_m_s;
        let a_coeff = (-dt_s / tau).exp();
        // Exact discrete-time variance preservation: E[w^2] = sigma_w^2
        let b_coeff = sigma_w * (1.0 - a_coeff * a_coeff).sqrt();
        Ok(Self {
            state: 0.0,
            rng_state: cfg.seed ^ 0x9e37_79b9_7f4a_7c15,
            a_coeff,
            b_coeff,
            sigma_w,
            length_scale_m: lw,
            altitude_clamped: !inside,
        })
    }

    /// Smallest uniform sample Box-Muller is allowed to take.
    ///
    /// `ln(0)` is `-inf`, so the transform needs a strictly positive argument. The
    /// generator is a 53-bit integer divided by `2^53`, so zero has probability
    /// `2^-53` per draw; this bound truncates the standard-normal tail at
    /// `sqrt(-2 ln 1e-12) = 7.43` sigma, far outside anything a turbulence filter
    /// is asked to carry. A *numerical guard*, not a physical cut-off.
    const BOX_MULLER_U1_MIN: f64 = 1.0e-12;

    fn next_normal(&mut self) -> f64 {
        let mut next_u64 = || -> u64 {
            let mut x = self.rng_state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.rng_state = x;
            x
        };
        let u1 = ((next_u64() >> 11) as f64 / (1u64 << 53) as f64).max(Self::BOX_MULLER_U1_MIN);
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
    fn a_negative_or_zero_step_is_refused_because_the_filter_would_blow_up() {
        let cfg = DrydenConfig::default();
        for dt in [0.0, -0.01, f64::NAN, f64::INFINITY] {
            let err = DrydenGustFilter::new(cfg, dt).expect_err("dt must be refused");
            assert!(err.to_string().contains("dt_s"), "{dt}: {err}");
        }
        // A negative step used to make exp(-dt/tau) > 1, i.e. an unstable
        // filter. A positive step stays bounded.
        let mut f = DrydenGustFilter::new(cfg, 0.01).expect("valid filter");
        let mut peak: f64 = 0.0;
        for _ in 0..20_000 {
            peak = peak.max(f.step().abs());
        }
        assert!(peak < 10.0 * f.sigma_w, "filter diverged: peak {peak}");
    }

    #[test]
    fn the_airspeed_floor_is_an_error_not_a_silent_edit() {
        let cfg = DrydenConfig {
            airspeed_m_s: 2.0,
            ..DrydenConfig::default()
        };
        let err = DrydenGustFilter::new(cfg, 0.01).expect_err("2 m/s is below the floor");
        assert!(err.to_string().contains("airspeed_m_s"), "{err}");
        assert!(err.to_string().contains("5"), "{err}");
        // The default (40 m/s) is fine and is not clamped.
        let f = DrydenGustFilter::new(DrydenConfig::default(), 0.01).expect("valid filter");
        assert!(!f.altitude_clamped);
        assert!((f.length_scale_m - 100.0).abs() < 1e-9, "{}", f.length_scale_m);
    }

    #[test]
    fn an_altitude_outside_the_tabulated_band_is_reported_not_hidden() {
        // MIL-F-8785C only tabulates Lw = h for 10 ft .. 1000 ft, so a
        // high-altitude case is clamped and says so.
        let high = DrydenConfig {
            altitude_m: 3_000.0,
            ..DrydenConfig::default()
        };
        let f = DrydenGustFilter::new(high, 0.01).expect("clamping is allowed");
        assert!(f.altitude_clamped);
        assert!((f.length_scale_m - MAX_DRYDEN_ALTITUDE_M).abs() < 1e-9);
        // In the band nothing is flagged.
        let low = DrydenConfig {
            altitude_m: 60.0,
            ..DrydenConfig::default()
        };
        let g = DrydenGustFilter::new(low, 0.01).expect("valid filter");
        assert!(!g.altitude_clamped);
        assert!((g.length_scale_m - 60.0).abs() < 1e-9);
    }

    #[test]
    fn dryden_gust_variance_and_determinism_match_target() {
        let cfg = DrydenConfig {
            altitude_m: 60.0,
            wind_20ft_m_s: 15.0,
            airspeed_m_s: 50.0,
            seed: 42,
        };
        let mut f1 = DrydenGustFilter::new(cfg, 0.01).expect("valid filter");
        let mut f2 = DrydenGustFilter::new(cfg, 0.01).expect("valid filter");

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
        let mut filter = DrydenGustFilter::new(cfg, dt).expect("valid filter");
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
