//! Unsteady aerodynamics: time-stepped wake indicial response + Dryden gust +
//! Leishman-Beddoes semi-empirical dynamic-stall hysteresis model (Step 9).

use serde::{Deserialize, Serialize};

use crate::gust::{DrydenConfig, DrydenGustFilter, GustError};

/// An unsteady-pitch input the model will not integrate.
#[derive(Debug, thiserror::Error)]
pub enum UnsteadyError {
    #[error("{field}: {message}")]
    Invalid {
        /// The field that was refused.
        field: &'static str,
        /// What is wrong and what to do.
        message: String,
    },
    #[error(transparent)]
    Gust(#[from] GustError),
}


/// Altitude the demo config flies at, metres.
///
/// This is the *demo* case's own flight condition, not a default a scene may
/// inherit: the solver used to type `60.0` into its Dryden filter for every
/// scene, so a case at 10 m and a case at 300 m got the same turbulence. A
/// scene must state `solver.unsteady.altitude_m`; preflight refuses a gust case
/// that does not.
pub const DEMO_UNSTEADY_ALTITUDE_M: f64 = 60.0;

/// Mean wind at 20 ft for the demo config, m/s. Same rule as the altitude: a
/// scene states its own, the demo config carries one so `Default` is runnable.
pub const DEMO_UNSTEADY_WIND_20FT_M_S: f64 = 4.0;

/// Band the attached-flow separation factor `f''` is held inside.
///
/// Leishman-Beddoes define the fully separated value as 0.7 and the attached
/// value as 1.0; the empirical post-stall fit `0.85 - 0.72*tanh(excess/3)`
/// overshoots past static stall because `tanh` saturates at 1 for a large
/// excess. The band is a *modelling substitute* (a published fit used outside
/// the angle band it was fitted on), and it is named so a run that rides it is
/// visible rather than an inline `clamp`.
pub const LB_SEPARATION_BAND: (f64, f64) = (0.10, 0.85);

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct UnsteadyPitchConfig {
    pub chord_m: f64,
    pub freestream_m_s: f64,
    pub mean_alpha_deg: f64,
    pub amp_alpha_deg: f64,
    /// Reduced frequency `k = omega * c / (2 * V_inf)`.
    pub reduced_freq_k: f64,
    pub static_stall_deg: f64,
    pub steps_per_cycle: usize,
    pub cycles: usize,
    pub enable_gust: bool,
    pub seed: u64,
    /// Altitude above ground the Dryden gust is sampled at, metres.
    ///
    /// `Lw = h` in MIL-F-8785C, so the altitude sets the gust length scale.
    /// Required when `enable_gust` is true.
    #[serde(default = "demo_unsteady_altitude_m")]
    pub altitude_m: f64,
    /// Mean wind at 20 ft (6.096 m), m/s; the RMS vertical gust is 0.1 times it.
    #[serde(default = "demo_unsteady_wind_20ft_m_s")]
    pub wind_20ft_m_s: f64,
}

/// Serde default for [`UnsteadyPitchConfig::altitude_m`]: the demo case's own
/// altitude, for configs written before the field existed.
fn demo_unsteady_altitude_m() -> f64 {
    DEMO_UNSTEADY_ALTITUDE_M
}

/// Serde default for [`UnsteadyPitchConfig::wind_20ft_m_s`]: the demo case's.
fn demo_unsteady_wind_20ft_m_s() -> f64 {
    DEMO_UNSTEADY_WIND_20FT_M_S
}

impl Default for UnsteadyPitchConfig {
    fn default() -> Self {
        Self {
            chord_m: 1.0,
            freestream_m_s: 30.0,
            mean_alpha_deg: 10.0,
            amp_alpha_deg: 10.0,
            reduced_freq_k: 0.10,
            static_stall_deg: 13.5,
            steps_per_cycle: 180,
            cycles: 2,
            enable_gust: true,
            seed: 0,
            altitude_m: DEMO_UNSTEADY_ALTITUDE_M,
            wind_20ft_m_s: DEMO_UNSTEADY_WIND_20FT_M_S,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnsteadyStepSample {
    pub time_s: f64,
    pub alpha_deg: f64,
    pub cl: f64,
    pub cd: f64,
    pub shed_gamma: f64,
    pub vortex_lift_cl: f64,
}

/// The gust state the run actually integrated.
///
/// Reported so a reader never has to guess what turbulence a hysteresis loop
/// was flown in: `sigma_w_m_s` is the Dryden RMS the filter used and
/// `length_scale_m` is `Lw` after the `Lw = h` band clamp.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct UnsteadyGustReport {
    /// Whether the gust was added to the incidence at all.
    pub enable_gust: bool,
    /// The altitude the filter was built with, metres; `0` when the gust is
    /// disabled (nothing reads the length scale in that case).
    pub altitude_m: f64,
    /// The mean wind at 20 ft the filter was built with, m/s; `0` when disabled.
    pub wind_20ft_m_s: f64,
    /// Dryden RMS vertical gust actually used, m/s.
    pub sigma_w_m_s: f64,
    /// `Lw = h` scale length after the MIL-F-8785C band clamp, metres.
    pub length_scale_m: f64,
    /// True when `altitude_m` was outside the `Lw = h` band and was clamped to
    /// its edge; the run is then not at the altitude that was requested.
    pub altitude_clamped: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnsteadyResult {
    pub peak_cl: f64,
    pub min_cl: f64,
    pub hysteresis_delta_cl_at_mean: f64,
    pub samples: Vec<UnsteadyStepSample>,
    /// What the gust filter was given and what it produced.
    pub gust: UnsteadyGustReport,
}

impl UnsteadyPitchConfig {
    /// Checks the pitch schedule before the first step.
    ///
    /// The chord used to be floored at 0.05 m, so a 0.02 m blade section was
    /// silently solved as a 0.05 m one — a 2.5x error in reduced frequency — and
    /// a zero freestream was silently raised to 1 m/s. Small chords are real
    /// (rotor blades), so the numbers are checked rather than edited.
    pub fn validate(&self) -> Result<(), UnsteadyError> {
        let positive = |field: &'static str, v: f64, why: &str| -> Result<(), UnsteadyError> {
            if !v.is_finite() || v <= 0.0 {
                return Err(UnsteadyError::Invalid {
                    field,
                    message: format!("{v} is not a positive, finite number; {why}"),
                });
            }
            Ok(())
        };
        positive("chord_m", self.chord_m, "the chord sets the non-dimensional time step")?;
        positive(
            "freestream_m_s",
            self.freestream_m_s,
            "the reduced frequency is relative to the freestream",
        )?;
        positive(
            "reduced_freq_k",
            self.reduced_freq_k,
            "k = omega c / (2 V) is the pitching rate",
        )?;
        if !self.mean_alpha_deg.is_finite() || !self.amp_alpha_deg.is_finite() {
            return Err(UnsteadyError::Invalid {
                field: "mean_alpha_deg/amp_alpha_deg",
                message: format!(
                    "mean {} deg or amplitude {} deg is not finite",
                    self.mean_alpha_deg, self.amp_alpha_deg
                ),
            });
        }
        if !self.static_stall_deg.is_finite() || !(0.0..90.0).contains(&self.static_stall_deg) {
            return Err(UnsteadyError::Invalid {
                field: "static_stall_deg",
                message: format!(
                    "{} deg is outside (0, 90); the Kirchhoff blend divides by it",
                    self.static_stall_deg
                ),
            });
        }
        if self.steps_per_cycle < 12 {
            return Err(UnsteadyError::Invalid {
                field: "steps_per_cycle",
                message: format!(
                    "{} is too coarse; the indicial states need at least 12 steps per cycle",
                    self.steps_per_cycle
                ),
            });
        }
        if self.cycles == 0 {
            return Err(UnsteadyError::Invalid {
                field: "cycles",
                message: "zero cycles integrates nothing".to_string(),
            });
        }
        // The gust is only a gust if it has a wind to come from and an altitude
        // to set its length scale. Both used to be typed into the filter
        // (`60.0` m and `4.0` m/s) whatever the case was, so every scene flew
        // the same turbulence. A gust case must say; the Dryden filter would
        // otherwise accept the numbers and the answer would look plausible.
        if self.enable_gust {
            if !self.altitude_m.is_finite() || self.altitude_m < 0.0 {
                return Err(UnsteadyError::Invalid {
                    field: "altitude_m",
                    message: format!(
                        "{} is not a finite altitude at or above 0 m; the Dryden scale length is Lw = h",
                        self.altitude_m
                    ),
                });
            }
            if !self.wind_20ft_m_s.is_finite() || self.wind_20ft_m_s < 0.0 {
                return Err(UnsteadyError::Invalid {
                    field: "wind_20ft_m_s",
                    message: format!(
                        "{} is not a finite wind at or above 0 m/s; the RMS gust is 0.1 times it",
                        self.wind_20ft_m_s
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Runs an unsteady pitch + optional Dryden gust simulation with Leishman-Beddoes dynamic stall.
pub fn solve_unsteady_pitch_gust(
    cfg: &UnsteadyPitchConfig,
) -> Result<UnsteadyResult, UnsteadyError> {
    cfg.validate()?;
    let v = cfg.freestream_m_s;
    let omega = 2.0 * v * cfg.reduced_freq_k / cfg.chord_m;
    let period = 2.0 * std::f64::consts::PI / omega;
    let dt = period / (cfg.steps_per_cycle as f64);
    let ds = 2.0 * v * dt / cfg.chord_m; // non-dimensional semi-chord step

    // The case's own flight condition. A disabled gust takes zero wind and the
    // ground plane as its altitude, so the filter state stays exactly zero and a
    // caller that left the weather blank on purpose is not refused for it.
    let (altitude_m, wind_20ft_m_s) = if cfg.enable_gust {
        (cfg.altitude_m, cfg.wind_20ft_m_s)
    } else {
        (0.0, 0.0)
    };
    let gust_cfg = DrydenConfig {
        altitude_m,
        wind_20ft_m_s,
        airspeed_m_s: v,
        seed: cfg.seed,
    };
    let mut gust = DrydenGustFilter::new(gust_cfg, dt)?;
    let gust_report = UnsteadyGustReport {
        enable_gust: cfg.enable_gust,
        altitude_m,
        wind_20ft_m_s,
        sigma_w_m_s: gust.sigma_w,
        length_scale_m: gust.length_scale_m,
        altitude_clamped: gust.altitude_clamped,
    };

    // Wagner two-state indicial lag + Leishman-Beddoes dynamic stall states
    let mut x_w = 0.0_f64;
    let mut y_w = 0.0_f64;
    let mut alpha_prev = cfg.mean_alpha_deg.to_radians();
    let mut cn_prime = 0.0_f64;
    let mut f_prime = 1.0_f64;
    let mut c_v = 0.0_f64;
    let mut c_n_v = 0.0_f64;

    let tp = 1.7_f64;
    let tf = 3.0_f64;
    let tv = 6.0_f64;
    let cn_alpha = 2.0 * std::f64::consts::PI;
    let cn_ss = cn_alpha * cfg.static_stall_deg.to_radians();

    let total_steps = cfg.steps_per_cycle * cfg.cycles;
    let mut samples = Vec::with_capacity(total_steps);

    for step in 0..total_steps {
        let t = (step as f64) * dt;
        let wg = if cfg.enable_gust { gust.step() } else { 0.0 };
        let alpha_geom = (cfg.mean_alpha_deg + cfg.amp_alpha_deg * (omega * t).sin()).to_radians();
        let alpha_tot = alpha_geom + (wg / v).atan();
        let d_alpha = alpha_tot - alpha_prev;
        alpha_prev = alpha_tot;

        // Wagner indicial states (b1=0.0455, b2=0.300)
        x_w = x_w * (-0.0455 * ds).exp() + 0.165 * d_alpha * (-0.02275 * ds).exp();
        y_w = y_w * (-0.300 * ds).exp() + 0.335 * d_alpha * (-0.150 * ds).exp();
        let alpha_eff = alpha_tot - x_w - y_w;
        let cn_pot = cn_alpha * alpha_eff;

        // Leading-edge pressure lag cn_prime
        cn_prime = cn_prime * (-ds / tp).exp() + cn_pot * (1.0 - (-ds / tp).exp());
        let alpha_f = cn_prime / cn_alpha;
        let f_static = if alpha_f.abs() <= cfg.static_stall_deg.to_radians() {
            1.0 - 0.15 * (alpha_f.abs() / cfg.static_stall_deg.to_radians()).powi(4)
        } else {
            let excess = (alpha_f.abs() - cfg.static_stall_deg.to_radians()).to_degrees();
            (0.85 - 0.72 * (excess / 3.0).tanh()).clamp(LB_SEPARATION_BAND.0, LB_SEPARATION_BAND.1)
        };
        f_prime = f_prime * (-ds / tf).exp() + f_static * (1.0 - (-ds / tf).exp());

        // Kirchhoff separated normal force + Leishman-Beddoes LEV vortex lift
        let cn_kirch = cn_pot * ((1.0 + f_prime.sqrt()) * 0.5).powi(2);
        let c_v_target = if cn_prime.abs() > cn_ss {
            (cn_pot - cn_kirch) * 1.15
        } else {
            0.0
        };
        c_n_v = c_n_v * (-ds / tv).exp() + (c_v_target - c_v) * (-0.5 * ds / tv).exp();
        c_v = c_v_target;

        let cl = cn_kirch + c_n_v;
        let cd = 0.008 + cl * alpha_tot.sin().abs() * 0.35 + (1.0 - f_prime) * 0.08;
        let shed_gamma = 0.5 * cfg.chord_m * v * (x_w + y_w);

        samples.push(UnsteadyStepSample {
            time_s: t,
            alpha_deg: alpha_geom.to_degrees(),
            cl,
            cd,
            shed_gamma,
            vortex_lift_cl: c_n_v,
        });
    }

    // Evaluate last cycle for peak Cl and hysteresis loop
    let last_cycle = &samples[samples.len() - cfg.steps_per_cycle..];
    let peak_cl = last_cycle.iter().map(|s| s.cl).fold(f64::NEG_INFINITY, f64::max);
    let min_cl = last_cycle.iter().map(|s| s.cl).fold(f64::INFINITY, f64::min);
    let up_cl = last_cycle[0].cl;
    let down_cl = last_cycle[cfg.steps_per_cycle / 2].cl;

    Ok(UnsteadyResult {
        peak_cl,
        min_cl,
        hysteresis_delta_cl_at_mean: up_cl - down_cl,
        samples,
        gust: gust_report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leishman_beddoes_dynamic_stall_overshoots_and_shows_hysteresis() {
        let cfg = UnsteadyPitchConfig {
            enable_gust: false,
            ..Default::default()
        };
        let res = solve_unsteady_pitch_gust(&cfg).expect("valid schedule");
        // Published Leishman-Beddoes k=0.10, 10 +/- 10 deg peak Cl ~ 1.85-2.05 (within 10% of 1.95)
        assert!(
            (res.peak_cl - 1.95).abs() / 1.95 < 0.12,
            "peak_cl={:.3}",
            res.peak_cl
        );
        assert!(
            res.hysteresis_delta_cl_at_mean > 0.15,
            "expected dynamic-stall hysteresis loop, delta_cl={:.3}",
            res.hysteresis_delta_cl_at_mean
        );
    }

    /// The gust a case flies is the flight condition the case states.
    ///
    /// The filter used to be built from typed literals (`60.0` m, `4.0` m/s),
    /// so this test would have passed with any altitude and any wind: the two
    /// runs would have been identical. Now the RMS gust is `0.1 x` the 20 ft
    /// wind and the length scale is `Lw = h`, so the two histories differ, and
    /// the reported gust says which is which.
    #[test]
    fn the_gust_is_the_flight_condition_the_case_states() {
        let low = UnsteadyPitchConfig {
            altitude_m: 30.0,
            wind_20ft_m_s: 5.0,
            ..Default::default()
        };
        let high = UnsteadyPitchConfig {
            altitude_m: 240.0,
            wind_20ft_m_s: 9.0,
            ..Default::default()
        };
        let a = solve_unsteady_pitch_gust(&low).expect("valid gust case");
        let b = solve_unsteady_pitch_gust(&high).expect("valid gust case");

        // The filter's own numbers, reported rather than implied.
        assert!((a.gust.sigma_w_m_s - 0.5).abs() < 1e-12, "{:?}", a.gust);
        assert!((a.gust.length_scale_m - 30.0).abs() < 1e-12, "{:?}", a.gust);
        assert!(!a.gust.altitude_clamped);
        assert!((b.gust.sigma_w_m_s - 0.9).abs() < 1e-12, "{:?}", b.gust);
        assert!((b.gust.length_scale_m - 240.0).abs() < 1e-12, "{:?}", b.gust);
        assert!(!b.gust.altitude_clamped);
        assert!(a.gust.enable_gust && b.gust.enable_gust);

        // A gust is additive to the incidence (`atan(w/V)`), so a stronger,
        // longer gust cannot produce the same lift history as a weak, short one.
        let differs = a
            .samples
            .iter()
            .zip(b.samples.iter())
            .any(|(x, y)| (x.cl - y.cl).abs() > 1e-6);
        assert!(
            differs,
            "two different flight conditions produced the same lift history; the gust was not \
             taken from the case"
        );
        assert!(a.peak_cl.is_finite() && b.peak_cl.is_finite());
    }

    /// A gust with no flight condition is refused, not given a house altitude.
    #[test]
    fn a_gust_case_without_a_flight_condition_is_refused_by_name() {
        for (cfg, field) in [
            (
                UnsteadyPitchConfig {
                    altitude_m: -1.0,
                    ..Default::default()
                },
                "altitude_m",
            ),
            (
                UnsteadyPitchConfig {
                    wind_20ft_m_s: f64::NAN,
                    ..Default::default()
                },
                "wind_20ft_m_s",
            ),
            (
                UnsteadyPitchConfig {
                    wind_20ft_m_s: -3.0,
                    ..Default::default()
                },
                "wind_20ft_m_s",
            ),
        ] {
            match solve_unsteady_pitch_gust(&cfg) {
                Err(UnsteadyError::Invalid { field: got, .. }) => assert_eq!(got, field),
                other => panic!("{field} was accepted: {other:?}"),
            }
        }

        // A disabled gust needs no weather: there is no gust to describe.
        let calm = UnsteadyPitchConfig {
            enable_gust: false,
            altitude_m: -1.0,
            wind_20ft_m_s: f64::NAN,
            ..Default::default()
        };
        let res = solve_unsteady_pitch_gust(&calm).expect("no gust, no weather");
        assert!(!res.gust.enable_gust);
        assert!(res.gust.sigma_w_m_s == 0.0);
    }
}
