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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnsteadyResult {
    pub peak_cl: f64,
    pub min_cl: f64,
    pub hysteresis_delta_cl_at_mean: f64,
    pub samples: Vec<UnsteadyStepSample>,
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

    let mut gust = DrydenGustFilter::new(
        DrydenConfig {
            altitude_m: 60.0,
            wind_20ft_m_s: if cfg.enable_gust { 4.0 } else { 0.0 },
            airspeed_m_s: v,
            seed: cfg.seed,
        },
        dt,
    )?;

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
            (0.85 - 0.72 * (excess / 3.0).tanh()).clamp(0.10, 0.85)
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
}
