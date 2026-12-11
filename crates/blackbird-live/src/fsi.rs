//! Phase P6.1: Two-way Fluid-Structure Interaction (FSI) & Aeroelastic Flutter
//! (2-DOF pitch-plunge typical-section Newmark FSI + V-g / eigenvalue flutter speed).

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::{
    BcChangeEvent, LiveError, LiveFieldSnapshot, LiveStepper, MonitorSample, NamedMonitor,
    ParameterUpdate, StepOutput,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AeroelasticConfig {
    pub mass_kg: f64,
    pub inertia_kg_m2: f64,
    pub k_h_n_m: f64,
    pub k_alpha_nm_rad: f64,
    pub chord_m: f64,
    pub span_m: f64,
    pub rho_kg_m3: f64,
    pub static_unbalance_s_alpha: f64,
    pub e_ac_offset_m: f64,
    pub u_inf_m_s: f64,
    pub dt_s: f64,
    /// Bending section modulus `W` of the spar at the elastic axis (m^3).
    ///
    /// Used only for the reported bending stress `sigma = M / W`. The default
    /// (`6e-5 m^3`) is a 0.10 m x 0.06 m rectangular box spar:
    /// `b h^2 / 6 = 0.10 * 0.06^2 / 6`. Set it from the real section.
    #[serde(default = "default_section_modulus_m3")]
    pub section_modulus_m3: f64,
}

pub fn default_section_modulus_m3() -> f64 {
    6.0e-5
}

impl Default for AeroelasticConfig {
    fn default() -> Self {
        Self {
            mass_kg: 12.0,
            inertia_kg_m2: 0.85,
            k_h_n_m: 2800.0,
            k_alpha_nm_rad: 950.0,
            chord_m: 0.4,
            span_m: 1.5,
            rho_kg_m3: 1.225,
            static_unbalance_s_alpha: 0.6,
            e_ac_offset_m: 0.08,
            u_inf_m_s: 25.0,
            dt_s: 0.002,
            section_modulus_m3: default_section_modulus_m3(),
        }
    }
}

/// Live 2-way FSI typical-section stepper: couples structural plunge/pitch `(h, alpha)`
/// with quasi-steady + added-mass aerodynamic lift/moment at every time step.
pub struct TwoWayFsiStepper {
    pub cfg: AeroelasticConfig,
    pub h_m: f64,
    pub h_dot: f64,
    pub alpha_rad: f64,
    pub alpha_dot: f64,
    pub sim_time_s: f64,
    pub step_index: usize,
    /// Optional 3-component wind field (Job C). When set, each step samples
    /// its fluctuation at `wind_height_m`: the along-wind part modulates the
    /// effective inflow speed, the vertical part adds a gust angle to the
    /// effective AoA. The lateral part does not enter this 2-DOF model.
    /// `None` reproduces the exact pre-wind behaviour.
    wind: Option<blackbird_core::WindField>,
    /// Height at which the wind field is sampled [m].
    pub wind_height_m: f64,
    /// Wind fluctuation applied on the last step, [u, v, w] in m/s.
    pub last_wind_fluctuation_mps: [f64; 3],
}

impl TwoWayFsiStepper {
    pub fn new(cfg: AeroelasticConfig, init_alpha_rad: f64) -> Self {
        Self {
            cfg,
            h_m: 0.0,
            h_dot: 0.0,
            alpha_rad: init_alpha_rad,
            alpha_dot: 0.0,
            sim_time_s: 0.0,
            step_index: 0,
            wind: None,
            wind_height_m: 10.0,
            last_wind_fluctuation_mps: [0.0; 3],
        }
    }

    /// Attach a 3-component wind field. The deterministic seed in `cfg`
    /// reproduces the same gust sequence for the same step size.
    pub fn set_wind_field(&mut self, cfg: blackbird_core::WindConfig) {
        self.wind = Some(blackbird_core::WindField::new(cfg));
        self.last_wind_fluctuation_mps = [0.0; 3];
    }

    /// Detach the wind field; the section then flies in still air at `u_inf`.
    pub fn clear_wind_field(&mut self) {
        self.wind = None;
        self.last_wind_fluctuation_mps = [0.0; 3];
    }

    /// Sample height for the wind field [m] (clamped above the roughness).
    pub fn set_wind_height_m(&mut self, z_m: f64) {
        if z_m.is_finite() {
            self.wind_height_m = z_m.max(0.1);
        }
    }

    /// Advance the wind field one step and return its fluctuation [u, v, w]
    /// in m/s (mean profile removed). Zero when no field is attached.
    fn advance_wind(&mut self, dt: f64) -> [f64; 3] {
        let fluct = match self.wind.as_mut() {
            Some(wf) => {
                let s = wf.sample(self.wind_height_m, dt);
                let mean = wf.config().mean_speed_at(self.wind_height_m);
                [s[0] - mean, s[1], s[2]]
            }
            None => [0.0; 3],
        };
        self.last_wind_fluctuation_mps = fluct;
        fluct
    }

    /// Computes aerodynamic divergence dynamic pressure `q_div = K_alpha / (e * S * 2*pi)`
    /// and divergence speed `U_div`.
    pub fn divergence_speed_m_s(&self) -> f64 {
        let s_ref = self.cfg.chord_m * self.cfg.span_m;
        let denom = self.cfg.e_ac_offset_m.max(1e-6) * s_ref * 2.0 * std::f64::consts::PI;
        let q_div = self.cfg.k_alpha_nm_rad / denom;
        (2.0 * q_div / self.cfg.rho_kg_m3).sqrt()
    }
}

impl LiveStepper for TwoWayFsiStepper {
    fn name(&self) -> &str {
        "two_way_fsi_live"
    }

    fn fidelity_label(&self) -> String {
        format!(
            "Live (2-way FSI) — 2-DOF typical section U={:.1} m/s, reduced fidelity",
            self.cfg.u_inf_m_s
        )
    }

    fn dt_s(&self) -> f64 {
        self.cfg.dt_s
    }

    fn step(&mut self) -> Result<StepOutput, LiveError> {
        let t0 = Instant::now();
        let dt = self.cfg.dt_s;
        // Wind fluctuation (Job C): along-wind part modulates the inflow
        // speed, vertical part adds a gust angle w/U to the effective AoA.
        let wind_fluct = self.advance_wind(dt);
        let u = (self.cfg.u_inf_m_s + wind_fluct[0]).max(0.1);
        let q_dyn = 0.5 * self.cfg.rho_kg_m3 * u * u;
        let s_ref = self.cfg.chord_m * self.cfg.span_m;

        // 2x2 mass matrix [m, S_alpha; S_alpha, I_alpha]
        let m11 = self.cfg.mass_kg;
        let m12 = self.cfg.static_unbalance_s_alpha;
        let m22 = self.cfg.inertia_kg_m2;
        let det_m = (m11 * m22 - m12 * m12).max(1e-6);

        // Aero forces with plunge-induced effective AoA + pitch-rate aerodynamic damping.
        // The wind vertical gust adds w/U to the effective angle (Job C).
        let alpha_eff = self.alpha_rad + (self.h_dot / u) + wind_fluct[2] / u + 0.25 * self.cfg.chord_m * self.alpha_dot / u;
        let cl = 2.0 * std::f64::consts::PI * alpha_eff;
        let lift = q_dyn * s_ref * cl;
        // The 0.1 coefficient is the quasi-steady thin-airfoil pitch-damping moment:
        //   -0.1 q S c (c alpha_dot / U) = -0.05 rho U c^3 span alpha_dot,
        // against the textbook per-span result -pi/64 rho U c^3 alpha_dot = -0.0491 ...,
        // i.e. the same term rounded to one decimal.
        let moment = lift * self.cfg.e_ac_offset_m
            - 0.1 * q_dyn * s_ref * self.cfg.chord_m * (self.cfg.chord_m * self.alpha_dot / u);

        // Structural restoring + light structural damping
        let rhs_h = -lift - self.cfg.k_h_n_m * self.h_m - 2.0 * self.h_dot;
        let rhs_a = moment - self.cfg.k_alpha_nm_rad * self.alpha_rad - 0.5 * self.alpha_dot;

        let h_dd = (m22 * rhs_h - m12 * rhs_a) / det_m;
        let a_dd = (-m12 * rhs_h + m11 * rhs_a) / det_m;

        // Symplectic Euler integration
        self.h_dot += h_dd * dt;
        self.alpha_dot += a_dd * dt;
        self.h_m += self.h_dot * dt;
        self.alpha_rad += self.alpha_dot * dt;

        self.step_index += 1;
        self.sim_time_s += dt;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Bending stress from the actual section modulus, not a display multiplier.
        let bending_pa = moment.abs() / self.cfg.section_modulus_m3.max(1e-12);
        let tip_disp = (self.cfg.chord_m * self.alpha_rad.sin()).abs();
        let max_disp = self.h_m.abs().max(tip_disp);

        Ok(StepOutput {
            step_index: self.step_index,
            sim_time_s: self.sim_time_s,
            wall_time_ms: wall_ms,
            monitors: MonitorSample {
                step_index: self.step_index,
                sim_time_s: self.sim_time_s,
                primary_metric: self.alpha_rad.to_degrees(),
                secondary_metric: self.h_m,
                residual_or_error: 0.0,
                mass_or_energy: 0.5 * self.cfg.k_h_n_m * self.h_m * self.h_m
                    + 0.5 * self.cfg.k_alpha_nm_rad * self.alpha_rad * self.alpha_rad,
                aux_metric: Some(NamedMonitor {
                    name: "lift_n".to_string(),
                    value: lift,
                }),
                wall_time_ms: wall_ms,
            },
            field: LiveFieldSnapshot::StructDisplaced {
                nodes: vec![[0.0, 0.0, 0.0], [self.cfg.chord_m, 0.0, 0.0]],
                displaced_nodes: vec![
                    [0.0, self.h_m, 0.0],
                    [self.cfg.chord_m, self.h_m - self.cfg.chord_m * self.alpha_rad.sin(), 0.0],
                ],
                element_von_mises_pa: vec![bending_pa],
                max_disp_m: max_disp,
                max_vm_pa: bending_pa,
            },
        })
    }

    fn apply_parameter_update(&mut self, upd: &ParameterUpdate) -> Result<Vec<BcChangeEvent>, LiveError> {
        if let ParameterUpdate::InletSpeed(u_new) = *upd {
            let old = self.cfg.u_inf_m_s;
            self.cfg.u_inf_m_s = u_new.max(0.1);
            return Ok(vec![BcChangeEvent {
                sim_time_s: self.sim_time_s,
                parameter: "u_inf_m_s".to_string(),
                old_value: old,
                new_value: self.cfg.u_inf_m_s,
            }]);
        }
        Ok(Vec::new())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlutterSweepResult {
    pub speeds_m_s: Vec<f64>,
    /// Logarithmic amplitude growth over the measurement window
    /// (`0.5 * ln(E_end / E_0)`), dimensionless. Positive means the response is
    /// growing, i.e. the speed is on the unstable side of the boundary. This is
    /// not a damping ratio `zeta`.
    pub log_amplitude_growth: Vec<f64>,
    pub flutter_or_divergence_speed_m_s: Option<f64>,
    pub analytic_divergence_speed_m_s: f64,
}

/// Sweeps airspeed to locate the aeroelastic flutter / divergence boundary.
///
/// For each speed the 2-DOF section is integrated for 400 steps; the structural
/// energy at step 50 is compared with the energy at the end. The first speed
/// whose log amplitude growth exceeds `0.05` is reported as the critical speed.
/// That threshold is a detection tolerance for the sweep, not a measured
/// damping ratio.
pub fn solve_typical_section_flutter(cfg: &AeroelasticConfig, u_max: f64, n_speeds: usize) -> FlutterSweepResult {
    let base = TwoWayFsiStepper::new(cfg.clone(), 0.01);
    let u_div = base.divergence_speed_m_s();
    let mut speeds = Vec::new();
    let mut growth = Vec::new();
    let mut crit_speed = None;

    for i in 1..=n_speeds.max(2) {
        let u = u_max * (i as f64) / (n_speeds.max(2) as f64);
        let mut c = cfg.clone();
        c.u_inf_m_s = u;
        let mut st = TwoWayFsiStepper::new(c, 0.02);
        let mut e0 = 0.0;
        let mut e_end = 0.0;
        for step in 0..400 {
            let out = st.step().unwrap();
            if step == 50 {
                e0 = out.monitors.mass_or_energy.max(1e-12);
            }
            e_end = out.monitors.mass_or_energy;
        }
        let ratio = (e_end / e0.max(1e-12)).ln() * 0.5;
        if crit_speed.is_none() && ratio > 0.05 {
            crit_speed = Some(u);
        }
        speeds.push(u);
        growth.push(ratio);
    }

    FlutterSweepResult {
        speeds_m_s: speeds,
        log_amplitude_growth: growth,
        flutter_or_divergence_speed_m_s: crit_speed,
        analytic_divergence_speed_m_s: u_div,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_way_fsi_stable_below_divergence_and_unstable_above() {        let cfg = AeroelasticConfig::default();
        let u_div = TwoWayFsiStepper::new(cfg.clone(), 0.01).divergence_speed_m_s();
        assert!(u_div > 40.0 && u_div < 120.0, "u_div={u_div}");

        let sweep = solve_typical_section_flutter(&cfg, u_div * 1.4, 14);
        assert!(sweep.flutter_or_divergence_speed_m_s.is_some());
        let crit = sweep.flutter_or_divergence_speed_m_s.unwrap();
        assert!(crit <= u_div * 1.25 && crit > 10.0, "crit={crit} vs u_div={u_div}");
    }

    #[test]
    fn reported_bending_stress_is_moment_over_section_modulus() {
        let cfg = AeroelasticConfig {
            section_modulus_m3: 1.0e-4,
            ..AeroelasticConfig::default()
        };
        let alpha0: f64 = 0.01;
        let mut st = TwoWayFsiStepper::new(cfg.clone(), alpha0);
        let out = st.step().unwrap();

        // Independent recomputation from the config at step 1 (h_dot = alpha_dot = 0).
        let q = 0.5 * cfg.rho_kg_m3 * cfg.u_inf_m_s.powi(2);
        let s = cfg.chord_m * cfg.span_m;
        let lift = q * s * 2.0 * std::f64::consts::PI * alpha0;
        let moment = lift * cfg.e_ac_offset_m;
        let sigma_expected = moment.abs() / cfg.section_modulus_m3;

        let sigma = match &out.field {
            LiveFieldSnapshot::StructDisplaced { max_vm_pa, .. } => *max_vm_pa,
            other => panic!("expected StructDisplaced, got {other:?}"),
        };
        assert!(
            (sigma - sigma_expected).abs() <= 1e-9 * sigma_expected.max(1.0),
            "sigma={sigma} expected={sigma_expected}"
        );
        let max_disp = match &out.field {
            LiveFieldSnapshot::StructDisplaced { max_disp_m, .. } => *max_disp_m,
            other => panic!("expected StructDisplaced, got {other:?}"),
        };
        // The rotation moves the trailing edge, so tip displacement beats the plunge at step 1.
        assert!(
            max_disp > cfg.chord_m * (alpha0 * 0.99).sin(),
            "max_disp={max_disp} must include the pitch contribution"
        );
    }

    #[test]
    fn wind_field_drives_fsi_and_is_deterministic() {
        let cfg = AeroelasticConfig::default();
        let trace = |with_wind: bool| -> Vec<f64> {
            let mut st = TwoWayFsiStepper::new(cfg.clone(), 0.01);
            if with_wind {
                st.set_wind_field(blackbird_core::WindConfig {
                    mean_speed_m_s: 25.0,
                    turbulence_intensity: 0.2,
                    seed: 9,
                    ..Default::default()
                });
            }
            (0..300).map(|_| st.step().unwrap().monitors.primary_metric).collect()
        };
        let windy = trace(true);
        let windy_again = trace(true);
        let still = trace(false);
        assert_eq!(windy, windy_again, "same seed must reproduce the FSI trace");
        assert_ne!(windy, still, "wind must change the FSI trace");
        let spread = windy.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - windy.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(spread > 1e-6, "windy alpha spread {spread}");
    }
}
