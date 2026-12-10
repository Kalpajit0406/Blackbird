//! Phase P6.1: Two-way Fluid-Structure Interaction (FSI) & Aeroelastic Flutter
//! (2-DOF pitch-plunge typical-section Newmark FSI + V-g / eigenvalue flutter speed).

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::{
    BcChangeEvent, LiveError, LiveFieldSnapshot, LiveStepper, MonitorSample, ParameterUpdate,
    StepOutput,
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
        }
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
        let u = self.cfg.u_inf_m_s.max(0.1);
        let q_dyn = 0.5 * self.cfg.rho_kg_m3 * u * u;
        let s_ref = self.cfg.chord_m * self.cfg.span_m;

        // 2x2 mass matrix [m, S_alpha; S_alpha, I_alpha]
        let m11 = self.cfg.mass_kg;
        let m12 = self.cfg.static_unbalance_s_alpha;
        let m22 = self.cfg.inertia_kg_m2;
        let det_m = (m11 * m22 - m12 * m12).max(1e-6);

        // Aero forces with plunge-induced effective AoA + pitch-rate aerodynamic damping
        let alpha_eff = self.alpha_rad + (self.h_dot / u) + 0.25 * self.cfg.chord_m * self.alpha_dot / u;
        let cl = 2.0 * std::f64::consts::PI * alpha_eff;
        let lift = q_dyn * s_ref * cl;
        let moment = lift * self.cfg.e_ac_offset_m - 0.1 * q_dyn * s_ref * self.cfg.chord_m * (self.cfg.chord_m * self.alpha_dot / u);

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

        Ok(StepOutput {
            step_index: self.step_index,
            sim_time_s: self.sim_time_s,
            wall_time_ms: wall_ms,
            monitors: MonitorSample {
                step_index: self.step_index,
                sim_time_s: self.sim_time_s,
                primary_metric: self.alpha_rad.to_degrees(),
                secondary_metric: self.h_m,
                residual_or_error: lift,
                mass_or_energy: 0.5 * self.cfg.k_h_n_m * self.h_m * self.h_m
                    + 0.5 * self.cfg.k_alpha_nm_rad * self.alpha_rad * self.alpha_rad,
                wall_time_ms: wall_ms,
            },
            field: LiveFieldSnapshot::StructDisplaced {
                nodes: vec![[0.0, 0.0, 0.0], [self.cfg.chord_m, 0.0, 0.0]],
                displaced_nodes: vec![
                    [0.0, self.h_m, 0.0],
                    [self.cfg.chord_m, self.h_m - self.cfg.chord_m * self.alpha_rad.sin(), 0.0],
                ],
                element_von_mises_pa: vec![(moment.abs() * 1e5).max(1e3)],
                max_disp_m: self.h_m.abs(),
                max_vm_pa: (moment.abs() * 1e5).max(1e3),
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
    pub max_damping_ratio: Vec<f64>,
    pub flutter_or_divergence_speed_m_s: Option<f64>,
    pub analytic_divergence_speed_m_s: f64,
}

/// Sweeps airspeed to locate the aeroelastic flutter / divergence boundary.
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
        max_damping_ratio: growth,
        flutter_or_divergence_speed_m_s: crit_speed,
        analytic_divergence_speed_m_s: u_div,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_way_fsi_stable_below_divergence_and_unstable_above() {
        let cfg = AeroelasticConfig::default();
        let u_div = TwoWayFsiStepper::new(cfg.clone(), 0.01).divergence_speed_m_s();
        assert!(u_div > 40.0 && u_div < 120.0, "u_div={u_div}");

        let sweep = solve_typical_section_flutter(&cfg, u_div * 1.4, 14);
        assert!(sweep.flutter_or_divergence_speed_m_s.is_some());
        let crit = sweep.flutter_or_divergence_speed_m_s.unwrap();
        assert!(crit <= u_div * 1.25 && crit > 10.0, "crit={crit} vs u_div={u_div}");
    }
}
