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

impl AeroelasticConfig {
    /// Refuse a typical section with a term the integrator cannot divide by, and
    /// a mass matrix that is not positive definite.
    ///
    /// The mass matrix `[m, S; S, I]` is inverted every step. Its determinant can
    /// be zero or **negative** (`S^2 > m I`, a static unbalance larger than the
    /// section can carry), and a negative determinant used to be floored to
    /// `1e-6`: the sign flip produced huge accelerations of the wrong sign and the
    /// run reported them as a flutter response. That is refused here instead.
    pub fn validate(&self) -> Result<(), String> {
        for (field, value) in [
            ("mass_kg", self.mass_kg),
            ("inertia_kg_m2", self.inertia_kg_m2),
            ("k_h_n_m", self.k_h_n_m),
            ("k_alpha_nm_rad", self.k_alpha_nm_rad),
            ("chord_m", self.chord_m),
            ("span_m", self.span_m),
            ("rho_kg_m3", self.rho_kg_m3),
            ("u_inf_m_s", self.u_inf_m_s),
            ("dt_s", self.dt_s),
            ("section_modulus_m3", self.section_modulus_m3),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(format!(
                    "AeroelasticConfig.{field} must be finite and positive, got {value}"
                ));
            }
        }
        if !self.static_unbalance_s_alpha.is_finite() {
            return Err(format!(
                "AeroelasticConfig.static_unbalance_s_alpha must be finite, got {}",
                self.static_unbalance_s_alpha
            ));
        }
        if !self.e_ac_offset_m.is_finite() {
            return Err(format!(
                "AeroelasticConfig.e_ac_offset_m must be finite, got {}",
                self.e_ac_offset_m
            ));
        }
        let det = self.mass_kg * self.inertia_kg_m2
            - self.static_unbalance_s_alpha * self.static_unbalance_s_alpha;
        if det <= 0.0 || !det.is_finite() {
            return Err(format!(
                "the mass matrix [m, S; S, I] must be positive definite, but \
                 m*I - S^2 = {} for m={}, I={}, S={}; the section cannot exist and \
                 its inverse is undefined",
                det, self.mass_kg, self.inertia_kg_m2, self.static_unbalance_s_alpha
            ));
        }
        Ok(())
    }
}

/// Live 2-way FSI typical-section stepper: couples structural plunge/pitch `(h, alpha)`
/// with the Theodorsen circulatory lift, carried in the time domain by the two
/// Wagner deficiency states.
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
    /// Use the Theodorsen circulatory lift (default `true`).
    ///
    /// `false` restores the old quasi-steady `2*pi*alpha` lift. It exists so the
    /// two boundaries can be measured against each other; it is not a tuning
    /// knob.
    pub theodorsen: bool,
    /// Wagner deficiency states, m/s. `d1 + d2` is the part of the downwash the
    /// circulatory lift has not reached yet.
    d1_mps: f64,
    d2_mps: f64,
    /// Downwash of the previous step, m/s, for the lag update.
    w_prev_mps: f64,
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
            theodorsen: true,
            d1_mps: 0.0,
            d2_mps: 0.0,
            w_prev_mps: 0.0,
        }
    }

    /// Attach a 3-component wind field. The deterministic seed in `cfg`
    /// reproduces the same gust sequence for the same step size.
    pub fn set_wind_field(
        &mut self,
        cfg: blackbird_core::WindConfig,
    ) -> Result<(), String> {
        // A bad wind config is refused at the point the caller attaches it, not
        // silently replaced by a field that produces `NaN` on the first step.
        self.wind = Some(
            blackbird_core::WindField::new(cfg)
                .map_err(|e| format!("live FSI wind config: {e}"))?,
        );
        self.last_wind_fluctuation_mps = [0.0; 3];
        Ok(())
    }

    /// Detach the wind field; the section then flies in still air at `u_inf`.
    pub fn clear_wind_field(&mut self) {
        self.wind = None;
        self.last_wind_fluctuation_mps = [0.0; 3];
    }

    /// Sample height for the wind field [m].
    ///
    /// The value is stored as given. It used to be floored to `0.1 m`, which meant
    /// a section running on the ground sampled wind from 0.1 m up and the reported
    /// gust belonged to a height nobody asked for. `step` refuses a height that is
    /// not a real one.
    pub fn set_wind_height_m(&mut self, z_m: f64) {
        self.wind_height_m = z_m;
    }

    /// Advance the wind field one step and return its fluctuation [u, v, w]
    /// in m/s (mean profile removed). Zero when no field is attached.
    fn advance_wind(&mut self, dt: f64) -> Result<[f64; 3], LiveError> {
        let z = self.wind_height_m;
        if !(z.is_finite() && z >= 0.0) {
            return Err(LiveError::Solver(format!(
                "wind_height_m must be finite and not below the ground, got {z}; \
                 the log wind profile is undefined there, and a floor would report \
                 a gust from a height that was not requested"
            )));
        }
        let fluct = match self.wind.as_mut() {
            Some(wf) => {
                let s = wf
                    .sample(z, dt)
                    .map_err(|e| LiveError::Solver(e.to_string()))?;
                let mean = wf.config().mean_speed_at(z);
                [s[0] - mean, s[1], s[2]]
            }
            None => [0.0; 3],
        };
        self.last_wind_fluctuation_mps = fluct;
        Ok(fluct)
    }

    /// Computes aerodynamic divergence dynamic pressure `q_div = K_alpha / (e * S * 2*pi)`
    /// and divergence speed `U_div`.
    ///
    /// When the aerodynamic centre is not ahead of the elastic axis there is no
    /// divergent moment at any speed, and the answer is infinite. The old form
    /// floored the a.c. offset to `1e-6 m`, which invented a finite divergence
    /// speed for a section that cannot diverge.
    pub fn divergence_speed_m_s(&self) -> f64 {
        let s_ref = self.cfg.chord_m * self.cfg.span_m;
        let denom = self.cfg.e_ac_offset_m * s_ref * 2.0 * std::f64::consts::PI;
        if denom <= 0.0 {
            return f64::INFINITY;
        }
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
        self.cfg.validate().map_err(LiveError::Solver)?;
        let wind_fluct = self.advance_wind(dt)?;
        // The along-wind gust is allowed to exceed the freestream, at which point
        // the section is in reversed flow and every term below changes sign. This
        // 2-DOF linear model cannot represent that, so it stops and names the
        // numbers. It used to floor the speed at 0.1 m/s and solve a section
        // flying at 0.1 m/s while reporting a normal flutter trace.
        let u = self.cfg.u_inf_m_s + wind_fluct[0];
        if u <= 0.0 || !u.is_finite() {
            return Err(LiveError::Solver(format!(
                "the along-wind gust {} m/s takes the inflow to {u} m/s from u_inf \
                 {} m/s; reversed flow is outside this 2-DOF quasi-steady model",
                wind_fluct[0], self.cfg.u_inf_m_s
            )));
        }
        let q_dyn = 0.5 * self.cfg.rho_kg_m3 * u * u;
        let s_ref = self.cfg.chord_m * self.cfg.span_m;

        // 2x2 mass matrix [m, S_alpha; S_alpha, I_alpha]
        let m11 = self.cfg.mass_kg;
        let m12 = self.cfg.static_unbalance_s_alpha;
        let m22 = self.cfg.inertia_kg_m2;
        // `AeroelasticConfig::validate` has already refused a non-positive
        // determinant, so this division is well posed.
        let det_m = m11 * m22 - m12 * m12;

        // Aero forces with plunge-induced effective AoA + pitch-rate aerodynamic damping.
        // The wind vertical gust adds w/U to the effective angle (Job C).
        let alpha_eff = self.alpha_rad + (self.h_dot / u) + wind_fluct[2] / u + 0.25 * self.cfg.chord_m * self.alpha_dot / u;
        // Theodorsen's circulatory lift, in the time domain.
        //
        // The Wagner function `phi(tau) = 1 - 0.165 e^{-0.0455 tau}
        // - 0.335 e^{-0.3 tau}` (tau = 2 U t / c) is the indicial lift of a
        // step in downwash, and its deficiency is carried by two first-order
        // states:
        //   dDi/dt = lambda_i (a_i * dw/dt - Di),  lambda_i = b_i * 2 U / c.
        // The circulatory lift is then `2 pi rho U c (w - D1 - D2)`, which is
        // the exact quasi-steady `2 pi alpha` for a steady downwash and lags it
        // while the section moves. Each state is advanced with the exact
        // solution for a linear `w` over the step, so a small `dt` cannot make
        // the lag go unstable on its own.
        let w_mps = u * alpha_eff;
        let w_dot = (w_mps - self.w_prev_mps) / dt;
        let mut cl = 2.0 * std::f64::consts::PI * alpha_eff;
        if self.theodorsen {
            let k_hz = 2.0 * u / self.cfg.chord_m;
            let (a1, b1) = (0.165, 0.0455);
            let (a2, b2) = (0.335, 0.3);
            let l1 = b1 * k_hz;
            let l2 = b2 * k_hz;
            let e1 = (-l1 * dt).exp();
            let e2 = (-l2 * dt).exp();
            // Exact step for a linear downwash: D(t+dt) = e^{-lambda dt} D
            // + a (dw/dt) (1 - e^{-lambda dt}) / lambda. The 1/lambda factor is
            // what makes D an m/s quantity; dropping it under-scales the lag.
            self.d1_mps = e1 * self.d1_mps + a1 * w_dot * (1.0 - e1) / l1;
            self.d2_mps = e2 * self.d2_mps + a2 * w_dot * (1.0 - e2) / l2;
            cl = 2.0 * std::f64::consts::PI * (w_mps - self.d1_mps - self.d2_mps) / u;
        }
        self.w_prev_mps = w_mps;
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
        let bending_pa = moment.abs() / self.cfg.section_modulus_m3;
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
            // A requested speed that is not a speed is refused by name. The old
            // `.max(0.1)` turned a request for 0 m/s into 0.1 m/s and reported the
            // substituted value as the new boundary condition.
            if !(u_new.is_finite() && u_new > 0.0) {
                return Err(LiveError::UnsupportedParameter(format!(
                    "InletSpeed({u_new}): u_inf_m_s must be finite and positive"
                )));
            }
            let old = self.cfg.u_inf_m_s;
            self.cfg.u_inf_m_s = u_new;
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
pub fn solve_typical_section_flutter(
    cfg: &AeroelasticConfig,
    u_max: f64,
    n_speeds: usize,
) -> Result<FlutterSweepResult, LiveError> {
    cfg.validate().map_err(LiveError::Solver)?;
    if !(u_max.is_finite() && u_max > 0.0) {
        return Err(LiveError::Solver(format!(
            "flutter sweep u_max must be finite and positive, got {u_max}"
        )));
    }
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
            // A step that refuses its own input must surface here, not panic the
            // caller (`unwrap` used to be safe only because `step` could not fail).
            let out = st.step()?;
            if step == 50 {
                e0 = out.monitors.mass_or_energy;
            }
            e_end = out.monitors.mass_or_energy;
        }
        // The growth rate is `0.5 * ln(E_end / E_50)`, so both ends must be
        // positive. They used to be floored at `1e-12`, which turned a section
        // that had gone to rest (`E = 0`, the *stable* answer) into a ratio of
        // `1e0` — a growth rate of 0 — and a diverging case whose energy had
        // collapsed numerically into a finite "growth". Neither is a measurement.
        if !(e0 > 0.0 && e0.is_finite()) {
            return Err(LiveError::Solver(format!(
                "flutter sweep at u = {u:.6} m/s: structural energy at step 50 is {e0}, so \
                 the log growth rate 0.5*ln(E_end/E_50) does not exist; the section has \
                 settled to rest or the integration has collapsed"
            )));
        }
        if !(e_end > 0.0 && e_end.is_finite()) {
            return Err(LiveError::Solver(format!(
                "flutter sweep at u = {u:.6} m/s: structural energy at the last step is \
                 {e_end}, so the log growth rate 0.5*ln(E_end/E_50) does not exist; the \
                 integration has collapsed"
            )));
        }
        let ratio = (e_end / e0).ln() * 0.5;
        if crit_speed.is_none() && ratio > 0.05 {
            crit_speed = Some(u);
        }
        speeds.push(u);
        growth.push(ratio);
    }

    Ok(FlutterSweepResult {
        speeds_m_s: speeds,
        log_amplitude_growth: growth,
        flutter_or_divergence_speed_m_s: crit_speed,
        analytic_divergence_speed_m_s: u_div,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_way_fsi_stable_below_divergence_and_unstable_above() {
        let cfg = AeroelasticConfig::default();
        let u_div = TwoWayFsiStepper::new(cfg.clone(), 0.01).divergence_speed_m_s();
        assert!(u_div > 40.0 && u_div < 120.0, "u_div={u_div}");

        let sweep = solve_typical_section_flutter(&cfg, u_div * 1.4, 14).unwrap();
        assert!(sweep.flutter_or_divergence_speed_m_s.is_some());
        let crit = sweep.flutter_or_divergence_speed_m_s.unwrap();
        assert!(crit <= u_div * 1.25 && crit > 10.0, "crit={crit} vs u_div={u_div}");
    }

    /// The along-wind gust can exceed the freestream. That is reversed flow, which
    /// this 2-DOF quasi-steady section cannot state, and `step` used to floor it at
    /// 0.1 m/s -- solving a section flying at 0.1 m/s and reporting the result as a
    /// normal flutter trace. It now stops and names both numbers.
    #[test]
    fn a_gust_that_stops_the_inflow_is_refused_not_floored() {
        let cfg = AeroelasticConfig {
            u_inf_m_s: 0.05,
            ..AeroelasticConfig::default()
        };
        let mut st = TwoWayFsiStepper::new(cfg, 0.01);
        st.set_wind_field(blackbird_core::WindConfig {
            mean_speed_m_s: 25.0,
            turbulence_intensity: 0.2,
            seed: 3,
            ..Default::default()
        })
        .expect("valid wind config");
        let mut err = None;
        for _ in 0..400 {
            match st.step() {
                Ok(_) => {}
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        let msg = err
            .expect("a gust past the freestream must be refused, not floored")
            .to_string();
        assert!(msg.contains("reversed flow"), "{msg}");
        assert!(msg.contains("u_inf"), "{msg}");
    }

    /// A mass matrix that is not positive definite has no inverse. The old
    /// `.max(1e-6)` replaced a zero *or negative* determinant with 1e-6: the sign
    /// flip produced accelerations of the wrong sign, and a static unbalance larger
    /// than the section can carry read as a strong flutter response.
    #[test]
    fn a_mass_matrix_that_cannot_be_inverted_is_refused() {
        for (m, i, s_alpha) in [(1.0, 1.0, 1.0), (1.0, 1.0, 2.0), (1.0, 1.0, -3.0)] {
            let cfg = AeroelasticConfig {
                mass_kg: m,
                inertia_kg_m2: i,
                static_unbalance_s_alpha: s_alpha,
                ..AeroelasticConfig::default()
            };
            let mut st = TwoWayFsiStepper::new(cfg, 0.01);
            let msg = st
                .step()
                .expect_err("an impossible section must be refused")
                .to_string();
            assert!(msg.contains("positive definite"), "{msg}");
            assert!(msg.contains("m*I - S^2"), "{msg}");
        }
        // And the sweep refuses before it starts, rather than panicking on `unwrap`.
        let cfg = AeroelasticConfig {
            mass_kg: 1.0,
            inertia_kg_m2: 1.0,
            static_unbalance_s_alpha: 2.0,
            ..AeroelasticConfig::default()
        };
        assert!(solve_typical_section_flutter(&cfg, 100.0, 8).is_err());
    }

    /// `sigma = M / W` with `W` floored to 1e-12 is not a stress: a zero section
    /// modulus is an infinitely thin spar and produced an enormous number instead of
    /// a refusal.
    #[test]
    fn a_zero_section_modulus_is_refused_not_floored() {
        let cfg = AeroelasticConfig {
            section_modulus_m3: 0.0,
            ..AeroelasticConfig::default()
        };
        let mut st = TwoWayFsiStepper::new(cfg, 0.01);
        let msg = st.step().expect_err("W = 0 must be refused").to_string();
        assert!(msg.contains("section_modulus_m3"), "{msg}");

        // A negative W is the same mistake with a sign in front.
        let cfg = AeroelasticConfig {
            section_modulus_m3: -1.0e-4,
            ..AeroelasticConfig::default()
        };
        let mut st = TwoWayFsiStepper::new(cfg, 0.01);
        assert!(st.step().is_err());
    }

    /// A requested inlet speed of zero used to become 0.1 m/s through `.max(0.1)`,
    /// and the substituted value was reported as the new boundary condition.
    #[test]
    fn a_requested_inlet_speed_that_is_not_a_speed_is_refused() {
        let mut st = TwoWayFsiStepper::new(AeroelasticConfig::default(), 0.01);
        for bad in [0.0, -5.0, f64::NAN, f64::INFINITY] {
            let err = st
                .apply_parameter_update(&ParameterUpdate::InletSpeed(bad))
                .expect_err("a non-speed must be refused");
            assert!(err.to_string().contains("InletSpeed"), "{err}");
            assert!(
                (st.cfg.u_inf_m_s - AeroelasticConfig::default().u_inf_m_s).abs() < 1e-12,
                "a refused update must leave the boundary condition alone"
            );
        }
        // A real speed still applies.
        st.apply_parameter_update(&ParameterUpdate::InletSpeed(31.0))
            .unwrap();
        assert!((st.cfg.u_inf_m_s - 31.0).abs() < 1e-12);
    }

    /// A section whose aerodynamic centre is not ahead of the elastic axis has no
    /// divergent moment at any speed. The old `e_ac_offset_m.max(1e-6)` invented a
    /// finite divergence speed for it.
    #[test]
    fn a_statically_stable_section_has_no_finite_divergence_speed() {
        for e in [0.0, -0.05] {
            let cfg = AeroelasticConfig {
                e_ac_offset_m: e,
                ..AeroelasticConfig::default()
            };
            let st = TwoWayFsiStepper::new(cfg, 0.01);
            assert_eq!(
                st.divergence_speed_m_s(),
                f64::INFINITY,
                "e_ac_offset_m = {e} cannot diverge"
            );
        }
        // The default section still has a finite one, checked against the formula.
        let cfg = AeroelasticConfig::default();
        let st = TwoWayFsiStepper::new(cfg.clone(), 0.01);
        let s_ref = cfg.chord_m * cfg.span_m;
        let q_div = cfg.k_alpha_nm_rad / (cfg.e_ac_offset_m * s_ref * 2.0 * std::f64::consts::PI);
        let expect = (2.0 * q_div / cfg.rho_kg_m3).sqrt();
        assert!((st.divergence_speed_m_s() - expect).abs() < 1e-9);
    }

    /// The wind sample height was floored to 0.1 m in the setter, so a section at
    /// the ground sampled a gust from a height nobody asked for. Ground level is
    /// legal (the profile is zero there); below ground is refused.
    #[test]
    fn the_wind_sample_height_is_not_moved_by_the_setter() {
        let mut st = TwoWayFsiStepper::new(AeroelasticConfig::default(), 0.01);
        st.set_wind_field(blackbird_core::WindConfig::default())
            .expect("valid wind config");
        st.set_wind_height_m(0.0);
        assert_eq!(st.wind_height_m, 0.0, "the setter must store what it was given");
        assert!(st.step().is_ok(), "ground level is a legal sample height");

        for bad in [-1.0, f64::NAN] {
            let mut st = TwoWayFsiStepper::new(AeroelasticConfig::default(), 0.01);
            st.set_wind_field(blackbird_core::WindConfig::default())
                .expect("valid wind config");
            st.set_wind_height_m(bad);
            let msg = st.step().expect_err("a bad height must be refused").to_string();
            assert!(msg.contains("wind_height_m"), "{msg}");
        }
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

        // The lift the step reported, not a recomputed quasi-steady one: since
        // item 10 the section carries Theodorsen's circulatory lift, whose
        // response to the impulsive start is Wagner's `phi(0) = 0.5` of the
        // steady value, not the full `2 pi alpha`. The stress is what this test
        // checks; the aerodynamic model is checked by its own gate.
        let q = 0.5 * cfg.rho_kg_m3 * cfg.u_inf_m_s.powi(2);
        let s = cfg.chord_m * cfg.span_m;
        let steady = q * s * 2.0 * std::f64::consts::PI * alpha0;
        let lift = out.monitors.aux_metric.expect("the step reports its lift").value;
        let start_ratio = lift / steady;
        println!("step-1 lift / steady lift = {start_ratio:.4} (Wagner phi(0) = 0.5)");
        assert!(
            (start_ratio - 0.5).abs() < 0.05,
            "the impulsive start must give about half the steady lift, got {start_ratio:.4}"
        );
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
                })
                .expect("valid wind config");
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

    /// Log amplitude growth of a section held at `u` with the given lift model.
    ///
    /// Measured over steps 1000..3000, so the impulsive start is not in the
    /// window. Positive means the motion is growing there.
    fn growth_rate(u_m_s: f64, unsteady: bool) -> f64 {
        let mut c = AeroelasticConfig::default();
        c.u_inf_m_s = u_m_s;
        let mut st = TwoWayFsiStepper::new(c, 0.02);
        st.theodorsen = unsteady;
        let mut e1 = 0.0;
        let mut e2 = 0.0;
        for step in 0..3000 {
            let out = st.step().unwrap();
            if step == 1000 {
                e1 = out.monitors.mass_or_energy;
            }
            e2 = out.monitors.mass_or_energy;
        }
        assert!(e1 > 0.0 && e2 > 0.0, "energy at u = {u_m_s} is not positive");
        0.5 * (e2 / e1).ln()
    }

    /// Boundary speed where the growth crosses zero, by bisection on `u`.
    fn flutter_speed(unsteady: bool) -> (f64, f64, f64) {
        let mut lo = 2.0;
        let mut hi = 60.0;
        let g_lo = growth_rate(lo, unsteady);
        assert!(g_lo < 0.0, "growth at {lo} m/s is {g_lo}; the bracket is wrong");
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            let g = growth_rate(mid, unsteady);
            if g > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        (0.5 * (lo + hi), lo, hi)
    }

    /// Item 10 gate: the Theodorsen lift returns the steady `2 pi alpha` for a
    /// held section, it moves the flutter boundary from the quasi-steady one,
    /// and 0.8x of the Theodorsen boundary decays monotonically.
    #[test]
    fn theodorsen_lift_is_steady_limited_and_moves_the_flutter_boundary() {
        // Steady limit: a held section must see exactly 2 pi alpha once the
        // Wagner lag has died out.
        let cfg = AeroelasticConfig::default();
        let alpha0 = 0.02_f64;
        let mut st = TwoWayFsiStepper::new(cfg.clone(), alpha0);
        // Pin the kinematics so this measures the aerodynamic model alone.
        let mut lift = 0.0;
        for _ in 0..6000 {
            st.alpha_rad = alpha0;
            st.alpha_dot = 0.0;
            st.h_m = 0.0;
            st.h_dot = 0.0;
            lift = st.step().unwrap().monitors.aux_metric.unwrap().value;
        }
        let q = 0.5 * cfg.rho_kg_m3 * cfg.u_inf_m_s.powi(2);
        let s = cfg.chord_m * cfg.span_m;
        let expect = q * s * 2.0 * std::f64::consts::PI * alpha0;
        let rel = (lift - expect).abs() / expect;
        println!("steady limit: lift {lift:.6} N, 2*pi*alpha {expect:.6} N, rel {rel:.3e}");
        assert!(rel < 1.0e-3, "the Theodorsen lift must settle to 2*pi*alpha, rel {rel:.3e}");

        // Boundary by zero crossing of the measured growth, for both models.
        let (u_th, lo_th, hi_th) = flutter_speed(true);
        let (u_qs, lo_qs, hi_qs) = flutter_speed(false);
        let u_div = TwoWayFsiStepper::new(cfg.clone(), 0.01).divergence_speed_m_s();
        println!(
            "flutter boundary: Theodorsen {u_th:.3} m/s (bracket {lo_th:.3}..{hi_th:.3}), \
             quasi-steady {u_qs:.3} m/s (bracket {lo_qs:.3}..{hi_qs:.3}), divergence {u_div:.3} m/s"
        );
        println!(
            "Theodorsen moves the boundary {:.2}% from the quasi-steady value",
            100.0 * (u_th - u_qs) / u_qs
        );
        assert!(u_qs > 0.0 && u_th > 0.0);
        assert!(
            (u_th - u_qs).abs() / u_qs > 1e-3,
            "the unsteady lift must move the boundary from the quasi-steady one"
        );

        // 0.8x of the boundary: the half-window peak amplitude must fall in every
        // window, not just between the ends.
        let mut c = AeroelasticConfig::default();
        c.u_inf_m_s = 0.8 * u_th;
        let mut st = TwoWayFsiStepper::new(c, 0.02);
        let mut peaks = Vec::new();
        for w in 0..6 {
            let mut peak = 0.0_f64;
            for _ in 0..300 {
                let out = st.step().unwrap();
                peak = peak.max(out.monitors.secondary_metric.abs());
            }
            peaks.push(peak);
            println!("  0.8x window {w}: peak |h| {peak:.6e}");
        }
        for i in 1..peaks.len() {
            assert!(
                peaks[i] < peaks[i - 1],
                "0.8x of the boundary must decay monotonically: window {i} peak {:.6e} \
                 is not below window {} peak {:.6e}",
                peaks[i],
                i - 1,
                peaks[i - 1]
            );
        }
        println!(
            "monotone decay at 0.8x ({:.3} m/s): {:.3e} -> {:.3e} over 6 windows",
            0.8 * u_th,
            peaks[0],
            peaks[peaks.len() - 1]
        );
    }
}
