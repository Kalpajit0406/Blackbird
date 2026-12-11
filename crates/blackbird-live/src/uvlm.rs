//! Phase L2: Live Unsteady Vortex Lattice Method (UVLM) with precomputed `faer`
//! bound-AIC LU factorization (§3A.5), trailing-edge wake shedding, and live
//! AoA / gust value-BC updates.

use std::f64::consts::PI;
use std::time::Instant;

use faer::Mat;
use faer::linalg::solvers::PartialPivLu;
use faer::prelude::Solve;

use crate::{
    BcChangeEvent, LiveError, LiveFieldSnapshot, LiveStepper, MonitorSample, ParameterUpdate,
    StepOutput,
};

/// Vortex-core regularisation for the Biot–Savart kernel, in `m^2` (added to
/// `|r1 x r2|^2`, so the core radius is about 3 mm). Without it the self-induced
/// velocity at a ring's own collocation point is singular. It must stay well
/// below the smallest panel so it perturbs the solution only near the core; with
/// the shipped discretisations the smallest panel is ~0.25 m.
pub const UVLM_DEFAULT_CORE_AREA_M2: f64 = 1e-5;

/// Default air density for the live UVLM (sea-level ISA). A field, not a literal
/// buried in the pressure loop, so a run at another altitude can set it.
pub const UVLM_DEFAULT_RHO_KG_M3: f64 = 1.225;

/// How many shed chordwise wake rows are kept. The wake is truncated aft of this
/// (oldest rings dropped), which is the usual steady-state compromise; it is
/// reported in the fidelity label so a truncated wake is never mistaken for a
/// fully resolved one.
pub const MAX_WAKE_ROWS: usize = 36;

#[derive(Debug, Clone)]
struct BoundPanel {
    // 4 ring corners: [le_in, le_out, te_out, te_in]
    corners: [[f64; 3]; 4],
    collocation: [f64; 3],
    normal: [f64; 3],
    chord: f64,
    span_dy: f64,
    chord_idx: usize,
}

#[derive(Debug, Clone)]
struct WakeRing {
    corners: [[f64; 3]; 4],
    gamma: f64,
}

pub struct UvlmWingStepper {
    pub span_m: f64,
    pub chord_m: f64,
    pub n_span: usize,
    pub n_chord: usize,
    pub u_inf: f64,
    pub alpha_deg: f64,
    pub gust_w_mps: f64,
    pub dt_s: f64,
    pub sim_time_s: f64,
    pub step_index: usize,
    panels: Vec<BoundPanel>,
    aic_lu: PartialPivLu<f64>,
    gamma_bound: Vec<f64>,
    gamma_prev: Vec<f64>,
    wake_rings: Vec<WakeRing>,
    max_wake_rows: usize,
    core_area_m2: f64,
    rho_kg_m3: f64,
    /// Signed induced-drag coefficient from the last step. The reported `cdi`
    /// monitor is its magnitude; this field keeps the sign so a flipped
    /// circulation convention cannot hide behind an `abs()`.
    pub last_cdi_signed: f64,
    /// Lift force (N) from the last step.
    pub last_lift_n: f64,
    /// Optional 3-component atmospheric wind field (Job C). When set, each
    /// step samples its fluctuation at `wind_height_m` and adds it to the
    /// inflow; the mean profile is NOT added (the stepper already flies at
    /// `u_inf`). `None` reproduces the exact pre-wind behaviour.
    wind: Option<blackbird_core::WindField>,
    /// Height at which the wind field is sampled [m].
    pub wind_height_m: f64,
    /// Wind fluctuation applied on the last step, [u, v, w] in m/s.
    pub last_wind_fluctuation_mps: [f64; 3],
}

fn biot_savart_segment(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    gamma: f64,
    core_area_m2: f64,
) -> [f64; 3] {
    let r1 = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let r2 = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
    let r0 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let r1_len = (r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]).sqrt();
    let r2_len = (r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]).sqrt();
    let r1xr2 = [
        r1[1] * r2[2] - r1[2] * r2[1],
        r1[2] * r2[0] - r1[0] * r2[2],
        r1[0] * r2[1] - r1[1] * r2[0],
    ];
    let norm2 = r1xr2[0] * r1xr2[0] + r1xr2[1] * r1xr2[1] + r1xr2[2] * r1xr2[2];
    if r1_len < 1e-8 || r2_len < 1e-8 || norm2 < 1e-12 {
        return [0.0; 3];
    }
    let dot1 = r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2];
    let dot2 = r0[0] * r2[0] + r0[1] * r2[1] + r0[2] * r2[2];
    let fac = (gamma / (4.0 * PI * (norm2 + core_area_m2))) * (dot1 / r1_len - dot2 / r2_len);
    [fac * r1xr2[0], fac * r1xr2[1], fac * r1xr2[2]]
}

fn vortex_ring_velocity(
    p: [f64; 3],
    c: &[[f64; 3]; 4],
    gamma: f64,
    core_area_m2: f64,
) -> [f64; 3] {
    let mut v = [0.0; 3];
    for k in 0..4 {
        let seg = biot_savart_segment(p, c[k], c[(k + 1) % 4], gamma, core_area_m2);
        v[0] += seg[0];
        v[1] += seg[1];
        v[2] += seg[2];
    }
    v
}

impl UvlmWingStepper {
    /// Builds the ring lattice, factors the bound AIC once, and validates the
    /// inputs. A zero panel count or a non-positive chord/span would divide by
    /// zero and sail NaN through every later step, so it is refused here.
    pub fn new(
        span_m: f64,
        chord_m: f64,
        n_span: usize,
        n_chord: usize,
        u_inf: f64,
        alpha_deg: f64,
        dt_s: f64,
    ) -> Result<Self, LiveError> {
        if !(span_m.is_finite() && span_m > 0.0) {
            return Err(LiveError::Solver(format!(
                "UVLM span_m must be finite and positive, got {span_m}"
            )));
        }
        if !(chord_m.is_finite() && chord_m > 0.0) {
            return Err(LiveError::Solver(format!(
                "UVLM chord_m must be finite and positive, got {chord_m}"
            )));
        }
        if n_span == 0 || n_chord == 0 {
            return Err(LiveError::Solver(format!(
                "UVLM needs at least one panel per direction, got {n_span}x{n_chord}"
            )));
        }
        if !(u_inf.is_finite() && u_inf > 0.0) {
            return Err(LiveError::Solver(format!(
                "UVLM u_inf must be finite and positive, got {u_inf}"
            )));
        }
        if !alpha_deg.is_finite() {
            return Err(LiveError::Solver(format!(
                "UVLM alpha_deg must be finite, got {alpha_deg}"
            )));
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(LiveError::Solver(format!(
                "UVLM dt_s must be finite and positive, got {dt_s}"
            )));
        }
        let dy = span_m / (n_span as f64);
        let dx = chord_m / (n_chord as f64);
        let mut panels = Vec::with_capacity(n_span * n_chord);

        for is in 0..n_span {
            let y0 = -0.5 * span_m + (is as f64) * dy;
            let y1 = y0 + dy;
            let ym = 0.5 * (y0 + y1);
            for ic in 0..n_chord {
                // Vortex ring shifted aft by 0.25*dx; collocation at 0.75*dx of panel
                let x_le = (ic as f64) * dx + 0.25 * dx;
                let x_te = x_le + dx;
                let x_col = (ic as f64) * dx + 0.75 * dx;
                panels.push(BoundPanel {
                    corners: [
                        [x_le, y0, 0.0],
                        [x_le, y1, 0.0],
                        [x_te, y1, 0.0],
                        [x_te, y0, 0.0],
                    ],
                    collocation: [x_col, ym, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    chord: dx,
                    span_dy: dy,
                    chord_idx: ic,
                });
            }
        }

        // Precompute & LU-factorize bound AIC matrix once (§3A.5)
        let n = panels.len();
        let aic = Mat::<f64>::from_fn(n, n, |i, j| {
            let v = vortex_ring_velocity(
                panels[i].collocation,
                &panels[j].corners,
                1.0,
                UVLM_DEFAULT_CORE_AREA_M2,
            );
            let nrm = panels[i].normal;
            v[0] * nrm[0] + v[1] * nrm[1] + v[2] * nrm[2]
        });
        let aic_lu = aic.partial_piv_lu();

        Ok(Self {
            span_m,
            chord_m,
            n_span,
            n_chord,
            u_inf,
            alpha_deg,
            gust_w_mps: 0.0,
            dt_s,
            sim_time_s: 0.0,
            step_index: 0,
            panels,
            aic_lu,
            gamma_bound: vec![0.0; n],
            gamma_prev: vec![0.0; n],
            wake_rings: Vec::new(),
            max_wake_rows: MAX_WAKE_ROWS,
            core_area_m2: UVLM_DEFAULT_CORE_AREA_M2,
            rho_kg_m3: UVLM_DEFAULT_RHO_KG_M3,
            last_cdi_signed: 0.0,
            last_lift_n: 0.0,
            wind: None,
            wind_height_m: 10.0,
            last_wind_fluctuation_mps: [0.0; 3],
        })
    }

    /// Reference area `S` (planform) in m^2.
    pub fn reference_area_m2(&self) -> f64 {
        self.span_m * self.chord_m
    }

    /// Wing aspect ratio `b^2 / S`.
    pub fn aspect_ratio(&self) -> f64 {
        self.span_m / self.chord_m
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
                .map_err(|e| format!("live UVLM wind config: {e}"))?,
        );
        self.last_wind_fluctuation_mps = [0.0; 3];
        Ok(())
    }

    /// Detach the wind field; the manual `gust_w_mps` BC then acts alone.
    pub fn clear_wind_field(&mut self) {
        self.wind = None;
        self.last_wind_fluctuation_mps = [0.0; 3];
    }

    /// Sample height for the wind field [m].
    ///
    /// Stored as given; `step` refuses a height that is not a real one. It used to
    /// be floored to `0.1 m`, so a wing at the ground sampled a gust from 0.1 m up.
    pub fn set_wind_height_m(&mut self, z_m: f64) {
        self.wind_height_m = z_m;
    }

    /// Advance the wind field one step and return its fluctuation [u, v, w]
    /// in m/s (mean profile removed). Zero when no field is attached.
    fn advance_wind(&mut self) -> Result<[f64; 3], LiveError> {
        let z = self.wind_height_m;
        if !(z.is_finite() && z >= 0.0) {
            return Err(LiveError::Solver(format!(
                "wind_height_m must be finite and not below the ground, got {z}; \
                 the log wind profile is undefined there"
            )));
        }
        let fluct = match self.wind.as_mut() {
            Some(wf) => {
                let s = wf
                    .sample(z, self.dt_s)
                    .map_err(|e| LiveError::Solver(e.to_string()))?;
                let mean = wf.config().mean_speed_at(z);
                [s[0] - mean, s[1], s[2]]
            }
            None => [0.0; 3],
        };
        self.last_wind_fluctuation_mps = fluct;
        Ok(fluct)
    }
}

impl LiveStepper for UvlmWingStepper {
    fn name(&self) -> &str {
        "uvlm_wing_live"
    }

    fn fidelity_label(&self) -> String {
        format!(
            "Live — UVLM {}x{} panels + {} wake rings, reduced fidelity — reportable numbers come from batch run",
            self.n_span,
            self.n_chord,
            self.wake_rings.len()
        )
    }

    fn dt_s(&self) -> f64 {
        self.dt_s
    }

    fn step(&mut self) -> Result<StepOutput, LiveError> {
        let t0 = Instant::now();
        let a_rad = self.alpha_deg.to_radians();
        // Wind fluctuation (Job C) adds to the inflow on all three axes;
        // the manual gust BC remains an additive vertical offset.
        let wind_fluct = self.advance_wind()?;
        let v_inf = [
            self.u_inf * a_rad.cos() + wind_fluct[0],
            wind_fluct[1],
            self.u_inf * a_rad.sin() + self.gust_w_mps + wind_fluct[2],
        ];

        // 1. RHS = -(V_inf + V_wake) . normal
        let n = self.panels.len();
        let rhs = Mat::<f64>::from_fn(n, 1, |i, _| {
            let mut vw = [0.0; 3];
            let col = self.panels[i].collocation;
            for wr in &self.wake_rings {
                let dv = vortex_ring_velocity(col, &wr.corners, wr.gamma, self.core_area_m2);
                vw[0] += dv[0];
                vw[1] += dv[1];
                vw[2] += dv[2];
            }
            let nrm = self.panels[i].normal;
            -((v_inf[0] + vw[0]) * nrm[0]
                + (v_inf[1] + vw[1]) * nrm[1]
                + (v_inf[2] + vw[2]) * nrm[2])
        });

        // 2. Back-substitute pre-factorized bound AIC (§3A.5)
        let sol = self.aic_lu.solve(&rhs);
        self.gamma_prev = self.gamma_bound.clone();
        for i in 0..n {
            self.gamma_bound[i] = sol[(i, 0)];
        }

        // 3. Compute unsteady Cp, CL, and CDi
        let s_ref = self.reference_area_m2();
        // The along-wind gust cannot cancel the freestream here: below that
        // point the section is in reversed flow and a normalising dynamic
        // pressure would be zero, so `cp = -dp/q` used to be floored and every
        // panel pressure read as an enormous number of the right sign.
        let u_eff = self.u_inf + wind_fluct[0];
        if u_eff <= 0.0 || !u_eff.is_finite() {
            return Err(LiveError::Solver(format!(
                "the along-wind gust {} m/s takes the inflow to {u_eff} m/s from \
                 u_inf {} m/s; reversed flow is outside the linear UVLM",
                wind_fluct[0], self.u_inf
            )));
        }
        let q_dyn = 0.5 * self.rho_kg_m3 * u_eff * u_eff;
        let mut lift = 0.0_f64;
        let mut drag_i = 0.0_f64;
        let mut cp_panels = Vec::with_capacity(n);

        for (i, p) in self.panels.iter().enumerate() {
            let gamma_eff = if p.chord_idx == 0 {
                self.gamma_bound[i]
            } else {
                self.gamma_bound[i] - self.gamma_bound[i - 1]
            };
            let d_gamma_dt = (self.gamma_bound[i] - self.gamma_prev[i]) / self.dt_s;
            let dp = self.rho_kg_m3 * (self.u_inf * gamma_eff / p.chord + d_gamma_dt);
            let cp = -dp / q_dyn;
            cp_panels.push(cp);
            lift += dp * p.chord * p.span_dy;

            // Induced downwash from streamwise trailing legs of bound + wake rings at bound vortex midpoint
            let p_bound = [
                0.5 * (p.corners[0][0] + p.corners[1][0]),
                0.5 * (p.corners[0][1] + p.corners[1][1]),
                0.5 * (p.corners[0][2] + p.corners[1][2]),
            ];
            let mut w_ind = 0.0_f64;
            for (j, pj) in self.panels.iter().enumerate() {
                let g = self.gamma_bound[j];
                w_ind += biot_savart_segment(
                    p_bound,
                    pj.corners[1],
                    pj.corners[2],
                    g,
                    self.core_area_m2,
                )[2];
                w_ind += biot_savart_segment(
                    p_bound,
                    pj.corners[3],
                    pj.corners[0],
                    g,
                    self.core_area_m2,
                )[2];
            }
            for wr in &self.wake_rings {
                w_ind += biot_savart_segment(
                    p_bound,
                    wr.corners[1],
                    wr.corners[2],
                    wr.gamma,
                    self.core_area_m2,
                )[2];
                w_ind += biot_savart_segment(
                    p_bound,
                    wr.corners[3],
                    wr.corners[0],
                    wr.gamma,
                    self.core_area_m2,
                )[2];
            }
            drag_i += -self.rho_kg_m3 * gamma_eff * w_ind * p.span_dy;
        }
        // No floor on the divisor. `u_eff` was refused above if it was not
        // positive, `rho_kg_m3` is the constant air density and `s_ref` is
        // `span * chord`, both validated positive in `new`, so `q_dyn * s_ref`
        // cannot be zero. The old `.max(1e-12)` was a floor that could never fire
        // and that would have hidden a zero reference area instead of reporting it.
        let qs = q_dyn * s_ref;
        debug_assert!(qs > 0.0, "the reference dynamic pressure must be positive");
        let cl = lift / qs;
        let cdi = drag_i.abs() / qs;
        self.last_cdi_signed = drag_i / qs;
        self.last_lift_n = lift;

        // 4. Convect existing wake downstream & shed new trailing-edge wake row
        let dx_adv = v_inf[0] * self.dt_s;
        let dz_adv = v_inf[2] * self.dt_s;
        for wr in &mut self.wake_rings {
            for c in &mut wr.corners {
                c[0] += dx_adv;
                c[2] += dz_adv;
            }
        }
        for is in 0..self.n_span {
            let te_idx = is * self.n_chord + (self.n_chord - 1);
            let te_p = &self.panels[te_idx];
            let p0 = te_p.corners[3];
            let p1 = te_p.corners[2];
            self.wake_rings.push(WakeRing {
                corners: [
                    p0,
                    p1,
                    [p1[0] + dx_adv, p1[1], p1[2] + dz_adv],
                    [p0[0] + dx_adv, p0[1], p0[2] + dz_adv],
                ],
                gamma: self.gamma_bound[te_idx],
            });
        }
        let max_rings = self.max_wake_rows * self.n_span;
        if self.wake_rings.len() > max_rings {
            let drop_n = self.wake_rings.len() - max_rings;
            self.wake_rings.drain(0..drop_n);
        }

        // Build WingCp mesh snapshot for live viewport
        let mut vertices = Vec::with_capacity(n * 4);
        let mut triangles = Vec::with_capacity(n * 2);
        let mut cp_verts = Vec::with_capacity(n * 4);
        for (i, p) in self.panels.iter().enumerate() {
            let base = vertices.len();
            vertices.extend_from_slice(&p.corners);
            triangles.push([base, base + 1, base + 2]);
            triangles.push([base, base + 2, base + 3]);
            cp_verts.extend_from_slice(&[cp_panels[i]; 4]);
        }
        let wake_vis: Vec<[[f64; 3]; 4]> = self.wake_rings.iter().map(|w| w.corners).collect();

        self.step_index += 1;
        self.sim_time_s += self.dt_s;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let monitors = MonitorSample {
            step_index: self.step_index,
            sim_time_s: self.sim_time_s,
            wall_time_ms: wall_ms,
            residual_or_error: 0.0,
            primary_metric: cl,
            secondary_metric: cdi,
            mass_or_energy: self.gamma_bound.iter().map(|g| g.abs()).sum(),
            aux_metric: None,
        };

        Ok(StepOutput {
            step_index: self.step_index,
            sim_time_s: self.sim_time_s,
            wall_time_ms: wall_ms,
            monitors,
            field: LiveFieldSnapshot::WingCp {
                vertices,
                triangles,
                cp: cp_verts,
                wake_rings: wake_vis,
            },
        })
    }

    fn apply_parameter_update(
        &mut self,
        upd: &ParameterUpdate,
    ) -> Result<Vec<BcChangeEvent>, LiveError> {
        match *upd {
            ParameterUpdate::AoA(new_a) => {
                let old = self.alpha_deg;
                self.alpha_deg = new_a;
                Ok(vec![BcChangeEvent {
                    sim_time_s: self.sim_time_s,
                    parameter: "alpha_deg".to_string(),
                    old_value: old,
                    new_value: new_a,
                }])
            }
            ParameterUpdate::GustAmplitude(new_g) => {
                let old = self.gust_w_mps;
                self.gust_w_mps = new_g;
                Ok(vec![BcChangeEvent {
                    sim_time_s: self.sim_time_s,
                    parameter: "gust_w_mps".to_string(),
                    old_value: old,
                    new_value: new_g,
                }])
            }
            _ => Err(LiveError::UnsupportedParameter(format!("{upd:?}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LiveStepper;

    fn test_wind_cfg() -> blackbird_core::WindConfig {
        blackbird_core::WindConfig {
            mean_speed_m_s: 12.0,
            turbulence_intensity: 0.2,
            seed: 5,
            ..Default::default()
        }
    }

    #[test]
    fn wind_field_drives_gust_bc_and_is_deterministic() {
        let lift_trace = |with_wind: bool| -> Vec<f64> {
            let mut st = UvlmWingStepper::new(2.0, 0.3, 8, 3, 12.0, 2.0, 0.005).unwrap();
            if with_wind {
                st.set_wind_field(test_wind_cfg()).expect("valid wind config");
            }
            (0..120).map(|_| st.step().unwrap().monitors.primary_metric).collect()
        };
        let windy = lift_trace(true);
        let windy_again = lift_trace(true);
        let still = lift_trace(false);
        assert_eq!(windy, windy_again, "same seed must reproduce the gust trace");
        assert_ne!(windy, still, "wind must change the lift trace");
        let spread = windy.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - windy.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(spread > 1e-6, "windy lift spread {spread}");
    }

    #[test]
    fn wind_clear_restores_still_air_trace() {
        let mut with = UvlmWingStepper::new(2.0, 0.3, 8, 3, 12.0, 2.0, 0.005).unwrap();
        let mut still = UvlmWingStepper::new(2.0, 0.3, 8, 3, 12.0, 2.0, 0.005).unwrap();
        with.set_wind_field(test_wind_cfg()).expect("valid wind config");
        with.clear_wind_field();
        for _ in 0..30 {
            assert_eq!(
                with.step().unwrap().monitors.primary_metric,
                still.step().unwrap().monitors.primary_metric
            );
        }
    }
}
