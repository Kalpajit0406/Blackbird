//! Phase L1: Live D3Q19 GPU/CPU cylinder vortex-shedding stepper (`Re = 100`)
//! with online Strouhal number, Q-criterion, Cabral-Leedom LIC, tracer pathlines,
//! and upstream streakline injection.

use std::time::Instant;

use blackbird_gpu::CylinderLbmStepper;

use crate::{
    BcChangeEvent, LiveError, LiveFieldSnapshot, LiveStepper, MonitorSample, NamedMonitor,
    ParameterUpdate, StepOutput,
};

pub struct CylinderLiveStepper {
    inner: CylinderLbmStepper,
    substeps_per_frame: usize,
    dt_s: f64,
    sim_time_s: f64,
    frame_step: usize,
    re: f64,
    cl_history: Vec<(f64, f64)>, // (lbm_steps, cl)
    cd_history: Vec<f64>,
    pub particles: Vec<[f64; 2]>,
    pub streaklines: Vec<Vec<[f64; 2]>>,
    /// Optional 3-component wind field (Job C). The lattice field is in
    /// lattice units, so the field's fluctuation is scaled by
    /// `u_inlet / wind_reference_speed_m_s` on advection only — the mean
    /// profile never enters the lattice solve. `None` reproduces the exact
    /// pre-wind behaviour.
    wind: Option<blackbird_core::WindField>,
    /// Height at which the wind field is sampled [m].
    pub wind_height_m: f64,
    /// Physical wind speed that maps to the current lattice inlet speed [m/s].
    pub wind_reference_speed_m_s: f64,
    /// Wind fluctuation applied on the last step, lattice units, [u, v].
    pub last_wind_fluctuation_lattice: [f64; 2],
}

impl CylinderLiveStepper {
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        re: f64,
        u_inlet: f64,
        substeps_per_frame: usize,
        dt_s: f64,
    ) -> Result<Self, LiveError> {
        let cx = (nx as f64) * 0.25;
        let cy = (ny as f64) * 0.5;
        let r = 6.0_f64; // D_eff = 13.0 lattice cells (~5.1% blockage at ny=256)
        let inner = CylinderLbmStepper::new(nx, ny, nz, cx, cy, r, re, u_inlet)
            .map_err(|e| LiveError::Solver(e.to_string()))?;
        let particles: Vec<[f64; 2]> = (0..64)
            .map(|i| [4.0, (ny as f64) * (0.15 + 0.7 * (i as f64) / 63.0)])
            .collect();
        let streaklines = vec![Vec::new(); 8];
        Ok(Self {
            inner,
            substeps_per_frame: substeps_per_frame.max(1),
            dt_s,
            sim_time_s: 0.0,
            frame_step: 0,
            re,
            cl_history: Vec::new(),
            cd_history: Vec::new(),
            particles,
            streaklines,
            wind: None,
            wind_height_m: 10.0,
            wind_reference_speed_m_s: 10.0,
            last_wind_fluctuation_lattice: [0.0; 2],
        })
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
                .map_err(|e| format!("live cylinder wind config: {e}"))?,
        );
        self.last_wind_fluctuation_lattice = [0.0; 2];
        Ok(())
    }

    /// Detach the wind field; tracers then advect in the lattice field alone.
    pub fn clear_wind_field(&mut self) {
        self.wind = None;
        self.last_wind_fluctuation_lattice = [0.0; 2];
    }

    /// Sample height for the wind field [m].
    ///
    /// Stored as given; `step` refuses a height that is not a real one. It used to
    /// be floored to `0.1 m`, which moved a ground-level tracer's gust to 0.1 m.
    pub fn set_wind_height_m(&mut self, z_m: f64) {
        self.wind_height_m = z_m;
    }

    /// Physical wind speed that maps to the current lattice inlet speed [m/s]
    /// (kept positive so the scale factor stays finite).
    pub fn set_wind_reference_speed_m_s(&mut self, speed: f64) {
        if speed.is_finite() && speed > 0.0 {
            self.wind_reference_speed_m_s = speed;
        }
    }

    /// Advance the wind field one step and return its fluctuation in lattice
    /// units, [u, v] (mean profile removed, lateral part unused here).
    /// Zero when no field is attached.
    fn advance_wind(&mut self) -> Result<[f64; 2], LiveError> {
        let z = self.wind_height_m;
        if !(z.is_finite() && z >= 0.0) {
            return Err(LiveError::Solver(format!(
                "wind_height_m must be finite and not below the ground, got {z}; \
                 the log wind profile is undefined there"
            )));
        }
        // The field is in m/s and the lattice in cells; the reference speed is the
        // mapping. `max(1e-6)` used to turn a zero reference into a 1e6 amplification
        // of the gust, which then reached the tracer advection as real motion.
        let speed_ref = self.wind_reference_speed_m_s;
        if !(speed_ref.is_finite() && speed_ref > 0.0) {
            return Err(LiveError::Solver(format!(
                "wind_reference_speed_m_s must be finite and positive, got {speed_ref}"
            )));
        }
        let scale = self.inner.u_inlet / speed_ref;
        let fluct = match self.wind.as_mut() {
            Some(wf) => {
                let s = wf
                    .sample(z, self.dt_s)
                    .map_err(|e| LiveError::Solver(e.to_string()))?;
                let mean = wf.config().mean_speed_at(z);
                [(s[0] - mean) * scale, s[1] * scale]
            }
            None => [0.0; 2],
        };
        self.last_wind_fluctuation_lattice = fluct;
        Ok(fluct)
    }

    pub fn compute_q_criterion(nx: usize, ny: usize, ux: &[f64], uy: &[f64]) -> Vec<f64> {
        let mut q = vec![0.0_f64; nx * ny];
        for y in 1..(ny.saturating_sub(1)) {
            for x in 1..(nx.saturating_sub(1)) {
                let idx = y * nx + x;
                let dudx = 0.5 * (ux[idx + 1] - ux[idx - 1]);
                let dudy = 0.5 * (ux[idx + nx] - ux[idx - nx]);
                let dvdx = 0.5 * (uy[idx + 1] - uy[idx - 1]);
                let dvdy = 0.5 * (uy[idx + nx] - uy[idx - nx]);
                let omega_xy = 0.5 * (dudy - dvdx);
                let s_xy = 0.5 * (dudy + dvdx);
                let norm_omega2 = 2.0 * omega_xy * omega_xy;
                let norm_s2 = dudx * dudx + dvdy * dvdy + 2.0 * s_xy * s_xy;
                q[idx] = 0.5 * (norm_omega2 - norm_s2);
            }
        }
        q
    }

    /// Cabral & Leedom (1993) Line Integral Convolution (LIC) on the current solved field.
    pub fn compute_lic(nx: usize, ny: usize, ux: &[f64], uy: &[f64], kernel_len: usize) -> Vec<f64> {
        // Deterministic white noise texture
        let noise: Vec<f64> = (0..(nx * ny))
            .map(|i| {
                let h = ((i as u64).wrapping_mul(6364136223846793005).wrapping_add(1)) >> 33;
                (h as f64) / ((1u64 << 31) as f64)
            })
            .collect();
        let mut out = vec![0.5_f64; nx * ny];
        let step_ds = 0.7_f64;
        for y0 in 0..ny {
            for x0 in 0..nx {
                let mut sum = noise[y0 * nx + x0];
                let mut cnt = 1.0;
                for dir in [-1.0_f64, 1.0_f64] {
                    let mut x = x0 as f64;
                    let mut y = y0 as f64;
                    for _ in 0..kernel_len {
                        let ix = (x.round() as isize).clamp(0, nx as isize - 1) as usize;
                        let iy = (y.round() as isize).clamp(0, ny as isize - 1) as usize;
                        let u = ux[iy * nx + ix];
                        let v = uy[iy * nx + ix];
                        let mag = u.hypot(v);
                        if mag < 1e-8 {
                            break;
                        }
                        x += dir * (u / mag) * step_ds;
                        y += dir * (v / mag) * step_ds;
                        let jx = (x.round() as isize).clamp(0, nx as isize - 1) as usize;
                        let jy = (y.round() as isize).clamp(0, ny as isize - 1) as usize;
                        sum += noise[jy * nx + jx];
                        cnt += 1.0;
                    }
                }
                out[y0 * nx + x0] = sum / cnt;
            }
        }
        out
    }

    /// Online Strouhal number `St = f_shed * D / U_inlet` from `C_L(t)` upward zero-crossings
    /// over the most recent `tail` samples (ignoring early startup transients).
    pub fn estimate_strouhal(&self) -> Option<f64> {
        self.estimate_strouhal_tail(self.cl_history.len())
    }

    pub fn estimate_strouhal_tail(&self, tail: usize) -> Option<f64> {
        let n = self.cl_history.len();
        if n < 8 {
            return None;
        }
        let start = n.saturating_sub(tail);
        let slice = &self.cl_history[start..];
        let mut crossings = Vec::new();
        for w in slice.windows(2) {
            let (t0, c0) = w[0];
            let (t1, c1) = w[1];
            if c0 <= 0.0 && c1 > 0.0 {
                // The crossing test above guarantees `c1 - c0 > 0`, so the
                // interpolating fraction is well defined; the old `.max(1e-12)`
                // could never fire and would have placed a crossing at a wrong
                // time if a flat pair had ever got past the test.
                debug_assert!(c1 - c0 > 0.0);
                let frac = -c0 / (c1 - c0);
                crossings.push(t0 + frac * (t1 - t0));
            }
        }
        if crossings.len() < 2 {
            return None;
        }
        let periods: Vec<f64> = crossings.windows(2).map(|w| w[1] - w[0]).collect();
        let avg_period = periods.iter().sum::<f64>() / (periods.len() as f64);
        if avg_period <= 1e-6 {
            return None;
        }
        let f_shed = 1.0 / avg_period;
        Some(f_shed * self.inner.cyl_diameter / self.inner.u_inlet)
    }

    /// Mean drag over the most recent `tail` samples.
    ///
    /// `None` before any step has been recorded: the mean of no samples has no
    /// value, and `0.0` would read like a real zero-drag measurement.
    pub fn mean_cd_recent(&self, tail: usize) -> Option<f64> {
        let n = self.cd_history.len();
        if n == 0 {
            return None;
        }
        let start = n.saturating_sub(tail);
        Some(self.cd_history[start..].iter().sum::<f64>() / ((n - start) as f64))
    }

    /// Half peak-to-peak lift coefficient over the most recent `tail` samples.
    /// `None` when no sample has been recorded yet.
    pub fn cl_amplitude_recent(&self, tail: usize) -> Option<f64> {
        let n = self.cl_history.len();
        if n == 0 {
            return None;
        }
        let start = n.saturating_sub(tail);
        let max_cl = self.cl_history[start..]
            .iter()
            .map(|x| x.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let min_cl = self.cl_history[start..]
            .iter()
            .map(|x| x.1)
            .fold(f64::INFINITY, f64::min);
        Some(0.5 * (max_cl - min_cl))
    }

    fn advect_tracers(&mut self, ux: &[f64], uy: &[f64], wind_fluct: [f64; 2]) {
        let nx = self.inner.nx;
        let ny = self.inner.ny;
        let dt_adv = self.substeps_per_frame as f64;
        for p in &mut self.particles {
            let ix = (p[0].round() as isize).clamp(0, nx as isize - 1) as usize;
            let iy = (p[1].round() as isize).clamp(0, ny as isize - 1) as usize;
            p[0] += (ux[iy * nx + ix] + wind_fluct[0]) * dt_adv;
            p[1] += (uy[iy * nx + ix] + wind_fluct[1]) * dt_adv;
            if p[0] >= (nx - 2) as f64 || p[0] < 1.0 {
                p[0] = 4.0;
            }
        }
        // Streaklines injected from 8 upstream rake points
        for (k, sl) in self.streaklines.iter_mut().enumerate() {
            for pt in sl.iter_mut() {
                let ix = (pt[0].round() as isize).clamp(0, nx as isize - 1) as usize;
                let iy = (pt[1].round() as isize).clamp(0, ny as isize - 1) as usize;
                pt[0] += (ux[iy * nx + ix] + wind_fluct[0]) * dt_adv;
                pt[1] += (uy[iy * nx + ix] + wind_fluct[1]) * dt_adv;
            }
            sl.retain(|pt| pt[0] < (nx - 2) as f64);
            let y_rake = (ny as f64) * (0.25 + 0.5 * (k as f64) / 7.0);
            sl.push([4.0, y_rake]);
            if sl.len() > 200 {
                sl.remove(0);
            }
        }
    }
}

impl LiveStepper for CylinderLiveStepper {
    fn name(&self) -> &str {
        "lbm_cylinder_re100_live"
    }

    fn fidelity_label(&self) -> String {
        format!(
            "Live — LBM {}x{}x{} ({}) Re={:.0}, reduced fidelity — reportable numbers come from batch run",
            self.inner.nx,
            self.inner.ny,
            self.inner.nz,
            self.inner.backend_label(),
            self.re
        )
    }

    fn dt_s(&self) -> f64 {
        self.dt_s
    }

    fn step(&mut self) -> Result<StepOutput, LiveError> {
        let t0 = Instant::now();
        // A lattice that collapsed is reported, not streamed: a coefficient
        // computed from a cell that lost its mass is not a drag measurement.
        let data = self
            .inner
            .step_n(self.substeps_per_frame)
            .map_err(|e| LiveError::Solver(e.to_string()))?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.frame_step += 1;
        self.sim_time_s += self.dt_s;

        self.cd_history.push(data.cd);
        self.cl_history.push((self.inner.step_index as f64, data.cl));
        if self.cl_history.len() > 4000 {
            self.cl_history.remove(0);
            self.cd_history.remove(0);
        }

        // Job C: wind fluctuation advects the tracers (display-side only;
        // the lattice field itself is untouched).
        let wind_fluct = self.advance_wind()?;
        self.advect_tracers(&data.ux, &data.uy, wind_fluct);
        let q_crit = Self::compute_q_criterion(self.inner.nx, self.inner.ny, &data.ux, &data.uy);
        // No estimate yet (fewer than two zero crossings) is reported as an
        // absent monitor, not as `St = 0`, which would claim steady flow.
        let st = self.estimate_strouhal();

        let monitors = MonitorSample {
            step_index: self.frame_step,
            sim_time_s: self.sim_time_s,
            wall_time_ms: wall_ms,
            residual_or_error: 0.0,
            primary_metric: data.cd,
            secondary_metric: data.cl,
            mass_or_energy: data.total_mass,
            aux_metric: st.map(|value| NamedMonitor {
                name: "strouhal_estimate".to_string(),
                value,
            }),
        };

        Ok(StepOutput {
            step_index: self.frame_step,
            sim_time_s: self.sim_time_s,
            wall_time_ms: wall_ms,
            monitors,
            field: LiveFieldSnapshot::Flow2dSlice {
                nx: self.inner.nx,
                ny: self.inner.ny,
                ux: data.ux,
                uy: data.uy,
                q_crit,
                particles: self.particles.clone(),
                streaklines: self.streaklines.clone(),
            },
        })
    }

    fn apply_parameter_update(
        &mut self,
        upd: &ParameterUpdate,
    ) -> Result<Vec<BcChangeEvent>, LiveError> {
        match *upd {
            ParameterUpdate::InletSpeed(u_new) => {
                let old = self.inner.u_inlet;
                self.inner.set_inlet_speed(u_new);
                self.re = u_new * self.inner.cyl_diameter / ((1.0 / self.inner.omega - 0.5) / 3.0);
                Ok(vec![BcChangeEvent {
                    sim_time_s: self.sim_time_s,
                    parameter: "inlet_speed".to_string(),
                    old_value: old,
                    new_value: u_new,
                }])
            }
            _ => Err(LiveError::UnsupportedParameter(format!("{upd:?}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LiveFieldSnapshot;

    #[test]
    fn cylinder_snapshot_carries_advected_tracers() {
        // Same grid the live verify gate uses (verify.rs
        // `verify_cylinder_re100_live`): 384x256x1, Re=100, u=0.05,
        // 70 substeps, dt=0.01.
        let mut stepper =
            CylinderLiveStepper::new(384, 256, 1, 100.0, 0.05, 70, 0.01).unwrap();
        let out1 = stepper.step().unwrap();
        let out2 = stepper.step().unwrap();
        let particles1 = match &out1.field {
            LiveFieldSnapshot::Flow2dSlice { particles, .. } => particles.clone(),
            _ => panic!("expected Flow2dSlice"),
        };
        let (particles2, streaklines2) = match &out2.field {
            LiveFieldSnapshot::Flow2dSlice {
                particles,
                streaklines,
                ..
            } => (particles.clone(), streaklines.clone()),
            _ => panic!("expected Flow2dSlice"),
        };
        // Motion is real: particles advect with the solved field.
        assert_ne!(particles1, particles2);
        // The snapshot carries the stepper's own tracer state.
        assert_eq!(particles2, stepper.particles);
        assert_eq!(streaklines2, stepper.streaklines);
        // Streakline cap enforced by the stepper (<= 200 pts each).
        for line in &streaklines2 {
            assert!(line.len() <= 200);
        }
    }

    /// `total_mass` must be a real sum of lattice densities over the fluid
    /// cells, not the old hard-coded `n_cells`. The cylinder occupies
    /// `r = 6` lattice cells, so the fluid cell count is `nx*ny - solid`.
    #[test]
    fn cylinder_total_mass_is_a_real_density_sum() {
        let nx = 96;
        let ny = 64;
        let r = 6.0_f64;
        let cx = (nx as f64) * 0.25;
        let cy = (ny as f64) * 0.5;
        let solid = (0..ny)
            .flat_map(|y| (0..nx).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                if x == 0 || x == nx - 1 {
                    false
                } else {
                    let dx = x as f64 - cx;
                    let dy = y as f64 - cy;
                    dx * dx + dy * dy <= r * r
                }
            })
            .count();
        let fluid = nx * ny - solid;
        assert!(solid > 0, "test grid must contain solid cells");

        let mut stepper = CylinderLiveStepper::new(nx, ny, 1, 100.0, 0.05, 10, 0.01).unwrap();
        let out = stepper.step().unwrap();
        let mass = out.monitors.mass_or_energy;
        // Density starts at ~1.0 everywhere; the sum tracks the fluid cell
        // count to within a couple of percent after a short run.
        let rel = (mass - fluid as f64).abs() / fluid as f64;
        assert!(mass > 0.0, "mass must be positive, got {mass}");
        assert!(
            rel < 0.02,
            "total_mass {mass} should be near fluid cell count {fluid} (rel err {rel})"
        );
    }

    /// Before enough history exists for an estimate, the monitor must say
    /// "unknown" (`None`), not report `0.0`, which reads like a measured
    /// zero-drag / steady-flow result.
    #[test]
    fn no_history_means_no_estimate_not_zero() {
        let mut stepper = CylinderLiveStepper::new(96, 64, 1, 100.0, 0.05, 10, 0.01).unwrap();
        assert_eq!(stepper.mean_cd_recent(10), None);
        assert_eq!(stepper.cl_amplitude_recent(10), None);
        assert_eq!(stepper.estimate_strouhal(), None);

        let out = stepper.step().unwrap();
        // One sample is a real measurement of Cd and of the lift spread...
        assert!(stepper.mean_cd_recent(1).is_some());
        assert!(stepper.cl_amplitude_recent(1).is_some());
        // ...but one sample is not a shedding period.
        assert_eq!(stepper.estimate_strouhal(), None);
        assert!(
            out.monitors.aux_metric.is_none(),
            "a Strouhal monitor must be absent, not zero, before shedding is measured"
        );
    }

    #[test]
    fn wind_advects_tracers_deterministically() {
        let mk = |with_wind: bool| {
            let mut st = CylinderLiveStepper::new(384, 256, 1, 100.0, 0.05, 70, 0.01).unwrap();
            if with_wind {
                st.set_wind_field(blackbird_core::WindConfig { seed: 13, ..Default::default() })
        .expect("valid wind config");
            }
            st
        };
        let mut a = mk(true);
        let mut b = mk(true);
        let mut c = mk(false);
        for _ in 0..5 {
            a.step().unwrap();
            b.step().unwrap();
            c.step().unwrap();
        }
        assert_eq!(a.particles, b.particles, "same seed must reproduce tracer paths");
        assert_ne!(a.particles, c.particles, "wind must change tracer paths");
        assert_ne!(
            a.last_wind_fluctuation_lattice, [0.0, 0.0],
            "wind fluctuation must be applied"
        );
    }
}
