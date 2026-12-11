//! Phase L0: Live CPU LBM Poiseuille stepper wrapping `LbmPoiseuilleStepper`.

use std::time::Instant;

use blackbird_solvers::LbmPoiseuilleStepper;

use crate::{
    BcChangeEvent, LiveError, LiveFieldSnapshot, LiveStepper, MonitorSample, ParameterUpdate,
    StepOutput,
};

pub struct PoiseuilleLiveStepper {
    inner: LbmPoiseuilleStepper,
    dt_s: f64,
    sim_time_s: f64,
}

impl PoiseuilleLiveStepper {
    pub fn new(nx: usize, ny: usize, nz: usize, omega: f64, body_fx: f64, dt_s: f64) -> Self {
        Self {
            inner: LbmPoiseuilleStepper::new(nx, ny, nz, omega, body_fx),
            dt_s,
            sim_time_s: 0.0,
        }
    }

    pub fn profile_rel_l2_error(ux: &[f64]) -> f64 {
        let ny = ux.len();
        if ny < 3 {
            return 1.0;
        }
        let u_max = ux[ny / 2];
        // No early `return 1.0` for a zero profile: that reported a fabricated
        // 100 % error for a field whose relative error is undefined. The guard
        // below reports the undefined case as such.
        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for (j, &u) in ux.iter().enumerate().take(ny - 1).skip(1) {
            let y_norm = (j as f64 - 0.5) / ((ny - 2) as f64);
            let u_exact = 4.0 * u_max * y_norm * (1.0 - y_norm);
            err_sq += (u - u_exact).powi(2);
            ref_sq += u_exact.powi(2);
        }
        if ref_sq <= 0.0 {
            // The analytic reference is identically zero (the centre velocity is
            // zero or underflowed), so there is nothing to be relative to. The
            // old `ref_sq.max(1e-30)` would score an all-zero field as an *exact*
            // match; an infinite error fails the gate loudly instead.
            return f64::INFINITY;
        }
        (err_sq / ref_sq).sqrt()
    }
}

impl LiveStepper for PoiseuilleLiveStepper {
    fn name(&self) -> &str {
        "lbm_poiseuille_live"
    }

    fn fidelity_label(&self) -> String {
        format!(
            "Live — CPU LBM {}x{}x{}, reduced fidelity — reportable numbers come from batch run",
            self.inner.nx, self.inner.ny, self.inner.nz
        )
    }

    fn dt_s(&self) -> f64 {
        self.dt_s
    }

    fn step(&mut self) -> Result<StepOutput, LiveError> {
        let t0 = Instant::now();
        let total_mass = self.inner.step();
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.sim_time_s += self.dt_s;

        // The batch runner refuses a diverged lattice; this live stepper used
        // to publish whatever the collapse produced as a profile, an L2 error
        // and a "mass". A collapsed channel is not a flow, so the step fails
        // with the lattice's own message (step, density, speed).
        self.inner
            .check_physical()
            .map_err(|e| LiveError::Solver(e.to_string()))?;

        let prof = self.inner.centerline_ux_profile();
        let u_max = prof[self.inner.ny / 2];
        let l2_err = Self::profile_rel_l2_error(&prof);

        let monitors = MonitorSample {
            step_index: self.inner.step_index,
            sim_time_s: self.sim_time_s,
            wall_time_ms: wall_ms,
            residual_or_error: l2_err,
            primary_metric: u_max,
            secondary_metric: l2_err,
            mass_or_energy: total_mass,
            aux_metric: None,
        };

        Ok(StepOutput {
            step_index: self.inner.step_index,
            sim_time_s: self.sim_time_s,
            wall_time_ms: wall_ms,
            monitors,
            field: LiveFieldSnapshot::PoiseuilleProfile(prof),
        })
    }

    fn apply_parameter_update(
        &mut self,
        upd: &ParameterUpdate,
    ) -> Result<Vec<BcChangeEvent>, LiveError> {
        match *upd {
            ParameterUpdate::BodyForceX(new_fx) => {
                let old = self.inner.body_fx;
                self.inner.body_fx = new_fx;
                Ok(vec![BcChangeEvent {
                    sim_time_s: self.sim_time_s,
                    parameter: "body_fx".to_string(),
                    old_value: old,
                    new_value: new_fx,
                }])
            }
            _ => Err(LiveError::UnsupportedParameter(format!("{upd:?}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_diverged_live_lattice_is_reported_instead_of_streamed() {
        // The batch runner refuses a diverged lattice, but this live stepper
        // published whatever the collapse produced: a profile, an L2 error and
        // a "mass" that no longer meant anything. A body force the BGK
        // collision cannot carry must reach the caller as an error.
        let mut stepper = PoiseuilleLiveStepper::new(8, 21, 4, 1.98, 0.5, 0.001);
        let mut err = None;
        for _ in 0..400 {
            match stepper.step() {
                Ok(_) => {}
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        let msg = err.expect("a diverged run must be reported").to_string();
        assert!(msg.contains("lattice diverged"), "{msg}");
        assert!(msg.contains("not a flow solution"), "{msg}");

        // A physical run still streams: 500 steps of a 1e-5 body force must
        // return snapshots and stay near the analytic parabola.
        let mut ok = PoiseuilleLiveStepper::new(8, 21, 4, 1.0, 1e-5, 0.001);
        let mut last = None;
        for _ in 0..500 {
            last = Some(ok.step().expect("stable channel must stream"));
        }
        let out = last.expect("500 steps");
        assert!(out.monitors.residual_or_error < 0.05, "{:?}", out.monitors);
        assert!(out.monitors.primary_metric > 0.0);
    }
}
