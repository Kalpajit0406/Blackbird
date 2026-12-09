//! Verification harness for `blackbird-live` (`live_all_green` in `blackbird verify`).

use serde::{Deserialize, Serialize};

use crate::poiseuille::PoiseuilleLiveStepper;
use crate::{LiveStepper, ParameterUpdate};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveGateResult {
    pub name: String,
    pub passed: bool,
    pub metric_name: String,
    pub measured_value: f64,
    pub tolerance: f64,
    pub details: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveVerificationReport {
    pub all_passed: bool,
    pub cases: Vec<LiveGateResult>,
}

pub fn run_live_verification() -> LiveVerificationReport {
    let cases = vec![
        verify_poiseuille_live_steps(),
        verify_live_monitor_determinism(),
    ];
    let all_passed = cases.iter().all(|c| c.passed);
    LiveVerificationReport { all_passed, cases }
}

/// Phase L0 Gate 1: Poiseuille live stepper matches analytic parabola at sampled
/// steps (1000 & 1500) and conserves mass.
pub fn verify_poiseuille_live_steps() -> LiveGateResult {
    let mut stepper = PoiseuilleLiveStepper::new(8, 21, 4, 1.0, 1e-5, 0.001);
    let mut mass_0 = 0.0_f64;
    let mut max_mass_drift = 0.0_f64;
    let mut l2_step_1000 = 1.0_f64;
    let mut l2_step_1500 = 1.0_f64;
    let mut total_wall_ms = 0.0_f64;

    for s in 1..=1_500 {
        let out = stepper.step().unwrap();
        total_wall_ms += out.wall_time_ms;
        if s == 1 {
            mass_0 = out.monitors.mass_or_energy;
        } else {
            let drift = (out.monitors.mass_or_energy - mass_0).abs() / mass_0.max(1e-12);
            max_mass_drift = max_mass_drift.max(drift);
        }
        if s == 1_000 {
            l2_step_1000 = out.monitors.residual_or_error;
        }
        if s == 1_500 {
            l2_step_1500 = out.monitors.residual_or_error;
        }
    }

    let max_l2 = l2_step_1000.max(l2_step_1500);
    let ms_per_step = total_wall_ms / 1500.0;
    let passed = max_l2 <= 0.03 && max_mass_drift <= 1e-5;

    LiveGateResult {
        name: "poiseuille_live_steps".to_string(),
        passed,
        metric_name: "max_rel_l2_err".to_string(),
        measured_value: max_l2,
        tolerance: 0.03,
        details: format!(
            "L2@1000={l2_step_1000:.4e}, L2@1500={l2_step_1500:.4e}, mass_drift={max_mass_drift:.3e}, wall={ms_per_step:.4} ms/step (dt=1.0 ms)"
        ),
    }
}

/// Phase L0 Gate 2: Identical live inputs + mid-run BC update produce bit-identical
/// monitor series.
pub fn verify_live_monitor_determinism() -> LiveGateResult {
    let run_once = || -> Vec<(f64, f64)> {
        let mut s = PoiseuilleLiveStepper::new(8, 21, 4, 1.0, 1e-5, 0.001);
        let mut series = Vec::new();
        for step in 1..=60 {
            if step == 30 {
                s.apply_parameter_update(&ParameterUpdate::BodyForceX(2e-5))
                    .unwrap();
            }
            let out = s.step().unwrap();
            series.push((out.monitors.primary_metric, out.monitors.mass_or_energy));
        }
        series
    };
    let a = run_once();
    let b = run_once();
    let max_diff = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x.0 - y.0).abs().max((x.1 - y.1).abs()))
        .fold(0.0_f64, f64::max);

    LiveGateResult {
        name: "live_monitor_determinism".to_string(),
        passed: max_diff == 0.0,
        metric_name: "max_monitor_diff".to_string(),
        measured_value: max_diff,
        tolerance: 0.0,
        details: format!("bit-identical monitor diff across 60 steps + mid-run BC = {max_diff:.1e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LiveCommand, LiveHandle};

    #[test]
    fn phase_l0_gates_and_handle_pass() {
        let rep = run_live_verification();
        assert!(rep.all_passed, "failed: {:?}", rep.cases);

        let stepper = PoiseuilleLiveStepper::new(8, 21, 4, 1.0, 1e-5, 0.001);
        let handle = LiveHandle::spawn(stepper, false);
        handle.send(LiveCommand::StepOnce).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        let frame = handle.poll_latest_frame();
        assert!(frame.is_some(), "StepOnce must emit a frame");
    }
}
