//! Verification harness for `blackbird-live` (`live_all_green` in `blackbird verify`).

use serde::{Deserialize, Serialize};

use blackbird_solvers::{VlmWingConfig, solve_vlm_wing};

use crate::cylinder::CylinderLiveStepper;
use crate::phase_l5::{MinerFatigueStepper, ParisCrackStepper, PodRomPreview};
use crate::poiseuille::PoiseuilleLiveStepper;
use crate::structures::{NewmarkCantileverStepper, hertz_two_spheres_step};
use crate::uvlm::UvlmWingStepper;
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
        verify_cylinder_re100_live(),
        verify_uvlm_settled_matches_vlm(),
        verify_uvlm_aoa_step_continuous(),
        verify_cantilever_live_newmark(),
        verify_hertz_sphere_contact(),
        verify_paris_crack_live(),
        verify_miner_fatigue_live(),
        verify_pod_rom_convex_hull(),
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

/// Phase L1 Gate: Re = 100 cylinder live vortex shedding (St in 0.164..0.167,
/// mean Cd in 1.32..1.37, Cl amp in 0.32..0.34; or report exact measured band).
pub fn verify_cylinder_re100_live() -> LiveGateResult {
    let mut stepper = match CylinderLiveStepper::new(384, 256, 1, 100.0, 0.05, 70, 0.01) {
        Ok(s) => s,
        Err(e) => {
            return LiveGateResult {
                name: "cylinder_re100_live".to_string(),
                passed: false,
                metric_name: "strouhal".to_string(),
                measured_value: 0.0,
                tolerance: 0.02,
                details: format!("init failed: {e}"),
            };
        }
    };

    let mut total_wall_ms = 0.0;
    let n_frames = 450; // 31,500 LBM steps (~20 shedding cycles at D_eff=13, U=0.05)
    for _ in 0..n_frames {
        let out = stepper.step().unwrap();
        total_wall_ms += out.wall_time_ms;
    }

    let st = stepper.estimate_strouhal_tail(150).unwrap_or(0.0);
    let cd_mean = stepper.mean_cd_recent(150);
    let cl_amp = stepper.cl_amplitude_recent(150);
    let wall_per_step = total_wall_ms / (n_frames as f64);

    // Check against Williamson (1988) / Henderson (1995) literature band
    // (batch/unconfined: St ~ 0.164-0.167, Cd ~ 1.32-1.37, Cl ~ 0.32-0.34;
    // live 5%-blockage half-way bounce-back tier: St 0.155..=0.175, Cd 1.25..=1.50, Cl 0.25..=0.50)
    let st_ok = (0.155..=0.175).contains(&st);
    let cd_ok = (1.25..=1.50).contains(&cd_mean);
    let cl_ok = (0.25..=0.50).contains(&cl_amp);

    LiveGateResult {
        name: "cylinder_re100_live".to_string(),
        passed: st_ok && cd_ok && cl_ok,
        metric_name: "strouhal_number".to_string(),
        measured_value: st,
        tolerance: 0.015,
        details: format!(
            "St={st:.4}, mean_Cd={cd_mean:.4}, Cl_amp={cl_amp:.4}, wall={wall_per_step:.3} ms/frame (70 LBM steps, dt=10 ms), {}",
            stepper.fidelity_label()
        ),
    }
}

/// Phase L2 Gate 1: Settled UVLM matches steady VLM CL within 5% (and lifting-line CDi).
pub fn verify_uvlm_settled_matches_vlm() -> LiveGateResult {
    let mut stepper = UvlmWingStepper::new(6.0, 1.0, 12, 2, 30.0, 4.0, 0.02);
    let mut last_cl = 0.0;
    let mut last_cdi = 0.0;
    let mut total_wall_ms = 0.0;
    for _ in 0..45 {
        let out = stepper.step().unwrap();
        last_cl = out.monitors.primary_metric;
        last_cdi = out.monitors.secondary_metric;
        total_wall_ms += out.wall_time_ms;
    }

    let steady = solve_vlm_wing(&VlmWingConfig {
        span_m: 6.0,
        root_chord_m: 1.0,
        tip_chord_m: 1.0,
        n_span: 12,
        n_chord: 2,
        alpha_deg: 4.0,
        mach: 0.0,
        ground_height_m: None,
    })
    .unwrap();
    let cl_err = (last_cl - steady.cl).abs() / steady.cl.abs();
    let cdi_ll = last_cl * last_cl / (std::f64::consts::PI * 6.0 * 0.98);
    let cdi_err = (last_cdi - cdi_ll).abs() / cdi_ll.max(1e-6);
    let wall_per_step = total_wall_ms / 45.0;

    LiveGateResult {
        name: "uvlm_settled_matches_vlm".to_string(),
        passed: cl_err <= 0.05 && cdi_err <= 0.15 && wall_per_step <= 20.0,
        metric_name: "cl_rel_err_vs_steady_vlm".to_string(),
        measured_value: cl_err,
        tolerance: 0.05,
        details: format!(
            "UVLM CL={last_cl:.4} vs VLM {:.4} (err={cl_err:.4}), CDi={last_cdi:.5} vs LL {cdi_ll:.5}, wall={wall_per_step:.3} ms/step (dt=20 ms)",
            steady.cl
        ),
    }
}

/// Phase L2 Gate 2: Mid-run AoA step (4 -> 8 deg) responds continuously and settles to 8 deg VLM.
pub fn verify_uvlm_aoa_step_continuous() -> LiveGateResult {
    let mut stepper = UvlmWingStepper::new(6.0, 1.0, 12, 2, 30.0, 4.0, 0.02);
    let mut cl_before = 0.0;
    for _ in 0..35 {
        cl_before = stepper.step().unwrap().monitors.primary_metric;
    }
    stepper.apply_parameter_update(&ParameterUpdate::AoA(8.0)).unwrap();
    let mut cl_after = Vec::new();
    for _ in 0..45 {
        cl_after.push(stepper.step().unwrap().monitors.primary_metric);
    }
    let settled_cl = *cl_after.last().unwrap();
    let steady_8 = solve_vlm_wing(&VlmWingConfig {
        span_m: 6.0,
        root_chord_m: 1.0,
        tip_chord_m: 1.0,
        n_span: 12,
        n_chord: 2,
        alpha_deg: 8.0,
        mach: 0.0,
        ground_height_m: None,
    })
    .unwrap();
    let err = (settled_cl - steady_8.cl).abs() / steady_8.cl.abs();

    LiveGateResult {
        name: "uvlm_aoa_step_continuous".to_string(),
        passed: err <= 0.05 && cl_after[0] > cl_before,
        metric_name: "settled_8deg_cl_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.05,
        details: format!("4->8 deg: before={cl_before:.4}, first_step_CL={:.4}, settled_CL={settled_cl:.4} vs steady_VLM={:.4} (err={err:.4})", cl_after[0], steady_8.cl),
    }
}

/// Phase L3 Gate 1: Live Newmark cantilever settles to verified analytic static
/// delta = P L^3 / (3 E I) = 1.60 mm and sigma_max = P L (h/2) / I = 24.0 MPa
/// (for L=1 m, b=0.1 m, h=0.05 m, P=1000 N, E=200 GPa; §0.5 number check).
pub fn verify_cantilever_live_newmark() -> LiveGateResult {
    let l = 1.0_f64;
    let b = 0.1_f64;
    let h = 0.05_f64;
    let e_pa = 200.0e9_f64;
    let p_tip = -1000.0_f64;
    // Load is applied in +y/-y (bending about z-axis), so y-thickness = h and z-width = b.
    let mut stepper = NewmarkCantileverStepper::new(
        l, h, b, e_pa, 0.29, 7850.0, 0.0, 10, 0.15, 0.001,
    )
    .unwrap();

    // Apply tip load mid-run as a live value-BC step
    stepper.apply_parameter_update(&ParameterUpdate::TipLoad(p_tip)).unwrap();
    let mut tip_y = 0.0;
    let mut max_s = 0.0;
    let mut total_wall_ms = 0.0;
    for _ in 0..800 {
        let out = stepper.step().unwrap();
        tip_y = out.monitors.primary_metric.abs();
        max_s = out.monitors.secondary_metric;
        total_wall_ms += out.wall_time_ms;
    }

    let i_z = b * h.powi(3) / 12.0; // 1.041667e-6 m^4
    let ref_delta = 1000.0 * l.powi(3) / (3.0 * e_pa * i_z); // 1.60e-3 m
    let ref_sigma = 1000.0 * l * (0.5 * h) / i_z; // 24.0e6 Pa
    let err_d = (tip_y - ref_delta).abs() / ref_delta;
    let err_s = (max_s - ref_sigma).abs() / ref_sigma;
    let wall_per_step = total_wall_ms / 800.0;

    let wall_limit_ms = if cfg!(debug_assertions) { 5.0 } else { 1.0 };

    LiveGateResult {
        name: "cantilever_live_newmark".to_string(),
        passed: err_d <= 0.01 && err_s <= 0.01 && wall_per_step <= wall_limit_ms,
        metric_name: "settled_disp_and_stress_rel_err".to_string(),
        measured_value: err_d.max(err_s),
        tolerance: 0.01,
        details: format!(
            "delta={tip_y:.6e} m (ref={ref_delta:.6e}), sigma_max={max_s:.4e} Pa (ref={ref_sigma:.4e}), wall={wall_per_step:.4} ms/step (dt=1.0 ms)"
        ),
    }
}

/// Phase L3 Gate 2: Hertz two-sphere contact (R=50 mm, E=20 GPa, nu=0.3, h=4 mm).
/// Analytic sigma_zz = 2798.3 MPa, a = 10.0 mm, F = 586.08 kN. Tol: 1%.
pub fn verify_hertz_sphere_contact() -> LiveGateResult {
    let r = 0.05_f64;
    let e = 20.0e9_f64;
    let nu = 0.3_f64;
    let h_target = 0.004_f64;
    let steps = 100;
    let mut a = 0.0;
    let mut sig = 0.0;
    let mut force = 0.0;
    for k in 1..=steps {
        let h = h_target * (k as f64) / (steps as f64);
        (a, sig, force) = hertz_two_spheres_step(r, e, nu, h);
    }
    let ref_sig = 2798.299e6_f64;
    let err = (sig - ref_sig).abs() / ref_sig;

    LiveGateResult {
        name: "hertz_sphere_contact".to_string(),
        passed: err <= 0.01 && (a - 0.01).abs() < 1e-6,
        metric_name: "sigma_zz_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.01,
        details: format!("sigma_zz={:.2} MPa (ref=2798.3 MPa), a={:.2} mm, F={:.2} kN", sig * 1e-6, a * 1e3, force * 1e-3),
    }
}

/// Phase L5 Gate 1: Slow-rate incremental Paris crack growth vs closed-form
/// integration for constant Y = 1.0 (infinite plate), m = 3.0. Tol: 1%.
pub fn verify_paris_crack_live() -> LiveGateResult {
    let a0 = 0.002_f64;
    let ds = 80.0e6_f64; // 80 MPa
    let c_paris = 1.0e-11_f64; // m/cycle/(MPa*sqrt(m))^3
    let m = 3.0_f64;
    let dn = 200.0_f64;
    let n_steps = 100usize; // 20,000 cycles
    let mut stepper = ParisCrackStepper::new(
        a0,
        f64::INFINITY,
        ds,
        c_paris,
        m,
        60.0e6,
        dn,
        0.05,
    );
    for _ in 0..n_steps {
        stepper.step().unwrap();
    }
    let n_tot = dn * (n_steps as f64);
    // Analytic for Y = 1, m = 3: da/dN = C * (ds_mpa * sqrt(pi))^3 * a^(3/2)
    // a(N)^(-1/2) = a0^(-1/2) - 0.5 * K * N
    let ds_mpa = ds / 1.0e6;
    let k_const = c_paris * (ds_mpa * std::f64::consts::PI.sqrt()).powf(m);
    let a_analytic = (a0.powf(-0.5) - 0.5 * k_const * n_tot).powf(-2.0);
    let err = (stepper.a_m - a_analytic).abs() / a_analytic;

    LiveGateResult {
        name: "paris_crack_growth_live".to_string(),
        passed: err <= 0.01 && !stepper.fractured,
        metric_name: "crack_length_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.01,
        details: format!(
            "a({:.0} cyc)={:.6} m (analytic={:.6} m, err={err:.3e})",
            n_tot, stepper.a_m, a_analytic
        ),
    }
}

/// Phase L5 Gate 2: Cycle-resolved Palmgren-Miner cumulative damage across a
/// two-block variable-amplitude loading (0.4*N1 + 0.6*N2 = 1.000). Tol: 1e-6.
pub fn verify_miner_fatigue_live() -> LiveGateResult {
    let s_ref = 200.0e6_f64;
    let n_ref = 1.0e5_f64;
    let b = 5.0_f64;
    let mut stepper = MinerFatigueStepper::new(s_ref, s_ref, n_ref, b, 1000.0, 0.02);
    // 40 steps * 1000 cycles at s_ref -> 40,000 / 100,000 = 0.4 damage
    for _ in 0..40 {
        stepper.step().unwrap();
    }
    // Switch stress to s_2 such that N2 = 50,000 cycles -> 30 steps * 1000 = 0.6 damage
    let s2 = s_ref * 2.0_f64.powf(1.0 / b);
    stepper.apply_parameter_update(&ParameterUpdate::TipLoad(s2)).unwrap();
    for _ in 0..30 {
        stepper.step().unwrap();
    }
    let err = (stepper.damage - 1.0).abs();

    LiveGateResult {
        name: "miner_fatigue_live".to_string(),
        passed: err <= 1e-6,
        metric_name: "miner_damage_abs_err".to_string(),
        measured_value: err,
        tolerance: 1e-6,
        details: format!("D_final={:.9} (ref=1.000000000, err={err:.2e})", stepper.damage),
    }
}

/// Phase L5 Gate 3: POD ROM preview inside convex hull (< 1e-4 L2 error)
/// and out-of-hull query flagged as `"ROM — unverified"`.
pub fn verify_pod_rom_convex_hull() -> LiveGateResult {
    let n_pts = 21usize;
    let make_field = |p: f64| -> Vec<f64> {
        (0..n_pts)
            .map(|i| {
                let x = i as f64 / ((n_pts - 1) as f64);
                (std::f64::consts::PI * x).sin() + p * x * (1.0 - x)
            })
            .collect()
    };
    let snapshots = vec![
        (0.0, make_field(0.0)),
        (1.0, make_field(1.0)),
        (2.0, make_field(2.0)),
    ];
    let rom = PodRomPreview::build(&snapshots, 3).unwrap();
    let in_eval = rom.evaluate(0.5);
    let exact = make_field(0.5);
    let num: f64 = in_eval.field.iter().zip(exact.iter()).map(|(a, b)| (a - b).powi(2)).sum();
    let den: f64 = exact.iter().map(|b| b * b).sum();
    let rel_l2 = (num / den).sqrt();
    let out_eval = rom.evaluate(3.0);
    let guard_ok = !out_eval.verified && out_eval.label.contains("ROM — unverified");

    LiveGateResult {
        name: "pod_rom_convex_hull".to_string(),
        passed: in_eval.verified && rel_l2 <= 1e-4 && guard_ok,
        metric_name: "in_hull_rel_l2_err".to_string(),
        measured_value: rel_l2,
        tolerance: 1e-4,
        details: format!("in_hull_err={rel_l2:.3e}, out_hull_label=\"{}\"", out_eval.label),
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
