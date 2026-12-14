//! Shared CPU demo suite (`run_demo_suite`) for `blackbird demo` and `blackbird-ui`.
//!
//! Runs the 6 demo-eligible CPU solvers (`panel_2d`, `vlm`, `propwash`, `unsteady`,
//! `rans`, `lbm_poiseuille_cpu`) on deterministic built-in scenes, streaming
//! `ProgressEvent`s without touching `gpu_lbm_bench`.

use std::path::Path;
use std::time::Instant;

use blackbird_core::{CaseScene, HeadlineCoefficients};
use serde::{Deserialize, Serialize};

use crate::scene_run::{ProgressEvent, SceneRunError, run_scene_with_events};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoSolverOutcome {
    pub solver: String,
    pub case_name: String,
    pub headline: HeadlineCoefficients,
    pub wall_ms: f64,
    pub results_hash: String,
    pub passed: bool,
    /// The gate the `passed` rule checks, shown next to the outcome
    /// so a demo line never claims a pass without naming the rule.
    #[serde(default)]
    pub gate: String,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoSuiteResult {
    pub solvers: Vec<DemoSolverOutcome>,
    pub total_wall_ms: f64,
    pub all_passed: bool,
}

/// The demo-eligible solver names, in suite order (one source of truth for
/// `--solvers` validation in the CLI and the filter below).
pub const DEMO_SOLVER_NAMES: [&str; 6] = [
    "panel_2d", "vlm", "propwash", "unsteady", "rans", "lbm_poiseuille_cpu",
];

pub fn run_demo_suite<F>(
    project_root: &Path,
    sink: F,
) -> Result<DemoSuiteResult, SceneRunError>
where
    F: FnMut(ProgressEvent),
{
    run_demo_suite_selected(project_root, sink, None)
}

/// Validate a demo solver selection without running anything (the CLI
/// checks `--solvers` before probing the GPU).
pub fn validate_demo_selection(names: &[&str]) -> Result<(), SceneRunError> {
    if names.is_empty() {
        return Err(SceneRunError::DemoSelection(format!(
            "no demo solvers selected; name at least one of {}",
            DEMO_SOLVER_NAMES.join(", ")
        )));
    }
    for (i, name) in names.iter().enumerate() {
        if !DEMO_SOLVER_NAMES.contains(name) {
            return Err(SceneRunError::DemoSelection(format!(
                "unknown demo solver '{name}'; valid solvers: {}",
                DEMO_SOLVER_NAMES.join(", ")
            )));
        }
        if names[..i].contains(name) {
            return Err(SceneRunError::DemoSelection(format!(
                "demo solver '{name}' selected twice"
            )));
        }
    }
    Ok(())
}

/// Run the demo suite, optionally only the named solvers. A subset is a
/// size knob for bounded runs (the full suite's RANS leg dominates its
/// debug-build wall time): `all_passed` is then over the selected solvers
/// only, and callers must label the subset as such — a subset pass is not
/// the demo gate. Unknown, duplicate, or empty selections are refused by
/// name; selecting nothing must never report `all_passed` for no work.
pub fn run_demo_suite_selected<F>(
    project_root: &Path,
    mut sink: F,
    selected: Option<&[&str]>,
) -> Result<DemoSuiteResult, SceneRunError>
where
    F: FnMut(ProgressEvent),
{
    if let Some(names) = selected {
        validate_demo_selection(names)?;
    }
    let t_total = Instant::now();
    let cases: [(&str, &str, &str); 6] = [
        (
            "panel_2d",
            r#"{"schema_version":"0.1.0","case_name":"demo_panel_2d","seed":0,"airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}}"#,
            "NACA 0012 at 4 deg, Re=1e6",
        ),
        (
            "vlm",
            r#"{"schema_version":"0.1.0","case_name":"demo_vlm","seed":0,"operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0,"mach":0.0},"solver":{"kind":"vlm","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":32,"n_chord":6}}}"#,
            "3D horseshoe VLM wing (AR=6, alpha=5 deg)",
        ),
        (
            "propwash",
            r#"{"schema_version":"0.1.0","case_name":"demo_propwash","seed":0,"operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"propwash","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":16,"n_chord":3},"propeller":{"radius_m":0.45,"hub_radius_m":0.08,"num_blades":2,"rpm":4500.0,"pitch_deg_at_75pct":22.0,"chord_m":0.06,"freestream_m_s":25.0,"rho_kg_m3":1.225,"y_center_m":0.0}}}"#,
            "BEMT actuator disk + VLM propwash",
        ),
        (
            "unsteady",
            r#"{"schema_version":"0.1.0","case_name":"demo_unsteady","seed":0,"operating_point":{"angle_of_attack_deg":10.0,"reynolds_number":1000000.0},"solver":{"kind":"unsteady","unsteady":{"chord_m":1.0,"freestream_m_s":20.0,"mean_alpha_deg":10.0,"amp_alpha_deg":8.0,"reduced_freq_k":0.10,"static_stall_deg":14.0,"steps_per_cycle":72,"cycles":2,"enable_gust":false}}}"#,
            "Unsteady Leishman-Beddoes dynamic stall (k=0.10)",
        ),
        (
            "rans",
            r#"{"schema_version":"0.1.0","case_name":"demo_rans","seed":0,"operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"rans","rans":{"model":"k_omega_sst","reynolds":1000.0,"freestream_u":1.0,"iterations":800,"nx":32,"ny":16,"nz":2}}}"#,
            "Cell-centred k-omega SST RANS backward-facing step (32x16x2, Re=1000)",
        ),
        (
            "lbm_poiseuille_cpu",
            r#"{"schema_version":"0.1.0","case_name":"demo_lbm_cpu","seed":0,"operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"lbm_poiseuille_cpu","lbm":{"nx":8,"ny":21,"nz":4,"steps":800,"omega":1.0,"body_fx":0.00001}}}"#,
            "D3Q19 CPU Poiseuille channel (8x21x4, 800 steps)",
        ),
    ];

    let mut solvers = Vec::with_capacity(cases.len());
    for (solver_name, raw, note) in cases {
        if let Some(names) = selected {
            if !names.contains(&solver_name) {
                continue;
            }
        }
        let sc = CaseScene::from_json_str(raw)
            .map_err(|e| SceneRunError::SceneHash(e.to_string()))?;
        let t0 = Instant::now();
        let out = run_scene_with_events(&sc, project_root, &mut sink)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let h = out.receipt.headline_coefficients;
        // The gate string and the rule are one source of truth:
        // the string names exactly the band the booleans check.
        // The demo is a smoke run of every solver, not a validation gate (that
        // is `verify`). The RANS entry still has to reach a steady state and
        // land in a physical drag band, but a looser residual is accepted than
        // in `verify` because the demo mesh is deliberately cheap.
        let (passed, gate) = match out.receipt.solver.as_str() {
            "panel_2d" => (
                h.cl > 0.35 && h.cl < 0.55 && h.cd > 0.0,
                "Cl in 0.35..0.55, Cd > 0".to_string(),
            ),
            "vlm" => (h.cl > 0.2 && h.cd > 0.0, "Cl > 0.2, Cd > 0".to_string()),
            "propwash" => (h.cl > 0.2, "Cl > 0.2".to_string()),
            "unsteady" => (h.cl > 1.2, "Cl > 1.2".to_string()),
            "rans" => (
                (1.5..=6.0).contains(&h.cd) && out.residual.is_finite() && out.residual < 1e-1,
                format!(
                    "Cd in 1.5..=6.0 and residual < 1e-1 (got cd={:.3}, residual={:.2e})",
                    h.cd, out.residual
                ),
            ),
            // A Poiseuille channel has no lift, so the smoke check reads the
            // measured peak lattice speed out of the results instead of the
            // (correctly zero) headline Cl.
            // The key is read, not defaulted: `unwrap_or(0.0)` made a missing or
            // non-numeric `u_max` indistinguishable from a measured zero, and the
            // gate then reported "peak lattice speed 0" about a results object that
            // did not contain a measurement at all.
            "lbm_poiseuille_cpu" => match out.results["lbm_poiseuille_cpu"]["u_max"].as_f64() {
                Some(u_max) => (
                    u_max > 0.0,
                    format!(
                        "peak lattice speed u_max > 0 (got {u_max:.4e}; no lift exists in a channel)"
                    ),
                ),
                None => (
                    false,
                    "the results JSON carries no numeric lbm_poiseuille_cpu.u_max: the \
                     channel measurement is missing, which is not the same as zero"
                        .to_string(),
                ),
            },
            _ => (false, String::new()),
        };
        solvers.push(DemoSolverOutcome {
            solver: out.receipt.solver,
            case_name: sc.case_name,
            headline: h,
            wall_ms,
            results_hash: out.receipt.results_hash,
            passed,
            gate: gate.to_string(),
            note: note.to_string(),
        });
    }

    let all_passed = !solvers.is_empty() && solvers.iter().all(|s| s.passed);
    Ok(DemoSuiteResult {
        solvers,
        total_wall_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        all_passed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_demo_subset_runs_only_the_named_solvers_and_bad_names_refuse() {
        let r = run_demo_suite_selected(Path::new("."), |_| {}, Some(&["panel_2d", "vlm"]))
            .expect("subset runs");
        assert_eq!(r.solvers.len(), 2);
        assert_eq!(r.solvers[0].solver, "panel_2d");
        assert_eq!(r.solvers[1].solver, "vlm");
        assert!(r.all_passed, "subset failed: {:?}", r.solvers);
        for bad in [&["banana"][..], &[][..], &["vlm", "vlm"][..]] {
            let err = run_demo_suite_selected(Path::new("."), |_| {}, Some(bad))
                .unwrap_err().to_string();
            assert!(err.contains("demo solver") || err.contains("no demo solvers"), "{err}");
        }
        let err = run_demo_suite_selected(Path::new("."), |_| {}, Some(&["banana"]))
            .unwrap_err().to_string();
        assert!(err.contains("banana") && err.contains("panel_2d"), "{err}");
    }

    #[test]
    fn demo_suite_runs_all_six_eligible_solvers_deterministically() {
        let mut evs1 = Vec::new();
        let r1 = run_demo_suite(Path::new("."), |ev| evs1.push(ev)).unwrap();
        let r2 = run_demo_suite(Path::new("."), |_| {}).unwrap();
        assert!(r1.all_passed, "demo failed: {:?}", r1.solvers);
        assert_eq!(r1.solvers.len(), 6);
        assert_eq!(evs1.len(), 24);
        for s in &r1.solvers {
            assert!(!s.gate.is_empty(), "demo outcome for {} has no gate", s.solver);
        }
        for (a, b) in r1.solvers.iter().zip(r2.solvers.iter()) {
            assert_eq!(a.results_hash, b.results_hash);
        }
    }
}
