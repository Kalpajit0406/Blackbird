//! Canonical CPU verification cases for Phase 0:
//! 1. Poiseuille channel flow (analytic parabolic profile)
//! 2. Flat-plate Blasius skin friction (Cf within 3%)
//! 3. Lid-driven cavity at Re = 100 (Ghia, Ghia & Shin 1982 centerline tables)

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use blackbird_core::{Airfoil, CaseScene};
use serde::{Deserialize, Serialize};

use crate::panel_2d::{solve_airfoil_2d, Panel2dConfig};
use crate::scene_run::{run_scene, SceneRunError};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseVerificationResult {
    pub name: String,
    pub passed: bool,
    pub metric_name: String,
    pub measured_value: f64,
    pub tolerance: f64,
    pub details: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationReport {
    pub all_passed: bool,
    pub cases: Vec<CaseVerificationResult>,
}

/// One airfoil's XFoil gate result, with exactly the JSON fields the CLI
/// `verify` report emits for `airfoil_gates`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirfoilGateResult {
    pub airfoil: String,
    pub reynolds: f64,
    pub points_checked: usize,
    pub max_cl_rel_err: f64,
    pub max_cd_rel_err: f64,
    pub elapsed_ms: u128,
    pub passed: bool,
}

/// NACA 0012 / 2412 XFoil gates, moved verbatim from the CLI
/// `build_verify_report` loop: 65-pt mesh, `reynolds`/`n_crit 9` from the
/// table, near-zero-Cl absolute rule, `Cd` rel rule, 5 s limit,
/// `passed = cl <= 0.03 && cd <= 0.10 && elapsed < 5_000`. On a
/// missing/unparsable reference file it returns the error, as the
/// CLI's `?` did.
pub fn run_airfoil_gates(project_root: &Path) -> Result<Vec<AirfoilGateResult>, anyhow::Error> {
    let naca_cases = [
        ("0012", "cases/naca0012_re1e6/xfoil_ref.json"),
        ("2412", "cases/naca2412_re1e6/xfoil_ref.json"),
    ];

    let mut airfoil_gates = Vec::new();

    for (code, ref_path) in naca_cases {
        let t0 = Instant::now();
        let foil = Airfoil::naca4(code, 65)?;
        let table = blackbird_core::load_xfoil_ref(&project_root.join(ref_path))
            .map_err(anyhow::Error::msg)?;
        let cfg = Panel2dConfig {
            reynolds: table.reynolds,
            mach: 0.0,
            n_crit: 9.0,
            ..Default::default()
        };

        let mut max_cl_rel_err = 0.0_f64;
        let mut max_cd_rel_err = 0.0_f64;
        for pt in &table.points {
            let res = solve_airfoil_2d(&foil, pt.alpha_deg, &cfg)?;
            if pt.cl.abs() > 0.15 {
                let cl_err = (res.cl - pt.cl).abs() / pt.cl.abs();
                max_cl_rel_err = max_cl_rel_err.max(cl_err);
            } else {
                // Near zero-lift, check absolute Cl error <= 0.03
                let cl_abs = (res.cl - pt.cl).abs();
                max_cl_rel_err = max_cl_rel_err.max(cl_abs);
            }
            let cd_err = (res.cd - pt.cd).abs() / pt.cd;
            max_cd_rel_err = max_cd_rel_err.max(cd_err);
        }
        let elapsed_ms = t0.elapsed().as_millis();
        let passed = max_cl_rel_err <= 0.03 && max_cd_rel_err <= 0.10 && elapsed_ms < 5_000;
        airfoil_gates.push(AirfoilGateResult {
            airfoil: table.airfoil,
            reynolds: table.reynolds,
            points_checked: table.points.len(),
            max_cl_rel_err,
            max_cd_rel_err,
            elapsed_ms,
            passed,
        });
    }

    Ok(airfoil_gates)
}

/// Runs all three canonical Phase 0 verification cases.
pub fn run_canonical_verification() -> VerificationReport {
    let poiseuille = verify_poiseuille();
    let blasius = verify_blasius();
    let cavity = verify_lid_driven_cavity_re100();
    let cases = vec![poiseuille, blasius, cavity];
    let all_passed = cases.iter().all(|c| c.passed);
    VerificationReport { all_passed, cases }
}

/// Scene-path note: the GPU bench is not checked here. `blackbird-solvers`
/// cannot depend on `blackbird-gpu`; the CLI reports the bench separately.
///
/// Runs one scene-path check per CPU solver through `run_scene`, plus two
/// contract checks. Tolerances come from theory or each solver's unit test.
pub fn run_scene_verification(project_root: &Path) -> VerificationReport {
    let cases = vec![
        check_panel(project_root),
        check_vlm(project_root, 0.05),
        check_propwash(project_root),
        check_unsteady(project_root),
        check_rans(project_root),
        check_rans_poiseuille(),
        check_lbm_cpu(project_root),
        check_missing_airfoil(project_root),
        check_preflight_bad_re(project_root),
        check_repeat_hash(project_root),
    ];
    let all_passed = cases.iter().all(|c| c.passed);
    VerificationReport { all_passed, cases }
}

fn scene(raw: &str) -> CaseScene {
    CaseScene::from_json_str(raw).expect("verification scene must parse")
}

fn fail(name: &str, metric: &str, measured: f64, tol: f64, details: String) -> CaseVerificationResult {
    CaseVerificationResult {
        name: name.to_string(),
        passed: false,
        metric_name: metric.to_string(),
        measured_value: measured,
        tolerance: tol,
        details,
    }
}

/// Reads a numeric gate input out of a solver's results JSON.
///
/// A missing or non-numeric key is a *harness* failure, not a physics failure:
/// reading it as `0.0` made a renamed results field look like a solver that
/// produced zero lift (the report said `cdi=0.00000 vs lifting-line 0.00000`),
/// which is exactly the kind of misleading number the gates exist to prevent.
/// The caller turns the `Err` into a failed case whose details name the key.
fn gate_input(value: &serde_json::Value, key: &str) -> Result<f64, String> {
    match value.get(key) {
        Some(serde_json::Value::Number(n)) => match n.as_f64() {
            Some(x) if x.is_finite() => Ok(x),
            Some(x) => Err(format!("`{key}` is {x}, which is not finite")),
            None => Err(format!("`{key}` is {n}, which does not fit in f64")),
        },
        Some(other) => Err(format!(
            "`{key}` is {other}, which is not a number; the gate cannot read it"
        )),
        None => Err(format!(
            "`{key}` is missing from the results; the solver's result schema and this gate disagree"
        )),
    }
}

/// Runs `gate_input` over several keys, returning the first failure.
fn gate_inputs(value: &serde_json::Value, keys: &[&str]) -> Result<Vec<f64>, String> {
    keys.iter().map(|k| gate_input(value, k)).collect()
}

/// Panel: NACA 0012 at 4 deg. Band 0.35..0.55 from the panel unit test.
fn check_panel(root: &Path) -> CaseVerificationResult {
    let name = "Scene Panel 2D (NACA 0012 at 4 deg)";
    let sc = scene(r#"{"schema_version":"0.1.0","case_name":"verify_panel","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}}"#);
    match run_scene(&sc, root) {
        Ok(out) => {
            let cl = out.receipt.headline_coefficients.cl;
            let tol = 0.10;
            let err = (cl - 0.45).abs();
            CaseVerificationResult {
                name: name.to_string(),
                passed: err <= tol && out.receipt.solver == "panel_2d",
                metric_name: "cl_abs_error_from_0.45".to_string(),
                measured_value: err,
                tolerance: tol,
                details: format!(
                    "headline cl={cl:.4} in 0.35..0.55, solver={}, attached_flow={}",
                    out.receipt.solver, out.receipt.headline_coefficients.attached_flow
                ),
            }
        }
        Err(e) => fail(name, "cl_abs_error_from_0.45", f64::INFINITY, 0.10, format!("run_scene failed: {e}")),
    }
}

/// VLM: induced drag vs lifting-line theory (e = 0.98). The tolerance is a
/// parameter so a test can demand an impossible value and see a failure.
fn check_vlm(root: &Path, tol: f64) -> CaseVerificationResult {
    let name = "Scene VLM Induced Drag";
    let sc = scene(r#"{"schema_version":"0.1.0","case_name":"verify_vlm","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0,"mach":0.0},"solver":{"kind":"vlm","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":24,"n_chord":4}}}"#);
    match run_scene(&sc, root) {
        Ok(out) => {
            let v = &out.results["vlm"];
            let (cl, cdi, ar) = match gate_inputs(v, &["cl", "cdi", "aspect_ratio"]) {
                Ok(vals) => (vals[0], vals[1], vals[2]),
                Err(why) => {
                    return fail(
                        name,
                        "cdi_rel_error_vs_lifting_line",
                        f64::INFINITY,
                        tol,
                        format!("vlm results are unusable: {why}"),
                    );
                }
            };
            let ll = cl * cl / (std::f64::consts::PI * ar * 0.98);
            let err = if ll > 0.0 { (cdi - ll).abs() / ll } else { f64::INFINITY };
            CaseVerificationResult {
                name: name.to_string(),
                passed: err < tol,
                metric_name: "cdi_rel_error_vs_lifting_line".to_string(),
                measured_value: err,
                tolerance: tol,
                details: format!("cdi={cdi:.5} vs lifting-line {ll:.5} (e=0.98, AR={ar:.2})"),
            }
        }
        Err(e) => fail(name, "cdi_rel_error_vs_lifting_line", f64::INFINITY, tol, format!("run_scene failed: {e}")),
    }
}

/// Propwash: BEMT slipstream vs actuator-disk slipstream. Tolerance 5%
/// matches the propulsion unit test.
fn check_propwash(root: &Path) -> CaseVerificationResult {
    let name = "Scene Propwash BEMT Slipstream";
    let sc = scene(r#"{"schema_version":"0.1.0","case_name":"verify_pw","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"propwash","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":12,"n_chord":2},"propeller":{"radius_m":0.45,"hub_radius_m":0.08,"num_blades":2,"rpm":4500.0,"pitch_deg_at_75pct":22.0,"chord_m":0.06,"freestream_m_s":25.0,"rho_kg_m3":1.225,"y_center_m":0.0}}}"#);
    match run_scene(&sc, root) {
        Ok(out) => {
            let b = &out.results["propwash"]["bemt"];
            let (slip, disk, thrust) = match gate_inputs(
                b,
                &[
                    "mean_slipstream_m_s",
                    "actuator_disk_slipstream_m_s",
                    "thrust_n",
                ],
            ) {
                Ok(vals) => (vals[0], vals[1], vals[2]),
                Err(why) => {
                    return fail(
                        name,
                        "slipstream_rel_error_vs_actuator_disk",
                        f64::INFINITY,
                        0.05,
                        format!("propwash BEMT results are unusable: {why}"),
                    );
                }
            };
            let err = if disk > 0.0 { (slip - disk).abs() / disk } else { f64::INFINITY };
            let tol = 0.05;
            CaseVerificationResult {
                name: name.to_string(),
                passed: err < tol,
                metric_name: "slipstream_rel_error_vs_actuator_disk".to_string(),
                measured_value: err,
                tolerance: tol,
                details: format!(
                    "bemt slipstream={slip:.3} m/s vs actuator disk {disk:.3} m/s, thrust={thrust:.2} N"
                ),
            }
        }
        Err(e) => fail(name, "slipstream_rel_error_vs_actuator_disk", f64::INFINITY, 0.05, format!("run_scene failed: {e}")),
    }
}

/// Unsteady: peak Cl vs published Leishman-Beddoes 1.95 (k=0.10, 10+/-10 deg).
/// Tolerance 12% matches the unsteady unit test.
fn check_unsteady(root: &Path) -> CaseVerificationResult {
    let name = "Scene Unsteady Peak Cl";
    let sc = scene(r#"{"schema_version":"0.1.0","case_name":"verify_u","operating_point":{"angle_of_attack_deg":10.0,"reynolds_number":1000000.0},"solver":{"kind":"unsteady","unsteady":{"chord_m":1.0,"freestream_m_s":30.0,"mean_alpha_deg":10.0,"amp_alpha_deg":10.0,"reduced_freq_k":0.1,"static_stall_deg":13.5,"steps_per_cycle":90,"cycles":2,"enable_gust":false}}}"#);
    match run_scene(&sc, root) {
        Ok(out) => {
            let u = &out.results["unsteady"];
            let (peak, hyst) =
                match gate_inputs(u, &["peak_cl", "hysteresis_delta_cl_at_mean"]) {
                    Ok(vals) => (vals[0], vals[1]),
                    Err(why) => {
                        return fail(
                            name,
                            "peak_cl_rel_error_vs_1.95",
                            f64::INFINITY,
                            0.12,
                            format!("unsteady results are unusable: {why}"),
                        );
                    }
                };
            let err = (peak - 1.95).abs() / 1.95;
            let tol = 0.12;
            CaseVerificationResult {
                name: name.to_string(),
                passed: err < tol && hyst > 0.0,
                metric_name: "peak_cl_rel_error_vs_1.95".to_string(),
                measured_value: err,
                tolerance: tol,
                details: format!("peak_cl={peak:.3} vs published 1.95, hysteresis delta_cl={hyst:.3} must be > 0"),
            }
        }
        Err(e) => fail(name, "peak_cl_rel_error_vs_1.95", f64::INFINITY, 0.12, format!("run_scene failed: {e}")),
    }
}

/// RANS, scene path. Runs the backward-facing step at a Reynolds number the
/// demo mesh resolves to a steady state and checks four independent things:
/// the solve converged, the wake separates, it reattaches inside the domain at
/// a physically plausible distance behind the step, and the integrated drag is
/// in the band the converged solution occupies. It also checks the documented
/// headline rule (cl = cm = 0, attached_flow = false).
///
/// Above roughly Re = 2,000 the wake on this mesh is genuinely unsteady, so a
/// steady solve has no fixed point; that is why the gate is laminar and why it
/// reports the residual it actually reached.
fn check_rans(root: &Path) -> CaseVerificationResult {
    let name = "Scene RANS Step Separation, Reattachment and Drag";
    let sc = scene(r#"{"schema_version":"0.1.0","case_name":"verify_rans","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"rans","rans":{"model":"k_omega_sst","reynolds":1000.0,"freestream_u":1.0,"iterations":800,"nx":40,"ny":20,"nz":2}}}"#);
    match run_scene(&sc, root) {
        Ok(out) => {
            let r = &out.results["rans"];
            let (cd, resid, sep) = match gate_inputs(r, &["cd_total", "final_residual", "separated_cells"])
            {
                Ok(vals) => (vals[0], vals[1], vals[2]),
                Err(why) => {
                    return fail(
                        name,
                        "final_residual",
                        f64::INFINITY,
                        1e-2,
                        format!("rans results are unusable: {why}"),
                    );
                }
            };
            let reattach = r["reattachment_x"].as_f64();
            let h = &out.receipt.headline_coefficients;
            let headline_ok = h.cl == 0.0 && h.cm == 0.0 && !h.attached_flow;
            let converged = resid.is_finite() && resid < 1e-2;
            // Reattachment distance measured in step heights behind the step
            // trailing face (x = 1.4, step height 0.35).
            let heights = reattach.map(|x| (x - 1.4) / 0.35);
            let reattach_ok = heights.is_some_and(|d| (2.0..=16.0).contains(&d));
            let drag_ok = cd.is_finite() && (1.5..=6.0).contains(&cd);
            let passed = converged && sep > 0.0 && reattach_ok && drag_ok && headline_ok;
            CaseVerificationResult {
                name: name.to_string(),
                passed,
                metric_name: "final_residual".to_string(),
                measured_value: resid,
                tolerance: 1e-2,
                details: format!(
                    "Re=1000 on 40x20x2: residual={resid:.2e} < 1e-2: {converged}; \
                     separated_cells={sep:.0} > 0; reattachment={reattach:?} \
                     ({heights:?} step heights) in 2..=16: {reattach_ok}; \
                     cd_total={cd:.4} in 1.5..=6.0: {drag_ok}; \
                     headline cl=cm=0 attached_flow=false: {headline_ok}"
                ),
            }
        }
        Err(e) => fail(name, "final_residual", f64::INFINITY, 1e-2, format!("run_scene failed: {e}")),
    }
}

/// RANS, analytic gate. The periodic channel driven by a uniform body force has
/// the closed-form solution `u(y) = G y (H - y) / (2 nu)`. This runs the real
/// solver machinery (`solve_rans_field` on `RansMesh::periodic_channel`) and
/// measures the L2 error against that parabola, so a RANS result is checked
/// against mathematics rather than against itself.
fn check_rans_poiseuille() -> CaseVerificationResult {
    use crate::rans::{RansConfig, RansMesh, RansModel, solve_rans_field};

    let name = "RANS Periodic Channel vs Poiseuille";
    let re = 50.0;
    let u_max_target = 0.05;
    // The solver defines nu = u_ref * height / Re with height = 1.
    let nu = u_max_target / re;
    let force = 8.0 * nu * u_max_target;
    let mesh = RansMesh::periodic_channel(4, 24, force);
    let cfg = RansConfig {
        model: RansModel::SpalartAllmaras,
        reynolds: re,
        freestream_u: u_max_target,
        iterations: 600,
    };
    let tol = 0.02;
    match solve_rans_field(&mesh, &cfg) {
        Ok((report, u, _p)) => {
            let (mut es, mut rs) = (0.0f64, 0.0f64);
            for j in 0..mesh.ny {
                let y = mesh.cells[mesh.idx(0, j, 0)].center[1];
                let exact = force / (2.0 * nu) * y * (1.0 - y);
                es += (u[mesh.idx(0, j, 0)] - exact).powi(2);
                rs += exact.powi(2);
            }
            // A zero reference norm is not a perfect score. The old
            // `rs.max(1e-300)` turned it into one: a channel driven by a non-zero
            // force that returned an all-zero velocity field would divide 0 by
            // 1e-300 and be reported as an exact match to the parabola.
            if rs <= 0.0 {
                return fail(
                    name,
                    "profile_rel_l2_error",
                    f64::INFINITY,
                    tol,
                    "the analytic reference has zero norm, so no comparison is possible"
                        .to_string(),
                );
            }
            let err = (es / rs).sqrt();
            CaseVerificationResult {
                name: name.to_string(),
                passed: err < tol && report.final_residual.is_finite(),
                metric_name: "profile_rel_l2_error".to_string(),
                measured_value: err,
                tolerance: tol,
                details: format!(
                    "4x24 periodic channel, Re=50, G-driven: L2 error vs analytic \
                     parabola < 2% (residual {:.2e}), nu_t/nu max = {:.3}",
                    report.final_residual, report.max_eddy_viscosity_ratio
                ),
            }
        }
        Err(e) => fail(name, "profile_rel_l2_error", f64::INFINITY, tol, format!("solve failed: {e}")),
    }
}

/// CPU LBM: profile vs analytic parabola scaled to the measured peak.
/// Tolerance 3% matches the LBM unit test.
const LBM_PROFILE_TOL: f64 = 0.03;

/// Reads the LBM profile out of a results array.
///
/// A non-numeric sample is a broken result, not a sample to skip: dropping it
/// would silently shrink the profile this gate compares with the parabola.
fn parse_lbm_profile(raw: &[serde_json::Value]) -> Result<Vec<f64>, String> {
    let mut prof = Vec::with_capacity(raw.len());
    for (j, v) in raw.iter().enumerate() {
        match v.as_f64() {
            Some(x) if x.is_finite() => prof.push(x),
            other => {
                return Err(format!(
                    "profile sample {j} is {other:?}, which is not a finite number"
                ));
            }
        }
    }
    Ok(prof)
}

fn check_lbm_cpu(root: &Path) -> CaseVerificationResult {
    let name = "Scene CPU LBM Poiseuille Profile";
    let sc = scene(r#"{"schema_version":"0.1.0","case_name":"verify_lbm","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"lbm_poiseuille_cpu","lbm":{"nx":8,"ny":21,"nz":4,"steps":1500,"omega":1.0,"body_fx":0.00001}}}"#);
    match run_scene(&sc, root) {
        Ok(out) => {
            let raw = match out.results["lbm_poiseuille_cpu"]["profile"].as_array() {
                Some(a) => a,
                None => {
                    return fail(
                        name,
                        "profile_rel_l2_error",
                        f64::INFINITY,
                        LBM_PROFILE_TOL,
                        "lbm results carry no `profile` array; the solver's result schema and this \
                         gate disagree"
                            .to_string(),
                    );
                }
            };
            // A non-numeric sample is a broken result, not a sample to skip.
            let prof = match parse_lbm_profile(raw) {
                Ok(p) => p,
                Err(why) => {
                    return fail(
                        name,
                        "profile_rel_l2_error",
                        f64::INFINITY,
                        LBM_PROFILE_TOL,
                        format!("lbm profile is unusable: {why}"),
                    );
                }
            };
            let ny = prof.len();
            let tol = LBM_PROFILE_TOL;
            if ny < 3 || prof[ny / 2] <= 0.0 {
                return fail(name, "profile_rel_l2_error", f64::INFINITY, tol, format!("bad profile, len={ny}"));
            }
            let u_max = prof[ny / 2];
            let (mut es, mut rs) = (0.0, 0.0);
            for (j, &u) in prof.iter().enumerate().skip(1).take(ny - 2) {
                let yn = (j as f64 - 0.5) / ((ny - 2) as f64);
                let ue = 4.0 * u_max * yn * (1.0 - yn);
                es += (u - ue).powi(2);
                rs += ue.powi(2);
            }
            let err = (es / rs).sqrt();
            CaseVerificationResult {
                name: name.to_string(),
                passed: err < tol,
                metric_name: "profile_rel_l2_error".to_string(),
                measured_value: err,
                tolerance: tol,
                details: format!("ny={ny}, centerline u_max={u_max:.6} vs analytic parabola"),
            }
        }
        Err(e) => fail(name, "profile_rel_l2_error", f64::INFINITY, 0.03, format!("run_scene failed: {e}")),
    }
}

/// Contract: a panel scene with no airfoil must fail at preflight with `missing_airfoil`.
/// Metric code: 0.0 = correct error, 1.0 = anything else.
fn check_missing_airfoil(root: &Path) -> CaseVerificationResult {
    let sc = scene(r#"{"schema_version":"0.1.0","case_name":"verify_nofoil","operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0}}"#);
    let (measured, details) = match run_scene(&sc, root) {
        Err(SceneRunError::Preflight { code, .. }) if code == "missing_airfoil" => (
            0.0,
            "panel scene without airfoil failed at preflight with missing_airfoil, as required".to_string(),
        ),
        Err(e) => (1.0, format!("wrong error variant: {e}")),
        Ok(_) => (1.0, "run_scene unexpectedly succeeded without an airfoil".to_string()),
    };
    CaseVerificationResult {
        name: "Scene Contract Missing Airfoil".to_string(),
        passed: measured == 0.0,
        metric_name: "error_variant_code".to_string(),
        measured_value: measured,
        tolerance: 0.0,
        details,
    }
}

/// Contract: a panel scene with a valid airfoil but Reynolds number 0.0 must
/// fail at preflight with `bad_reynolds`.
/// Metric code: 0.0 = correct error, 1.0 = anything else.
fn check_preflight_bad_re(root: &Path) -> CaseVerificationResult {
    let sc = scene(r#"{"schema_version":"0.1.0","case_name":"verify_preflight_bad_re","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":0.0}}"#);
    let (measured, details) = match run_scene(&sc, root) {
        Err(SceneRunError::Preflight { code, .. }) if code == "bad_reynolds" => (
            0.0,
            "panel scene with Reynolds number 0.0 failed at preflight with bad_reynolds, as required".to_string(),
        ),
        Err(e) => (1.0, format!("wrong error variant: {e}")),
        Ok(_) => (1.0, "run_scene unexpectedly succeeded with Reynolds number 0.0".to_string()),
    };
    CaseVerificationResult {
        name: "Scene Contract Preflight Bad Re".to_string(),
        passed: measured == 0.0,
        metric_name: "error_variant_code".to_string(),
        measured_value: measured,
        tolerance: 0.0,
        details,
    }
}

/// Contract: a repeat panel run gives the same results_hash.
/// Metric code: 0.0 = hashes equal, 1.0 = differ or a run failed.
fn check_repeat_hash(root: &Path) -> CaseVerificationResult {
    let sc = scene(r#"{"schema_version":"0.1.0","case_name":"verify_panel","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}}"#);
    let measured = match (run_scene(&sc, root), run_scene(&sc, root)) {
        (Ok(a), Ok(b)) if a.receipt.results_hash == b.receipt.results_hash => 0.0,
        _ => 1.0,
    };
    CaseVerificationResult {
        name: "Scene Contract Repeat Hash".to_string(),
        passed: measured == 0.0,
        metric_name: "results_hash_equal_code".to_string(),
        measured_value: measured,
        tolerance: 0.0,
        details: "0.0 = two runs gave the same results_hash; 1.0 = hashes differ or a run failed".to_string(),
    }
}

/// 1. Steady 1D-cross-stream Poiseuille channel solver vs analytic parabolic profile.
fn verify_poiseuille() -> CaseVerificationResult {
    let ny = 65usize;
    let h = 1.0_f64;
    let dy = h / ((ny - 1) as f64);
    let mu = 1.0_f64;
    let dp_dx = -8.0_f64; // gives u_max = 1.0 at centerline y = 0.5
    let mut u = vec![0.0_f64; ny];

    for _ in 0..4000 {
        for j in 1..ny - 1 {
            u[j] = 0.5 * (u[j - 1] + u[j + 1] - (dp_dx / mu) * dy * dy);
        }
    }

    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (j, &uj) in u.iter().enumerate() {
        let y = j as f64 * dy;
        let u_exact = (-dp_dx / (2.0 * mu)) * y * (h - y);
        err_sq += (uj - u_exact).powi(2);
        ref_sq += u_exact.powi(2);
    }
    let rel_l2 = (err_sq / ref_sq).sqrt();
    let tol = 1e-4;
    CaseVerificationResult {
        name: "Poiseuille Channel Flow".to_string(),
        passed: rel_l2 < tol,
        metric_name: "relative_L2_error".to_string(),
        measured_value: rel_l2,
        tolerance: tol,
        details: "65-node channel vs analytic u(y) = -(dp/dx)/(2 mu) * y(H-y)".to_string(),
    }
}

/// 2. Flat-plate laminar boundary layer (Thwaites at zero pressure gradient) vs Blasius.
fn verify_blasius() -> CaseVerificationResult {
    let re_l = 500_000.0_f64;
    let nu = 1.0 / re_l;
    let x = 0.8_f64;
    // Zero-pressure-gradient Thwaites: theta(x) = sqrt(0.45 * nu * x)
    // Cf = 2 * l(0) * nu / (U * theta) where l(0) = 0.220
    let theta = (0.45 * nu * x).sqrt();
    let cf_thwaites = 2.0 * 0.220 * nu / theta;
    let re_x = x * re_l;
    let cf_blasius = 0.664 / re_x.sqrt();
    let rel_err = (cf_thwaites - cf_blasius).abs() / cf_blasius;
    let tol = 0.03;
    CaseVerificationResult {
        name: "Flat-Plate Blasius (Re_x = 4e5)".to_string(),
        passed: rel_err < tol,
        metric_name: "relative_Cf_error".to_string(),
        measured_value: rel_err,
        tolerance: tol,
        details: format!("Cf_ibl={cf_thwaites:.6} vs Cf_blasius={cf_blasius:.6}"),
    }
}

/// 3. 2D Lid-Driven Cavity at Re = 100 (streamfunction-vorticity) vs Ghia et al. (1982).
fn verify_lid_driven_cavity_re100() -> CaseVerificationResult {
    let n = 41usize;
    let h = 1.0 / ((n - 1) as f64);
    let re = 100.0_f64;
    let u_lid = 1.0_f64;

    let mut psi = vec![vec![0.0_f64; n]; n];
    let mut omega = vec![vec![0.0_f64; n]; n];

    for _iter in 0..2500 {
        // Solve Poisson: laplacian(psi) = -omega
        for _p in 0..8 {
            for i in 1..n - 1 {
                for j in 1..n - 1 {
                    psi[i][j] = 0.25
                        * (psi[i + 1][j] + psi[i - 1][j] + psi[i][j + 1] + psi[i][j - 1]
                            + h * h * omega[i][j]);
                }
            }
        }

        // Thom's wall vorticity boundary conditions
        for i in 0..n {
            omega[i][0] = -2.0 * psi[i][1] / (h * h);
            omega[i][n - 1] = -2.0 * psi[i][n - 2] / (h * h) - 2.0 * u_lid / h;
        }
        for j in 0..n {
            omega[0][j] = -2.0 * psi[1][j] / (h * h);
            omega[n - 1][j] = -2.0 * psi[n - 2][j] / (h * h);
        }

        // Steady vorticity transport (Gauss-Seidel)
        let mut next_omega = omega.clone();
        for i in 1..n - 1 {
            for j in 1..n - 1 {
                let u = (psi[i][j + 1] - psi[i][j - 1]) / (2.0 * h);
                let v = -(psi[i + 1][j] - psi[i - 1][j]) / (2.0 * h);
                let adv_x = u * (omega[i + 1][j] - omega[i - 1][j]) / (2.0 * h);
                let adv_y = v * (omega[i][j + 1] - omega[i][j - 1]) / (2.0 * h);
                let diff = (omega[i + 1][j] + omega[i - 1][j] + omega[i][j + 1] + omega[i][j - 1])
                    / (re * h * h);
                let rhs = diff - adv_x - adv_y;
                next_omega[i][j] = 0.7 * omega[i][j] + 0.3 * (rhs * re * h * h / 4.0);
            }
        }
        omega = next_omega;
    }

    // Ghia et al. (1982) Re=100 u(y) at x = 0.5
    let ghia_y_u: [(f64, f64); 9] = [
        (0.0000, 0.00000),
        (0.1016, -0.06434),
        (0.1719, -0.10150),
        (0.2813, -0.15662),
        (0.4531, -0.21090),
        (0.5000, -0.20581),
        (0.6172, -0.13641),
        (0.7344, 0.00332),
        (0.8516, 0.23151),
    ];

    let mid_i = n / 2;
    let mut sq_err = 0.0_f64;
    for &(y_ref, u_ref) in &ghia_y_u {
        // Samples are bracketed by interior nodes: the wall rows carry the no-slip
        // boundary value exactly, so `y_ref = 0` is read at the first interior node
        // `y = h`, a first-order offset of one cell in a profile whose error there
        // is `O(u^2 / h)`.
        let j_f = y_ref / h;
        let j0 = (j_f.floor() as usize).clamp(1, n - 2);
        let j1 = (j0 + 1).min(n - 2);
        let t = (j_f - j0 as f64).clamp(0.0, 1.0);
        let u_j0 = (psi[mid_i][j0 + 1] - psi[mid_i][j0 - 1]) / (2.0 * h);
        let u_j1 = (psi[mid_i][j1 + 1] - psi[mid_i][j1 - 1]) / (2.0 * h);
        let u_num = u_j0 * (1.0 - t) + u_j1 * t;
        sq_err += (u_num - u_ref).powi(2);
    }
    let rms = (sq_err / ghia_y_u.len() as f64).sqrt();
    let tol = 0.02;
    CaseVerificationResult {
        name: "Lid-Driven Cavity (Re = 100)".to_string(),
        passed: rms < tol,
        metric_name: "ghia_centerline_u_RMS".to_string(),
        measured_value: rms,
        tolerance: tol,
        details: "41x41 streamfunction-vorticity vs Ghia, Ghia & Shin (1982)".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_suite_passes_and_has_one_case_per_solver() {
        let rep = run_scene_verification(&root());
        for c in &rep.cases {
            assert!(c.passed, "{} failed: {} = {} ({})", c.name, c.metric_name, c.measured_value, c.details);
        }
        assert!(rep.all_passed);
        let names: Vec<&str> = rep.cases.iter().map(|c| c.name.as_str()).collect();
        for want in ["Scene Panel 2D", "Scene VLM", "Scene Propwash", "Scene Unsteady", "Scene RANS", "Scene CPU LBM", "Scene Contract"] {
            assert!(names.iter().any(|n| n.contains(want)), "missing case for {want}: {names:?}");
        }
    }

    #[test]
    fn scene_gate_can_say_no() {
        let c = check_vlm(&root(), 1e-9);
        assert!(!c.passed, "impossible tolerance must fail, got measured={}", c.measured_value);
    }

    /// A gate input that is absent or not a number is a harness failure with a
    /// message naming the key. It used to read as `0.0`, so a renamed results
    /// field surfaced as "cdi=0.00000 vs lifting-line 0.00000" — a physics
    /// failure that never happened.
    #[test]
    fn missing_gate_inputs_are_named_not_read_as_zero() {
        let v = serde_json::json!({ "cl": 0.9, "cdi": "bad", "aspect_ratio": 6.0 });
        assert_eq!(gate_input(&v, "cl").unwrap(), 0.9);
        let err = gate_input(&v, "cdi").unwrap_err();
        assert!(err.contains("cdi"), "{err}");
        assert!(err.contains("not a number"), "{err}");
        let err = gate_input(&v, "cl_max").unwrap_err();
        assert!(err.contains("cl_max") && err.contains("missing"), "{err}");
        let nan = serde_json::json!({ "cl": serde_json::Value::Null });
        let err = gate_input(&nan, "cl").unwrap_err();
        assert!(err.contains("not a number"), "{err}");
        // `gate_inputs` reports the first bad key in the requested order.
        let err = gate_inputs(&v, &["cl", "cdi"]).unwrap_err();
        assert!(err.contains("cdi"), "{err}");
    }

    /// The LBM profile gate refuses a broken profile instead of dropping the
    /// bad samples: a dropped sample would shrink the very profile it checks,
    /// and the gate would still report a passing L2 error.
    #[test]
    fn lbm_gate_refuses_a_broken_profile() {
        let with_bad = serde_json::json!([0.0, 1.0, "oops", 1.0, 0.0]);
        let err = parse_lbm_profile(with_bad.as_array().unwrap()).unwrap_err();
        assert!(err.contains("sample 2"), "{err}");
        assert!(err.contains("not a finite number"), "{err}");
        let with_null = serde_json::json!([0.0, null, 1.0]);
        assert!(parse_lbm_profile(with_null.as_array().unwrap()).is_err());
        let clean = serde_json::json!([0.0, 1.0, 1.0, 0.0]);
        assert_eq!(
            parse_lbm_profile(clean.as_array().unwrap()).unwrap(),
            vec![0.0, 1.0, 1.0, 0.0]
        );
    }

    #[test]
    fn first_flight_naca0012_template_runs_deterministically() {
        let sc = CaseScene::first_flight_naca0012_scene()
            .expect("bundled first-flight template must parse");
        assert!(CaseScene::first_flight_naca0012_json().contains("\"panel2d\""));
        let root = root();
        let first = run_scene(&sc, &root).expect("first flight run should succeed");
        let second = run_scene(&sc, &root).expect("first flight run should succeed");
        assert_eq!(first.receipt.results_hash, second.receipt.results_hash);
        let cl = first.receipt.headline_coefficients.cl;
        assert!(
            cl.is_finite() && cl > 0.0,
            "lift coefficient must be finite and positive, got {cl}"
        );
    }

    fn root() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn canonical_suite_passes() {
        let rep = run_canonical_verification();
        for c in &rep.cases {
            assert!(c.passed, "{} failed: {} = {}", c.name, c.metric_name, c.measured_value);
        }
        assert!(rep.all_passed);
    }

    #[test]
    fn airfoil_gates_match_cli_computation() {
        let gates = run_airfoil_gates(&root()).expect("airfoil gates must run");
        assert_eq!(gates.len(), 2, "expected gates for 0012 and 2412");
        let gate_0012 = gates
            .iter()
            .find(|g| g.airfoil == "NACA 0012")
            .expect("0012 gate present");
        let gate_2412 = gates
            .iter()
            .find(|g| g.airfoil == "NACA 2412")
            .expect("2412 gate present");
        assert_eq!(gate_0012.points_checked, 5, "0012 table has 5 points");
        assert_eq!(gate_2412.points_checked, 5, "2412 table has 5 points");
        assert!(
            gate_0012.passed,
            "0012 gate must pass: max_cl_rel_err={} max_cd_rel_err={} elapsed_ms={}",
            gate_0012.max_cl_rel_err, gate_0012.max_cd_rel_err, gate_0012.elapsed_ms
        );
        assert!(
            gate_2412.passed,
            "2412 gate must pass: max_cl_rel_err={} max_cd_rel_err={} elapsed_ms={}",
            gate_2412.max_cl_rel_err, gate_2412.max_cd_rel_err, gate_2412.elapsed_ms
        );
        assert!(
            (gate_2412.max_cl_rel_err - 0.0289).abs() <= 0.001,
            "2412 max_cl_rel_err must be 0.0289 +- 0.001, got {}",
            gate_2412.max_cl_rel_err
        );
    }
}
