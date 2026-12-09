use std::path::PathBuf;
use std::time::Instant;

use blackbird_script::{ScriptConfig, ScriptError, check_script, format_script, run_script};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn default_cfg() -> ScriptConfig {
    ScriptConfig {
        project_root: repo_root(),
        ..Default::default()
    }
}

#[test]
fn module_surface_all_functions_work() {
    let src = r#"
        pub fn main() {
            let sc = scene::load("cases/naca0012_re1e6/case.blackbird.json");
            let re0 = scene::get("/operating_point/reynolds_number");
            let h1 = scene::set("/operating_point/angle_of_attack_deg", 3.0);
            let v = scene::validate();
            let id = run::submit(sc);
            let st = run::status(id);
            let res = run::results(id);
            let cancelled = run::cancel(id);
            let st2 = run::status(id);
            let wx = data::weather(22.5, 88.3, "2026-12-09T00:00:00Z");
            let m = math::clamp(math::lerp(0.0, 10.0, 0.25), math::min(1.0, 2.0), math::max(4.0, 5.0));
            let l = math::ln(2.718281828);
            log::info(`re0=${re0}, h1=${h1}, valid=${v.valid}, st=${st}, st2=${st2}, m=${m}, ln=${l}`);
            log::warn("test warn");
            #{
                st: st,
                st2: st2,
                cancelled: cancelled,
                cl: res.receipt.headline_coefficients.cl,
                wx_source: wx.provenance.source,
            }
        }
    "#;
    check_script(src).expect("admission check should pass");
    let out = run_script(src, None, &default_cfg()).expect("module surface script should run");
    assert_eq!(out.return_value["st"], "completed");
    assert_eq!(out.return_value["st2"], "cancelled");
    assert_eq!(out.return_value["cancelled"], true);
    assert!(!out.return_value["wx_source"].as_str().unwrap_or("").is_empty());
    assert!(out.logs.len() >= 2);
}

#[test]
fn budget_infinite_loop_fails_and_host_stays_responsive() {
    let inf = r#"
        pub fn main() {
            let x = 0;
            loop {
                x += 1;
            }
            x
        }
    "#;
    let cfg = ScriptConfig {
        instruction_budget: 200_000,
        wall_clock_timeout_ms: 2_000,
        ..default_cfg()
    };
    let t0 = Instant::now();
    let err = run_script(inf, None, &cfg).expect_err("infinite loop must fail");
    let elapsed = t0.elapsed();
    assert!(
        matches!(err, ScriptError::BudgetExceeded { .. } | ScriptError::Timeout { .. }),
        "unexpected error: {err:?}"
    );
    assert!(elapsed.as_secs_f64() < 2.0, "took too long: {elapsed:?}");

    // Host must remain responsive immediately afterwards
    let ok = r#"pub fn main() { 40 + 2 }"#;
    let out = run_script(ok, None, &default_cfg()).expect("host must stay responsive");
    assert_eq!(out.return_value, 42);
}

#[test]
fn sandbox_rejects_unexposed_std_fs_at_admission() {
    let bad = r#"
        pub fn main() {
            std::fs::read_to_string("Cargo.toml")
        }
    "#;
    let err = check_script(bad).expect_err("std::fs must fail admission check");
    assert!(matches!(err, ScriptError::AdmissionFailed(_)));
}

#[test]
fn sandbox_rejects_path_escape() {
    let escape = r#"
        pub fn main() {
            scene::load("../Cargo.toml")
        }
    "#;
    let err = run_script(escape, None, &default_cfg()).expect_err(".. escape must fail");
    assert!(err.to_string().contains("escapes project directory"));
}

#[test]
fn determinism_same_script_and_scene_yield_identical_hashes() {
    let root = repo_root();
    let src = std::fs::read_to_string(root.join("scripts/examples/polar_sweep.rn")).unwrap();
    let cfg = default_cfg();
    let o1 = run_script(&src, None, &cfg).unwrap();
    let o2 = run_script(&src, None, &cfg).unwrap();
    assert_eq!(o1.script_sha256, o2.script_sha256);
    assert_eq!(o1.scene_hash, o2.scene_hash);
    assert_eq!(o1.results_hash, o2.results_hash);
    assert!(o1.results_hash.is_some());
}

#[test]
fn all_three_examples_run_and_format() {
    let root = repo_root();
    let cfg = default_cfg();
    for rel in [
        "scripts/examples/polar_sweep.rn",
        "scripts/examples/refine_and_rerun.rn",
        "scripts/examples/custom_wind.rn",
    ] {
        let src = std::fs::read_to_string(root.join(rel)).unwrap();
        check_script(&src).unwrap_or_else(|e| panic!("{rel} failed check: {e}"));
        let _formatted = format_script(&src).unwrap_or_else(|e| panic!("{rel} failed fmt: {e}"));
        let out = run_script(&src, None, &cfg).unwrap_or_else(|e| panic!("{rel} failed run: {e}"));
        assert!(!out.journal_entries.is_empty(), "{rel} wrote no journal entries");
    }
}

#[test]
fn script_can_choose_vlm_solver_and_submit() {
    let src = r#"
        pub fn main() {
            let sc = scene::load("cases/wing_vlm_re1e6/scene.json");
            let id = run::submit(sc);
            let res = run::results(id);
            #{
                solver: res.receipt.solver,
                cl: res.receipt.headline_coefficients.cl,
            }
        }
    "#;
    check_script(src).expect("admission check should pass");
    let cfg = ScriptConfig {
        wall_clock_timeout_ms: 30_000,
        ..default_cfg()
    };
    let out = run_script(src, None, &cfg).expect("vlm script should run");
    assert_eq!(out.return_value["solver"], "vlm");
    assert!(out.return_value["cl"].as_f64().unwrap() > 0.1);
}
