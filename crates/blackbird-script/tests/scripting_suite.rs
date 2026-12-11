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
fn a_scene_the_cli_would_refuse_is_not_reported_valid_to_a_script() {
    // `scene::validate()` used to answer `"valid": true` for every scene: it
    // hashed the scene and evaluated the atmosphere but never ran
    // `blackbird_core::preflight`. A script could therefore set Reynolds to
    // zero, be told the scene was valid, and submit a run that
    // `blackbird scene validate` refuses with `bad_reynolds`. This checks the
    // script sees the same blocker the CLI prints.
    let src = r#"
        pub fn main() {
            let sc = scene::load("cases/naca0012_re1e6/case.blackbird.json");
            let good = scene::validate();
            scene::set("/operating_point/reynolds_number", 0.0);
            let bad = scene::validate();
            #{
                good_valid: good.valid,
                bad_valid: bad.valid,
                good_blockers: good.preflight.blockers.len(),
                bad_blockers: bad.preflight.blockers.len(),
                first_code: bad.preflight.blockers[0].code,
                first_message: bad.preflight.blockers[0].message,
            }
        }
    "#;
    check_script(src).expect("admission check should pass");
    let out = run_script(src, None, &default_cfg()).expect("validate script should run");
    let r = &out.return_value;
    assert_eq!(r["good_valid"], true, "the shipped case must be valid");
    assert_eq!(r["good_blockers"], 0);
    assert_eq!(
        r["bad_valid"], false,
        "a zero Reynolds number is a blocker the CLI refuses, so validate must not say valid"
    );
    assert!(
        r["bad_blockers"].as_u64().unwrap_or(0) >= 1,
        "the blocker list must carry the reason: {r:?}"
    );
    assert_eq!(r["first_code"], "bad_reynolds");
    let msg = r["first_message"].as_str().unwrap_or("");
    assert!(
        msg.contains("reynolds_number"),
        "the blocker must name the field to fix: {msg}"
    );
}

#[test]
fn a_script_seed_override_is_recorded_against_the_seed_the_scene_asked_for() {
    // A script-level seed replaces the scene's, the same way `blackbird run
    // --seed` does. The journal used to record only the resulting hash, so the
    // substitution was invisible: a reader could not tell a scene that asked
    // for seed 0 from one overridden to 11. Both the requested and the applied
    // seed are now in the entry.
    let src = r#"
        pub fn main() {
            let sc = scene::load("cases/naca0012_re1e6/case.blackbird.json");
            let id = run::submit(sc);
            let r = run::results(id);
            #{ id: id, seed: r.receipt.seed }
        }
    "#;
    check_script(src).expect("admission check should pass");
    let cfg = ScriptConfig {
        seed: 11,
        ..default_cfg()
    };
    let out = run_script(src, None, &cfg).expect("seeded script should run");
    assert_eq!(out.return_value["seed"], 11, "the run must use the override");

    let entry = out
        .journal_entries
        .iter()
        .find(|e| e.operation == "scene.load")
        .expect("a scene.load journal entry");
    assert_eq!(
        entry.parameters["scene_seed_requested"], 0,
        "the scene's own seed must be kept in the record: {:?}",
        entry.parameters
    );
    assert_eq!(entry.parameters["seed_applied"], 11);
    assert_eq!(entry.parameters["seed_overridden_by_script_config"], true);

    // With no script seed the scene keeps its own, and the entry says so.
    let out = run_script(src, None, &default_cfg()).expect("unseeded script should run");
    assert_eq!(out.return_value["seed"], 0);
    let entry = out
        .journal_entries
        .iter()
        .find(|e| e.operation == "scene.load")
        .expect("a scene.load journal entry");
    assert_eq!(entry.parameters["seed_overridden_by_script_config"], false);
    assert_eq!(entry.parameters["scene_seed_requested"], 0);
    assert_eq!(entry.parameters["seed_applied"], 0);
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
fn sandbox_blocks_raw_stdout_so_json_stays_parseable() {
    // stdout belongs to the JSON contract; scripts log through `log::info`/`log::warn`.
    for src in [
        r#"pub fn main() { std::io::println("hijack") }"#,
        r#"pub fn main() { std::io::print("hijack") }"#,
        r#"pub fn main() { std::io::dbg("hijack") }"#,
    ] {
        let err = check_script(src).expect_err("raw stdout must fail admission check");
        assert!(matches!(err, ScriptError::AdmissionFailed(_)), "{err:?}");
    }
    // `log::info` is the supported path and is captured, not printed.
    let out = run_script(
        r#"pub fn main() { log::info("captured"); 7 }"#,
        None,
        &default_cfg(),
    )
    .expect("log::info must work");
    assert_eq!(out.return_value, 7);
    assert_eq!(out.logs, vec!["INFO: captured".to_string()]);
}

#[test]
fn rune_heap_memory_limit_is_enforced() {
    // 100_000 i64 values (0.8 MB) against a 64 KiB Rune-heap cap.
    let grow = r#"
        pub fn main() {
            let v = [];
            let i = 0;
            while i < 100_000 {
                v.push(i);
                i += 1;
            }
            v.len()
        }
    "#;
    let cfg = ScriptConfig {
        memory_limit_bytes: 64 * 1024,
        wall_clock_timeout_ms: 10_000,
        ..default_cfg()
    };
    let err = run_script(grow, None, &cfg).expect_err("memory limit must stop the allocation");
    match err {
        ScriptError::BudgetExceeded { limit_kind, .. } => {
            assert_eq!(limit_kind, "memory_limit_bytes");
        }
        other => panic!("expected a memory budget error, got {other:?}"),
    }
    // The same script fits inside the default 16 MiB budget.
    let cfg = ScriptConfig {
        wall_clock_timeout_ms: 30_000,
        ..default_cfg()
    };
    let out = run_script(grow, None, &cfg).expect("default budget must admit 0.8 MB");
    assert_eq!(out.return_value, 100_000);
}

#[test]
fn cancelled_run_releases_its_results() {
    let src = r#"
        pub fn main() {
            let sc = scene::load("cases/naca0012_re1e6/case.blackbird.json");
            let id = run::submit(sc);
            let cancelled = run::cancel(id);
            let st = run::status(id);
            log::info(`cancelled=${cancelled}, status=${st}`);
            run::results(id)
        }
    "#;
    let err = run_script(src, None, &default_cfg())
        .expect_err("results of a cancelled run must not be returned");
    assert!(
        err.to_string().contains("cancelled"),
        "error should say the run was cancelled: {err}"
    );
}

#[test]
fn weather_never_invents_numbers() {
    // An empty data dir with no frozen record: either a live import succeeds, or the call fails
    // loudly. What it must never do is return fabricated surface state.
    let scratch = std::env::temp_dir().join(format!(
        "bb-script-weather-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&scratch).unwrap();
    let host = blackbird_script::host::ScriptHostState::new(
        ScriptConfig {
            project_root: scratch.clone(),
            ..Default::default()
        },
        "0".repeat(64),
        None,
    );
    match host.frozen_weather(-33.8688, -151.2093, "2026-12-11T00:00:00Z") {
        Ok(v) => {
            let source = v["provenance"]["source"].as_str().unwrap_or("");
            assert!(
                !source.contains("offline-isa-fallback"),
                "fabricated provenance must not be produced, got '{source}'"
            );
            assert_eq!(v["requested_time_iso"], "2026-12-11T00:00:00Z");
        }
        Err(e) => assert!(
            e.contains("does not fabricate weather"),
            "offline failure must name the fix, got: {e}"
        ),
    }
    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn sandbox_rejects_symlinked_path_escape() {
    // A link inside the project tree that points outside it must not be readable.
    let root = std::env::temp_dir().join(format!("bb-script-link-{}", std::process::id()));
    let outside = std::env::temp_dir().join(format!("bb-script-outside-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&outside);
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("secret.json"), "{}").unwrap();

    #[cfg(unix)]
    let linked = std::os::unix::fs::symlink(&outside, root.join("link")).is_ok();
    #[cfg(windows)]
    let linked = std::os::windows::fs::symlink_dir(&outside, root.join("link")).is_ok();

    if linked {
        let host = blackbird_script::host::ScriptHostState::new(
            ScriptConfig {
                project_root: root.clone(),
                ..Default::default()
            },
            "0".repeat(64),
            None,
        );
        let err = host
            .resolve_scoped_path("link/secret.json")
            .expect_err("symlink escape must be rejected");
        assert!(err.contains("escapes project directory"), "{err}");
    } else {
        // No symlink privilege (Windows without developer mode): nothing to assert.
        eprintln!("symlink creation not permitted on this host; escape test skipped");
    }
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&outside);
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
fn a_math_call_outside_its_domain_is_a_script_error_not_a_host_abort() {
    // `f64::clamp` panics when `lo > hi`, and `x.ln()` answers `-inf`/`NaN`
    // outside its domain. A panic inside a host function is a process abort, so
    // `math::clamp(x, 2.0, 1.0)` used to take the whole host down and
    // `math::ln(-1.0)` used to hand a non-number back to the script, which then
    // flowed into a scene field.
    let reversed = r#"
        pub fn main() {
            math::clamp(0.5, 2.0, 1.0)
        }
    "#;
    let err = run_script(reversed, None, &default_cfg()).expect_err("lo > hi must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("lo") && msg.contains("hi"),
        "the error must name the bounds: {msg}"
    );

    let bad_ln = r#"
        pub fn main() {
            math::ln(0.0)
        }
    "#;
    let err = run_script(bad_ln, None, &default_cfg()).expect_err("ln(0) must fail");
    assert!(
        err.to_string().contains("positive"),
        "the error must name the domain: {err}"
    );

    // The in-domain calls still work.
    let ok = r#"
        pub fn main() {
            #{ c: math::clamp(7.0, 1.0, 4.0), l: math::ln(2.718281828459045) }
        }
    "#;
    let out = run_script(ok, None, &default_cfg()).expect("in-domain math must run");
    assert_eq!(out.return_value["c"], 4.0);
    let l = out.return_value["l"].as_f64().unwrap_or(0.0);
    assert!((l - 1.0).abs() < 1.0e-9, "ln(e) = 1, got {l}");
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
