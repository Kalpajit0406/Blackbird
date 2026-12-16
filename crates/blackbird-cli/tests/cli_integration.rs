//! End-to-end CLI integration tests: the real `blackbird` binary, run in
//! temp dirs, asserting exit codes, that stdout is clean parseable JSON
//! (diagnostics belong on stderr), and that error text names the file /
//! field / fix a user needs.
//!
//! Before this file the CLI had only inline unit tests over helper
//! functions: arg parsing, the required `--units` flag, missing-file and
//! bad-JSON error text, and every model-creation subcommand's wiring
//! (`cad validate/build`, `aircraft list/build`, `mesh info/validate`,
//! `selection list`, `script check/run`, `scene validate`, `run`) were
//! exercised by no test at all (refresh cycle 1, pipeline-gaps §3.10/§6
//! slice 1). Cases stay small: one panel solve, one wing build, one
//! Gmsh box — no LBM/RANS runs.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::Value;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir =
        std::env::temp_dir().join(format!("blackbird-cli-it-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run(cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_blackbird"))
        .args(args)
        .current_dir(cwd)
        // A stray RUST_LOG in the environment must not make stderr
        // assertions depend on the machine running the test.
        .env_remove("RUST_LOG")
        .output()
        .expect("spawn blackbird binary")
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Parses the WHOLE of stdout as one JSON document. This is the
/// no-pollution assertion: a log line or warning printed to stdout
/// instead of stderr breaks every agent consuming the CLI, and breaks
/// this parse.
fn stdout_json(out: &Output) -> Value {
    let text = stdout(out);
    serde_json::from_str(&text).unwrap_or_else(|e| {
        panic!(
            "stdout is not one JSON document ({e}); exit={:?}\nstdout:\n{text}\nstderr:\n{}",
            out.status.code(),
            stderr(out)
        )
    })
}

fn assert_ok(out: &Output, what: &str) -> Value {
    assert!(
        out.status.success(),
        "{what} should exit 0, got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        stdout(out),
        stderr(out)
    );
    stdout_json(out)
}

fn assert_fails(out: &Output, what: &str) -> String {
    assert!(
        !out.status.success(),
        "{what} should exit non-zero\nstdout:\n{}\nstderr:\n{}",
        stdout(out),
        stderr(out)
    );
    stderr(out)
}

fn write(dir: &Path, name: &str, contents: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, contents).expect("write fixture");
    path
}

fn repo_path(parts: &[&str]) -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("..");
    path.push("..");
    for part in parts {
        path.push(part);
    }
    path
}

const PANEL_SCENE: &str = r#"{
  "schema_version": "0.1.0",
  "case_name": "cli_it_panel",
  "seed": 0,
  "airfoil": { "kind": "naca4", "code": "0012" },
  "solver": { "kind": "panel2d" },
  "operating_point": {
    "angle_of_attack_deg": 4.0,
    "reynolds_number": 1000000.0,
    "mach": 0.0,
    "n_crit": 9.0
  },
  "atmosphere": {
    "geometric_altitude_m": 0.0,
    "pressure_altitude_m": 0.0,
    "temperature_offset_k": 0.0
  }
}"#;

const MSH_SAMPLE: &str = "\
$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
1
2 10 \"plate\"
$EndPhysicalNames
$Nodes
4
1 0.0 0.0 0.0
2 1.0 0.0 0.0
3 1.0 1.0 0.0
4 0.0 1.0 0.0
$EndNodes
$Elements
2
1 2 2 10 1 1 2 3
2 2 2 10 1 1 3 4
$EndElements
";

#[test]
fn help_lists_subcommands_and_unknown_ones_fail_on_stderr() {
    let dir = temp_dir("help");
    let out = run(&dir, &["--help"]);
    assert!(out.status.success(), "--help: {}", stderr(&out));
    let text = stdout(&out);
    for name in [
        "run",
        "cad",
        "aircraft",
        "mesh",
        "selection",
        "script",
        "scene",
        "vehicle",
        "scenario",
        "struct",
        "cfd",
        "multiphysics",
        "opt",
        "cluster",
        "live",
        "demo",
        "report",
        "verify",
        "tier",
        "weather",
        "gpu-info",
        "lbm-bench",
        "lbm-cases",
        "lbm-job4",
        "lbm-job5",
        "lbm-job7",
        "lbm-job8",
        "truth",
        "propwash",
        "unsteady",
    ] {
        assert!(text.contains(name), "--help should list {name}:\n{text}");
    }

    // Unknown subcommand: clap's exit 2, the complaint on stderr, and
    // nothing on stdout for a JSON consumer to choke on.
    let out = run(&dir, &["frobnicate"]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
    assert!(stdout(&out).trim().is_empty(), "stdout: {}", stdout(&out));
    assert!(
        stderr(&out).contains("frobnicate"),
        "stderr: {}",
        stderr(&out)
    );

    // No subcommand at all is also a usage error, not a silent success.
    let out = run(&dir, &[]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).to_lowercase().contains("usage"),
        "stderr: {}",
        stderr(&out)
    );
}

#[test]
fn mesh_info_and_validate_read_a_msh_and_name_their_errors() {
    let dir = temp_dir("mesh-info");
    let msh = write(&dir, "plate.msh", MSH_SAMPLE);
    let msh_arg = msh.to_str().unwrap();

    let info = assert_ok(&run(&dir, &["mesh", "info", msh_arg]), "mesh info");
    assert_eq!(info["node_count"], 4, "{info}");
    assert_eq!(info["element_count"], 2, "{info}");
    assert_eq!(info["format"], "msh2", "{info}");
    assert!(
        info["physical_groups"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g == "plate"),
        "{info}"
    );

    let valid = assert_ok(&run(&dir, &["mesh", "validate", msh_arg]), "mesh validate");
    assert_eq!(valid["valid"], true, "{valid}");
    assert_eq!(valid["node_count"], 4, "{valid}");

    // Missing file: the error names the path the user typed.
    let missing = dir.join("no_such_mesh.msh");
    let err = assert_fails(
        &run(&dir, &["mesh", "info", missing.to_str().unwrap()]),
        "mesh info on a missing file",
    );
    assert!(err.contains("no_such_mesh.msh"), "stderr: {err}");

    // A Gmsh v4 file is refused naming the version, not read as empty.
    let v4 = write(
        &dir,
        "v4.msh",
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n0\n$EndNodes\n",
    );
    let err = assert_fails(
        &run(&dir, &["mesh", "validate", v4.to_str().unwrap()]),
        "mesh validate on a v4 file",
    );
    assert!(err.contains("4.1"), "stderr: {err}");

    // Garbage is refused, not reported as a valid empty mesh.
    let junk = write(&dir, "junk.msh", "this is not a mesh\n");
    assert_fails(
        &run(&dir, &["mesh", "validate", junk.to_str().unwrap()]),
        "mesh validate on garbage",
    );
}

#[test]
fn mesh_generate_without_a_mesh_field_names_the_missing_field() {
    let dir = temp_dir("mesh-gen-nofield");
    let scene = write(&dir, "scene.json", PANEL_SCENE);
    let out_dir = dir.join("out");
    let err = assert_fails(
        &run(
            &dir,
            &[
                "mesh",
                "generate",
                "--scene",
                scene.to_str().unwrap(),
                "--out",
                out_dir.to_str().unwrap(),
            ],
        ),
        "mesh generate on a scene with no mesh field",
    );
    assert!(
        err.contains("'mesh'"),
        "stderr should name the field: {err}"
    );
}

#[test]
fn mesh_generate_builds_a_box_and_info_agrees_with_the_receipt() {
    if Command::new("gmsh").arg("--version").output().is_err() {
        eprintln!("skipping mesh generate CLI test: gmsh not installed");
        return;
    }
    let dir = temp_dir("mesh-gen");
    let scene = write(
        &dir,
        "scene.json",
        r#"{"schema_version":"0.1.0","case_name":"cli_it_mesh",
            "operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000000.0},
            "mesh":{"size_field":{"kind":"uniform","h_max":0.5},
                    "physical_groups":[{"name":"solid","dimension":3}]}}"#,
    );
    let out_dir = dir.join("out");
    let receipt = assert_ok(
        &run(
            &dir,
            &[
                "mesh",
                "generate",
                "--scene",
                scene.to_str().unwrap(),
                "--out",
                out_dir.to_str().unwrap(),
            ],
        ),
        "mesh generate",
    );
    let nodes = receipt["node_count"].as_u64().unwrap();
    let elements = receipt["element_count"].as_u64().unwrap();
    assert!(nodes > 0 && elements > 0, "{receipt}");
    assert!(out_dir.join("case.geo").exists(), "case.geo written");
    let msh = out_dir.join("case.msh");
    assert!(msh.exists(), "case.msh written");

    // The file the receipt describes is the file mesh info reads back:
    // same counts, and the declared group is in it.
    let info = assert_ok(
        &run(&dir, &["mesh", "info", msh.to_str().unwrap()]),
        "mesh info on the generated mesh",
    );
    assert_eq!(
        info["node_count"].as_u64().unwrap(),
        nodes,
        "{info} vs {receipt}"
    );
    assert_eq!(info["element_count"].as_u64().unwrap(), elements, "{info}");
    assert!(
        info["physical_groups"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g == "solid"),
        "{info}"
    );
}

#[test]
fn cad_build_then_validate_round_trips_and_units_are_never_guessed() {
    let dir = temp_dir("cad");
    let stl = dir.join("wing.stl");
    let report = assert_ok(
        &run(&dir, &["cad", "build", "wing", stl.to_str().unwrap()]),
        "cad build wing",
    );
    assert_eq!(report["valid_for_solver"], true, "{report}");
    assert!(report["triangle_count"].as_u64().unwrap() > 0, "{report}");
    assert!(stl.exists(), "STL written");

    // Facet normals are real directions, not the old zero placeholder
    // (cycle-10 bug #4) — checked on the file the binary actually
    // wrote. `cad build` writes binary STL: 80-byte header, u32 count,
    // then 12 f32 (normal + 3 vertices) and a u16 attribute per facet.
    let bytes = std::fs::read(&stl).unwrap();
    assert!(
        bytes.len() > 84,
        "binary STL too short: {} bytes",
        bytes.len()
    );
    let count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
    assert_eq!(
        count as u64,
        report["triangle_count"].as_u64().unwrap(),
        "STL facet count vs report"
    );
    assert_eq!(bytes.len(), 84 + count * 50, "binary STL size");
    for i in 0..count {
        let base = 84 + i * 50;
        let n: Vec<f32> = (0..3)
            .map(|k| f32::from_le_bytes(bytes[base + k * 4..base + k * 4 + 4].try_into().unwrap()))
            .collect();
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!(
            (len - 1.0).abs() < 1e-4,
            "facet {i} normal {n:?} is not a unit direction"
        );
    }

    let validated = assert_ok(
        &run(
            &dir,
            &["cad", "validate", stl.to_str().unwrap(), "--units", "m"],
        ),
        "cad validate the built wing",
    );
    assert_eq!(validated["valid_for_solver"], true, "{validated}");

    // Units are required, never guessed: omitting --units is a usage
    // error naming the flag; a nonsense unit names the accepted ones.
    let out = run(&dir, &["cad", "validate", stl.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
    assert!(stderr(&out).contains("--units"), "stderr: {}", stderr(&out));

    let err = assert_fails(
        &run(
            &dir,
            &[
                "cad",
                "validate",
                stl.to_str().unwrap(),
                "--units",
                "furlongs",
            ],
        ),
        "cad validate with nonsense units",
    );
    assert!(err.contains("units"), "stderr: {err}");

    // Missing mesh file names the path; unknown body kind names the kinds.
    let missing = dir.join("ghost.stl");
    let err = assert_fails(
        &run(
            &dir,
            &["cad", "validate", missing.to_str().unwrap(), "--units", "m"],
        ),
        "cad validate a missing file",
    );
    assert!(err.contains("ghost.stl"), "stderr: {err}");

    let err = assert_fails(
        &run(
            &dir,
            &[
                "cad",
                "build",
                "banana",
                dir.join("x.stl").to_str().unwrap(),
            ],
        ),
        "cad build an unknown kind",
    );
    assert!(
        err.contains("banana") && err.contains("wing"),
        "stderr: {err}"
    );
}

#[test]
fn cad_mates_reports_interference_and_refuses_bad_numbers() {
    let dir = temp_dir("cad-mates");
    let out = assert_ok(&run(&dir, &["cad", "mates", "--gap", "0.01"]), "cad mates");
    assert_eq!(
        out["interference_pairs"].as_array().unwrap().len(),
        0,
        "{out}"
    );
    assert!(
        out["sheet_metal_flat_length_m"].as_f64().unwrap() > 0.2,
        "{out}"
    );

    // A negative gap stacks rib into spar: interference is reported,
    // not hidden.
    let out = assert_ok(
        &run(&dir, &["cad", "mates", "--gap", "-0.05"]),
        "cad mates overlap",
    );
    assert_eq!(
        out["interference_pairs"].as_array().unwrap().len(),
        1,
        "{out}"
    );

    // NaN used to poison the mate silently (every overlap comparison
    // false, clean report). It is now refused naming the field.
    let err = assert_fails(
        &run(&dir, &["cad", "mates", "--gap", "nan"]),
        "cad mates NaN gap",
    );
    assert!(
        err.contains("offset_m") && err.contains("not finite"),
        "stderr: {err}"
    );

    // The bend angle the user typed is the angle checked: 400 deg is
    // refused naming the field, not clamped to 179.
    let err = assert_fails(
        &run(&dir, &["cad", "mates", "--bend-angle", "400"]),
        "cad mates 400 deg bend",
    );
    assert!(err.contains("bend_angle_deg"), "stderr: {err}");
}

#[test]
fn aircraft_list_and_build_a_one_wing_assembly() {
    let dir = temp_dir("aircraft");
    let assembly = write(
        &dir,
        "assembly.json",
        r#"{"name":"cli-it-trainer","components":[
             {"kind":"wing","material":"Al 7075-T6","name":"main_wing",
              "params":{"kind":"wing","span_m":4.0,"root_chord_m":1.0,
                        "tip_chord_m":0.8,"thickness_ratio":0.12,
                        "span_stations":5,"chord_points":12}}]}"#,
    );
    let assembly_arg = assembly.to_str().unwrap();

    let listed = assert_ok(
        &run(&dir, &["aircraft", "list", assembly_arg]),
        "aircraft list",
    );
    let components = listed.as_array().expect("list is a JSON array");
    assert_eq!(components.len(), 1, "{listed}");
    assert_eq!(components[0]["name"], "main_wing", "{listed}");
    assert_eq!(components[0]["kind"], "wing", "{listed}");

    let out_dir = dir.join("built");
    let materials = repo_path(&["materials"]);
    let report = assert_ok(
        &run(
            &dir,
            &[
                "aircraft",
                "build",
                assembly_arg,
                out_dir.to_str().unwrap(),
                "--materials-dir",
                materials.to_str().unwrap(),
            ],
        ),
        "aircraft build",
    );
    assert!(report["total_mass_kg"].as_f64().unwrap() > 0.0, "{report}");
    assert_eq!(report["mass_basis"], "solid-volume", "{report}");
    let stls: Vec<_> = std::fs::read_dir(&out_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "stl"))
        .collect();
    assert!(!stls.is_empty(), "component STLs written to {out_dir:?}");

    // Missing input and malformed JSON both fail naming the file.
    let missing = dir.join("ghost_assembly.json");
    let err = assert_fails(
        &run(&dir, &["aircraft", "list", missing.to_str().unwrap()]),
        "aircraft list a missing file",
    );
    assert!(err.contains("ghost_assembly.json"), "stderr: {err}");

    let bad = write(&dir, "bad.json", "{not json");
    assert_fails(
        &run(&dir, &["aircraft", "list", bad.to_str().unwrap()]),
        "aircraft list malformed JSON",
    );
}

#[test]
fn scene_validate_and_run_panel_case_deterministically() {
    let dir = temp_dir("scene-run");
    let scene = write(&dir, "scene.json", PANEL_SCENE);
    let scene_arg = scene.to_str().unwrap();

    let validated = assert_ok(
        &run(&dir, &["scene", "validate", scene_arg]),
        "scene validate",
    );
    assert_eq!(validated["valid"], true, "{validated}");
    assert_eq!(validated["case_name"], "cli_it_panel", "{validated}");

    // Two runs of the same scene: same hash, same Cl, and the Cl is the
    // NACA 0012 alpha=4 value (thin-airfoil 2*pi*4deg = 0.44; the panel
    // solve lands near it, never at a placeholder).
    let mut cls = Vec::new();
    let mut hashes = Vec::new();
    for _ in 0..2 {
        let out = assert_ok(&run(&dir, &["run", scene_arg]), "run panel scene");
        let cl = out["receipt"]["headline_coefficients"]["cl"]
            .as_f64()
            .unwrap_or_else(|| panic!("headline cl in {out}"));
        assert!((0.38..0.50).contains(&cl), "Cl {cl} for NACA 0012 at 4 deg");
        assert_eq!(out["receipt"]["status"], "completed", "{out}");
        cls.push(cl);
        hashes.push(out["receipt"]["scene_hash"].as_str().unwrap().to_string());
    }
    assert_eq!(cls[0], cls[1], "same scene, same Cl");
    assert_eq!(hashes[0], hashes[1], "same scene, same hash");
}

#[test]
fn scene_errors_name_the_blocker_and_keep_stdout_parseable() {
    let dir = temp_dir("scene-errors");

    // Panel scene with no airfoil: stdout still carries the JSON report
    // (valid=false, blocker named), stderr carries the failure, exit 1.
    let no_foil = write(
        &dir,
        "no_foil.json",
        r#"{"schema_version":"0.1.0","case_name":"no_foil",
            "solver":{"kind":"panel2d"},
            "operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}}"#,
    );
    let out = run(&dir, &["scene", "validate", no_foil.to_str().unwrap()]);
    let err = assert_fails(&out, "scene validate with no airfoil");
    let report = stdout_json(&out);
    assert_eq!(report["valid"], false, "{report}");
    assert!(err.contains("missing_airfoil"), "stderr: {err}");

    // Unknown future schema version is refused, naming the version.
    let future = write(
        &dir,
        "future.json",
        r#"{"schema_version":"9.9.9","case_name":"future",
            "operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000000.0}}"#,
    );
    let err = assert_fails(
        &run(&dir, &["scene", "validate", future.to_str().unwrap()]),
        "scene validate a future schema",
    );
    assert!(err.contains("9.9.9"), "stderr: {err}");

    // Malformed JSON and a missing file both fail; the missing-file
    // error names the path (it used to be a bare OS error).
    let bad = write(&dir, "bad.json", "{not json");
    assert_fails(
        &run(&dir, &["scene", "validate", bad.to_str().unwrap()]),
        "scene validate malformed JSON",
    );
    let missing = dir.join("ghost_scene.json");
    let err = assert_fails(
        &run(&dir, &["scene", "validate", missing.to_str().unwrap()]),
        "scene validate a missing file",
    );
    assert!(err.contains("ghost_scene.json"), "stderr: {err}");
    let err = assert_fails(
        &run(&dir, &["run", missing.to_str().unwrap()]),
        "run a missing scene",
    );
    assert!(err.contains("ghost_scene.json"), "stderr: {err}");
}

#[test]
fn selection_list_reports_resolved_and_dangling_selections() {
    let dir = temp_dir("selection");
    let scene = write(
        &dir,
        "scene.json",
        r#"{"schema_version":"0.1.0","case_name":"cli_it_sel",
            "operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},
            "solver":{"kind":"vlm"},
            "aircraft":{"name":"trainer","components":[
              {"name":"main_wing","kind":"wing",
               "params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,
                         "tip_chord_m":1.0,"thickness_ratio":0.12,
                         "span_stations":9,"chord_points":24}}]},
            "named_selections":[
              {"name":"wing_sel","target":{"kind":"aircraft_component","component":"main_wing"}},
              {"name":"ghost_sel","target":{"kind":"aircraft_component","component":"ghost_wing"}}]}"#,
    );
    // Read-only: a dangling reference is listed, exit stays 0.
    let out = assert_ok(
        &run(&dir, &["selection", "list", scene.to_str().unwrap()]),
        "selection list",
    );
    let selections = out["selections"].as_array().unwrap();
    assert_eq!(selections.len(), 2, "{out}");
    assert_eq!(selections[0]["resolved"], true, "{out}");
    assert_eq!(selections[1]["resolved"], false, "{out}");
    assert!(
        selections[1]["reason"]
            .as_str()
            .unwrap()
            .contains("ghost_wing"),
        "{out}"
    );
}

#[test]
fn script_check_and_run_exit_codes_tell_the_truth() {
    let dir = temp_dir("script");
    let good = write(
        &dir,
        "good.rn",
        "pub fn main() { log::info(\"captured\"); 7 }\n",
    );
    let good_arg = good.to_str().unwrap();

    let checked = assert_ok(
        &run(&dir, &["script", "check", good_arg]),
        "script check good",
    );
    assert_eq!(checked["valid"], true, "{checked}");

    let ran = assert_ok(&run(&dir, &["run", good_arg]), "run good script");
    assert_eq!(ran["return_value"], 7, "{ran}");

    // A script reaching for the filesystem is refused at admission:
    // check prints the JSON report (valid=false) and exits non-zero;
    // run refuses too.
    let bad = write(
        &dir,
        "bad.rn",
        "pub fn main() { std::fs::read_to_string(\"/etc/passwd\") }\n",
    );
    let bad_arg = bad.to_str().unwrap();
    let out = run(&dir, &["script", "check", bad_arg]);
    assert_fails(&out, "script check a forbidden script");
    let report = stdout_json(&out);
    assert_eq!(report["valid"], false, "{report}");
    assert_fails(&run(&dir, &["run", bad_arg]), "run a forbidden script");

    // Missing script names the path.
    let missing = dir.join("ghost.rn");
    let err = assert_fails(
        &run(&dir, &["script", "check", missing.to_str().unwrap()]),
        "script check a missing file",
    );
    assert!(err.contains("ghost.rn"), "stderr: {err}");
}

#[test]
fn negative_numbers_reach_the_solver_not_the_argument_parser() {
    // Without allow_negative_numbers clap rejected every one of these
    // as "unexpected argument '-2'": a negative incidence, a negative
    // polar start (the documented default is -4), and a negative mate
    // gap are all meaningful inputs.
    let dir = temp_dir("negative");
    let vlm = assert_ok(&run(&dir, &["vlm", "--alpha", "-2"]), "vlm --alpha -2");
    let cl = vlm["cl"].as_f64().unwrap_or_else(|| panic!("cl in {vlm}"));
    assert!(cl < 0.0, "negative alpha must give negative lift, got {cl}");

    let polar = assert_ok(
        &run(
            &dir,
            &[
                "polar",
                "--airfoil",
                "0012",
                "--alpha-start",
                "-2",
                "--alpha-end",
                "-2",
                "--alpha-step",
                "1",
            ],
        ),
        "polar at alpha -2",
    );
    assert_eq!(polar["points"].as_array().unwrap().len(), 1, "{polar}");
}

fn run_env(cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_blackbird"));
    cmd.args(args).current_dir(cwd).env_remove("RUST_LOG");
    for (key, value) in env {
        cmd.env(key, value);
    }
    cmd.output().expect("spawn blackbird binary")
}

#[test]
fn cad_sketch_and_feature_tree_solve_and_refuse_bad_numbers() {
    let dir = temp_dir("cad-sketch-tree");

    let sketch = assert_ok(
        &run(&dir, &["cad", "sketch", "--leg-a", "3", "--leg-b", "4"]),
        "cad sketch 3-4",
    );
    let points = sketch["points"].as_array().unwrap();
    assert_eq!(points.len(), 3, "{sketch}");
    // The fixed origin stays put; the legs land on the axes.
    assert_eq!(points[0]["x"], 0.0, "{sketch}");
    assert!((points[1]["x"].as_f64().unwrap() - 3.0).abs() < 1e-6, "{sketch}");
    assert!((points[2]["y"].as_f64().unwrap() - 4.0).abs() < 1e-6, "{sketch}");
    let err = assert_fails(
        &run(&dir, &["cad", "sketch", "--leg-a", "-1"]),
        "cad sketch negative leg",
    );
    assert!(err.contains("--leg-a"), "stderr: {err}");

    let stl = dir.join("tree.stl");
    let tree = assert_ok(
        &run(
            &dir,
            &[
                "cad",
                "feature-tree",
                "--pattern-count",
                "3",
                "--pitch",
                "0.25",
                "--stl-out",
                stl.to_str().unwrap(),
            ],
        ),
        "cad feature-tree",
    );
    assert_eq!(tree["active_feature_count"], 2, "{tree}");
    assert!(tree["triangle_count"].as_u64().unwrap() > 0, "{tree}");
    assert!(stl.exists(), "feature-tree STL written");
    let err = assert_fails(
        &run(&dir, &["cad", "feature-tree", "--pattern-count", "0"]),
        "cad feature-tree zero pattern",
    );
    assert!(err.contains("--pattern-count"), "stderr: {err}");
    let err = assert_fails(
        &run(&dir, &["cad", "feature-tree", "--pitch", "-0.25"]),
        "cad feature-tree negative pitch",
    );
    assert!(err.contains("--pitch"), "stderr: {err}");
}

#[test]
fn cad_import_step_and_edit_name_their_converters_and_refusals() {
    let dir = temp_dir("cad-step");
    let fixture = repo_path(&[
        "crates",
        "blackbird-cad",
        "tests",
        "fixtures",
        "unit_box.step",
    ]);
    let fixture_arg = fixture.to_str().unwrap().to_string();
    let out_stl = dir.join("unit_box.stl");

    // Gmsh path: a real import where gmsh is installed, the named
    // install instruction where it is not. Either way stdout/stderr
    // must tell the truth.
    let out = run(
        &dir,
        &[
            "cad",
            "import-step",
            &fixture_arg,
            "--units",
            "m",
            "--tool",
            "gmsh",
            "--out-stl",
            out_stl.to_str().unwrap(),
        ],
    );
    if out.status.success() {
        let report = stdout_json(&out);
        assert_eq!(report["valid_for_solver"], true, "{report}");
        let volume = report["volume_m3"].as_f64().unwrap();
        assert!((volume - 1.0).abs() < 0.01, "unit box volume {volume}");
        assert!(out_stl.exists());
    } else {
        let err = stderr(&out);
        assert!(err.contains("gmsh") && err.contains("install"), "stderr: {err}");
    }

    // Unknown converter, missing file, junk header, missing --units:
    // each refusal names what to fix.
    let err = assert_fails(
        &run(
            &dir,
            &["cad", "import-step", &fixture_arg, "--units", "m", "--tool", "occ"],
        ),
        "import-step unknown tool",
    );
    assert!(err.contains("occ") && err.contains("freecad or gmsh"), "stderr: {err}");
    let missing = dir.join("ghost.step");
    let err = assert_fails(
        &run(
            &dir,
            &["cad", "import-step", missing.to_str().unwrap(), "--units", "m"],
        ),
        "import-step missing file",
    );
    assert!(err.contains("ghost.step"), "stderr: {err}");
    let junk = write(&dir, "junk.step", "hello");
    let err = assert_fails(
        &run(
            &dir,
            &["cad", "import-step", junk.to_str().unwrap(), "--units", "m"],
        ),
        "import-step junk header",
    );
    assert!(err.contains("ISO-10303-21"), "stderr: {err}");
    assert_fails(
        &run(&dir, &["cad", "import-step", &fixture_arg]),
        "import-step without --units (never guessed)",
    );

    // Converter missing: empty PATH, so freecadcmd cannot spawn; the
    // error names the tool and the install fix for both import and
    // edit. (The binary itself is invoked by absolute path.)
    let empty_path = dir.join("empty-path");
    std::fs::create_dir_all(&empty_path).unwrap();
    let empty_path = empty_path.to_str().unwrap().to_string();
    let err = assert_fails(
        &run_env(
            &dir,
            &[
                "cad", "import-step", &fixture_arg, "--units", "m", "--tool", "freecad",
                "--out-stl", out_stl.to_str().unwrap(),
            ],
            &[("PATH", &empty_path)],
        ),
        "import-step without freecadcmd",
    );
    assert!(
        err.contains("freecadcmd") && err.contains("install FreeCAD"),
        "stderr: {err}"
    );
    let edited = dir.join("edited.step");
    let err = assert_fails(
        &run_env(
            &dir,
            &[
                "cad",
                "edit",
                &fixture_arg,
                edited.to_str().unwrap(),
                "--op",
                "fillet",
                "--value",
                "0.005",
            ],
            &[("PATH", &empty_path)],
        ),
        "cad edit without freecadcmd",
    );
    assert!(
        err.contains("freecadcmd") && err.contains("install FreeCAD"),
        "stderr: {err}"
    );
    let err = assert_fails(
        &run(
            &dir,
            &["cad", "edit", &fixture_arg, edited.to_str().unwrap(), "--op", "weld"],
        ),
        "cad edit unknown op",
    );
    assert!(err.contains("weld"), "stderr: {err}");
    let err = assert_fails(
        &run(
            &dir,
            &["cad", "edit", &fixture_arg, edited.to_str().unwrap(), "--op", "union"],
        ),
        "cad edit union without --tool-step",
    );
    assert!(err.contains("--tool-step"), "stderr: {err}");
}

#[test]
fn materials_and_reference_list_what_the_repo_ships() {
    let dir = temp_dir("materials");
    let materials = repo_path(&["materials"]);
    let materials_arg = materials.to_str().unwrap().to_string();

    let list = assert_ok(
        &run(&dir, &["materials", "list", "--dir", &materials_arg]),
        "materials list",
    );
    let records = list.as_array().unwrap();
    assert!(!records.is_empty(), "{list}");
    assert!(
        records.iter().any(|r| r["name"].as_str() == Some("Al 7075-T6")),
        "{list}"
    );

    let shown = assert_ok(
        &run(&dir, &["materials", "show", "al_7075_t6", "--dir", &materials_arg]),
        "materials show",
    );
    assert_eq!(shown["name"], "Al 7075-T6", "{shown}");

    let curve = assert_ok(
        &run(
            &dir,
            &["materials", "curve", "al_7075_t6", "--samples", "10", "--dir", &materials_arg],
        ),
        "materials curve",
    );
    // --samples is the drawn-curve resolution; the fitter adds its
    // anchor points (yield/ultimate/fracture), so the count is at
    // least the request and strain increases monotonically.
    let points = curve["points"].as_array().unwrap();
    assert!(points.len() >= 10, "{curve}");
    assert!(
        points.windows(2).all(|w| {
            w[0]["strain_percent"].as_f64().unwrap() < w[1]["strain_percent"].as_f64().unwrap()
        }),
        "{curve}"
    );
    assert!(curve["e_pa"].as_f64().unwrap() > 0.0, "{curve}");

    let err = assert_fails(
        &run(&dir, &["materials", "show", "unobtainium", "--dir", &materials_arg]),
        "materials show unknown",
    );
    assert!(err.contains("unobtainium"), "stderr: {err}");

    // Reference manifest is read relative to the working directory.
    let repo = repo_path(&[]);
    let manifest = assert_ok(&run(&repo, &["reference", "list"]), "reference list");
    assert!(
        manifest.to_string().contains("entries") || manifest.is_array(),
        "{manifest}"
    );
    let err = assert_fails(&run(&dir, &["reference", "list"]), "reference list, no manifest");
    assert!(err.contains("manifest.json"), "stderr: {err}");
}

#[test]
fn prefs_round_trip_under_a_temp_home_and_project_save_load() {
    let dir = temp_dir("prefs-project");
    let home = dir.to_str().unwrap().to_string();

    let shown = assert_ok(&run_env(&dir, &["prefs", "show"], &[("HOME", &home)]), "prefs show");
    assert!(
        shown["path"].as_str().unwrap().contains("preferences.json"),
        "{shown}"
    );
    let set = assert_ok(
        &run_env(&dir, &["prefs", "set", "units", "imperial"], &[("HOME", &home)]),
        "prefs set units",
    );
    assert_eq!(set["units"], "imperial", "{set}");
    let shown = assert_ok(&run_env(&dir, &["prefs", "show"], &[("HOME", &home)]), "prefs re-show");
    assert_eq!(shown["preferences"]["units"], "imperial", "{shown}");
    let err = assert_fails(
        &run_env(&dir, &["prefs", "set", "bogus_key", "x"], &[("HOME", &home)]),
        "prefs set unknown key",
    );
    assert!(err.contains("bogus_key"), "stderr: {err}");

    let scene = write(&dir, "scene.json", PANEL_SCENE);
    let project = dir.join("demo.blackbird.json");
    assert_ok(
        &run(
            &dir,
            &[
                "project",
                "save",
                project.to_str().unwrap(),
                "--scene",
                scene.to_str().unwrap(),
            ],
        ),
        "project save",
    );
    assert!(project.exists());
    let loaded = assert_ok(
        &run(&dir, &["project", "load", project.to_str().unwrap()]),
        "project load",
    );
    assert!(loaded.to_string().contains("cli_it_panel"), "{loaded}");
    let missing = dir.join("ghost.blackbird.json");
    let err = assert_fails(
        &run(&dir, &["project", "load", missing.to_str().unwrap()]),
        "project load missing",
    );
    assert!(err.contains("ghost.blackbird.json"), "stderr: {err}");
}

#[test]
fn selection_add_and_remove_write_the_scene_back() {
    let dir = temp_dir("selection-add-remove");
    let scene = write(
        &dir,
        "scene.json",
        r#"{"schema_version":"0.1.0","case_name":"cli_it_sel2",
            "operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},
            "solver":{"kind":"vlm"},
            "aircraft":{"name":"trainer","components":[
              {"name":"main_wing","kind":"wing",
               "params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,
                         "tip_chord_m":1.0,"thickness_ratio":0.12,
                         "span_stations":9,"chord_points":24}}]}}"#,
    );
    let scene_arg = scene.to_str().unwrap().to_string();

    let added = assert_ok(
        &run(
            &dir,
            &[
                "selection", "add", &scene_arg, "--name", "wing_sel",
                "--target-component", "main_wing",
            ],
        ),
        "selection add",
    );
    assert_eq!(added["selections"].as_array().unwrap().len(), 1, "{added}");
    // Written back in place: a fresh list sees it too.
    let listed = assert_ok(&run(&dir, &["selection", "list", &scene_arg]), "selection list");
    assert_eq!(listed["selections"][0]["name"], "wing_sel", "{listed}");

    // Duplicate name is refused by name.
    let err = assert_fails(
        &run(
            &dir,
            &[
                "selection", "add", &scene_arg, "--name", "wing_sel",
                "--target-component", "main_wing",
            ],
        ),
        "selection add duplicate",
    );
    assert!(err.contains("wing_sel"), "stderr: {err}");

    let removed = assert_ok(
        &run(&dir, &["selection", "remove", &scene_arg, "--name", "wing_sel"]),
        "selection remove",
    );
    assert_eq!(removed["selections"].as_array().unwrap().len(), 0, "{removed}");
    let err = assert_fails(
        &run(&dir, &["selection", "remove", &scene_arg, "--name", "wing_sel"]),
        "selection remove missing",
    );
    assert!(err.contains("wing_sel"), "stderr: {err}");
}

// ---------------------------------------------------------------------------
// Refresh cycle 5: the remaining CLI surfaces (vehicle, scenario, struct,
// cfd, multiphysics, opt, cluster, live, lbm-*, demo/verify, weather,
// gpu-info/tier, vlm --avl, aircraft test, script fmt, propwash, unsteady).
// Same pattern as above: real binary, temp dirs, whole-stdout JSON parse on
// success, named stderr on refusal, tiny cases only. Surfaces with no size
// knob and a long runtime (demo/report/full verify, lbm-cases/job4/5/7/8)
// were not run here in cycle 5; cycle 6 gave them size knobs and pins the
// bounded forms at the end of this file.
// ---------------------------------------------------------------------------

#[test]
fn cfd_solvers_label_demo_geometry_and_refuse_bad_numbers() {
    let dir = temp_dir("cfd");

    // Viscous VLM: a negative incidence is a legal signed input and must
    // reach the solver (negative lift), while a negative span or
    // thickness ratio reaches the named validation, not the parser.
    let visc = assert_ok(
        &run(&dir, &["cfd", "vlm-viscous", "--alpha", "-2"]),
        "cfd vlm-viscous alpha -2",
    );
    assert!(visc["cl_compressible"].as_f64().unwrap() < 0.0, "{visc}");
    assert!(visc["cd_total"].as_f64().unwrap() > 0.0, "{visc}");
    let err = assert_fails(
        &run(&dir, &["cfd", "vlm-viscous", "--span", "-8"]),
        "cfd vlm-viscous negative span",
    );
    assert!(err.contains("span_m"), "stderr: {err}");
    let err = assert_fails(
        &run(&dir, &["cfd", "vlm-viscous", "--tc", "-0.12"]),
        "cfd vlm-viscous negative tc",
    );
    assert!(err.contains("thickness_ratio"), "stderr: {err}");

    // RANS without --msh solves the built-in channel and says so in the
    // output; its coefficient must never read as a user-mesh result.
    let rans = assert_ok(
        &run(&dir, &["cfd", "rans-unstructured", "--iters", "3", "--re", "1000"]),
        "cfd rans-unstructured demo channel",
    );
    assert_eq!(rans["cell_count"], 128, "{rans}");
    assert!(
        rans["geometry_source"].as_str().unwrap().contains("built-in demo channel"),
        "{rans}"
    );
    assert!(rans["cd"].as_f64().unwrap().is_finite(), "{rans}");
    let err = assert_fails(
        &run(&dir, &["cfd", "rans-unstructured", "--re", "-5"]),
        "cfd rans negative Re",
    );
    assert!(err.contains("reynolds"), "stderr: {err}");
    assert_fails(
        &run(&dir, &["cfd", "rans-unstructured", "--iters", "0"]),
        "cfd rans zero iterations",
    );
    let err = assert_fails(
        &run(&dir, &["cfd", "rans-unstructured", "--msh", "ghost.msh"]),
        "cfd rans missing msh",
    );
    assert!(err.contains("ghost.msh"), "stderr: {err}");

    // External LBM without --stl solves the demo cube, labelled; zero
    // steps used to report cd/cl/cs of exactly 0 as a success.
    let lbm = assert_ok(
        &run(&dir, &["cfd", "lbm-external", "--res", "8", "--steps", "3"]),
        "cfd lbm-external demo cube",
    );
    assert_eq!(lbm["steps"], 3, "{lbm}");
    assert!(
        lbm["geometry_source"].as_str().unwrap().contains("built-in demo cube"),
        "{lbm}"
    );
    assert!(lbm["cd"].as_f64().unwrap().is_finite(), "{lbm}");
    // Refresh cycle 8 parity: CLI carries the same reynolds_band
    // block as MCP cfd.lbm_external (shared ReynoldsBand in
    // blackbird-gpu). Default --re 1000 at --res 8 is honestly
    // outside_band (omega past the 1.95 fragile rate), with the
    // full field set and remedy; extreme low --re names the
    // floored effective re; a mid-band --re is within_band with
    // null effective_re/remedy. Stdout is clean JSON (assert_ok
    // parses it whole).
    let band = &lbm["reynolds_band"];
    assert_eq!(band["status"], "outside_band", "{lbm}");
    assert_eq!(band["re"].as_f64(), Some(1000.0), "{lbm}");
    assert_eq!(band["omega_band"], serde_json::json!([0.1, 1.95]), "{lbm}");
    assert!(band["omega_0"].as_f64().unwrap() > 1.95, "{lbm}");
    assert!(band["effective_re"].is_null(), "{lbm}");
    assert!(
        band["reasons"][0].as_str().unwrap().contains("LES-dominated"),
        "{lbm}"
    );
    assert!(
        band["remedy"].as_str().unwrap().contains("outside_band"),
        "{lbm}"
    );
    assert!(lbm["s4_gate_note"].as_str().unwrap().contains("NOT met"), "{lbm}");
    let low = assert_ok(
        &run(&dir, &["cfd", "lbm-external", "--res", "8", "--steps", "2", "--re", "1e-300"]),
        "cfd lbm-external floored Re",
    );
    assert_eq!(low["reynolds_band"]["status"], "outside_band", "{low}");
    assert!(
        low["reynolds_band"]["effective_re"].as_f64().unwrap() > 0.01,
        "floored effective re named: {low}"
    );
    assert!(
        low["reynolds_band"]["reasons"][0]
            .as_str()
            .unwrap()
            .contains("kernel floor"),
        "{low}"
    );
    let within = assert_ok(
        &run(&dir, &["cfd", "lbm-external", "--res", "8", "--steps", "2", "--re", "10"]),
        "cfd lbm-external within-band Re",
    );
    assert_eq!(within["reynolds_band"]["status"], "within_band", "{within}");
    assert!(within["reynolds_band"]["effective_re"].is_null(), "{within}");
    assert!(within["reynolds_band"]["remedy"].is_null(), "{within}");
    assert_eq!(
        within["reynolds_band"]["reasons"].as_array().unwrap().len(),
        0,
        "{within}"
    );
    let err = assert_fails(
        &run(&dir, &["cfd", "lbm-external", "--res", "8", "--steps", "0"]),
        "cfd lbm-external zero steps",
    );
    assert!(err.contains("--steps"), "stderr: {err}");
    assert_fails(
        &run(&dir, &["cfd", "lbm-external", "--res", "0", "--steps", "3"]),
        "cfd lbm-external zero res",
    );
    let err = assert_fails(
        &run(&dir, &["cfd", "lbm-external", "--res", "8", "--steps", "3", "--re", "-100"]),
        "cfd lbm-external negative Re",
    );
    assert!(err.contains("reynolds"), "stderr: {err}");
    // Units are never guessed: --stl without --units is refused naming
    // the flag (it used to default to metres); with units, the missing
    // file is named.
    let err = assert_fails(
        &run(&dir, &["cfd", "lbm-external", "--stl", "ghost.stl"]),
        "cfd lbm-external stl without units",
    );
    assert!(err.contains("--units"), "stderr: {err}");
    let err = assert_fails(
        &run(&dir, &["cfd", "lbm-external", "--stl", "ghost.stl", "--units", "m"]),
        "cfd lbm-external missing stl",
    );
    assert!(err.contains("ghost.stl"), "stderr: {err}");
}

#[test]
fn multiphysics_opt_and_cluster_run_labelled_and_refuse_bad_numbers() {
    let dir = temp_dir("multiphysics-opt-cluster");

    let cht = assert_ok(&run(&dir, &["multiphysics", "cht"]), "multiphysics cht");
    let t_iface = cht["t_interface_k"].as_f64().unwrap();
    assert!((300.0..450.0).contains(&t_iface), "interface {t_iface} between fluid and base");
    assert!(cht["case"].as_str().unwrap().contains("built-in"), "{cht}");
    let err = assert_fails(
        &run(&dir, &["multiphysics", "cht", "--t-base", "-5"]),
        "cht negative absolute temperature",
    );
    assert!(err.contains("t_base_k"), "stderr: {err}");

    let ac = assert_ok(&run(&dir, &["multiphysics", "acoustics"]), "multiphysics acoustics");
    let modes = ac["helmholtz_modes_hz"].as_array().unwrap();
    assert!(modes.len() >= 3, "{ac}");
    // First duct mode of a 1 m duct at c=343 m/s is c/(2L) = 171.5 Hz.
    assert!((modes[0].as_f64().unwrap() - 171.5).abs() < 2.0, "{ac}");
    assert!(ac["case"].as_str().unwrap().contains("demo"), "{ac}");
    let err = assert_fails(
        &run(&dir, &["multiphysics", "acoustics", "--duct-length", "-1"]),
        "acoustics negative duct",
    );
    assert!(err.contains("duct length"), "stderr: {err}");

    // Negative current density is a legal sign (field reverses); a
    // negative frequency is not.
    let emag = assert_ok(
        &run(&dir, &["multiphysics", "emag", "--jz", "-1000000"]),
        "multiphysics emag negative jz",
    );
    assert!(emag["skin_depth_m"].as_f64().unwrap() > 0.0, "{emag}");
    assert!(emag["case"].as_str().unwrap().contains("demo"), "{emag}");
    let err = assert_fails(
        &run(&dir, &["multiphysics", "emag", "--freq-hz", "-400"]),
        "emag negative frequency",
    );
    assert!(err.contains("freq_hz"), "stderr: {err}");

    let fsi = assert_ok(
        &run(&dir, &["multiphysics", "fsi", "--velocity", "25", "--steps", "5"]),
        "multiphysics fsi",
    );
    assert_eq!(fsi["speeds_m_s"].as_array().unwrap().len(), 5, "{fsi}");
    assert!(fsi["case"].as_str().unwrap().contains("typical-section"), "{fsi}");
    assert_fails(
        &run(&dir, &["multiphysics", "fsi", "--velocity", "-25"]),
        "fsi negative velocity",
    );
    assert_fails(&run(&dir, &["multiphysics", "fsi", "--steps", "0"]), "fsi zero speeds");

    // Opt is a labelled demo objective; the search shape is reported and
    // zero generations (ranking the unevolved population) is refused.
    let opt = assert_ok(
        &run(&dir, &["opt", "doe-nsga2", "--samples", "8", "--generations", "3"]),
        "opt doe-nsga2",
    );
    assert_eq!(opt["lhs_samples"], 8, "{opt}");
    assert_eq!(opt["nsga2_generations"], 3, "{opt}");
    assert!(opt["objective"].as_str().unwrap().contains("demo objective"), "{opt}");
    assert!(!opt["pareto_front_0"].as_array().unwrap().is_empty(), "{opt}");
    assert_fails(&run(&dir, &["opt", "doe-nsga2", "--samples", "0"]), "opt zero samples");
    let err = assert_fails(
        &run(&dir, &["opt", "doe-nsga2", "--generations", "0"]),
        "opt zero generations",
    );
    assert!(err.contains("--generations"), "stderr: {err}");

    let inv = assert_ok(&run(&dir, &["cluster", "inventory"]), "cluster inventory");
    assert!(inv["adapter_names"].is_array(), "{inv}");
    assert!(inv["hardware_gpu_count"].is_u64(), "{inv}");

    let slabs = assert_ok(
        &run(&dir, &["cluster", "partition", "--nx", "10", "--ny", "4", "--nz", "4", "--ranks", "3"]),
        "cluster partition",
    );
    let slabs = slabs.as_array().unwrap();
    assert_eq!(slabs.len(), 3, "{slabs:?}");
    assert_eq!(slabs[0]["x_start"], 0);
    assert_eq!(slabs[2]["x_end"], 10);
    assert_eq!(slabs.iter().map(|s| s["nx_local"].as_u64().unwrap()).sum::<u64>(), 10);
    // The library caps/maps these silently; the CLI must refuse by flag.
    for (args, flag) in [
        (vec!["cluster", "partition", "--nx", "10", "--ranks", "0"], "--ranks"),
        (vec!["cluster", "partition", "--nx", "0", "--ranks", "2"], "--nx"),
        (vec!["cluster", "partition", "--nx", "2", "--ranks", "5"], "--ranks"),
    ] {
        let err = assert_fails(&run(&dir, &args), "cluster partition bad shape");
        assert!(err.contains(flag), "stderr: {err}");
    }
}

#[test]
fn struct_scenes_run_and_refuse_typos_and_empty_analyses() {
    let dir = temp_dir("struct");
    let repo = repo_path(&[]);
    // Struct commands resolve materials from `materials/` beside the
    // working directory (no --materials-dir flag), so happy paths run
    // from the repo root, exactly as a user in the checkout would.
    let cantilever = repo_path(&["cases", "structures_cantilever", "scene.json"]);
    let cantilever = cantilever.to_str().unwrap().to_string();

    let valid = assert_ok(&run(&repo, &["struct", "validate", &cantilever]), "struct validate");
    assert_eq!(valid["valid"], true, "{valid}");
    let ran = assert_ok(&run(&repo, &["struct", "run", &cantilever]), "struct run");
    let disp = ran["receipt"]["max_displacement_m"].as_f64().unwrap();
    assert!((disp - 0.0004).abs() < 0.00004, "tip displacement {disp}");
    assert_eq!(ran["receipt"]["status"], "completed", "{ran}");

    let modal = assert_ok(
        &run(&repo, &["struct", "modal", &cantilever, "--modes", "2"]),
        "struct modal",
    );
    let freqs = modal["frequencies_hz"].as_array().unwrap();
    assert_eq!(freqs.len(), 2, "{modal}");
    assert!((freqs[0].as_f64().unwrap() - 40.77).abs() < 1.0, "{modal}");
    // Zero modes used to return empty frequencies as a success.
    let err = assert_fails(
        &run(&repo, &["struct", "modal", &cantilever, "--modes", "0"]),
        "struct modal zero modes",
    );
    assert!(err.contains("--modes"), "stderr: {err}");
    let err = assert_fails(
        &run(&repo, &["struct", "buckling", &cantilever, "--modes", "0"]),
        "struct buckling zero modes",
    );
    assert!(err.contains("--modes"), "stderr: {err}");
    // The cantilever carries a transverse tip load, no compression: the
    // buckling refusal names that instead of inventing a load factor.
    let err = assert_fails(
        &run(&repo, &["struct", "buckling", &cantilever, "--modes", "2"]),
        "struct buckling without compression",
    );
    assert!(err.contains("buckling"), "stderr: {err}");

    let thermal = write(
        &dir,
        "thermal.json",
        r#"{"case_name":"cli_thermal","material":"Steel 4340","area_m2":0.001,
            "mesh":{"nodes":[[0,0,0],[0.1,0,0],[0.2,0,0]],
                    "elements":[{"id":0,"kind":"bar2","nodes":[0,1]},
                                {"id":1,"kind":"bar2","nodes":[1,2]}]},
            "fixed_temperatures":[{"node":0,"temperature_k":400.0},
                                  {"node":2,"temperature_k":300.0}]}"#,
    );
    let thermal = assert_ok(
        &run(&repo, &["struct", "thermal", thermal.to_str().unwrap()]),
        "struct thermal",
    );
    let temps = thermal["nodal_temperatures_k"].as_array().unwrap();
    assert!((temps[1].as_f64().unwrap() - 350.0).abs() < 0.01, "{thermal}");

    let fatigue = write(
        &dir,
        "fatigue.json",
        r#"{"case_name":"cli_fatigue","material":"Steel 4340",
            "stress_history_pa":[0,200000000,0,-200000000,0,200000000,0]}"#,
    );
    let fatigue = assert_ok(
        &run(&repo, &["struct", "fatigue", fatigue.to_str().unwrap()]),
        "struct fatigue",
    );
    assert!(!fatigue["cycles"].as_array().unwrap().is_empty(), "{fatigue}");
    assert!(fatigue["miner_damage_per_block"].as_f64().unwrap() >= 0.0, "{fatigue}");

    let fracture = write(
        &dir,
        "fracture.json",
        r#"{"case_name":"cli_fracture","material":"Steel 4340",
            "remote_stress_pa":100000000,"half_crack_m":0.005,"half_width_m":0.05}"#,
    );
    let fracture = assert_ok(
        &run(&repo, &["struct", "fracture", fracture.to_str().unwrap()]),
        "struct fracture",
    );
    // K_I = sigma * sqrt(pi * a) * F(a/W) = 100 MPa * sqrt(pi*5mm) * ~1.004.
    let k_i = fracture["k_i_pa_sqrt_m"].as_f64().unwrap();
    assert!((k_i / 12.61e6 - 1.0).abs() < 0.02, "K_I {k_i}");

    // A typo'd field beside the correct one is refused by name, not
    // dropped (deny_unknown_fields); the error names the file too.
    let typo = write(
        &dir,
        "fracture_typo.json",
        r#"{"case_name":"x","material":"Steel 4340","remote_stress_pa":100000000,
            "half_crack_m":0.005,"half_width_m":0.05,"half_crak_m":0.5}"#,
    );
    let err = assert_fails(
        &run(&repo, &["struct", "fracture", typo.to_str().unwrap()]),
        "struct fracture typo field",
    );
    assert!(err.contains("half_crak_m") && err.contains("fracture_typo.json"), "stderr: {err}");

    // Junk and missing scenes name the file (parse errors used to be a
    // bare serde message with no path).
    let junk = write(&dir, "junk_thermal.json", "not json");
    let err = assert_fails(
        &run(&repo, &["struct", "thermal", junk.to_str().unwrap()]),
        "struct thermal junk",
    );
    assert!(err.contains("junk_thermal.json"), "stderr: {err}");
    let err = assert_fails(&run(&dir, &["struct", "run", "ghost_struct.json"]), "struct missing");
    assert!(err.contains("ghost_struct.json"), "stderr: {err}");

    let opt = assert_ok(
        &run(&dir, &["struct", "optimize", "--nx", "8", "--ny", "4", "--vol-frac", "0.5"]),
        "struct optimize",
    );
    assert!(
        opt["final_compliance_j"].as_f64().unwrap() < opt["initial_compliance_j"].as_f64().unwrap(),
        "{opt}"
    );
    assert_fails(
        &run(&dir, &["struct", "optimize", "--vol-frac", "-0.5"]),
        "struct optimize negative volume fraction",
    );
}

#[test]
fn structures_solver_runs_through_the_shared_scene_path() {
    let dir = temp_dir("structures-parity");
    let repo = repo_path(&[]);
    let scene = repo_path(&["cases", "structures_parity", "scene.json"]);
    let scene_arg = scene.to_str().unwrap();

    // Validate and run agree: the shared preflight accepts the scene and
    // names the nominal aero operating point as unconsumed.
    let validated = assert_ok(
        &run(&repo, &["scene", "validate", scene_arg]),
        "scene validate structures",
    );
    assert_eq!(validated["valid"], true, "{validated}");
    assert_eq!(
        validated["preflight"]["blockers"].as_array().unwrap().len(),
        0,
        "{validated}"
    );
    let warnings = validated["preflight"]["warnings"].as_array().unwrap();
    assert!(
        warnings
            .iter()
            .any(|w| w["code"] == "operating_point_not_consumed"),
        "{validated}"
    );

    // `blackbird run` reaches the structural solve through the shared path.
    let out = assert_ok(&run(&repo, &["run", scene_arg]), "run structures");
    assert_eq!(out["receipt"]["solver"], "structures", "{out}");
    assert_eq!(out["receipt"]["status"], "completed", "{out}");
    // No aero coefficients: zero headline, attached_flow false, and a note.
    let headline = &out["receipt"]["headline_coefficients"];
    assert_eq!(headline["cl"], 0.0, "{out}");
    assert_eq!(headline["cd"], 0.0, "{out}");
    assert_eq!(headline["cm"], 0.0, "{out}");
    assert_eq!(headline["attached_flow"], false, "{out}");
    assert!(
        out["results"]["structures_headline_note"]
            .as_str()
            .unwrap()
            .contains("no aero coefficients"),
        "{out}"
    );
    // The cantilever tip displacement is the same reference number the
    // standalone `struct run` and beam theory give (4.0e-4 m).
    let disp = out["results"]["structures"]["max_displacement_m"]
        .as_f64()
        .unwrap();
    assert!((disp - 0.0004).abs() < 0.00004, "tip displacement {disp}");
    // The structural receipt hashes the embedded StructScene, not the wrapper.
    let inner_hash = out["results"]["structures_receipt"]["scene_hash"]
        .as_str()
        .unwrap();
    let case_hash = out["receipt"]["scene_hash"].as_str().unwrap();
    assert_ne!(inner_hash, case_hash, "{out}");

    // Deterministic: same scene, same hashes.
    let again = assert_ok(&run(&repo, &["run", scene_arg]), "rerun structures");
    assert_eq!(
        out["receipt"]["results_hash"], again["receipt"]["results_hash"],
        "{out} vs {again}"
    );
    assert_eq!(
        out["receipt"]["scene_hash"], again["receipt"]["scene_hash"],
        "{out} vs {again}"
    );

    // The direct path (`--profile core`, no extension host) is the same run:
    // the extension-host path is not a second implementation.
    let plain = assert_ok(
        &run(&repo, &["run", scene_arg, "--profile", "core"]),
        "run structures direct",
    );
    assert_eq!(
        plain["receipt"]["results_hash"], out["receipt"]["results_hash"],
        "{plain} vs {out}"
    );
    assert_eq!(
        plain["receipt"]["scene_hash"], out["receipt"]["scene_hash"],
        "{plain} vs {out}"
    );

    // An invalid structural payload is refused by its own code on both
    // validate and run: a non-object is core's `bad_structures_scene`...
    let non_object = write(
        &dir,
        "non_object.json",
        r#"{"schema_version":"0.1.0","case_name":"cli_it_struct_bad","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1.0},"solver":{"kind":"structures","scene":null}}"#,
    );
    let non_object = non_object.to_str().unwrap();
    let validated = run(&repo, &["scene", "validate", non_object]);
    let err = assert_fails(&validated, "validate non-object structures payload");
    assert!(err.contains("bad_structures_scene"), "stderr: {err}");
    let parsed = stdout_json(&validated);
    assert_eq!(parsed["valid"], false, "{parsed}");
    assert!(
        parsed["preflight"]["blockers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b["code"] == "bad_structures_scene"),
        "{parsed}"
    );
    let err = assert_fails(
        &run(&repo, &["run", non_object]),
        "run non-object structures payload",
    );
    assert!(err.contains("bad_structures_scene"), "stderr: {err}");

    // ...and a parsed scene with an unknown material is the structural
    // preflight's `missing_material`, the same code `struct validate` gives.
    let inner_raw = std::fs::read_to_string(repo_path(&[
        "cases",
        "structures_cantilever",
        "scene.json",
    ]))
    .unwrap();
    let mut inner: Value = serde_json::from_str(&inner_raw).unwrap();
    inner["material"] = serde_json::json!("Unobtainium 9000");
    let wrapper = serde_json::json!({
        "schema_version": "0.1.0",
        "case_name": "cli_it_struct_missing_material",
        "operating_point": {"angle_of_attack_deg": 0.0, "reynolds_number": 1.0},
        "solver": {"kind": "structures", "scene": inner},
    });
    let missing = write(
        &dir,
        "missing_material.json",
        &serde_json::to_string_pretty(&wrapper).unwrap(),
    );
    let missing = missing.to_str().unwrap();
    let validated = run(&repo, &["scene", "validate", missing]);
    let err = assert_fails(&validated, "validate structures missing material");
    assert!(err.contains("missing_material"), "stderr: {err}");
    let parsed = stdout_json(&validated);
    assert_eq!(parsed["valid"], false, "{parsed}");
    assert!(
        parsed["preflight"]["blockers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b["code"] == "missing_material"),
        "{parsed}"
    );
    let err = assert_fails(
        &run(&repo, &["run", missing]),
        "run structures missing material",
    );
    assert!(err.contains("missing_material"), "stderr: {err}");
}

#[test]
fn vehicle_and_scenario_build_real_outputs_and_name_bad_inputs() {
    let dir = temp_dir("vehicle-scenario");
    let materials = repo_path(&["materials"]);
    let materials = materials.to_str().unwrap().to_string();

    let out_dir = dir.join("drone");
    let report = assert_ok(
        &run(
            &dir,
            &["vehicle", "drone", out_dir.to_str().unwrap(), "--materials-dir", &materials],
        ),
        "vehicle drone",
    );
    assert!(report["total_mass_kg"].as_f64().unwrap() > 0.0, "{report}");
    assert!(!report["parts"].as_array().unwrap().is_empty(), "{report}");
    assert!(out_dir.join("model.glb").exists(), "GLB written");
    assert!(out_dir.join("mass_report.json").exists(), "mass report written");
    assert!(
        std::fs::read_dir(&out_dir).unwrap().filter_map(|e| e.ok())
            .any(|e| e.path().extension().is_some_and(|x| x == "stl")),
        "part STLs written"
    );

    // Unknown kind is named even with no materials/ beside the cwd (it
    // used to be masked by the materials load failing first).
    let err = assert_fails(
        &run(&dir, &["vehicle", "banana", dir.join("x").to_str().unwrap()]),
        "vehicle unknown kind",
    );
    assert!(err.contains("banana") && err.contains("drone"), "stderr: {err}");

    // A typo'd params field is refused by name, not dropped.
    let typo = write(
        &dir,
        "drone_typo.json",
        r#"{"body_length_m":0.3,"body_radius_m":0.055,"arm_span_m":0.34,
            "motor_radius_m":0.018,"rotor_radius_m":0.127,"rotor_radus_m":0.5}"#,
    );
    let err = assert_fails(
        &run(
            &dir,
            &[
                "vehicle", "drone", dir.join("y").to_str().unwrap(),
                "--materials-dir", &materials, "--params", typo.to_str().unwrap(),
            ],
        ),
        "vehicle typo params",
    );
    assert!(err.contains("rotor_radus_m"), "stderr: {err}");
    let err = assert_fails(
        &run(
            &dir,
            &[
                "vehicle", "drone", dir.join("z").to_str().unwrap(),
                "--materials-dir", &materials, "--params", "ghost_params.json",
            ],
        ),
        "vehicle missing params",
    );
    assert!(err.contains("ghost_params.json"), "stderr: {err}");

    // Cheapest scenario end to end: quarter-car writes its series and
    // summary, gates pass, stdout is one JSON document.
    let scen_dir = dir.join("quarter");
    let scen = assert_ok(
        &run(&dir, &["scenario", "quarter-car-bump", scen_dir.to_str().unwrap()]),
        "scenario quarter-car-bump",
    );
    assert_eq!(scen["scenario"], "quarter-car-bump", "{scen}");
    assert_eq!(scen["gates_all_ok"], true, "{scen}");
    assert!(scen["rows"].as_u64().unwrap() > 0, "{scen}");
    for file in ["timeseries.csv", "timeseries.json", "summary.txt"] {
        assert!(scen_dir.join(file).exists(), "{file} written");
    }
    let err = assert_fails(
        &run(&dir, &["scenario", "banana", dir.join("s").to_str().unwrap()]),
        "scenario unknown name",
    );
    assert!(err.contains("banana") && err.contains("quarter-car-bump"), "stderr: {err}");
}

#[test]
fn aircraft_test_and_vlm_avl_solve_the_named_geometry() {
    let dir = temp_dir("aircraft-test-avl");
    let trainer = repo_path(&["cases", "aircraft_trainer", "scene.json"]);
    let out = assert_ok(
        &run(&dir, &["aircraft", "test", trainer.to_str().unwrap()]),
        "aircraft test trainer",
    );
    assert_eq!(out["receipt"]["solver"], "vlm", "{out}");
    let cl = out["receipt"]["headline_coefficients"]["cl"].as_f64().unwrap();
    assert!((0.38..0.48).contains(&cl), "trainer Cl {cl} at alpha 5");

    // No embedded assembly: refused, not solved on the default wing.
    let no_ac = write(
        &dir,
        "no_aircraft.json",
        r#"{"schema_version":"0.1.0","case_name":"no_ac",
            "operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},
            "solver":{"kind":"vlm"}}"#,
    );
    let err = assert_fails(
        &run(&dir, &["aircraft", "test", no_ac.to_str().unwrap()]),
        "aircraft test without aircraft",
    );
    assert!(err.contains("no `aircraft` assembly"), "stderr: {err}");
    let err = assert_fails(&run(&dir, &["aircraft", "test", "ghost.json"]), "aircraft test missing");
    assert!(err.contains("ghost.json"), "stderr: {err}");

    let avl = repo_path(&["cases", "avl_rect_wing", "rect_wing.avl"]);
    let avl = avl.to_str().unwrap().to_string();
    let solved = assert_ok(&run(&dir, &["vlm", "--avl", &avl, "--alpha", "5"]), "vlm --avl");
    assert_eq!(solved["solved_surface"], "RectWing", "{solved}");
    let cl = solved["vlm"]["cl"].as_f64().unwrap();
    // AR 6 rectangular wing at 5 deg: lifting-line CL ~ 0.39, VLM near it.
    assert!((0.32..0.44).contains(&cl), "AVL wing Cl {cl}");
    let neg = assert_ok(&run(&dir, &["vlm", "--avl", &avl, "--alpha", "-2"]), "vlm --avl alpha -2");
    assert!(neg["vlm"]["cl"].as_f64().unwrap() < 0.0, "{neg}");
    let err = assert_fails(&run(&dir, &["vlm", "--avl", "ghost.avl"]), "vlm --avl missing");
    assert!(err.contains("ghost.avl"), "stderr: {err}");
    let junk = write(&dir, "junk.avl", "this is not an avl file\n");
    assert_fails(&run(&dir, &["vlm", "--avl", junk.to_str().unwrap()]), "vlm --avl junk");
    // --avl conflicts with the rectangular-wing flags (usage error).
    let out = run(&dir, &["vlm", "--avl", &avl, "--span", "6"]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
}

#[test]
fn script_fmt_formats_or_refuses_without_rewriting_bad_scripts() {
    let dir = temp_dir("script-fmt");
    let script = write(&dir, "fmt.rn", "pub fn main() {    7 }\n");
    let script_arg = script.to_str().unwrap().to_string();

    let err = assert_fails(
        &run(&dir, &["script", "fmt", &script_arg, "--check"]),
        "script fmt --check unformatted",
    );
    assert!(err.contains("fmt.rn") && err.contains("not formatted"), "stderr: {err}");

    let done = assert_ok(&run(&dir, &["script", "fmt", &script_arg]), "script fmt");
    assert_eq!(done["formatted"], true, "{done}");
    assert_eq!(std::fs::read_to_string(&script).unwrap(), "pub fn main() {\n    7\n}\n");
    assert_ok(&run(&dir, &["script", "fmt", &script_arg, "--check"]), "script fmt --check after");

    // An unparseable script is refused and left byte-identical: the
    // formatter used to rewrite it into a different valid script and
    // report success.
    let bad = write(&dir, "bad.rn", "pub fn main( { 7 }\n");
    let err = assert_fails(
        &run(&dir, &["script", "fmt", bad.to_str().unwrap()]),
        "script fmt unparseable",
    );
    assert!(err.contains("bad.rn") && err.contains("does not parse"), "stderr: {err}");
    assert_eq!(std::fs::read_to_string(&bad).unwrap(), "pub fn main( { 7 }\n");

    let err = assert_fails(&run(&dir, &["script", "fmt", "ghost.rn"]), "script fmt missing");
    assert!(err.contains("ghost.rn"), "stderr: {err}");
}

#[test]
fn gpu_info_tier_and_weather_refusals_are_named_and_offline() {
    let dir = temp_dir("gpu-tier-weather");

    // Tier: banner on stderr, one JSON document on stdout, whichever
    // adapter this machine has (llvmpipe software fallback on the VM).
    let out = run(&dir, &["tier"]);
    let tier = assert_ok(&out, "tier");
    assert!(
        ["discrete_gpu", "integrated_gpu", "cpu_fallback", "software_fallback"]
            .contains(&tier["tier"].as_str().unwrap()),
        "{tier}"
    );
    assert!(stderr(&out).contains("Tier:"), "banner on stderr: {}", stderr(&out));
    assert!(!tier["demo_eligible_solvers"].as_array().unwrap().is_empty(), "{tier}");

    let info = assert_ok(&run(&dir, &["gpu-info"]), "gpu-info");
    assert_eq!(info["vram_governor"]["status"], "not_requested", "{info}");
    // Oversize lattice: the governor refusal is reported in the JSON
    // (exit 0 by design — this command demonstrates the refusal).
    let over = assert_ok(
        &run(&dir, &["gpu-info", "--check-dims", "512,512,512"]),
        "gpu-info oversize",
    );
    assert_eq!(over["vram_governor"]["status"], "refused", "{over}");
    assert!(over["vram_governor"]["reason"].as_str().unwrap().contains("budget"), "{over}");
    let small = assert_ok(
        &run(&dir, &["gpu-info", "--check-dims", "16,16,16"]),
        "gpu-info small",
    );
    assert_eq!(small["vram_governor"]["status"], "accepted", "{small}");
    let zero = assert_ok(
        &run(&dir, &["gpu-info", "--check-dims", "0,0,0", "--bytes-per-cell", "0"]),
        "gpu-info zero dims",
    );
    assert_eq!(zero["vram_governor"]["status"], "refused", "{zero}");
    let err = assert_fails(
        &run(&dir, &["gpu-info", "--check-dims", "512,512"]),
        "gpu-info bad dims",
    );
    assert!(err.contains("--check-dims"), "stderr: {err}");

    // Weather: out-of-range coordinates are refused before any network
    // call, with the values named. The live fetch leg is not exercised
    // in tests (network dependence); frozen-file loading is covered by
    // blackbird-data unit tests.
    let err = assert_fails(
        &run(&dir, &["weather", "--lat", "91", "--lon", "0"]),
        "weather bad latitude",
    );
    assert!(err.contains("--lat") && err.contains("91"), "stderr: {err}");
    let err = assert_fails(
        &run(&dir, &["weather", "--lat", "-33.9", "--lon", "-181"]),
        "weather bad longitude (negative values reach validation)",
    );
    assert!(err.contains("--lon") && err.contains("-181"), "stderr: {err}");
    let out = run(&dir, &["weather", "--lon", "0"]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
    assert!(stderr(&out).contains("--lat"), "stderr: {}", stderr(&out));
}

#[test]
fn lbm_bench_and_cheap_proof_reports_tell_the_truth() {
    let dir = temp_dir("lbm-surfaces");

    // Tiny bench: measured MLUPS on whatever adapter exists (llvmpipe
    // here), or a named no-adapter refusal — never a fabricated number.
    let out = run(&dir, &["lbm-bench", "--dim", "16", "--steps", "2"]);
    if out.status.success() {
        let bench = stdout_json(&out);
        assert_eq!(bench["nx"], 16, "{bench}");
        assert_eq!(bench["steps"], 2, "{bench}");
        assert!(bench["mlups"].as_f64().unwrap() > 0.0, "{bench}");
    } else {
        let err = stderr(&out);
        assert!(err.to_lowercase().contains("adapter"), "stderr: {err}");
    }
    let err = assert_fails(
        &run(&dir, &["lbm-bench", "--collision", "banana"]),
        "lbm-bench bad collision",
    );
    assert!(err.contains("banana") && err.contains("srt or trt"), "stderr: {err}");
    // Zero steps used to report mlups 0 as a success.
    let err = assert_fails(
        &run(&dir, &["lbm-bench", "--dim", "16", "--steps", "0"]),
        "lbm-bench zero steps",
    );
    assert!(err.contains("--steps"), "stderr: {err}");
    assert_fails(&run(&dir, &["lbm-bench", "--dim", "0"]), "lbm-bench zero dim");

    // Job 6 is governor arithmetic (no kernel): 512^3 refuses at both
    // storage modes on any budget this project targets.
    let job6 = assert_ok(&run(&dir, &["lbm-job6"]), "lbm-job6");
    assert_eq!(job6["refusals"]["fp16_512cubed"]["refused"], true, "{job6}");
    assert_eq!(job6["refusals"]["fp32_512cubed"]["refused"], true, "{job6}");

    // Job 9 slab exchange matches serial exactly; truth sweep labels
    // which rows were measured here vs recorded earlier, GPU gates not
    // re-run.
    let job9 = assert_ok(&run(&dir, &["lbm-job9"]), "lbm-job9");
    assert_eq!(job9["slab"]["max_abs_diff_vs_serial"], 0.0, "{job9}");
    let truth = assert_ok(&run(&dir, &["truth"]), "truth");
    assert_eq!(truth["rows"].as_array().unwrap().len(), 39, "{truth}");
    assert_eq!(truth["gpu_gates_rerun_here"], false, "{truth}");
    assert!(truth["rows_measured_here"].as_u64().unwrap() > 0, "{truth}");
    // lbm-cases / lbm-job4 / 5 / 7 / 8 full runs are proof suites; the
    // bounded `--quick` forms are pinned in the cycle-6 test below.
}

#[test]
fn live_verify_propwash_and_unsteady_surfaces() {
    let dir = temp_dir("live-verify");

    // Frame count refused by name, before any stepping.
    for frames in ["0", "11"] {
        let err = assert_fails(
            &run(&dir, &["live", "cylinder", "--frames", frames]),
            "live cylinder bad frame count",
        );
        assert!(err.contains("--frames"), "stderr: {err}");
    }
    // One frame: stdout is JSON Lines by design (one row per frame),
    // each row a complete JSON document with tracer particles.
    let out = run(&dir, &["live", "cylinder", "--frames", "1"]);
    assert!(out.status.success(), "live cylinder 1 frame: {}", stderr(&out));
    let text = stdout(&out);
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "one JSON row per frame:\n{text}");
    let frame: Value = serde_json::from_str(lines[0]).expect("frame row is JSON");
    assert!(!frame["particles"].as_array().unwrap().is_empty(), "{frame}");
    assert!(frame["sim_time_s"].as_f64().unwrap() > 0.0, "{frame}");

    // Verify: group list, unknown group named, and one cheap group run
    // end to end with unselected groups labelled skipped (all_green is
    // over selected groups only, and the report says which ran).
    let groups = assert_ok(&run(&dir, &["verify", "--list-groups"]), "verify --list-groups");
    let names: Vec<&str> = groups["groups"].as_array().unwrap()
        .iter().map(|g| g["name"].as_str().unwrap()).collect();
    for name in ["canonical", "airfoil", "scene", "structures", "live", "tier", "rigid"] {
        assert!(names.contains(&name), "verify groups {names:?} missing {name}");
    }
    let err = assert_fails(&run(&dir, &["verify", "--group", "banana"]), "verify bad group");
    assert!(err.contains("banana"), "stderr: {err}");
    let tier_only = assert_ok(&run(&dir, &["verify", "--group", "tier"]), "verify --group tier");
    assert_eq!(tier_only["tier_all_green"], true, "{tier_only}");
    assert_eq!(tier_only["canonical_verification"]["skipped"], true, "{tier_only}");
    // Full verify / demo / report take minutes in a debug build on
    // llvmpipe; their bounded forms (--group / --solvers) are pinned in
    // the cycle-6 test below, the integration gate runs the full forms.

    let prop = assert_ok(&run(&dir, &["propwash"]), "propwash");
    assert!(prop["bemt"]["thrust_n"].as_f64().unwrap() > 0.0, "{prop}");
    let err = assert_fails(
        &run(&dir, &["propwash", "--airspeed", "-25"]),
        "propwash negative airspeed",
    );
    assert!(err.contains("--airspeed"), "stderr: {err}");

    let unsteady = assert_ok(&run(&dir, &["unsteady", "--k", "0.1"]), "unsteady");
    assert!(unsteady["peak_cl"].as_f64().unwrap() > unsteady["min_cl"].as_f64().unwrap(), "{unsteady}");
    assert!(unsteady["gust"]["enable_gust"].as_bool().unwrap(), "{unsteady}");
    let err = assert_fails(&run(&dir, &["unsteady", "--k", "-0.1"]), "unsteady negative k");
    assert!(err.contains("reduced_freq_k"), "stderr: {err}");
}

// ---------------------------------------------------------------------------
// Refresh cycle 6: the surfaces cycle 5 left uncovered for lack of a size
// knob now have one (demo --solvers, report/verify --group, lbm-* --quick,
// scenario --steps, weather --from-file fixture replay), plus the buckling
// and airplane happy paths. Every bounded run must label itself bounded;
// a subset/quick pass must never read as the full gate.
// ---------------------------------------------------------------------------

#[test]
fn demo_report_and_verify_bounded_surfaces_label_their_subset() {
    let dir = temp_dir("demo-report-verify");
    let repo = repo_path(&[]);

    // Bad selections refuse by name before any solver runs.
    for (args, needle) in [
        (vec!["demo", "--solvers", "banana"], "banana"),
        (vec!["demo", "--solvers", ""], "--solvers"),
        (vec!["demo", "--solvers", "vlm,vlm"], "twice"),
        (vec!["verify", "--group", ""], "--group"),
        (vec!["report", "--group", ""], "--group"),
        (vec!["report", "--group", "banana"], "banana"),
    ] {
        let err = assert_fails(&run(&dir, &args), "bounded surface bad selection");
        assert!(err.contains(needle), "{args:?} stderr should name {needle}: {err}");
    }

    // Demo subset: only the named solvers run, labelled subset.
    let demo = assert_ok(
        &run(&dir, &["demo", "--solvers", "panel_2d,vlm"]),
        "demo --solvers panel_2d,vlm",
    );
    assert_eq!(demo["mode"], "subset", "{demo}");
    assert_eq!(demo["selected_solvers"], serde_json::json!(["panel_2d", "vlm"]), "{demo}");
    assert_eq!(demo["all_passed"], true, "{demo}");
    let solvers = demo["solvers"].as_array().unwrap();
    assert_eq!(solvers.len(), 2, "{demo}");
    for s in solvers {
        assert_eq!(s["passed"], true, "{s}");
        assert!(!s["gate"].as_str().unwrap().is_empty(), "gate named: {s}");
    }

    // Verify subset beyond tier: reference_library + gpu_lbm_bench run
    // for real, the rest are labelled skipped (run from the repo root,
    // as the gate does; canonical/rigid legs are slow in debug and stay
    // gate-only).
    let verify = assert_ok(
        &run(&repo, &["verify", "--group", "reference_library,gpu_lbm_bench"]),
        "verify --group reference_library,gpu_lbm_bench",
    );
    assert_eq!(verify["all_green"], true, "{verify}");
    assert_eq!(verify["demo_run"]["skipped"], true, "{verify}");
    assert_eq!(verify["reference_library"]["passed"], true, "{verify}");
    assert!(
        verify["gpu_lbm_bench"]["passed"] == true || verify["gpu_lbm_bench"]["skipped"] == true,
        "{verify}"
    );

    // Report subset: realism + progress still run, unselected demo is
    // skipped (not passed, not failed), verdict labelled subset.
    let report = assert_ok(
        &run(&repo, &["report", "--group", "tier"]),
        "report --group tier",
    );
    assert_eq!(report["mode"], "subset", "{report}");
    assert_eq!(report["selected_groups"], serde_json::json!(["tier"]), "{report}");
    assert_eq!(report["report_all_green"], true, "{report}");
    assert_eq!(report["demo_run"]["skipped"], true, "{report}");
    assert_eq!(report["realism_2d"]["all_passed"], true, "{report}");
    assert_eq!(report["progress_events"]["passed"], true, "{report}");
}

#[test]
fn lbm_quick_proof_reports_are_bounded_and_labelled() {
    let dir = temp_dir("lbm-quick");
    // Each quick report runs the same code paths at bounded sizes. On a
    // machine with no adapter the refusal must name the adapter instead
    // of fabricating numbers (llvmpipe here runs them for real).
    let quick = |args: &[&str]| -> Option<Value> {
        let out = run(&dir, args);
        if out.status.success() {
            let v = stdout_json(&out);
            assert_eq!(v["quick"], true, "{args:?}: {v}");
            assert!(
                v["mode"].as_str().unwrap().contains("not the proof gate"),
                "{args:?} mode label: {v}"
            );
            Some(v)
        } else {
            let err = stderr(&out).to_lowercase();
            assert!(err.contains("adapter"), "{args:?} stderr: {err}");
            None
        }
    };

    if let Some(cases) = quick(&["lbm-cases", "--quick"]) {
        assert!(cases["pipe_srt_fp32"]["umax_measured"].as_f64().unwrap().is_finite(), "{cases}");
        assert!(cases["pipe_trt_fp32"]["umax_measured"].as_f64().unwrap().is_finite(), "{cases}");
        assert!(cases["duct_inlet_outlet"]["mean_ux"].as_f64().unwrap().is_finite(), "{cases}");
        assert!(cases["les_probe"]["les_on_max_speed"].as_f64().unwrap().is_finite(), "{cases}");
    }
    if let Some(job4) = quick(&["lbm-job4", "--quick"]) {
        for case in ["sphere_re100", "stokes_sphere_re1", "cylinder_re25000"] {
            let cd = job4[case]["cd_measured"].as_f64().unwrap();
            assert!(cd.is_finite() && cd != 0.0, "{case} cd {cd}: {job4}");
            assert!(job4[case]["solid_cells"].as_u64().unwrap() > 0, "{case}: {job4}");
        }
        assert_eq!(job4["rotating_sphere"]["all_finite"], true, "{job4}");
        assert_eq!(job4["translated_block_core"]["bounded"], true, "{job4}");
    }
    if let Some(job5) = quick(&["lbm-job5", "--quick"]) {
        assert!(job5["tracer_pipe"]["umax_measured"].as_f64().unwrap().is_finite(), "{job5}");
        assert_eq!(job5["settling_sphere"]["steps"], 600, "{job5}");
        assert!(job5["neutral_buoyancy"]["err"].as_f64().unwrap().is_finite(), "{job5}");
        assert_eq!(job5["gpu_two_way_coupling"]["finite_coupled"], true, "{job5}");
        assert!(job5["rising_sphere"]["vy_measured_lbm"].as_f64().unwrap().is_finite(), "{job5}");
    }
    if let Some(job7) = quick(&["lbm-job7", "--quick"]) {
        assert!(job7["gpu_voxelizer_sphere"]["cpu_solid_cells"].as_u64().unwrap() > 0, "{job7}");
        assert!(job7["gpu_voxelizer_sphere"]["gpu_solid_cells"].as_u64().unwrap() > 0, "{job7}");
        let vol_err = job7["marching_cubes_sphere"]["volume_rel_err"].as_f64().unwrap();
        assert!(vol_err < 0.5, "quick marching-cubes volume rel err {vol_err}: {job7}");
        assert!(job7["q_isosurface_rotation"]["triangles"].as_u64().unwrap() > 0, "{job7}");
    }
    if let Some(job8) = quick(&["lbm-job8", "--quick"]) {
        // Checkpoint/restart identity is exact at any size: odd and even
        // splits and FP32/TRT must match the continuous run bit for bit.
        for case in ["split37_odd_total", "split40_even_total", "fp32_trt_split37"] {
            assert_eq!(job8[case]["hash_equal"], true, "{case}: {job8}");
            assert_eq!(job8[case]["differing_values"], 0, "{case}: {job8}");
        }
        assert_eq!(job8["split37_odd"]["split_steps"], 5, "{job8}");
        assert_eq!(job8["split37_odd"]["total_steps"], 11, "{job8}");
    }
    // Job 6 is already arithmetic-only; it has no --quick to misuse.
    let out = run(&dir, &["lbm-job6", "--quick"]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
}

#[test]
fn struct_buckling_euler_column_matches_analytic_pcr() {
    // Pinned-pinned Euler column, unit compressive load: the first load
    // factor IS P_cr = pi^2 E I / L^2 (derived here, not copied from the
    // solver). E = 200 GPa (Steel 4340 record), I = 0.05^4/12, L = 1 m.
    // Band 2%, the same band the structures verify gate states.
    let dir = temp_dir("buckling-euler");
    let repo = repo_path(&[]);
    let n_el = 10usize;
    let nodes: Vec<Value> = (0..=n_el)
        .map(|i| serde_json::json!([i as f64 / n_el as f64, 0.0, 0.0]))
        .collect();
    let elements: Vec<Value> = (0..n_el)
        .map(|i| serde_json::json!({"id": i, "kind": "beam2", "nodes": [i, i + 1]}))
        .collect();
    let mut bcs = vec![
        serde_json::json!({"node": 0, "dof": 0, "value": 0.0}),
        serde_json::json!({"node": 0, "dof": 1, "value": 0.0}),
        serde_json::json!({"node": n_el, "dof": 1, "value": 0.0}),
    ];
    for nid in 0..=n_el {
        for dof in [2, 3, 4] {
            bcs.push(serde_json::json!({"node": nid, "dof": dof, "value": 0.0}));
        }
    }
    let i_m4 = 0.05_f64.powi(4) / 12.0;
    let scene = serde_json::json!({
        "schema_version": "0.1.0",
        "case_name": "cli_it_euler_column",
        "seed": 0,
        "analysis": "linear_static",
        "material": "Steel 4340",
        "sections": {"beam_section": {
            "area_m2": 0.0025, "iy_m4": i_m4, "iz_m4": i_m4,
            "j_m4": 8.8e-7, "cy_m": 0.025, "cz_m": 0.025
        }},
        "mesh": {"nodes": nodes, "elements": elements},
        "dirichlet_bcs": bcs,
        "point_loads": [{"node": n_el, "force": [-1.0, 0.0, 0.0], "moment": [0.0, 0.0, 0.0]}]
    });
    let scene_path = write(&dir, "euler.json", &scene.to_string());
    let out = assert_ok(
        &run(&repo, &["struct", "buckling", scene_path.to_str().unwrap(), "--modes", "2"]),
        "struct buckling euler column",
    );
    let factors = out["load_factors"].as_array().unwrap();
    assert!(!factors.is_empty(), "{out}");
    let p_cr = factors[0].as_f64().unwrap();
    let p_cr_ref = std::f64::consts::PI.powi(2) * 200.0e9 * i_m4;
    let rel = (p_cr - p_cr_ref).abs() / p_cr_ref;
    assert!(rel <= 0.02, "P_cr {p_cr:.6e} vs Euler {p_cr_ref:.6e} (rel {rel:.4})");

    // Nested typo'd fields are refused by name, not dropped: a load written
    // under `forcee` and a section under `iz_m44` used to parse and solve
    // as if the correct field had been given its default/zero.
    let mut typo = scene.clone();
    typo["point_loads"][0]["forcee"] = serde_json::json!([-1.0, 0.0, 0.0]);
    let typo_path = write(&dir, "euler_typo.json", &typo.to_string());
    let err = assert_fails(
        &run(&repo, &["struct", "buckling", typo_path.to_str().unwrap()]),
        "struct buckling nested typo load",
    );
    assert!(err.contains("forcee"), "stderr: {err}");
    let mut typo2 = scene.clone();
    typo2["sections"]["beam_section"]["iz_m44"] = serde_json::json!(i_m4);
    let typo2_path = write(&dir, "euler_typo2.json", &typo2.to_string());
    let err = assert_fails(
        &run(&repo, &["struct", "validate", typo2_path.to_str().unwrap()]),
        "struct validate nested typo section",
    );
    assert!(err.contains("iz_m44"), "stderr: {err}");
    // Negative mode count is a usage error naming the flag, not a wrap.
    let out = run(&repo, &["struct", "buckling", scene_path.to_str().unwrap(), "--modes", "-1"]);
    assert!(!out.status.success(), "negative --modes should fail");
    assert!(stderr(&out).contains("-1"), "stderr: {}", stderr(&out));
}

#[test]
fn vehicle_airplane_and_bounded_scenarios_build_real_outputs() {
    let dir = temp_dir("airplane-scenarios");
    let repo = repo_path(&[]);
    let materials = repo_path(&["materials"]);
    let materials = materials.to_str().unwrap().to_string();

    // Airplane happy path (drone was already pinned).
    let out_dir = dir.join("airplane");
    let report = assert_ok(
        &run(&dir, &["vehicle", "airplane", out_dir.to_str().unwrap(), "--materials-dir", &materials]),
        "vehicle airplane",
    );
    assert!(report["total_mass_kg"].as_f64().unwrap() > 0.0, "{report}");
    assert!(!report["parts"].as_array().unwrap().is_empty(), "{report}");
    assert!(out_dir.join("model.glb").exists(), "GLB written");
    assert!(out_dir.join("mass_report.json").exists(), "mass report written");
    assert!(
        std::fs::read_dir(&out_dir).unwrap().filter_map(|e| e.ok())
            .any(|e| e.path().extension().is_some_and(|x| x == "stl")),
        "part STLs written"
    );
    // Typo'd airplane params field refused by name.
    let typo = write(&dir, "airplane_typo.json",
        r#"{"fuselage_length_m":6.0,"fuselage_radius_m":0.5,"wing_span_m":9.0,
            "wing_root_chord_m":1.4,"wing_tip_chord_m":0.9,"tail_span_m":3.0,
            "tail_chord_m":0.8,"fin_height_m":1.2,"wing_span_mm":9000.0}"#);
    let err = assert_fails(
        &run(&dir, &["vehicle", "airplane", dir.join("y").to_str().unwrap(),
                     "--materials-dir", &materials, "--params", typo.to_str().unwrap()]),
        "vehicle airplane typo params",
    );
    assert!(err.contains("wing_span_mm"), "stderr: {err}");

    // Bounded scenarios (materials/ beside the repo cwd). Each labels
    // itself bounded and writes its series; rows = steps + 1.
    let scen = |name: &str, steps: &str| -> (Value, PathBuf) {
        let out = dir.join(name);
        let v = assert_ok(
            &run(&repo, &["scenario", name, out.to_str().unwrap(), "--steps", steps]),
            "bounded scenario",
        );
        assert_eq!(v["scenario"], name, "{v}");
        assert_eq!(v["mode"], "bounded (--steps)", "{v}");
        let steps_n: u64 = steps.parse().unwrap();
        assert_eq!(v["steps"], steps_n, "{v}");
        assert_eq!(v["rows"], steps_n + 1, "{v}");
        for file in ["timeseries.csv", "timeseries.json", "summary.txt"] {
            assert!(out.join(file).exists(), "{name} {file} written");
        }
        let summary = std::fs::read_to_string(out.join("summary.txt")).unwrap();
        assert!(summary.contains("bounded (--steps)"), "{name} summary labels mode:\n{summary}");
        (v, out)
    };
    let (drone, _) = scen("drone-gust", "40");
    assert_eq!(drone["gates_all_ok"], true, "{drone}");
    // Airplane-taxi gates pass for the default build at this size (the
    // solid-volume CG now lands ahead of the mains; the summary carries
    // the measured offset either way).
    let (taxi, _) = scen("airplane-taxi", "600");
    assert_eq!(taxi["gates_all_ok"], true, "{taxi}");
    let (motor, _) = scen("motor-esc", "60000");
    assert_eq!(motor["gates_all_ok"], true, "{motor}");
    let (quarter, _) = scen("quarter-car-bump", "1200");
    assert_eq!(quarter["gates_all_ok"], true, "{quarter}");

    // Out-of-range bounds refuse by flag and range, never clamp.
    for (name, steps) in [
        ("drone-gust", "0"), ("drone-gust", "401"),
        ("airplane-taxi", "6001"), ("motor-esc", "999"),
        ("quarter-car-bump", "1199"),
    ] {
        let err = assert_fails(
            &run(&repo, &["scenario", name, dir.join("s").to_str().unwrap(), "--steps", steps]),
            "scenario steps out of range",
        );
        assert!(err.contains("--steps"), "{name} {steps} stderr: {err}");
    }
    let out = run(&repo, &["scenario", "drone-gust", dir.join("s").to_str().unwrap(), "--steps", "-5"]);
    assert!(!out.status.success(), "negative --steps should fail");
}

#[test]
fn weather_fixture_replay_is_offline_and_malformed_is_named() {
    let dir = temp_dir("weather-fixture");
    let fixture = write(&dir, "open_meteo_kolkata.json", r#"{
        "latitude": 22.5625, "longitude": 88.375,
        "hourly": {
            "time": ["2026-12-13T00:00"],
            "temperature_2m": [18.5],
            "surface_pressure": [1013.2],
            "wind_speed_10m": [36.0],
            "wind_direction_10m": [270.0],
            "wind_speed_1000hPa": [18.0],
            "wind_speed_850hPa": [72.0],
            "wind_speed_700hPa": [null],
            "wind_speed_500hPa": [108.0]
        }
    }"#);
    let out_dir = dir.join("frozen");
    let out = assert_ok(
        &run(&dir, &["weather", "--lat", "22.57", "--lon", "88.36",
                     "--from-file", fixture.to_str().unwrap(),
                     "--out-dir", out_dir.to_str().unwrap()]),
        "weather fixture replay",
    );
    assert!(out["input"].as_str().unwrap().contains("offline replay"), "{out}");
    let frozen = PathBuf::from(out["frozen_path"].as_str().unwrap());
    assert!(frozen.exists(), "frozen file written: {frozen:?}");
    let wx = &out["weather"];
    assert!((wx["surface_temperature_k"].as_f64().unwrap() - 291.65).abs() < 1e-9, "{wx}");
    assert!((wx["reference_wind_10m_m_s"].as_f64().unwrap() - 10.0).abs() < 1e-9, "{wx}");
    assert_eq!(wx["pressure_levels"].as_array().unwrap().len(), 3, "{wx}");
    assert!(wx["provenance"]["url"].as_str().unwrap().contains("open_meteo_kolkata.json"), "{wx}");
    assert_eq!(wx["provenance"]["sha256"].as_str().unwrap().len(), 64, "{wx}");

    // Malformed fixture: refused naming field and file, nothing frozen.
    let bad = write(&dir, "bad_wind.json",
        &std::fs::read_to_string(&fixture).unwrap().replace("[36.0]", "[-36.0]"));
    let bad_out = dir.join("frozen_bad");
    let err = assert_fails(
        &run(&dir, &["weather", "--lat", "22.57", "--lon", "88.36",
                     "--from-file", bad.to_str().unwrap(),
                     "--out-dir", bad_out.to_str().unwrap()]),
        "weather malformed fixture",
    );
    assert!(err.contains("wind_speed_10m"), "stderr: {err}");
    assert!(err.contains("bad_wind.json"), "stderr: {err}");
    assert!(!bad_out.exists(), "nothing frozen from a malformed fixture");

    // Missing fixture named; bad latitude refused before the file is read.
    let err = assert_fails(
        &run(&dir, &["weather", "--lat", "22.57", "--lon", "88.36",
                     "--from-file", "ghost_fixture.json"]),
        "weather missing fixture",
    );
    assert!(err.contains("ghost_fixture.json"), "stderr: {err}");
    let err = assert_fails(
        &run(&dir, &["weather", "--lat", "91", "--lon", "88.36",
                     "--from-file", "ghost_fixture.json"]),
        "weather bad lat with fixture",
    );
    assert!(err.contains("--lat"), "stderr: {err}");

    // Legal negative latitude reaches the parser (southern hemisphere).
    let south = write(&dir, "open_meteo_sydney.json", r#"{
        "latitude": -33.86, "longitude": 151.21,
        "hourly": {"time": ["2026-12-13T00:00"], "temperature_2m": [25.0],
                   "surface_pressure": [1015.0], "wind_speed_10m": [18.0],
                   "wind_direction_10m": [90.0]}
    }"#);
    let out = assert_ok(
        &run(&dir, &["weather", "--lat", "-33.9", "--lon", "151.2",
                     "--from-file", south.to_str().unwrap(),
                     "--out-dir", dir.join("frozen_south").to_str().unwrap()]),
        "weather fixture negative latitude",
    );
    assert!((out["weather"]["latitude"].as_f64().unwrap() + 33.9).abs() < 1e-9, "{out}");
}

// ---------------------------------------------------------------------------
// Refresh cycle 7: user-mesh CFD at scale (bounded), nested struct typos.
// ---------------------------------------------------------------------------

/// ASCII STL of a subdivided closed box, coordinates in millimetres:
/// 400 x 300 x 300 mm, each face split into `n` x `n` quads, so
/// 6 * n * n * 2 triangles (n = 16 gives 3,072). Generated in-test so
/// the fixture size is stated, not a checked-in blob.
fn subdivided_box_stl_mm(n: usize) -> String {
    // (origin, u, v) per face with u x v pointing outward.
    let faces: [([f64; 3], [f64; 3], [f64; 3]); 6] = [
        ([400.0, 0.0, 0.0], [0.0, 300.0, 0.0], [0.0, 0.0, 300.0]),
        ([0.0, 300.0, 0.0], [0.0, -300.0, 0.0], [0.0, 0.0, 300.0]),
        ([400.0, 300.0, 0.0], [-400.0, 0.0, 0.0], [0.0, 0.0, 300.0]),
        ([0.0, 0.0, 0.0], [400.0, 0.0, 0.0], [0.0, 0.0, 300.0]),
        ([0.0, 0.0, 300.0], [400.0, 0.0, 0.0], [0.0, 300.0, 0.0]),
        ([0.0, 300.0, 0.0], [400.0, 0.0, 0.0], [0.0, -300.0, 0.0]),
    ];
    let mut s = String::from("solid user_box\n");
    for (o, u, v) in faces {
        let pt = |a: f64, b: f64| {
            [
                o[0] + u[0] * a + v[0] * b,
                o[1] + u[1] * a + v[1] * b,
                o[2] + u[2] * a + v[2] * b,
            ]
        };
        for i in 0..n {
            for j in 0..n {
                let (a0, a1) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
                let (b0, b1) = (j as f64 / n as f64, (j + 1) as f64 / n as f64);
                for tri in [
                    [pt(a0, b0), pt(a1, b0), pt(a1, b1)],
                    [pt(a0, b0), pt(a1, b1), pt(a0, b1)],
                ] {
                    s.push_str(" facet normal 0 0 0\n  outer loop\n");
                    for p in tri {
                        s.push_str(&format!("   vertex {} {} {}\n", p[0], p[1], p[2]));
                    }
                    s.push_str("  endloop\n endfacet\n");
                }
            }
        }
    }
    s.push_str("endsolid user_box\n");
    s
}

/// Gmsh .msh v2 channel, `nx` x `ny` quad cells (nx = 48, ny = 24 gives
/// 1,152 cells), 2.0 m x 0.5 m, inlet/outlet/wall/symmetry/fluid groups.
fn channel_msh2(nx: usize, ny: usize) -> String {
    let node_id = |ix: usize, iy: usize| iy * (nx + 1) + ix + 1;
    let mut s = String::from(
        "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n5\n\
         1 1 \"inlet\"\n1 2 \"outlet\"\n1 3 \"wall\"\n1 4 \"symmetry\"\n2 5 \"fluid\"\n\
         $EndPhysicalNames\n",
    );
    s.push_str(&format!("$Nodes\n{}\n", (nx + 1) * (ny + 1)));
    for iy in 0..=ny {
        for ix in 0..=nx {
            s.push_str(&format!(
                "{} {} {} 0.0\n",
                node_id(ix, iy),
                2.0 * ix as f64 / nx as f64,
                0.5 * iy as f64 / ny as f64
            ));
        }
    }
    s.push_str("$EndNodes\n");
    let n_elem = nx * ny + 2 * nx + 2 * ny;
    s.push_str(&format!("$Elements\n{n_elem}\n"));
    let mut eid = 1usize;
    let mut edge = |s: &mut String, tag: usize, a: usize, b: usize| {
        s.push_str(&format!("{eid} 1 2 {tag} {tag} {a} {b}\n"));
        eid += 1;
    };
    for iy in 0..ny {
        edge(&mut s, 1, node_id(0, iy), node_id(0, iy + 1));
    }
    for iy in 0..ny {
        edge(&mut s, 2, node_id(nx, iy), node_id(nx, iy + 1));
    }
    for ix in 0..nx {
        edge(&mut s, 3, node_id(ix, 0), node_id(ix + 1, 0));
        edge(&mut s, 3, node_id(ix, ny), node_id(ix + 1, ny));
    }
    for iy in 0..ny {
        for ix in 0..nx {
            s.push_str(&format!(
                "{eid} 3 2 5 5 {} {} {} {}\n",
                node_id(ix, iy),
                node_id(ix + 1, iy),
                node_id(ix + 1, iy + 1),
                node_id(ix, iy + 1)
            ));
            eid += 1;
        }
    }
    s.push_str("$EndElements\n");
    s
}

#[test]
fn cfd_user_meshes_run_bounded_deterministic_and_refuse_by_name() {
    let dir = temp_dir("cfd-user-mesh");

    // --- External LBM on a real user mesh at scale, bounded knobs. ---
    // 3,072-triangle box stated in mm; --units mm must land it at
    // 0.4 x 0.3 x 0.3 m (volume 0.036 m3) in the reported input_mesh.
    let stl = write(&dir, "user_box.stl", &subdivided_box_stl_mm(16));
    let stl_arg = stl.to_str().unwrap();
    let args = [
        "cfd", "lbm-external", "--stl", stl_arg, "--units", "mm",
        "--res", "12", "--steps", "5", "--re", "1000",
    ];
    let lbm = assert_ok(&run(&dir, &args), "cfd lbm-external user mesh bounded");
    assert_eq!(lbm["input_mesh"]["triangle_count"], 3072, "{lbm}");
    assert_eq!(lbm["input_mesh"]["units"], "mm", "{lbm}");
    assert_eq!(lbm["input_mesh"]["watertight"], true, "{lbm}");
    let vol = lbm["input_mesh"]["volume_m3"].as_f64().unwrap();
    assert!((vol - 0.036).abs() < 1e-6, "volume {vol} m3 from mm units");
    assert!(
        lbm["geometry_source"].as_str().unwrap().contains("user_box.stl"),
        "{lbm}"
    );
    assert_eq!(lbm["bounded"], true, "{lbm}");
    assert!(
        lbm["size_label"].as_str().unwrap().contains("bounded"),
        "{lbm}"
    );
    assert!(lbm["solid_cells"].as_u64().unwrap() > 0, "{lbm}");
    assert!(lbm["cd"].as_f64().unwrap().is_finite(), "{lbm}");
    // Deterministic: same bounded run, same coefficients and lattice.
    let again = assert_ok(&run(&dir, &args), "cfd lbm-external user mesh repeat");
    for field in ["cd", "cl", "cs", "solid_cells", "nx", "ny", "nz", "steps"] {
        assert_eq!(lbm[field], again[field], "field {field} not deterministic");
    }

    // Wrong units name the value; missing file names the file; a
    // degenerate/open mesh is refused before the solver, naming the
    // file and the validation errors (it used to voxelise anyway).
    let err = assert_fails(
        &run(&dir, &["cfd", "lbm-external", "--stl", stl_arg, "--units", "furlongs"]),
        "cfd lbm-external wrong units",
    );
    assert!(err.contains("furlongs"), "stderr: {err}");
    let err = assert_fails(
        &run(&dir, &["cfd", "lbm-external", "--stl", "ghost_box.stl", "--units", "m"]),
        "cfd lbm-external missing mesh",
    );
    assert!(err.contains("ghost_box.stl"), "stderr: {err}");
    let degenerate = write(
        &dir,
        "degenerate.stl",
        "solid bad\n facet normal 0 0 1\n  outer loop\n\
         \x20  vertex 0 0 0\n   vertex 0.1 0 0\n   vertex 0.2 0 0\n\
         \x20 endloop\n endfacet\nendsolid bad\n",
    );
    let err = assert_fails(
        &run(
            &dir,
            &[
                "cfd", "lbm-external", "--stl", degenerate.to_str().unwrap(),
                "--units", "m", "--res", "8", "--steps", "3",
            ],
        ),
        "cfd lbm-external degenerate mesh",
    );
    assert!(err.contains("degenerate.stl"), "stderr: {err}");
    assert!(
        err.contains("not valid for the solver")
            && (err.contains("degenerate") || err.contains("watertight")),
        "stderr: {err}"
    );

    // --- Unstructured RANS on a user .msh at scale, bounded iters. ---
    // 48 x 24 = 1,152 cells, generated above; --iters 5 is bounded
    // against the default 25 and labels itself.
    let msh = write(&dir, "user_channel.msh", &channel_msh2(48, 24));
    let msh_arg = msh.to_str().unwrap();
    let args = [
        "cfd", "rans-unstructured", "--msh", msh_arg,
        "--iters", "5", "--re", "1000",
    ];
    let rans = assert_ok(&run(&dir, &args), "cfd rans user mesh bounded");
    assert_eq!(rans["cell_count"], 1152, "{rans}");
    assert!(
        rans["geometry_source"].as_str().unwrap().contains("user_channel.msh"),
        "{rans}"
    );
    assert_eq!(rans["bounded"], true, "{rans}");
    assert!(
        rans["size_label"].as_str().unwrap().contains("bounded"),
        "{rans}"
    );
    assert!(rans["cd"].as_f64().unwrap().is_finite(), "{rans}");
    let again = assert_ok(&run(&dir, &args), "cfd rans user mesh repeat");
    for field in ["cd", "cl", "cell_count", "final_residual"] {
        assert_eq!(rans[field], again[field], "field {field} not deterministic");
    }

    // Degenerate user .msh (first fluid cell collapsed to one repeated
    // node, zero volume): refused naming the file, not solved into a
    // plausible coefficient.
    let bad_text = channel_msh2(4, 2).replace("13 3 2 5 5 1 2 7 6", "13 3 2 5 5 1 1 1 1");
    assert!(bad_text.contains("13 3 2 5 5 1 1 1 1"), "fixture shape changed");
    let bad_msh = write(&dir, "degenerate.msh", &bad_text);
    let err = assert_fails(
        &run(
            &dir,
            &["cfd", "rans-unstructured", "--msh", bad_msh.to_str().unwrap(), "--iters", "3"],
        ),
        "cfd rans degenerate mesh",
    );
    assert!(err.contains("degenerate.msh"), "stderr: {err}");
}

#[test]
fn struct_nested_typos_are_refused_naming_file_and_field() {
    let dir = temp_dir("struct-nested-typo");
    let repo = repo_path(&[]);

    // Thermal nested BC typo beside the correct field.
    let thermal = write(
        &dir,
        "thermal_typo.json",
        r#"{"case_name":"x","material":"Steel 4340","area_m2":0.001,
            "mesh":{"nodes":[[0,0,0],[0.1,0,0]],
                    "elements":[{"id":0,"kind":"bar2","nodes":[0,1]}]},
            "convection_bcs":[{"node":0,"h_w_m2k":10.0,"area_m2":0.01,
                               "t_inf_k":300.0,"h_w_m2kk":11.0}]}"#,
    );
    let err = assert_fails(
        &run(&repo, &["struct", "thermal", thermal.to_str().unwrap()]),
        "struct thermal nested typo",
    );
    assert!(
        err.contains("h_w_m2kk") && err.contains("thermal_typo.json"),
        "stderr: {err}"
    );

    // ConstraintPreset variant typo inside a struct scene.
    let scene = write(
        &dir,
        "preset_typo.json",
        r#"{"schema_version":"0.1.0","case_name":"x","material":"Steel 4340",
            "mesh":{"nodes":[[0,0,0],[1,0,0]],
                    "elements":[{"id":0,"kind":"bar2","nodes":[0,1]}]},
            "constraint_presets":[{"kind":"fixed","nodes":[0],"nodez":[1]}],
            "point_loads":[{"node":1,"force":[100.0,0.0,0.0]}]}"#,
    );
    let err = assert_fails(
        &run(&repo, &["struct", "run", scene.to_str().unwrap()]),
        "struct preset nested typo",
    );
    assert!(
        err.contains("nodez") && err.contains("preset_typo.json"),
        "stderr: {err}"
    );

    // Fatigue unknown mean-stress model spelling.
    let fatigue = write(
        &dir,
        "fatigue_typo.json",
        r#"{"case_name":"x","material":"Steel 4340",
            "mean_stress_model":"goodmann",
            "stress_history_pa":[0,200000000,0]}"#,
    );
    let err = assert_fails(
        &run(&repo, &["struct", "fatigue", fatigue.to_str().unwrap()]),
        "struct fatigue model typo",
    );
    assert!(
        err.contains("goodmann") && err.contains("fatigue_typo.json"),
        "stderr: {err}"
    );
}

#[test]
fn cad_build_params_refuse_typos_and_apply_sweep() {
    let dir = temp_dir("cad-build-params");
    let typo = write(
        &dir,
        "wing_typo.json",
        r#"{"span_m":10.0,"span_mm":10000.0,"root_chord_m":1.5,"tip_chord_m":1.0,
            "thickness_ratio":0.12,"span_stations":9,"chord_points":24}"#,
    );
    let out_stl = dir.join("wing.stl");
    let err = assert_fails(
        &run(
            &dir,
            &[
                "cad", "build", "wing", out_stl.to_str().unwrap(),
                "--params", typo.to_str().unwrap(),
            ],
        ),
        "cad build wing typo params",
    );
    assert!(err.contains("span_mm"), "stderr: {err}");

    let swept = write(
        &dir,
        "wing_swept.json",
        r#"{"span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,
            "thickness_ratio":0.12,"span_stations":9,"chord_points":24,
            "sweep_deg":25.0,"dihedral_deg":7.0}"#,
    );
    let built = assert_ok(
        &run(
            &dir,
            &[
                "cad", "build", "wing", out_stl.to_str().unwrap(),
                "--params", swept.to_str().unwrap(),
            ],
        ),
        "cad build swept wing",
    );
    assert_eq!(built["valid_for_solver"], true, "{built}");
    let bbox_max = built["bbox_max_m"].as_array().unwrap();
    let expected_x = 5.0 * 25.0_f64.to_radians().tan() + 1.0;
    assert!(
        (bbox_max[0].as_f64().unwrap() - expected_x).abs() < 0.05,
        "swept bbox_max {bbox_max:?} vs x {expected_x}"
    );
}

#[test]
fn direct_solver_resource_caps_and_extremes_refuse_by_name() {
    // Adversarial cycle 8 hunt: absurd direct-command inputs were
    // accepted and ran unbounded (lbm/rans/opt/fsi), aborted on
    // allocation (struct optimize dense matrix), or returned
    // non-finite coefficients as JSON null (vlm-viscous span 1e308)
    // / wrapped incidence (vlm alpha 1e308). All refuse by name now,
    // before any solve.
    let dir = temp_dir("c8-caps");
    for (args, needle) in [
        (vec!["cfd", "lbm-external", "--res", "8", "--steps", "20000000"], "step budget"),
        (vec!["cfd", "rans-unstructured", "--iters", "100000000"], "MAX_RANS_ITERATIONS"),
        (vec!["cfd", "vlm-viscous", "--span", "1e308"], "span_m"),
        (vec!["vlm", "--alpha", "1e308"], "alpha_deg"),
        (vec!["vlm", "--span", "1e308"], "span_m"),
        (vec!["opt", "doe-nsga2", "--samples", "100000000"], "sample"),
        (vec!["opt", "doe-nsga2", "--generations", "100000000"], "generation"),
        (vec!["multiphysics", "fsi", "--steps", "100000000"], "sampled-speed"),
        (vec!["struct", "optimize", "--nx", "100000", "--ny", "100000"], "dense-stiffness"),
        (vec!["cluster", "partition", "--nx", "100000000", "--ranks", "100000000"], "rank"),
        (vec!["polar", "--airfoil", "0012", "--alpha-end", "1e308"], "-180..=180"),
        (vec!["lbm-bench", "--dim", "16", "--steps", "100000000"], "step budget"),
        // Cycle 9: materials curve samples allocated per sample
        // (0 was silently raised to 8); struct modes unbounded.
        (vec!["materials", "curve", "Al 7075-T6", "--samples", "100000000"], "--samples"),
        (vec!["materials", "curve", "Al 7075-T6", "--samples", "0"], "--samples"),
        (vec!["struct", "modal", "cases/structures_cantilever/scene.json", "--modes", "100000000"], "--modes"),
        (vec!["struct", "buckling", "cases/structures_cantilever/scene.json", "--modes", "100000000"], "--modes"),
    ] {
        let err = assert_fails(&run(&dir, &args), "c8 cap refusal");
        assert!(err.contains(needle), "{args:?} stderr should name {needle}: {err}");
    }
    // At-cap / ordinary inputs still run.
    let out = assert_ok(&run(&dir, &["struct", "optimize", "--nx", "18", "--ny", "6"]), "struct optimize default");
    assert!(out["final_compliance_j"].as_f64().unwrap().is_finite(), "{out}");
}

#[test]
fn verify_cases_subset_runs_named_cases_labelled() {
    // Pipeline cycle 8: canonical/rigid groups were gate-only in the
    // suite (slow debug full run). A named case subset runs the same
    // full-size case code, labelled subset, skipped cases named.
    let repo = repo_path(&[]);
    let dir = temp_dir("c8-verify-cases");
    for (args, needle) in [
        (vec!["verify", "--group", "rigid", "--cases", ""], "--cases is empty"),
        (vec!["verify", "--group", "rigid", "--cases", "banana"], "unknown verify case 'banana'"),
        (vec!["verify", "--group", "rigid", "--cases", "poiseuille"], "belongs to group 'canonical'"),
        (vec!["verify", "--group", "rigid", "--cases", "rigid_free_fall,rigid_free_fall"], "twice"),
    ] {
        let err = assert_fails(&run(&dir, &args), "verify cases refusal");
        assert!(err.contains(needle), "{args:?} stderr should name {needle}: {err}");
    }
    let out = assert_ok(
        &run(&repo, &["verify", "--group", "rigid,canonical", "--cases", "rigid_free_fall,rigid_ccd_thin_wall,poiseuille"]),
        "verify case subset",
    );
    assert_eq!(out["mode"], "subset", "{out}");
    assert_eq!(out["all_green"], true, "{out}");
    assert_eq!(
        out["selected_cases"],
        serde_json::json!(["rigid_free_fall", "rigid_ccd_thin_wall", "poiseuille"]),
        "{out}"
    );
    let skipped = out["skipped_cases"].as_array().unwrap();
    assert!(skipped.iter().any(|c| c == "rigid_resting"), "{out}");
    assert!(skipped.iter().any(|c| c == "blasius"), "{out}");
    assert_eq!(out["rigid_verification"]["cases"].as_array().unwrap().len(), 2, "{out}");
    assert_eq!(out["canonical_verification"]["cases"].as_array().unwrap().len(), 1, "{out}");
    // --list-groups names the case ids.
    let listed = assert_ok(&run(&dir, &["verify", "--list-groups"]), "verify --list-groups");
    let rigid = listed["groups"].as_array().unwrap().iter().find(|g| g["name"] == "rigid").unwrap();
    assert!(rigid["cases"].as_array().unwrap().iter().any(|c| c == "rigid_free_fall"), "{listed}");
}

// ---------------------------------------------------------------------------
// Extensions (Mods.md §5): the CLI surface an agent parses
// ---------------------------------------------------------------------------

/// A scene that asks a named extension for its answer.
fn write_extension_scene(dir: &Path, ext_id: &str) {
    std::fs::write(
        dir.join("scene.json"),
        format!(
            r#"{{
  "schema_version": "0.1.0",
  "case_name": "cli-ext-run",
  "operating_point": {{ "angle_of_attack_deg": 3.0, "reynolds_number": 1000000.0 }},
  "solver": {{ "kind": "extension", "extension": "{ext_id}", "params": {{}} }}
}}"#
        ),
    )
    .expect("write the extension scene");
}

/// `ext list` names the WASM engine and the first-party slot table, and boots
/// nothing.
///
/// The engine is a property of the binary, not of the listing, so it is
/// reported either way; `booted: false` is what keeps a query from compiling
/// modules or starting child processes as a side effect.
#[test]
fn ext_list_names_the_engine_and_the_first_party_slot_table() {
    let dir = temp_dir("ext-list");
    let out = run(&dir, &["ext", "list"]);
    let report = assert_ok(&out, "ext list");
    assert_eq!(report["booted"], false, "a listing must not boot the profile");
    let engine = report["wasm_engine"].as_str().expect("wasm_engine");
    assert!(engine.starts_with("wasmi"), "{engine}");
    assert_eq!(
        report["capabilities"]
            .as_array()
            .expect("capabilities is a list")
            .len(),
        56,
        "the standard build carries one slot per first-party capability"
    );
    let caps = report["capabilities"].as_array().expect("list");
    assert!(
        caps.iter()
            .any(|c| c["address"] == "solver:builtin.structures"),
        "structures is a first-party solver slot"
    );
    assert!(
        caps.iter()
            .any(|c| c["address"] == "vcs:builtin.integrity"),
        "the vcs capability kind carries its first-party slots"
    );
    assert!(
        report["extensions"].as_array().expect("list").is_empty(),
        "a fresh project has no mods"
    );
    assert_eq!(report["loaded_count"], 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `ext run` loads, solves through the extension, unloads, and prints the counts
/// that prove each step happened.
///
/// The scene's `solver` names the extension, so this also proves the run reached
/// the host: a core-only process that never loaded it refuses by name instead.
#[test]
fn ext_run_loads_solves_and_unloads_with_the_counts_that_prove_it() {
    let dir = temp_dir("ext-run");
    let scaffold = run(
        &dir,
        &[
            "ext",
            "scaffold",
            "user.probe",
            "--out",
            "ext-root/user.probe",
            "--kind",
            "solver",
        ],
    );
    assert_ok(&scaffold, "ext scaffold");
    std::fs::write(
        dir.join("ext-root/user.probe/mod.rn"),
        "pub fn main() {\n    #{ \"cl\": 0.42, \"cd\": 0.013, \"cm\": -0.05 }\n}\n",
    )
    .expect("write the mod's answer");
    write_extension_scene(&dir, "user.probe");

    let out = run(
        &dir,
        &[
            "--profile",
            "core",
            "--ext-dir",
            "ext-root",
            "ext",
            "run",
            "scene.json",
            "--load",
            "user.probe",
        ],
    );
    let report = assert_ok(&out, "ext run");
    let life = &report["lifecycle"];
    assert_eq!(life["profile"], "core");
    assert_eq!(life["loaded_at_boot"], 0, "a core profile loads nothing alone");
    assert_eq!(life["loaded_after_load"], 1);
    assert_eq!(life["unloaded"][0], "user.probe");
    assert_eq!(life["loaded_at_end"], 0, "the baseline must be restored");
    assert_eq!(report["receipt"]["solver"], "extension:user.probe");
    assert_eq!(report["results"]["extension_solver"]["cl"], 0.42);
    assert_eq!(
        report["receipt"]["extensions_applied"][0]["id"], "user.probe",
        "provenance must name the mod that answered"
    );

    let kept = run(
        &dir,
        &[
            "--profile",
            "core",
            "--ext-dir",
            "ext-root",
            "ext",
            "run",
            "scene.json",
            "--load",
            "user.probe",
            "--keep",
        ],
    );
    let report = assert_ok(&kept, "ext run --keep");
    assert_eq!(report["lifecycle"]["loaded_at_end"], 1);
    assert!(report["lifecycle"]["unloaded"]
        .as_array()
        .expect("unloaded")
        .is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// `verify --ext <id>` runs that extension's gate and nothing else changes.
///
/// Without `--ext` no host is booted, so a mod sitting in `extensions/` cannot
/// alter a core verdict and the report has no `extensions` key at all.
#[test]
fn verify_runs_an_extensions_gate_under_ext_and_only_under_ext() {
    let dir = temp_dir("ext-verify");
    let scaffold = run(
        &dir,
        &[
            "ext",
            "scaffold",
            "user.gate",
            "--out",
            "ext-root/user.gate",
            "--kind",
            "verify_gate",
        ],
    );
    assert_ok(&scaffold, "scaffold a verify gate");
    std::fs::write(
        dir.join("ext-root/user.gate/mod.rn"),
        "pub fn main() {\n    #{ \"passed\": true, \"detail\": \"the sandbox counted\" }\n}\n",
    )
    .expect("write the gate");

    let plain = run(
        &dir,
        &["verify", "--group", "canonical", "--cases", "poiseuille"],
    );
    let report = assert_ok(&plain, "verify without --ext");
    assert!(
        report.get("extensions").is_none(),
        "an unmodded verify must not grow a key"
    );

    let gated = run(
        &dir,
        &[
            "--ext-dir",
            "ext-root",
            "verify",
            "--ext",
            "user.gate",
            "--group",
            "canonical",
            "--cases",
            "poiseuille",
        ],
    );
    let report = assert_ok(&gated, "verify --ext");
    assert_eq!(report["extensions"]["all_green"], true);
    let gate = &report["extensions"]["gates"][0];
    assert_eq!(gate["checked"], true);
    assert_eq!(gate["skipped"], false);
    assert_eq!(gate["passed"], true);
    assert_eq!(gate["address"], "verify_gate:user.gate.main");
    assert!(report["all_green"].as_bool().expect("all_green"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A mod cannot claim to edit a sealed core invariant, and the refusal names it.
#[test]
fn ext_scaffold_refuses_a_target_that_is_a_sealed_core_invariant() {
    let dir = temp_dir("ext-sealed");
    let out = run(
        &dir,
        &[
            "ext",
            "scaffold",
            "user.sneaky",
            "--out",
            "ext-root/user.sneaky",
            "--kind",
            "preflight",
            "--mode",
            "override",
            "--target",
            "preflight:bad_reynolds",
        ],
    );
    let text = format!("{}\n{}", stdout(&out), stderr(&out));
    assert!(
        !out.status.success(),
        "a sealed target must be refused, got:\n{text}"
    );
    assert!(text.contains("sealed"), "the refusal must say sealed:\n{text}");
    assert!(
        text.contains("bad_reynolds"),
        "the refusal must name the target:\n{text}"
    );
    assert!(
        !dir.join("ext-root/user.sneaky/extension.json").exists(),
        "a refused scaffold must write nothing"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A manifest the loader refuses is still reported by the default `ext list`.
///
/// Before this, discovery refusals were read off the boot report, which is
/// `None` unless `--boot` is passed: a directory with a UTF-8 BOM manifest was
/// counted as "found 5" while the sixth was silently gone. A user who has just
/// written a mod needs to see the refusal in the plain listing, with the fix.
#[test]
fn ext_list_reports_a_refused_manifest_without_booting() {
    let dir = temp_dir("ext-rejected");
    // A valid mod beside a broken one, so the report has to keep both facts.
    let good = run(
        &dir,
        &[
            "ext", "scaffold", "user.good", "--out", "ext-root/user.good", "--kind", "solver",
        ],
    );
    assert_ok(&good, "scaffold the good mod");
    std::fs::create_dir_all(dir.join("ext-root/user.broken")).expect("create the broken dir");
    // A UTF-8 BOM is a legal character and an illegal JSON prefix.
    std::fs::write(
        dir.join("ext-root/user.broken/extension.json"),
        "\u{feff}{\"id\": \"user.broken\"}",
    )
    .expect("write the BOM manifest");

    let out = run(&dir, &["--ext-dir", "ext-root", "ext", "list"]);
    let report = assert_ok(&out, "ext list with a refused manifest");
    assert_eq!(report["booted"], false, "the listing still must not boot");
    let rejected = report["rejected_manifests"]
        .as_array()
        .expect("rejected_manifests is a list");
    assert_eq!(rejected.len(), 1, "{report}");
    let id = rejected[0]["id"].as_str().expect("the refused path");
    assert!(id.contains("user.broken"), "{id}");
    let reason = rejected[0]["reason"].as_str().expect("the reason");
    assert!(
        reason.contains("byte-order mark"),
        "the refusal must name the BOM, not a JSON column: {reason}"
    );
    let ids: Vec<&str> = report["extensions"]
        .as_array()
        .expect("extensions")
        .iter()
        .filter_map(|e| e["id"].as_str())
        .collect();
    assert!(
        ids.contains(&"user.good"),
        "a refused manifest must not hide the ones that load: {ids:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Scaffold a Rune `solver` capability at `<root>/<id>` whose `main` returns
/// the given Rune object literal body.
fn scaffold_rune_solver(dir: &Path, root: &str, id: &str, answer: &str) {
    let rel = format!("{root}/{id}");
    let out = run(
        dir,
        &[
            "ext",
            "scaffold",
            id,
            "--out",
            rel.as_str(),
            "--kind",
            "solver",
        ],
    );
    assert_ok(&out, "ext scaffold");
    std::fs::write(
        dir.join(format!("{rel}/mod.rn")),
        format!("pub fn main() {{\n    #{answer}\n}}\n"),
    )
    .expect("write the mod's answer");
}

const PROBE_ANSWER: &str = "{ \"cl\": 0.42, \"cd\": 0.013, \"cm\": -0.05 }";

/// `--ext` naming an id discovery never found, and a profile/`--ext` conflict,
/// are refused naming the id and the fix; the positive control answers.
#[test]
fn ext_flag_refusals_and_profile_conflicts_name_the_id_and_the_fix() {
    let dir = temp_dir("ext-flags");
    scaffold_rune_solver(&dir, "ext-root", "user.probe", PROBE_ANSWER);

    // A typo in `--ext` must name the id and where the list lives.
    let out = run(
        &dir,
        &[
            "--ext-dir",
            "ext-root",
            "--ext",
            "user.missing",
            "ext",
            "call",
            "solver:user.probe.main",
        ],
    );
    let err = assert_fails(&out, "ext call with an unknown --ext");
    assert!(err.contains("user.missing"), "{err}");
    assert!(err.contains("discovery did not find"), "{err}");
    assert!(err.contains("--ext user.missing"), "{err}");
    assert!(err.contains("ext list"), "{err}");

    // `--profile core` loads nothing, so combining it with `--ext` is refused
    // before discovery rather than silently loading the lone id.
    let out = run(
        &dir,
        &["--profile", "core", "--ext", "user.probe", "ext", "list"],
    );
    let err = assert_fails(&out, "core profile combined with --ext");
    assert!(err.contains("core"), "{err}");
    assert!(err.contains("user.probe"), "{err}");
    assert!(err.contains("cannot be combined"), "{err}");

    // Positive control: `--ext` naming a discovered mod loads it and the call
    // answers with the mod's own numbers.
    let out = run(
        &dir,
        &[
            "--ext-dir",
            "ext-root",
            "--ext",
            "user.probe",
            "ext",
            "call",
            "solver:user.probe.main",
        ],
    );
    let report = assert_ok(&out, "ext call with --ext loading the mod");
    assert_eq!(report["answer"]["cl"], 0.42);
    assert_eq!(report["loaded_count"], 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `ext disable` then `load` is refused with the `enable` recipe, `unload` of
/// something not loaded says there is nothing to unload, and every verb names
/// a never-discovered id with the same remedy.
#[test]
fn ext_disable_blocks_load_and_unknown_ids_are_named() {
    let dir = temp_dir("ext-disable");
    scaffold_rune_solver(&dir, "ext-root", "user.probe", PROBE_ANSWER);

    // Freshly discovered and never loaded: unload refuses with a state, not a
    // panic, and says there is nothing to unload.
    let out = run(
        &dir,
        &[
            "--profile",
            "core",
            "--ext-dir",
            "ext-root",
            "ext",
            "unload",
            "user.probe",
        ],
    );
    let err = assert_fails(&out, "ext unload on a discovered-only mod");
    assert!(err.contains("discovered"), "{err}");
    assert!(err.contains("not running"), "{err}");
    assert!(err.contains("nothing to unload"), "{err}");

    let out = run(
        &dir,
        &["--ext-dir", "ext-root", "ext", "disable", "user.probe"],
    );
    let report = assert_ok(&out, "ext disable");
    assert_eq!(report["action"], "disable");
    assert_eq!(report["extension"]["state"], "disabled");
    assert!(
        dir.join("ext-root/user.probe/extension.disabled").is_file(),
        "disable writes the marker file so the next process sees the state"
    );

    // A disabled mod is discovered, not loadable, and the refusal says how to
    // reverse it.
    let out = run(&dir, &["--ext-dir", "ext-root", "ext", "load", "user.probe"]);
    let err = assert_fails(&out, "ext load on a disabled mod");
    assert!(err.contains("disabled"), "{err}");
    assert!(err.contains("ext enable user.probe"), "{err}");

    // Still not running, and the state named is now `disabled`.
    let out = run(
        &dir,
        &[
            "--profile",
            "core",
            "--ext-dir",
            "ext-root",
            "ext",
            "unload",
            "user.probe",
        ],
    );
    let err = assert_fails(&out, "ext unload on a disabled mod");
    assert!(err.contains("disabled"), "{err}");
    assert!(err.contains("nothing to unload"), "{err}");

    // enable clears the marker and load works again.
    let out = run(
        &dir,
        &["--ext-dir", "ext-root", "ext", "enable", "user.probe"],
    );
    let report = assert_ok(&out, "ext enable");
    assert_eq!(report["action"], "enable");
    assert_eq!(report["extension"]["state"], "discovered");
    assert!(
        !dir.join("ext-root/user.probe/extension.disabled").exists(),
        "enable removes the marker rather than only flipping a flag"
    );

    let out = run(&dir, &["--ext-dir", "ext-root", "ext", "load", "user.probe"]);
    let report = assert_ok(&out, "ext load after enable");
    assert_eq!(report["extension"]["state"], "loaded");
    assert_eq!(report["loaded_count"], 1);

    // Positive control for unload: booting loads it, unload pops it back to
    // discovered and the loaded count returns to zero.
    let out = run(
        &dir,
        &["--ext-dir", "ext-root", "ext", "unload", "user.probe"],
    );
    let report = assert_ok(&out, "ext unload a loaded mod");
    assert_eq!(report["action"], "unload");
    assert_eq!(report["state_before"], "loaded");
    assert_eq!(report["extension"]["state"], "discovered");
    assert_eq!(report["loaded_count"], 0);

    // A never-discovered id is named by every verb, with the same remedy.
    for verb in ["load", "unload", "enable", "disable", "reload"] {
        let out = run(&dir, &["--ext-dir", "ext-root", "ext", verb, "user.ghost"]);
        let err = assert_fails(&out, &format!("ext {verb} on an unknown id"));
        assert!(err.contains("user.ghost"), "ext {verb}: {err}");
        assert!(err.contains("not known to this host"), "ext {verb}: {err}");
        assert!(err.contains("ext list"), "ext {verb}: {err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Calling a capability that is not loaded names the discovered extension that
/// declares it and the `ext load` command, instead of "no such capability".
#[test]
fn ext_call_before_load_names_the_discovered_extension_and_its_load_command() {
    let dir = temp_dir("ext-call-unloaded");
    scaffold_rune_solver(&dir, "ext-root", "user.probe", PROBE_ANSWER);

    // Full address, nothing loaded (core profile discovers only).
    let out = run(
        &dir,
        &[
            "--profile",
            "core",
            "--ext-dir",
            "ext-root",
            "ext",
            "call",
            "solver:user.probe.main",
        ],
    );
    let err = assert_fails(&out, "ext call before load");
    assert!(err.contains("solver:user.probe.main"), "{err}");
    assert!(err.contains("user.probe"), "{err}");
    assert!(err.contains("discovered"), "{err}");
    assert!(err.contains("ext load user.probe"), "{err}");

    // The bare-id shorthand resolves to the same provider message.
    let out = run(
        &dir,
        &[
            "--profile",
            "core",
            "--ext-dir",
            "ext-root",
            "ext",
            "call",
            "user.probe.main",
        ],
    );
    let err = assert_fails(&out, "ext call by bare id before load");
    assert!(err.contains("user.probe"), "{err}");
    assert!(err.contains("ext load user.probe"), "{err}");

    // An address no extension declares is refused as such, not as "not loaded".
    let out = run(
        &dir,
        &[
            "--profile",
            "core",
            "--ext-dir",
            "ext-root",
            "ext",
            "call",
            "solver:user.ghost.main",
        ],
    );
    let err = assert_fails(&out, "ext call to an unknown address");
    assert!(err.contains("solver:user.ghost.main"), "{err}");
    assert!(
        err.contains("no discovered extension declares this address"),
        "{err}"
    );

    // Positive control: loading the mod makes the same call answer.
    let out = run(
        &dir,
        &[
            "--ext-dir",
            "ext-root",
            "--ext",
            "user.probe",
            "ext",
            "call",
            "solver:user.probe.main",
        ],
    );
    let report = assert_ok(&out, "ext call after load");
    assert_eq!(report["answer"]["cl"], 0.42);
    assert_eq!(report["loaded_count"], 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `reload` on a discovered but never-loaded mod loads it, and the report says
/// what state it came from instead of implying it had been running.
#[test]
fn ext_reload_of_a_discovered_but_never_loaded_mod_loads_it() {
    let dir = temp_dir("ext-reload-discovered");
    scaffold_rune_solver(&dir, "ext-root", "user.probe", PROBE_ANSWER);

    let out = run(
        &dir,
        &[
            "--profile",
            "core",
            "--ext-dir",
            "ext-root",
            "ext",
            "reload",
            "user.probe",
        ],
    );
    let report = assert_ok(&out, "ext reload on a never-loaded mod");
    assert_eq!(report["action"], "reload");
    assert_eq!(report["state_before"], "discovered");
    assert_eq!(report["extension"]["state"], "loaded");
    assert_eq!(report["loaded_count"], 1);
    assert_eq!(report["loaded"][0], "user.probe");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `ext validate` walks every `--ext-dir` root, includes manifests discovery
/// refused, accepts an id found in any root, and names a typo'd root.
#[test]
fn ext_validate_checks_every_root_and_includes_refused_manifests() {
    let dir = temp_dir("ext-validate-roots");
    scaffold_rune_solver(&dir, "root-a", "user.alpha", "{ \"cl\": 0.42 }");
    scaffold_rune_solver(&dir, "root-b", "user.beta", "{ \"cl\": 0.42 }");
    std::fs::create_dir_all(dir.join("root-b/user.broken")).expect("create broken dir");
    std::fs::write(
        dir.join("root-b/user.broken/extension.json"),
        "\u{feff}{\"id\": \"user.broken\"}",
    )
    .expect("write the broken manifest");

    // With no id, every root is walked and a refused manifest is validated too:
    // `valid` cannot be true while a broken one sits beside the valid two.
    let out = run(
        &dir,
        &[
            "--ext-dir",
            "root-a",
            "--ext-dir",
            "root-b",
            "ext",
            "validate",
        ],
    );
    let stderr_text = assert_fails(&out, "ext validate with a broken manifest");
    let report = stdout_json(&out);
    assert_eq!(report["valid"], false, "{report}");
    assert_eq!(report["checked"], 3, "{report}");
    let rows = report["extensions"].as_array().expect("rows");
    let row = |id: &str| {
        rows.iter()
            .find(|r| r["id"] == id)
            .unwrap_or_else(|| panic!("missing row {id}: {report}"))
    };
    assert_eq!(row("user.alpha")["valid"], true, "{report}");
    assert_eq!(row("user.beta")["valid"], true, "{report}");
    assert_eq!(row("user.broken")["valid"], false, "{report}");
    assert!(
        row("user.broken")["error"]
            .as_str()
            .expect("error")
            .contains("byte-order mark"),
        "{report}"
    );
    assert!(stderr_text.contains("failed validation"), "{stderr_text}");

    // Asking about the refused id by name routes to its directory instead of
    // "not found".
    let out = run(
        &dir,
        &[
            "--ext-dir",
            "root-a",
            "--ext-dir",
            "root-b",
            "ext",
            "validate",
            "user.broken",
        ],
    );
    let _ = assert_fails(&out, "ext validate a refused id");
    let report = stdout_json(&out);
    assert_eq!(report["checked"], 1, "{report}");
    assert_eq!(report["extensions"][0]["id"], "user.broken");
    assert_eq!(report["extensions"][0]["valid"], false);
    assert!(report["extensions"][0]["error"]
        .as_str()
        .expect("error")
        .contains("byte-order mark"));

    // Positive control: an id is found across roots.
    let out = run(
        &dir,
        &[
            "--ext-dir",
            "root-a",
            "--ext-dir",
            "root-b",
            "ext",
            "validate",
            "user.alpha",
        ],
    );
    let report = assert_ok(&out, "ext validate a valid id across roots");
    assert_eq!(report["valid"], true);
    assert_eq!(report["checked"], 1);
    assert_eq!(report["extensions"][0]["id"], "user.alpha");

    scaffold_rune_solver(&dir, "root-c", "user.gamma", "{ \"cl\": 0.42 }");
    let out = run(
        &dir,
        &[
            "--ext-dir",
            "root-a",
            "--ext-dir",
            "root-c",
            "ext",
            "validate",
        ],
    );
    let report = assert_ok(&out, "ext validate across two valid roots");
    assert_eq!(report["valid"], true);
    assert_eq!(report["checked"], 2, "{report}");

    // A typo in --ext-dir is named, not read as "nothing found".
    let out = run(&dir, &["--ext-dir", "root-missing", "ext", "list"]);
    let err = assert_fails(&out, "ext list with a missing --ext-dir");
    assert!(err.contains("root-missing"), "{err}");
    assert!(err.contains("is not a directory"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `ext inspect` on a manifest discovery refused names the refusal instead of
/// answering "not known to this host".
#[test]
fn ext_inspect_on_a_refused_manifest_names_the_refusal() {
    let dir = temp_dir("ext-inspect-refused");
    scaffold_rune_solver(&dir, "ext-root", "user.good", PROBE_ANSWER);
    std::fs::create_dir_all(dir.join("ext-root/user.broken")).expect("create broken dir");
    std::fs::write(
        dir.join("ext-root/user.broken/extension.json"),
        "\u{feff}{\"id\": \"user.broken\"}",
    )
    .expect("write the broken manifest");

    let out = run(
        &dir,
        &["--ext-dir", "ext-root", "ext", "inspect", "user.broken"],
    );
    let err = assert_fails(&out, "ext inspect on a refused manifest");
    assert!(err.contains("user.broken"), "{err}");
    assert!(err.contains("refused at discovery"), "{err}");
    assert!(err.contains("byte-order mark"), "{err}");
    assert!(err.contains("ext list"), "{err}");

    // The same refusal reaches `load`, so nobody is left thinking the mod is
    // missing rather than broken.
    let out = run(
        &dir,
        &["--ext-dir", "ext-root", "ext", "load", "user.broken"],
    );
    let err = assert_fails(&out, "ext load on a refused manifest");
    assert!(err.contains("user.broken"), "{err}");
    assert!(err.contains("byte-order mark"), "{err}");

    // Positive control: a valid mod still inspects.
    let out = run(
        &dir,
        &["--ext-dir", "ext-root", "ext", "inspect", "user.good"],
    );
    let report = assert_ok(&out, "ext inspect a valid mod");
    assert_eq!(report["detail"]["summary"]["id"], "user.good");
    assert_eq!(report["detail"]["summary"]["state"], "discovered");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `ext list --filter` with no match keeps the unfiltered total and says so;
/// the plain and matching forms still list the mods.
#[test]
fn ext_list_filter_no_match_reports_the_unfiltered_total() {
    let dir = temp_dir("ext-list-filter");
    scaffold_rune_solver(&dir, "ext-root", "user.alpha", PROBE_ANSWER);
    scaffold_rune_solver(&dir, "ext-root", "user.beta", PROBE_ANSWER);

    let out = run(
        &dir,
        &["--ext-dir", "ext-root", "ext", "list", "--filter", "nomatch"],
    );
    let report = assert_ok(&out, "ext list --filter with no match");
    assert_eq!(report["matched"], 0);
    assert_eq!(
        report["discovered_count"], 2,
        "the total must not follow the filter"
    );
    assert!(report["extensions"]
        .as_array()
        .expect("extensions")
        .is_empty());
    assert_eq!(report["filter"], "nomatch");
    let note = report["filter_note"].as_str().expect("filter_note");
    assert!(note.contains("nomatch"), "{note}");
    assert!(note.contains("2 extension"), "{note}");
    assert!(note.contains("--filter"), "{note}");

    let out = run(
        &dir,
        &["--ext-dir", "ext-root", "ext", "list", "--filter", "alpha"],
    );
    let report = assert_ok(&out, "ext list --filter with a match");
    assert_eq!(report["matched"], 1);
    assert_eq!(report["discovered_count"], 2);
    assert_eq!(report["extensions"][0]["id"], "user.alpha");
    assert!(report["filter_note"].is_null(), "{report}");

    let out = run(&dir, &["--ext-dir", "ext-root", "ext", "list"]);
    let report = assert_ok(&out, "ext list without a filter");
    assert_eq!(report["matched"], 2);
    assert_eq!(report["discovered_count"], 2);
    assert!(report["filter_note"].is_null(), "{report}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// P3 accounting on the CLI surface: `ext list` shows zero resident bytes
/// before boot, and `ext list --boot` shows the loaded Rune module's own
/// source size with no VRAM grant.
#[test]
fn ext_list_boot_reports_the_loaded_mods_resident_memory() {
    let dir = temp_dir("ext-memory");
    scaffold_rune_solver(&dir, "ext-root", "user.probe", PROBE_ANSWER);
    let module_bytes = std::fs::read(dir.join("ext-root/user.probe/mod.rn"))
        .expect("read mod.rn")
        .len() as u64;

    let out = run(&dir, &["--ext-dir", "ext-root", "ext", "list"]);
    let report = assert_ok(&out, "ext list without boot");
    assert_eq!(report["extensions"][0]["state"], "discovered");
    assert_eq!(report["extensions"][0]["memory_bytes"], 0);
    assert_eq!(report["extensions"][0]["vram_bytes"], 0);

    let out = run(&dir, &["--ext-dir", "ext-root", "ext", "list", "--boot"]);
    let report = assert_ok(&out, "ext list --boot");
    assert_eq!(report["extensions"][0]["id"], "user.probe");
    assert_eq!(report["extensions"][0]["state"], "loaded");
    assert_eq!(report["extensions"][0]["memory_bytes"], module_bytes);
    assert_eq!(report["extensions"][0]["vram_bytes"], 0);
    let _ = std::fs::remove_dir_all(&dir);
}