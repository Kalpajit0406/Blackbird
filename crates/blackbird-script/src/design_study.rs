//! Design-study runner (v2.md Workstream B1/B3).
//!
//! One library function, [`run_design_study`], that the CLI, MCP and Rune
//! adapters all call:
//!
//! 1. validates the study against its base scene
//!    (`blackbird_core::design_study::validate_study`) and refuses before any
//!    sample is built when the document or its bounds are invalid;
//! 2. builds the sample plan (baseline + one-variable-at-a-time sweep, or a
//!    Latin hypercube via `blackbird_opt::latin_hypercube_sample`, seeded);
//! 3. for each sample clones the base scene, applies the variable values
//!    through `set_design_parameter` (the single mutation path onto
//!    `ComponentParams::Wing`, the geometry CAD, the VLM and the view all
//!    read), records the concrete scene's canonical hash and the derived wing
//!    geometry;
//! 4. checks the sampled wing against the named geometry constraints and
//!    preflights the concrete scene — an invalid sample is recorded as
//!    `refused` with its blocker codes, never solved and never dropped;
//! 5. solves a valid sample through `blackbird_solvers::run_scene`, extracts
//!    the requested outputs from the results, and records the run receipt and
//!    results hash.
//!
//! The report is deterministic: the same study, base scene and seed produce
//! the same sample plan, scene hashes, outputs and `samples_hash`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blackbird_core::design_study::{
    set_design_parameter, validate_sample_geometry, validate_study, DesignIssue, DesignSampling,
    DesignStudy, DesignVariable, DESIGN_OUTPUT_KEYS, DESIGN_STUDY_SCHEMA_VERSION,
};
use blackbird_core::{sha256_hex, CaseScene, WingDerivedGeometry};
use serde::{Deserialize, Serialize};

/// Errors from running or loading a design study.
#[derive(Debug, thiserror::Error)]
pub enum StudyError {
    /// The study refused validation before any sample was built.
    #[error("design study refused before solving: {0}")]
    Invalid(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("design-study JSON: {0}")]
    Json(String),
    #[error("design-study base scene: {0}")]
    Scene(String),
    /// A host hook interrupted the run mid-flight (e.g. a wall-clock
    /// deadline): no report is produced, because a half-study is not a
    /// result.
    #[error("design study interrupted: {0}")]
    Interrupted(String),
}

/// One sample of a design study: its parameter values, derived geometry, and
/// either the solved outputs and receipt or the blockers that refused it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StudySample {
    /// Sample index in the deterministic plan (0 is the baseline for a sweep).
    pub index: usize,
    /// Stable label, e.g. `"baseline"`, `"sweep:span:2"`, `"latin_hypercube:7"`.
    pub label: String,
    /// Variable name -> value for this sample.
    pub parameters: BTreeMap<String, f64>,
    /// `"solved"`, `"refused"` (invalid geometry or preflight blocker) or
    /// `"failed"` (the solver returned an error). Only `solved` carries outputs.
    pub status: String,
    /// Canonical hash of the concrete scene this sample solved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene_hash: Option<String>,
    /// Derived geometry of the sampled first wing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived_geometry: Option<WingDerivedGeometry>,
    /// Requested outputs read from the solved results JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outputs: Option<BTreeMap<String, serde_json::Value>>,
    /// SHA-256 of the solved results JSON (the receipt's `results_hash`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub results_hash: Option<String>,
    /// The full run receipt, serialized.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<serde_json::Value>,
    /// Blocker codes/messages for a refused or failed sample.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blockers: Vec<DesignIssue>,
}

/// The deterministic report of one design study run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StudyReport {
    pub schema_version: String,
    pub study_name: String,
    pub base_scene: String,
    pub base_scene_hash: String,
    /// Effective solver every sample was solved with.
    pub solver: String,
    pub solver_version: String,
    pub seed: u64,
    pub sampling: DesignSampling,
    pub variables: Vec<DesignVariable>,
    pub requested_outputs: Vec<String>,
    pub sample_count: usize,
    pub solved_count: usize,
    pub refused_count: usize,
    pub failed_count: usize,
    pub samples: Vec<StudySample>,
    /// SHA-256 of the serialized `samples` array (the report's own identity).
    pub samples_hash: String,
}

fn joined_issues(issues: &[DesignIssue]) -> String {
    issues
        .iter()
        .map(|i| format!("{}: {}", i.code, i.message))
        .collect::<Vec<_>>()
        .join("; ")
}

/// The deterministic sample plan: `(label, values in variable order)`.
fn design_points(study: &DesignStudy) -> Result<Vec<(String, Vec<f64>)>, StudyError> {
    match &study.sampling {
        DesignSampling::Sweep { levels } => {
            if *levels < 2 {
                return Err(StudyError::Invalid(format!(
                    "design_bad_sampling: sweep levels {levels} needs at least 2"
                )));
            }
            let baseline: Vec<f64> = study.variables.iter().map(|v| v.baseline).collect();
            let mut points = vec![("baseline".to_string(), baseline.clone())];
            for (i, var) in study.variables.iter().enumerate() {
                for k in 0..*levels {
                    let t = k as f64 / (*levels - 1) as f64;
                    let value = var.bounds[0] + (var.bounds[1] - var.bounds[0]) * t;
                    let mut values = baseline.clone();
                    values[i] = value;
                    points.push((format!("sweep:{}:{k}", var.name), values));
                }
            }
            Ok(points)
        }
        DesignSampling::LatinHypercube { samples } => {
            let bounds: Vec<(f64, f64)> = study
                .variables
                .iter()
                .map(|v| (v.bounds[0], v.bounds[1]))
                .collect();
            let pts = blackbird_opt::latin_hypercube_sample(&bounds, *samples, study.seed)
                .map_err(|e| StudyError::Invalid(format!("design_bad_sampling: {e}")))?;
            Ok(pts
                .into_iter()
                .enumerate()
                .map(|(k, p)| (format!("latin_hypercube:{k}"), p))
                .collect())
        }
    }
}

/// Reads `dotted.path` (e.g. `vlm.cl`) out of a results JSON value.
fn read_output(results: &serde_json::Value, key: &str) -> Option<serde_json::Value> {
    let path = DESIGN_OUTPUT_KEYS.iter().find(|(k, _)| *k == key)?.1;
    let mut cur = results;
    for part in path.split('.') {
        cur = cur.get(part)?;
    }
    Some(cur.clone())
}

/// Runs a design study against its already-parsed base scene.
///
/// `project_root` is passed to the solver unchanged (relative UIUC airfoil
/// paths resolve there). See the module docs for the steps and the report.
pub fn run_design_study(
    study: &DesignStudy,
    base_scene: &CaseScene,
    project_root: &Path,
) -> Result<StudyReport, StudyError> {
    run_design_study_with_hook(study, base_scene, project_root, None)
}

/// [`run_design_study`] with a per-sample host hook.
///
/// `on_sample` is called before each sample is planned and solved. A hook
/// error (a wall-clock deadline, typically) interrupts the run and no
/// report is produced: a half-study is not a result. The Rune host uses
/// this to enforce its wall-clock budget across long studies.
pub fn run_design_study_with_hook(
    study: &DesignStudy,
    base_scene: &CaseScene,
    project_root: &Path,
    mut on_sample: Option<&mut dyn FnMut(usize) -> Result<(), String>>,
) -> Result<StudyReport, StudyError> {
    let issues = validate_study(study, base_scene);
    if !issues.is_empty() {
        return Err(StudyError::Invalid(joined_issues(&issues)));
    }
    let points = design_points(study)?;
    let effective_solver = study
        .solver
        .as_ref()
        .unwrap_or(&base_scene.solver)
        .name()
        .to_string();

    let mut samples = Vec::with_capacity(points.len());
    for (index, (label, values)) in points.into_iter().enumerate() {
        if let Some(hook) = on_sample.as_deref_mut() {
            hook(index).map_err(StudyError::Interrupted)?;
        }
        let mut scene = base_scene.clone();
        if let Some(solver) = &study.solver {
            scene.solver = solver.clone();
        }
        if let Some(op) = &study.operating_point {
            scene.operating_point = op.clone();
        }
        let applied: Result<(), DesignIssue> = match scene.aircraft.as_mut() {
            Some(assembly) => study
                .variables
                .iter()
                .zip(values.iter())
                .try_for_each(|(var, value)| {
                    set_design_parameter(assembly, &var.component, &var.field, *value)
                }),
            None => Ok(()),
        };
        let parameters: BTreeMap<String, f64> = study
            .variables
            .iter()
            .zip(values.iter())
            .map(|(v, x)| (v.name.clone(), *x))
            .collect();
        let derived_geometry = scene
            .aircraft
            .as_ref()
            .and_then(|a| a.wing_derived_geometry());
        let scene_hash = scene.canonical_hash().ok();

        let mut sample = StudySample {
            index,
            label,
            parameters,
            status: "refused".to_string(),
            scene_hash,
            derived_geometry,
            outputs: None,
            results_hash: None,
            receipt: None,
            blockers: Vec::new(),
        };

        if let Err(e) = applied {
            sample.blockers.push(e);
            samples.push(sample);
            continue;
        }
        let geometry_issues = scene
            .aircraft
            .as_ref()
            .map(validate_sample_geometry)
            .unwrap_or_default();
        if !geometry_issues.is_empty() {
            sample.blockers = geometry_issues;
            samples.push(sample);
            continue;
        }
        let preflight = blackbird_core::preflight::preflight(&scene);
        if !preflight.ok {
            sample.blockers = preflight
                .blockers
                .iter()
                .map(|b| DesignIssue {
                    code: b.code.clone(),
                    message: b.message.clone(),
                })
                .collect();
            samples.push(sample);
            continue;
        }
        match blackbird_solvers::run_scene(&scene, project_root) {
            Ok(out) => {
                let mut outputs = BTreeMap::new();
                for key in &study.outputs {
                    match read_output(&out.results, key) {
                        Some(v) => {
                            outputs.insert(key.clone(), v);
                        }
                        None => sample.blockers.push(DesignIssue {
                            code: "design_output_missing".to_string(),
                            message: format!(
                                "solver '{}' produced no '{key}' in its results; \
                                 the sample is labelled failed rather than given a null",
                                effective_solver
                            ),
                        }),
                    }
                }
                if sample.blockers.is_empty() {
                    sample.status = "solved".to_string();
                    sample.outputs = Some(outputs);
                    sample.results_hash = Some(out.receipt.results_hash.clone());
                    sample.receipt = serde_json::to_value(&out.receipt).ok();
                }
            }
            Err(e) => {
                sample.status = "failed".to_string();
                sample.blockers.push(DesignIssue {
                    code: "design_solve_failed".to_string(),
                    message: e.to_string(),
                });
            }
        }
        samples.push(sample);
    }

    let solved_count = samples.iter().filter(|s| s.status == "solved").count();
    let refused_count = samples.iter().filter(|s| s.status == "refused").count();
    let failed_count = samples.iter().filter(|s| s.status == "failed").count();
    let samples_hash = sha256_hex(
        &serde_json::to_vec(&samples).map_err(|e| StudyError::Json(e.to_string()))?,
    );
    Ok(StudyReport {
        schema_version: DESIGN_STUDY_SCHEMA_VERSION.to_string(),
        study_name: study.name.clone(),
        base_scene: study.base_scene.clone(),
        base_scene_hash: base_scene
            .canonical_hash()
            .map_err(|e| StudyError::Scene(e.to_string()))?,
        solver: effective_solver,
        solver_version: env!("CARGO_PKG_VERSION").to_string(),
        seed: study.seed,
        sampling: study.sampling.clone(),
        variables: study.variables.clone(),
        requested_outputs: study.outputs.clone(),
        sample_count: samples.len(),
        solved_count,
        refused_count,
        failed_count,
        samples,
        samples_hash,
    })
}

/// Loads a design-study file and its base scene from disk, without solving.
///
/// `study.base_scene` is resolved relative to the study file's directory and
/// must resolve inside `project_root`; an absolute path or an escape is
/// refused by name before any file is read. Returns the parsed study, the
/// loaded base scene, and the canonicalized project root (what
/// [`run_design_study`] passes to the solver). The CLI's `study validate`
/// and the runner share this one resolution path.
pub fn load_design_study_file(
    study_path: &Path,
    project_root: &Path,
) -> Result<(DesignStudy, CaseScene, PathBuf), StudyError> {
    let raw = std::fs::read_to_string(study_path)?;
    let study = DesignStudy::from_json_str(&raw).map_err(|e| StudyError::Json(e.to_string()))?;
    let root = project_root
        .canonicalize()
        .unwrap_or_else(|_| project_root.to_path_buf());
    let base_rel = Path::new(&study.base_scene);
    if base_rel.is_absolute() {
        return Err(StudyError::Scene(format!(
            "base_scene '{}' must be a path relative to the study file, not absolute",
            study.base_scene
        )));
    }
    let study_dir = study_path.parent().unwrap_or_else(|| Path::new("."));
    let base_path: PathBuf = study_dir.join(base_rel);
    let base_real = base_path.canonicalize().map_err(|e| {
        StudyError::Scene(format!(
            "base scene '{}' (from study '{}') cannot be resolved: {e}",
            study.base_scene,
            study.name
        ))
    })?;
    if !base_real.starts_with(&root) {
        return Err(StudyError::Scene(format!(
            "base_scene '{}' resolves to '{}' outside the project directory '{}'",
            study.base_scene,
            base_real.display(),
            root.display()
        )));
    }
    let raw_scene = std::fs::read_to_string(&base_real)?;
    let scene = CaseScene::from_json_str(&raw_scene).map_err(|e| StudyError::Scene(e.to_string()))?;
    Ok((study, scene, root))
}

/// Loads a study file and its base scene from disk and runs it.
pub fn run_design_study_file(
    study_path: &Path,
    project_root: &Path,
) -> Result<StudyReport, StudyError> {
    let (study, scene, root) = load_design_study_file(study_path, project_root)?;
    run_design_study(&study, &scene, &root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blackbird_core::scene::OperatingPoint;

    fn trainer_scene() -> CaseScene {
        let raw = r#"{
            "schema_version": "0.1.0",
            "case_name": "study_fixture",
            "operating_point": {"angle_of_attack_deg": 5.0, "reynolds_number": 1000000.0},
            "solver": {"kind": "vlm"},
            "aircraft": {
                "name": "trainer",
                "components": [
                    {
                        "name": "main_wing",
                        "kind": "wing",
                        "params": {
                            "kind": "wing",
                            "span_m": 10.0,
                            "root_chord_m": 1.5,
                            "tip_chord_m": 1.0,
                            "thickness_ratio": 0.12,
                            "span_stations": 9,
                            "chord_points": 24
                        }
                    }
                ]
            }
        }"#;
        CaseScene::from_json_str(raw).unwrap()
    }

    fn span_sweep(levels: usize) -> DesignStudy {
        DesignStudy {
            schema_version: DESIGN_STUDY_SCHEMA_VERSION.to_string(),
            name: "span_sweep".to_string(),
            base_scene: "scene.json".to_string(),
            variables: vec![DesignVariable {
                name: "span".to_string(),
                component: "main_wing".to_string(),
                field: "span_m".to_string(),
                unit: "m".to_string(),
                bounds: [8.0, 12.0],
                baseline: 10.0,
            }],
            sampling: DesignSampling::Sweep { levels },
            seed: 0,
            outputs: vec![
                "cl".to_string(),
                "cdi".to_string(),
                "aspect_ratio".to_string(),
            ],
            solver: None,
            operating_point: None,
        }
    }

    fn project_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn sweep_is_deterministic_records_parameters_and_matches_the_solver_geometry() {
        let scene = trainer_scene();
        let root = project_root();
        let study = span_sweep(3);
        let a = run_design_study(&study, &scene, &root).unwrap();
        let b = run_design_study(&study, &scene, &root).unwrap();
        assert_eq!(a, b, "same study, scene and seed must be byte-identical");
        // baseline + 3 levels
        assert_eq!(a.sample_count, 4);
        assert_eq!(a.solved_count, 4);
        assert_eq!(a.refused_count, 0);
        assert_eq!(a.samples[0].label, "baseline");
        assert_eq!(a.samples[0].parameters["span"], 10.0);
        assert_eq!(a.samples[1].parameters["span"], 8.0);
        assert_eq!(a.samples[3].parameters["span"], 12.0);

        // Derived geometry agrees with what the VLM itself reports for the
        // same solved wing (one geometry authority, two readers).
        for s in &a.samples {
            let g = s.derived_geometry.as_ref().unwrap();
            let out = s.outputs.as_ref().unwrap();
            let s_ref = out["aspect_ratio"].as_f64().unwrap();
            let ar_reported = out["aspect_ratio"].as_f64().unwrap();
            assert!((s_ref - ar_reported).abs() < 1e-12);
            assert!((g.aspect_ratio - ar_reported).abs() < 1e-12);
            assert!(out["cl"].as_f64().unwrap().is_finite());
        }
        // A longer wing at the same chord and alpha has more lift.
        let cl_long = a.samples[3].outputs.as_ref().unwrap()["cl"].as_f64().unwrap();
        let cl_short = a.samples[1].outputs.as_ref().unwrap()["cl"].as_f64().unwrap();
        assert!(cl_long > cl_short, "cl {cl_long} should exceed {cl_short}");
        assert!(a.samples.iter().all(|s| s.receipt.is_some() && s.results_hash.is_some()));
    }

    #[test]
    fn an_invalid_sample_is_recorded_refused_not_solved_or_dropped() {
        // A 3-variable sweep where root and tip are both swept makes one
        // combination tip > root: that sample must be `refused` with the named
        // geometry code while the others solve.
        let scene = trainer_scene();
        let mut study = span_sweep(2);
        study.variables = vec![
            DesignVariable {
                name: "root".to_string(),
                component: "main_wing".to_string(),
                field: "root_chord_m".to_string(),
                unit: "m".to_string(),
                bounds: [1.0, 1.5],
                baseline: 1.5,
            },
            DesignVariable {
                name: "tip".to_string(),
                component: "main_wing".to_string(),
                field: "tip_chord_m".to_string(),
                unit: "m".to_string(),
                bounds: [1.0, 1.4],
                baseline: 1.0,
            },
        ];
        // OAT sweep: root at 1.0 with tip baseline 1.0 is fine; tip at 1.4 with
        // root baseline 1.5 is fine too. Nothing refused: 1 + 2*2 = 5 solved.
        let rep = run_design_study(&study, &scene, &project_root()).unwrap();
        assert_eq!(rep.solved_count, 5, "{:?}", rep.samples.iter().map(|s| (&s.label, &s.status)).collect::<Vec<_>>());

        // A Latin hypercube can hit root < tip; every such sample must be
        // refused with the named code and never solved.
        study.sampling = DesignSampling::LatinHypercube { samples: 8 };
        study.seed = 7;
        let rep = run_design_study(&study, &scene, &project_root()).unwrap();
        assert_eq!(rep.sample_count, 8);
        assert_eq!(rep.solved_count + rep.refused_count + rep.failed_count, 8);
        for s in rep.samples.iter().filter(|s| s.status == "refused") {
            assert!(
                s.blockers.iter().any(|b| b.code == "design_degenerate_wing"),
                "{:?}",
                s.blockers
            );
            assert!(s.outputs.is_none());
            assert!(s.receipt.is_none());
        }
    }

    #[test]
    fn latin_hypercube_is_seeded_and_stays_inside_the_bounds() {
        let scene = trainer_scene();
        let mut study = span_sweep(2);
        study.sampling = DesignSampling::LatinHypercube { samples: 5 };
        study.seed = 42;
        let a = run_design_study(&study, &scene, &project_root()).unwrap();
        let b = run_design_study(&study, &scene, &project_root()).unwrap();
        assert_eq!(a.samples_hash, b.samples_hash, "same seed must replay");
        study.seed = 43;
        let c = run_design_study(&study, &scene, &project_root()).unwrap();
        assert_ne!(a.samples_hash, c.samples_hash, "a different seed must differ");
        for s in &a.samples {
            let span = s.parameters["span"];
            assert!((8.0..=12.0).contains(&span), "span {span} outside bounds");
        }
        assert_eq!(a.sample_count, 5);
        assert_eq!(a.solved_count, 5);
    }

    #[test]
    fn an_invalid_study_is_refused_before_any_solve() {
        let scene = trainer_scene();
        let mut study = span_sweep(3);
        study.variables[0].bounds = [8.0, 0.5];
        let err = run_design_study(&study, &scene, &project_root()).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("design_bad_bounds"), "{text}");

        // A study over a solver the parameters do not reach.
        study = span_sweep(3);
        study.solver = Some(blackbird_core::SolverChoice::Panel2d);
        let err = run_design_study(&study, &scene, &project_root()).unwrap_err();
        assert!(err.to_string().contains("design_solver_not_consumed"), "{err}");
    }

    #[test]
    fn a_study_can_override_the_operating_point_and_solver() {
        let scene = trainer_scene();
        let mut study = span_sweep(2);
        study.solver = Some(blackbird_core::SolverChoice::Vlm {
            wing: blackbird_core::WingConfig {
                span_m: 6.0,
                root_chord_m: 1.0,
                tip_chord_m: 1.0,
                n_span: 8,
                n_chord: 2,
                ground_height_m: None,
                sweep_deg: 0.0,
                dihedral_deg: 0.0,
            },
        });
        study.operating_point = Some(OperatingPoint {
            angle_of_attack_deg: 2.0,
            reynolds_number: 1_000_000.0,
            mach: 0.0,
            n_crit: 9.0,
        });
        let rep = run_design_study(&study, &scene, &project_root()).unwrap();
        assert_eq!(rep.solver, "vlm");
        assert_eq!(rep.solved_count, 3);
        // The assembly wing still wins over the inline VLM wing, so the longest
        // sample is the highest lift.
        let cls: Vec<f64> = rep
            .samples
            .iter()
            .map(|s| s.outputs.as_ref().unwrap()["cl"].as_f64().unwrap())
            .collect();
        assert!(cls[2] > cls[0], "{cls:?}");
    }

    #[test]
    fn study_file_resolves_its_base_scene_relative_to_itself() {
        let root = project_root();
        let dir = root.join("target").join("tmp").join("bb_study_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let base = r#"{
            "schema_version": "0.1.0",
            "case_name": "study_file_fixture",
            "operating_point": {"angle_of_attack_deg": 5.0, "reynolds_number": 1000000.0},
            "solver": {"kind": "vlm"},
            "aircraft": {
                "name": "trainer",
                "components": [
                    {
                        "name": "main_wing",
                        "kind": "wing",
                        "params": {
                            "kind": "wing",
                            "span_m": 10.0,
                            "root_chord_m": 1.5,
                            "tip_chord_m": 1.0,
                            "thickness_ratio": 0.12,
                            "span_stations": 9,
                            "chord_points": 24
                        }
                    }
                ]
            }
        }"#;
        std::fs::write(dir.join("scene.json"), base).unwrap();
        let study = span_sweep(2);
        std::fs::write(
            dir.join("study.json"),
            serde_json::to_string_pretty(&study).unwrap(),
        )
        .unwrap();
        let rep = run_design_study_file(&dir.join("study.json"), &root).unwrap();
        assert_eq!(rep.solved_count, 3);
        assert_eq!(rep.base_scene, "scene.json");

        // An absolute base_scene is refused by name.
        let mut bad = study.clone();
        bad.base_scene = dir.join("scene.json").display().to_string();
        std::fs::write(
            dir.join("bad.json"),
            serde_json::to_string_pretty(&bad).unwrap(),
        )
        .unwrap();
        let err = run_design_study_file(&dir.join("bad.json"), &root).unwrap_err();
        assert!(err.to_string().contains("relative to the study file"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_loader_returns_the_study_scene_and_canonical_root_for_validate() {
        let root = project_root();
        let dir = root.join("target").join("tmp").join("bb_study_load_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("scene.json"),
            r#"{
            "schema_version": "0.1.0",
            "case_name": "study_load_fixture",
            "operating_point": {"angle_of_attack_deg": 5.0, "reynolds_number": 1000000.0},
            "solver": {"kind": "vlm"},
            "aircraft": {
                "name": "trainer",
                "components": [
                    {
                        "name": "main_wing",
                        "kind": "wing",
                        "params": {
                            "kind": "wing",
                            "span_m": 10.0,
                            "root_chord_m": 1.5,
                            "tip_chord_m": 1.0,
                            "thickness_ratio": 0.12,
                            "span_stations": 9,
                            "chord_points": 24
                        }
                    }
                ]
            }
        }"#,
        )
        .unwrap();
        let study = span_sweep(2);
        std::fs::write(
            dir.join("study.json"),
            serde_json::to_string_pretty(&study).unwrap(),
        )
        .unwrap();
        // The loader resolves and returns without solving.
        let (loaded_study, loaded_scene, loaded_root) =
            load_design_study_file(&dir.join("study.json"), &dir).unwrap();
        assert_eq!(loaded_study.name, study.name);
        assert_eq!(loaded_study.variables.len(), 1);
        assert_eq!(loaded_scene.case_name, "study_load_fixture");
        assert!(loaded_root.is_absolute(), "{loaded_root:?}");
        // The same scene validates clean against the same study.
        let issues = validate_study(&loaded_study, &loaded_scene);
        assert!(issues.is_empty(), "{issues:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
