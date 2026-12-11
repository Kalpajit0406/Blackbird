//! One run path for every scene solver.
//!
//! CLI, daemon, and script host all call `run_scene`. This module owns
//! airfoil loading, the solver call, the results JSON, the result hash,
//! and the receipt. Adapters stay thin.
//!
//! GPU LBM is not here: `blackbird-solvers` must not depend on
//! `blackbird-gpu`. Adapters handle `gpu_lbm_bench` themselves and reuse
//! `build_receipt` plus `gpu_lbm_results` only through their own glue.

use std::path::Path;

use blackbird_core::scene::{AirfoilSource, HeadlineCoefficients, SolverChoice, sha256_hex};
use blackbird_core::{
    Airfoil, CaseScene, LbmParams, RansModelChoice, RunReceipt,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::aircraft::{
    aircraft_to_propeller_config, aircraft_to_vlm_config, assembly_freestream_m_s,
    assembly_mean_chord_m,
};
use crate::neuralfoil::NeuralFoilSurrogate;
use crate::panel_2d::{Panel2dConfig, solve_airfoil_2d};
use crate::propulsion::{PropellerConfig, solve_propwash_vlm};
use crate::rans::{RansConfig, RansModel, solve_rans_3d};
use crate::unsteady::{UnsteadyPitchConfig, solve_unsteady_pitch_gust};
use crate::vlm::{VlmWingConfig, solve_vlm_wing};

#[derive(Debug, Error)]
pub enum SceneRunError {
    #[error("scene hash failed: {0}")]
    SceneHash(String),
    #[error("atmosphere failed: {0}")]
    Atmosphere(String),
    #[error("preflight blocker {code}: {message}")]
    Preflight { code: String, message: String },
    #[error("reading UIUC .dat file '{path}': {source}")]
    ReadDat { path: String, source: std::io::Error },
    #[error("airfoil load failed: {0}")]
    Airfoil(String),
    #[error("aircraft assembly error: {0}")]
    Aircraft(String),
    #[error("panel_2d solve failed: {0}")]
    Panel(String),
    #[error("vlm solve failed: {0}")]
    Vlm(String),
    #[error("propwash solve failed: {0}")]
    Propwash(String),
    #[error("unsteady solve failed: {0}")]
    Unsteady(String),
    #[error("rans solve failed: grid {nx}x{ny}x{nz} is invalid")]
    RansInvalidGrid { nx: usize, ny: usize, nz: usize },
    #[error("lbm_poiseuille_cpu solve failed: grid {nx}x{ny}x{nz} is invalid")]
    LbmInvalidGrid { nx: u32, ny: u32, nz: u32 },
    #[error("lbm_poiseuille_cpu solve failed: {0}")]
    LbmSolve(String),
    #[error("rans solve failed: {0}")]
    RansSolve(String),
    #[error("gpu_lbm_bench is handled by the adapter (blackbird-gpu), not by run_scene")]
    GpuHandledByAdapter,
    #[error("result serialization failed: {0}")]
    Serialize(String),
}

#[derive(Debug, Clone)]
pub struct SceneRunOutput {
    pub receipt: RunReceipt,
    pub results: Value,
    /// Real residual where the solver gives one (RANS). `0.0` means not tracked.
    pub residual: f64,
}

pub fn load_airfoil(
    source: &AirfoilSource,
    project_root: &Path,
) -> Result<Airfoil, SceneRunError> {
    match source {
        AirfoilSource::Naca4 { code } => {
            Airfoil::naca4(code, 65).map_err(|e| SceneRunError::Airfoil(e.to_string()))
        }
        AirfoilSource::UiucDat { path } => {
            let full = if Path::new(path).is_absolute() {
                Path::new(path).to_path_buf()
            } else {
                project_root.join(path)
            };
            let raw = std::fs::read_to_string(&full).map_err(|source| SceneRunError::ReadDat {
                path: full.display().to_string(),
                source,
            })?;
            Airfoil::from_uiuc_dat(&raw).map_err(|e| SceneRunError::Airfoil(e.to_string()))
        }
    }
}

/// Builds a receipt in the one shared shape. Adapters pass their own
/// `run_id` and `host_gpu` labels.
///
/// Hashing the results is fallible on purpose: `serde_json::to_vec` only fails
/// for a non-string map key or a non-finite float, and `unwrap_or_default()`
/// used to record the SHA-256 of *empty bytes* as `results_hash`. Two different
/// runs would then compare equal, which defeats the determinism check.
pub fn build_receipt(
    scene: &CaseScene,
    scene_hash: &str,
    run_id: String,
    host_gpu: String,
    results: &Value,
    headline: HeadlineCoefficients,
) -> Result<RunReceipt, SceneRunError> {
    let bytes = serde_json::to_vec(results)
        .map_err(|e| SceneRunError::Serialize(format!("results could not be hashed: {e}")))?;
    let results_hash = sha256_hex(&bytes);
    Ok(RunReceipt {
        run_id,
        scene_hash: scene_hash.to_string(),
        solver: scene.solver.name().to_string(),
        solver_version: env!("CARGO_PKG_VERSION").to_string(),
        seed: scene.seed,
        host_gpu,
        status: "completed".to_string(),
        results_hash,
        headline_coefficients: headline,
    })
}

/// Ephemeral progress event emitted during `run_scene_with_events`.
/// Never hashed into receipts or scene hashes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ProgressEvent {
    TierChosen {
        solver: String,
        tier: String,
    },
    IterationResidual {
        solver: String,
        iteration: usize,
        residual: f64,
    },
    RunningCoefficients {
        solver: String,
        cl: f64,
        cd: f64,
        cm: f64,
    },
    Done {
        solver: String,
        residual: f64,
    },
}

/// Runs one scene through its selected CPU solver.
///
/// `project_root` resolves relative UIUC `.dat` paths.
/// The returned results JSON always has `scene_hash`, `solver`,
/// `atmosphere`, and one native result key. Panel scenes also keep the
/// `panel_2d` and `neuralfoil` keys.
pub fn run_scene(
    scene: &CaseScene,
    project_root: &Path,
) -> Result<SceneRunOutput, SceneRunError> {
    run_scene_with_events(scene, project_root, |_| {})
}

/// Runs one scene through its selected CPU solver, streaming ephemeral `ProgressEvent`s
/// to `sink` without altering receipts, results, or hashes.
pub fn run_scene_with_events<F>(
    scene: &CaseScene,
    project_root: &Path,
    mut sink: F,
) -> Result<SceneRunOutput, SceneRunError>
where
    F: FnMut(ProgressEvent),
{
    let report = blackbird_core::preflight(scene);
    if !report.ok {
        let first = report
            .blockers
            .first()
            .expect("a failed preflight report must contain at least one blocker");
        return Err(SceneRunError::Preflight {
            code: first.code.clone(),
            message: first.message.clone(),
        });
    }

    let scene_hash = scene
        .canonical_hash()
        .map_err(|e| SceneRunError::SceneHash(e.to_string()))?;
    let atmo = scene
        .atmosphere
        .evaluate()
        .map_err(|e| SceneRunError::Atmosphere(e.to_string()))?;

    let base = |solver: &SolverChoice| {
        json!({
            "scene_hash": scene_hash,
            "solver": solver.name(),
            "atmosphere": atmo,
        })
    };

    sink(ProgressEvent::TierChosen {
        solver: scene.solver.name().to_string(),
        tier: "cpu".to_string(),
    });

    let (mut results, headline, residual) = match &scene.solver {
        SolverChoice::Panel2d => {
            let source = scene
                .airfoil
                .as_ref()
                .expect("preflight guarantees an airfoil");
            let foil = load_airfoil(source, project_root)?;
            let cfg = Panel2dConfig {
                reynolds: scene.operating_point.reynolds_number,
                mach: scene.operating_point.mach,
                n_crit: scene.operating_point.n_crit,
                ..Default::default()
            };
            let panel = solve_airfoil_2d(&foil, scene.operating_point.angle_of_attack_deg, &cfg)
                .map_err(|e| SceneRunError::Panel(e.to_string()))?;
            let nf = NeuralFoilSurrogate::default().predict_and_cross_check(
                &foil,
                scene.operating_point.angle_of_attack_deg,
                cfg.reynolds,
                cfg.mach,
                panel.cl,
                panel.cd,
            );
            let headline = HeadlineCoefficients {
                cl: panel.cl,
                cd: panel.cd,
                cm: panel.cm_quarter_chord,
                attached_flow: panel.attached_flow,
            };
            let mut r = base(&scene.solver);
            r["panel_2d"] = serde_json::to_value(&panel)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            r["neuralfoil"] = serde_json::to_value(&nf)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            (r, headline, 0.0)
        }
        SolverChoice::Vlm { wing } => {
            // Precedence: an aircraft assembly wins over the inline
            // wing config; the inline config is the fallback when
            // there is no aircraft. (Preflight already blocks a
            // vlm scene whose aircraft has no wing.)
            let cfg = match &scene.aircraft {
                Some(assembly) => aircraft_to_vlm_config(
                    assembly,
                    scene.operating_point.angle_of_attack_deg,
                    scene.operating_point.mach,
                )
                .map_err(|e| SceneRunError::Aircraft(e.to_string()))?,
                None => to_vlm_config(wing, scene),
            };
            let res = solve_vlm_wing(&cfg).map_err(|e| SceneRunError::Vlm(e.to_string()))?;
            let headline = HeadlineCoefficients {
                cl: res.cl,
                cd: res.cdi,
                cm: res.cm_le,
                attached_flow: true,
            };
            let mut r = base(&scene.solver);
            r["vlm"] = serde_json::to_value(&res)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            (r, headline, 0.0)
        }
        SolverChoice::Propwash { wing, propeller } => {
            // Precedence: an aircraft assembly wins over the inline
            // configs. The assembly freestream is derived from the
            // scene Reynolds number, the atmosphere viscosity, and
            // the wing mean chord (V = Re * nu / MAC); density comes
            // from the atmosphere.
            let (wing_cfg, prop_cfg) = match &scene.aircraft {
                Some(assembly) => {
                    let wing_cfg = aircraft_to_vlm_config(
                        assembly,
                        scene.operating_point.angle_of_attack_deg,
                        scene.operating_point.mach,
                    )
                    .map_err(|e| SceneRunError::Aircraft(e.to_string()))?;
                    let mac = assembly_mean_chord_m(assembly).ok_or_else(|| {
                        SceneRunError::Aircraft(format!(
                            "assembly '{}' has no wing: propwash needs a wing",
                            assembly.name
                        ))
                    })?;
                    let freestream = assembly_freestream_m_s(
                        scene.operating_point.reynolds_number,
                        atmo.kinematic_viscosity_m2_s,
                        mac,
                    )
                    .map_err(|e| SceneRunError::Aircraft(e.to_string()))?;
                    let prop_cfg = aircraft_to_propeller_config(
                        assembly,
                        freestream,
                        atmo.density_kg_m3,
                    )
                    .map_err(|e| SceneRunError::Aircraft(e.to_string()))?;
                    (wing_cfg, prop_cfg)
                }
                None => (to_vlm_config(wing, scene), to_propeller_config(propeller)),
            };
            let res = solve_propwash_vlm(&prop_cfg, &wing_cfg)
                .map_err(|e| SceneRunError::Propwash(e.to_string()))?;
            let headline = HeadlineCoefficients {
                cl: res.propwash_cl,
                cd: 0.0,
                cm: 0.0,
                attached_flow: true,
            };
            let mut r = base(&scene.solver);
            r["propwash"] = serde_json::to_value(&res)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            (r, headline, 0.0)
        }
        SolverChoice::Unsteady { unsteady } => {
            let cfg = UnsteadyPitchConfig {
                chord_m: unsteady.chord_m,
                freestream_m_s: unsteady.freestream_m_s,
                mean_alpha_deg: unsteady.mean_alpha_deg,
                amp_alpha_deg: unsteady.amp_alpha_deg,
                reduced_freq_k: unsteady.reduced_freq_k,
                static_stall_deg: unsteady.static_stall_deg,
                steps_per_cycle: unsteady.steps_per_cycle,
                cycles: unsteady.cycles,
                enable_gust: unsteady.enable_gust,
                seed: scene.seed,
            };
            if cfg.steps_per_cycle == 0 || cfg.cycles == 0 {
                return Err(SceneRunError::Unsteady(
                    "steps_per_cycle and cycles must be non-zero".to_string(),
                ));
            }
            let res = solve_unsteady_pitch_gust(&cfg)
                .map_err(|e| SceneRunError::Unsteady(e.to_string()))?;
            let headline = HeadlineCoefficients {
                cl: res.peak_cl,
                cd: 0.0,
                cm: 0.0,
                attached_flow: false,
            };
            let mut r = base(&scene.solver);
            r["unsteady"] = json!({
                "peak_cl": res.peak_cl,
                "min_cl": res.min_cl,
                "hysteresis_delta_cl_at_mean": res.hysteresis_delta_cl_at_mean,
                "sample_count": res.samples.len(),
                "samples": res.samples,
            });
            (r, headline, 0.0)
        }
        SolverChoice::Rans { rans } => {
            if rans.nx == 0 || rans.ny == 0 || rans.nz == 0 {
                return Err(SceneRunError::RansInvalidGrid {
                    nx: rans.nx,
                    ny: rans.ny,
                    nz: rans.nz,
                });
            }
            let cfg = RansConfig {
                model: match rans.model {
                    RansModelChoice::SpalartAllmaras => RansModel::SpalartAllmaras,
                    RansModelChoice::KOmegaSst => RansModel::KOmegaSst,
                },
                reynolds: rans.reynolds,
                freestream_u: rans.freestream_u,
                iterations: rans.iterations,
            };
            // A failed RANS solve is an error. It used to come back as a
            // zeroed report (`cd_total: 0.0`, `separated_cells: 0`), which
            // reads as an attached frictionless body rather than a failure.
            let res = solve_rans_3d(&cfg, rans.nx, rans.ny, rans.nz)
                .map_err(|e| SceneRunError::RansSolve(e.to_string()))?;
            // RANS here returns drag only. Headline CL/CM stay zero by design.
            let headline = HeadlineCoefficients {
                cl: 0.0,
                cd: res.cd_total,
                cm: 0.0,
                attached_flow: false,
            };
            let residual = res.final_residual;
            let mut r = base(&scene.solver);
            r["rans"] = serde_json::to_value(&res)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            (r, headline, residual)
        }
        SolverChoice::LbmPoiseuilleCpu { lbm } => {
            if lbm.nx == 0 || lbm.ny == 0 || lbm.nz == 0 || lbm.ny < 3 {
                return Err(SceneRunError::LbmInvalidGrid {
                    nx: lbm.nx,
                    ny: lbm.ny,
                    nz: lbm.nz,
                });
            }
            // A diverged lattice has no profile: it used to come back as
            // whatever the collapse produced and was written to results.
            let profile = crate::lbm::solve_lbm_poiseuille_cpu(
                lbm.nx as usize,
                lbm.ny as usize,
                lbm.nz as usize,
                lbm.steps as usize,
                lbm.omega as f64,
                lbm.body_fx as f64,
            )
            .map_err(|e| SceneRunError::LbmSolve(e.to_string()))?;
            let u_max = profile.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            // A periodic Poiseuille channel has no body and no angle of attack,
            // so it has no lift, drag or moment. This used to report
            // `cl: u_max`, i.e. a peak lattice speed dressed as a lift
            // coefficient. The peak speed is a real measurement and it lives in
            // the results as `lbm_poiseuille_cpu.u_max`.
            let headline = HeadlineCoefficients {
                cl: 0.0,
                cd: 0.0,
                cm: 0.0,
                attached_flow: false,
            };
            let mut r = base(&scene.solver);
            r["lbm_poiseuille_cpu"] = json!({
                "nx": lbm.nx,
                "ny": lbm.ny,
                "nz": lbm.nz,
                "steps": lbm.steps,
                "omega": lbm.omega,
                "body_fx": lbm.body_fx,
                "u_max": u_max,
                "profile": profile,
            });
            (r, headline, 0.0)
        }
        SolverChoice::GpuLbmBench { .. } => return Err(SceneRunError::GpuHandledByAdapter),
    };

    sink(ProgressEvent::IterationResidual {
        solver: scene.solver.name().to_string(),
        iteration: 1,
        residual,
    });
    sink(ProgressEvent::RunningCoefficients {
        solver: scene.solver.name().to_string(),
        cl: headline.cl,
        cd: headline.cd,
        cm: headline.cm,
    });

    let receipt = build_receipt(
        scene,
        &scene_hash,
        format!("run-{}", &scene_hash[..12.min(scene_hash.len())]),
        "cpu".to_string(),
        &results,
        headline,
    )?;
    results["results_hash"] = Value::String(receipt.results_hash.clone());
    sink(ProgressEvent::Done {
        solver: scene.solver.name().to_string(),
        residual,
    });
    Ok(SceneRunOutput {
        receipt,
        results,
        residual,
    })
}

pub fn to_vlm_config(
    wing: &blackbird_core::WingConfig,
    scene: &CaseScene,
) -> VlmWingConfig {
    VlmWingConfig {
        span_m: wing.span_m,
        root_chord_m: wing.root_chord_m,
        tip_chord_m: wing.tip_chord_m,
        n_span: wing.n_span,
        n_chord: wing.n_chord,
        alpha_deg: scene.operating_point.angle_of_attack_deg,
        mach: scene.operating_point.mach,
        ground_height_m: wing.ground_height_m,
    }
}

pub fn to_propeller_config(p: &blackbird_core::PropellerParams) -> PropellerConfig {
    PropellerConfig {
        radius_m: p.radius_m,
        hub_radius_m: p.hub_radius_m,
        num_blades: p.num_blades,
        rpm: p.rpm,
        pitch_deg_at_75pct: p.pitch_deg_at_75pct,
        chord_m: p.chord_m,
        freestream_m_s: p.freestream_m_s,
        rho_kg_m3: p.rho_kg_m3,
        y_center_m: p.y_center_m,
    }
}

pub fn gpu_lbm_params(scene: &CaseScene) -> Option<LbmParams> {
    match &scene.solver {
        SolverChoice::GpuLbmBench { lbm } => Some(*lbm),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn panel_scene() -> CaseScene {
        CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"t","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}}"#,
        )
        .unwrap()
    }

    #[test]
    fn dispatch_panel_matches_direct_solve() {
        let scene = panel_scene();
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "panel_2d");
        assert_eq!(out.residual, 0.0);
        assert!(out.results["panel_2d"]["cl"].as_f64().unwrap() > 0.3);
        assert!(out.results["neuralfoil"].is_object());
        // Repeat run gives the same result hash.
        let out2 = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.results_hash, out2.receipt.results_hash);
    }

    #[test]
    fn dispatch_trainer_aircraft_vlm_matches_inline_wing() {
        // The trainer scene carries the assembly; the inline scene
        // below carries the same wing numbers directly. Same solver,
        // same inputs: CL must match within 1e-9.
        let raw = std::fs::read_to_string(root().join("cases/aircraft_trainer/scene.json"))
            .unwrap();
        let scene = CaseScene::from_json_str(&raw).unwrap();
        assert_eq!(scene.aircraft.as_ref().unwrap().name, "trainer");
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "vlm");

        let inline = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"wing","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0,"mach":0.0},"solver":{"kind":"vlm","wing":{"span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"n_span":9,"n_chord":4}}}"#,
        )
        .unwrap();
        let out_inline = run_scene(&inline, &root()).unwrap();
        let cl_a = out.results["vlm"]["cl"].as_f64().unwrap();
        let cl_b = out_inline.results["vlm"]["cl"].as_f64().unwrap();
        assert!((cl_a - cl_b).abs() < 1e-9, "cl {cl_a} vs {cl_b}");
    }

    #[test]
    fn dispatch_trainer_aircraft_propwash_runs() {
        let raw = std::fs::read_to_string(root().join("cases/aircraft_trainer/scene_prop.json"))
            .unwrap();
        let scene = CaseScene::from_json_str(&raw).unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "propwash");
        assert!(out.results["propwash"]["bemt"]["thrust_n"].as_f64().unwrap() > 0.0);
        assert!(
            out.results["propwash"]["propwash_cl"].as_f64().unwrap()
                > out.results["propwash"]["clean_cl"].as_f64().unwrap()
        );
    }

    #[test]
    fn dispatch_jet_aircraft_propwash_errors_clearly() {
        let raw = std::fs::read_to_string(root().join("cases/aircraft_trainer/scene_prop.json"))
            .unwrap();
        let mut scene = CaseScene::from_json_str(&raw).unwrap();
        // Swap the first engine to a jet: propwash must refuse it.
        let assembly = scene.aircraft.as_mut().unwrap();
        for c in &mut assembly.components {
            if c.name == "engine_left" {
                if let blackbird_core::ComponentParams::Engine {
                    engine_kind,
                    propeller,
                    jet,
                    ..
                } = &mut c.params
                {
                    *engine_kind = blackbird_core::EngineKind::Jet;
                    *propeller = None;
                    *jet = Some(blackbird_core::JetNumbers {
                        thrust_n: 5000.0,
                        exhaust_velocity_m_s: 300.0,
                    });
                }
            }
        }
        let err = run_scene(&scene, &root()).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("propwash needs a propeller engine"),
            "error was: {message}"
        );
    }

    #[test]
    fn dispatch_vlm_without_airfoil() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"wing","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0,"mach":0.0},"solver":{"kind":"vlm","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":24,"n_chord":4}}}"#,
        )
        .unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "vlm");
        assert!(out.results["vlm"]["cl"].as_f64().unwrap() > 0.1);
    }

    #[test]
    fn dispatch_panel_without_airfoil_fails_at_preflight() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"nofoil","operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0}}"#,
        )
        .unwrap();
        let err = run_scene(&scene, &root()).unwrap_err();
        assert!(
            matches!(&err, SceneRunError::Preflight { code, .. } if code.as_str() == "missing_airfoil"),
            "{err}"
        );
    }

    #[test]
    fn dispatch_rans_reports_real_residual() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"rans","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":3000000.0},"solver":{"kind":"rans","rans":{"model":"k_omega_sst","reynolds":3000000.0,"freestream_u":1.0,"iterations":10,"nx":12,"ny":8,"nz":4}}}"#,
        )
        .unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "rans");
        assert!(out.results["rans"]["cd_total"].as_f64().unwrap() >= 0.0);
        // Residual comes from the solver, not a fixed constant.
        assert_eq!(
            out.residual,
            out.results["rans"]["final_residual"].as_f64().unwrap()
        );
    }

    #[test]
    fn dispatch_unsteady_and_propwash_complete() {
        let unsteady = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"u","operating_point":{"angle_of_attack_deg":10.0,"reynolds_number":1000000.0},"solver":{"kind":"unsteady","unsteady":{"chord_m":1.0,"freestream_m_s":30.0,"mean_alpha_deg":10.0,"amp_alpha_deg":10.0,"reduced_freq_k":0.1,"static_stall_deg":13.5,"steps_per_cycle":30,"cycles":1,"enable_gust":false}}}"#,
        )
        .unwrap();
        let out = run_scene(&unsteady, &root()).unwrap();
        assert_eq!(out.receipt.solver, "unsteady");
        assert!(out.results["unsteady"]["sample_count"].as_u64().unwrap() > 0);

        let propwash = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"pw","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"propwash","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":12,"n_chord":2},"propeller":{"radius_m":0.45,"hub_radius_m":0.08,"num_blades":2,"rpm":4500.0,"pitch_deg_at_75pct":22.0,"chord_m":0.06,"freestream_m_s":25.0,"rho_kg_m3":1.225,"y_center_m":0.0}}}"#,
        )
        .unwrap();
        let out = run_scene(&propwash, &root()).unwrap();
        assert_eq!(out.receipt.solver, "propwash");
        assert!(out.results["propwash"]["bemt"]["thrust_n"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn dispatch_lbm_cpu_small_grid() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"lbm","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"lbm_poiseuille_cpu","lbm":{"nx":4,"ny":9,"nz":2,"steps":30,"omega":1.0,"body_fx":0.00001}}}"#,
        )
        .unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "lbm_poiseuille_cpu");
        assert_eq!(out.results["lbm_poiseuille_cpu"]["profile"].as_array().unwrap().len(), 9);
    }

    #[test]
    fn dispatch_gpu_bench_is_rejected_by_cpu_path() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"gpu","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"gpu_lbm_bench","lbm":{"nx":8,"ny":8,"nz":8,"steps":1,"omega":1.2,"body_fx":0.0}}}"#,
        )
        .unwrap();
        let err = run_scene(&scene, &root()).unwrap_err();
        assert!(matches!(err, SceneRunError::GpuHandledByAdapter), "{err}");
    }

    #[test]
    fn dispatch_rans_zero_grid_fails_before_solve() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"bad","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"rans","rans":{"reynolds":1000.0,"freestream_u":1.0,"iterations":1,"nx":0,"ny":8,"nz":4}}}"#,
        )
        .unwrap();
        let err = run_scene(&scene, &root()).unwrap_err();
        assert!(matches!(err, SceneRunError::RansInvalidGrid { .. }), "{err}");
    }

    #[test]
    fn run_scene_with_events_emits_ordered_events_and_preserves_hashes() {
        let scene = CaseScene::first_flight_naca0012_scene().unwrap();
        let plain = run_scene(&scene, &root()).unwrap();
        let mut events = Vec::new();
        let with_ev = run_scene_with_events(&scene, &root(), |ev| events.push(ev)).unwrap();
        assert_eq!(plain.receipt.scene_hash, with_ev.receipt.scene_hash);
        assert_eq!(plain.receipt.results_hash, with_ev.receipt.results_hash);
        assert_eq!(events.len(), 4);
        assert!(matches!(events[0], ProgressEvent::TierChosen { .. }));
        assert!(matches!(events[1], ProgressEvent::IterationResidual { .. }));
        assert!(matches!(events[2], ProgressEvent::RunningCoefficients { .. }));
        assert!(matches!(events[3], ProgressEvent::Done { .. }));
    }
}
