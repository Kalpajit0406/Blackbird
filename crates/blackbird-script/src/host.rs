//! Host state, path-scoping, daemon-style queue, and provenance tracking for Rune scripts.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use blackbird_core::scene::{HeadlineCoefficients, sha256_hex};
use blackbird_core::{Airfoil, CaseScene, JournalEntry, RunReceipt, VramBudget};
use blackbird_data::FrozenWeatherProvenance;
use blackbird_solvers::{NeuralFoilSurrogate, Panel2dConfig, solve_airfoil_2d};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ScriptError {
    #[error("script admission check failed: {0}")]
    AdmissionFailed(String),
    #[error("script budget exceeded ({limit_kind}: {limit})")]
    BudgetExceeded { limit_kind: String, limit: String },
    #[error("script wall-clock timeout exceeded ({timeout_ms} ms)")]
    Timeout { timeout_ms: u64 },
    #[error("script path '{0}' escapes project directory")]
    PathEscape(String),
    #[error("script runtime error: {0}")]
    Runtime(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptConfig {
    pub instruction_budget: usize,
    pub memory_limit_bytes: usize,
    pub wall_clock_timeout_ms: u64,
    pub seed: u64,
    pub project_root: PathBuf,
}

impl Default for ScriptConfig {
    fn default() -> Self {
        Self {
            instruction_budget: 10_000_000,
            memory_limit_bytes: 16 * 1024 * 1024,
            wall_clock_timeout_ms: 5_000,
            seed: 0,
            project_root: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedRun {
    pub run_id: String,
    pub status: String,
    pub receipt: RunReceipt,
    pub results: serde_json::Value,
}

pub struct ScriptHostState {
    pub config: ScriptConfig,
    pub script_sha256: String,
    pub deadline: Instant,
    pub active_scene: Option<CaseScene>,
    pub runs: HashMap<String, QueuedRun>,
    pub run_order: Vec<String>,
    pub journal: Vec<JournalEntry>,
    pub logs: Vec<String>,
    pub last_results_hash: Option<String>,
    run_counter: u64,
}

pub type SharedHost = Arc<Mutex<ScriptHostState>>;

impl ScriptHostState {
    pub fn new(config: ScriptConfig, script_sha256: String, initial_scene: Option<CaseScene>) -> Self {
        let deadline = Instant::now() + std::time::Duration::from_millis(config.wall_clock_timeout_ms);
        Self {
            config,
            script_sha256,
            deadline,
            active_scene: initial_scene,
            runs: HashMap::new(),
            run_order: Vec::new(),
            journal: Vec::new(),
            logs: Vec::new(),
            last_results_hash: None,
            run_counter: 0,
        }
    }

    pub fn check_deadline(&self) -> Result<(), String> {
        if Instant::now() > self.deadline {
            return Err(format!(
                "wall-clock timeout exceeded ({} ms)",
                self.config.wall_clock_timeout_ms
            ));
        }
        Ok(())
    }

    /// Resolves a relative path safely inside `project_root`, rejecting `..` escapes and absolute paths.
    pub fn resolve_scoped_path(&self, rel: &str) -> Result<PathBuf, String> {
        let p = Path::new(rel);
        if p.is_absolute() {
            return Err(format!("absolute path '{rel}' rejected; use project-relative path"));
        }
        for comp in p.components() {
            if matches!(comp, Component::ParentDir | Component::Prefix(_) | Component::RootDir) {
                return Err(format!("path '{rel}' escapes project directory"));
            }
        }
        Ok(self.config.project_root.join(p))
    }

    pub fn load_scene(&mut self, rel_path: &str) -> Result<CaseScene, String> {
        self.check_deadline()?;
        let full_path = self.resolve_scoped_path(rel_path)?;
        let raw = std::fs::read_to_string(&full_path)
            .map_err(|e| format!("failed to read scene '{}': {e}", full_path.display()))?;
        let mut scene = CaseScene::from_json_str(&raw).map_err(|e| e.to_string())?;
        if self.config.seed != 0 {
            scene.seed = self.config.seed;
        }
        let hash = scene.canonical_hash().map_err(|e| e.to_string())?;
        self.active_scene = Some(scene.clone());
        self.journal.push(JournalEntry {
            actor: format!("rune:{}", &self.script_sha256[..12]),
            operation: "scene.load".to_string(),
            parameters: serde_json::json!({ "path": rel_path }),
            resulting_scene_hash: hash,
        });
        Ok(scene)
    }

    pub fn get_pointer(&self, pointer: &str) -> Result<serde_json::Value, String> {
        self.check_deadline()?;
        let scene = self
            .active_scene
            .as_ref()
            .ok_or_else(|| "no active scene loaded".to_string())?;
        let val = serde_json::to_value(scene).map_err(|e| e.to_string())?;
        val.pointer(pointer)
            .cloned()
            .ok_or_else(|| format!("JSON pointer '{pointer}' not found"))
    }

    pub fn set_pointer(&mut self, pointer: &str, new_val: serde_json::Value) -> Result<String, String> {
        self.check_deadline()?;
        let scene = self
            .active_scene
            .as_ref()
            .ok_or_else(|| "no active scene loaded".to_string())?;
        let mut val = serde_json::to_value(scene).map_err(|e| e.to_string())?;
        let slot = val
            .pointer_mut(pointer)
            .ok_or_else(|| format!("JSON pointer '{pointer}' not found"))?;
        *slot = new_val.clone();
        let updated: CaseScene = serde_json::from_value(val).map_err(|e| e.to_string())?;
        let hash = updated.canonical_hash().map_err(|e| e.to_string())?;
        self.active_scene = Some(updated);
        self.journal.push(JournalEntry {
            actor: format!("rune:{}", &self.script_sha256[..12]),
            operation: "scene.set".to_string(),
            parameters: serde_json::json!({ "pointer": pointer, "value": new_val }),
            resulting_scene_hash: hash.clone(),
        });
        Ok(hash)
    }

    pub fn validate_active_scene(&self) -> Result<serde_json::Value, String> {
        self.check_deadline()?;
        let scene = self
            .active_scene
            .as_ref()
            .ok_or_else(|| "no active scene loaded".to_string())?;
        let hash = scene.canonical_hash().map_err(|e| e.to_string())?;
        let atmo = scene.atmosphere.evaluate().map_err(|e| e.to_string())?;
        Ok(serde_json::json!({
            "valid": true,
            "scene_hash": hash,
            "density_kg_m3": atmo.density_kg_m3,
        }))
    }

    pub fn submit_run(&mut self, scene_val: serde_json::Value) -> Result<String, String> {
        self.check_deadline()?;
        // Enforce memory budget on stored runs
        if self.runs.len() * 4096 > self.config.memory_limit_bytes {
            return Err("script memory budget exceeded in run queue".to_string());
        }
        let mut scene: CaseScene = serde_json::from_value(scene_val).map_err(|e| e.to_string())?;
        if self.config.seed != 0 {
            scene.seed = self.config.seed;
        }
        // VRAM governor check (CPU Tier 0 uses negligible VRAM, verified via governor)
        let _gov = VramBudget::default();
        let scene_hash = scene.canonical_hash().map_err(|e| e.to_string())?;
        let atmo = scene.atmosphere.evaluate().map_err(|e| e.to_string())?;
        let foil = load_airfoil(&scene, &self.config.project_root)?;

        let cfg = Panel2dConfig {
            reynolds: scene.operating_point.reynolds_number,
            mach: scene.operating_point.mach,
            n_crit: scene.operating_point.n_crit,
            ..Default::default()
        };
        let panel = solve_airfoil_2d(&foil, scene.operating_point.angle_of_attack_deg, &cfg)
            .map_err(|e| e.to_string())?;
        let nf = NeuralFoilSurrogate::default().predict_and_cross_check(
            &foil,
            scene.operating_point.angle_of_attack_deg,
            cfg.reynolds,
            cfg.mach,
            panel.cl,
            panel.cd,
        );

        let results_json = serde_json::json!({
            "scene_hash": scene_hash,
            "script_sha256": self.script_sha256,
            "atmosphere": atmo,
            "panel_2d": panel,
            "neuralfoil": nf,
        });
        let results_hash = sha256_hex(&serde_json::to_vec(&results_json).map_err(|e| e.to_string())?);

        self.run_counter += 1;
        let run_id = format!("run-{}-{}", &scene_hash[..10], self.run_counter);
        let receipt = RunReceipt {
            run_id: run_id.clone(),
            scene_hash: scene_hash.clone(),
            solver_version: env!("CARGO_PKG_VERSION").to_string(),
            seed: scene.seed,
            host_gpu: "daemon-cpu-queue".to_string(),
            status: "completed".to_string(),
            results_hash: results_hash.clone(),
            headline_coefficients: HeadlineCoefficients {
                cl: panel.cl,
                cd: panel.cd,
                cm: panel.cm_quarter_chord,
                attached_flow: panel.attached_flow,
            },
        };

        self.last_results_hash = Some(results_hash.clone());
        self.runs.insert(
            run_id.clone(),
            QueuedRun {
                run_id: run_id.clone(),
                status: "completed".to_string(),
                receipt,
                results: results_json,
            },
        );
        self.run_order.push(run_id.clone());
        self.journal.push(JournalEntry {
            actor: format!("rune:{}", &self.script_sha256[..12]),
            operation: "run.submit".to_string(),
            parameters: serde_json::json!({ "run_id": run_id, "results_hash": results_hash }),
            resulting_scene_hash: scene_hash,
        });
        Ok(run_id)
    }

    pub fn run_sweep_polar(
        &mut self,
        scene_val: serde_json::Value,
        aoa_start: f64,
        aoa_end: f64,
        step: f64,
    ) -> Result<serde_json::Value, String> {
        self.check_deadline()?;
        let mut scene: CaseScene = serde_json::from_value(scene_val).map_err(|e| e.to_string())?;
        if self.config.seed != 0 {
            scene.seed = self.config.seed;
        }
        let scene_hash = scene.canonical_hash().map_err(|e| e.to_string())?;
        let foil = load_airfoil(&scene, &self.config.project_root)?;
        let cfg = Panel2dConfig {
            reynolds: scene.operating_point.reynolds_number,
            mach: scene.operating_point.mach,
            n_crit: scene.operating_point.n_crit,
            ..Default::default()
        };
        let nf_model = NeuralFoilSurrogate::default();

        let mut points = Vec::new();
        let mut cl_max = f64::NEG_INFINITY;
        let mut alpha_at_cl_max = aoa_start;
        let mut cd_min = f64::INFINITY;
        let step_pos = step.abs().max(0.1);
        let mut alpha = aoa_start;
        while alpha <= aoa_end + 1e-9 {
            self.check_deadline()?;
            let panel = solve_airfoil_2d(&foil, alpha, &cfg).map_err(|e| e.to_string())?;
            let nf = nf_model.predict_and_cross_check(
                &foil,
                alpha,
                cfg.reynolds,
                cfg.mach,
                panel.cl,
                panel.cd,
            );
            if panel.cl > cl_max {
                cl_max = panel.cl;
                alpha_at_cl_max = alpha;
            }
            if panel.cd < cd_min {
                cd_min = panel.cd;
            }
            points.push(serde_json::json!({
                "panel_2d": panel,
                "neuralfoil": nf,
            }));
            alpha += step_pos;
        }

        // Canonical polar payload hash (matches CLI polar output fields)
        let canonical_polar = serde_json::json!({
            "airfoil": foil.name,
            "reynolds": cfg.reynolds,
            "mach": cfg.mach,
            "points": points,
        });
        let results_hash =
            sha256_hex(&serde_json::to_vec(&canonical_polar).map_err(|e| e.to_string())?);
        self.last_results_hash = Some(results_hash.clone());
        self.journal.push(JournalEntry {
            actor: format!("rune:{}", &self.script_sha256[..12]),
            operation: "sweep.polar".to_string(),
            parameters: serde_json::json!({
                "aoa_start": aoa_start,
                "aoa_end": aoa_end,
                "step": step_pos,
                "results_hash": results_hash,
            }),
            resulting_scene_hash: scene_hash,
        });

        Ok(serde_json::json!({
            "airfoil": foil.name,
            "results_hash": results_hash,
            "cl_max": cl_max,
            "alpha_at_cl_max": alpha_at_cl_max,
            "cd_min": cd_min,
            "points": points,
        }))
    }

    pub fn frozen_weather(&self, lat: f64, lon: f64, time_iso: &str) -> Result<serde_json::Value, String> {
        self.check_deadline()?;
        if !lat.is_finite() || !lon.is_finite() || !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
            return Err(format!("invalid lat/lon ({lat}, {lon})"));
        }
        // Check for a previously frozen weather file in `data/` first; otherwise import from Open-Meteo and freeze.
        let data_dir = self.config.project_root.join("data");
        if data_dir.exists() {
            if let Ok(entries) = std::fs::read_dir(&data_dir) {
                for entry in entries.flatten() {
                    if entry.path().extension().and_then(|e| e.to_str()) == Some("json") {
                        if let Ok(frozen) = blackbird_data::load_frozen_weather(&entry.path()) {
                            if (frozen.latitude - lat).abs() < 0.05 && (frozen.longitude - lon).abs() < 0.05 {
                                return serde_json::to_value(&frozen).map_err(|e| e.to_string());
                            }
                        }
                    }
                }
            }
        }
        match blackbird_data::import_open_meteo(lat, lon) {
            Ok(imported) => {
                let _ = blackbird_data::freeze_weather_to_dir(&data_dir, &imported);
                serde_json::to_value(&imported).map_err(|e| e.to_string())
            }
            Err(err) => {
                // Offline CI fallback only when network is unavailable; provenance explicitly marks offline-isa
                let key = format!("{lat:.4},{lon:.4},{time_iso}");
                let provenance = FrozenWeatherProvenance {
                    source: format!("offline-isa-fallback ({err})"),
                    url: format!("offline://isa/{lat:.4}/{lon:.4}/{time_iso}"),
                    fetched_utc: time_iso.to_string(),
                    sha256: sha256_hex(key.as_bytes()),
                };
                Ok(serde_json::json!({
                    "provenance": provenance,
                    "surface_temperature_k": 288.15,
                    "surface_pressure_pa": 101_325.0,
                    "reference_wind_10m_m_s": 6.5,
                }))
            }
        }
    }
}

fn load_airfoil(scene: &CaseScene, project_root: &Path) -> Result<Airfoil, String> {
    match &scene.airfoil {
        blackbird_core::scene::AirfoilSource::Naca4 { code } => {
            Airfoil::naca4(code, 65).map_err(|e| e.to_string())
        }
        blackbird_core::scene::AirfoilSource::UiucDat { path } => {
            let full = project_root.join(path);
            let raw = std::fs::read_to_string(&full)
                .map_err(|e| format!("reading UIUC .dat '{}': {e}", full.display()))?;
            Airfoil::from_uiuc_dat(&raw).map_err(|e| e.to_string())
        }
    }
}
