//! Host state, path-scoping, daemon-style queue, and provenance tracking for Rune scripts.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use blackbird_core::scene::sha256_hex;
use blackbird_core::{Airfoil, CaseScene, JournalEntry, RunReceipt};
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
    log_bytes: usize,
    pub last_results_hash: Option<String>,
    run_counter: u64,
}

/// Total captured log bytes per script run (adversarial cycle
/// 10): logs accumulate host-side, outside the Rune memory
/// budget, and the whole outcome persists into the MCP script
/// task store. Measured pre-fix: a 200_000-iteration log loop
/// produced a 21.2 MB outcome in under 3 s; three such runs
/// would write a script store past its 64 MiB budget and poison
/// every record in it. Past the cap, log calls refuse by name.
pub const MAX_SCRIPT_LOG_BYTES: usize = 1024 * 1024;
/// Polar sweep point budget, the CLI `polar` cap
/// (MAX_CLI_POLAR_POINTS) applied to Rune `sweep::polar` for
/// parity (cycle 10): the script path had no point or alpha
/// range cap and burned the full 5 s wall clock on a
/// 360_001-point sweep instead of refusing by name up front.
pub const MAX_SCRIPT_POLAR_POINTS: usize = 10_001;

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
            log_bytes: 0,
            last_results_hash: None,
            run_counter: 0,
        }
    }

    /// Captures one log line under the total log byte budget.
    pub fn push_log(&mut self, line: String) -> Result<(), String> {
        if self.log_bytes + line.len() > MAX_SCRIPT_LOG_BYTES {
            return Err(format!(
                "script log budget exceeded ({} B captured + {} B line, \
                 {MAX_SCRIPT_LOG_BYTES} B budget): log less, or summarize \
                 instead of logging per iteration",
                self.log_bytes,
                line.len()
            ));
        }
        self.log_bytes += line.len();
        self.logs.push(line);
        Ok(())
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
    ///
    /// When the path already exists, its canonical form must still live under the canonical
    /// project root, so a symlink inside the tree cannot redirect a read outside it.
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
        let joined = self.config.project_root.join(p);
        if joined.exists() {
            let root = self
                .config
                .project_root
                .canonicalize()
                .map_err(|e| format!("project root '{}' is unusable: {e}", self.config.project_root.display()))?;
            let real = joined
                .canonicalize()
                .map_err(|e| format!("path '{rel}' cannot be resolved: {e}"))?;
            if !real.starts_with(&root) {
                return Err(format!(
                    "path '{rel}' escapes project directory through a link ({})",
                    real.display()
                ));
            }
        }
        Ok(joined)
    }

    pub fn load_scene(&mut self, rel_path: &str) -> Result<CaseScene, String> {
        self.check_deadline()?;
        let full_path = self.resolve_scoped_path(rel_path)?;
        let raw = std::fs::read_to_string(&full_path)
            .map_err(|e| format!("failed to read scene '{}': {e}", full_path.display()))?;
        let mut scene = CaseScene::from_json_str(&raw).map_err(|e| e.to_string())?;
        // A script-level seed replaces the scene's, as `blackbird run --seed`
        // does. The scene's own value is what a reader needs to see the
        // substitution, so it goes into the journal entry rather than being
        // lost to the override.
        let scene_seed_requested = scene.seed;
        let seed_overridden = self.config.seed != 0 && self.config.seed != scene.seed;
        if self.config.seed != 0 {
            scene.seed = self.config.seed;
        }
        let hash = scene.canonical_hash().map_err(|e| e.to_string())?;
        self.active_scene = Some(scene.clone());
        self.journal.push(JournalEntry {
            actor: format!("rune:{}", &self.script_sha256[..12]),
            operation: "scene.load".to_string(),
            parameters: serde_json::json!({
   "path": rel_path,
   "scene_seed_requested": scene_seed_requested,
   "seed_applied": scene.seed,
   "seed_overridden_by_script_config": seed_overridden,
            }),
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

    /// The same preflight the CLI's `scene validate` runs.
    ///
    /// This used to answer `"valid": true` for every scene it was handed: it
    /// hashed the scene and evaluated the atmosphere, never calling
    /// `blackbird_core::preflight`, so a script could load a scene with no
    /// airfoil or `reynolds_number: 0.0`, be told it was valid, and submit a
    /// run that `blackbird scene validate` refuses. The report here is the
    /// preflight report itself, so a script that wants to gate on it reads
    /// `.valid` or `.preflight.blockers` and gets the same blockers, codes and
    /// messages the CLI prints. It goes through `preflight_scene`, so a
    /// structures scene gets the structural blockers too, under the script
    /// host's project root (where `materials/` is looked up).
    pub fn validate_active_scene(&self) -> Result<serde_json::Value, String> {
        self.check_deadline()?;
        let scene = self
            .active_scene
            .as_ref()
            .ok_or_else(|| "no active scene loaded".to_string())?;
        let hash = scene.canonical_hash().map_err(|e| e.to_string())?;
        let atmo = scene.atmosphere.evaluate().map_err(|e| e.to_string())?;
        let report = blackbird_solvers::preflight_scene(scene, &self.config.project_root);
        Ok(serde_json::json!({
            "valid": report.ok,
            "scene_hash": hash,
            "density_kg_m3": atmo.density_kg_m3,
            "preflight": report,
        }))
    }

    /// Bytes currently held by stored runs (results JSON + receipt JSON) plus captured logs.
    ///
    /// This is a measured number, not a per-run constant: the memory budget is compared against
    /// what the host actually holds.
    pub fn stored_run_bytes(&self) -> usize {
        // `Value`'s `Display` writer cannot fail, so the budget is a real
        // measurement. The old `serde_json::to_vec(..).unwrap_or(0)` counted a
        // serialization failure as zero bytes and let a run past the budget.
        let runs: usize = self
            .runs
            .values()
            .map(|r| {
                r.results.to_string().len()
                    + serde_json::to_string(&r.receipt)
                        .map(|s| s.len())
                        .unwrap_or_else(|_| std::mem::size_of::<RunReceipt>())
            })
            .sum();
        let logs: usize = self.logs.iter().map(|l| l.len()).sum();
        runs + logs
    }

    pub fn submit_run(&mut self, scene_val: serde_json::Value) -> Result<String, String> {
        self.check_deadline()?;
        // Enforce the memory budget on what the host already holds. The VM heap has its own
        // limit (`rune::alloc::limit`); this guards the host-side run store on top of it.
        if self.stored_run_bytes() > self.config.memory_limit_bytes {
            return Err(format!(
                "script memory budget exceeded in run queue ({} B stored > {} B limit); \
                 call run::cancel on a finished run to release its results",
                self.stored_run_bytes(),
                self.config.memory_limit_bytes
            ));
        }
        let mut scene: CaseScene = serde_json::from_value(scene_val).map_err(|e| e.to_string())?;
        // The seed was applied by `scene::load`, which records the value the
        // scene asked for; a scene built inline in the script reaches here with
        // its own seed. Either way the receipt reports the seed actually used,
        // and this applies the script's override if the scene did not come
        // through `load`.
        let seed_before_submit = scene.seed;
        if self.config.seed != 0 {
            scene.seed = self.config.seed;
        }
        // The shared dispatch handles every CPU solver. `sweep::polar` stays panel-only.
        let mut out = blackbird_solvers::run_scene(&scene, &self.config.project_root)
            .map_err(|e| e.to_string())?;
        let mut results_json = out.results;
        results_json["script_sha256"] = serde_json::Value::String(self.script_sha256.clone());
        // Re-hash after adding script provenance so receipt matches stored results.
        let results_hash = blackbird_core::scene::sha256_hex(
            &serde_json::to_vec(&results_json).map_err(|e| e.to_string())?,
        );
        out.receipt.results_hash = results_hash.clone();
        let scene_hash = out.receipt.scene_hash.clone();

        self.run_counter += 1;
        let run_id = format!("run-{}-{}", &scene_hash[..10], self.run_counter);
        let mut receipt = out.receipt;
        receipt.run_id = run_id.clone();
        let seed_used = receipt.seed;
        // `run_scene` reports `"cpu"` because a solver cannot probe `wgpu`.
        // This used to overwrite it with `"script-host-cpu"`, which reads like
        // an adapter name for a run that had none. Say CPU and which queue.
  receipt.host_gpu = "cpu: script host".to_string();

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
            parameters: serde_json::json!({
   "run_id": run_id,
   "results_hash": results_hash,
   "seed_submitted": seed_before_submit,
   "seed_used": seed_used,
            }),
            resulting_scene_hash: scene_hash,
        });
        Ok(run_id)
    }

    /// Marks a stored run cancelled and releases its results.
    ///
    /// Script runs execute synchronously inside `submit_run`, so there is nothing to interrupt;
    /// what "cancel" means here is "discard this run's results and free the memory they hold".
    /// A later `run::results(id)` fails loudly instead of returning discarded data.
    pub fn cancel_run(&mut self, id: &str) -> Result<bool, String> {
        self.check_deadline()?;
        let run = match self.runs.get_mut(id) {
            Some(r) => r,
            None => return Ok(false),
        };
        if run.status == "cancelled" {
            return Ok(true);
        }
        run.status = "cancelled".to_string();
        run.results = serde_json::Value::Null;
        self.journal.push(JournalEntry {
            actor: format!("rune:{}", &self.script_sha256[..12]),
            operation: "run.cancel".to_string(),
            parameters: serde_json::json!({ "run_id": id }),
            resulting_scene_hash: run.receipt.scene_hash.clone(),
        });
        Ok(true)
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

        // A sweep that cannot run must not report success. A reversed range used
        // to leave `cl_max` at `NEG_INFINITY` and `cd_min` at `INFINITY`, which
        // `serde_json` writes as `null`, so the call returned `Ok` with null
        // coefficients. A step of 0.05 was also silently rounded up to 0.1.
        if !step.is_finite() || step == 0.0 {
            return Err(format!(
   "sweep::polar step must be finite and non-zero; got {step}"
            ));
        }
        if !aoa_start.is_finite() || !aoa_end.is_finite() {
            return Err(format!(
   "sweep::polar bounds must be finite; got {aoa_start}..{aoa_end}"
            ));
        }
        if aoa_start > aoa_end {
            return Err(format!(
   "sweep::polar aoa_start {aoa_start} is above aoa_end {aoa_end}; the sweep \
  would contain no points"
            ));
        }
        if aoa_start < -180.0 || aoa_end > 180.0 {
            return Err(format!(
                "sweep::polar bounds {aoa_start}..{aoa_end} outside -180..=180 \
                 degrees: past that the incidence wraps and the polar repeats \
                 angles under new labels (the CLI polar bound)"
            ));
        }
        let sweep_points = ((aoa_end - aoa_start) / step.abs()).floor() + 1.0;
        if sweep_points > MAX_SCRIPT_POLAR_POINTS as f64 {
            return Err(format!(
                "sweep::polar would contain {sweep_points:.0} points, past the \
                 {MAX_SCRIPT_POLAR_POINTS} point budget (the CLI polar cap): \
                 widen the step or narrow the range"
            ));
        }
        let mut points = Vec::new();
        let mut cl_max = f64::NEG_INFINITY;
        let mut alpha_at_cl_max = aoa_start;
        let mut cd_min = f64::INFINITY;
        let step_pos = step.abs();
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

        // The loop above cannot leave the extrema unset: the range was checked,
        // so at least one point was solved. Assert the shape rather than
        // serialising an infinity as `null`.
        if points.is_empty() || !cl_max.is_finite() || !cd_min.is_finite() {
            return Err(format!(
   "sweep::polar produced {} points with cl_max {cl_max} and cd_min {cd_min}; \
  the sweep did not run",
                points.len()
            ));
        }

        Ok(serde_json::json!({
            "airfoil": foil.name,
            "results_hash": results_hash,
   "alpha_step_deg": step_pos,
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
                        let path = entry.path();
                        let near = |lat_c: f64, lon_c: f64| {
                            (lat_c - lat).abs() < 0.05 && (lon_c - lon).abs() < 0.05
                        };
                        match blackbird_data::load_frozen_weather(&path) {
                            Ok((frozen, integrity)) => {
                                if !near(frozen.latitude, frozen.longitude) {
                                    continue;
                                }
                                let mut val =
                                    serde_json::to_value(&frozen).map_err(|e| e.to_string())?;
                                // The frozen record carries its own sample time; the caller's
                                // requested time is echoed back so it is never silently ignored.
                                val["requested_time_iso"] =
                                    serde_json::Value::String(time_iso.to_string());
                                // Say whether the file's values were checked against its own
                                // record hash, or whether the file predates that hash.
                                val["frozen_integrity"] = serde_json::Value::String(
                                    match integrity {
                                        blackbird_data::RecordIntegrity::Verified => {
                                            "verified against the file's own record hash"
                                        }
                                        blackbird_data::RecordIntegrity::Unrecorded => {
                                            "unverified: the file predates the record hash"
                                        }
                                    }
                                    .to_string(),
                                );
                                return Ok(val);
                            }
                            Err(e) => {
                                // A file for *this* request that fails its own hash is a
                                // refusal, not a candidate to skip quietly: falling through to
                                // the next file (or to the network) would answer the request
                                // with different numbers under the same name.
                                let candidate = blackbird_data::load_frozen_weather_unchecked(&path);
                                if let Ok(c) = candidate {
                                    if near(c.latitude, c.longitude) {
                                        return Err(format!(
                                            "frozen weather {} covers this location but failed \
                                             its integrity check: {e}",
                                            path.display()
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        match blackbird_data::import_open_meteo(lat, lon) {
            Ok(imported) => {
                // The freeze is what makes the next run offline-capable. This
                // used to be `let _ = freeze_...`, so a failed write left the
                // caller holding data it could not obtain again offline, with
                // nothing in the answer saying so.
                let frozen = blackbird_data::freeze_weather_to_dir(&data_dir, &imported);
                let mut val = serde_json::to_value(&imported).map_err(|e| e.to_string())?;
                val["requested_time_iso"] = serde_json::Value::String(time_iso.to_string());
                match frozen {
                    Ok(path) => {
  val["frozen_path"] =
                            serde_json::Value::String(path.display().to_string());
  val["frozen_note"] = serde_json::Value::String(
   "saved: the next run resolves this request from the frozen file without a network call"
                                .to_string(),
                        );
                    }
                    Err(e) => {
  val["frozen_path"] = serde_json::Value::Null;
  val["frozen_note"] = serde_json::Value::String(format!(
   "NOT saved ({e}): these numbers are live and will not be reusable offline. Run `blackbird weather --lat {lat} --lon {lon} --out-dir data` to freeze them."
                        ));
                    }
                }
                Ok(val)
            }
            // No invented numbers. A script that needs weather without network access must be
            // given a frozen file: run `blackbird weather --lat .. --lon .. --out-dir data`
            // once, and the frozen record is reused offline.
            Err(err) => Err(format!(
                "no frozen weather at data/weather_*.json is within 0.05 deg of ({lat:.4}, {lon:.4}), \
                 and the live import failed: {err}. Fix: run \
                 `blackbird weather --lat {lat} --lon {lon} --out-dir data` on a networked host, \
                 commit the frozen file, and rerun. Blackbird does not fabricate weather."
            )),
        }
    }

    /// Validates a project-relative design-study file without solving.
    ///
    /// The path goes through the same scoping as every script file access
    /// (relative-only, no `..`/absolute), the base scene is resolved the
    /// one way the CLI resolves it, and the issues returned are the
    /// validation report itself — codes and messages, never a bare
    /// `false`.
    pub fn study_validate(&self, rel: &str) -> Result<serde_json::Value, String> {
        self.check_deadline()?;
        let full = self.resolve_scoped_path(rel)?;
        let (study, scene, _root) =
            crate::design_study::load_design_study_file(&full, &self.config.project_root)
                .map_err(|e| e.to_string())?;
        let issues = blackbird_core::design_study::validate_study(&study, &scene);
        let issue_vals: Vec<serde_json::Value> = issues
            .iter()
            .map(|i| {
                serde_json::json!({ "code": i.code, "message": i.message })
            })
            .collect();
        let planned_samples = match &study.sampling {
            blackbird_core::design_study::DesignSampling::Sweep { levels } => {
                1 + study.variables.len() * levels
            }
            blackbird_core::design_study::DesignSampling::LatinHypercube { samples } => *samples,
        };
        Ok(serde_json::json!({
            "valid": issues.is_empty(),
            "study_name": study.name,
            "base_scene": study.base_scene,
            "planned_samples": planned_samples,
            "issues": issue_vals,
        }))
    }

    /// Runs a project-relative design study under the wall-clock budget.
    ///
    /// The budget is checked before loading and again before every sample
    /// via the runner's `on_sample` hook, so a study that would outlast
    /// the deadline refuses by name instead of running past it. A study
    /// that ran reports its `refused`/`failed` samples inside the report —
    /// that is data, not an error; only an invalid study or a breached
    /// deadline is one.
    pub fn study_run(&mut self, rel: &str) -> Result<serde_json::Value, String> {
        self.check_deadline()?;
        let full = self.resolve_scoped_path(rel)?;
        let (study, scene, root) =
            crate::design_study::load_design_study_file(&full, &self.config.project_root)
                .map_err(|e| e.to_string())?;
        let timeout_ms = self.config.wall_clock_timeout_ms;
        let deadline = self.deadline;
        let mut on_sample = move |index: usize| -> Result<(), String> {
            if Instant::now() > deadline {
                return Err(format!(
                    "wall-clock timeout exceeded ({timeout_ms} ms) at study sample {index}"
                ));
            }
            Ok(())
        };
        let report =
            crate::design_study::run_design_study_with_hook(&study, &scene, &root, Some(&mut on_sample))
                .map_err(|e| e.to_string())?;
        let value = serde_json::to_value(&report).map_err(|e| e.to_string())?;
        self.journal.push(JournalEntry {
            actor: format!("rune:{}", &self.script_sha256[..12]),
            operation: "study.run".to_string(),
            parameters: serde_json::json!({
                "path": rel,
                "sample_count": report.sample_count,
                "solved_count": report.solved_count,
                "refused_count": report.refused_count,
                "failed_count": report.failed_count,
                "samples_hash": report.samples_hash,
            }),
            resulting_scene_hash: report.base_scene_hash.clone(),
        });
        Ok(value)
    }
}

fn load_airfoil(scene: &CaseScene, project_root: &Path) -> Result<Airfoil, String> {
    let source = scene
        .airfoil
        .as_ref()
        .ok_or_else(|| "panel sweep needs an airfoil, but the scene has none".to_string())?;
    blackbird_solvers::load_airfoil(source, project_root).map_err(|e| e.to_string())
}
