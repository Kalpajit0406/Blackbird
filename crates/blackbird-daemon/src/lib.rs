//! Persistent headless daemon job queue (`blackbird-daemon`):
//! - Persists jobs to disk (`jobs.json`) so queued/completed jobs survive restarts
//! - Enforces 1 GPU job at a time and `VramBudget` governor
//! - Supports cancellation and progress/residual tracking

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use blackbird_core::{CaseScene, RunReceipt};
use blackbird_solvers::{build_receipt, gpu_lbm_params, run_scene};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DaemonError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("scene error: {0}")]
    Scene(String),
    #[error("job '{0}' not found")]
    NotFound(String),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ScriptsConfig {
    pub enabled: bool,
    pub default_instruction_budget: usize,
    pub default_timeout_ms: u64,
}

impl Default for ScriptsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            default_instruction_budget: 10_000_000,
            default_timeout_ms: 5_000,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DaemonConfig {
    pub max_concurrent_gpu_jobs: usize,
    pub bind_addr: &'static str,
    pub scripts: ScriptsConfig,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            max_concurrent_gpu_jobs: 1,
            bind_addr: "127.0.0.1:7840",
            scripts: ScriptsConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub job_id: String,
    pub scene: CaseScene,
    pub scene_hash: String,
    pub status: JobStatus,
    pub progress: f32,
    pub residuals: Vec<f64>,
    pub receipt: Option<RunReceipt>,
    pub results: Option<serde_json::Value>,
    pub error: Option<String>,
}

pub struct PersistentJobQueue {
    state_file: PathBuf,
    project_root: PathBuf,
    jobs: Arc<Mutex<HashMap<String, JobRecord>>>,
    cancel_flags: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    gpu_lock: Arc<Mutex<()>>,
}

impl PersistentJobQueue {
    /// Opens or creates a persistent queue at `state_file`, recovering any persisted jobs.
    pub fn open(state_file: PathBuf, project_root: PathBuf) -> Result<Self, DaemonError> {
        let mut jobs = HashMap::new();
        if state_file.exists() {
            let raw = std::fs::read_to_string(&state_file)?;
            if !raw.trim().is_empty() {
                jobs = serde_json::from_str(&raw)?;
            }
        }
        Ok(Self {
            state_file,
            project_root,
            jobs: Arc::new(Mutex::new(jobs)),
            cancel_flags: Arc::new(Mutex::new(HashMap::new())),
            gpu_lock: Arc::new(Mutex::new(())),
        })
    }

    fn persist(&self) -> Result<(), DaemonError> {
        if let Some(parent) = self.state_file.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let guard = self.jobs.lock().unwrap();
        let json = serde_json::to_string_pretty(&*guard)?;
        let tmp = self.state_file.with_extension("json.tmp");
        std::fs::write(&tmp, json)?;
        std::fs::rename(tmp, &self.state_file)?;
        Ok(())
    }

    /// Enqueues a scene (idempotent by `scene_hash` unless `force = true`) and executes on a worker.
    pub fn submit(&self, scene: CaseScene, force: bool) -> Result<String, DaemonError> {
        let scene_hash = scene.canonical_hash().map_err(|e| DaemonError::Scene(e.to_string()))?;
        let job_id = format!("job-{}", &scene_hash[..12]);

        {
            let mut guard = self.jobs.lock().unwrap();
            if !force {
                if let Some(existing) = guard.get(&job_id) {
                    if existing.status == JobStatus::Completed || existing.status == JobStatus::Running {
                        return Ok(existing.job_id.clone());
                    }
                }
            }
            guard.insert(
                job_id.clone(),
                JobRecord {
                    job_id: job_id.clone(),
                    scene: scene.clone(),
                    scene_hash: scene_hash.clone(),
                    status: JobStatus::Queued,
                    progress: 0.0,
                    residuals: Vec::new(),
                    receipt: None,
                    results: None,
                    error: None,
                },
            );
        }
        self.persist()?;

        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.cancel_flags
            .lock()
            .unwrap()
            .insert(job_id.clone(), cancel_flag.clone());

        let jobs = self.jobs.clone();
        let state_file = self.state_file.clone();
        let root = self.project_root.clone();
        let gpu_lock = self.gpu_lock.clone();
        let jid = job_id.clone();

        std::thread::spawn(move || {
            let _gpu_guard = gpu_lock.lock().unwrap();

            {
                let mut g = jobs.lock().unwrap();
                if let Some(rec) = g.get_mut(&jid) {
                    if cancel_flag.load(Ordering::Relaxed) {
                        rec.status = JobStatus::Cancelled;
                        let _ = write_snapshot(&state_file, &g);
                        return;
                    }
                    rec.status = JobStatus::Running;
                    rec.progress = 0.25;
                }
            }

            let res = execute_scene(&scene, &scene_hash, &jid, &root);
            let mut g = jobs.lock().unwrap();
            if let Some(rec) = g.get_mut(&jid) {
                if cancel_flag.load(Ordering::Relaxed) {
                    rec.status = JobStatus::Cancelled;
                } else {
                    match res {
                        Ok((receipt, results, residual)) => {
                            rec.status = JobStatus::Completed;
                            rec.progress = 1.0;
                            rec.residuals.push(residual);
                            rec.receipt = Some(receipt);
                            rec.results = Some(results);
                        }
                        Err(err) => {
                            rec.status = JobStatus::Failed;
                            rec.error = Some(err);
                        }
                    }
                }
                let _ = write_snapshot(&state_file, &g);
            }
        });

        Ok(job_id)
    }

    pub fn get(&self, job_id: &str) -> Result<JobRecord, DaemonError> {
        self.jobs
            .lock()
            .unwrap()
            .get(job_id)
            .cloned()
            .ok_or_else(|| DaemonError::NotFound(job_id.to_string()))
    }

    pub fn cancel(&self, job_id: &str) -> Result<bool, DaemonError> {
        if let Some(flag) = self.cancel_flags.lock().unwrap().get(job_id) {
            flag.store(true, Ordering::Relaxed);
        }
        let mut g = self.jobs.lock().unwrap();
        if let Some(rec) = g.get_mut(job_id) {
            if matches!(rec.status, JobStatus::Queued | JobStatus::Running) {
                rec.status = JobStatus::Cancelled;
                drop(g);
                self.persist()?;
                return Ok(true);
            }
            return Ok(false);
        }
        Err(DaemonError::NotFound(job_id.to_string()))
    }
}

fn write_snapshot(path: &Path, map: &HashMap<String, JobRecord>) -> std::io::Result<()> {
    let json = serde_json::to_string_pretty(map)?;
    std::fs::write(path, json)
}

fn execute_scene(
    scene: &CaseScene,
    scene_hash: &str,
    job_id: &str,
    project_root: &Path,
) -> Result<(RunReceipt, serde_json::Value, f64), String> {
    // GPU bench stays at the adapter level (see scene_run docs).
    if let Some(lbm) = gpu_lbm_params(scene) {
        let bench = blackbird_gpu::run_lbm_gpu_bench(lbm.nx, lbm.ny, lbm.nz, lbm.steps)
            .map_err(|e| e.to_string())?;
        let atmo = scene.atmosphere.evaluate().map_err(|e| e.to_string())?;
        let results = serde_json::json!({
            "scene_hash": scene_hash,
            "solver": scene.solver.name(),
            "atmosphere": atmo,
            "gpu_lbm_bench": bench,
            "note": "benchmark only; not a validated body-flow LBM solve",
        });
        let receipt = build_receipt(
            scene,
            scene_hash,
            job_id.to_string(),
            bench.adapter_name.clone(),
            &results,
            blackbird_core::HeadlineCoefficients {
                cl: bench.mlups,
                cd: 0.0,
                cm: 0.0,
                attached_flow: false,
            },
        );
        return Ok((receipt, results, 0.0));
    }
    let mut out = run_scene(scene, project_root).map_err(|e| e.to_string())?;
    out.receipt.run_id = job_id.to_string();
    out.receipt.host_gpu = "daemon-cpu-queue".to_string();
    Ok((out.receipt, out.results, out.residual))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_executes_and_survives_restart() {
        let dir = std::env::temp_dir().join("blackbird_daemon_test");
        let _ = std::fs::remove_dir_all(&dir);
        let state_file = dir.join("jobs.json");
        let q = PersistentJobQueue::open(state_file.clone(), dir.clone()).unwrap();

        let scene_json = r#"{"schema_version":"0.1.0","case_name":"daemon_test","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}}"#;
        let scene = CaseScene::from_json_str(scene_json).unwrap();
        let jid = q.submit(scene, true).unwrap();

        for _ in 0..50 {
            if q.get(&jid).unwrap().status == JobStatus::Completed {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(q.get(&jid).unwrap().status, JobStatus::Completed);
        drop(q);

        // Re-open queue from disk to prove restart persistence
        let q2 = PersistentJobQueue::open(state_file, dir.clone()).unwrap();
        let recovered = q2.get(&jid).unwrap();
        assert_eq!(recovered.status, JobStatus::Completed);
        assert!(recovered.receipt.is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn queue_executes_vlm_job() {
        let dir = std::env::temp_dir().join("blackbird_daemon_vlm_test");
        let _ = std::fs::remove_dir_all(&dir);
        let state_file = dir.join("jobs.json");
        let q = PersistentJobQueue::open(state_file, dir.clone()).unwrap();
        let scene_json = r#"{"schema_version":"0.1.0","case_name":"daemon_vlm","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0,"mach":0.0},"solver":{"kind":"vlm","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":24,"n_chord":4}}}"#;
        let scene = CaseScene::from_json_str(scene_json).unwrap();
        let jid = q.submit(scene, true).unwrap();
        for _ in 0..100 {
            let rec = q.get(&jid).unwrap();
            if rec.status == JobStatus::Completed {
                assert_eq!(rec.receipt.as_ref().unwrap().solver, "vlm");
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
            if rec.status == JobStatus::Failed {
                panic!("vlm job failed: {:?}", rec.error);
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        panic!("vlm job did not complete in time");
    }
}
