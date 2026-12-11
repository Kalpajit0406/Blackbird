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
    ///
    /// A job that was `Queued` or `Running` when the previous process died has
    /// no worker behind it any more. It is recovered as `Failed` with the reason
    /// recorded, because leaving it `Running` would make `submit` treat it as
    /// live and return an id that never progresses.
    pub fn open(state_file: PathBuf, project_root: PathBuf) -> Result<Self, DaemonError> {
        let mut jobs: HashMap<String, JobRecord> = HashMap::new();
        if state_file.exists() {
            let raw = std::fs::read_to_string(&state_file)?;
            if !raw.trim().is_empty() {
                jobs = serde_json::from_str(&raw)?;
            }
        }
        let mut recovered_interrupted = false;
        for rec in jobs.values_mut() {
            if matches!(rec.status, JobStatus::Queued | JobStatus::Running) {
                rec.status = JobStatus::Failed;
                rec.error = Some(
                    "job was queued or running when the daemon stopped; no worker survived the \
                     restart, so resubmit it to run again"
                        .to_string(),
                );
                recovered_interrupted = true;
            }
        }
        let queue = Self {
            state_file,
            project_root,
            jobs: Arc::new(Mutex::new(jobs)),
            cancel_flags: Arc::new(Mutex::new(HashMap::new())),
            gpu_lock: Arc::new(Mutex::new(())),
        };
        if recovered_interrupted {
            queue.persist()?;
        }
        Ok(queue)
    }

    fn persist(&self) -> Result<(), DaemonError> {
        let guard = self.jobs.lock().unwrap();
        Ok(write_snapshot(&self.state_file, &guard)?)
    }

    /// Enqueues a scene (idempotent by `scene_hash` unless `force = true`) and executes on a worker.
    pub fn submit(&self, scene: CaseScene, force: bool) -> Result<String, DaemonError> {
        let scene_hash = scene.canonical_hash().map_err(|e| DaemonError::Scene(e.to_string()))?;
        let job_id = format!("job-{}", &scene_hash[..12]);

        {
            let mut guard = self.jobs.lock().unwrap();
            if !force {
                if let Some(existing) = guard.get(&job_id) {
                    if matches!(
                        existing.status,
                        JobStatus::Completed | JobStatus::Running | JobStatus::Queued
                    ) {
                        // Re-submitting a live job must not spawn a second
                        // worker on the same scene.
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
                    // The queue does not see inside a solve, so it reports no
                    // intermediate fraction: 0 while running, 1 when done.
                    rec.progress = 0.0;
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

    /// Requests cancellation of `job_id`. Returns whether a live job was
    /// cancelled.
    ///
    /// Cancellation is checked by the worker before the solve starts and again
    /// after it returns, so a solve already inside `run_scene` runs to
    /// completion and its result is discarded. The queue has no mid-solver
    /// interrupt hook.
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

/// Writes the whole queue atomically: a crash mid-write leaves the previous
/// `jobs.json` intact instead of a truncated file that `open` cannot parse.
fn write_snapshot(path: &Path, map: &HashMap<String, JobRecord>) -> std::io::Result<()> {
    let json = serde_json::to_string_pretty(map)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json)?;
    std::fs::rename(tmp, path)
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
            "note": "benchmark only; not a validated body-flow LBM solve. The headline \
                     coefficients are zero because a lattice benchmark measures throughput, \
                     not forces: the measured number is gpu_lbm_bench.mlups.",
        });
        let receipt = build_receipt(
            scene,
            scene_hash,
            job_id.to_string(),
            bench.adapter_name.clone(),
            &results,
            blackbird_core::HeadlineCoefficients {
                cl: 0.0,
                cd: 0.0,
                cm: 0.0,
                attached_flow: false,
            },
        );
        let receipt = receipt.map_err(|e| e.to_string())?;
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

    #[test]
    fn duplicate_submit_returns_the_same_job() {
        let dir = std::env::temp_dir().join("blackbird_daemon_dup_test");
        let _ = std::fs::remove_dir_all(&dir);
        let q = PersistentJobQueue::open(dir.join("jobs.json"), dir.clone()).unwrap();
        let scene_json = r#"{"schema_version":"0.1.0","case_name":"dup","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":500000.0}}"#;
        let a = q.submit(CaseScene::from_json_str(scene_json).unwrap(), false).unwrap();
        let b = q.submit(CaseScene::from_json_str(scene_json).unwrap(), false).unwrap();
        assert_eq!(a, b, "a live job must not be started twice");
        let mut status = q.get(&a).unwrap().status;
        for _ in 0..200 {
            status = q.get(&a).unwrap().status;
            if matches!(status, JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(status, JobStatus::Completed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancel_reports_not_found_and_false_for_finished_jobs() {
        let dir = std::env::temp_dir().join("blackbird_daemon_cancel_test");
        let _ = std::fs::remove_dir_all(&dir);
        let q = PersistentJobQueue::open(dir.join("jobs.json"), dir.clone()).unwrap();
        assert!(matches!(
            q.cancel("job-does-not-exist"),
            Err(DaemonError::NotFound(_))
        ));

        let scene_json = r#"{"schema_version":"0.1.0","case_name":"cancel","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":3.0,"reynolds_number":500000.0}}"#;
        let jid = q.submit(CaseScene::from_json_str(scene_json).unwrap(), true).unwrap();
        for _ in 0..100 {
            if q.get(&jid).unwrap().status == JobStatus::Completed {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(!q.cancel(&jid).unwrap(), "a finished job cannot be cancelled");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reopening_a_queue_fails_jobs_that_lost_their_worker() {
        // A daemon that dies mid-job leaves `queued`/`running` records behind.
        // Leaving them live would make `submit` dedupe against a job that can
        // never progress, so `open` must recover them as failed.
        let dir = std::env::temp_dir().join("blackbird_daemon_orphan_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state = dir.join("jobs.json");
        let scene_json = r#"{"schema_version":"0.1.0","case_name":"orphan","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":500000.0}}"#;
        let scene = CaseScene::from_json_str(scene_json).unwrap();
        let hash = scene.canonical_hash().unwrap();
        let job_id = format!("job-{}", &hash[..12]);
        let orphan = JobRecord {
            job_id: job_id.clone(),
            scene: scene.clone(),
            scene_hash: hash.clone(),
            status: JobStatus::Running,
            progress: 0.0,
            residuals: Vec::new(),
            receipt: None,
            results: None,
            error: None,
        };
        let mut map: HashMap<String, JobRecord> = HashMap::new();
        map.insert(job_id.clone(), orphan);
        std::fs::write(&state, serde_json::to_string_pretty(&map).unwrap()).unwrap();

        let q = PersistentJobQueue::open(state.clone(), dir.clone()).unwrap();
        let rec = q.get(&job_id).unwrap();
        assert_eq!(rec.status, JobStatus::Failed);
        assert!(
            rec.error.as_deref().is_some_and(|e| e.contains("restart")),
            "recovered job must name why it stopped: {:?}",
            rec.error
        );
        // The recovery is written back, not only held in memory.
        let on_disk: HashMap<String, JobRecord> =
            serde_json::from_str(&std::fs::read_to_string(&state).unwrap()).unwrap();
        assert_eq!(on_disk[&job_id].status, JobStatus::Failed);

        // And the same scene can now be submitted again for real.
        let resubmitted = q.submit(scene, false).unwrap();
        assert_eq!(resubmitted, job_id);
        for _ in 0..200 {
            let s = q.get(&resubmitted).unwrap().status;
            if matches!(s, JobStatus::Completed | JobStatus::Failed) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(q.get(&resubmitted).unwrap().status, JobStatus::Completed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_state_file_fails_loudly_instead_of_starting_empty() {
        let dir = std::env::temp_dir().join("blackbird_daemon_corrupt_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state = dir.join("jobs.json");
        std::fs::write(&state, "{ this is not json").unwrap();
        let opened = PersistentJobQueue::open(state, dir.clone());
        assert!(
            matches!(opened, Err(DaemonError::Json(_))),
            "a corrupt queue file must not be silently discarded"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
