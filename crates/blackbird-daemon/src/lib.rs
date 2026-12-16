//! Persistent headless daemon job queue (`blackbird-daemon`):
//! - Persists jobs to disk (`jobs.json`) so queued/completed jobs survive restarts;
//!   a semantically corrupt store (a cancelled job carrying results, a
//!   completed job with no receipt, an id/hash that does not match its
//!   scene) refuses to open by name instead of serving fabricated results
//! - Bounds concurrent scene executions by
//!   `DaemonConfig::max_concurrent_gpu_jobs` (default 1): every scene
//!   job -- CPU solvers and the GPU bench alike -- takes one execution
//!   slot, so GPU concurrency never exceeds the configured bound and
//!   excess submits queue as `queued` (backpressure) instead of
//!   fanning out unbounded worker threads; the live queue itself is
//!   capped (`MAX_LIVE_JOBS`) with a named refusal
//! - Supports cancellation and progress/residual tracking

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use blackbird_core::{CancelToken, CaseScene, RunReceipt};
use blackbird_solvers::{
    SceneRunError, SceneRunOutput, build_receipt, gpu_lbm_params, run_scene_cancellable,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// A scene executor an adapter may install on the queue.
///
/// # Why this is a seam and not a dependency
///
/// `blackbird-ext-host` depends on this crate (scripts submit jobs), so this
/// crate cannot depend on it back. The queue therefore owns job bookkeeping and
/// nothing else, and the crates that own *both* the queue and the extension host
/// ([`blackbird_mcp`], the CLI) install a closure here. A `run.submit` then runs
/// through the same extension host an interactive `run` does, instead of solving
/// an unmodded scene inside a modded process and reporting it as the same case.
///
/// With no executor installed the queue calls
/// [`run_scene_cancellable`] directly: the byte-identical pre-extension path.
pub type SceneExecutor = Arc<
    dyn Fn(&CaseScene, &Path, &CancelToken) -> Result<SceneRunOutput, SceneRunError>
        + Send
        + Sync,
>;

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
    #[error("daemon config is invalid: {0}")]
    BadConfig(String),
    #[error(
        "the job queue is full ({live} live jobs, cap {max}): each submit spawns a \
         worker thread waiting on an execution slot, so unbounded submits are a \
         thread/memory fan-out, not a queue. Wait for jobs to finish, cancel some, \
         or raise max_concurrent_gpu_jobs if the host can run more at once"
    )]
    QueueFull { live: usize, max: usize },
    #[error(
        "the job store '{state}' is corrupt ({detail}); refusing to open it and \
         serve results the queue never produced -- move it aside to start fresh"
    )]
    CorruptStore { state: String, detail: String },
    #[error(
        "the {lock} lock was poisoned by a previous panic while the queue held it; a job handler \
         panicked and left the in-memory state unsound. The persisted state file ({state}) is the \
         authority: reload the queue from it. This is an error rather than a panic so the daemon \
         keeps answering instead of turning one failure into a permanent one"
    )]
    LockPoisoned {
        lock: &'static str,
        state: String,
    },
}

/// Locks a queue mutex, reporting a poisoned lock as an error naming it.
///
/// `Mutex::lock().unwrap()` turns a panic in any previous holder into a panic
/// in every later caller, which takes the whole daemon down and hides the
/// original panic. A poisoned job map is a real problem, so it is reported by
/// name instead of being silently recovered.
fn lock_named<'a, T>(
    m: &'a std::sync::Mutex<T>,
    lock: &'static str,
    state: &std::path::Path,
) -> Result<std::sync::MutexGuard<'a, T>, DaemonError> {
    m.lock().map_err(|_| DaemonError::LockPoisoned {
        lock,
        state: state.display().to_string(),
    })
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

/// Largest `max_concurrent_gpu_jobs` a config may state. Each slot
/// is a worker thread running a full solve (the GPU bench included);
/// past this the bound stops meaning backpressure.
pub const MAX_CONCURRENT_GPU_JOBS: usize = 64;
/// Live (queued + running + cancelling) jobs the queue admits.
/// Each live job holds a worker thread blocked on an execution
/// slot, so the queue depth is a resource budget, not just a list.
pub const MAX_LIVE_JOBS: usize = 1024;
/// Persisted-store budgets (adversarial cycle 9): the whole
/// `jobs.json` is read into memory at open and rewritten on every
/// state change, and completed records accumulate forever, so an
/// unbounded store is an unbounded read/rewrite. 64 MiB /
/// 100_000 records is generous against the 1024 live-job cap;
/// past either, open refuses by name (move the store aside) and
/// submit of a *new* scene refuses before writing a store the
/// next open would reject (dedupe of an existing job still
/// answers). The MCP script/LBM task stores carry the same
/// budgets.
pub const MAX_JOB_STORE_FILE_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_JOB_STORE_RECORDS: usize = 100_000;
/// Residual history per job: the queue records one residual per
/// completed run, so a longer history is fabricated bulk.
pub const MAX_JOB_RESIDUALS: usize = 100_000;
/// Per-record payload budgets (adversarial cycle 10): one record
/// must not be able to fill the whole store, and error/receipt
/// strings the queue writes are short. A completed results
/// payload past 16 MiB, an error past 64 KiB, or a receipt
/// host/version string past 256 bytes is not a record this
/// queue wrote; headline coefficients past 1e6 are not a
/// coefficient any solver here reports (panel/VLM cl is single
/// digits, rigid/RANS headline is 0, CPU LBM headline cl is a
/// peak speed under the velocity caps).
pub const MAX_JOB_RESULTS_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_JOB_ERROR_BYTES: usize = 64 * 1024;
pub const MAX_RECEIPT_STRING_BYTES: usize = 256;
pub const MAX_HEADLINE_COEFFICIENT: f64 = 1.0e6;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DaemonConfig {
    /// Concurrent scene executions admitted (adversarial cycle 7:
    /// previously declared but never consulted -- the queue
    /// serialised every job on a bare mutex whatever the config
    /// said, and no constructor accepted a config at all). Every
    /// scene job counts against it, CPU solvers included, so GPU
    /// concurrency is bounded by it; excess jobs stay `queued`.
    pub max_concurrent_gpu_jobs: usize,
    pub bind_addr: &'static str,
    pub scripts: ScriptsConfig,
}

impl DaemonConfig {
    /// Refuses a concurrency bound that cannot mean anything:
    /// 0 would queue every job forever, and past
    /// [`MAX_CONCURRENT_GPU_JOBS`] the slot count is a fan-out,
    /// not backpressure.
    pub fn validate(&self) -> Result<(), DaemonError> {
        if self.max_concurrent_gpu_jobs == 0
            || self.max_concurrent_gpu_jobs > MAX_CONCURRENT_GPU_JOBS
        {
            return Err(DaemonError::BadConfig(format!(
                "max_concurrent_gpu_jobs is {}: set it between 1 and \
                 {MAX_CONCURRENT_GPU_JOBS} (0 would queue every job forever)",
                self.max_concurrent_gpu_jobs
            )));
        }
        Ok(())
    }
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
    /// Cancellation requested while the worker is still inside the
    /// solve. The flag is set and polling solvers stop at their next
    /// iteration/step boundary; GPU step ranges submit in bounded
    /// chunks (~100 ms of steps, `GpuChunkPlanner`), so at most the
    /// chunk in flight finishes on the device; a solver with no
    /// polling loop (panel/VLM/propwash/unsteady) finishes first.
    /// Either way the output past the request is discarded — no
    /// receipt/results are kept. This state exists so the status
    /// payload never claims the compute stopped before the worker
    /// actually exited: it becomes `Cancelled` only when the worker
    /// is done, with `error` naming where the solve stopped.
    Cancelling,
    Completed,
    Cancelled,
    Failed,
}

impl JobStatus {
    /// The status as it appears on the wire, lower-case snake_case.
    ///
    /// One authority. Four places in the daemon used to build this string with
    /// `format!("{:?}", status).to_lowercase()`, which is a second spelling of
    /// the `#[serde(rename_all = "snake_case")]` attribute on the enum above and
    /// disagrees with it as soon as a variant has two words: a future
    /// `WaitingForGpu` would go out as `"waitingforgpu"` from `Debug` and
    /// `"waiting_for_gpu"` from serde, in the same API. The test
    /// `every_status_has_one_wire_name` keeps this function and serde agreeing.
    pub fn as_str(&self) -> &'static str {
        match self {
            JobStatus::Queued => "queued",
            JobStatus::Running => "running",
            JobStatus::Cancelling => "cancelling",
            JobStatus::Completed => "completed",
            JobStatus::Cancelled => "cancelled",
            JobStatus::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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

/// Counting semaphore for execution slots (std has none): the
/// `max_concurrent_gpu_jobs` bound as a blocking acquire, so a
/// queued job's worker waits here and its record stays `queued`
/// until a slot frees.
struct ExecutionSlots {
    available: Mutex<usize>,
    freed: Condvar,
}

struct ExecutionSlotGuard {
    slots: Arc<ExecutionSlots>,
}

impl ExecutionSlots {
    fn new(permits: usize) -> Arc<Self> {
        Arc::new(Self {
            available: Mutex::new(permits),
            freed: Condvar::new(),
        })
    }

    fn acquire(self: &Arc<Self>, state_file: &Path) -> Result<ExecutionSlotGuard, DaemonError> {
        let mut available = lock_named(&self.available, "execution_slots", state_file)?;
        while *available == 0 {
            available = self
                .freed
                .wait(available)
                .map_err(|_| DaemonError::LockPoisoned {
                    lock: "execution_slots",
                    state: state_file.display().to_string(),
                })?;
        }
        *available -= 1;
        Ok(ExecutionSlotGuard {
            slots: self.clone(),
        })
    }
}

impl Drop for ExecutionSlotGuard {
    fn drop(&mut self) {
        if let Ok(mut available) = self.slots.available.lock() {
            *available += 1;
            self.slots.freed.notify_one();
        }
    }
}

pub struct PersistentJobQueue {
    state_file: PathBuf,
    project_root: PathBuf,
    jobs: Arc<Mutex<HashMap<String, JobRecord>>>,
    cancel_flags: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    execution_slots: Arc<ExecutionSlots>,
    config: DaemonConfig,
    /// Installed by an adapter that owns an extension host; `None` runs the
    /// direct `run_scene_cancellable` path.
    scene_executor: Arc<Mutex<Option<SceneExecutor>>>,
}

impl PersistentJobQueue {
    /// Opens or creates a persistent queue at `state_file`, recovering any persisted jobs.
    ///
    /// A job that was `Queued` or `Running` when the previous process died has
    /// no worker behind it any more. It is recovered as `Failed` with the reason
    /// recorded, because leaving it `Running` would make `submit` treat it as
    /// live and return an id that never progresses.
    pub fn open(state_file: PathBuf, project_root: PathBuf) -> Result<Self, DaemonError> {
        Self::open_with_config(state_file, project_root, DaemonConfig::default())
    }

    /// Opens with a stated config. The concurrency bound is
    /// validated here, at open, so a config that would queue
    /// forever or fan out unbounded fails loudly instead of
    /// silently serialising (the pre-cycle-7 behaviour for every
    /// value).
    pub fn open_with_config(
        state_file: PathBuf,
        project_root: PathBuf,
        config: DaemonConfig,
    ) -> Result<Self, DaemonError> {
        config.validate()?;
        let mut jobs: HashMap<String, JobRecord> = HashMap::new();
        if state_file.exists() {
            // Size budget before the read (cycle 9): a hand-grown
            // or torn store must refuse by name, not abort on
            // allocation inside read_to_string.
            let bytes = std::fs::metadata(&state_file).map(|m| m.len()).unwrap_or(0);
            if bytes > MAX_JOB_STORE_FILE_BYTES {
                return Err(DaemonError::CorruptStore {
                    state: state_file.display().to_string(),
                    detail: format!(
                        "store file is {bytes} bytes, past the {MAX_JOB_STORE_FILE_BYTES} \
                         byte budget; move it aside to start with an empty store"
                    ),
                });
            }
            let raw = std::fs::read_to_string(&state_file)?;
            if !raw.trim().is_empty() {
                // A store that does not parse is the same class of problem as
                // one that parses but disagrees with itself, and the caller
                // needs the same two things: which file, and what to do. A
                // bare `JSON error: … at line 3 column 4` names neither, and
                // it is the shape a hand-edited store produces most often.
                jobs = serde_json::from_str(&raw).map_err(|e| DaemonError::CorruptStore {
                    state: state_file.display().to_string(),
                    detail: format!("the store does not parse as JSON: {e}"),
                })?;
            }
        }
        validate_job_store(&state_file, &jobs)?;
        let mut recovered_interrupted = false;
        for rec in jobs.values_mut() {
            if matches!(
                rec.status,
                JobStatus::Queued | JobStatus::Running | JobStatus::Cancelling
            ) {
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
            execution_slots: ExecutionSlots::new(config.max_concurrent_gpu_jobs),
            scene_executor: Arc::new(Mutex::new(None)),
            config,
        };
        if recovered_interrupted {
            queue.persist()?;
        }
        Ok(queue)
    }

    /// The config this queue was opened with (its concurrency
    /// bound is the execution-slot count).
    pub fn config(&self) -> DaemonConfig {
        self.config
    }

    /// Installs the executor every queued scene runs through.
    ///
    /// Called by an adapter that owns both this queue and an extension host
    /// (see [`SceneExecutor`]). Installing one makes `run.submit` reach the same
    /// host an interactive `run` does; not installing one is the direct path.
    /// Takes `&self` because the queue lives behind an `Arc` in every adapter.
    pub fn set_scene_executor(&self, executor: SceneExecutor) {
        if let Ok(mut slot) = self.scene_executor.lock() {
            *slot = Some(executor);
        }
    }

    fn persist(&self) -> Result<(), DaemonError> {
        let guard = lock_named(&self.jobs, "jobs", &self.state_file)?;
        Ok(write_snapshot(&self.state_file, &guard)?)
    }

    /// Enqueues a scene (idempotent by `scene_hash` unless `force = true`) and executes on a worker.
    pub fn submit(&self, scene: CaseScene, force: bool) -> Result<String, DaemonError> {
        let scene_hash = scene.canonical_hash().map_err(|e| DaemonError::Scene(e.to_string()))?;
        let job_id = format!("job-{}", &scene_hash[..12]);

        {
            let mut guard = lock_named(&self.jobs, "jobs", &self.state_file)?;
            if !force {
                if let Some(existing) = guard.get(&job_id) {
                    // `Cancelling` dedupes too: its worker is still
                    // alive under this job id, and a fresh record would
                    // be clobbered when that worker writes its exit.
                    if matches!(
                        existing.status,
                        JobStatus::Completed
                            | JobStatus::Running
                            | JobStatus::Queued
                            | JobStatus::Cancelling
                    ) {
                        // Re-submitting a live job must not spawn a second
                        // worker on the same scene.
                        return Ok(existing.job_id.clone());
                    }
                }
            }
            let live = guard
                .values()
                .filter(|rec| {
                    matches!(
                        rec.status,
                        JobStatus::Queued | JobStatus::Running | JobStatus::Cancelling
                    )
                })
                .count();
            if guard.len() >= MAX_JOB_STORE_RECORDS {
                return Err(DaemonError::QueueFull {
                    live: guard.len(),
                    max: MAX_JOB_STORE_RECORDS,
                });
            }
            if live >= MAX_LIVE_JOBS {
                return Err(DaemonError::QueueFull {
                    live,
                    max: MAX_LIVE_JOBS,
                });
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
        if let Err(e) = self.persist() {
            // No id was handed out and no worker started: do not
            // leave a queued record dedupe would return forever
            // (cycle 10, with the write byte budget above).
            if let Ok(mut guard) = lock_named(&self.jobs, "jobs", &self.state_file) {
                guard.remove(&job_id);
            }
            return Err(e);
        }

        let cancel_flag = Arc::new(AtomicBool::new(false));
        lock_named(&self.cancel_flags, "cancel_flags", &self.state_file)?
            .insert(job_id.clone(), cancel_flag.clone());

        let jobs = self.jobs.clone();
        let state_file = self.state_file.clone();
        let root = self.project_root.clone();
        let execution_slots = self.execution_slots.clone();
        let scene_executor = self.scene_executor.clone();
        let jid = job_id.clone();

        std::thread::spawn(move || {
            // Backpressure: the record stays `queued` until an
            // execution slot frees (max_concurrent_gpu_jobs).
            let _slot_guard = match execution_slots.acquire(&state_file) {
                Ok(g) => g,
                Err(e) => {
                    // The job never started; record the reason instead of
                    // panicking this worker and poisoning the queue for good.
                    if let Ok(mut g) = lock_named(&jobs, "jobs", &state_file) {
                        if let Some(rec) = g.get_mut(&jid) {
                            rec.status = JobStatus::Failed;
                            rec.error = Some(e.to_string());
                        }
                        let _ = write_snapshot(&state_file, &g);
                    }
                    return;
                }
            };

            {
                let mut g = match lock_named(&jobs, "jobs", &state_file) {
                    Ok(g) => g,
                    Err(_) => return,
                };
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

            let token = CancelToken::from_flag(cancel_flag.clone());
            // Taken and released before the solve: the executor is cloned out
            // of the lock so a long solve never holds it.
            let executor = scene_executor.lock().ok().and_then(|g| g.clone());
            let res = execute_scene(&scene, &scene_hash, &jid, &root, &token, executor.as_ref());
            let mut g = match lock_named(&jobs, "jobs", &state_file) {
                Ok(g) => g,
                Err(_) => return,
            };
            if let Some(rec) = g.get_mut(&jid) {
                if cancel_flag.load(Ordering::Relaxed) {
                    // The worker has exited — that is when `cancelling`
                    // becomes `cancelled`. No receipt/results are kept
                    // for a cancelled job, whatever the solve produced.
                    rec.status = JobStatus::Cancelled;
                    rec.receipt = None;
                    rec.results = None;
                    rec.error = Some(match &res {
                        Err(e) => e.clone(),
                        Ok(_) => "cancelled; the solve finished after cancellation was \
                                  requested and its result was discarded"
                            .to_string(),
                    });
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
    /// cancelled (or is cancelling).
    ///
    /// The flag is threaded into the solve as a `CancelToken`: structured
    /// and unstructured RANS poll it at every SIMPLE iteration, the CPU
    /// LBM at every step, and GPU step ranges (bench, external LBM, the
    /// general case runner) between bounded submitted chunks of about
    /// 100 ms of steps, so at most the chunk in flight finishes. A
    /// queued job is `Cancelled` immediately (its worker checks the
    /// flag before starting). A running job becomes `Cancelling` —
    /// not `Cancelled` — until the worker actually exits, because a
    /// solver with no polling loop (panel, VLM, propwash, unsteady)
    /// finishes first; whatever it produces past the request is then
    /// discarded, never receipted, and the final `error` names the
    /// iteration/step/phase where the solve stopped.
    pub fn cancel(&self, job_id: &str) -> Result<bool, DaemonError> {
        if let Some(flag) = lock_named(&self.cancel_flags, "cancel_flags", &self.state_file)?.get(job_id) {
            flag.store(true, Ordering::Relaxed);
        }
        let mut g = lock_named(&self.jobs, "jobs", &self.state_file)?;
        if let Some(rec) = g.get_mut(job_id) {
            match rec.status {
                JobStatus::Queued => {
                    rec.status = JobStatus::Cancelled;
                    rec.error = Some("cancelled while queued; the solve never started".to_string());
                }
                JobStatus::Running => {
                    rec.status = JobStatus::Cancelling;
                }
                JobStatus::Cancelling => return Ok(true),
                _ => return Ok(false),
            }
            drop(g);
            self.persist()?;
            return Ok(true);
        }
        Err(DaemonError::NotFound(job_id.to_string()))
    }
}

// ---------------------------------------------------------------------------
// REST web surface (HTTP/1.1 over std::net; no extra dependency)
// ---------------------------------------------------------------------------

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

/// Blocking REST server for a [`PersistentJobQueue`]. One thread accepts
/// connections; each request runs on its own thread.
///
/// Routes:
/// - `GET /health` -> `{"status":"ok"}`
/// - `POST /jobs` with a CaseScene JSON body (`?force=true` forces a rerun)
///   -> `201 {"job_id": ...}`
/// - `GET /jobs/{id}` -> the job record, or 404
/// - `POST /jobs/{id}/cancel` -> `{"cancelled": bool}`
pub struct DaemonRestServer {
    queue: Arc<PersistentJobQueue>,
    listener: TcpListener,
    local_addr: std::net::SocketAddr,
}

impl DaemonRestServer {
    pub fn bind(queue: Arc<PersistentJobQueue>, addr: &str) -> Result<Self, DaemonError> {
        let listener = TcpListener::bind(addr)?;
        let local_addr = listener.local_addr()?;
        Ok(Self { queue, listener, local_addr })
    }

    pub fn local_addr(&self) -> std::net::SocketAddr {
        self.local_addr
    }

    /// Serve forever (blocking). Run it on its own thread.
    pub fn serve_forever(&self) {
        for stream in self.listener.incoming() {
            match stream {
                Ok(s) => {
                    let q = self.queue.clone();
                    std::thread::spawn(move || handle_connection(s, &q));
                }
                Err(_) => continue,
            }
        }
    }
}

/// Convenience: bind the default daemon address and serve blocking.
pub fn serve_rest(queue: Arc<PersistentJobQueue>) -> Result<std::net::SocketAddr, DaemonError> {
    let server = DaemonRestServer::bind(queue, DaemonConfig::default().bind_addr)?;
    let addr = server.local_addr();
    server.serve_forever();
    Ok(addr)
}

fn http_response(status: u16, reason: &str, body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        reason,
        body.len(),
        body
    )
    .into_bytes()
}

fn handle_connection(mut stream: TcpStream, queue: &PersistentJobQueue) {
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
    // Read headers first, then exactly Content-Length body bytes.
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => return,
        }
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > 1_048_576 {
            return;
        }
    };
    let header_text = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_text.lines();
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("").to_string();
    let mut content_length: usize = 0;
    // A `Content-Length` that does not parse is a malformed request, not a
    // request with an empty body. `.parse().unwrap_or(0)` used to swallow a typo
    // and hand the scene parser an empty body, so the client was told "invalid
    // scene JSON" for a header bug it could actually fix.
    let mut bad_content_length: Option<String> = None;
    for line in lines {
        let lower = line.to_ascii_lowercase();
        if let Some(v) = lower.strip_prefix("content-length:") {
            match v.trim().parse::<usize>() {
                Ok(n) => content_length = n,
                Err(_) => bad_content_length = Some(v.trim().to_string()),
            }
        }
    }
    let mut body: Vec<u8> = buf[header_end + 4..].to_vec();
    while body.len() < content_length {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(_) => break,
        }
    }
    body.truncate(content_length);
    let body_text = String::from_utf8_lossy(&body).into_owned();

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.clone(), String::new()),
    };
    let force = query.split('&').any(|kv| kv == "force=true");

    let (status, reason, resp_body): (u16, &str, String) = if let Some(raw) = bad_content_length {
        (
            400,
            "Bad Request",
            serde_json::json!({
                "error": format!("Content-Length '{raw}' is not a non-negative integer")
            })
            .to_string(),
        )
    } else if body.len() < content_length {
        // The peer closed the connection before the declared body arrived. The
        // bytes that did arrive are not the request.
        (
            400,
            "Bad Request",
            serde_json::json!({
                "error": format!(
                    "incomplete body: Content-Length {} but only {} bytes arrived",
                    content_length,
                    body.len()
                )
            })
            .to_string(),
        )
    } else {
        match (method.as_str(), path.as_str()) {
        ("GET", "/health") => (200, "OK", r#"{"status":"ok"}"#.to_string()),
        ("POST", "/jobs") => match CaseScene::from_json_str(&body_text) {
            Ok(scene) => match queue.submit(scene, force) {
                Ok(job_id) => (
                    201,
                    "Created",
                    serde_json::json!({ "job_id": job_id }).to_string(),
                ),
                Err(e) => (400, "Bad Request", serde_json::json!({ "error": e.to_string() }).to_string()),
            },
            Err(e) => (
                400,
                "Bad Request",
                serde_json::json!({ "error": format!("invalid scene JSON: {e}") }).to_string(),
            ),
        },
        _ if method == "GET" && path.starts_with("/jobs/") && path.ends_with("/results") => {
            let job_id = &path["/jobs/".len()..path.len() - "/results".len()];
            match queue.get(job_id) {
                Ok(rec) => {
                    // One reply shape whether or not the job has finished: the
                    // found case used to be the bare results object while the
                    // pending case was `{status, results}`, so a client had to
                    // guess which it had. `202` still says "not finished yet".
                    let done = rec.results.is_some();
                    let body = serde_json::json!({
                        "status": rec.status.as_str(),
                        "results": rec.results.unwrap_or(serde_json::Value::Null),
                        "error": rec.error,
                    })
                    .to_string();
                    if done {
                        (200, "OK", body)
                    } else {
                        (202, "Accepted", body)
                    }
                }
                Err(_) => (
                    404,
                    "Not Found",
                    serde_json::json!({ "error": format!("job '{job_id}' not found") }).to_string(),
                ),
            }
        }
        _ if method == "GET" && path.starts_with("/jobs/") => {
            let job_id = &path["/jobs/".len()..];
            match queue.get(job_id) {
                Ok(rec) => (
                    200,
                    "OK",
                    serde_json::to_string(&rec).unwrap_or_else(|_| "{}".to_string()),
                ),
                Err(_) => (
                    404,
                    "Not Found",
                    serde_json::json!({ "error": format!("job '{job_id}' not found") }).to_string(),
                ),
            }
        }
        _ if method == "POST" && path.starts_with("/jobs/") && path.ends_with("/cancel") => {
            let job_id = &path["/jobs/".len()..path.len() - "/cancel".len()];
            match queue.cancel(job_id) {
                Ok(cancelled) => (
                    200,
                    "OK",
                    serde_json::json!({ "cancelled": cancelled }).to_string(),
                ),
                Err(_) => (
                    404,
                    "Not Found",
                    serde_json::json!({ "error": format!("job '{job_id}' not found") }).to_string(),
                ),
            }
        }
        _ => (
            404,
            "Not Found",
            serde_json::json!({ "error": format!("no route for {method} {path}") }).to_string(),
        ),
        }
    };
    let _ = stream.write_all(&http_response(status, reason, &resp_body));
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Semantic validation of the persisted job store (adversarial
/// cycle 7), the jobs.json counterpart of the cycle-6 async-LBM
/// store hardening. The loader used to check JSON syntax only, so
/// a hand-edited or torn store could carry a `cancelled` record
/// with results -- served verbatim by `run.results` as fabricated
/// coefficients (measured: cl 999 from a cancelled job) -- a
/// `completed` record with no receipt, or an id/hash pair that
/// does not match its scene, which the next submit would dedupe
/// against or overwrite. Every record the queue itself writes
/// satisfies these invariants; anything else refuses to open,
/// naming the job and the inconsistency. This is consistency,
/// not authentication: a fully self-consistent hand-written
/// record is indistinguishable from a real one in a local file,
/// and is not claimed otherwise.
fn validate_job_store(
    state_file: &Path,
    jobs: &HashMap<String, JobRecord>,
) -> Result<(), DaemonError> {
    let corrupt = |detail: String| DaemonError::CorruptStore {
        state: state_file.display().to_string(),
        detail,
    };
    if jobs.len() > MAX_JOB_STORE_RECORDS {
        return Err(corrupt(format!(
            "store holds {} job records, past the {MAX_JOB_STORE_RECORDS} record \
             budget; move it aside to start with an empty store",
            jobs.len()
        )));
    }
    for (key, rec) in jobs {
        let bad = |detail: &str| corrupt(format!("job '{key}' {detail}"));
        if key != &rec.job_id {
            return Err(bad(&format!(
                "is stored under a different id than its job_id '{}'",
                rec.job_id
            )));
        }
        let scene_hash = rec
            .scene
            .canonical_hash()
            .map_err(|e| bad(&format!("scene does not hash: {e}")))?;
        if rec.scene_hash != scene_hash {
            return Err(bad(
                "scene_hash does not match its scene, so dedupe would                  return this record for a different scene",
            ));
        }
        if rec.job_id != format!("job-{}", &scene_hash[..12]) {
            return Err(bad("job_id is not the id this queue issues for its scene"));
        }
        if !rec.progress.is_finite() || !(0.0..=1.0).contains(&rec.progress) {
            return Err(bad(&format!("progress {} is outside 0..=1", rec.progress)));
        }
        if rec.residuals.iter().any(|r| !r.is_finite()) {
            return Err(bad("residuals carry a non-finite value"));
        }
        if rec.residuals.len() > MAX_JOB_RESIDUALS {
            return Err(bad(&format!(
                "residuals hold {} entries, past the {MAX_JOB_RESIDUALS} the queue records",
                rec.residuals.len()
            )));
        }
        // Residual/status agreement (cycle 10): the worker pushes
        // exactly one residual on the completion transition and
        // none on any other path, so a completed record holds at
        // most one (zero only from a pre-residual store) and
        // every other status holds none. 100_000 residuals on a
        // completed record was accepted before this.
        let residual_cap = match rec.status {
            JobStatus::Completed => 1,
            _ => 0,
        };
        if rec.residuals.len() > residual_cap {
            return Err(bad(&format!(
                "residuals hold {} entries beside status {:?}; the queue records \
                 one residual on completion and none otherwise",
                rec.residuals.len(),
                rec.status
            )));
        }
        if rec
            .error
            .as_deref()
            .is_some_and(|e| e.len() > MAX_JOB_ERROR_BYTES)
        {
            return Err(bad(&format!(
                "error is {} bytes, past the {MAX_JOB_ERROR_BYTES} byte budget \
                 for a queue error message",
                rec.error.as_deref().map_or(0, str::len)
            )));
        }
        // Progress/status agreement (cycle 9): the queue writes
        // progress 0 until completion sets exactly 1. A completed
        // record at progress 0 (or a queued one at 1) is a shape
        // no worker produced, and status polls would report it.
        let expected_progress = match rec.status {
            JobStatus::Completed => 1.0,
            _ => 0.0,
        };
        if rec.progress != expected_progress {
            return Err(bad(&format!(
                "progress {} does not agree with status {:?} (the queue writes \
                 {expected_progress} for it)",
                rec.progress, rec.status
            )));
        }
        match rec.status {
            JobStatus::Completed => {
                let receipt = rec
                    .receipt
                    .as_ref()
                    .ok_or_else(|| bad("is completed but carries no receipt"))?;
                match &rec.results {
                    None => return Err(bad("is completed but carries no results")),
                    // run.results serves this verbatim; a bare
                    // number/string is not a results payload any
                    // solver produced (cycle 9).
                    Some(v) if !v.is_object() => {
                        return Err(bad(
                            "is completed but its results are not a JSON object payload",
                        ))
                    }
                    Some(_) => {}
                }
                // Results/receipt/scene agreement (cycle 10): an
                // empty object, or results edited after the run
                // (cl 999 under the original receipt), was served
                // verbatim. Every payload this queue writes names
                // its scene hash and solver, and the receipt's
                // results_hash is the SHA-256 of the results
                // object before the results_hash key itself is
                // inserted (scene_run) or of the whole object
                // (GPU bench) — recomputable now that the
                // workspace serde_json pin round-trips floats
                // bit-exactly. Consistency, not authentication:
                // editing results and hash together still passes.
                let results = rec.results.as_ref().expect("checked above");
                let results_bytes = serde_json::to_vec(results)
                    .map_err(|e| bad(&format!("results do not serialize: {e}")))?;
                if results_bytes.len() > MAX_JOB_RESULTS_BYTES {
                    return Err(bad(&format!(
                        "results serialize to {} bytes, past the \
                         {MAX_JOB_RESULTS_BYTES} byte per-record budget",
                        results_bytes.len()
                    )));
                }
                if results.get("scene_hash").and_then(|v| v.as_str())
                    != Some(rec.scene_hash.as_str())
                    || results.get("solver").and_then(|v| v.as_str())
                        != Some(rec.scene.solver.name())
                {
                    return Err(bad(
                        "results do not name this job's scene_hash and solver; \
                         the payload does not belong to this record",
                    ));
                }
                if let Some(stated) = results.get("results_hash") {
                    if stated.as_str() != Some(receipt.results_hash.as_str()) {
                        return Err(bad(
                            "results.results_hash does not match the receipt's \
                             results_hash",
                        ));
                    }
                }
                let mut hashed = results.clone();
                if let Some(obj) = hashed.as_object_mut() {
                    obj.remove("results_hash");
                }
                let recomputed = blackbird_core::scene::sha256_hex(
                    &serde_json::to_vec(&hashed)
                        .map_err(|e| bad(&format!("results do not serialize: {e}")))?,
                );
                if recomputed != receipt.results_hash {
                    return Err(bad(
                        "receipt results_hash does not match the stored results; \
                         the payload was edited after the run or the receipt \
                         belongs to another run",
                    ));
                }
                if rec.error.is_some() {
                    return Err(bad("is completed but carries an error"));
                }
                if receipt.run_id != rec.job_id
                    || receipt.scene_hash != rec.scene_hash
                    || receipt.status != "completed"
                {
                    return Err(bad(
                        "receipt does not belong to this job (run_id/scene_hash/status)",
                    ));
                }
                // Receipt/scene agreement (cycle 9): solver, seed
                // and a sha256-shaped results_hash. The hash value
                // itself is still not recomputed on load (float
                // reserialization risk, cycle 7 note).
                if receipt.solver != rec.scene.solver.name()
                    || receipt.seed != rec.scene.seed
                    || receipt.solver_version.trim().is_empty()
                    || receipt.results_hash.len() != 64
                    || !receipt
                        .results_hash
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                {
                    return Err(bad(
                        "receipt does not agree with its scene (solver/seed/\
                         solver_version/results_hash shape)",
                    ));
                }
                let h = &receipt.headline_coefficients;
                if !h.cl.is_finite() || !h.cd.is_finite() || !h.cm.is_finite() {
                    return Err(bad("receipt headline coefficients are non-finite"));
                }
                if h.cl.abs() > MAX_HEADLINE_COEFFICIENT
                    || h.cd.abs() > MAX_HEADLINE_COEFFICIENT
                    || h.cm.abs() > MAX_HEADLINE_COEFFICIENT
                {
                    return Err(bad(&format!(
                        "receipt headline coefficients ({}, {}, {}) are past the \
                         {MAX_HEADLINE_COEFFICIENT} magnitude budget; no solver \
                         here reports a coefficient that large",
                        h.cl, h.cd, h.cm
                    )));
                }
                if receipt.host_gpu.trim().is_empty()
                    || receipt.host_gpu.len() > MAX_RECEIPT_STRING_BYTES
                    || receipt.solver_version.len() > MAX_RECEIPT_STRING_BYTES
                {
                    return Err(bad(&format!(
                        "receipt host_gpu/solver_version is empty or past the \
                         {MAX_RECEIPT_STRING_BYTES} byte budget for a receipt string"
                    )));
                }
            }
            JobStatus::Failed | JobStatus::Cancelled => {
                if rec.receipt.is_some() || rec.results.is_some() {
                    return Err(bad(
                        "is failed/cancelled but carries a receipt or results,                          which run.results would serve as a real answer",
                    ));
                }
                if rec.error.as_deref().is_none_or(|e| e.trim().is_empty()) {
                    return Err(bad("is failed/cancelled but names no error"));
                }
            }
            JobStatus::Queued | JobStatus::Running | JobStatus::Cancelling => {
                if rec.receipt.is_some() || rec.results.is_some() || rec.error.is_some() {
                    return Err(bad(
                        "is queued/running/cancelling but already carries a \
                         receipt, results, or error",
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Writes the whole queue atomically: a crash mid-write leaves the previous
/// `jobs.json` intact instead of a truncated file that `open` cannot parse.
fn write_snapshot(path: &Path, map: &HashMap<String, JobRecord>) -> std::io::Result<()> {
    let json = serde_json::to_string_pretty(map)?;
    // Byte budget on write (cycle 10): open refuses a store past
    // MAX_JOB_STORE_FILE_BYTES, so writing one poisons every
    // record in it — measured: submitting a scene with a 70 MB
    // case_name wrote a 70,015,446-byte store and the next open
    // refused the whole queue. Refuse the write instead, naming
    // the budget; the previous store stays intact and the caller
    // (submit) reports it before handing out an id.
    if json.len() as u64 > MAX_JOB_STORE_FILE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "job store would serialize to {} bytes, past the \
                 {MAX_JOB_STORE_FILE_BYTES} byte budget the next open enforces; \
                 refusing to write a store that would refuse to reopen — \
                 move the store aside or shrink the scene",
                json.len()
            ),
        ));
    }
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
    cancel: &CancelToken,
    executor: Option<&SceneExecutor>,
) -> Result<(RunReceipt, serde_json::Value, f64), String> {
    // GPU bench stays at the adapter level (see scene_run docs).
    if let Some(lbm) = gpu_lbm_params(scene) {
        let bench =
            blackbird_gpu::run_lbm_gpu_bench_cancellable(lbm.nx, lbm.ny, lbm.nz, lbm.steps, cancel)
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
    let run = match executor {
        Some(run) => run(scene, project_root, cancel),
        None => run_scene_cancellable(scene, project_root, cancel),
    };
    let mut out = run.map_err(|e| match e {
        // Keep the cancellation wording the solver produced (iterations
        // done, result discarded) as the job's error.
        SceneRunError::Cancelled(msg) => msg,
        other => other.to_string(),
    })?;
    out.receipt.run_id = job_id.to_string();
    // `run_scene` reports `"cpu"` because a solver cannot probe `wgpu`. This
    // used to overwrite it with `"daemon-cpu-queue"`, which reads like an
    // adapter name for a solve that ran on the CPU. Probing the adapter here
    // would be both slow (a wgpu instance per job) and misleading: every solver
    // this queue runs is a CPU solver, so the adapter did not run it. The one
    // GPU job -- the bench branch above -- reports its own `adapter_name`.
    out.receipt.host_gpu = "cpu: daemon queue".to_string();
    Ok((out.receipt, out.results, out.residual))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `JobStatus::as_str` is the wire name, and it is the same one serde
    /// writes. Two spellings of a status in one API is a client bug waiting to
    /// happen; this is the test that stops it.
    #[test]
    fn every_status_has_one_wire_name() {
        let all = [
            JobStatus::Queued,
            JobStatus::Running,
            JobStatus::Cancelling,
            JobStatus::Completed,
            JobStatus::Cancelled,
            JobStatus::Failed,
        ];
        for s in all {
            let serde_name = serde_json::to_value(&s)
                .expect("a unit variant serialises")
                .as_str()
                .expect("to a string")
                .to_string();
            assert_eq!(
                s.as_str(),
                serde_name,
                "`as_str` and `#[serde(rename_all)]` disagree for {s:?}"
            );
            // And the string a client sees is lower-case snake_case, per the
            // project's JSON naming rule.
            assert!(
                s.as_str().chars().all(|c| c.is_ascii_lowercase() || c == '_'),
                "{:?} is not snake_case",
                s.as_str()
            );
        }
    }

    #[test]
    fn rest_server_submits_gets_and_cancels_over_http() {
        use std::io::{Read as _, Write as _};
        let dir = std::env::temp_dir().join("blackbird_daemon_rest_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let queue = Arc::new(
            PersistentJobQueue::open(dir.join("jobs.json"), dir.clone()).unwrap(),
        );
        let server = DaemonRestServer::bind(queue.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();
        std::thread::spawn(move || server.serve_forever());
        let call = |req: &str| -> String {
            let mut s = std::net::TcpStream::connect(addr).unwrap();
            s.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            resp
        };
        let health = call("GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(health.starts_with("HTTP/1.1 200"), "health:\n{health}");
        assert!(health.contains(r#""status":"ok""#), "health:\n{health}");
        let scene_json = r#"{"schema_version":"0.1.0","case_name":"rest","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":500000.0}}"#;
        let req = format!("POST /jobs HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", scene_json.len(), scene_json);
        let created = call(&req);
        assert!(created.starts_with("HTTP/1.1 201"), "created:\n{created}");
        let body = created.split("\r\n\r\n").nth(1).unwrap_or("{}");
        let job_id: String = serde_json::from_str::<serde_json::Value>(body)
            .ok()
            .and_then(|v| v.get("job_id").and_then(|x| x.as_str()).map(str::to_string))
            .unwrap_or_default();
        assert!(job_id.starts_with("job-"), "created:\n{created}");
        let got = call(&format!("GET /jobs/{job_id} HTTP/1.1\r\nHost: x\r\n\r\n"));
        assert!(got.starts_with("HTTP/1.1 200"), "got:\n{got}");
        assert!(got.contains(&job_id), "got:\n{got}");
        let missing = call("GET /jobs/job-nope HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(missing.starts_with("HTTP/1.1 404"), "missing:\n{missing}");
        let mut status = queue.get(&job_id).unwrap().status;
        for _ in 0..200 {
            status = queue.get(&job_id).unwrap().status;
            if matches!(status, JobStatus::Completed | JobStatus::Failed) { break; }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(matches!(status, JobStatus::Completed | JobStatus::Failed));
        let cancel = call(&format!("POST /jobs/{job_id}/cancel HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n"));
        assert!(cancel.contains(r#""cancelled":false"#), "cancel:\n{cancel}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A `Content-Length` that does not parse, and a body shorter than the header
    /// declares, are malformed *requests*. They used to be answered as
    /// `invalid scene JSON` (the `unwrap_or(0)` truncation) or as a short-body
    /// parse, so the client was told its scene was wrong when its framing was.
    #[test]
    fn a_malformed_content_length_or_a_short_body_is_a_400_that_names_the_framing() {
        use std::io::{Read as _, Write as _};
        let dir = std::env::temp_dir().join("blackbird_daemon_framing_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let queue = Arc::new(
            PersistentJobQueue::open(dir.join("jobs.json"), dir.clone()).unwrap(),
        );
        let server = DaemonRestServer::bind(queue.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();
        std::thread::spawn(move || server.serve_forever());

        let bad = "POST /jobs HTTP/1.1\r\nHost: x\r\nContent-Length: lots\r\n\r\n{}";
        let mut s = std::net::TcpStream::connect(addr).unwrap();
        s.write_all(bad.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 400"), "bad header:\n{resp}");
        assert!(
            resp.contains("Content-Length") && resp.contains("lots"),
            "the error must name the header and the value: {resp}"
        );

        // Declares 500 bytes, sends 2, then closes.
        let short = "POST /jobs HTTP/1.1\r\nHost: x\r\nContent-Length: 500\r\n\r\n{}";
        let mut s = std::net::TcpStream::connect(addr).unwrap();
        s.write_all(short.as_bytes()).unwrap();
        s.shutdown(std::net::Shutdown::Write).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 400"), "short body:\n{resp}");
        assert!(
            resp.contains("incomplete body"),
            "the error must say the body was short: {resp}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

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

    /// Adversarial cycle 7: `max_concurrent_gpu_jobs` was declared
    /// but never consulted and no constructor accepted a config --
    /// every queue serialised on a bare mutex. Bands stated
    /// before measuring: with bound 1, a second long job stays
    /// `queued` while the first runs; with bound 2, two long jobs
    /// run concurrently; bound 0 and bound past the cap refuse at
    /// open by name. Long jobs are the 100k-iteration RANS scene
    /// (cancelled at the end, so the test does not wait for them).
    #[test]
    fn max_concurrent_gpu_jobs_bounds_scene_executions() {
        let long_rans = |name: &str| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"{name}","operating_point":{{"angle_of_attack_deg":0.0,"reynolds_number":1000.0}},"solver":{{"kind":"rans","rans":{{"model":"k_omega_sst","reynolds":1000.0,"freestream_u":1.0,"iterations":100000,"nx":40,"ny":20,"nz":2}}}}}}"#
            ))
            .unwrap()
        };
        let wait_status = |q: &PersistentJobQueue, id: &str, want: JobStatus| {
            for _ in 0..1000 {
                if q.get(id).unwrap().status == want {
                    return true;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            false
        };
        // Bound 1: second job queues behind the first.
        let dir = std::env::temp_dir().join("blackbird_daemon_concurrency1_test");
        let _ = std::fs::remove_dir_all(&dir);
        let q = PersistentJobQueue::open_with_config(
            dir.join("jobs.json"),
            dir.clone(),
            DaemonConfig {
                max_concurrent_gpu_jobs: 1,
                ..DaemonConfig::default()
            },
        )
        .unwrap();
        assert_eq!(q.config().max_concurrent_gpu_jobs, 1);
        let a = q.submit(long_rans("conc_a"), true).unwrap();
        assert!(wait_status(&q, &a, JobStatus::Running), "first job never ran");
        let b = q.submit(long_rans("conc_b"), true).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert_eq!(
            q.get(&b).unwrap().status,
            JobStatus::Queued,
            "bound 1 must queue the second job"
        );
        assert!(q.cancel(&a).unwrap());
        assert!(q.cancel(&b).unwrap());
        assert!(wait_status(&q, &a, JobStatus::Cancelled));
        assert!(wait_status(&q, &b, JobStatus::Cancelled));
        drop(q);
        let _ = std::fs::remove_dir_all(&dir);

        // Bound 2: both run at once.
        let dir = std::env::temp_dir().join("blackbird_daemon_concurrency2_test");
        let _ = std::fs::remove_dir_all(&dir);
        let q = PersistentJobQueue::open_with_config(
            dir.join("jobs.json"),
            dir.clone(),
            DaemonConfig {
                max_concurrent_gpu_jobs: 2,
                ..DaemonConfig::default()
            },
        )
        .unwrap();
        let a = q.submit(long_rans("conc_c"), true).unwrap();
        let b = q.submit(long_rans("conc_d"), true).unwrap();
        assert!(wait_status(&q, &a, JobStatus::Running), "job a never ran");
        assert!(
            wait_status(&q, &b, JobStatus::Running),
            "bound 2 must run the second job concurrently"
        );
        assert!(q.cancel(&a).unwrap());
        assert!(q.cancel(&b).unwrap());
        assert!(wait_status(&q, &a, JobStatus::Cancelled));
        assert!(wait_status(&q, &b, JobStatus::Cancelled));
        drop(q);
        let _ = std::fs::remove_dir_all(&dir);

        // Bounds that cannot mean anything refuse at open.
        for bad in [0, MAX_CONCURRENT_GPU_JOBS + 1] {
            let dir = std::env::temp_dir().join("blackbird_daemon_bad_config_test");
            let _ = std::fs::remove_dir_all(&dir);
            let opened = PersistentJobQueue::open_with_config(
                dir.join("jobs.json"),
                dir.clone(),
                DaemonConfig {
                    max_concurrent_gpu_jobs: bad,
                    ..DaemonConfig::default()
                },
            );
            assert!(
                matches!(opened, Err(DaemonError::BadConfig(_))),
                "bound {bad} must refuse by name"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Adversarial cycle 7: a semantically corrupt jobs store
    /// fabricated results (a cancelled record carrying
    /// `{"cl": 999}` was served verbatim by run.results). Each
    /// inconsistency the queue itself never writes now refuses to
    /// open naming the job; a consistent store still opens.
    #[test]
    fn semantically_corrupt_job_store_refuses_to_open() {
        let scene_json = r#"{"schema_version":"0.1.0","case_name":"store","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":500000.0}}"#;
        let scene = CaseScene::from_json_str(scene_json).unwrap();
        let hash = scene.canonical_hash().unwrap();
        let job_id = format!("job-{}", &hash[..12]);
        let base = JobRecord {
            job_id: job_id.clone(),
            scene: scene.clone(),
            scene_hash: hash.clone(),
            status: JobStatus::Cancelled,
            progress: 0.0,
            residuals: Vec::new(),
            receipt: None,
            results: None,
            error: Some("cancelled while queued".to_string()),
        };
        let write_and_open = |rec: JobRecord, key: &str| {
            let dir = std::env::temp_dir().join("blackbird_daemon_corrupt_store_test");
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let state = dir.join("jobs.json");
            let mut map: HashMap<String, JobRecord> = HashMap::new();
            map.insert(key.to_string(), rec);
            std::fs::write(&state, serde_json::to_string_pretty(&map).unwrap()).unwrap();
            let opened = PersistentJobQueue::open(state, dir.clone());
            let _ = std::fs::remove_dir_all(&dir);
            opened
        };
        // Consistent cancelled record opens.
        assert!(write_and_open(base.clone(), &job_id).is_ok());
        // Cancelled carrying fabricated results: refused.
        let mut rec = base.clone();
        rec.results = Some(serde_json::json!({"cl": 999.0}));
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        // Completed with no receipt/results: refused.
        let mut rec = base.clone();
        rec.status = JobStatus::Completed;
        rec.error = None;
        rec.progress = 1.0;
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        // Stored under an alien key: refused.
        assert!(matches!(
            write_and_open(base.clone(), "job-fabricated"),
            Err(DaemonError::CorruptStore { .. })
        ));
        // Scene hash that does not match the scene: refused.
        let mut rec = base.clone();
        rec.scene_hash = "0".repeat(64);
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        // Failed naming no error: refused.
        let mut rec = base.clone();
        rec.status = JobStatus::Failed;
        rec.error = None;
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        // Cycle 9: completed-shape fabrication. A consistent
        // completed record opens; each single-field lie refuses.
        // Cycle 10: the fixture is fully consistent — results
        // name the scene hash/solver and the receipt hash is the
        // real SHA-256 of the results object.
        let fixture_results = serde_json::json!({
            "cl": 0.5,
            "scene_hash": hash,
            "solver": scene.solver.name(),
        });
        let fixture_results_hash = blackbird_core::scene::sha256_hex(
            &serde_json::to_vec(&fixture_results).unwrap(),
        );
        let completed = JobRecord {
            status: JobStatus::Completed,
            progress: 1.0,
            receipt: Some(blackbird_core::RunReceipt {
                run_id: job_id.clone(),
                scene_hash: hash.clone(),
                solver: scene.solver.name().to_string(),
                solver_version: "0.1.0".to_string(),
                seed: scene.seed,
                host_gpu: "cpu: daemon queue".to_string(),
                status: "completed".to_string(),
                results_hash: fixture_results_hash,
                headline_coefficients: blackbird_core::HeadlineCoefficients {
                    cl: 0.5,
                    cd: 0.01,
                    cm: -0.1,
                    attached_flow: true,
                },
                gate_note: None,
                extensions_applied: Vec::new(),
                worker: None,
            }),
            results: Some(fixture_results),
            error: None,
            ..base.clone()
        };
        assert!(write_and_open(completed.clone(), &job_id).is_ok());
        let mut rec = completed.clone();
        rec.results = Some(serde_json::json!(999.0));
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        let mut rec = completed.clone();
        rec.progress = 0.0;
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        let mut rec = completed.clone();
        rec.receipt.as_mut().unwrap().results_hash = "garbage".to_string();
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        let mut rec = completed.clone();
        rec.receipt.as_mut().unwrap().solver = "rans".to_string();
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        let mut rec = completed.clone();
        rec.residuals = vec![0.0; MAX_JOB_RESIDUALS + 1];
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        // Cycle 10 lies: empty results, results edited under the
        // original receipt, headline past budget, residuals past
        // the one completion records, huge receipt string.
        let mut rec = completed.clone();
        rec.results = Some(serde_json::json!({}));
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        let mut rec = completed.clone();
        rec.results.as_mut().unwrap()["cl"] = serde_json::json!(999.0);
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        let mut rec = completed.clone();
        rec.receipt
            .as_mut()
            .unwrap()
            .headline_coefficients
            .cl = 1e308;
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        let mut rec = completed.clone();
        rec.residuals = vec![0.0; 100_000];
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
        let mut rec = completed;
        rec.receipt.as_mut().unwrap().host_gpu = "x".repeat(1_000_000);
        assert!(matches!(
            write_and_open(rec, &job_id),
            Err(DaemonError::CorruptStore { .. })
        ));
    }

    /// The live queue is a resource budget: each submit spawns a
    /// worker thread, so past `MAX_LIVE_JOBS` live jobs a submit
    /// refuses by name (dedupe of a live job still answers).
    #[test]
    fn queue_full_refuses_by_name_but_dedupe_still_answers() {
        let dir = std::env::temp_dir().join("blackbird_daemon_queue_full_test");
        let _ = std::fs::remove_dir_all(&dir);
        let q = PersistentJobQueue::open(dir.join("jobs.json"), dir.clone()).unwrap();
        let scene_json = r#"{"schema_version":"0.1.0","case_name":"full","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":500000.0}}"#;
        let scene = CaseScene::from_json_str(scene_json).unwrap();
        let hash = scene.canonical_hash().unwrap();
        let job_id = format!("job-{}", &hash[..12]);
        {
            let mut guard = q.jobs.lock().unwrap();
            for i in 0..MAX_LIVE_JOBS {
                let id = if i == 0 {
                    job_id.clone()
                } else {
                    format!("job-filler-{i}")
                };
                guard.insert(
                    id.clone(),
                    JobRecord {
                        job_id: id,
                        scene: scene.clone(),
                        scene_hash: hash.clone(),
                        status: JobStatus::Queued,
                        progress: 0.0,
                        residuals: Vec::new(),
                        receipt: None,
                        results: None,
                        error: None,
                    },
                );
            }
        }
        // Resubmitting the live job dedupes even when full.
        assert_eq!(q.submit(scene.clone(), false).unwrap(), job_id);
        // A new job refuses by name.
        let other = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"other","airfoil":{"kind":"naca4","code":"2412"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":500000.0}}"#,
        )
        .unwrap();
        assert!(matches!(
            q.submit(other, true),
            Err(DaemonError::QueueFull { .. })
        ));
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
        let text = match &opened {
            Ok(_) => panic!("a corrupt queue file must not be silently discarded"),
            Err(e) => e.to_string(),
        };
        assert!(
            matches!(opened, Err(DaemonError::CorruptStore { .. })),
            "a corrupt store is one class of failure, so it answers one variant: {text}"
        );
        assert!(text.contains("jobs.json"), "{text}");
        assert!(text.contains("move it aside"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// S5: cancelling a running RANS job stops the compute, not just
    /// the result. The job passes through `cancelling` (or straight to
    /// `cancelled` if the worker exits first), ends `cancelled` with no
    /// receipt/results, and the worker slot frees for the next job —
    /// all far inside the uncancelled runtime of 100,000 SIMPLE
    /// iterations.
    #[test]
    fn cancelling_a_running_rans_job_stops_the_solve_and_frees_the_worker() {
        let dir = std::env::temp_dir().join("blackbird_daemon_cancel_rans_test");
        let _ = std::fs::remove_dir_all(&dir);
        let q = PersistentJobQueue::open(dir.join("jobs.json"), dir.clone()).unwrap();
        let scene_json = r#"{"schema_version":"0.1.0","case_name":"long_rans","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"rans","rans":{"model":"k_omega_sst","reynolds":1000.0,"freestream_u":1.0,"iterations":100000,"nx":40,"ny":20,"nz":2}}}"#;
        let jid = q.submit(CaseScene::from_json_str(scene_json).unwrap(), true).unwrap();
        for _ in 0..500 {
            if q.get(&jid).unwrap().status == JobStatus::Running {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(q.get(&jid).unwrap().status, JobStatus::Running, "job never started");

        let t0 = std::time::Instant::now();
        assert!(q.cancel(&jid).unwrap(), "a running job must accept cancellation");
        let immediate = q.get(&jid).unwrap().status;
        assert!(
            matches!(immediate, JobStatus::Cancelling | JobStatus::Cancelled),
            "status right after cancel must name the in-between state, got {immediate:?}"
        );
        let mut rec = q.get(&jid).unwrap();
        for _ in 0..1000 {
            rec = q.get(&jid).unwrap();
            if rec.status == JobStatus::Cancelled {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let elapsed = t0.elapsed();
        assert_eq!(rec.status, JobStatus::Cancelled, "job never finished cancelling: {rec:?}");
        assert!(
            elapsed < std::time::Duration::from_secs(10),
            "cancel took {elapsed:?}; the SIMPLE loop must poll the token per iteration"
        );
        assert!(rec.receipt.is_none() && rec.results.is_none(), "no fabricated results: {rec:?}");
        assert!(
            rec.error.as_deref().is_some_and(|e| e.contains("cancelled")),
            "error must say it was cancelled: {:?}",
            rec.error
        );

        // The worker slot is free: a fresh job runs to completion.
        let panel = r#"{"schema_version":"0.1.0","case_name":"after_cancel","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":500000.0}}"#;
        let jid2 = q.submit(CaseScene::from_json_str(panel).unwrap(), true).unwrap();
        let mut status = q.get(&jid2).unwrap().status;
        for _ in 0..500 {
            status = q.get(&jid2).unwrap().status;
            if matches!(status, JobStatus::Completed | JobStatus::Failed) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(status, JobStatus::Completed, "worker did not free after cancel");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Cycle 6 float persistence: `jobs.json` carries typed floats
    /// (scene operating point, `progress: f32`, `residuals`,
    /// receipt headline coefficients) and an untyped results `Value`.
    /// serde_json's default f64 parser is not correctly rounded
    /// (cycle 5: cd 1.9467321829381485 reloaded 1 ulp low), so a
    /// completed job's numbers — and the scene hash its id derives
    /// from — could shift across a daemon restart. The workspace
    /// enables `float_roundtrip`; this pins the whole record
    /// bit-exact through the real store file, including that the
    /// stored `results_hash` still verifies against reloaded results
    /// and the reloaded scene still hashes to `scene_hash`. The
    /// record is written in the pre-existing bare-map shape, which
    /// is also the old-store compatibility proof: no format change.
    #[test]
    fn jobs_store_round_trips_floats_bit_exactly_across_restart() {
        let dir = std::env::temp_dir().join(format!(
            "blackbird_daemon_float_persist_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state = dir.join("jobs.json");

        let scene_json = r#"{"schema_version":"0.1.0","case_name":"ulp","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":1.9467321829381485,"reynolds_number":123456789.12345679}}"#;
        let scene = CaseScene::from_json_str(scene_json).unwrap();
        let scene_hash = scene.canonical_hash().unwrap();
        let job_id = format!("job-{}", &scene_hash[..12]);

        // Adversarial + deterministic random finite bit patterns.
        let mut residuals: Vec<f64> = vec![
            1.9467321829381485,
            0.016267546307702215,
            -6.920632245055456e-06,
            -0.0,
            5e-324,
            f64::MAX,
        ];
        let mut state_bits: u64 = 0x243f_6a88_85a3_08d3;
        while residuals.len() < 2_000 {
            state_bits = state_bits
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = f64::from_bits(state_bits ^ (state_bits >> 29));
            if v.is_finite() {
                residuals.push(v);
            }
        }
        // Cycle 10 store agreement: results name the scene hash
        // and solver and hash to the receipt; the record's own
        // residuals hold the one completion residual, so the
        // 2_000 tricky floats ride in results.
        let results = serde_json::json!({
            "cd": 1.9467321829381485,
            "cl": 0.016267546307702215,
            "cs": -6.920632245055456e-06,
            "scene_hash": scene_hash,
            "solver": "panel_2d",
            "residuals": residuals,
        });
        let receipt = RunReceipt {
            run_id: job_id.clone(),
            scene_hash: scene_hash.clone(),
            solver: "panel_2d".to_string(),
            solver_version: "0.1.0".to_string(),
            seed: 0,
            host_gpu: "cpu: daemon queue".to_string(),
            status: "completed".to_string(),
            results_hash: blackbird_core::sha256_hex(&serde_json::to_vec(&results).unwrap()),
            headline_coefficients: blackbird_core::HeadlineCoefficients {
                cl: 0.016267546307702215,
                cd: 1.9467321829381485,
                cm: -6.920632245055456e-06,
                attached_flow: true,
            },
            gate_note: None,
            extensions_applied: Vec::new(),
            worker: None,
        };
        let record = JobRecord {
            job_id: job_id.clone(),
            scene,
            scene_hash: scene_hash.clone(),
            status: JobStatus::Completed,
            // Progress is a 0..=1 fraction (store validation refuses
            // anything past it since cycle 7); the tricky float is
            // pinned via alpha/residuals/headline/results below.
            progress: 1.0,
            residuals: vec![residuals[0]],
            receipt: Some(receipt),
            results: Some(results),
            error: None,
        };
        let mut map: HashMap<String, JobRecord> = HashMap::new();
        map.insert(job_id.clone(), record);
        write_snapshot(&state, &map).unwrap();

        // Restart: reopen from the file alone.
        let q = PersistentJobQueue::open(state.clone(), dir.clone()).unwrap();
        let back = q.get(&job_id).unwrap();
        assert_eq!(back.status, JobStatus::Completed);
        assert_eq!(
            back.scene.operating_point.angle_of_attack_deg.to_bits(),
            1.9467321829381485_f64.to_bits(),
            "scene alpha shifted across restart"
        );
        assert_eq!(
            back.scene.canonical_hash().unwrap(),
            scene_hash,
            "reloaded scene must hash to the id it was submitted under"
        );
        assert_eq!(back.progress.to_bits(), 1.0_f32.to_bits());
        assert_eq!(back.residuals.len(), 1);
        assert_eq!(back.residuals[0].to_bits(), residuals[0].to_bits());
        let stored_floats = back.results.as_ref().unwrap()["residuals"]
            .as_array()
            .unwrap();
        assert_eq!(stored_floats.len(), residuals.len());
        for (got, want) in stored_floats.iter().zip(residuals.iter()) {
            assert_eq!(
                got.as_f64().unwrap().to_bits(),
                want.to_bits(),
                "float {want:?} shifted"
            );
        }
        let receipt = back.receipt.as_ref().unwrap();
        assert_eq!(
            receipt.headline_coefficients.cd.to_bits(),
            1.9467321829381485_f64.to_bits()
        );
        assert_eq!(
            receipt.headline_coefficients.cl.to_bits(),
            0.016267546307702215_f64.to_bits()
        );
        assert_eq!(
            receipt.headline_coefficients.cm.to_bits(),
            (-6.920632245055456e-06_f64).to_bits()
        );
        let results = back.results.as_ref().unwrap();
        assert_eq!(
            results["cd"].as_f64().unwrap().to_bits(),
            1.9467321829381485_f64.to_bits()
        );
        assert_eq!(
            blackbird_core::sha256_hex(&serde_json::to_vec(results).unwrap()),
            receipt.results_hash,
            "stored results_hash must verify against the reloaded results"
        );
        // A second persist/reload cycle is a fixed point, not a drift.
        let q2 = PersistentJobQueue::open(state, dir.clone()).unwrap();
        assert_eq!(
            q2.get(&job_id)
                .unwrap()
                .receipt
                .unwrap()
                .headline_coefficients
                .cd
                .to_bits(),
            1.9467321829381485_f64.to_bits()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}


    /// A store that does not parse names the file and the remedy.
    ///
    /// Every other corruption path in this file answers `CorruptStore` with
    /// the state path in it. An unparseable store used to escape as
    /// `DaemonError::Json` through `?`, so the operator saw
    /// `JSON error: invalid type: map, expected a string at line 3 column 4`
    /// with no filename — and a hand-edited store is exactly how that happens.
    #[test]
    fn an_unparseable_store_names_the_file_and_the_remedy() {
        let dir = std::env::temp_dir().join("blackbird_daemon_unparseable_store");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state = dir.join("jobs.json");
        // A list where the store expects a map keyed by job id.
        std::fs::write(&state, "{\n  \"jobs\": [ {\"job_id\": \"job-1\"} ]\n}").unwrap();
        let err = match PersistentJobQueue::open(state.clone(), dir.clone()) {
            Ok(_) => panic!("a store that does not parse must refuse to open"),
            Err(e) => e,
        };
        let text = err.to_string();
        assert!(
            matches!(err, DaemonError::CorruptStore { .. }),
            "the refusal must be CorruptStore, not a bare JSON error: {text}"
        );
        assert!(
            text.contains("jobs.json"),
            "the refusal must name the file: {text}"
        );
        assert!(
            text.contains("move it aside"),
            "the refusal must name the remedy: {text}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The seam that makes `run.submit` extension-aware: a queued scene runs
    /// through whatever executor the adapter installed, not through the
    /// hard-coded direct path. Without this, an MCP `run.submit` inside a
    /// modded server would solve the unmodded scene and report it as the same
    /// case.
    #[test]
    fn a_queued_job_runs_through_the_installed_executor() {
        let dir = std::env::temp_dir().join("blackbird_daemon_executor_test");
        let _ = std::fs::remove_dir_all(&dir);
        let q = PersistentJobQueue::open(dir.join("jobs.json"), dir.clone()).unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = calls.clone();
        q.set_scene_executor(Arc::new(move |scene, _root, _cancel| {
            seen.fetch_add(1, Ordering::SeqCst);
            // The scene the executor is handed is the submitted one, whole.
            assert_eq!(scene.case_name, "executor");
            // A distinct error proves the executor ran instead of the solver:
            // the solver would have completed this scene.
            Err(SceneRunError::Serialize(
                "the executor ran this scene, not the solver".to_string(),
            ))
        }));
        let scene_json = r#"{"schema_version":"0.1.0","case_name":"executor","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":500000.0}}"#;
        let jid = q
            .submit(CaseScene::from_json_str(scene_json).unwrap(), false)
            .unwrap();
        let mut status = q.get(&jid).unwrap().status;
        for _ in 0..200 {
            status = q.get(&jid).unwrap().status;
            if matches!(
                status,
                JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
            ) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "the installed executor was never called"
        );
        let rec = q.get(&jid).unwrap();
        assert_eq!(status, JobStatus::Failed);
        assert_eq!(rec.status, JobStatus::Failed);
        assert!(
            rec.error
                .as_deref()
                .unwrap_or_default()
                .contains("the executor ran this scene"),
            "{:?}",
            rec.error
        );
        // A failed job keeps no receipt and no results: nothing to mistake for
        // a solve.
        assert!(rec.receipt.is_none() && rec.results.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The structures solver queues and solves through the shared run path
    /// (materials resolved beside the project root), reports zero aero
    /// coefficients with `attached_flow=false`, and fails naming the
    /// structural blocker when the scene references an unknown material.
    #[test]
    fn structures_scene_runs_and_fails_through_the_job_queue() {
        let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let dir = std::env::temp_dir().join("blackbird_daemon_structures_test");
        let _ = std::fs::remove_dir_all(&dir);
        let q = PersistentJobQueue::open(dir.join("jobs.json"), repo_root.clone()).unwrap();
        let wait_done = |q: &PersistentJobQueue, id: &str| -> JobStatus {
            for _ in 0..500 {
                let s = q.get(id).unwrap().status;
                if matches!(
                    s,
                    JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
                ) {
                    return s;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            q.get(id).unwrap().status
        };

        let wrapper = std::fs::read_to_string(
            repo_root
                .join("cases")
                .join("structures_parity")
                .join("scene.json"),
        )
        .unwrap();
        let id = q
            .submit(CaseScene::from_json_str(&wrapper).unwrap(), false)
            .unwrap();
        assert_eq!(wait_done(&q, &id), JobStatus::Completed);
        let rec = q.get(&id).unwrap();
        let receipt = rec.receipt.as_ref().expect("receipt");
        assert_eq!(receipt.solver, "structures");
        let h = &receipt.headline_coefficients;
        assert_eq!((h.cl, h.cd, h.cm, h.attached_flow), (0.0, 0.0, 0.0, false));
        let results = rec.results.as_ref().expect("results");
        let disp = results["structures"]["max_displacement_m"]
            .as_f64()
            .expect("max displacement");
        assert!((disp - 0.0004).abs() < 0.00004, "tip displacement {disp}");
        assert!(results["structures_headline_note"]
            .as_str()
            .expect("headline note")
            .contains("no aero coefficients"));

        let inner_raw = std::fs::read_to_string(
            repo_root
                .join("cases")
                .join("structures_cantilever")
                .join("scene.json"),
        )
        .unwrap();
        let mut inner: serde_json::Value = serde_json::from_str(&inner_raw).unwrap();
        inner["material"] = serde_json::json!("Unobtainium 9000");
        let bad = serde_json::json!({
            "schema_version": "0.1.0",
            "case_name": "daemon_structures_bad_material",
            "operating_point": {"angle_of_attack_deg": 0.0, "reynolds_number": 1.0},
            "solver": {"kind": "structures", "scene": inner},
        });
        let bad_id = q
            .submit(CaseScene::from_json_str(&bad.to_string()).unwrap(), false)
            .unwrap();
        assert_eq!(wait_done(&q, &bad_id), JobStatus::Failed);
        let rec = q.get(&bad_id).unwrap();
        assert!(
            rec.error
                .as_deref()
                .unwrap_or_default()
                .contains("missing_material"),
            "{:?}",
            rec.error
        );
        assert!(rec.receipt.is_none() && rec.results.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }