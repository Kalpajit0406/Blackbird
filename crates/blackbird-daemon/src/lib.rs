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
            JobStatus::Completed => "completed",
            JobStatus::Cancelled => "cancelled",
            JobStatus::Failed => "failed",
        }
    }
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
        lock_named(&self.cancel_flags, "cancel_flags", &self.state_file)?
            .insert(job_id.clone(), cancel_flag.clone());

        let jobs = self.jobs.clone();
        let state_file = self.state_file.clone();
        let root = self.project_root.clone();
        let gpu_lock = self.gpu_lock.clone();
        let jid = job_id.clone();

        std::thread::spawn(move || {
            let _gpu_guard = match lock_named(&gpu_lock, "gpu_lock", &state_file) {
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

            let res = execute_scene(&scene, &scene_hash, &jid, &root);
            let mut g = match lock_named(&jobs, "jobs", &state_file) {
                Ok(g) => g,
                Err(_) => return,
            };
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
        if let Some(flag) = lock_named(&self.cancel_flags, "cancel_flags", &self.state_file)?.get(job_id) {
            flag.store(true, Ordering::Relaxed);
        }
        let mut g = lock_named(&self.jobs, "jobs", &self.state_file)?;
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
