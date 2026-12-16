//! The remote worker: a small HTTP/1.1 server that accepts case bundles,
//! runs them through the existing `run_scene` / extension-host path, and
//! returns a hash-pinned result bundle.
//!
//! It is deliberately one job at a time (`MAX_CONCURRENT_JOBS = 1`): every
//! solver in this workspace is CPU or single-GPU, and the sealed governor
//! ceiling applies to the whole process. Queued jobs wait in `queued` until
//! the running job finishes.
//!
//! Authentication is a bearer token on every route except `GET /health`.
//! The token is compared without short-circuiting and is never logged or
//! echoed in an error.

use std::collections::{BTreeMap, VecDeque};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use blackbird_core::{CancelToken, RunReceipt, WorkerIdentity};
use blackbird_ext_host::registry::{BootProfile, ExtensionRegistry};
use blackbird_ext_host::scene_host::ExtRunError;
use blackbird_solvers::{gpu_lbm_params, SceneRunError};

use crate::bundle::{
    build_artifacts, resolve_bundle, Artifact, BundleExtensionPin, CaseBundle, ResolvedBundle,
    ResultBundle, DEFAULT_MAX_BUNDLE_BYTES,
};
use crate::error::RemoteError;

/// Jobs run one at a time; this is the queue depth the protocol states.
pub const MAX_CONCURRENT_JOBS: usize = 1;
/// Header bytes accepted before a request is refused.
const MAX_HEADER_BYTES: usize = 1_048_576;

/// Worker configuration.
#[derive(Debug, Clone)]
pub struct WorkerConfig {
    /// Address to bind, for example `127.0.0.1:7841` or `127.0.0.1:0`.
    pub bind: String,
    /// Bearer token every route except `/health` requires.
    pub token: String,
    /// Project root: discovery root for `extensions/`, working directory
    /// for the job sandboxes.
    pub project_root: PathBuf,
    /// Extension boot profile.
    pub profile: BootProfile,
    /// Extra discovery roots (`--ext-dir`).
    pub ext_dirs: Vec<PathBuf>,
    /// Decoded-size cap for one submitted bundle.
    pub max_bundle_bytes: usize,
    /// Where job sandboxes live; defaults to `<project_root>/.blackbird/remote/jobs`.
    pub work_dir: Option<PathBuf>,
}

impl WorkerConfig {
    pub fn new(bind: impl Into<String>, token: impl Into<String>, project_root: impl Into<PathBuf>) -> Self {
        Self {
            bind: bind.into(),
            token: token.into(),
            project_root: project_root.into(),
            profile: BootProfile::Standard,
            ext_dirs: Vec::new(),
            max_bundle_bytes: DEFAULT_MAX_BUNDLE_BYTES,
            work_dir: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobStatus {
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl JobStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            JobStatus::Queued => "queued",
            JobStatus::Running => "running",
            JobStatus::Done => "done",
            JobStatus::Failed => "failed",
            JobStatus::Cancelled => "cancelled",
        }
    }
}

/// The public view of one job (`GET /jobs/<id>`).
#[derive(Debug, Clone)]
pub struct JobSnapshot {
    pub job_id: String,
    pub status: JobStatus,
    pub progress: f32,
    pub events: Vec<serde_json::Value>,
    pub log_tail: String,
    pub error: Option<String>,
    pub scene_hash: String,
    pub solver: String,
    pub cancel_latency_ms: Option<f64>,
}

struct Job {
    job_id: String,
    status: JobStatus,
    progress: f32,
    events: Vec<serde_json::Value>,
    log_tail: String,
    error: Option<String>,
    scene_hash: String,
    solver: String,
    cancel: CancelToken,
    cancel_requested_at: Option<Instant>,
    cancel_latency_ms: Option<f64>,
    receipt: Option<RunReceipt>,
    results: Option<serde_json::Value>,
    artifacts: Vec<Artifact>,
    sandbox: PathBuf,
}

impl Job {
    fn snapshot(&self) -> JobSnapshot {
        JobSnapshot {
            job_id: self.job_id.clone(),
            status: self.status,
            progress: self.progress,
            events: self.events.clone(),
            log_tail: self.log_tail.clone(),
            error: self.error.clone(),
            scene_hash: self.scene_hash.clone(),
            solver: self.solver.clone(),
            cancel_latency_ms: self.cancel_latency_ms,
        }
    }
}

struct WorkItem {
    job_id: String,
    bundle: ResolvedBundle,
}

struct QueueState {
    jobs: BTreeMap<String, Job>,
    pending: VecDeque<WorkItem>,
}

struct WorkerState {
    config: WorkerConfig,
    registry: Mutex<ExtensionRegistry>,
    profile_label: String,
    gpu_adapter: String,
    loaded_extensions: Vec<serde_json::Value>,
    interner: Mutex<QueueState>,
    wake: Condvar,
    next_job: AtomicU64,
    stop: AtomicBool,
}

impl WorkerState {
    fn queue_depth(&self) -> usize {
        self.interner
            .lock()
            .expect("queue lock")
            .pending
            .len()
    }
}

/// A running worker. Dropping the handle does not stop the threads; call
/// [`WorkerHandle::shutdown`] for a clean stop.
pub struct WorkerHandle {
    pub addr: SocketAddr,
    pub token: String,
    state: Arc<WorkerState>,
    accept_thread: Option<std::thread::JoinHandle<()>>,
    worker_thread: Option<std::thread::JoinHandle<()>>,
}

impl WorkerHandle {
    /// Base URL a client can use, e.g. `http://127.0.0.1:7841`.
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Stops accepting, wakes the job loop, waits for the in-flight job,
    /// and joins every job thread.
    pub fn shutdown(mut self) {
        self.stop_impl();
    }

    fn stop_impl(&mut self) {
        self.state.stop.store(true, Ordering::SeqCst);
        // Poke the listener with a short connection so `accept` returns if
        // it is blocking on some platform quirks.
        let _ = TcpStream::connect_timeout(
            &self.addr,
            Duration::from_millis(200),
        );
        {
            let mut q = self.state.interner.lock().expect("queue lock");
            q.pending.clear();
            self.state.wake.notify_all();
        }
        if let Some(t) = self.accept_thread.take() {
            let _ = t.join();
        }
        if let Some(t) = self.worker_thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        if self.accept_thread.is_some() || self.worker_thread.is_some() {
            self.stop_impl();
        }
    }
}

/// Starts a worker: binds, boots the extension registry, and starts the
/// accept and job loops. Returns once the socket is listening.
pub fn start_worker(config: WorkerConfig) -> Result<WorkerHandle, RemoteError> {
    if config.token.is_empty() {
        return Err(RemoteError::InvalidBundle(
            "worker token must not be empty; pass --token or --token-env".to_string(),
        ));
    }
    config.resource_ceiling_check()?;

    let listener = TcpListener::bind(&config.bind)
        .map_err(|e| RemoteError::Io(format!("binding {}: {e}", config.bind)))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| RemoteError::Io(format!("nonblocking listener: {e}")))?;
    let addr = listener
        .local_addr()
        .map_err(|e| RemoteError::Io(format!("local_addr: {e}")))?;

    let mut registry = ExtensionRegistry::new(&config.project_root);
    for dir in &config.ext_dirs {
        if !dir.is_dir() {
            return Err(RemoteError::Io(format!(
                "--ext-dir {} is not a directory",
                dir.display()
            )));
        }
        registry.add_root("flag", dir);
    }
    registry.set_profile(config.profile.clone());
    let report = registry
        .boot()
        .map_err(|e| RemoteError::Io(format!("extension boot: {e}")))?;
    let loaded_extensions: Vec<serde_json::Value> = registry
        .list(&[])
        .into_iter()
        .filter(|s| matches!(s.state, blackbird_ext_host::ExtensionState::Loaded))
        .map(|s| {
            serde_json::json!({
                "id": s.id,
                "version": s.version,
                "backend": s.backend,
                "name": s.name,
            })
        })
        .collect();
    let profile_label = report.profile.clone();
    let gpu_adapter = blackbird_gpu::probe_gpu()
        .map(|g| g.name)
        .unwrap_or_else(|_| "CPU-only / no wgpu adapter".to_string());

    let pending = VecDeque::new();
    let state = Arc::new(WorkerState {
        config,
        registry: Mutex::new(registry),
        profile_label,
        gpu_adapter,
        loaded_extensions,
        interner: Mutex::new(QueueState {
            jobs: BTreeMap::new(),
            pending,
        }),
        wake: Condvar::new(),
        next_job: AtomicU64::new(1),
        stop: AtomicBool::new(false),
    });

    let accept_state = Arc::clone(&state);
    let accept_thread = std::thread::Builder::new()
        .name("blackbird-worker-accept".to_string())
        .spawn(move || accept_loop(listener, accept_state))
        .map_err(|e| RemoteError::Io(format!("spawning accept thread: {e}")))?;

    let loop_state = Arc::clone(&state);
    let worker_thread = std::thread::Builder::new()
        .name("blackbird-worker-jobs".to_string())
        .spawn(move || job_loop(loop_state))
        .map_err(|e| RemoteError::Io(format!("spawning job thread: {e}")))?;

    let token = state.config.token.clone();
    Ok(WorkerHandle {
        addr,
        token,
        state,
        accept_thread: Some(accept_thread),
        worker_thread: Some(worker_thread),
    })
}

impl WorkerConfig {
    fn resource_ceiling_check(&self) -> Result<(), RemoteError> {
        if self.max_bundle_bytes == 0 {
            return Err(RemoteError::InvalidBundle(
                "max_bundle_bytes must be greater than zero".to_string(),
            ));
        }
        Ok(())
    }
}

fn accept_loop(listener: TcpListener, state: Arc<WorkerState>) {
    while !state.stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let st = Arc::clone(&state);
                // One short-lived thread per connection so a slow client
                // cannot stall status polling from another.
                let _ = std::thread::Builder::new()
                    .name("blackbird-worker-conn".to_string())
                    .spawn(move || {
                        let _ = stream.set_nonblocking(false);
                        handle_connection(stream, &st);
                    });
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                if state.stop.load(Ordering::SeqCst) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

fn job_loop(state: Arc<WorkerState>) {
    loop {
        let item = {
            let mut q = state.interner.lock().expect("queue lock");
            loop {
                if let Some(item) = q.pending.pop_front() {
                    break Some(item);
                }
                if state.stop.load(Ordering::SeqCst) {
                    break None;
                }
                let (guard, _timeout) = state
                    .wake
                    .wait_timeout(q, Duration::from_millis(100))
                    .expect("queue wait");
                q = guard;
            }
        };
        let Some(item) = item else { break };
        // One job at a time: run it on this dedicated loop thread, so the
        // next `pending` item cannot start until this one is finished.
        run_job(item, &state);
    }
}

fn run_job(item: WorkItem, state: &WorkerState) {
    let WorkItem { job_id, bundle } = item;

    {
        let mut q = state.interner.lock().expect("queue lock");
        if let Some(job) = q.jobs.get_mut(&job_id) {
            if job.cancel.is_cancelled() {
                job.status = JobStatus::Cancelled;
                job.error = Some("cancelled before the job started".to_string());
                job.cancel_latency_ms = job
                    .cancel_requested_at
                    .map(|t| t.elapsed().as_secs_f64() * 1000.0);
                return;
            }
            job.status = JobStatus::Running;
            job.progress = 0.05;
        }
    }

    let cancel = {
        let q = state.interner.lock().expect("queue lock");
        q.jobs
            .get(&job_id)
            .map(|j| j.cancel.clone())
            .unwrap_or_default()
    };

    // Extension pins from the bundle are checked before any solve, naming
    // the extension and both hashes on a mismatch.
    if let Err(err) = check_bundle_pins(&state.registry, &bundle.extension_pins) {
        finish_failed(state, &job_id, err.to_string());
        return;
    }

    let sandbox = {
        let q = state.interner.lock().expect("queue lock");
        q.jobs
            .get(&job_id)
            .map(|j| j.sandbox.clone())
            .unwrap_or_default()
    };

    let outcome = execute_resolved(state, &bundle, &sandbox, &job_id, &cancel);

    let mut q = state.interner.lock().expect("queue lock");
    let Some(job) = q.jobs.get_mut(&job_id) else {
        return;
    };
    match outcome {
        Ok((receipt, results)) => {
            // A cancellation that arrived after the solver finished (panel,
            // VLM and friends do not poll) still discards the result.
            if job.cancel.is_cancelled() {
                job.status = JobStatus::Cancelled;
                job.error = Some(format!(
                    "cancelled after the solve completed; the result for `{job_id}` was discarded"
                ));
            } else {
                match build_artifacts(&receipt, &results) {
                    Ok(artifacts) => {
                        job.receipt = Some(receipt);
                        job.results = Some(results);
                        job.artifacts = artifacts;
                        job.status = JobStatus::Done;
                        job.progress = 1.0;
                    }
                    Err(e) => {
                        job.status = JobStatus::Failed;
                        job.error = Some(e.to_string());
                    }
                }
            }
        }
        Err(err) => match err {
            RemoteError::JobCancelled { message, .. } => {
                job.status = JobStatus::Cancelled;
                job.error = Some(message);
            }
            other => {
                job.status = JobStatus::Failed;
                job.error = Some(other.to_string());
            }
        },
    }
    if job.status == JobStatus::Cancelled {
        job.cancel_latency_ms = job
            .cancel_requested_at
            .map(|t| t.elapsed().as_secs_f64() * 1000.0);
    }
}

fn finish_failed(state: &WorkerState, job_id: &str, message: String) {
    let mut q = state.interner.lock().expect("queue lock");
    if let Some(job) = q.jobs.get_mut(job_id) {
        job.status = JobStatus::Failed;
        job.error = Some(message);
    }
}

fn check_bundle_pins(
    registry: &Mutex<ExtensionRegistry>,
    pins: &[BundleExtensionPin],
) -> Result<(), RemoteError> {
    if pins.is_empty() {
        return Ok(());
    }
    let reg = registry.lock().expect("registry lock");
    for pin in pins {
        match reg.inspect(&pin.id) {
            Ok(detail) => {
                if detail.manifest_sha256 != pin.sha256 {
                    return Err(RemoteError::ExtensionPinMismatch {
                        id: pin.id.clone(),
                        requested: pin.sha256.clone(),
                        available: detail.manifest_sha256,
                    });
                }
                // A manifest hash match is not enough: a discovered but
                // unloaded extension would run the scene unmodded, which is
                // exactly what a pin exists to prevent.
                if !matches!(detail.summary.state, blackbird_ext_host::ExtensionState::Loaded) {
                    return Err(RemoteError::ExtensionPinMissing {
                        id: pin.id.clone(),
                        reason: format!(
                            "the worker discovered it (manifest sha256 {}) but it is not \
                             loaded; boot the worker with a profile that loads it",
                            detail.manifest_sha256
                        ),
                    });
                }
            }
            Err(e) => {
                return Err(RemoteError::ExtensionPinMissing {
                    id: pin.id.clone(),
                    reason: e.to_string(),
                });
            }
        }
    }
    Ok(())
}

/// Runs the resolved bundle on the existing path. Mirrors the daemon's
/// `execute_scene` GPU-bench branch so the two adapters agree.
fn execute_resolved(
    state: &WorkerState,
    bundle: &ResolvedBundle,
    sandbox: &Path,
    job_id: &str,
    cancel: &CancelToken,
) -> Result<(RunReceipt, serde_json::Value), RemoteError> {
    if let Some(lbm) = gpu_lbm_params(&bundle.scene) {
        let bench = blackbird_gpu::run_lbm_gpu_bench_cancellable(
            lbm.nx, lbm.ny, lbm.nz, lbm.steps, cancel,
        )
        .map_err(|e| {
            if cancel.is_cancelled() {
                RemoteError::JobCancelled {
                    job_id: job_id.to_string(),
                    message: format!("cancelled during gpu_lbm_bench: {e}"),
                }
            } else {
                RemoteError::JobFailed {
                    job_id: job_id.to_string(),
                    message: e.to_string(),
                }
            }
        })?;
        let atmo = bundle
            .scene
            .atmosphere
            .evaluate()
            .map_err(|e| RemoteError::JobFailed {
                job_id: job_id.to_string(),
                message: e.to_string(),
            })?;
        let results = serde_json::json!({
            "scene_hash": bundle.scene_hash,
            "solver": bundle.scene.solver.name(),
            "atmosphere": atmo,
            "gpu_lbm_bench": bench,
            "note": "benchmark only; not a validated body-flow LBM solve. The headline \
                     coefficients are zero because a lattice benchmark measures throughput, \
                     not forces: the measured number is gpu_lbm_bench.mlups.",
        });
        let mut receipt = blackbird_solvers::build_receipt(
            &bundle.scene,
            &bundle.scene_hash,
            job_id.to_string(),
            bench.adapter_name.clone(),
            &results,
            blackbird_core::HeadlineCoefficients {
                cl: 0.0,
                cd: 0.0,
                cm: 0.0,
                attached_flow: false,
            },
        )
        .map_err(|e| RemoteError::JobFailed {
            job_id: job_id.to_string(),
            message: e.to_string(),
        })?;
        receipt.worker = Some(worker_identity(state));
        return Ok((receipt, results));
    }

    let state_ref = state;
    let mut registry = state_ref.registry.lock().expect("registry lock");
    let q_arc = state_ref;
    let out = blackbird_ext_host::run_scene_with_extensions_events(
        &mut registry,
        &bundle.scene,
        sandbox,
        cancel,
        |ev| {
            let mut guard = q_arc.interner.lock().expect("queue lock");
            if let Some(job) = guard.jobs.get_mut(job_id) {
                if let Ok(value) = serde_json::to_value(&ev) {
                    job.events.push(value);
                    if job.events.len() > 512 {
                        job.events.drain(..job.events.len() - 512);
                    }
                }
                job.progress = match ev {
                    blackbird_solvers::ProgressEvent::TierChosen { .. } => 0.15,
                    blackbird_solvers::ProgressEvent::IterationResidual { .. } => 0.5,
                    blackbird_solvers::ProgressEvent::RunningCoefficients { .. } => 0.8,
                    blackbird_solvers::ProgressEvent::Done { .. } => 0.95,
                };
            }
        },
    );
    drop(registry);

    let out = match out {
        Ok(out) => out,
        Err(ExtRunError::Scene(SceneRunError::Cancelled(msg))) => {
            return Err(RemoteError::JobCancelled {
                job_id: job_id.to_string(),
                message: msg,
            })
        }
        Err(other) => {
            if cancel.is_cancelled() {
                return Err(RemoteError::JobCancelled {
                    job_id: job_id.to_string(),
                    message: format!("cancelled: {other}"),
                });
            }
            return Err(RemoteError::JobFailed {
                job_id: job_id.to_string(),
                message: other.to_string(),
            });
        }
    };

    let mut receipt = out.receipt;
    receipt.run_id = job_id.to_string();
    // The worker probes the adapter once at start; every job reports the
    // same adapter string the local CLI would probe.
    receipt.host_gpu = state_ref.gpu_adapter.clone();
    receipt.worker = Some(worker_identity(state_ref));
    Ok((receipt, out.results))
}

fn worker_identity(state: &WorkerState) -> WorkerIdentity {
    let host = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "localhost".to_string());
    WorkerIdentity {
        host,
        blackbird_version: env!("CARGO_PKG_VERSION").to_string(),
        blackbird_commit: option_env!("BLACKBIRD_COMMIT").map(str::to_string),
        gpu_adapter: state.gpu_adapter.clone(),
        profile: state.profile_label.clone(),
    }
}

/// Constant-time byte comparison for the bearer token: every byte of both
/// sides is examined, so equality takes the same path for a prefix match as
/// for a full mismatch. Shared with the MCP HTTP transport
/// (`blackbird_mcp::http`) so both servers compare tokens one way.
pub fn tokens_equal(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut diff = (ab.len() ^ bb.len()) as u8;
    let n = ab.len().max(bb.len());
    for i in 0..n {
        let x = ab.get(i).copied().unwrap_or(0);
        let y = bb.get(i).copied().unwrap_or(0);
        diff |= x ^ y;
    }
    diff == 0
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn http_response(status: u16, reason: &str, body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

fn json_error(code: &str, message: impl Into<String>) -> String {
    serde_json::json!({ "code": code, "error": message.into() }).to_string()
}

fn handle_connection(mut stream: TcpStream, state: &WorkerState) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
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
        if buf.len() > MAX_HEADER_BYTES {
            let resp = http_response(
                431,
                "Request Header Fields Too Large",
                &json_error("header_too_large", "request headers exceed 1 MiB"),
            );
            let _ = stream.write_all(&resp);
            let _ = stream.flush();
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
    let mut bad_content_length: Option<String> = None;
    let mut authorization: Option<String> = None;
    for line in lines {
        let lower = line.to_ascii_lowercase();
        if let Some(v) = lower.strip_prefix("content-length:") {
            match v.trim().parse::<usize>() {
                Ok(n) => content_length = n,
                Err(_) => bad_content_length = Some(v.trim().to_string()),
            }
        } else if lower.starts_with("authorization:") {
            // Only the header *name* is case-insensitive; the bearer token
            // value is compared byte-for-byte, so take it from the original
            // line rather than the lowercased copy.
            if let Some((_, value)) = line.split_once(':') {
                authorization = Some(value.trim().to_string());
            }
        }
    }

    if let Some(raw) = bad_content_length {
        let resp = http_response(
            400,
            "Bad Request",
            &json_error(
                "bad_content_length",
                format!("Content-Length '{raw}' is not a non-negative integer"),
            ),
        );
        let _ = stream.write_all(&resp);
        let _ = stream.flush();
        return;
    }

    let hard_cap = state.config.max_bundle_bytes.saturating_add(4096);
    if content_length > hard_cap {
        let resp = http_response(
            413,
            "Payload Too Large",
            &json_error(
                "bundle_too_large",
                format!(
                    "body of {content_length} bytes exceeds the {} byte bundle cap",
                    state.config.max_bundle_bytes
                ),
            ),
        );
        let _ = stream.write_all(&resp);
        let _ = stream.flush();
        return;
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
    if body.len() < content_length {
        let resp = http_response(
            400,
            "Bad Request",
            &json_error(
                "incomplete_body",
                format!(
                    "incomplete body: Content-Length {content_length} but only {} bytes arrived",
                    body.len()
                ),
            ),
        );
        let _ = stream.write_all(&resp);
        let _ = stream.flush();
        return;
    }

    let (path, _query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.clone(), String::new()),
    };

    // `GET /health` is the only unauthenticated route; every other path,
    // including an unknown one, is behind the bearer token so a wrong token
    // cannot even probe which routes exist.
    if method == "GET" && path == "/health" {
        let body = serde_json::json!({
            "status": "ok",
            "version": env!("CARGO_PKG_VERSION"),
            "profile": state.profile_label,
            "loaded_extensions": state.loaded_extensions,
            "gpu_adapter": state.gpu_adapter,
            "queue_depth": state.queue_depth(),
            "sealed_vram_ceiling_mb": crate::bundle::MAX_VRAM_BUDGET_MB,
            "max_concurrent_jobs": MAX_CONCURRENT_JOBS,
        })
        .to_string();
        let resp = http_response(200, "OK", &body);
        let _ = stream.write_all(&resp);
        let _ = stream.flush();
        return;
    }

    // The auth scheme is case-insensitive (`Bearer`/`bearer`); the token
    // value after it is compared byte-for-byte.
    let presented = authorization.as_deref().and_then(|a| {
        let (scheme, value) = a.split_once(' ')?;
        if !scheme.eq_ignore_ascii_case("bearer") {
            return None;
        }
        let value = value.trim();
        (!value.is_empty()).then_some(value)
    });
    let Some(presented) = presented else {
        let body = json_error(
            "unauthorized",
            "missing bearer token; send `Authorization: Bearer <token>`",
        );
        let resp = http_response(401, "Unauthorized", &body);
        let _ = stream.write_all(&resp);
        let _ = stream.flush();
        return;
    };
    if !tokens_equal(presented, &state.config.token) {
        let body = json_error("unauthorized", "invalid bearer token");
        let resp = http_response(401, "Unauthorized", &body);
        let _ = stream.write_all(&resp);
        let _ = stream.flush();
        return;
    }

    let (status, reason, resp_body) = route(state, &method, &path, &body);
    let resp = http_response(status, reason, &resp_body);
    let _ = stream.write_all(&resp);
    let _ = stream.flush();
}

fn route(state: &WorkerState, method: &str, path: &str, body: &[u8]) -> (u16, &'static str, String) {
    match (method, path) {
        ("POST", "/jobs") => {
            let text = match std::str::from_utf8(body) {
                Ok(t) => t,
                Err(_) => {
                    return (
                        400,
                        "Bad Request",
                        json_error("invalid_utf8", "request body is not valid UTF-8"),
                    )
                }
            };
            let bundle: CaseBundle = match serde_json::from_str(text) {
                Ok(b) => b,
                Err(e) => {
                    return (
                        400,
                        "Bad Request",
                        json_error("invalid_bundle", format!("bundle JSON is invalid: {e}")),
                    )
                }
            };
            let resolved = match resolve_bundle(&bundle, state.config.max_bundle_bytes) {
                Ok(r) => r,
                Err(e) => {
                    return (
                        400,
                        "Bad Request",
                        json_error("invalid_bundle", e.to_string()),
                    )
                }
            };
            // Pin mismatches are refused at submission, before any sandbox
            // directory or job record exists.
            if let Err(e) = check_bundle_pins(&state.registry, &resolved.extension_pins) {
                return (409, "Conflict", json_error("extension_pin_mismatch", e.to_string()));
            }
            match submit_job(state, resolved) {
                Ok(job_id) => (
                    201,
                    "Created",
                    serde_json::json!({
                        "job_id": job_id,
                        "status": JobStatus::Queued.as_str(),
                    })
                    .to_string(),
                ),
                Err(e) => (500, "Internal Server Error", json_error("sandbox", e.to_string())),
            }
        }
        ("GET", "/jobs") => {
            let q = state.interner.lock().expect("queue lock");
            let jobs: Vec<serde_json::Value> = q
                .jobs
                .values()
                .map(|j| {
                    serde_json::json!({
                        "job_id": j.job_id,
                        "status": j.status.as_str(),
                        "progress": j.progress,
                        "scene_hash": j.scene_hash,
                        "solver": j.solver,
                    })
                })
                .collect();
            (
                200,
                "OK",
                serde_json::json!({ "jobs": jobs, "queue_depth": q.pending.len() }).to_string(),
            )
        }
        _ if path.starts_with("/jobs/") && path.ends_with("/cancel") && method == "POST" => {
            let job_id = &path["/jobs/".len()..path.len() - "/cancel".len()];
            let mut q = state.interner.lock().expect("queue lock");
            match q.jobs.get_mut(job_id) {
                Some(job) => {
                    let was_terminal = matches!(
                        job.status,
                        JobStatus::Done | JobStatus::Failed | JobStatus::Cancelled
                    );
                    if !was_terminal {
                        job.cancel.cancel();
                        if job.cancel_requested_at.is_none() {
                            job.cancel_requested_at = Some(Instant::now());
                        }
                    }
                    let status = job.status.as_str();
                    (
                        200,
                        "OK",
                        serde_json::json!({
                            "job_id": job_id,
                            "cancel_requested": !was_terminal,
                            "status": status,
                        })
                        .to_string(),
                    )
                }
                None => (
                    404,
                    "Not Found",
                    json_error("not_found", format!("job '{job_id}' not found")),
                ),
            }
        }
        _ if path.starts_with("/jobs/") && path.ends_with("/result") && method == "GET" => {
            let job_id = &path["/jobs/".len()..path.len() - "/result".len()];
            let q = state.interner.lock().expect("queue lock");
            match q.jobs.get(job_id) {
                Some(job) => match job.status {
                    JobStatus::Done => {
                        let Some(receipt) = job.receipt.clone() else {
                            return (
                                500,
                                "Internal Server Error",
                                json_error("missing_receipt", "job done without a receipt"),
                            );
                        };
                        let Some(results) = job.results.clone() else {
                            return (
                                500,
                                "Internal Server Error",
                                json_error("missing_results", "job done without results"),
                            );
                        };
                        let bundle = ResultBundle {
                            job_id: job_id.to_string(),
                            receipt,
                            results,
                            artifacts: job.artifacts.clone(),
                        };
                        match serde_json::to_string(&bundle) {
                            Ok(s) => (200, "OK", s),
                            Err(e) => (
                                500,
                                "Internal Server Error",
                                json_error("serialize", e.to_string()),
                            ),
                        }
                    }
                    JobStatus::Failed => (
                        409,
                        "Conflict",
                        serde_json::json!({
                            "status": "failed",
                            "error": job.error,
                        })
                        .to_string(),
                    ),
                    JobStatus::Cancelled => (
                        409,
                        "Conflict",
                        serde_json::json!({
                            "status": "cancelled",
                            "error": job.error,
                        })
                        .to_string(),
                    ),
                    other => (
                        202,
                        "Accepted",
                        serde_json::json!({
                            "status": other.as_str(),
                            "error": serde_json::Value::Null,
                        })
                        .to_string(),
                    ),
                },
                None => (
                    404,
                    "Not Found",
                    json_error("not_found", format!("job '{job_id}' not found")),
                ),
            }
        }
        _ if path.starts_with("/jobs/") && method == "GET" => {
            let job_id = &path["/jobs/".len()..];
            let q = state.interner.lock().expect("queue lock");
            match q.jobs.get(job_id) {
                Some(job) => {
                    let snap = job.snapshot();
                    (
                        200,
                        "OK",
                        serde_json::json!({
                            "job_id": snap.job_id,
                            "status": snap.status.as_str(),
                            "progress": snap.progress,
                            "events": snap.events,
                            "log_tail": snap.log_tail,
                            "error": snap.error,
                            "scene_hash": snap.scene_hash,
                            "solver": snap.solver,
                            "cancel_latency_ms": snap.cancel_latency_ms,
                        })
                        .to_string(),
                    )
                }
                None => (
                    404,
                    "Not Found",
                    json_error("not_found", format!("job '{job_id}' not found")),
                ),
            }
        }
        _ => (
            404,
            "Not Found",
            json_error("not_found", format!("no route for {method} {path}")),
        ),
    }
}

fn submit_job(state: &WorkerState, bundle: ResolvedBundle) -> Result<String, RemoteError> {
    let seq = state.next_job.fetch_add(1, Ordering::SeqCst);
    let job_id = format!("job-{seq}");
    let work_root = state
        .config
        .work_dir
        .clone()
        .unwrap_or_else(|| state.config.project_root.join(".blackbird").join("remote").join("jobs"));
    let sandbox = work_root.join(&job_id);
    std::fs::create_dir_all(&sandbox)
        .map_err(|e| RemoteError::Io(format!("creating sandbox {}: {e}", sandbox.display())))?;

    // Every path was validated by `resolve_bundle` before this point; this
    // write is the only place bundle bytes touch disk.
    for (path, bytes) in &bundle.files {
        let target = sandbox.join(path);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| RemoteError::Io(format!("creating {}: {e}", parent.display())))?;
        }
        let canonical_sandbox = sandbox.canonicalize().map_err(|e| {
            RemoteError::Io(format!("canonicalizing sandbox {}: {e}", sandbox.display()))
        })?;
        let parent_real = target
            .parent()
            .expect("target has a parent")
            .canonicalize()
            .map_err(|e| RemoteError::Io(format!("canonicalizing parent: {e}")))?;
        if !parent_real.starts_with(&canonical_sandbox) {
            return Err(RemoteError::BadBundlePath {
                path: path.clone(),
                reason: "resolved path escapes the job sandbox".to_string(),
            });
        }
        std::fs::write(&target, bytes)
            .map_err(|e| RemoteError::Io(format!("writing {}: {e}", target.display())))?;
    }
    let job = Job {
        job_id: job_id.clone(),
        status: JobStatus::Queued,
        progress: 0.0,
        events: Vec::new(),
        log_tail: String::new(),
        error: None,
        scene_hash: bundle.scene_hash.clone(),
        solver: bundle.solver.clone(),
        cancel: CancelToken::new(),
        cancel_requested_at: None,
        cancel_latency_ms: None,
        receipt: None,
        results: None,
        artifacts: Vec::new(),
        sandbox,
    };
    {
        let mut q = state.interner.lock().expect("queue lock");
        q.jobs.insert(job_id.clone(), job);
        q.pending.push_back(WorkItem { job_id: job_id.clone(), bundle });
    }
    state.wake.notify_all();
    Ok(job_id)
}


