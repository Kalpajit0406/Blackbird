//! MCP server (`blackbird-mcp`) serving JSON-RPC over stdio (default) or
//! HTTP (`--listen`, see [`http`]) for the same tool surface:
//! - `run.submit`, `run.status`, `run.results`, `run.cancel` (via `PersistentJobQueue`)
//! - `script.run`, `script.check` (via `blackbird-script`, path-scoped)
//! - `aircraft.build`, `aircraft.list` (via `blackbird-cad`, path-scoped)
 //! - `vehicle.build`, `vehicle.report`, `cad.validate`, `cad.step.export`, `cad.step.import` (via `blackbird-cad`, path-scoped)
//! - `vlm.avl` (via `blackbird-solvers`, path-scoped): parse an AVL
//!   `.avl` geometry file and solve its first lifting surface with the VLM

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};

use blackbird_core::{selection_list_json, AircraftAssembly, CancelToken, CaseScene};
use blackbird_daemon::{DaemonConfig, PersistentJobQueue};
use blackbird_script::{
    check_script, run_design_study_file, run_script, AdmissionReport, ScriptConfig, ScriptOutcome,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub mod http;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScriptSourceInput {
    Text { source: String },
    Path { path: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptTaskSubmission {
    pub task_id: String,
    pub status: String,
    pub script_sha256: String,
}

/// One script task as persisted in `.blackbird/script_tasks.json`.
///
/// Script outcomes used to live only in memory, so a server restart turned
/// every `task-script-*` id the previous process handed out into "not
/// found", while queue jobs in `.blackbird/jobs.json` survived. The record
/// is written when the task is submitted (`running`), again when it
/// finishes (`completed` with the outcome, or `failed` with the error),
/// and a `running` record found at startup is recovered as `interrupted`:
/// the worker thread died with the old process, so reporting `running`
/// forever would be a lie and reporting a fabricated outcome worse.
/// Resubmitting the script is the remedy, and the error says so.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScriptTaskRecord {
    /// `running` | `completed` | `failed` | `interrupted`.
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<ScriptOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl ScriptTaskRecord {
    fn running(script_sha256: String) -> Self {
        Self {
            status: "running".to_string(),
            script_sha256: Some(script_sha256),
            outcome: None,
            error: None,
        }
    }
    fn finished(res: Result<ScriptOutcome, String>) -> Self {
        match res {
            Ok(outcome) => Self {
                status: "completed".to_string(),
                script_sha256: Some(outcome.script_sha256.clone()),
                outcome: Some(outcome),
                error: None,
            },
            Err(e) => Self {
                status: "failed".to_string(),
                script_sha256: None,
                outcome: None,
                error: Some(e),
            },
        }
    }
}

/// On-disk shape of the script task store. `next_seq` persists so a
/// restarted server never reissues a `task-script-<sha12>-<seq>` id that a
/// previous process already handed out (the repeat-run collision the
/// sequence exists to prevent would otherwise return across restarts).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScriptTaskStoreFile {
    version: u32,
    #[serde(default)]
    next_seq: u64,
    #[serde(default)]
    tasks: HashMap<String, ScriptTaskRecord>,
}

const SCRIPT_TASK_STORE_VERSION: u32 = 1;
/// Persisted task-store budgets (adversarial cycle 9), the same
/// numbers the daemon job store carries: each store is read
/// whole at startup and rewritten on every task transition, and
/// completed records accumulate forever. Past the file/record
/// budget, startup refuses by name and a submit that would grow
/// the store past the record budget refuses before spawning.
const MAX_TASK_STORE_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TASK_STORE_RECORDS: usize = 100_000;
/// Concurrent script workers admitted (cycle 9): each script.run
/// spawns a worker (plus a collector) under a 5 s / 16 MiB
/// budget, but nothing bounded how many ran at once — 24 busy
/// scripts were all accepted, where async LBM is capped at 4
/// and daemon jobs at max_concurrent_gpu_jobs. Same budget as
/// LBM: four admits a small parallel sweep, refuses the fan-out.
const MAX_CONCURRENT_SCRIPT_TASKS: usize = 4;
/// Per-record payload budgets (adversarial cycle 10), the MCP
/// counterpart of the daemon's: one record must not fill the
/// store, and fields this server writes have shapes — an LBM
/// cd_status is one of two labels, a script journal actor is
/// rune:<sha12> with one of five operations, run ids are
/// run-<hash10>-<n>. Measured pre-fix, all served verbatim:
/// cd 1e308 with cd_status "totally_validated_trust_me", a
/// 2 MB blob field in an LBM result/request/error, 200_000
/// script log lines, garbage run_ids/journal, and an
/// elapsed_ms that only failed when run.results tried to
/// serialize it. Consistency, not authentication.
const MAX_TASK_RECORD_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
const MAX_TASK_ERROR_BYTES: usize = 64 * 1024;
const MAX_LBM_RESULT_BYTES: usize = 1024 * 1024;
const MAX_LBM_REQUEST_BYTES: usize = 64 * 1024;
const MAX_LBM_COEFFICIENT: f64 = 1.0e6;
const MAX_SCRIPT_ELAPSED_MS: u128 = 3_600_000;

fn store_file_too_large(path: &Path, kind: &str) -> Option<String> {
    let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    (bytes > MAX_TASK_STORE_FILE_BYTES).then(|| {
        format!(
            "{kind} task store '{}' is {bytes} bytes, past the \
             {MAX_TASK_STORE_FILE_BYTES} byte budget; refusing to start — \
             move it aside to start fresh",
            path.display()
        )
    })
}
const SCRIPT_INTERRUPTED_REASON: &str = "script task was running when the MCP server stopped;     no worker survived the restart, so its outcome is unknown — resubmit the script to run it again";

/// Loads the script task store, recovering `running` records as
/// `interrupted`. A missing or empty file is an empty store. A corrupt
/// file is an error naming the file — silently starting empty would turn
/// every previously issued id into "not found" with no explanation, the
/// same reason the daemon queue refuses a corrupt `jobs.json`. The
/// pre-versioning shape (a bare `task_id -> record` map) is tolerated.
fn load_script_task_store(path: &Path) -> Result<(HashMap<String, ScriptTaskRecord>, u64), String> {
    if !path.exists() {
        return Ok((HashMap::new(), 0));
    }
    if let Some(err) = store_file_too_large(path, "script") {
        return Err(err);
    }
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read script task store '{}': {e}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok((HashMap::new(), 0));
    }
    let (mut tasks, next_seq) = match serde_json::from_str::<ScriptTaskStoreFile>(&raw) {
        Ok(file) if file.version == SCRIPT_TASK_STORE_VERSION => (file.tasks, file.next_seq),
        Ok(file) => {
            return Err(format!(
                "script task store '{}' has unsupported version {} (this server writes version {});                  move it aside to start with an empty store",
                path.display(), file.version, SCRIPT_TASK_STORE_VERSION
            ));
        }
        Err(versioned_err) => match serde_json::from_str::<HashMap<String, ScriptTaskRecord>>(&raw)
        {
            // Legacy bare map: no persisted sequence, so derive one past
            // every issued id's suffix rather than reissuing from 0.
            Ok(tasks) => {
                // checked: a legacy id at seq u64::MAX used to
                // overflow `n + 1` and panic the server at startup
                // (cycle 9); it is a corrupt store, named as such
                // by the next_seq validation below via MAX.
                let next = tasks
                    .keys()
                    .filter_map(|id| id.rsplit('-').next().and_then(|n| n.parse::<u64>().ok()))
                    .map(|n| n.saturating_add(1))
                    .max()
                    .unwrap_or(0);
                (tasks, next)
            }
            Err(_) => {
                return Err(format!(
                    "script task store '{}' is corrupt ({versioned_err}); refusing to start with                      an empty store and silently forget every issued script task — move it aside                      to start fresh",
                    path.display()
                ));
            }
        },
    };
    // Semantic validation (adversarial cycle 8): the LBM task store
    // (cycle 6) and the daemon job store (cycle 7) refuse records that
    // parse but fabricate results; this store was missed. A hand-written
    // `failed` record carrying an outcome was served verbatim by
    // `run.results` (return_value {"cl": 999.0}), an unknown status was
    // reported with progress 1.0, and a `next_seq` at or below an issued
    // suffix would reissue an id and overwrite its outcome. Refuse to
    // start, naming the file and task. Consistency, not authentication:
    // a fully self-consistent hand-written record is indistinguishable.
    let corrupt = |detail: String| {
        format!(
            "script task store '{}' is corrupt ({detail}); refusing to start with \
             an empty store and silently forget every issued script task — move it aside \
             to start fresh",
            path.display()
        )
    };
    if next_seq == u64::MAX {
        return Err(corrupt(
            "next_seq is u64::MAX, so the next submit would wrap and reissue an id".to_string(),
        ));
    }
    if tasks.len() > MAX_TASK_STORE_RECORDS {
        return Err(corrupt(format!(
            "store holds {} task records, past the {MAX_TASK_STORE_RECORDS} record budget",
            tasks.len()
        )));
    }
    let is_sha256 = |v: &str| {
        v.len() == 64
            && v.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    };
    let mut max_seq: Option<u64> = None;
    for (task_id, rec) in &tasks {
        let bad = |detail: &str| corrupt(format!("task '{task_id}' {detail}"));
        let rest = task_id.strip_prefix("task-script-").ok_or_else(|| {
            bad("is not a task-script-<sha12>-<seq> id this server issues")
        })?;
        let (sha12, seq_text) = rest.rsplit_once('-').ok_or_else(|| {
            bad("is not a task-script-<sha12>-<seq> id this server issues")
        })?;
        let seq: u64 = seq_text.parse().map_err(|_| {
            bad("is not a task-script-<sha12>-<seq> id this server issues")
        })?;
        if sha12.len() != 12
            || !sha12
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || task_id != &format!("task-script-{sha12}-{seq}")
        {
            return Err(bad(
                "is not a task-script-<sha12>-<seq> id this server issues",
            ));
        }
        max_seq = Some(max_seq.map_or(seq, |m: u64| m.max(seq)));
        if let Some(sha) = &rec.script_sha256 {
            if !is_sha256(sha) || &sha[..12] != sha12 {
                return Err(bad(
                    "carries a script_sha256 that is not a sha256 starting with the \
                     task id's sha12",
                ));
            }
        }
        if rec
            .error
            .as_deref()
            .is_some_and(|e| e.len() > MAX_TASK_ERROR_BYTES)
        {
            return Err(bad(&format!(
                "error is {} bytes, past the {MAX_TASK_ERROR_BYTES} byte budget \
                 for a task error message",
                rec.error.as_deref().map_or(0, str::len)
            )));
        }
        match rec.status.as_str() {
            "running" => {
                if rec.script_sha256.is_none() {
                    return Err(bad("is running but carries no script_sha256"));
                }
                if rec.outcome.is_some() || rec.error.is_some() {
                    return Err(bad("is running but carries an outcome or error"));
                }
            }
            "completed" => {
                if rec.error.is_some() {
                    return Err(bad("is completed but carries an error"));
                }
                match &rec.outcome {
                    None => return Err(bad("is completed but carries no outcome")),
                    Some(outcome) => {
                        if !is_sha256(&outcome.script_sha256)
                            || &outcome.script_sha256[..12] != sha12
                            || rec.script_sha256.as_deref()
                                != Some(outcome.script_sha256.as_str())
                        {
                            return Err(bad(
                                "is completed but its outcome script_sha256 does not \
                                 match the record and task id",
                            ));
                        }
                        for hash in [&outcome.scene_hash, &outcome.results_hash]
                            .into_iter()
                            .flatten()
                        {
                            if !is_sha256(hash) {
                                return Err(bad(
                                    "is completed but carries a scene/results hash \
                                     that is not a sha256",
                                ));
                            }
                        }
                        // Outcome shape/budgets (cycle 10).
                        if outcome.elapsed_ms > MAX_SCRIPT_ELAPSED_MS {
                            return Err(bad(&format!(
                                "is completed but elapsed_ms {} is past the \
                                 {MAX_SCRIPT_ELAPSED_MS} ms budget a script run \
                                 under its wall-clock limit can report",
                                outcome.elapsed_ms
                            )));
                        }
                        let outcome_bytes = serde_json::to_vec(outcome)
                            .map(|b| b.len())
                            .unwrap_or(usize::MAX);
                        if outcome_bytes > MAX_TASK_RECORD_PAYLOAD_BYTES {
                            return Err(bad(&format!(
                                "is completed but its outcome serializes to \
                                 {outcome_bytes} bytes, past the \
                                 {MAX_TASK_RECORD_PAYLOAD_BYTES} byte per-record budget"
                            )));
                        }
                        for run_id in &outcome.run_ids {
                            let shaped = run_id
                                .strip_prefix("run-")
                                .and_then(|rest| rest.rsplit_once('-'))
                                .is_some_and(|(hash10, n)| {
                                    hash10.len() == 10
                                        && hash10.bytes().all(|b| {
                                            b.is_ascii_digit() || (b'a'..=b'f').contains(&b)
                                        })
                                        && n.parse::<u64>().is_ok_and(|n| n >= 1)
                                        && run_id
                                            == &format!(
                                                "run-{hash10}-{}",
                                                n.parse::<u64>().unwrap_or(0)
                                            )
                                });
                            if !shaped {
                                return Err(bad(&format!(
                                    "is completed but run_ids carries '{run_id}', \
                                     not a run-<hash10>-<n> id the script host issues"
                                )));
                            }
                        }
                        for entry in &outcome.journal_entries {
                            if entry.actor != format!("rune:{sha12}")
                                || !matches!(
                                    entry.operation.as_str(),
                                    "scene.load"
                                        | "scene.set"
                                        | "run.submit"
                                        | "run.cancel"
                                        | "sweep.polar"
                                )
                                || !is_sha256(&entry.resulting_scene_hash)
                            {
                                return Err(bad(&format!(
                                    "is completed but a journal entry (actor '{}', \
                                     operation '{}') is not one the script host writes",
                                    entry.actor, entry.operation
                                )));
                            }
                        }
                    }
                }
            }
            "failed" | "interrupted" => {
                if rec.outcome.is_some() {
                    return Err(bad(
                        "carries an outcome beside a non-completed status; a \
                         fabricated outcome must never be reported as a result",
                    ));
                }
                match &rec.error {
                    Some(e) if !e.trim().is_empty() => {}
                    _ => {
                        return Err(bad(
                            "has a non-completed status but no error reason",
                        ))
                    }
                }
            }
            other => {
                return Err(bad(&format!(
                    "has unknown status '{other}' (expected running, completed, \
                     failed, or interrupted)"
                )));
            }
        }
    }
    if let Some(max_seq) = max_seq {
        if next_seq <= max_seq {
            return Err(corrupt(format!(
                "next_seq {next_seq} would reissue an id at or below seq {max_seq} \
                 and silently overwrite its outcome"
            )));
        }
    }
    for rec in tasks.values_mut() {
        if rec.status == "running" {
            rec.status = "interrupted".to_string();
            rec.error = Some(SCRIPT_INTERRUPTED_REASON.to_string());
        }
    }
    Ok((tasks, next_seq))
}

/// Writes the whole store atomically (temp file + rename, like the daemon
/// queue's `jobs.json`): a crash mid-write leaves the previous store
/// intact instead of a truncated file the next start must refuse.
fn persist_script_task_store(
    path: &Path,
    tasks: &HashMap<String, ScriptTaskRecord>,
    next_seq: u64,
) -> Result<(), String> {
    let file = ScriptTaskStoreFile {
        version: SCRIPT_TASK_STORE_VERSION,
        next_seq,
        tasks: tasks.clone(),
    };
    let json = serde_json::to_string_pretty(&file)
        .map_err(|e| format!("serializing the script task store failed: {e}"))?;
    // Byte budget on write (cycle 10): startup refuses a store
    // past MAX_TASK_STORE_FILE_BYTES, so writing one poisons
    // every record in it (the daemon queue measured exactly
    // this with a 70 MB scene). Refuse the write, naming the
    // budget; the previous store stays intact.
    if json.len() as u64 > MAX_TASK_STORE_FILE_BYTES {
        return Err(format!(
            "the script task store would serialize to {} bytes, past the \
             {MAX_TASK_STORE_FILE_BYTES} byte budget the next start enforces; \
             refusing to write a store that would refuse to reopen — move \
             '{}' aside to start fresh",
            json.len(),
            path.display()
        ));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("creating '{}' failed: {e}", parent.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json)
        .map_err(|e| format!("writing script task store '{}' failed: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        format!(
            "renaming script task store into '{}' failed: {e}",
            path.display()
        )
    })
}

/// One async `cfd.lbm_external` task as persisted in
/// `.blackbird/lbm_external_tasks.json`.
///
/// The synchronous tool call blocks the stdio loop for the whole
/// solve, so a long external-LBM run had no cancel surface at all:
/// `solve_external_lbm_3d_cancellable` existed but nothing called it.
/// With `"async": true` the same prepared job runs on a worker thread
/// under a `CancelToken`, and this record is its durable state, on
/// the script-task pattern: written `running` before the id is
/// handed out, rewritten `completed` with the exact payload the
/// synchronous call would have returned (cd_status labelling
/// included), `cancelled` with the solver's phase/step wording and
/// **no result** (partial coefficients are discarded, never
/// labelled as a result), or `failed` with the error. A `running`
/// or `cancelling` record found at startup recovers as
/// `interrupted`: the worker died with the old process, so its
/// outcome is unknown and resubmitting is the remedy. Same
/// single-server-per-project assumption as `jobs.json` and the
/// script task store.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LbmExternalTaskRecord {
    /// `running` | `cancelling` | `completed` | `cancelled` |
    /// `failed` | `interrupted`.
    pub status: String,
    /// What was asked for (input source, grid, res/re/steps), so a
    /// status poll after a restart still says which run the id was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<Value>,
    /// The completed payload as raw JSON text, identical in shape
    /// to the synchronous `cfd.lbm_external` result. `None` unless
    /// `completed`. Raw text, not a `Value`: serde_json's default
    /// f64 parser is not correctly rounded for every input
    /// (measured: cd 1.9467321829381485 reloads 1 ulp low), so a
    /// `Value` round-trip through the store quietly changed the
    /// reported coefficients across a restart. The workspace now
    /// enables serde_json's `float_roundtrip` feature, which makes
    /// `Value` round-trips bit-exact too (that is what fixed
    /// `jobs.json` / `script_tasks.json` / this record's `request`);
    /// raw text is kept here because it makes the reported payload
    /// byte-identical, not just bit-identical, and does not depend
    /// on the parser staying correctly rounded. The stored text is
    /// spliced into `run.results` verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl LbmExternalTaskRecord {
    fn running(request: Value) -> Self {
        Self {
            status: "running".to_string(),
            request: Some(request),
            result: None,
            error: None,
        }
    }
}

/// On-disk shape of the async external-LBM task store. `next_seq`
/// persists so a restarted server never reissues a
/// `task-lbm-external-<seq>` id.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LbmExternalTaskStoreFile {
    version: u32,
    #[serde(default)]
    next_seq: u64,
    #[serde(default)]
    tasks: HashMap<String, LbmExternalTaskRecord>,
}

const LBM_EXTERNAL_TASK_STORE_VERSION: u32 = 1;
/// Concurrent async external-LBM workers admitted (adversarial
/// cycle 6). Each async submit spawns a worker thread running a
/// GPU solve whose lattice was budget-checked alone; unbounded
/// submits multiply that memory past the governor's budget and
/// contend for one device (the daemon queue's stated intent is
/// `max_concurrent_gpu_jobs = 1`). Four admits a small parallel
/// sweep while refusing the unbounded fan-out by name.
const MAX_CONCURRENT_LBM_EXTERNAL_TASKS: usize = 4;
const LBM_EXTERNAL_INTERRUPTED_REASON: &str =
    "external LBM task was running when the MCP server stopped; \
    no worker survived the restart, so its outcome is unknown and no partial result was kept — \
    resubmit with cfd.lbm_external \"async\": true to run it again";

/// Loads the async external-LBM task store, recovering `running` /
/// `cancelling` records as `interrupted`. Missing/empty is an empty
/// store; corrupt or an unsupported version refuses to start naming
/// the file, same policy as the script task store and `jobs.json`.
fn load_lbm_external_task_store(
    path: &Path,
) -> Result<(HashMap<String, LbmExternalTaskRecord>, u64), String> {
    if !path.exists() {
        return Ok((HashMap::new(), 0));
    }
    if let Some(err) = store_file_too_large(path, "external LBM") {
        return Err(err);
    }
    let raw = std::fs::read_to_string(path).map_err(|e| {
        format!(
            "failed to read external LBM task store '{}': {e}",
            path.display()
        )
    })?;
    if raw.trim().is_empty() {
        return Ok((HashMap::new(), 0));
    }
    let file: LbmExternalTaskStoreFile = serde_json::from_str(&raw).map_err(|e| {
        format!(
            "external LBM task store '{}' is corrupt ({e}); refusing to start with \
             an empty store and silently forget every issued external LBM task — move it aside \
             to start fresh",
            path.display()
        )
    })?;
    if file.version != LBM_EXTERNAL_TASK_STORE_VERSION {
        return Err(format!(
            "external LBM task store '{}' has unsupported version {} (this server writes version {}); \
             move it aside to start with an empty store",
            path.display(),
            file.version,
            LBM_EXTERNAL_TASK_STORE_VERSION
        ));
    }
    // Semantic validation (adversarial cycle 6): a store that
    // parses as JSON can still be corrupt in ways that fabricate
    // results — a `cancelled` record carrying a result (spliced
    // verbatim into run.results), a `completed` record whose result
    // is not JSON (spliced into invalid output), an unknown status,
    // or a `next_seq` that reissues an existing id and silently
    // overwrites its outcome on the next submit. Refuse to start,
    // naming the file and task, same policy as unparseable JSON.
    let corrupt = |detail: String| {
        format!(
            "external LBM task store '{}' is corrupt ({detail}); refusing to start with \
             an empty store and silently forget every issued external LBM task — move it aside \
             to start fresh",
            path.display()
        )
    };
    if file.next_seq == u64::MAX {
        return Err(corrupt(
            "next_seq is u64::MAX, so the next submit would wrap and reissue an id".to_string(),
        ));
    }
    if file.tasks.len() > MAX_TASK_STORE_RECORDS {
        return Err(corrupt(format!(
            "store holds {} task records, past the {MAX_TASK_STORE_RECORDS} record budget",
            file.tasks.len()
        )));
    }
    let mut max_seq: Option<u64> = None;
    for (task_id, rec) in &file.tasks {
        let seq = task_id
            .strip_prefix("task-lbm-external-")
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|seq| task_id == &format!("task-lbm-external-{seq}"))
            .ok_or_else(|| {
                corrupt(format!(
                    "task id '{task_id}' is not a task-lbm-external-<seq> id this server issues"
                ))
            })?;
        max_seq = Some(max_seq.map_or(seq, |m: u64| m.max(seq)));
        let bad = |detail: &str| corrupt(format!("task '{task_id}' {detail}"));
        // Per-record budgets (cycle 10): error/request/result
        // sizes this server writes are bounded; a multi-megabyte
        // blob in any of them is fabricated bulk served verbatim
        // by run.status/run.results.
        if rec
            .error
            .as_deref()
            .is_some_and(|e| e.len() > MAX_TASK_ERROR_BYTES)
        {
            return Err(bad(&format!(
                "error is {} bytes, past the {MAX_TASK_ERROR_BYTES} byte budget \
                 for a task error message",
                rec.error.as_deref().map_or(0, str::len)
            )));
        }
        if let Some(request) = &rec.request {
            let request_bytes = serde_json::to_vec(request).map(|b| b.len()).unwrap_or(usize::MAX);
            let shaped = request.as_object().is_some_and(|obj| {
                obj.get("tool").and_then(Value::as_str) == Some("cfd.lbm_external")
                    && obj.get("grid").and_then(Value::as_array).is_some_and(|g| {
                        g.len() == 3 && g.iter().all(|v| v.as_u64().is_some_and(|n| n >= 1))
                    })
                    && obj.get("res").and_then(Value::as_u64).is_some_and(|n| n >= 1)
                    && obj.get("steps").and_then(Value::as_u64).is_some_and(|n| n >= 1)
                    && obj
                        .get("re")
                        .and_then(Value::as_f64)
                        .is_some_and(|re| re.is_finite() && re > 0.0)
            });
            if request_bytes > MAX_LBM_REQUEST_BYTES || !shaped {
                return Err(bad(&format!(
                    "request is {request_bytes} bytes or not the request summary \
                     this server writes (tool/grid/res/re/steps, \
                     {MAX_LBM_REQUEST_BYTES} byte budget)"
                )));
            }
        }
        match rec.status.as_str() {
            "running" | "cancelling" => {
                if rec.result.is_some() || rec.error.is_some() {
                    return Err(bad(
                        "is running/cancelling but carries a result or error",
                    ));
                }
            }
            "completed" => {
                if rec.error.is_some() {
                    return Err(bad("is completed but carries an error"));
                }
                match &rec.result {
                    None => return Err(bad("is completed but carries no result")),
                    Some(text) => {
                        let parsed: Result<Value, _> = serde_json::from_str(text);
                        match parsed {
                            // Shape, not just objectness (cycle 9):
                            // a completed payload this server wrote
                            // always carries a finite cd beside its
                            // cd_status label; {} spliced verbatim
                            // into run.results is a result with no
                            // coefficient and no label.
                            Ok(Value::Object(ref obj))
                                if text.len() <= MAX_LBM_RESULT_BYTES
                                    && obj
                                        .get("cd")
                                        .and_then(Value::as_f64)
                                        .is_some_and(|cd| {
                                            cd.is_finite() && cd.abs() <= MAX_LBM_COEFFICIENT
                                        })
                                    && matches!(
                                        obj.get("cd_status").and_then(Value::as_str),
                                        Some("unconverged" | "settled_window")
                                    )
                                    && ["cl", "cs"].iter().all(|key| {
                                        obj.get(*key).is_none_or(|v| {
                                            v.as_f64().is_some_and(|x| {
                                                x.is_finite()
                                                    && x.abs() <= MAX_LBM_COEFFICIENT
                                            })
                                        })
                                    })
                                    && obj.get("cd_convergence").is_none_or(|conv| {
                                        conv.get("status").and_then(Value::as_str)
                                            == obj.get("cd_status").and_then(Value::as_str)
                                    }) => {}
                            _ => {
                                return Err(bad(&format!(
                                    "is completed but its result is not an external-LBM \
                                     payload this server writes (cd within \
                                     {MAX_LBM_COEFFICIENT}, cd_status unconverged or \
                                     settled_window agreeing with cd_convergence, \
                                     {MAX_LBM_RESULT_BYTES} byte budget)"
                                )))
                            }
                        }
                    }
                }
            }
            "cancelled" | "failed" | "interrupted" => {
                if rec.result.is_some() {
                    return Err(bad(
                        "carries a result beside a non-completed status; partial or \
                         fabricated coefficients must never be reported as a result",
                    ));
                }
                if rec.error.as_deref().is_none_or(|e| e.trim().is_empty()) {
                    return Err(bad("has a non-completed status but no error reason"));
                }
            }
            other => {
                return Err(bad(&format!(
                    "has unknown status '{other}' (expected running, cancelling, \
                     completed, cancelled, failed, or interrupted)"
                )));
            }
        }
    }
    if let Some(max_seq) = max_seq {
        if file.next_seq <= max_seq {
            return Err(corrupt(format!(
                "next_seq {} would reissue task-lbm-external-{max_seq} or an earlier id \
                 and silently overwrite its outcome",
                file.next_seq
            )));
        }
    }
    let mut tasks = file.tasks;
    for rec in tasks.values_mut() {
        if rec.status == "running" || rec.status == "cancelling" {
            rec.status = "interrupted".to_string();
            rec.result = None;
            rec.error = Some(LBM_EXTERNAL_INTERRUPTED_REASON.to_string());
        }
    }
    Ok((tasks, file.next_seq))
}

/// Writes the whole store atomically (temp file + rename, like the
/// script task store).
fn persist_lbm_external_task_store(
    path: &Path,
    tasks: &HashMap<String, LbmExternalTaskRecord>,
    next_seq: u64,
) -> Result<(), String> {
    let file = LbmExternalTaskStoreFile {
        version: LBM_EXTERNAL_TASK_STORE_VERSION,
        next_seq,
        tasks: tasks.clone(),
    };
    let json = serde_json::to_string_pretty(&file)
        .map_err(|e| format!("serializing the external LBM task store failed: {e}"))?;
    // Byte budget on write (cycle 10): startup refuses a store
    // past MAX_TASK_STORE_FILE_BYTES, so writing one poisons
    // every record in it (the daemon queue measured exactly
    // this with a 70 MB scene). Refuse the write, naming the
    // budget; the previous store stays intact.
    if json.len() as u64 > MAX_TASK_STORE_FILE_BYTES {
        return Err(format!(
            "the external LBM task store would serialize to {} bytes, past the \
             {MAX_TASK_STORE_FILE_BYTES} byte budget the next start enforces; \
             refusing to write a store that would refuse to reopen — move \
             '{}' aside to start fresh",
            json.len(),
            path.display()
        ));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("creating '{}' failed: {e}", parent.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json).map_err(|e| {
        format!(
            "writing external LBM task store '{}' failed: {e}",
            tmp.display()
        )
    })?;
    std::fs::rename(&tmp, path).map_err(|e| {
        format!(
            "renaming external LBM task store into '{}' failed: {e}",
            path.display()
        )
    })
}

/// Resolves a project-relative path, rejecting `..` escapes and absolute paths.
///
/// When the path exists, its canonical form must still sit under the canonical project
/// root, so a symlink inside the tree cannot redirect a read outside it.
pub fn resolve_project_script_path(project_root: &Path, rel: &str) -> Result<PathBuf, String> {
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(format!("absolute path '{rel}' rejected"));
    }
    for c in p.components() {
        if matches!(
            c,
            Component::ParentDir | Component::Prefix(_) | Component::RootDir
        ) {
            return Err(format!("path '{rel}' escapes project directory"));
        }
    }
    let joined = project_root.join(p);
    if joined.exists() {
        let root = project_root
            .canonicalize()
            .map_err(|e| format!("project root '{}' is unusable: {e}", project_root.display()))?;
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

/// Reads an optional numeric argument, refusing a key that is present but not a
/// finite number.
///
/// The physics tools used `args.get(k).and_then(|v| v.as_f64()).unwrap_or(d)`,
/// so `{"alpha_deg": "4"}` (a string) or `{"alpha": 4}` (a typo) silently solved
/// at the default angle and returned a plausible coefficient. A present key with
/// the wrong type is now an error naming the key and the type found.
fn num_arg(args: &Value, key: &str, default: f64) -> Result<f64, String> {
    match args.get(key) {
        None => Ok(default),
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() => Ok(x),
            Some(x) => Err(format!("'{key}' must be finite, got {x}")),
            None => Err(format!("'{key}' must be a number, got {}", value_kind(v))),
        },
    }
}

/// Reads an optional non-negative integer argument (counts, step counts, seeds).
///
/// Same contract as [`num_arg`]: a key that is present but not a non-negative
/// integer is an error naming the key, not a silent fall back to the default
/// count. `2.5` and `-3` are refused rather than truncated.
fn count_arg(args: &Value, key: &str, default: u64) -> Result<u64, String> {
    match args.get(key) {
        None => Ok(default),
        Some(v) => match v.as_u64() {
            Some(x) => Ok(x),
            None => match v.as_f64() {
                Some(x) if x.is_finite() => {
                    Err(format!("'{key}' must be a non-negative integer, got {x}"))
                }
                Some(_) => Err(format!("'{key}' must be finite, got {}", v)),
                None => Err(format!("'{key}' must be an integer, got {}", value_kind(v))),
            },
        },
    }
}

/// Reads an optional strictly positive number argument (a length, a pitch, a
/// distance).
///
/// A length is not a hint: `leg_a.max(0.1)` used to turn a requested 0.05 m leg
/// into a 0.1 m one, so the answer described a shape the caller did not ask for.
/// Same contract as [`num_arg`] -- absent means the default, present-and-bad is
/// an error naming the key.
fn pos_arg(args: &Value, key: &str, default: f64) -> Result<f64, String> {
    match args.get(key) {
        None => Ok(default),
        Some(_) => {
            let v = num_arg(args, key, default)?;
            if v > 0.0 {
                Ok(v)
            } else {
                Err(format!("'{key}' must be > 0, got {v}"))
            }
        }
    }
}

/// Reads an optional string argument (a project-relative path, a units flag).
///
/// Absent and `null` both mean "not given". A key that is present with another
/// type is an **error naming the key**, for the same reason [`num_arg`] is: the
/// call sites used
/// `args.get(k).and_then(|v| v.as_str()).ok_or("missing 'k'")`, so
/// `{"out_dir": 123}` was reported as *missing* -- the client retried with the
/// same wrong value -- and, worse, the two `msh_path` / `mesh_path` call sites
/// matched on `Some(...)` only, so a wrong-typed path fell silently into the
/// built-in demo geometry and answered with coefficients for a body the caller
/// never asked for.
fn str_arg<'a>(args: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(v) => Err(format!("'{key}' must be a string, got {}", value_kind(v))),
    }
}

/// Reads a string argument the tool cannot run without.
///
/// Same contract as [`str_arg`]: absent is `missing '<key>'`, present-and-typed
/// wrongly names the key and the type found.
fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    str_arg(args, key)?.ok_or_else(|| format!("missing '{key}'"))
}

/// Reads an optional boolean argument.
///
/// Same contract as [`num_arg`]: absent means the default, present
/// with another type (`{"async": "yes"}`) is an error naming the key,
/// never a silent fall back to the synchronous path the caller was
/// trying to avoid.
fn bool_arg(args: &Value, key: &str, default: bool) -> Result<bool, String> {
    match args.get(key) {
        None => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(format!("'{key}' must be a boolean, got {}", value_kind(v))),
    }
}

fn value_kind(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// The argument keys each tool accepts, for [`check_known_args`].
///
/// `None` means "not a tool this server knows" — the dispatch match
/// reports that as `unknown tool`, so the key check stays out of its way.
fn known_arg_keys(tool: &str, args: &Value) -> Option<&'static [&'static str]> {
    // The script tools take a tagged input: the keys that make sense
    // depend on `kind`, and serde silently drops the other variant's
    // keys (`{"kind":"path","path":"a.rn","source":"..."}` ran the file
    // and ignored the source the caller may have meant). An unknown
    // `kind` falls through to the union so serde's own
    // `unknown variant` error is what the caller sees.
    let script_kind = args.get("kind").and_then(|k| k.as_str());
    Some(match tool {
        "run.submit" => &["scene"],
        "run.status" | "run.results" | "run.cancel" => &["task_id"],
        "script.check" => match script_kind {
            Some("text") => &["kind", "source"],
            Some("path") => &["kind", "path"],
            _ => &["kind", "source", "path"],
        },
        "script.run" => match script_kind {
            Some("text") => &["kind", "source", "seed"],
            Some("path") => &["kind", "path", "seed"],
            _ => &["kind", "source", "path", "seed"],
        },
        "design.study" => &["study", "out"],
        "aircraft.build" => &["assembly_path", "out_dir"],
        "vehicle.build" => &[
            "kind",
            "params",
            "out_dir",
            "drawing",
            "step",
            "density_kg_m3",
            "densities",
        ],
        "vehicle.report" => &["kind", "params", "density_kg_m3", "densities"],
        "cad.validate" => &["path", "units"],
        "cad.step.export" => &["path", "out", "units", "name"],
        "cad.step.import" => &["path"],
        "aircraft.list" => &["assembly_path"],
        "selection.list" => &["scene"],
        "vlm.avl" => &["avl_path", "alpha_deg", "mach"],
        "cfd.rans_unstructured" => &["msh_path", "re", "iters"],
        // `nx`/`ny`/`nz` count as known here only so the dispatch arm's
        // legacy message ("pass 'res' instead") is what refuses them,
        // not the generic unknown-key error.
        "cfd.lbm_external" => &[
            "mesh_path",
            "units",
            "res",
            "re",
            "steps",
            "async",
            "nx",
            "ny",
            "nz",
        ],
        "cfd.vlm_viscous" => &[
            "span_m",
            "chord_m",
            "alpha_deg",
            "mach",
            "reynolds",
            "thickness_ratio",
        ],
        "multiphysics.cht" => &["k_solid", "h_conv", "t_base", "t_inf"],
        "multiphysics.acoustics" => &["duct_length_m", "c_sound_m_s", "force_hist_n", "dt_s"],
        "multiphysics.emag" => &["freq_hz", "jz"],
        "multiphysics.fsi" => &["velocity_m_s", "n_speeds"],
        "opt.doe_nsga2" => &["samples", "generations"],
        "cluster.inventory" => &[],
        "cad.sketch" => &["leg_a", "leg_b"],
        "cad.feature_tree" => &["pattern_count", "pitch_m"],
        "cad.mates" => &["gap_m", "bend_angle_deg"],
        // `ext.*` names the extension host, never a physics shortcut. The
        // dynamic `ext.<mod_id>.<tool>` names an extension advertises are
        // deliberately absent: they fall through to `None` here and are
        // validated against the capability's own `params_schema` instead.
        "ext.list" => &[],
        "ext.inspect" => &["id"],
        "ext.scaffold" => &[
            "id",
            "out_dir",
            "backend",
            "kind",
            "mode",
            "target",
            "name",
            "description",
            "force",
            "abi_path",
        ],
        "ext.build" => &[
            "dir",
            "id",
            "debug",
            "cargo",
            "target_dir",
            "wasm_target",
            "offline",
            "no_pins",
        ],
        "ext.validate" => &["id"],
        "ext.load" | "ext.unload" | "ext.reload" => &["id"],
        "ext.test" => &["id", "capability", "args", "scene"],
        "vcs.init" => &[],
        "vcs.commit" => &["message", "author", "allow_empty", "timestamp"],
        "vcs.log" => &["limit"],
        "vcs.branch" => &["name", "start", "delete", "force"],
        "vcs.checkout" => &["target", "force"],
        "vcs.restore" => &["commit", "paths"],
        "vcs.diff" => &["a", "b"],
        "vcs.status" => &[],
        "vcs.merge" => &["branch", "strategy", "message", "author"],
        "vcs.fsck" => &[],
        "remote.health" | "remote.submit" | "remote.status" | "remote.cancel"
        | "remote.result" => &[
            "url", "token_env", "scene", "job_id", "out_dir", "wait", "timeout_s",
        ],
        _ => return None,
    })
}

/// Checks a dynamic `ext.<mod_id>.<tool>` call against the capability's own
/// `params_schema`.
///
/// Only the JSON-Schema subset a manifest realistically writes is enforced:
/// `required` keys must be present, and a property with a `type` (`number`,
/// `integer`, `string`, `boolean`, `object`, `array`, `null`) must have that
/// type. `additionalProperties: false` refuses an undeclared key by name.
/// A schema without those keywords passes every object through unchanged.
fn check_extension_args(tool: &str, schema: &Value, args: &Value) -> Result<(), String> {
    let empty = serde_json::Map::new();
    let obj = match args {
        Value::Null => &empty,
        Value::Object(obj) => obj,
        other => {
            return Err(format!(
                "'arguments' for tool '{tool}' must be an object of named arguments, got {}",
                value_kind(other)
            ));
        }
    };
    if let Some(required) = schema.get("required").and_then(|r| r.as_array()) {
        for key in required.iter().filter_map(|k| k.as_str()) {
            if !obj.contains_key(key) {
                return Err(format!(
                    "missing required argument '{key}' for tool '{tool}' (declared in the \
                     extension's params_schema)"
                ));
            }
        }
    }
    if let Some(props) = schema.get("properties").and_then(|p| p.as_object()) {
        let closed = schema
            .get("additionalProperties")
            .and_then(|a| a.as_bool())
            == Some(false);
        for (key, value) in obj {
            let Some(prop_schema) = props.get(key) else {
                if closed {
                    return Err(format!(
                        "unknown argument '{key}' for tool '{tool}' (the extension's \
                         params_schema sets additionalProperties: false)"
                    ));
                }
                continue;
            };
            let Some(want) = prop_schema.get("type").and_then(|t| t.as_str()) else {
                continue;
            };
            let ok = match want {
                "number" => value.is_number(),
                "integer" => value.is_i64() || value.is_u64(),
                "string" => value.is_string(),
                "boolean" => value.is_boolean(),
                "object" => value.is_object(),
                "array" => value.is_array(),
                "null" => value.is_null(),
                _ => true,
            };
            if !ok {
                return Err(format!(
                    "argument '{key}' for tool '{tool}' must be of type {want}, got {}",
                    value_kind(value)
                ));
            }
        }
    }
    Ok(())
}

/// Refuses argument keys the tool does not declare.
///
/// The typed readers above refuse a known key with the wrong type, but
/// an unknown key — `{"alpah_deg": 5}`, `{"alpha": 4}` — was silently
/// dropped and the tool solved at its default, returning a plausible
/// coefficient for a case the caller did not ask for. That is the exact
/// failure the argument contract exists to prevent, so a key the tool
/// does not declare is now an error naming the key, the closest known
/// key when one is near, and the full known set. `arguments` itself
/// must be an object (or absent/`null`, read as empty): a bare string
/// or number used to fall through every `args.get(...)` and solve at
/// defaults the same way.
fn check_known_args(tool: &str, args: &Value) -> Result<(), String> {
    let Some(known) = known_arg_keys(tool, args) else {
        return Ok(());
    };
    let obj = match args {
        Value::Null => return Ok(()),
        Value::Object(obj) => obj,
        other => {
            return Err(format!(
                "'arguments' for tool '{tool}' must be an object of named arguments, got {}",
                value_kind(other)
            ));
        }
    };
    for key in obj.keys() {
        if known.contains(&key.as_str()) {
            continue;
        }
        let hint = closest_known_key(key, known)
            .map(|near| format!("; did you mean '{near}'?"))
            .unwrap_or_default();
        let known_list = if known.is_empty() {
            format!("tool '{tool}' takes no arguments")
        } else {
            format!("known arguments: {}", known.join(", "))
        };
        return Err(format!(
            "unknown argument '{key}' for tool '{tool}'{hint} ({known_list}); \
             unknown keys are refused rather than ignored, so a typo cannot \
             silently solve at a default"
        ));
    }
    Ok(())
}

/// The known key a typo most plausibly meant: a prefix/substring
/// relative (`alpha` → `alpha_deg`) or within edit distance 2
/// (`alpah_deg` → `alpha_deg`). `None` when nothing is close, so the
/// error does not guess wildly.
fn closest_known_key<'a>(key: &str, known: &[&'a str]) -> Option<&'a str> {
    let mut best: Option<(&str, usize)> = None;
    for cand in known {
        let dist = if cand.starts_with(key) || key.starts_with(cand) {
            // `alpha` for `alpha_deg` is a truncation, not a 4-edit typo.
            1
        } else {
            edit_distance(key, cand)
        };
        if dist <= 2 && best.map(|(_, d)| dist < d).unwrap_or(true) {
            best = Some((cand, dist));
        }
    }
    best.map(|(cand, _)| cand)
}

/// Levenshtein distance over chars; argument keys are short ASCII, so
/// the quadratic table is a handful of cells.
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != *cb);
            cur.push(sub.min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

fn load_source(project_root: &Path, input: &ScriptSourceInput) -> Result<String, String> {
    match input {
        ScriptSourceInput::Text { source } => Ok(source.clone()),
        ScriptSourceInput::Path { path } => {
            let full = resolve_project_script_path(project_root, path)?;
            std::fs::read_to_string(&full)
                .map_err(|e| format!("failed to read '{}': {e}", full.display()))
        }
    }
}

/// Loads an aircraft assembly from a project-relative file: either a
/// standalone assembly JSON or a scene JSON carrying an `aircraft`
/// field (recognised by having both `case_name` and `aircraft`).
/// Returns the parsed assembly plus its JSON value for the cad build.
/// The assembly is structurally validated before it is returned.
pub fn load_project_assembly(
    project_root: &Path,
    rel: &str,
) -> Result<(AircraftAssembly, Value), String> {
    let full = resolve_project_script_path(project_root, rel)?;
    let raw = std::fs::read_to_string(&full)
        .map_err(|e| format!("failed to read '{}': {e}", full.display()))?;
    let value: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    // A scene without an `aircraft` field is not an assembly: say so by
    // name instead of letting the assembly parse fail on `missing field
    // 'name'`, which sent the caller looking for a name the file never
    // had.
    if value.get("aircraft").is_none() && value.get("case_name").is_some() {
        return Err(format!(
            "scene '{rel}' has no 'aircraft' field; pass an aircraft assembly JSON, \
             or a scene JSON carrying an 'aircraft' assembly"
        ));
    }
    let assembly_value = match value.get("aircraft") {
        Some(aircraft) if value.get("case_name").is_some() => aircraft.clone(),
        _ => value,
    };
    let assembly: AircraftAssembly =
        serde_json::from_value(assembly_value.clone()).map_err(|e| e.to_string())?;
    assembly.validate().map_err(|e| e.to_string())?;
    Ok((assembly, assembly_value))
}

/// Builds every component of a project-relative assembly file into
/// validated STL meshes under a project-relative output directory.
/// Returns the cad build report. No mass is included: materials
/// resolution lives in the CLI layer, not in MCP (see F10 spec §5).
pub fn mcp_aircraft_build(
    project_root: &Path,
    assembly_rel: &str,
    out_rel: &str,
) -> Result<Value, String> {
    let (_assembly, assembly_value) = load_project_assembly(project_root, assembly_rel)?;
    let out_dir = resolve_project_script_path(project_root, out_rel)?;
    let report =
        blackbird_cad::build_aircraft(&assembly_value, &out_dir).map_err(|e| e.to_string())?;
    serde_json::to_value(&report).map_err(|e| e.to_string())
}

/// Lists the components of a project-relative assembly file by name.
pub fn mcp_aircraft_list(project_root: &Path, assembly_rel: &str) -> Result<Value, String> {
    let (assembly, _value) = load_project_assembly(project_root, assembly_rel)?;
    let components: Vec<Value> = assembly
        .components
        .iter()
        .map(|c| {
            json!({
                "name": c.name,
                "kind": c.kind,
                "material": c.material,
                "params": c.params,
            })
        })
        .collect();
    Ok(json!(components))
}

/// Which optional artefacts a vehicle build writes.
///
/// Two flags that always travel together, so they are one value rather than
/// two adjacent `bool`s a caller could transpose without noticing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VehicleOutputs {
    /// A three-view `drawing.svg` beside the model.
    pub drawing: bool,
    /// A native `model.step` export (one solid per part).
    pub step: bool,
}

/// Build a full vehicle (drone / airplane / blueprint-airplane) from
/// strict params JSON into a project-relative output directory.
/// Writes the same GLB + per-part STLs + mass_report.json as the CLI
/// (density/appearance from `density`/`appearance` callables, or none:
/// parts without a density are named missing, never guessed), plus an
/// optional three-view drawing SVG and/or a native STEP export when
/// requested. Returns the report JSON with file paths.
pub fn mcp_vehicle_build(
    project_root: &Path,
    kind: &str,
    params: Value,
    out_rel: &str,
    outputs: VehicleOutputs,
    density: &dyn Fn(&str) -> Option<f64>,
    appearance: &blackbird_cad::vehicles::AppearanceLookup<'_>,
) -> Result<Value, String> {
    let out_dir = resolve_project_script_path(project_root, out_rel)?;
    let (parts, kind_for_report, params_json) = build_vehicle_parts(kind, params)?;
    let report = blackbird_cad::write_vehicle_output(&kind_for_report, &params_json, &parts, &out_dir, density, appearance)
        .map_err(|e| e.to_string())?;
    let mut payload = serde_json::to_value(&report).map_err(|e| e.to_string())?;
    let obj = payload.as_object_mut().expect("report object");
    obj.insert("kind".to_string(), json!(kind));
    obj.insert("out_dir".to_string(), json!(out_rel));
    obj.insert("model_glb".to_string(), json!("model.glb"));
    let mut stls: Vec<String> = parts.iter().map(|p| format!("{}.stl", p.name)).collect();
    stls.sort();
    obj.insert("part_stls".to_string(), json!(stls));
    if outputs.drawing {
        let svg = blackbird_cad::vehicles::vehicle_drawing_svg(&parts);
        let rel = "drawing.svg";
        std::fs::write(out_dir.join(rel), &svg).map_err(|e| format!("writing drawing.svg: {e}"))?;
        obj.insert("drawing".to_string(), json!(rel));
        obj.insert("drawing_svg".to_string(), json!(svg));
    }
    if outputs.step {
        match mcp_step_export(&out_dir, &parts) {
            Ok(rel) => { obj.insert("step".to_string(), json!(rel)); }
            Err(e) => { obj.insert("step_error".to_string(), json!(e)); }
        }
    }
    Ok(payload)
}

fn mcp_step_export(out_dir: &Path, parts: &[blackbird_cad::VehiclePart]) -> Result<String, String> {
    // Native STEP: one file, one MANIFOLD_SOLID_BREP per part,
    // written by blackbird-cad itself (no external FreeCAD).
    let step_parts: Vec<(String, &blackbird_cad::ValidatedMesh)> =
        parts.iter().map(|p| (p.name.clone(), &p.mesh)).collect();
    let out_step = out_dir.join("model.step");
    blackbird_cad::write_step_ap214_parts(&out_step, &step_parts).map_err(|e| e.to_string())?;
    // Round-trip gate (1%): reload the STEP with the native reader
    // and compare its volume with the summed part volumes.
    let mesh = blackbird_cad::load_and_validate_mesh(&out_step, blackbird_cad::CadUnits::Meters)
        .map_err(|e| e.to_string())?;
    let parts_vol: f64 = parts.iter().map(|p| p.mesh.report.volume_m3).sum();
    let step_vol = mesh.report.volume_m3;
    if parts_vol > 0.0 {
        let rel = (step_vol - parts_vol).abs() / parts_vol;
        if rel > 0.01 {
            return Err(format!("STEP round-trip volume {step_vol:.6} m3 differs from summed part volume {parts_vol:.6} m3 by {:.2}% (>1%)", rel * 100.0));
        }
    }
    Ok("model.step".to_string())
}

/// Parse + build parts for a vehicle kind from strict params JSON.
/// Shared by `vehicle.build` and `vehicle.report` so both refuse the
/// same bad numbers by name.
fn params_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn build_vehicle_parts(kind: &str, params: Value) -> Result<(Vec<blackbird_cad::VehiclePart>, String, Value), String> {
    use blackbird_cad::{AirplaneParams, BlueprintParams, DroneParams};
    if !params.is_object() {
        return Err(format!("params for kind '{kind}' must be a JSON object of named numbers (got {}); wrap the numbers in {{ }} with field names", params_type_name(&params)));
    }
    match kind {
        "drone" => {
            let p: DroneParams = serde_json::from_value(params).map_err(|e| format!("drone params: {e}"))?;
            let parts = blackbird_cad::build_drone(&p).map_err(|e| e.to_string())?;
            Ok((parts, "drone".to_string(), serde_json::to_value(&p).map_err(|e| e.to_string())?))
        }
        "airplane" => {
            let p: AirplaneParams = serde_json::from_value(params).map_err(|e| format!("airplane params: {e}"))?;
            let parts = blackbird_cad::build_airplane(&p).map_err(|e| e.to_string())?;
            Ok((parts, "airplane".to_string(), serde_json::to_value(&p).map_err(|e| e.to_string())?))
        }
        "blueprint-airplane" | "blueprint_airplane" => {
            let p: BlueprintParams = serde_json::from_value(params).map_err(|e| format!("blueprint-airplane params: {e}"))?;
            let parts = blackbird_cad::build_blueprint_airplane(&p).map_err(|e| e.to_string())?;
            Ok((parts, "blueprint-airplane".to_string(), serde_json::to_value(&p).map_err(|e| e.to_string())?))
        }
        other => Err(format!("kind must be drone, airplane or blueprint-airplane (got '{other}')")),
    }
}

/// Metrics-only vehicle report: builds the parts in memory and returns
/// the report (no files written). Density is caller-supplied; parts
/// without one are named missing.
pub fn mcp_vehicle_report(
    kind: &str,
    params: Value,
    density: &dyn Fn(&str) -> Option<f64>,
) -> Result<Value, String> {
    let (parts, kind_for_report, params_json) = build_vehicle_parts(kind, params)?;
    let mut report = blackbird_cad::vehicle_report(&parts, density);
    report.expected_bbox_m = blackbird_cad::vehicles::expected_bbox(&kind_for_report, &params_json).map_err(|e| e.to_string())?;
    report.bbox_difference_m = blackbird_cad::vehicles::bbox_difference_m(&parts, report.expected_bbox_m);
    let mut payload = serde_json::to_value(&report).map_err(|e| e.to_string())?;
    payload.as_object_mut().expect("object").insert("kind".to_string(), json!(kind));
    Ok(payload)
}

/// Density arguments for `vehicle.build` / `vehicle.report`:
/// `density_kg_m3` applies to every part, `densities` maps a part
/// name (or a material label) to a density and wins over the
/// global value for that part. Both are optional; absent args keep
/// the historical behaviour (every part named missing-density,
/// never a guessed density). A present-but-invalid entry is an
/// error naming the argument (and the `densities` key).
struct DensitySpec {
    global: Option<f64>,
    by_key: HashMap<String, f64>,
}

/// The density lookup handed to blackbird-cad (material label ->
/// density kg/m3); see [`vehicle_density_closure`].
type DensityClosure = Box<dyn Fn(&str) -> Option<f64>>;

fn density_spec_from_args(args: &Value) -> Result<DensitySpec, String> {
    let global = match args.get("density_kg_m3") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() && x > 0.0 => Some(x),
            _ => {
                return Err(format!(
                    "'density_kg_m3' must be a finite number > 0 (kg/m3), got {v}"
                ))
            }
        },
    };
    let mut by_key: HashMap<String, f64> = HashMap::new();
    match args.get("densities") {
        None | Some(Value::Null) => {}
        Some(Value::Object(map)) => {
            for (key, v) in map {
                match v.as_f64() {
                    Some(x) if x.is_finite() && x > 0.0 => {
                        by_key.insert(key.clone(), x);
                    }
                    _ => {
                        return Err(format!(
                            "'densities' entry '{key}' must be a finite number > 0 (kg/m3), got {v}"
                        ))
                    }
                }
            }
        }
        Some(v) => {
            return Err(format!(
                "'densities' must be an object mapping part name to density kg/m3, got {}",
                value_kind(v)
            ))
        }
    }
    Ok(DensitySpec { global, by_key })
}

/// Builds the density closure the vehicle handlers pass down.
///
/// blackbird-cad keys its density lookup by *material* label
/// (`density(&part.material)`), and several parts share a material,
/// so a material-keyed lookup alone cannot give two same-material
/// parts different densities. `vehicle_report` asks for the
/// density exactly once per part, in build order, so when
/// per-part `densities` are supplied this closure first builds the
/// parts once to learn each part's (name, material) order, then
/// answers each query with the density resolved for the next part
/// in that order: `densities[part name]` wins, then
/// `densities[material]`, then `density_kg_m3`. Keys naming no
/// part or material of this vehicle are refused by name rather
/// than silently ignored. With no `densities` entries no preview
/// build happens and the closure is the plain global lookup.
fn vehicle_density_closure(
    args: &Value,
    kind: &str,
    params: &Value,
) -> Result<DensityClosure, String> {
    let spec = density_spec_from_args(args)?;
    if spec.by_key.is_empty() {
        let global = spec.global;
        return Ok(Box::new(move |_| global));
    }
    let (preview, _, _) = build_vehicle_parts(kind, params.clone())?;
    let part_names: Vec<&str> = preview.iter().map(|p| p.name.as_str()).collect();
    let materials: Vec<&str> = preview.iter().map(|p| p.material.as_str()).collect();
    for key in spec.by_key.keys() {
        if !part_names.contains(&key.as_str()) && !materials.contains(&key.as_str()) {
            return Err(format!(
                "'densities' entry '{key}' names no part or material of this {kind} vehicle (parts: {}; materials: {})",
                part_names.join(", "),
                {
                    let mut mats: Vec<&str> = materials.to_vec();
                    mats.sort();
                    mats.dedup();
                    mats.join(", ")
                }
            ));
        }
    }
    let queue: std::collections::VecDeque<(String, Option<f64>)> = preview
        .iter()
        .map(|p| {
            let rho = spec
                .by_key
                .get(&p.name)
                .or_else(|| spec.by_key.get(&p.material))
                .copied()
                .or(spec.global);
            (p.material.clone(), rho)
        })
        .collect();
    let queue = Arc::new(Mutex::new(queue));
    let by_key = spec.by_key.clone();
    let global = spec.global;
    Ok(Box::new(move |material: &str| -> Option<f64> {
        if let Ok(mut q) = queue.lock() {
            if let Some((expected, rho)) = q.front() {
                if expected == material {
                    let rho = *rho;
                    q.pop_front();
                    return rho;
                }
            }
        }
        by_key.get(material).copied().or(global)
    }))
}

/// Run one project-relative design study: the study and its base scene go
/// through the same one resolution path the CLI uses (relative-only,
/// base scene stays inside the project root), every sample is solved
/// through the VLM, and the deterministic report comes back. A study with
/// validation issues is an error naming the codes (it could not run); a
/// study that ran reports `refused`/`failed` samples inside the report,
/// which is data, not an error. An `out` path (project-relative) writes
/// the same report JSON there.
pub fn mcp_design_study(
    project_root: &Path,
    rel_study: &str,
    rel_out: Option<&str>,
) -> Result<Value, String> {
    let full = resolve_project_script_path(project_root, rel_study)?;
    let report = run_design_study_file(&full, project_root).map_err(|e| e.to_string())?;
    let value = serde_json::to_value(&report).map_err(|e| e.to_string())?;
    if let Some(rel) = rel_out {
        let out_full = resolve_project_script_path(project_root, rel)?;
        if let Some(parent) = out_full.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!("creating study report directory '{}': {e}", parent.display())
            })?;
        }
        let text = serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?;
        std::fs::write(&out_full, text)
            .map_err(|e| format!("writing study report '{}': {e}", out_full.display()))?;
    }
    Ok(value)
}

/// Validate one project-relative mesh file (STL/PLY/OBJ/3MF/STEP)
/// with explicit units. STEP files declare their own `LENGTH_UNIT`,
/// which the reader applies, so for STEP the caller passes `m`
/// and the declared units are authoritative (never re-applied);
/// see `cad.step.import`. Returns the `load_and_validate_mesh`
/// report JSON.
pub fn mcp_cad_validate(project_root: &Path, rel: &str, units: &str) -> Result<Value, String> {
    let full = resolve_project_script_path(project_root, rel)?;
    let units = blackbird_cad::CadUnits::from_flag(units).map_err(|e| e.to_string())?;
    let mesh = blackbird_cad::load_and_validate_mesh(&full, units).map_err(|e| e.to_string())?;
    serde_json::to_value(&mesh.report).map_err(|e| e.to_string())
}

/// Export one project-relative mesh file to a project-relative
/// native STEP AP214 file. The input is loaded with explicit
/// `units` (for STEP input the file's declared units rule, pass
/// `m`); `name` becomes the STEP product name and defaults to the
/// input file stem. Returns `{step, volume_m3, triangles, vertices}`
/// for the mesh that was written.
pub fn mcp_cad_step_export(
    project_root: &Path,
    rel_stl: &str,
    rel_step_out: &str,
    units: &str,
    name: Option<&str>,
) -> Result<Value, String> {
    let in_full = resolve_project_script_path(project_root, rel_stl)?;
    let out_full = resolve_project_script_path(project_root, rel_step_out)?;
    if let Some(parent) = out_full.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("creating STEP output directory '{}': {e}", parent.display()))?;
    }
    let units = blackbird_cad::CadUnits::from_flag(units).map_err(|e| e.to_string())?;
    let mesh = blackbird_cad::load_and_validate_mesh(&in_full, units).map_err(|e| e.to_string())?;
    let product = name
        .filter(|n| !n.trim().is_empty())
        .unwrap_or_else(|| {
            Path::new(rel_stl)
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("blackbird-cad product")
        });
    blackbird_cad::write_step_ap214(&out_full, &mesh, product).map_err(|e| e.to_string())?;
    Ok(json!({
        "step": rel_step_out,
        "volume_m3": mesh.report.volume_m3,
        "triangles": mesh.report.triangle_count,
        "vertices": mesh.report.vertex_count,
    }))
}

/// Import one project-relative native STEP file (`.step` / `.stp`
/// only). STEP files declare their own length unit, which the
/// native reader converts to metres, so validation always runs
/// with `CadUnits::Meters`. Returns the validation report JSON.
pub fn mcp_cad_step_import(project_root: &Path, rel: &str) -> Result<Value, String> {
    let ext = Path::new(rel)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if ext != "step" && ext != "stp" {
        return Err(format!(
            "cad.step.import requires a .step/.stp file (STEP units are declared in the file), got '{rel}'"
        ));
    }
    let full = resolve_project_script_path(project_root, rel)?;
    let mesh =
        blackbird_cad::load_and_validate_mesh(&full, blackbird_cad::CadUnits::Meters)
            .map_err(|e| e.to_string())?;
    serde_json::to_value(&mesh.report).map_err(|e| e.to_string())
}

/// Lists the named selections of a project-relative scene file, with
/// a `resolved` flag per selection. Same JSON shape as
/// `blackbird selection list`. Read-only: dangling references are
/// listed, not failed on. No materials resolution here (CLI-only).
pub fn mcp_selection_list(project_root: &Path, scene_rel: &str) -> Result<Value, String> {
    let full = resolve_project_script_path(project_root, scene_rel)?;
    let raw = std::fs::read_to_string(&full)
        .map_err(|e| format!("failed to read '{}': {e}", full.display()))?;
    let scene = CaseScene::from_json_str(&raw).map_err(|e| e.to_string())?;
    Ok(selection_list_json(&scene))
}

/// Parses a project-relative AVL `.avl` geometry file and solves its
/// first lifting surface with the Blackbird VLM. Returns the same JSON
/// shape as `blackbird vlm --avl`. Paths are project-scoped exactly
/// like `aircraft.list`: absolute paths and `..` escapes are rejected.
/// Alpha/mach default to 5 deg / 0.0 when omitted.
pub fn mcp_vlm_avl(
    project_root: &Path,
    avl_rel: &str,
    alpha_deg: f64,
    mach: f64,
) -> Result<Value, String> {
    let full = resolve_project_script_path(project_root, avl_rel)?;
    let text = std::fs::read_to_string(&full)
        .map_err(|e| format!("failed to read '{}': {e}", full.display()))?;
    let file = blackbird_solvers::parse_avl(&text).map_err(|e| e.to_string())?;
    blackbird_solvers::avl_solve_json(&file, avl_rel, alpha_deg, mach).map_err(|e| e.to_string())
}

pub fn mcp_script_check(
    project_root: &Path,
    input: &ScriptSourceInput,
) -> Result<AdmissionReport, String> {
    let source = load_source(project_root, input)?;
    check_script(&source).map_err(|e| e.to_string())
}

/// Submits a Rune script as an async task and returns its submission plus
/// the join handle for the worker thread.
///
/// The task id carries a per-server sequence number after the script hash:
/// the hash alone identified the script, so two runs of the same script
/// shared one id and the second outcome overwrote the first in the task
/// store, leaving the first caller polling an id that now meant the other
/// run. `run.status` / `run.results` answer for these ids from the script
/// task store, not the daemon queue.
pub fn mcp_script_run(
    daemon_cfg: &DaemonConfig,
    project_root: &Path,
    input: &ScriptSourceInput,
    seed: u64,
    task_seq: u64,
) -> Result<
    (
        ScriptTaskSubmission,
        std::thread::JoinHandle<Result<ScriptOutcome, String>>,
    ),
    String,
> {
    if !daemon_cfg.scripts.enabled {
        return Err("scripting is disabled in daemon config (scripts.enabled = false)".to_string());
    }
    let source = load_source(project_root, input)?;
    let report = check_script(&source).map_err(|e| e.to_string())?;
    // Admission refusal is a report, not an Err; submission is where
    // it becomes one, so a blocked script is still refused at submit
    // and never handed a task id.
    if !report.valid {
        return Err(format!(
            "script admission check failed: {}",
            report.diagnostics.join("\n")
        ));
    }
    let task_id = format!("task-script-{}-{task_seq}", &report.script_sha256[..12]);
    let cfg = ScriptConfig {
        instruction_budget: daemon_cfg.scripts.default_instruction_budget,
        wall_clock_timeout_ms: daemon_cfg.scripts.default_timeout_ms,
        seed,
        project_root: project_root.to_path_buf(),
        ..Default::default()
    };
    let handle =
        std::thread::spawn(move || run_script(&source, None, &cfg).map_err(|e| e.to_string()));
    Ok((
        ScriptTaskSubmission {
            task_id,
            status: "submitted".to_string(),
            script_sha256: report.script_sha256,
        },
        handle,
    ))
}

/// Window-drift ceiling for calling an external-LBM `cd` settled,
/// applied only together with the one-flow-through requirement.
///
/// Measured settling curve (cycle-3 adversarial worker, demo cube
/// Re=1000, res 10, one flow-through = 1260 steps, CPU): cd/drift =
/// 16.32/1.071 @15 steps, -2.33/0.900 @30, 1.772/0.0149 @100 (cd 38%
/// high yet drift tiny — drift is not sufficient), 1.286/0.351 @300,
/// 1.280/0.019 @630, 1.281/0.0605 @1260 (one flow-through, settled),
/// 1.295/0.038 @1890. No drift-only threshold separates these: the
/// settled 1-flow-through run drifts 0.06 while the 38%-high transient
/// drifts 0.015. The combined gate — at least one flow-through AND
/// drift below 0.10 — classifies every measured point correctly, with
/// headroom over the settled run's 0.0605. (The CLI cylinder case's
/// 0.02 is a stricter, different claim about its own averaging window;
/// applied here it would flag the measured settled run unconverged.)
/// This is a settling criterion, not validation: the S4 cylinder gate
/// is still not met, and a run can pass while being wrong for
/// resolution reasons.
pub const LBM_CD_DRIFT_SETTLED_MAX: f64 = 0.10;

/// The convergence verdict for a `cfd.lbm_external` result: whether its
/// `cd` may be quoted as a settled drag coefficient, and why not.
///
/// Two independent failure modes, because each alone has been measured
/// passing a transient: (1) the run is shorter than one domain
/// flow-through (`settling_note` present), where both window halves sit
/// inside the same start-up transient and drift reads deceptively small
/// (measured: cd 38% high at 100 steps with drift 0.0149; A6 earlier:
/// cd 30.06 at 15 steps falling to 1.20 at 300, drift 0.25 both times);
/// (2) the averaging window is still moving (`cd_window_drift` at or
/// past [`LBM_CD_DRIFT_SETTLED_MAX`]). `cd` stays in the payload either
/// way; what changes is that an unconverged run says so beside the
/// number, with the flow-through steps/fraction, the thresholds, and
/// the remedy.
fn lbm_cd_convergence(
    cd_window_drift: f64,
    settling_note: Option<&str>,
    steps: usize,
    nx: usize,
    u_inlet: f64,
) -> Value {
    let flow_through_steps = if u_inlet > 0.0 && nx > 0 {
        Some(nx as f64 / u_inlet)
    } else {
        None
    };
    let flow_through_fraction = flow_through_steps.map(|ft| steps as f64 / ft);
    let mut reasons: Vec<String> = Vec::new();
    if let Some(note) = settling_note {
        reasons.push(note.to_string());
    }
    if !cd_window_drift.is_finite() || cd_window_drift >= LBM_CD_DRIFT_SETTLED_MAX {
        reasons.push(format!(
            "cd_window_drift {cd_window_drift:.3} is at or past the {LBM_CD_DRIFT_SETTLED_MAX} settled ceiling: the averaging window's two halves still disagree, so the mean is still moving"
        ));
    }
    let unconverged = !reasons.is_empty();
    json!({
        "status": if unconverged { "unconverged" } else { "settled_window" },
        "cd_window_drift": cd_window_drift,
        "drift_threshold": LBM_CD_DRIFT_SETTLED_MAX,
        "steps": steps,
        "flow_through_steps": flow_through_steps,
        "flow_through_fraction": flow_through_fraction,
        "reasons": reasons,
        "remedy": if unconverged {
            Some("run more steps (at least one full domain flow-through, then until cd_window_drift falls below the threshold) and/or raise 'res'; do not quote cd as a steady drag coefficient until status is settled_window")
        } else {
            None
        },
        "note": "settled_window means the averaging window stopped moving past one flow-through; it is not validation — the S4 cylinder gate is NOT met on this host (see s4_gate_note)",
    })
}

/// Reynolds-number band verdict for a `cfd.lbm_external` result:
/// the shared `blackbird_gpu::external_lbm::ReynoldsBand` payload
/// (refresh cycle 8 moved the cycle-7 MCP-local block into the
/// gpu crate so CLI `cfd lbm-external` emits the identical
/// fields/values/remedy; parity is by construction, pinned by
/// tests on both adapters against the library value).
fn lbm_reynolds_band(
    flow: &blackbird_gpu::external_lbm::ExternalLbmFlow,
) -> Result<Value, String> {
    serde_json::to_value(flow.reynolds_band())
        .map_err(|e| format!("serializing reynolds_band failed: {e}"))
}

/// A prepared external-LBM job: geometry voxelised and arguments
/// validated, ready to solve synchronously or on an async worker.
/// Preparation (mesh load/validate, voxelisation) happens on the
/// submitting thread either way, so a bad mesh or argument is refused
/// at submit, not discovered by polling a failed task; only the
/// solve itself moves to the worker in async mode.
struct LbmExternalJob {
    grid: blackbird_gpu::external_lbm::VoxelGrid,
    frame: blackbird_gpu::external_lbm::ExternalLatticeFrame,
    cells_across: usize,
    re: f64,
    reynolds_band: Value,
    steps: usize,
    input_source: String,
    input_note: String,
}

impl LbmExternalJob {
    /// The request summary persisted with an async task and echoed
    /// by `run.status`, so the id always says which run it was.
    fn request_summary(&self) -> Value {
        json!({
            "tool": "cfd.lbm_external",
            "input_source": self.input_source,
            "grid": [self.frame.nx, self.frame.ny, self.frame.nz],
            "res": self.cells_across,
            "re": self.re,
            "reynolds_band_status": self.reynolds_band["status"],
            "steps": self.steps,
        })
    }
}

fn prepare_lbm_external(project_root: &Path, args: &Value) -> Result<LbmExternalJob, String> {
    use blackbird_gpu::external_lbm::{
        external_lattice_for_bounds, mesh_bounds, voxelize_mesh_to_grid,
    };
    if args.get("nx").is_some() || args.get("ny").is_some() || args.get("nz").is_some() {
        return Err("'nx'/'ny'/'nz' are no longer accepted: the lattice spacing follows from 'res' (cells across the body) so that cells stay cubic; pass 'res' instead".to_string());
    }
    let cells_across = count_arg(args, "res", 20)? as usize;
    let re = num_arg(args, "re", 1000.0)?;
    let steps = count_arg(args, "steps", 15)? as usize;
    // A 0-step run reports cd 0.0 without solving anything:
    // refuse it instead of returning coefficients for a
    // solve that never happened.
    if steps == 0 {
        return Err("'steps' must be at least 1, got 0".to_string());
    }
    // Step budget (adversarial cycle 6), mirroring the scene CPU
    // LBM cap: an unbounded step count blocks the synchronous call
    // forever with no cancel surface, and an async task forever
    // with one nobody may pull.
    if steps > blackbird_core::scene::MAX_LBM_CPU_STEPS as usize {
        return Err(format!(
            "'steps' {steps} is past the {} step budget for one external LBM run: \
             split the run or lower 'steps' (a settled drag needs a few domain \
             flow-throughs, not unbounded steps)",
            blackbird_core::scene::MAX_LBM_CPU_STEPS
        ));
    }
    // Real geometry when the caller supplies a validated mesh file; otherwise the
    // built-in demo cube, and the answer says so.
    let (positions, triangles, input_source, input_note) = match str_arg(args, "mesh_path")? {
        Some(rel) => {
            let units_flag = req_str(args, "units").map_err(|e| {
                format!(
                    "{e}; 'units' is required with 'mesh_path' \
                     (m | mm | in) and is never guessed"
                )
            })?;
            let units =
                blackbird_cad::CadUnits::from_flag(units_flag).map_err(|e| e.to_string())?;
            let path = resolve_project_script_path(project_root, rel)?;
            let mesh =
                blackbird_cad::load_and_validate_mesh(&path, units).map_err(|e| e.to_string())?;
            // A mesh that fails mandatory validation (degenerate
            // triangles, open shell, non-positive volume) must not
            // reach the solver (adversarial cycle 7, pipeline flag:
            // the CLI path refused these while this path voxelised
            // and solved anyway -- an open cube returned cd -125
            // synchronously and submitted happily async). Refuse at
            // prepare, so sync and async refuse identically at
            // submit, naming the file and the validation errors.
            if !mesh.report.valid_for_solver {
                return Err(format!(
                    "mesh file {rel} is not valid for the solver: {}",
                    mesh.report.errors.join("; ")
                ));
            }
            (
                mesh.vertices_m,
                mesh.triangles,
                format!("mesh:{rel}"),
                format!(
                    "validated mesh (watertight={}, volume_m3={:.6e})",
                    mesh.report.watertight, mesh.report.volume_m3
                ),
            )
        }
        None => {
            let pos = [
                [0.4, 0.35, 0.35],
                [0.6, 0.35, 0.35],
                [0.6, 0.65, 0.35],
                [0.4, 0.65, 0.35],
                [0.4, 0.35, 0.65],
                [0.6, 0.35, 0.65],
                [0.6, 0.65, 0.65],
                [0.4, 0.65, 0.65],
            ];
            let tris = [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [2, 3, 7],
                [2, 7, 6],
                [0, 4, 7],
                [0, 7, 3],
                [1, 2, 6],
                [1, 6, 5],
            ];
            (
                pos.to_vec(),
                tris.to_vec(),
                "built-in demo cube".to_string(),
                "no mesh_path given: a 0.2-cube, not user geometry".to_string(),
            )
        }
    };
    let bounds =
        mesh_bounds(&positions).ok_or("mesh has no finite vertices to voxelise".to_string())?;
    let frame = external_lattice_for_bounds(bounds, cells_across).map_err(|e| e.to_string())?;
    // Lattice budget BEFORE voxelisation (adversarial cycle 6):
    // the governor check used to run only inside the solve, after
    // voxelise had already allocated flags/wall arrays sized by
    // 'res' — res=100000 asked for ~1e17 cells and aborted the
    // server on the submitting thread, async or not. The same
    // check the solve runs (172 bytes/cell) now refuses at submit.
    blackbird_gpu::validate_lattice_budget(
        frame.nx as u64,
        frame.ny as u64,
        frame.nz as u64,
        172,
    )
    .map_err(|e| {
        format!(
            "'res' {cells_across} builds a {}x{}x{} lattice the memory budget refuses \
             before voxelisation: {e}; lower 'res'",
            frame.nx, frame.ny, frame.nz
        )
    })?;
    let grid = voxelize_mesh_to_grid(
        &positions,
        &triangles,
        frame.domain_min,
        frame.domain_max,
        frame.nx,
        frame.ny,
        frame.nz,
    )
    .map_err(|e| e.to_string())?;
    // Reference length and area come from the voxelised body, so cd
    // is a coefficient for this geometry rather than for the box.
    if grid.projected_height_cells() <= 0.0 || grid.frontal_area_cells() <= 0.0 {
        return Err("voxelisation produced no solid cells; raise 'res' or check that the mesh encloses a volume".to_string());
    }
    // Validate 're' at prepare (adversarial cycle 6): re=0 / -5 /
    // 1e308 used to submit async happily and fail later on the
    // worker, while the synchronous call refused immediately —
    // the async contract is that a bad request is refused at
    // submit, not discovered by polling. Same flow derivation the
    // solve runs.
    let flow = blackbird_gpu::external_lbm::ExternalLbmFlow::new(
        blackbird_gpu::external_lbm::DEFAULT_INLET_VELOCITY,
        re,
        grid.projected_height_cells(),
    )
    .map_err(|e| format!("'re' {re} is not a solvable external LBM case: {e}"))?;
    Ok(LbmExternalJob {
        grid,
        frame,
        cells_across,
        re,
        reynolds_band: lbm_reynolds_band(&flow)?,
        steps,
        input_source,
        input_note,
    })
}

/// Solves a prepared job and builds the result payload. One code
/// path for the synchronous call and the async worker, so an async
/// completion carries exactly the synchronous payload — cd_status /
/// cd_convergence labelling and settling notes included — and an
/// uncancelled async run's coefficients are the synchronous run's.
/// Cancellation returns the solver's phase/step wording as the
/// error; no payload is built for a partial run.
fn run_lbm_external_job(job: &LbmExternalJob, cancel: &CancelToken) -> Result<Value, String> {
    use blackbird_gpu::external_lbm::{solve_external_lbm_3d_cancellable, DEFAULT_INLET_VELOCITY};
    let res = solve_external_lbm_3d_cancellable(
        &job.grid,
        DEFAULT_INLET_VELOCITY,
        job.re,
        job.grid.projected_height_cells(),
        job.grid.frontal_area_cells(),
        job.steps,
        cancel,
    )
    .map_err(|e| e.to_string())?;
    let mut payload = serde_json::to_value(&res).map_err(|e| e.to_string())?;
    payload["input_source"] = json!(job.input_source);
    payload["input_note"] = json!(job.input_note);
    payload["grid"] = json!([job.frame.nx, job.frame.ny, job.frame.nz]);
    payload["lattice"] = json!({
        "cells_across_body": job.cells_across,
        "h": job.frame.h,
        "domain_min": job.frame.domain_min,
        "domain_max": job.frame.domain_max,
    });
    payload["s4_gate_note"] = json!(
        "external-flow LBM is a benchmark: the S4 cylinder gate (Cd within 5% at Re 25,000) is NOT met on this host"
    );
    // The headline cd is never left as a bare number: beside
    // it, cd_status says whether it may be quoted. Drift
    // alone missed the A6 transient (cd 30.06 -> 1.20 at the
    // same 0.25 drift), so the flow-through evidence counts
    // too — see lbm_cd_convergence.
    let convergence = lbm_cd_convergence(
        res.cd_window_drift,
        res.settling_note.as_deref(),
        job.steps,
        job.frame.nx,
        DEFAULT_INLET_VELOCITY,
    );
    payload["cd_status"] = convergence["status"].clone();
    payload["cd_convergence"] = convergence;
    payload["reynolds_band"] = job.reynolds_band.clone();
    Ok(payload)
}

/// Stateful MCP JSON-RPC dispatcher for stdio transport.
pub struct McpServer {
    pub project_root: PathBuf,
    pub daemon_cfg: DaemonConfig,
    pub queue: PersistentJobQueue,
    /// Script tasks by id, persisted to `.blackbird/script_tasks.json`
    /// beside the queue's `jobs.json` so outcomes survive a server
    /// restart. A record exists from submission (`running`), so this map
    /// alone tells a running script apart from an id never issued.
    pub script_tasks: Arc<Mutex<HashMap<String, ScriptTaskRecord>>>,
    /// Where `script_tasks` persists.
    pub script_store_file: PathBuf,
    /// Sequence disambiguating repeat runs of the same script. Persisted
    /// in the store file so ids are never reissued across restarts.
    pub script_seq: Arc<AtomicU64>,
    /// Async `cfd.lbm_external` tasks by id, persisted to
    /// `.blackbird/lbm_external_tasks.json` on the script-task
    /// pattern (see [`LbmExternalTaskRecord`]).
    pub lbm_tasks: Arc<Mutex<HashMap<String, LbmExternalTaskRecord>>>,
    /// Where `lbm_tasks` persists.
    pub lbm_store_file: PathBuf,
    /// Sequence for `task-lbm-external-<seq>` ids, persisted in the
    /// store file so ids are never reissued across restarts.
    pub lbm_seq: Arc<AtomicU64>,
    /// Live cancel tokens for async external-LBM workers in this
    /// process, by task id. In-memory only: a recovered task has no
    /// worker and reports `interrupted`, never `cancelling`.
    pub lbm_cancel_tokens: Arc<Mutex<HashMap<String, CancelToken>>>,
    /// The extension host, booted once when the server starts and kept for
    /// the process lifetime so `ext.load` / `ext.unload` / `ext.reload` act on
    /// what later calls and `tools/list` queries see. Behind a mutex because
    /// loading a backend takes `&mut` the registry and JSON-RPC handlers take
    /// `&self` (the stdio loop is single-threaded, so this never contends).
    pub extensions: Arc<Mutex<blackbird_ext_host::ExtensionRegistry>>,
    /// What the boot pass did: refused loads and rejected manifests. Kept so
    /// `ext.list` reports the same shape the CLI does.
    pub extension_boot: blackbird_ext_host::BootReport,
}

/// Wraps a tool result as MCP `content` text.
///
/// Every dispatch arm used `serde_json::to_string(&x).unwrap()`, so a
/// serialisation failure (a struct field that refuses to become JSON) panicked
/// the request handler and took the whole stdio loop with it. A serialisation
/// failure is now a normal tool error that names itself.
fn text_content<T: serde::Serialize>(value: &T) -> Result<Value, String> {
    let text = serde_json::to_string(value)
        .map_err(|e| format!("serializing the tool result failed: {e}"))?;
    Ok(json!({ "content": [{ "type": "text", "text": text }] }))
}

impl McpServer {
    pub fn new(project_root: PathBuf) -> Result<Self, String> {
        Self::with_daemon_config(project_root, DaemonConfig::default())
    }

    /// Opens with a stated daemon config: its
    /// `max_concurrent_gpu_jobs` bounds concurrent scene
    /// executions in the job queue (adversarial cycle 7 -- the
    /// config existed but no constructor accepted one, so the
    /// bound could never be set).
    pub fn with_daemon_config(
        project_root: PathBuf,
        daemon_cfg: DaemonConfig,
    ) -> Result<Self, String> {
        let state_file = project_root.join(".blackbird").join("jobs.json");
        let queue =
            PersistentJobQueue::open_with_config(state_file, project_root.clone(), daemon_cfg)
                .map_err(|e| e.to_string())?;
        let script_store_file = project_root.join(".blackbird").join("script_tasks.json");
        let (script_tasks, next_seq) = load_script_task_store(&script_store_file)?;
        let lbm_store_file = project_root
            .join(".blackbird")
            .join("lbm_external_tasks.json");
        let (lbm_tasks, lbm_next_seq) = load_lbm_external_task_store(&lbm_store_file)?;
        // The extension host boots with the standard profile, like the CLI
        // and the UI: extensions under `extensions/` are discovered and loaded
        // before the first request. A refused extension is recorded in
        // `extension_boot`, never fatal to the server: a broken mod must not
        // take the tool server down with it.
        let mut extensions = blackbird_ext_host::ExtensionRegistry::new(project_root.clone());
        let extension_boot = extensions
            .boot()
            .map_err(|e| format!("extension registry boot failed: {e}"))?;
        let server = Self {
            project_root,
            daemon_cfg,
            queue,
            script_tasks: Arc::new(Mutex::new(script_tasks)),
            script_store_file,
            script_seq: Arc::new(AtomicU64::new(next_seq)),
            lbm_tasks: Arc::new(Mutex::new(lbm_tasks)),
            lbm_store_file,
            lbm_seq: Arc::new(AtomicU64::new(lbm_next_seq)),
            lbm_cancel_tokens: Arc::new(Mutex::new(HashMap::new())),
            extensions: Arc::new(Mutex::new(extensions)),
            extension_boot,
        };
        // A queued `run.submit` must run through the same extension host an
        // interactive `run` does. The queue cannot depend on the host (the host
        // depends on it, through scripts), so the adapter installs the closure
        // here: one registry, one boot, and every queued scene sees it.
        {
            let extensions = server.extensions.clone();
            server
                .queue
                .set_scene_executor(std::sync::Arc::new(move |scene, root, cancel| {
                    let mut registry = extensions.lock().map_err(|_| {
                        blackbird_solvers::SceneRunError::ExtensionRefused {
                            address: "extensions".to_string(),
                            reason: "the extension registry lock is poisoned by a panicked \
                                     worker; restart the server"
                                .to_string(),
                        }
                    })?;
                    blackbird_ext_host::run_scene_with_extensions(
                        &mut registry,
                        scene,
                        root,
                        cancel,
                    )
                    .map_err(|e| match e {
                        // The scene error is the solver's own, word for word:
                        // a pin or host refusal is the only thing this layer
                        // has to add, and it names the extension.
                        blackbird_ext_host::ExtRunError::Scene(e) => e,
                        other => blackbird_solvers::SceneRunError::ExtensionRefused {
                            address: "extensions".to_string(),
                            reason: other.to_string(),
                        },
                    })
                }));
        }
        // Write the recovered store back so `interrupted` recoveries (and
        // a migrated legacy file) are on disk, not only in memory. A
        // project dir that cannot be written yet (it may not exist until
        // the first submit) is not fatal here; the first submit's persist
        // reports that failure by name.
        if server.script_store_file.exists() {
            server.persist_script_tasks()?;
        }
        if server.lbm_store_file.exists() {
            server.persist_lbm_tasks()?;
        }
        Ok(server)
    }

    /// Persists the current script task store. Callers that hand out a
    /// task id must surface a failure rather than promise an outcome a
    /// restart would forget.
    fn persist_script_tasks(&self) -> Result<(), String> {
        let tasks = self
            .script_tasks
            .lock()
            .map_err(|_| "script task store lock was poisoned".to_string())?;
        persist_script_task_store(
            &self.script_store_file,
            &tasks,
            self.script_seq.load(Ordering::SeqCst),
        )
    }

    /// Persists the current async external-LBM task store, with the
    /// same contract as [`Self::persist_script_tasks`].
    fn persist_lbm_tasks(&self) -> Result<(), String> {
        let tasks = self
            .lbm_tasks
            .lock()
            .map_err(|_| "external LBM task store lock was poisoned".to_string())?;
        persist_lbm_external_task_store(
            &self.lbm_store_file,
            &tasks,
            self.lbm_seq.load(Ordering::SeqCst),
        )
    }

    pub fn handle_jsonrpc_line(&self, line: &str) -> Option<Value> {
        // A line that is not JSON at all is a parse error, not silence:
        // JSON-RPC wants a -32700 response with a null id, so the client
        // can tell its request never arrived instead of waiting on a
        // reply that will never come.
        let req: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                }));
            }
        };
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2026-07-28",
                "serverInfo": { "name": "blackbird-mcp", "version": env!("CARGO_PKG_VERSION") },
                "capabilities": { "tools": {} }
            })),
            "tools/list" => {
                let mut payload = json!({
                "tools": [
                    { "name": "run.submit", "description": "Submit a scene JSON to the persistent daemon queue (returns task_id immediately)" },
                    { "name": "run.status", "description": "Poll run, script, or async external-LBM status by task_id (script tasks from script.run and async cfd.lbm_external tasks are answered here too)" },
                    { "name": "run.results", "description": "Fetch completed run receipt & results, a finished script outcome, or an async external-LBM result, by task_id; a failed/cancelled run reports its error here and no partial result" },
                    { "name": "run.cancel", "description": "Cancel a queued/running job or async external-LBM task by task_id. Queued jobs cancel immediately; a running RANS/LBM solve polls the cancel flag at its iteration/step boundary and stops (GPU step ranges submit in bounded ~100 ms chunks, so at most the chunk in flight finishes), while a short direct solve (panel/VLM/propwash/unsteady) finishes first — until the worker exits the status is 'cancelling', then 'cancelled' with no results and partial coefficients discarded. Script tasks cannot be cancelled once started" },
                    { "name": "script.check", "description": "Admission-check a Rune script without executing it (a refused script returns {valid:false, diagnostics}, not an error; I/O and path failures are errors)" },
                    { "name": "script.run", "description": "Submit a Rune script as an async task (returns task_id immediately; poll it with run.status / run.results; outcomes persist in .blackbird/script_tasks.json across server restarts, and a task running at shutdown is recovered as interrupted, never left running)" },
                    { "name": "design.study", "description": "Run a project-relative design-study JSON: sample its wing-planform variables (sweep or seeded Latin hypercube), solve every sample through the VLM, and return the deterministic report (same study/scene/seed gives the same samples_hash); optional project-relative out writes the same report JSON. An invalid study is an error naming the codes; refused and failed samples are report data, never silent skips" },
                    { "name": "aircraft.build", "description": "Build every component of a project-relative aircraft assembly JSON into validated STL meshes (returns the build report; no mass — materials resolution is CLI-only)" },
                    { "name": "aircraft.list", "description": "List the components of a project-relative aircraft assembly JSON by name" },
                    { "name": "vehicle.build", "description": "Build a full vehicle (drone/airplane/blueprint-airplane from strict params JSON) into a project-relative out_dir: GLB + per-part STLs + mass_report.json, optional three-view drawing.svg and native STEP export model.step (step_error named when the export or its 1% round-trip volume gate fails); optional density_kg_m3 / densities {part: kg/m3} for mass (absent = parts named missing_density, never guessed)" },
                    { "name": "vehicle.report", "description": "Metrics-only report for a vehicle built in memory from params JSON (no files written): overall length/span/height, wing area, mean chord, aspect ratio, per-part volume/mass, centre of mass, not_modelled; uncomputable metrics named in metrics_missing; optional density_kg_m3 / densities {part: kg/m3} fill per-part mass (absent = missing_density named, never guessed)" },
                    { "name": "cad.validate", "description": "Validate a project-relative mesh file (STL/PLY/OBJ/3MF/STEP) with explicit units (STEP carries its own declared units — pass m); returns the validation report (watertight, volume, bbox, valid_for_solver)" },
                    { "name": "cad.step.export", "description": "Export a project-relative mesh file to a project-relative native STEP AP214 file (path, out, units?, name?); returns {step, volume_m3, triangles, vertices} of the exported mesh" },
                    { "name": "cad.step.import", "description": "Import a project-relative native STEP file (.step/.stp; units declared in the file) and return its validation report (watertight, volume, bbox, valid_for_solver)" },
                    { "name": "selection.list", "description": "List the named selections of a project-relative scene JSON with resolved flags and material assignments (same JSON as `blackbird selection list`; read-only, no materials resolution)" },
                    { "name": "vlm.avl", "description": "Parse a project-relative AVL .avl geometry file and solve its first lifting surface with the VLM (returns the same JSON as `blackbird vlm --avl`)" },
                    { "name": "cfd.rans_unstructured", "description": "Run unstructured Gmsh .msh v2 FVM RANS (project-relative msh_path or built-in channel)" },
                    { "name": "cfd.lbm_external", "description": "Run 3D external-flow D3Q19 LBM with Bouzidi walls and Smagorinsky LES. Synchronous by default (blocks until done, returns the result payload). With \"async\": true it returns a task_id immediately: poll run.status / run.results, and run.cancel stops it at the next chunk/step boundary discarding partial coefficients; the completed async result is the same payload. The default 15 steps is a start-up transient, not a settled drag. Read cd_status / cd_convergence in the result before quoting cd: 'unconverged' (shorter than one domain flow-through, or window drift at/past 0.10) means cd is a transient, with the reasons and remedy in cd_convergence; only 'settled_window' may be quoted, and even that is not validation. Read reynolds_band too: 'outside_band' means the stated re is not the re the lattice simulated (omega floored at very low re, LES-dominated past the fragile rate at very high re), whatever cd_status says" },
                    { "name": "cfd.vlm_viscous", "description": "Run compressible + viscous-coupled 3D VLM wing polar point" },
                    { "name": "multiphysics.cht", "description": "Run coupled Conjugate Heat Transfer (CHT)" },
                    { "name": "multiphysics.acoustics", "description": "Run FWH compact-dipole + Helmholtz duct modes" },
                    { "name": "multiphysics.emag", "description": "Run 2D Maxwell-FEM magnetostatics + eddy-current skin depth" },
                    { "name": "multiphysics.fsi", "description": "Run 2-way coupled aeroelastic flutter FSI sweep" },
                    { "name": "opt.doe_nsga2", "description": "Run Latin Hypercube DOE + RBF surrogate + NSGA-II Pareto optimization" },
                    { "name": "cluster.inventory", "description": "Probe multi-GPU adapter inventory" },
                    { "name": "cad.sketch", "description": "Solve a 2D parametric constraint sketch" },
                    { "name": "cad.feature_tree", "description": "Evaluate a parametric SolidWorks-style feature tree" },
                    { "name": "cad.mates", "description": "Solve 3D assembly mates, interference, sheet metal bend allowance, and 2D SVG drawing" },
                    { "name": "ext.list", "description": "List every discovered extension: state (loaded/discovered/disabled), backend, declared capabilities, live edits, the resolution table, and any manifests discovery refused. The server boots the standard profile at startup" },
                    { "name": "ext.inspect", "description": "Show one extension in full: manifest, digest, slots, shadow copies, disabled marker (does not load it)" },
                    { "name": "ext.scaffold", "description": "Write a new extension directory that builds and loads (backend: declarative | rune | wasm | native | process), with a namespaced id like user.my_mod" },
                    { "name": "ext.build", "description": "Run the backend's build (cargo for native/wasm) and refresh extension.json files[] pins; pass an id or a project-relative directory" },
                    { "name": "ext.validate", "description": "Check one extension (or every discovered one) without loading: manifest parses and validates and every files[] pin matches the bytes on disk" },
                    { "name": "ext.load", "description": "Load an extension into this server process; its capabilities and edits become active for later calls and its mcp_tool capabilities appear in tools/list" },
                    { "name": "ext.unload", "description": "Unload an extension, restoring the base implementation and releasing any mapped library" },
                    { "name": "ext.reload", "description": "Unload then load an extension, for a rebuilt artefact (the manifest is re-read from disk first)" },
                    { "name": "ext.test", "description": "Test an extension: with scene, load it (if needed) and solve the project-relative scene through the extension host, returning receipt and results (MODDED flagged); without scene, invoke one capability (capability defaults to the extension's first declared one) with args and return its answer" },
                    { "name": "vcs.init", "description": "Initialise the project's .blackbird/vcs store (idempotent; refuses a store of a different format). Same JSON as `blackbird vcs init --json`" },
                    { "name": "vcs.commit", "description": "Snapshot the project's scenes, models, referenced files and receipts into a content-addressed commit (message required; allow_empty to record an identical tree). Same JSON as `blackbird vcs commit --json`" },
                    { "name": "vcs.log", "description": "Show commits newest-first with short id, parents, author, time, message, receipt count and MODDED flag (optional limit). Same JSON as `blackbird vcs log --json`" },
                    { "name": "vcs.branch", "description": "List branches when neither name nor delete is given; create a branch with name (optional start revision); delete a branch by passing its name in delete (not together with name; refuses the checked-out branch and unmerged tips unless force:true). Same JSON as `blackbird vcs branch --json`" },
                    { "name": "vcs.checkout", "description": "Materialise a branch or commit into the working directory; refuses to overwrite locally modified files unless force:true, listing every path it would overwrite. Detached HEAD is reported. Same JSON as `blackbird vcs checkout --json`" },
                    { "name": "vcs.restore", "description": "Restore named project-relative paths from a commit without moving HEAD. Same JSON as `blackbird vcs restore --json`" },
                    { "name": "vcs.diff", "description": "Field-by-field diff (JSON paths for scenes/aircraft, mesh stat deltas, receipt coefficient deltas, extensions_applied diff) between two revisions or HEAD and the working tree. Same JSON as `blackbird vcs diff --json`" },
                    { "name": "vcs.status", "description": "Modified / added / deleted files vs HEAD, compared by content hash. Same JSON as `blackbird vcs status --json`" },
                    { "name": "vcs.merge", "description": "Three-way merge of a branch into HEAD: fast-forward when possible, field-level JSON merge for disjoint edits, named conflict list (path, base, ours, theirs) with no commit and HEAD unchanged on conflict; strategy ours|theirs only when passed explicitly and recorded. Same JSON as `blackbird vcs merge --json`" },
                    { "name": "vcs.fsck", "description": "Verify every ref, commit, tree and object hash in the version store; missing or corrupt objects are named. Same JSON as `blackbird vcs fsck --json`" },
                    { "name": "remote.health", "description": "GET /health on a Blackbird remote worker (the only unauthenticated route): version, profile, loaded extensions, GPU adapter, queue depth, sealed VRAM ceiling" },
                    { "name": "remote.submit", "description": "Submit a project-relative scene to a remote worker: local preflight runs first and sealed blockers stop locally; token comes from the environment variable named by token_env (never a literal argument). With wait:true polls, fetches and verifies the result locally and returns receipt/results/verification (or a loud error naming the mismatch and quarantine path)" },
                    { "name": "remote.status", "description": "Show one remote job (job_id) or list worker jobs: status, progress events, log tail, error, cancel latency" },
                    { "name": "remote.cancel", "description": "Request cancellation of a remote job and poll until it reaches a terminal state; reports worker and observed cancel latency" },
                    { "name": "remote.result", "description": "Fetch a completed remote job's result bundle and verify it locally: receipt results_hash recomputed and every artifact sha256 checked; a mismatch is refused by name and quarantined under out_dir" },
                ]
                });
                self.merge_extension_tools(&mut payload);
                Ok(payload)
            }
            "tools/call" => self.call_tool(&params),
            _ => Err(format!("unknown method '{method}'")),
        };

        let id = id?;
        Some(match result {
            Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
            Err(msg) => {
                json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32000, "message": msg } })
            }
        })
    }

    /// Appends the `mcp_tool` capabilities of loaded extensions to a
    /// `tools/list` payload.
    ///
    /// Rebuilt on every call, so a hot-loaded extension's tools appear at the
    /// next query and an unloaded one's disappear. A name that collides with
    /// one already listed is skipped rather than shadowing it.
    fn merge_extension_tools(&self, payload: &mut Value) {
        let Ok(registry) = self.extensions.lock() else {
            return;
        };
        let Some(tools) = payload.get_mut("tools").and_then(|t| t.as_array_mut()) else {
            return;
        };
        for binding in registry.mcp_tools() {
            if tools.iter().any(|t| {
                t.get("name").and_then(|n| n.as_str()) == Some(binding.tool_name.as_str())
            }) {
                continue;
            }
            let schema = binding
                .params_schema
                .clone()
                .unwrap_or_else(|| json!({ "type": "object" }));
            tools.push(json!({
                "name": binding.tool_name,
                "description": binding.description.clone().unwrap_or_else(|| format!(
                    "Capability {} from extension {}",
                    binding.address, binding.extension
                )),
                "inputSchema": schema,
            }));
        }
    }

    /// Locks the server's extension registry, naming a poisoned lock as a
    /// refusal instead of panicking the JSON-RPC loop.
    fn ext_lock(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, blackbird_ext_host::ExtensionRegistry>, String> {
        self.extensions
            .lock()
            .map_err(|_| "extension registry lock is poisoned: a previous call panicked while \
                          holding it; restart the server"
                .to_string())
    }

    /// Resolves `ext.build`'s target: a project-relative directory holding
    /// `extension.json`, or an extension id discovery found.
    fn resolve_ext_dir(
        &self,
        registry: &blackbird_ext_host::ExtensionRegistry,
        arg: &str,
    ) -> Result<PathBuf, String> {
        let path = resolve_project_script_path(&self.project_root, arg)?;
        if path
            .join(blackbird_ext_host::builder::MANIFEST_NAME)
            .is_file()
        {
            return Ok(path);
        }
        if path.is_dir() {
            return Err(format!(
                "'{arg}' is a directory but holds no `{}`: point at the extension's own directory \
                 (the one with its manifest)",
                blackbird_ext_host::builder::MANIFEST_NAME
            ));
        }
        if let Some(summary) = registry.list(&[]).into_iter().find(|s| s.id == arg) {
            return Ok(PathBuf::from(summary.dir));
        }
        Err(format!(
            "`{arg}` is neither a project-relative directory with `{}` nor an extension id that \
             discovery found; call `ext.list` to see the ids and the roots searched",
            blackbird_ext_host::builder::MANIFEST_NAME
        ))
    }

    /// Dispatches a `tools/call` name the static match did not know.
    ///
    /// Only `ext.<mod_id>.<tool>` names of **loaded** `mcp_tool` capabilities
    /// answer; everything else is the same `unknown tool` error as before.
    /// The argument contract stays strict: a capability that declared a
    /// `params_schema` is checked against its required keys and property
    /// types before the module sees the bytes.
    fn call_extension_tool(&self, name: &str, args: &Value) -> Result<Value, String> {
        if !name.starts_with("ext.") {
            return Err(format!("unknown tool '{name}'"));
        }
        let mut registry = self.ext_lock()?;
        let Some(binding) = registry
            .mcp_tools()
            .into_iter()
            .find(|binding| binding.tool_name == name)
        else {
            return Err(format!(
                "unknown tool '{name}': no loaded extension declares an `mcp_tool` with that \
                 name ({} extension(s) loaded; `ext.list` shows capabilities, and `ext.load` \
                 loads the extension that declares it)",
                registry.loaded_count()
            ));
        };
        if let Some(schema) = &binding.params_schema {
            check_extension_args(name, schema, args)?;
        }
        let text = match args {
            Value::Null => "{}".to_string(),
            other => serde_json::to_string(other)
                .map_err(|e| format!("serializing arguments failed: {e}"))?,
        };
        let answer = registry
            .invoke(&binding.address, text.as_bytes(), &CancelToken::never())
            .map_err(|e| e.to_string())?;
        match serde_json::from_slice::<Value>(&answer) {
            Ok(value) => text_content(&json!({
                "tool": name,
                "extension": binding.extension,
                "address": binding.address,
                "answer": value,
                "modded": registry.has_edits(),
            })),
            Err(_) => text_content(&json!({
                "tool": name,
                "extension": binding.extension,
                "address": binding.address,
                "answer_bytes": answer.len(),
                "answer_hex": answer.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                "note": "the capability answered bytes that are not JSON; `answer_hex` is the \
                         raw payload",
                "modded": registry.has_edits(),
            })),
        }
    }

    /// Whether `task_id` is a script task this server (or a previous
    /// process on the same project) handed out.
    fn is_script_task(&self, task_id: &str) -> bool {
        self.script_tasks
            .lock()
            .map(|tasks| tasks.contains_key(task_id))
            .unwrap_or(false)
    }

    /// Status of a script task, or `None` when the id was never issued.
    /// `running` only while this process has the worker; a task recovered
    /// from a previous process reports `interrupted` with the reason.
    fn script_status(&self, task_id: &str) -> Option<Value> {
        let rec = self.script_tasks.lock().ok()?.get(task_id).cloned()?;
        let progress = if rec.status == "running" { 0.0 } else { 1.0 };
        Some(
            json!({ "content": [{ "type": "text", "text": json!({ "task_id": task_id, "status": rec.status, "progress": progress, "error": rec.error }).to_string() }] }),
        )
    }

    /// Outcome of a script task, or `None` when the id was never issued.
    /// A task still running (or interrupted by a restart) reports that
    /// status with no outcome rather than an empty result; a failed one
    /// reports its error.
    fn script_results(&self, task_id: &str) -> Option<Value> {
        let rec = self.script_tasks.lock().ok()?.get(task_id).cloned()?;
        let payload = match (&rec.outcome, &rec.error) {
            (Some(outcome), _) => match serde_json::to_value(outcome) {
                Ok(v) => {
                    json!({ "task_id": task_id, "status": rec.status, "script_outcome": v, "error": Value::Null })
                }
                Err(e) => {
                    json!({ "task_id": task_id, "status": "failed", "script_outcome": Value::Null, "error": format!("serializing the script outcome failed: {e}") })
                }
            },
            (None, error) => {
                json!({ "task_id": task_id, "status": rec.status, "script_outcome": Value::Null, "error": error })
            }
        };
        Some(json!({ "content": [{ "type": "text", "text": payload.to_string() }] }))
    }

    /// Whether `task_id` is an async external-LBM task this server
    /// (or a previous process on the same project) handed out.
    fn is_lbm_task(&self, task_id: &str) -> bool {
        self.lbm_tasks
            .lock()
            .map(|tasks| tasks.contains_key(task_id))
            .unwrap_or(false)
    }

    /// Status of an async external-LBM task, or `None` when the id
    /// was never issued. While `cancelling`, the note says exactly
    /// what is still finishing (at most the submitted GPU chunk in
    /// flight, ~100 ms of steps, or one CPU step) and that no
    /// partial result will be reported.
    fn lbm_status(&self, task_id: &str) -> Option<Value> {
        let rec = self.lbm_tasks.lock().ok()?.get(task_id).cloned()?;
        let progress = if rec.status == "running" || rec.status == "cancelling" {
            0.0
        } else {
            1.0
        };
        let mut payload = json!({
            "task_id": task_id,
            "kind": "cfd.lbm_external",
            "status": rec.status,
            "progress": progress,
            "request": rec.request,
            "error": rec.error,
        });
        if rec.status == "cancelling" {
            payload["note"] = json!(
                "cancellation requested for this external LBM run; the worker stops at the next \
                 chunk/step boundary (at most the submitted GPU chunk in flight, about 100 ms of \
                 steps, finishes on the device). Partial coefficients are discarded: no result \
                 will be reported. Poll run.status until it reads 'cancelled', whose error names \
                 the phase and step reached"
            );
        }
        Some(json!({ "content": [{ "type": "text", "text": payload.to_string() }] }))
    }

    /// Result of an async external-LBM task, or `None` when the id
    /// was never issued. `result` is the synchronous payload only
    /// when `completed`; cancelled/failed/interrupted/running tasks
    /// report `result: null` with the reason — never partial
    /// coefficients dressed as a result.
    fn lbm_results(&self, task_id: &str) -> Option<Value> {
        let rec = self.lbm_tasks.lock().ok()?.get(task_id).cloned()?;
        let mut payload = json!({
            "task_id": task_id,
            "kind": "cfd.lbm_external",
            "status": rec.status,
            "request": rec.request,
            "error": rec.error,
        });
        if rec.status == "cancelling" || rec.status == "running" {
            payload["note"] = json!(
                "no result yet and, if cancellation was requested, none will be reported: \
                 partial external LBM coefficients are discarded, not returned. Poll run.status"
            );
        }
        // Splice the stored raw result text in verbatim (see the
        // `result` field doc): byte-identical to what the worker
        // produced, with no parse/re-serialize step in between.
        // Only a completed task's result is spliced: the store
        // loader already refuses a result beside any other status,
        // and this keeps a cancelled/failed task from ever
        // reporting coefficients even if a record is built in
        // memory.
        let head = payload.to_string();
        let result_text = if rec.status == "completed" {
            rec.result.as_deref().unwrap_or("null")
        } else {
            "null"
        };
        let text = format!("{},\"result\":{}}}", &head[..head.len() - 1], result_text);
        Some(json!({ "content": [{ "type": "text", "text": text }] }))
    }

    /// Requests cancellation of an async external-LBM task. Returns
    /// the reply payload, or `None` when the id was never issued.
    /// A live worker's token is fired and the record reads
    /// `cancelling` until the worker actually exits, then
    /// `cancelled` with the phase/step wording as `error` and no
    /// result. A finished task reports `cancelled: false` with its
    /// real status.
    fn lbm_cancel(&self, task_id: &str) -> Result<Option<Value>, String> {
        let status = {
            let tasks = self
                .lbm_tasks
                .lock()
                .map_err(|_| "external LBM task store lock was poisoned".to_string())?;
            match tasks.get(task_id) {
                Some(rec) => rec.status.clone(),
                None => return Ok(None),
            }
        };
        if status != "running" && status != "cancelling" {
            return Ok(Some(json!({
                "cancelled": false,
                "status": status,
                "note": "this external LBM task already finished; nothing was cancelled",
            })));
        }
        if let Ok(tokens) = self.lbm_cancel_tokens.lock() {
            if let Some(token) = tokens.get(task_id) {
                token.cancel();
            }
        }
        {
            let mut tasks = self
                .lbm_tasks
                .lock()
                .map_err(|_| "external LBM task store lock was poisoned".to_string())?;
            if let Some(rec) = tasks.get_mut(task_id) {
                // The worker may have exited between the status read
                // and here; only a still-running record becomes
                // `cancelling`, never a finished one.
                if rec.status == "running" {
                    rec.status = "cancelling".to_string();
                }
            }
        }
        self.persist_lbm_tasks()?;
        let status = self
            .lbm_tasks
            .lock()
            .ok()
            .and_then(|tasks| tasks.get(task_id).map(|rec| rec.status.clone()));
        let note = match status.as_deref() {
            Some("cancelling") => Some(
                "cancellation requested for this external LBM run; it stops at the next \
                 chunk/step boundary (at most the submitted GPU chunk in flight, about 100 ms \
                 of steps, finishes). Partial coefficients are discarded and no result will be \
                 reported. Poll run.status for 'cancelled'; its error names the phase and step \
                 reached",
            ),
            Some("cancelled") => Some(
                "cancelled; partial coefficients were discarded and no result is reported. \
                 run.results carries the phase and step reached",
            ),
            _ => None,
        };
        Ok(Some(json!({
            "cancelled": true,
            "status": status,
            "note": note,
        })))
    }

    /// Submits a prepared external-LBM job as an async task and
    /// returns the submission payload. The `running` record is
    /// persisted before the id is handed out (a persist failure is
    /// reported at submit), and the worker rewrites it
    /// `completed` / `cancelled` / `failed` on exit.
    fn submit_lbm_external_async(&self, job: LbmExternalJob) -> Result<Value, String> {
        {
            let tasks = self
                .lbm_tasks
                .lock()
                .map_err(|_| "external LBM task store lock was poisoned".to_string())?;
            let running = tasks
                .values()
                .filter(|rec| rec.status == "running" || rec.status == "cancelling")
                .count();
            if running >= MAX_CONCURRENT_LBM_EXTERNAL_TASKS {
                return Err(format!(
                    "{running} async external LBM tasks are already running, at the \
                     {MAX_CONCURRENT_LBM_EXTERNAL_TASKS} concurrent-task budget: each \
                     worker holds a budget-checked lattice on one device, so unbounded \
                     submits multiply past the memory budget. Poll run.status for one \
                     to finish, or run.cancel one, then resubmit"
                ));
            }
            if tasks.len() >= MAX_TASK_STORE_RECORDS {
                return Err(format!(
                    "external LBM task store holds {} records, at the \
                     {MAX_TASK_STORE_RECORDS} record budget; move \
                     .blackbird/lbm_external_tasks.json aside to start fresh",
                    tasks.len()
                ));
            }
        }
        let seq = self.lbm_seq.fetch_add(1, Ordering::SeqCst);
        let task_id = format!("task-lbm-external-{seq}");
        let request = job.request_summary();
        {
            let mut tasks = self
                .lbm_tasks
                .lock()
                .map_err(|_| "external LBM task store lock was poisoned".to_string())?;
            tasks.insert(
                task_id.clone(),
                LbmExternalTaskRecord::running(request.clone()),
            );
        }
        if let Err(e) = self.persist_lbm_tasks() {
            // No id was handed out and no worker started: do not
            // leave a `running` record nothing will ever finish.
            if let Ok(mut tasks) = self.lbm_tasks.lock() {
                tasks.remove(&task_id);
            }
            return Err(e);
        }
        let token = CancelToken::new();
        {
            let mut tokens = self
                .lbm_cancel_tokens
                .lock()
                .map_err(|_| "external LBM cancel token lock was poisoned".to_string())?;
            tokens.insert(task_id.clone(), token.clone());
        }
        let tasks = self.lbm_tasks.clone();
        let tokens = self.lbm_cancel_tokens.clone();
        let store_file = self.lbm_store_file.clone();
        let seq_counter = self.lbm_seq.clone();
        let tid = task_id.clone();
        std::thread::spawn(move || {
            let outcome = run_lbm_external_job(&job, &token);
            // A cancelled worker reports `cancelled` with the
            // solver's phase/step wording and no result, whatever
            // the solve returned after the token fired; a result
            // produced past a cancel request is discarded, exactly
            // like a daemon queue job.
            let finished = if token.is_cancelled() {
                LbmExternalTaskRecord {
                    status: "cancelled".to_string(),
                    request: Some(request),
                    result: None,
                    error: Some(match outcome {
                        Err(e) => e,
                        Ok(_) => "external LBM cancelled; the solve finished after \
                                  cancellation was requested and its coefficients were discarded"
                            .to_string(),
                    }),
                }
            } else {
                match outcome {
                    Ok(payload) => LbmExternalTaskRecord {
                        status: "completed".to_string(),
                        request: Some(request),
                        result: Some(payload.to_string()),
                        error: None,
                    },
                    Err(e) => LbmExternalTaskRecord {
                        status: "failed".to_string(),
                        request: Some(request),
                        result: None,
                        error: Some(e),
                    },
                }
            };
            if let Ok(mut map) = tokens.lock() {
                map.remove(&tid);
            }
            match tasks.lock() {
                Ok(mut map) => {
                    map.insert(tid, finished);
                    if let Err(e) = persist_lbm_external_task_store(
                        &store_file,
                        &map,
                        seq_counter.load(Ordering::SeqCst),
                    ) {
                        eprintln!(
                            "blackbird-mcp: persisting a finished external LBM outcome failed: {e}; \
                             it is available until this server stops"
                        );
                    }
                }
                Err(_) => eprintln!(
                    "blackbird-mcp: external LBM task store lock was poisoned; \
                     the outcome of a finished external LBM task is not recorded"
                ),
            }
        });
        Ok(json!({
            "task_id": task_id,
            "status": "submitted",
            "kind": "cfd.lbm_external",
            "note": "async external LBM: poll run.status / run.results with this task_id; \
                     run.cancel stops it at the next chunk/step boundary and discards partial \
                     coefficients. Outcomes persist in .blackbird/lbm_external_tasks.json; a task \
                     running at shutdown recovers as interrupted",
        }))
    }

    fn call_tool(&self, params: &Value) -> Result<Value, String> {
        let name = req_str(params, "name")?;
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));
        // Before any arm reads a default: a key the tool does not
        // declare is a typo until proven otherwise, and solving past
        // it answers a different question than the caller asked.
        check_known_args(name, &args)?;
        match name {
            "run.submit" => {
                let scene_val = args
                    .get("scene")
                    .cloned()
                    .ok_or("missing 'scene' argument")?;
                // Parse through `from_json_str`, not `from_value`: it is
                // the one gate on schema_version, and `from_value`
                // accepted a future version (9.9.9 was submitted and
                // solved as if it were 0.1.0) and skipped the 0.0.1
                // migration. The version error names the version.
                let scene_str = serde_json::to_string(&scene_val).map_err(|e| e.to_string())?;
                let scene = CaseScene::from_json_str(&scene_str).map_err(|e| e.to_string())?;
                let task_id = self.queue.submit(scene, false).map_err(|e| e.to_string())?;
                Ok(
                    json!({ "content": [{ "type": "text", "text": json!({ "task_id": task_id, "status": "submitted" }).to_string() }] }),
                )
            }
            "run.status" => {
                let task_id = req_str(&args, "task_id")?;
                // Script tasks live in the script task store, not the daemon
                // queue: a `task-script-*` id answered from the queue alone
                // was always "not found", even while its script was running.
                if let Some(res) = self.script_status(task_id) {
                    return Ok(res);
                }
                if let Some(res) = self.lbm_status(task_id) {
                    return Ok(res);
                }
                let rec = self.queue.get(task_id).map_err(|e| e.to_string())?;
                let mut payload = json!({ "task_id": rec.job_id, "status": rec.status, "progress": rec.progress, "error": rec.error });
                if rec.status == blackbird_daemon::JobStatus::Cancelling {
                    payload["note"] = json!("cancellation requested; the worker is still inside the solve and stops at its next iteration/step/chunk boundary (GPU step ranges submit in bounded ~100 ms chunks, so at most the chunk in flight finishes on the device; a short direct solve with no polling loop finishes first). Whatever it produces past the request is discarded: no receipt or results will be reported. Status becomes 'cancelled' when the worker exits, with the solver's wording naming where it stopped");
                }
                Ok(json!({ "content": [{ "type": "text", "text": payload.to_string() }] }))
            }
            "run.results" => {
                let task_id = req_str(&args, "task_id")?;
                if let Some(res) = self.script_results(task_id) {
                    return Ok(res);
                }
                if let Some(res) = self.lbm_results(task_id) {
                    return Ok(res);
                }
                let rec = self.queue.get(task_id).map_err(|e| e.to_string())?;
                // A failed run used to answer {"receipt": null, "results":
                // null} with the reason nowhere in MCP: the record carries
                // the error, so it is returned beside the nulls.
                let mut payload = json!({ "task_id": rec.job_id, "status": rec.status, "receipt": rec.receipt, "results": rec.results, "error": rec.error });
                if rec.status == blackbird_daemon::JobStatus::Cancelling {
                    payload["note"] = json!("cancelling: receipt and results stay null — partial output is discarded, not reported; poll run.status until it reads 'cancelled', whose error names where the solve stopped");
                }
                Ok(json!({ "content": [{ "type": "text", "text": payload.to_string() }] }))
            }
            "run.cancel" => {
                let task_id = req_str(&args, "task_id")?;
                if self.is_script_task(task_id) {
                    // Script workers have no cancel hook: the thread runs to
                    // completion and its outcome stays fetchable from
                    // run.results. Saying so beats a "not found" for a task
                    // id this server handed out.
                    return Ok(
                        json!({ "content": [{ "type": "text", "text": json!({ "cancelled": false, "reason": "script tasks cannot be cancelled once started; poll run.status / run.results for the outcome" }).to_string() }] }),
                    );
                }
                if self.is_lbm_task(task_id) {
                    let payload = self.lbm_cancel(task_id)?.expect("lbm task checked above");
                    return Ok(
                        json!({ "content": [{ "type": "text", "text": payload.to_string() }] }),
                    );
                }
                let cancelled = self.queue.cancel(task_id).map_err(|e| e.to_string())?;
                // Report the state the job is actually in: a running
                // solve is 'cancelling' until its worker exits, and
                // claiming 'cancelled' here would say the compute
                // stopped before it did.
                let status = self.queue.get(task_id).map(|rec| rec.status).ok();
                let note = match status {
                    Some(blackbird_daemon::JobStatus::Cancelling) => Some(
                        "cancellation requested; the solve stops at its next iteration/step/chunk boundary (at most the submitted GPU chunk in flight, about 100 ms of steps, finishes; a short direct solve finishes first). Its output past the request is discarded: no receipt or results will be reported. Poll run.status for 'cancelled'",
                    ),
                    Some(blackbird_daemon::JobStatus::Cancelled) => Some(
                        "cancelled; no receipt or results are reported for this job — run.results carries the error naming where it stopped",
                    ),
                    _ => None,
                };
                Ok(
                    json!({ "content": [{ "type": "text", "text": json!({ "cancelled": cancelled, "status": status, "note": note }).to_string() }] }),
                )
            }
            "script.check" => {
                let input: ScriptSourceInput =
                    serde_json::from_value(args).map_err(|e| e.to_string())?;
                let rep = mcp_script_check(&self.project_root, &input)?;
                text_content(&rep)
            }
            "script.run" => {
                // Concurrency + store-record budgets before any
                // worker spawns (cycle 9).
                {
                    let tasks = self
                        .script_tasks
                        .lock()
                        .map_err(|_| "script task store lock was poisoned".to_string())?;
                    let running = tasks.values().filter(|r| r.status == "running").count();
                    if running >= MAX_CONCURRENT_SCRIPT_TASKS {
                        return Err(format!(
                            "{running} script tasks are already running, at the \
                             {MAX_CONCURRENT_SCRIPT_TASKS} concurrent-task budget: \
                             each worker runs under its own time/memory budget, so \
                             unbounded submits multiply that past the host; poll \
                             run.status and resubmit when one finishes"
                        ));
                    }
                    if tasks.len() >= MAX_TASK_STORE_RECORDS {
                        return Err(format!(
                            "script task store holds {} records, at the \
                             {MAX_TASK_STORE_RECORDS} record budget; move \
                             .blackbird/script_tasks.json aside to start fresh",
                            tasks.len()
                        ));
                    }
                }
                let seed = count_arg(&args, "seed", 0)?;
                let input: ScriptSourceInput =
                    serde_json::from_value(args).map_err(|e| e.to_string())?;
                let seq = self.script_seq.fetch_add(1, Ordering::SeqCst);
                let (sub, handle) =
                    mcp_script_run(&self.daemon_cfg, &self.project_root, &input, seed, seq)?;
                let tid = sub.task_id.clone();
                // Record `running` and persist BEFORE handing out the id:
                // a restart from here on recovers this task as
                // `interrupted` (or with its outcome) instead of
                // forgetting the id was ever issued. A persist failure is
                // reported now, not discovered after the restart.
                {
                    let mut tasks = self
                        .script_tasks
                        .lock()
                        .map_err(|_| "script task store lock was poisoned".to_string())?;
                    tasks.insert(
                        tid.clone(),
                        ScriptTaskRecord::running(sub.script_sha256.clone()),
                    );
                }
                if let Err(e) = self.persist_script_tasks() {
                    // No id was handed out: do not leave a running
                    // record the collector would later complete
                    // into a store that cannot be written, and
                    // whose id nobody knows (cycle 10). The worker
                    // itself finishes harmlessly; its handle is
                    // dropped with this error.
                    if let Ok(mut tasks) = self.script_tasks.lock() {
                        tasks.remove(&tid);
                    }
                    return Err(e);
                }
                let tasks = self.script_tasks.clone();
                let store_file = self.script_store_file.clone();
                // Shared, not captured by value: a collector finishing
                // after a later submit must not write back a stale
                // next_seq and let a restart reissue an id.
                let seq_counter = self.script_seq.clone();
                std::thread::spawn(move || {
                    if let Ok(res) = handle.join() {
                        // A poisoned map is reported on stderr rather than
                        // panicking this worker, so the server loop survives.
                        // The outcome is persisted as well as kept in
                        // memory, so `run.results` still answers for this
                        // id after a server restart.
                        match tasks.lock() {
                            Ok(mut map) => {
                                map.insert(tid, ScriptTaskRecord::finished(res));
                                if let Err(e) = persist_script_task_store(
                                    &store_file,
                                    &map,
                                    seq_counter.load(Ordering::SeqCst),
                                ) {
                                    eprintln!(
                                        "blackbird-mcp: persisting a finished script outcome failed: {e}; \
                                         it is available until this server stops"
                                    );
                                }
                            }
                            Err(_) => eprintln!(
                                "blackbird-mcp: script task store lock was poisoned; \
                                 the result for a finished script is not recorded"
                            ),
                        }
                    }
                });
                text_content(&sub)
            }
            "aircraft.build" => {
                let assembly_path = req_str(&args, "assembly_path")?;
                let out_dir = req_str(&args, "out_dir")?;
                let rep = mcp_aircraft_build(&self.project_root, assembly_path, out_dir)?;
                text_content(&rep)
            }
            "vehicle.build" => {
                let kind = req_str(&args, "kind")?.to_string();
                let out_dir = req_str(&args, "out_dir")?.to_string();
                let params = args.get("params").cloned().unwrap_or_else(|| json!({}));
                let want_drawing = args.get("drawing").and_then(|v| v.as_bool()).unwrap_or(false);
                let want_step = args.get("step").and_then(|v| v.as_bool()).unwrap_or(false);
                // Density comes only from the caller's optional
                // density_kg_m3 / densities args (absent = parts named
                // missing-density, never a guessed material database).
                // The second closure is *appearance* (material ->
                // GLB colour/roughness), unrelated to density, and
                // stays None: no appearance args are offered here.
                let density = vehicle_density_closure(&args, &kind, &params)?;
                let rep = mcp_vehicle_build(
                    &self.project_root,
                    &kind,
                    params,
                    &out_dir,
                    VehicleOutputs {
                        drawing: want_drawing,
                        step: want_step,
                    },
                    &*density,
                    &|_| None,
                )?;
                text_content(&rep)
            }
            "vehicle.report" => {
                let kind = req_str(&args, "kind")?.to_string();
                let params = args.get("params").cloned().unwrap_or_else(|| json!({}));
                let density = vehicle_density_closure(&args, &kind, &params)?;
                let rep = mcp_vehicle_report(&kind, params, &*density)?;
                text_content(&rep)
            }
            "cad.validate" => {
                let path = req_str(&args, "path")?;
                let units = args.get("units").and_then(|v| v.as_str()).unwrap_or("m");
                let rep = mcp_cad_validate(&self.project_root, path, units)?;
                text_content(&rep)
            }
            "cad.step.export" => {
                let path = req_str(&args, "path")?.to_string();
                let out = req_str(&args, "out")?.to_string();
                let units = str_arg(&args, "units")?.unwrap_or("m").to_string();
                let name = str_arg(&args, "name")?.map(|s| s.to_string());
                let rep = mcp_cad_step_export(
                    &self.project_root,
                    &path,
                    &out,
                    &units,
                    name.as_deref(),
                )?;
                text_content(&rep)
            }
            "cad.step.import" => {
                let path = req_str(&args, "path")?;
                let rep = mcp_cad_step_import(&self.project_root, path)?;
                text_content(&rep)
            }
            "design.study" => {
                let study = req_str(&args, "study")?;
                let out = str_arg(&args, "out")?.map(|s| s.to_string());
                let rep = mcp_design_study(&self.project_root, study, out.as_deref())?;
                text_content(&rep)
            }
            "aircraft.list" => {
                let assembly_path = req_str(&args, "assembly_path")?;
                let list = mcp_aircraft_list(&self.project_root, assembly_path)?;
                text_content(&list)
            }
            "selection.list" => {
                let scene_path = req_str(&args, "scene")?;
                let list = mcp_selection_list(&self.project_root, scene_path)?;
                text_content(&list)
            }
            "vlm.avl" => {
                let avl_path = req_str(&args, "avl_path")?;
                let alpha = num_arg(&args, "alpha_deg", 5.0)?;
                let mach = num_arg(&args, "mach", 0.0)?;
                let out = mcp_vlm_avl(&self.project_root, avl_path, alpha, mach)?;
                text_content(&out)
            }
            "cfd.rans_unstructured" => {
                use blackbird_solvers::rans::RansModel;
                use blackbird_solvers::unstructured_rans::{
                    solve_unstructured_rans, UnstructuredFluidMesh, UnstructuredRansConfig,
                };
                // With no `msh_path` this runs the built-in 16x8 channel. The
                // sibling `cfd.lbm_external` labels its demo cube in the result,
                // and this one did not: an agent got a channel answer with
                // nothing saying the geometry was not its own. The label is
                // returned beside the numbers now.
                let (msh_str, input_source) = match str_arg(&args, "msh_path")? {
                    Some(rel) => {
                        let p = resolve_project_script_path(&self.project_root, rel)?;
                        (
                            std::fs::read_to_string(&p)
                                .map_err(|e| format!("failed to read '{}': {e}", p.display()))?,
                            format!("mesh:{rel}"),
                        )
                    }
                    None => (
                        UnstructuredFluidMesh::generate_channel_msh2(16, 8, 2.0, 0.5),
                        "built-in 16x8 channel (no msh_path given)".to_string(),
                    ),
                };
                let re = num_arg(&args, "re", 1e5)?;
                let iters = count_arg(&args, "iters", 25)? as usize;
                // Parity with the CLI cap (cycle 8 CLI, cycle 9
                // MCP): iters 100000000 was accepted here and ran
                // unbounded while `cfd rans-unstructured` refused.
                if iters == 0 || iters > blackbird_core::scene::MAX_RANS_ITERATIONS {
                    return Err(format!(
                        "'iters' {iters} is outside 1..={}: reduce iters",
                        blackbird_core::scene::MAX_RANS_ITERATIONS
                    ));
                }
                let mesh =
                    UnstructuredFluidMesh::from_gmsh_msh2(&msh_str).map_err(|e| e.to_string())?;
                let res = solve_unstructured_rans(
                    &mesh,
                    &UnstructuredRansConfig {
                        model: RansModel::KOmegaSst,
                        reynolds: re,
                        freestream_u: 1.0,
                        ref_area: 1.0,
                        ref_chord: 1.0,
                        iterations: iters,
                        moment_ref_m: [0.0; 3],
                        inlet_pressure_pa: None,
                        target_mass_flow: None,
                        use_wall_function: false,
                        scalable_wall_function: false,
                        use_second_order_convection: false,
                        momentum_residual_tol: 0.0,
                        max_iterations: 0,
                    },
                )
                .map_err(|e| e.to_string())?;
                // The label belongs in the payload, not on the `content`
                // wrapper: an agent reads the payload, and `text_content` wraps
                // whatever it is given, so inserting after the wrap would put the
                // field beside `content` where the tool's own readers never look.
                let mut payload = serde_json::to_value(&res).map_err(|e| e.to_string())?;
                payload["input_source"] = json!(input_source);
                payload["gate_note"] = json!(
                    "unstructured RANS: the S1 mesh-import path runs on a real .msh; \
                     the S2 force/moment and S3 h-refinement gates are NOT met, so these \
                     coefficients are measured on this mesh and are not validated against \
                     reference data"
                );
                text_content(&payload)
            }
            "cfd.lbm_external" => {
                // Synchronous by default, exactly as before. With
                // `"async": true` the prepared job runs on a worker
                // under a cancel token and this call returns its
                // task_id immediately; preparation (arguments, mesh
                // validation, voxelisation) still happens here, so
                // a bad request is refused at submit either way.
                let async_run = bool_arg(&args, "async", false)?;
                let job = prepare_lbm_external(&self.project_root, &args)?;
                if async_run {
                    let payload = self.submit_lbm_external_async(job)?;
                    Ok(json!({ "content": [{ "type": "text", "text": payload.to_string() }] }))
                } else {
                    let payload = run_lbm_external_job(&job, &CancelToken::never())?;
                    Ok(json!({ "content": [{ "type": "text", "text": payload.to_string() }] }))
                }
            }
            "cfd.vlm_viscous" => {
                use blackbird_solvers::vlm::{solve_vlm_viscous_wing, VlmWingConfig};
                let span_m = num_arg(&args, "span_m", 8.0)?;
                let chord_m = num_arg(&args, "chord_m", 1.0)?;
                let alpha_deg = num_arg(&args, "alpha_deg", 4.0)?;
                let mach = num_arg(&args, "mach", 0.45)?;
                let re = num_arg(&args, "reynolds", 3e6)?;
                let tc = num_arg(&args, "thickness_ratio", 0.12)?;
                let res = solve_vlm_viscous_wing(
                    &VlmWingConfig {
                        span_m,
                        root_chord_m: chord_m,
                        tip_chord_m: chord_m,
                        alpha_deg,
                        mach,
                        n_span: 16,
                        n_chord: 4,
                        ground_height_m: None,
                    },
                    re,
                    tc,
                )
                .map_err(|e| e.to_string())?;
                let mut out = serde_json::to_value(&res).map_err(|e| e.to_string())?;
                if let Some(obj) = out.as_object_mut() {
                    obj.insert(
                        "inputs".to_string(),
                        json!({
                            "span_m": span_m, "chord_m": chord_m, "alpha_deg": alpha_deg,
                            "mach": mach, "reynolds": re, "thickness_ratio": tc,
                        }),
                    );
                }
                text_content(&out)
            }
            "multiphysics.cht" => {
                use blackbird_solvers::cht::{solve_conjugate_heat_transfer, ChtConfig};
                let wall_thickness_m = 0.01;
                let k_solid_w_mk = num_arg(&args, "k_solid", 160.0)?;
                let h_conv_w_m2k = num_arg(&args, "h_conv", 450.0)?;
                let t_base_k = num_arg(&args, "t_base", 450.0)?;
                let t_fluid_inf_k = num_arg(&args, "t_inf", 300.0)?;
                let n_solid_cells = 24;
                let res = solve_conjugate_heat_transfer(&ChtConfig {
                    wall_thickness_m,
                    k_solid_w_mk,
                    h_conv_w_m2k,
                    t_base_k,
                    t_fluid_inf_k,
                    n_solid_cells,
                })
                .map_err(|e| e.to_string())?;
                let mut out = serde_json::to_value(&res).map_err(|e| e.to_string())?;
                if let Some(obj) = out.as_object_mut() {
                    obj.insert(
                        "inputs".to_string(),
                        json!({
                            "wall_thickness_m": wall_thickness_m, "k_solid": k_solid_w_mk,
                            "h_conv": h_conv_w_m2k, "t_base": t_base_k,
                            "t_inf": t_fluid_inf_k, "n_solid_cells": n_solid_cells,
                        }),
                    );
                }
                text_content(&out)
            }
            "multiphysics.acoustics" => {
                use blackbird_solvers::acoustics::{
                    solve_fwh_compact_dipole, solve_helmholtz_duct_modes_hz,
                };
                let duct_l = num_arg(&args, "duct_length_m", 1.0)?;
                let c_s = num_arg(&args, "c_sound_m_s", 343.0)?;
                // Real force history when supplied; otherwise a labelled demo
                // signal, because an FWH integral over invented data is not a measurement.
                // Units matter: the compact dipole takes a FORCE history in newtons.
                let (f_hist, dt_s, excitation) = match args.get("force_hist_n") {
                    Some(v) => {
                        let hist: Vec<f64> = v
                            .as_array()
                            .ok_or("'force_hist_n' must be an array of numbers")?
                            .iter()
                            .map(|x| x.as_f64().ok_or("'force_hist_n' must contain only numbers"))
                            .collect::<Result<_, _>>()?;
                        if hist.len() < 8 {
                            return Err("'force_hist_n' needs at least 8 samples".to_string());
                        }
                        if hist.len() > 1_000_000 {
                            return Err(format!(
                                "'force_hist_n' holds {} samples, past the 1000000 \
                                 sample budget for one acoustics call",
                                hist.len()
                            ));
                        }
                        let dt = args
                            .get("dt_s")
                            .and_then(|d| d.as_f64())
                            .filter(|d| *d > 0.0)
                            .ok_or(
                                "'dt_s' (positive sample spacing) is required with 'force_hist_n'",
                            )?;
                        (hist, dt, "caller-supplied force_hist_n".to_string())
                    }
                    None => {
                        let hist: Vec<f64> = (0..64)
                            .map(|i| {
                                10.0 * (2.0 * std::f64::consts::PI * 50.0 * (i as f64) * 1e-3).sin()
                            })
                            .collect();
                        (
                            hist,
                            1e-3,
                            "built-in 10 N, 50 Hz sine demo signal (not measured data; pass 'force_hist_n' + 'dt_s' for a real force history)"
                                .to_string(),
                        )
                    }
                };
                let fwh = solve_fwh_compact_dipole(&f_hist, dt_s, [0.0, 0.0, 10.0], c_s)
                    .map_err(|e| e.to_string())?;
                let modes =
                    solve_helmholtz_duct_modes_hz(duct_l, c_s, 40).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({
                    "fwh": fwh,
                    "helmholtz_modes_hz": modes,
                    "excitation_source": excitation,
                }).to_string() }] }))
            }
            "multiphysics.emag" => {
                use blackbird_emag::{eddy_current_skin_depth_and_loss, solve_magnetostatics_2d};
                let freq = num_arg(&args, "freq_hz", 400.0)?;
                let jz = num_arg(&args, "jz", 1e6)?;
                let (delta_m, p_eddy) =
                    eddy_current_skin_depth_and_loss(freq, 1000.0, 2.0e6, 1.2, 0.00035)
                        .map_err(|e| e.to_string())?;
                let emag = solve_magnetostatics_2d(
                    &[[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1], [0.05, 0.05]],
                    &[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
                    &[1.0; 4],
                    &[jz; 4],
                    &[true, true, true, true, false],
                )
                .map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({
                    "magnetostatics": emag,
                    "skin_depth_m": delta_m,
                    "eddy_loss_w_m3": p_eddy,
                    "geometry_source": "built-in 5-node square demo mesh (x, y in metres); not caller geometry",
                }).to_string() }] }))
            }
            "multiphysics.fsi" => {
                use blackbird_live::fsi::{solve_typical_section_flutter, AeroelasticConfig};
                let u_max = num_arg(&args, "velocity_m_s", 25.0)?;
                let n_speeds = count_arg(&args, "n_speeds", 10)? as usize;
                // The sweep needs at least one speed; 0 asked for a sweep
                // over nothing.
                if n_speeds == 0 || n_speeds > 100_000 {
                    return Err(format!(
                        "'n_speeds' {n_speeds} is outside 1..=100000 (the CLI \
                         multiphysics fsi --steps budget): reduce n_speeds"
                    ));
                }
                let res =
                    solve_typical_section_flutter(&AeroelasticConfig::default(), u_max, n_speeds)
                        .map_err(|e| format!("{e}"))?;
                text_content(&res)
            }
            "opt.doe_nsga2" => {
                use blackbird_opt::{latin_hypercube_sample, nsga2_minimize, RbfSurrogate};
                let samples = count_arg(&args, "samples", 16)? as usize;
                let gens = count_arg(&args, "generations", 20)? as usize;
                // 0 generations returns the unevolved initial population
                // labelled as a Pareto front; refuse it instead.
                if gens == 0 || gens > 100_000 {
                    return Err(format!(
                        "'generations' {gens} is outside 1..=100000 (the CLI opt \
                         budget): reduce generations"
                    ));
                }
                if samples == 0 || samples > 4096 {
                    return Err(format!(
                        "'samples' {samples} is outside 1..=4096 (the CLI opt \
                         budget; the RBF fit is dense in samples): reduce samples"
                    ));
                }
                let bounds = [(0.0, 1.0), (0.0, 1.0)];
                let x = latin_hypercube_sample(&bounds, samples, 42).map_err(|e| e.to_string())?;
                let y: Vec<f64> = x
                    .iter()
                    .map(|v| (v[0] - 0.3).powi(2) + (v[1] - 0.7).powi(2))
                    .collect();
                let rbf = RbfSurrogate::fit(&x, &y, 0.5).map_err(|e| e.to_string())?;
                let pareto = nsga2_minimize(&bounds, 24, gens, 7, |v| {
                    vec![
                        v[0].powi(2) + v[1].powi(2),
                        (v[0] - 1.0).powi(2) + v[1].powi(2),
                    ]
                })
                .map_err(|e| e.to_string())?;
                let front0: Vec<_> = pareto.into_iter().filter(|i| i.rank == 0).collect();
                Ok(json!({ "content": [{ "type": "text", "text": json!({
                    "lhs_samples": x.len(),
                    "rbf_pred_at_opt": rbf.predict(&[0.3, 0.7]).map_err(|e| e.to_string())?,
                    "pareto_front_0": front0,
                    "objective": "built-in demo objective (distance to (0.3,0.7) for the RBF; two shifted circles for NSGA-II), not a solver case",
                }).to_string() }] }))
            }
            "cluster.inventory" => {
                let inv = blackbird_cluster::probe_multi_gpu_inventory();
                text_content(&inv)
            }
            "cad.sketch" => {
                use blackbird_cad::sketch::{Sketch2d, SketchConstraint, SketchPoint};
                // A leg length is a dimension. `leg_a.max(0.1)` used to solve
                // a 0.1 m triangle when 0.05 m was asked for.
                let leg_a = pos_arg(&args, "leg_a", 3.0)?;
                let leg_b = pos_arg(&args, "leg_b", 4.0)?;
                let mut sk = Sketch2d {
                    points: vec![
                        SketchPoint {
                            id: 0,
                            x: 0.0,
                            y: 0.0,
                            fixed: true,
                        },
                        SketchPoint {
                            id: 1,
                            x: leg_a * 0.9,
                            y: 0.15,
                            fixed: false,
                        },
                        SketchPoint {
                            id: 2,
                            x: 0.2,
                            y: leg_b * 1.1,
                            fixed: false,
                        },
                    ],
                    constraints: vec![
                        SketchConstraint::Horizontal { a: 0, b: 1 },
                        SketchConstraint::Vertical { a: 0, b: 2 },
                        SketchConstraint::Distance {
                            a: 0,
                            b: 1,
                            dist: leg_a,
                        },
                        SketchConstraint::Distance {
                            a: 0,
                            b: 2,
                            dist: leg_b,
                        },
                    ],
                };
                let rep = sk.solve(40, 1e-9).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({
                    "report": rep,
                    "points": sk.points,
                    "geometry_source": "built-in right-triangle sketch (leg_a x leg_b); horizontal + vertical + two distance constraints",
                }).to_string() }] }))
            }
            "cad.feature_tree" => {
                use blackbird_cad::feature_tree::{FeatureNode, FeatureOp, FeatureTree};
                // A pitch is a length and a count is at least one. The old
                // `count.max(1)` / `pitch.max(0.01)` answered a different
                // question than the one asked.
                let count = count_arg(&args, "pattern_count", 4)? as usize;
                if count == 0 || count > 10_000 {
                    return Err(format!(
                        "'pattern_count' {count} is outside 1..=10000: each pattern \
                         instance copies the rib geometry into the evaluated body"
                    ));
                }
                let pitch = pos_arg(&args, "pitch_m", 0.25)?;
                let mut tree = FeatureTree::default();
                tree.features.push(FeatureNode {
                    id: "BaseExtrude".into(),
                    suppressed: false,
                    op: FeatureOp::ExtrudeBox {
                        width_m: 1.0,
                        height_m: 0.2,
                        depth_m: 0.5,
                    },
                });
                tree.features.push(FeatureNode {
                    id: "RibPattern".into(),
                    suppressed: false,
                    op: FeatureOp::LinearPattern {
                        count,
                        spacing_x_m: pitch,
                    },
                });
                let body = tree.evaluate().map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({
                    "active_feature_count": body.active_feature_count,
                    "vertex_count": body.positions.len(),
                    "triangle_count": body.triangles.len(),
                    "geometry_source": "built-in 1x0.2x0.5 m extrude + linear pattern demo",
                }).to_string() }] }))
            }
            "cad.mates" => {
                use blackbird_cad::mates::{
                    project_orthographic_svg, sheet_metal_flat_length,
                    solve_mates_and_check_interference, AssemblyMate, PartInstance,
                };
                let gap = num_arg(&args, "gap_m", 0.0)?;
                let angle = num_arg(&args, "bend_angle_deg", 90.0)?;
                let mut parts = vec![
                    PartInstance {
                        name: "Spar".into(),
                        min_local: [-0.5, -0.1, -0.1],
                        max_local: [0.5, 0.1, 0.1],
                        translation: [0.0; 3],
                    },
                    PartInstance {
                        name: "Rib".into(),
                        min_local: [-0.1, -0.1, -0.1],
                        max_local: [0.1, 0.1, 0.1],
                        translation: [0.2, 0.0, 0.0],
                    },
                ];
                let overlaps = solve_mates_and_check_interference(
                    &mut parts,
                    &[AssemblyMate::CoincidentX {
                        fixed_part: 0,
                        moving_part: 1,
                        offset_m: gap,
                    }],
                )
                .map_err(|e| e.to_string())?;
                // MCP argument contract: a value of the wrong size is an
                // error naming the key, never a quiet clamp to 179 deg.
                let flat = sheet_metal_flat_length(0.1, 0.1, 0.004, 0.002, angle, 0.4)
                    .map_err(|e| e.to_string())?;
                let svg = project_orthographic_svg(
                    &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.2]],
                    &[[0, 1, 2]],
                    "AssemblyDrawing",
                );
                Ok(json!({ "content": [{ "type": "text", "text": json!({
                    "interference_pairs": overlaps,
                    "sheet_metal_flat_length_m": flat,
                    "svg_bytes": svg.len(),
                    "geometry_source": "built-in spar/rib boxes + one triangle for the drawing, not caller geometry",
                }).to_string() }] }))
            }
            "ext.list" => {
                let registry = self.ext_lock()?;
                let extensions = registry.list(&[]);
                let out = json!({
                    "profile": registry.profile().as_str(),
                    "booted": true,
                    "modded": registry.has_edits(),
                    "loaded_count": registry.loaded_count(),
                    "discovered_count": extensions.len(),
                    "roots": registry.roots_json(),
                    "extensions": extensions,
                    "capabilities": registry.slots_json(),
                    "edits": registry.edit_report(),
                    "refused_loads": &self.extension_boot.refused,
                    "rejected_manifests": &self.extension_boot.rejected_manifests,
                    "note": "the server boots the standard profile at startup; `state` is the \
                             live state in this process, so a hot-load or unload is reflected on \
                             the next ext.list or tools/list",
                });
                text_content(&out)
            }
            "ext.inspect" => {
                let id = req_str(&args, "id")?;
                let registry = self.ext_lock()?;
                let detail = registry.inspect(id).map_err(|e| e.to_string())?;
                let entry = registry.entry(id);
                let out = json!({
                    "detail": detail,
                    "root": entry.map(|e| e.root_label.clone()),
                    "disabled_marker": entry.map(|e| {
                        e.dir.join(blackbird_ext_host::DISABLED_MARKER)
                            .display()
                            .to_string()
                    }),
                    "note": "inspect reads the manifest and the resolution table; it does not \
                             load the extension. `ext.validate` checks every `files[]` pin too",
                });
                text_content(&out)
            }
            "ext.scaffold" => {
                let id = req_str(&args, "id")?;
                let backend = blackbird_ext_host::BackendKind::parse(
                    str_arg(&args, "backend")?.unwrap_or("declarative"),
                )
                .map_err(|e| e.to_string())?;
                let kind = blackbird_ext_host::CapabilityKind::parse(
                    str_arg(&args, "kind")?.unwrap_or("solver"),
                )
                .map_err(|e| e.to_string())?;
                let mode = blackbird_ext_host::CapabilityMode::parse(
                    str_arg(&args, "mode")?.unwrap_or("add"),
                )
                .map_err(|e| e.to_string())?;
                let out_dir = match str_arg(&args, "out_dir")? {
                    Some(rel) => resolve_project_script_path(&self.project_root, rel)?,
                    None => self.project_root.join("extensions").join(id),
                };
                let force = bool_arg(&args, "force", false)?;
                let manifest_path =
                    out_dir.join(blackbird_ext_host::builder::MANIFEST_NAME);
                if manifest_path.is_file() && !force {
                    return Err(format!(
                        "{} already holds an extension; pass 'force': true to overwrite it, or \
                         choose another 'out_dir'",
                        out_dir.display()
                    ));
                }
                let req = blackbird_ext_host::ScaffoldRequest {
                    id: id.to_string(),
                    name: str_arg(&args, "name")?.map(str::to_string),
                    backend,
                    kind,
                    mode,
                    target: str_arg(&args, "target")?.map(str::to_string),
                    out_dir,
                    description: str_arg(&args, "description")?.map(str::to_string),
                    abi_path: str_arg(&args, "abi_path")?.map(str::to_string),
                };
                let report =
                    blackbird_ext_host::scaffold_extension(&req).map_err(|e| e.to_string())?;
                text_content(&report)
            }
            "ext.build" => {
                let dir_arg = match (str_arg(&args, "dir")?, str_arg(&args, "id")?) {
                    (Some(dir), _) => dir.to_string(),
                    (None, Some(id)) => id.to_string(),
                    (None, None) => return Err("missing 'dir' (or 'id')".to_string()),
                };
                let dir = {
                    let registry = self.ext_lock()?;
                    self.resolve_ext_dir(&registry, &dir_arg)?
                };
                let debug = bool_arg(&args, "debug", false)?;
                let opts = blackbird_ext_host::BuildOptions {
                    release: !debug,
                    cargo: str_arg(&args, "cargo")?.map(PathBuf::from),
                    target_dir: match str_arg(&args, "target_dir")? {
                        Some(rel) => Some(resolve_project_script_path(&self.project_root, rel)?),
                        None => None,
                    },
                    wasm_target: str_arg(&args, "wasm_target")?
                        .unwrap_or(blackbird_ext_host::builder::DEFAULT_WASM_TARGET)
                        .to_string(),
                    offline: bool_arg(&args, "offline", false)?,
                    record_pins: !bool_arg(&args, "no_pins", false)?,
                };
                let report = blackbird_ext_host::build_extension(&dir, &opts)
                    .map_err(|e| e.to_string())?;
                let mut value =
                    serde_json::to_value(&report).map_err(|e| e.to_string())?;
                if let Some(obj) = value.as_object_mut() {
                    obj.insert(
                        "note".to_string(),
                        json!(
                            "the manifest's files[] pins are recomputed from the new artefact; \
                             if the extension is loaded, call ext.reload to map the new bytes"
                        ),
                    );
                }
                text_content(&value)
            }
            "ext.validate" => {
                let registry = self.ext_lock()?;
                let targets: Vec<(String, PathBuf)> = match str_arg(&args, "id")? {
                    Some(name) => {
                        let path = resolve_project_script_path(&self.project_root, name)?;
                        if path
                            .join(blackbird_ext_host::builder::MANIFEST_NAME)
                            .is_file()
                        {
                            vec![(name.to_string(), path)]
                        } else {
                            match registry.list(&[]).into_iter().find(|s| s.id == name) {
                                Some(summary) => vec![(summary.id, PathBuf::from(summary.dir))],
                                None => {
                                    return Err(format!(
                                        "`{name}` is neither a project-relative directory \
                                         holding `{}` nor an extension id that discovery found; \
                                         call `ext.list`",
                                        blackbird_ext_host::builder::MANIFEST_NAME
                                    ))
                                }
                            }
                        }
                    }
                    None => registry
                        .list(&[])
                        .into_iter()
                        .map(|s| (s.id, PathBuf::from(s.dir)))
                        .collect(),
                };
                drop(registry);
                if targets.is_empty() {
                    return Err(format!(
                        "discovery found no extensions under {}",
                        self.project_root.join("extensions").display()
                    ));
                }
                let mut rows = Vec::new();
                let mut all_valid = true;
                for (name, dir) in &targets {
                    match blackbird_ext_host::validate_extension_dir(dir) {
                        Ok(manifest) => rows.push(json!({
                            "id": manifest.id,
                            "dir": dir.display().to_string(),
                            "valid": true,
                            "backend": manifest.backend,
                            "entry": manifest.entry,
                            "capabilities": manifest.capabilities.iter()
                                .map(|c| format!("{}:{}", c.kind.as_str(), c.id))
                                .collect::<Vec<_>>(),
                            "pins": manifest.files.len(),
                        })),
                        Err(e) => {
                            all_valid = false;
                            rows.push(json!({
                                "id": name,
                                "dir": dir.display().to_string(),
                                "valid": false,
                                "error": e.to_string(),
                            }));
                        }
                    }
                }
                let out = json!({
                    "valid": all_valid,
                    "checked": rows.len(),
                    "extensions": rows,
                });
                text_content(&out)
            }
            "ext.load" | "ext.unload" | "ext.reload" => {
                let id = req_str(&args, "id")?;
                let mut registry = self.ext_lock()?;
                let action = match name {
                    "ext.load" => {
                        registry.load(id).map_err(|e| e.to_string())?;
                        "load"
                    }
                    "ext.unload" => {
                        registry.unload(id).map_err(|e| e.to_string())?;
                        "unload"
                    }
                    _ => {
                        registry.reload(id).map_err(|e| e.to_string())?;
                        "reload"
                    }
                };
                let summary = registry
                    .list(&[])
                    .into_iter()
                    .find(|s| s.id == id)
                    .ok_or_else(|| {
                        format!("`{id}` disappeared from the registry after `{action}`")
                    })?;
                let out = json!({
                    "action": action,
                    "id": id,
                    "extension": summary,
                    "loaded_count": registry.loaded_count(),
                    "loaded": registry.loaded_ids(),
                    "modded": registry.has_edits(),
                    "edits": registry.edit_report(),
                    "capabilities": registry.slots_json(),
                    "note": "the registry lives for the server process: a loaded extension stays \
                             active for later tools/call and appears in tools/list until unloaded",
                });
                text_content(&out)
            }
            "ext.test" => {
                let id = req_str(&args, "id")?;
                if let Some(scene_rel) = str_arg(&args, "scene")? {
                    let scene_path =
                        resolve_project_script_path(&self.project_root, scene_rel)?;
                    let raw = std::fs::read_to_string(&scene_path).map_err(|e| {
                        format!("reading scene '{}': {e}", scene_path.display())
                    })?;
                    let scene = CaseScene::from_json_str(&raw).map_err(|e| {
                        format!("parsing scene '{}': {e}", scene_path.display())
                    })?;
                    let base_dir = scene_path
                        .parent()
                        .map(|p| p.to_path_buf())
                        .unwrap_or_else(|| self.project_root.clone());
                    let mut registry = self.ext_lock()?;
                    // `load` is idempotent: already-loaded is a no-op, and a
                    // refused load reports why instead of solving without it.
                    registry.load(id).map_err(|e| e.to_string())?;
                    let out = blackbird_ext_host::run_scene_with_extensions(
                        &mut registry,
                        &scene,
                        &base_dir,
                        &CancelToken::never(),
                    )
                    .map_err(|e| e.to_string())?;
                    let payload = json!({
                        "scene_hash": out.receipt.scene_hash,
                        "receipt": out.receipt,
                        "results": out.results,
                        "modded": registry.has_edits(),
                        "loaded_count": registry.loaded_count(),
                    });
                    text_content(&payload)
                } else {
                    let mut registry = self.ext_lock()?;
                    registry.load(id).map_err(|e| e.to_string())?;
                    let address = match str_arg(&args, "capability")? {
                        Some(cap) => cap.to_string(),
                        None => {
                            let entry = registry.entry(id).ok_or_else(|| {
                                format!("unknown extension `{id}`")
                            })?;
                            let first = entry.manifest.capabilities.first().ok_or_else(
                                || {
                                    format!(
                                        "`{id}` declares no capabilities, so there is nothing \
                                         to test; add one to extension.json"
                                    )
                                },
                            )?;
                            first.address()
                        }
                    };
                    let text = match args.get("args") {
                        None | Some(Value::Null) => "{}".to_string(),
                        Some(v) => serde_json::to_string(v)
                            .map_err(|e| format!("serializing 'args': {e}"))?,
                    };
                    let answer = registry
                        .invoke(&address, text.as_bytes(), &CancelToken::never())
                        .map_err(|e| e.to_string())?;
                    match serde_json::from_slice::<Value>(&answer) {
                        Ok(value) => text_content(&json!({
                            "id": id,
                            "address": address,
                            "answer": value,
                            "loaded_count": registry.loaded_count(),
                            "modded": registry.has_edits(),
                        })),
                        Err(_) => text_content(&json!({
                            "id": id,
                            "address": address,
                            "answer_bytes": answer.len(),
                            "answer_hex": answer.iter().map(|b| format!("{b:02x}"))
                                .collect::<String>(),
                            "note": "the capability answered bytes that are not JSON; \
                                     `answer_hex` is the raw payload",
                            "loaded_count": registry.loaded_count(),
                            "modded": registry.has_edits(),
                        })),
                    }
                }
            }
            // Versioning (`blackbird-vcs`): same library calls as
            // `blackbird vcs ...`, scoped to the server's project root.
            name if name.starts_with("vcs.") => self.call_vcs_tool(name, &args),
            // Remote compute (`blackbird-remote`): same client library as
            // `blackbird remote ...`, token from the named env var only.
            name if name.starts_with("remote.") => self.call_remote_tool(name, &args),
            other => self.call_extension_tool(other, &args),
        }
    }

    /// `vcs.*` tools. Every one calls the same `blackbird_vcs` function the
    /// CLI calls, on the server's project root, so CLI `--json` and MCP
    /// results are the same value. Argument presence/type is checked here;
    /// path and revision validation lives in `blackbird-vcs` (typed errors).
    fn call_vcs_tool(&self, name: &str, args: &Value) -> Result<Value, String> {
        use blackbird_vcs as vcs;
        let root = self.project_root.as_path();
        let map_err = |e: vcs::VcsError| e.to_string();
        let out = match name {
            "vcs.init" => serde_json::to_value(vcs::init(root).map_err(map_err)?),
            "vcs.commit" => {
                let message = req_str(args, "message")?.to_string();
                let opts = vcs::CommitOptions {
                    author: str_arg(args, "author")?.map(str::to_string),
                    message,
                    allow_empty: bool_arg(args, "allow_empty", false)?,
                    timestamp: str_arg(args, "timestamp")?.map(str::to_string),
                };
                serde_json::to_value(vcs::commit(root, &opts).map_err(map_err)?)
            }
            "vcs.log" => {
                let limit = match args.get("limit") {
                    None | Some(Value::Null) => None,
                    Some(_) => Some(
                        usize::try_from(count_arg(args, "limit", 0)?)
                            .map_err(|_| "'limit' is too large".to_string())?,
                    ),
                };
                serde_json::to_value(vcs::log(root, limit).map_err(map_err)?)
            }
            "vcs.branch" => {
                if let Some(delete) = str_arg(args, "delete")? {
                    if delete.is_empty() {
                        return Err("'delete' must name a branch".to_string());
                    }
                    let kind = delete.to_string();
                    if args.get("name").is_some_and(|v| !v.is_null()) {
                        return Err(
                            "'name' and 'delete' cannot be combined; pass 'name' to create or \
                             'delete' to remove a branch"
                                .to_string(),
                        );
                    }
                    serde_json::to_value(
                        vcs::branch_delete(root, &kind, bool_arg(args, "force", false)?)
                            .map_err(map_err)?,
                    )
                } else if let Some(branch) = str_arg(args, "name")? {
                    let start = str_arg(args, "start")?;
                    serde_json::to_value(
                        vcs::branch_create(root, branch, start).map_err(map_err)?,
                    )
                } else {
                    serde_json::to_value(vcs::branch_list(root).map_err(map_err)?)
                }
            }
            "vcs.checkout" => {
                let target = req_str(args, "target")?;
                let force = bool_arg(args, "force", false)?;
                serde_json::to_value(vcs::checkout(root, target, force).map_err(map_err)?)
            }
            "vcs.restore" => {
                let commit = req_str(args, "commit")?;
                let paths = match args.get("paths") {
                    Some(Value::Array(items)) => {
                        let mut out = Vec::with_capacity(items.len());
                        for (i, item) in items.iter().enumerate() {
                            match item.as_str() {
                                Some(p) => out.push(p.to_string()),
                                None => {
                                    return Err(format!(
                                        "'paths[{i}]' must be a string, got {}",
                                        value_kind(item)
                                    ))
                                }
                            }
                        }
                        out
                    }
                    Some(v) => {
                        return Err(format!(
                            "'paths' must be an array of project-relative paths, got {}",
                            value_kind(v)
                        ))
                    }
                    None => {
                        return Err(
                            "missing 'paths' (an array of project-relative paths, for example \
                             [\"cases/a/scene.json\"])"
                                .to_string(),
                        )
                    }
                };
                serde_json::to_value(vcs::restore(root, commit, &paths).map_err(map_err)?)
            }
            "vcs.diff" => {
                let a = str_arg(args, "a")?;
                let b = str_arg(args, "b")?;
                if a.is_none() && b.is_some() {
                    return Err(
                        "'b' was given without 'a': pass a revision to compare against the \
                         working tree (a), or both a and b"
                            .to_string(),
                    );
                }
                serde_json::to_value(vcs::diff(root, a, b).map_err(map_err)?)
            }
            "vcs.status" => serde_json::to_value(vcs::status(root).map_err(map_err)?),
            "vcs.merge" => {
                let branch = req_str(args, "branch")?;
                let strategy = str_arg(args, "strategy")?.map(str::to_string);
                let opts = vcs::MergeOptions {
                    message: str_arg(args, "message")?.map(str::to_string),
                    author: str_arg(args, "author")?.map(str::to_string),
                    timestamp: None,
                    strategy,
                };
                serde_json::to_value(vcs::merge(root, branch, &opts).map_err(map_err)?)
            }
            "vcs.fsck" => {
                let report = vcs::fsck(root).map_err(map_err)?;
                if !report.ok {
                    return Err(format!(
                        "vcs fsck found {} problem(s): {}",
                        report.problems.len(),
                        report
                            .problems
                            .iter()
                            .map(|p| format!("{}: {}", p.kind, p.message))
                            .collect::<Vec<_>>()
                            .join("; ")
                    ));
                }
                serde_json::to_value(report)
            }
            other => return Err(format!("unknown vcs tool '{other}'")),
        }
        .map_err(|e: serde_json::Error| e.to_string())?;
        text_content(&out)
    }

    /// Remote compute tools (`blackbird-remote`): the same client library as
    /// `blackbird remote ...`.
    ///
    /// The bearer token is resolved from the environment variable named by
    /// `token_env` (default `BLACKBIRD_TOKEN`); a literal token argument is
    /// not accepted, so it never lands in a tool-call log. Scene and out_dir
    /// are project-relative and path-scoped like every other tool.
    fn call_remote_tool(&self, name: &str, args: &Value) -> Result<Value, String> {
        use blackbird_remote as remote;
        let root = self.project_root.as_path();
        let map_err = |e: remote::RemoteError| e.to_string();
        let worker_url = |args: &Value| -> Result<String, String> {
            let raw = req_str(args, "url")?;
            if raw.is_empty() {
                return Err("'url' must not be empty".to_string());
            }
            Ok(if raw.starts_with("http://") || raw.starts_with("https://") {
                raw.to_string()
            } else {
                format!("http://{raw}")
            })
        };
        let client = |args: &Value| -> Result<remote::WorkerClient, String> {
            let url = worker_url(args)?;
            let env_name = str_arg(args, "token_env")?.unwrap_or(remote::DEFAULT_TOKEN_ENV);
            if env_name.is_empty() {
                return Err("'token_env' must name an environment variable".to_string());
            }
            remote::WorkerClient::from_env(url, env_name).map_err(map_err)
        };
        let out_dir_arg = |args: &Value| -> Result<Option<PathBuf>, String> {
            match str_arg(args, "out_dir")? {
                None => Ok(None),
                Some(rel) => Ok(Some(resolve_project_script_path(root, rel)?)),
            }
        };
        let fetch_and_verify =
            |client: &remote::WorkerClient, job_id: &str, out_dir: Option<&PathBuf>| -> Result<Value, String> {
                let (bundle, raw_json) = match client.result(job_id) {
                    Ok(v) => v,
                    Err(remote::RemoteError::JobFailed { message, .. }) => {
                        return Err(format!("remote job {job_id} failed: {message}"))
                    }
                    Err(remote::RemoteError::JobCancelled { message, .. }) => {
                        return Err(format!("remote job {job_id} was cancelled: {message}"))
                    }
                    Err(remote::RemoteError::JobPending { status, .. }) => {
                        return Err(format!(
                            "remote job {job_id} is still {status}; call remote.status or remote.result later"
                        ))
                    }
                    Err(e) => return Err(map_err(e)),
                };
                let quarantine_dir = out_dir
                    .cloned()
                    .unwrap_or_else(|| root.join(".blackbird").join("remote"));
                let quarantine = quarantine_dir.join(format!("{job_id}.result.quarantine.json"));
                match remote::verify_result_bundle(&bundle, &raw_json, &quarantine) {
                    Ok(report) => {
                        if let Some(dir) = out_dir {
                            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                            std::fs::write(dir.join(format!("{job_id}.result.json")), &raw_json)
                                .map_err(|e| e.to_string())?;
                        }
                        Ok(serde_json::json!({
                            "receipt": bundle.receipt,
                            "results": bundle.results,
                            "verification": report,
                        }))
                    }
                    Err(e) => Err(format!(
                        "{e}; the worker's raw result was quarantined at {} and is not presented as valid",
                        quarantine.display()
                    )),
                }
            };
        let wait_terminal = |client: &remote::WorkerClient,
                             job_id: &str,
                             timeout_s: u64|
         -> Result<Value, String> {
            let started = std::time::Instant::now();
            loop {
                let st = client.status(job_id).map_err(map_err)?;
                let state = st
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                match state.as_str() {
                    "done" | "failed" | "cancelled" => return Ok(st),
                    _ => {}
                }
                if started.elapsed().as_secs() >= timeout_s {
                    return Err(format!(
                        "remote job {job_id} is still {state} after {timeout_s} s; call remote.cancel to request cancellation"
                    ));
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        };
        let timeout_arg = |args: &Value, default: u64| -> Result<u64, String> {
            match args.get("timeout_s") {
                None | Some(Value::Null) => Ok(default),
                Some(_) => count_arg(args, "timeout_s", default),
            }
        };
        let out = match name {
            "remote.health" => {
                let url = worker_url(args)?;
                let anon = remote::WorkerClient::new(url, "");
                serde_json::to_value(anon.health().map_err(map_err)?)
            }
            "remote.submit" => {
                let client = client(args)?;
                let scene_arg = req_str(args, "scene")?;
                let scene_path = resolve_project_script_path(root, scene_arg)?;
                let raw = std::fs::read_to_string(&scene_path)
                    .map_err(|e| format!("reading scene '{scene_arg}': {e}"))?;
                let scene = CaseScene::from_json_str(&raw).map_err(|e| e.to_string())?;
                let base_dir = scene_path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."));
                // Same preflight the local run path runs: a sealed blocker
                // stops here with its code and message, and nothing is sent.
                let report = blackbird_solvers::preflight_scene(&scene, &base_dir);
                if let Some(blocker) = report.blockers.first() {
                    return Err(format!(
                        "preflight blocker {}: {}",
                        blocker.code, blocker.message
                    ));
                }
                let bundle = remote::CaseBundle::from_scene_json(&raw, &base_dir).map_err(map_err)?;
                let job_id = client.submit(&bundle).map_err(map_err)?;
                if !bool_arg(args, "wait", false)? {
                    Ok(serde_json::json!({
                        "job_id": job_id,
                        "status": "queued",
                        "url": client.base_url,
                    }))
                } else {
                    let timeout_s = timeout_arg(args, 3600)?;
                    let st = wait_terminal(&client, &job_id, timeout_s)?;
                    match st.get("status").and_then(Value::as_str) {
                        Some("done") => {
                            let out_dir = out_dir_arg(args)?;
                            let mut value =
                                fetch_and_verify(&client, &job_id, out_dir.as_ref())?;
                            value["job_id"] = serde_json::json!(job_id);
                            Ok(value)
                        }
                        Some("cancelled") => {
                            return Err(format!(
                                "remote job {job_id} was cancelled: {}",
                                st.get("error")
                                    .and_then(Value::as_str)
                                    .unwrap_or("no detail")
                            ))
                        }
                        _ => {
                            return Err(format!(
                                "remote job {job_id} failed: {}",
                                st.get("error")
                                    .and_then(Value::as_str)
                                    .unwrap_or("no detail")
                            ))
                        }
                    }
                }
            }
            "remote.status" => {
                let client = client(args)?;
                let value = match str_arg(args, "job_id")? {
                    Some(job_id) if !job_id.is_empty() => client.status(job_id).map_err(map_err)?,
                    _ => client.jobs().map_err(map_err)?,
                };
                Ok(value)
            }
            "remote.cancel" => {
                let client = client(args)?;
                let job_id = req_str(args, "job_id")?;
                let started = std::time::Instant::now();
                let resp = client.cancel(job_id).map_err(map_err)?;
                let timeout_s = timeout_arg(args, 60)?;
                let st = wait_terminal(&client, job_id, timeout_s)?;
                Ok(serde_json::json!({
                    "job_id": job_id,
                    "cancel_response": resp,
                    "status": st.get("status").cloned().unwrap_or(Value::Null),
                    "error": st.get("error").cloned().unwrap_or(Value::Null),
                    "cancel_latency_ms": st.get("cancel_latency_ms").cloned().unwrap_or(Value::Null),
                    "observed_latency_ms": started.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "remote.result" => {
                let client = client(args)?;
                let job_id = req_str(args, "job_id")?;
                let out_dir = out_dir_arg(args)?;
                Ok(fetch_and_verify(&client, job_id, out_dir.as_ref())?)
            }
            other => return Err(format!("unknown remote tool '{other}'")),
        }
        .map_err(|e: serde_json::Error| e.to_string())?;
        text_content(&out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An agent that omits `msh_path` gets a channel answer. The sibling LBM
    /// tool labelled its demo cube; this one returned numbers with nothing saying
    /// the geometry was not the caller's. `input_source` must therefore be in the
    /// payload, and it must name the file when one was given.
    #[test]
    fn cfd_rans_labels_which_geometry_it_solved() {
        let dir = std::env::temp_dir().join(format!(
            "bb-mcp-rans-src-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let req = r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"cfd.rans_unstructured","arguments":{"re":1000.0,"iters":3}}}"#;
        let resp = srv.handle_jsonrpc_line(req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        let src = out["input_source"].as_str().unwrap_or("");
        assert!(
            src.contains("built-in") && src.contains("no msh_path"),
            "a demo mesh must say so in the payload, got {src:?}"
        );
        // The numbers are still the real solve's numbers, not a stub.
        assert!(out["cell_count"].as_u64().unwrap_or(0) > 0);

        // With a real mesh file the label names it.
        let msh =
            blackbird_solvers::unstructured_rans::UnstructuredFluidMesh::generate_channel_msh2(
                8, 4, 2.0, 0.5,
            );
        std::fs::write(dir.join("chan.msh"), msh).unwrap();
        let req = r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"cfd.rans_unstructured","arguments":{"msh_path":"chan.msh","re":1000.0,"iters":3}}}"#;
        let resp = srv.handle_jsonrpc_line(req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            out["input_source"].as_str().unwrap_or(""),
            "mesh:chan.msh",
            "a solved file must be named"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn mcp_server_submits_and_polls_run_to_completion() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let init = srv
            .handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#)
            .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "blackbird-mcp");

        let sub = srv.handle_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"run.submit","arguments":{"scene":{"schema_version":"0.1.0","case_name":"mcp_naca","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}}}}}"#
        ).unwrap();
        let sub_text = sub["result"]["content"][0]["text"].as_str().unwrap();
        let sub_json: Value = serde_json::from_str(sub_text).unwrap();
        let task_id = sub_json["task_id"].as_str().unwrap();

        let mut completed = false;
        for _ in 0..50 {
            let st_req = json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"run.status","arguments":{"task_id":task_id}}}).to_string();
            let st = srv.handle_jsonrpc_line(&st_req).unwrap();
            let st_json: Value =
                serde_json::from_str(st["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
            if st_json["status"] == "completed" {
                completed = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(completed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `script.run` used to hand out a task id no tool could ever answer
    /// for: the outcome went into `script_tasks`, while `run.status` and
    /// `run.results` only read the daemon queue, so the id was always "not
    /// found" - and two runs of the same script shared one hash-derived id,
    /// so the second outcome overwrote the first. A script task is now
    /// pollable to completion through the same two tools, repeat runs get
    /// distinct ids, and a failed daemon run reports its error instead of
    /// `{"receipt": null, "results": null}` with the reason nowhere.
    #[test]
    fn script_run_task_is_pollable_and_failed_run_reports_its_error() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_script_poll");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };
        let poll_text = |resp: &Value| {
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            serde_json::from_str::<Value>(text).unwrap()
        };

        // An id this server never issued still errors, rather than
        // reporting "running" for a stranger.
        let resp = call(
            1,
            "run.status",
            json!({"task_id": "task-script-deadbeef-0"}),
        );
        assert!(resp.get("error").is_some(), "unknown id must fail: {resp}");

        let script_args =
            json!({"kind": "text", "source": "pub fn main() { log::info(\"probe\"); 42 }"});
        let resp = call(2, "script.run", script_args.clone());
        assert!(resp.get("error").is_none(), "script.run failed: {resp}");
        let task_id = poll_text(&resp)["task_id"].as_str().unwrap().to_string();

        // A repeat run of the same script gets a different id: the hash
        // alone used to identify both runs.
        let resp2 = call(3, "script.run", script_args);
        let task_id2 = poll_text(&resp2)["task_id"].as_str().unwrap().to_string();
        assert_ne!(task_id, task_id2, "repeat runs must not share an id");

        let mut completed = false;
        for _ in 0..100 {
            let st = call(4, "run.status", json!({"task_id": task_id}));
            assert!(st.get("error").is_none(), "script status failed: {st}");
            let st_json = poll_text(&st);
            if st_json["status"] == "completed" {
                completed = true;
                break;
            }
            assert_eq!(st_json["status"], "running", "status: {st_json}");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(completed, "script task never completed");
        let res = call(5, "run.results", json!({"task_id": task_id}));
        let res_json = poll_text(&res);
        assert_eq!(res_json["status"], "completed", "results: {res_json}");
        assert_eq!(
            res_json["script_outcome"]["return_value"],
            json!(42),
            "results: {res_json}"
        );

        // A daemon run that fails at preflight: status says failed, and
        // results carries the reason instead of bare nulls.
        let bad_scene = json!({"schema_version":"0.1.0","case_name":"nofoil",
            "operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}});
        let resp = call(6, "run.submit", json!({"scene": bad_scene}));
        let job_id = poll_text(&resp)["task_id"].as_str().unwrap().to_string();
        let mut failed = false;
        for _ in 0..100 {
            let st = call(7, "run.status", json!({"task_id": job_id}));
            let st_json = poll_text(&st);
            if st_json["status"] == "failed" {
                failed = true;
                assert!(
                    st_json["error"]
                        .as_str()
                        .unwrap_or("")
                        .contains("missing_airfoil"),
                    "status must name the failure: {st_json}"
                );
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(failed, "bad scene never failed");
        let res = call(8, "run.results", json!({"task_id": job_id}));
        let res_json = poll_text(&res);
        assert_eq!(res_json["status"], "failed", "results: {res_json}");
        assert!(res_json["receipt"].is_null() && res_json["results"].is_null());
        assert!(
            res_json["error"]
                .as_str()
                .unwrap_or("")
                .contains("missing_airfoil"),
            "results must carry the failure reason: {res_json}"
        );

        // Script tasks cannot be cancelled; the answer says so instead of
        // "not found" for an id this server handed out.
        let resp = call(9, "run.cancel", json!({"task_id": task_id}));
        let cancel_json = poll_text(&resp);
        assert_eq!(cancel_json["cancelled"], false, "cancel: {cancel_json}");
        assert!(
            cancel_json["reason"]
                .as_str()
                .unwrap_or("")
                .contains("cannot be cancelled"),
            "cancel: {cancel_json}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tools_list_includes_aircraft_tools() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_tools");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let list = srv
            .handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
            .unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert!(names.contains(&"aircraft.build"), "tools: {names:?}");
        assert!(names.contains(&"aircraft.list"), "tools: {names:?}");
        assert!(names.contains(&"selection.list"), "tools: {names:?}");
        assert!(names.contains(&"vlm.avl"), "tools: {names:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A temporary project root under the workspace `target/tmp`, not the OS
    /// temp directory: the build tree is on `F:` and the system temp is on
    /// `C:`, and these tests write extension directories the host boots.
    fn ext_root(name: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join("tmp")
            .join(format!("bb-mcp-ext-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("extensions")).unwrap();
        dir
    }

    fn mcp_write(path: &Path, body: &str) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, body).unwrap();
    }

    #[test]
    fn tools_list_includes_extension_tools() {
        let dir = ext_root("list");
        let srv = McpServer::new(dir.clone()).unwrap();
        let resp = srv
            .handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
            .unwrap();
        let tools = resp["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        for tool in [
            "ext.list",
            "ext.inspect",
            "ext.scaffold",
            "ext.build",
            "ext.validate",
            "ext.load",
            "ext.unload",
            "ext.reload",
            "ext.test",
        ] {
            assert!(names.contains(&tool), "{tool} missing from {names:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Gate (`Mods.md` §5, MCP): a loaded `mcp_tool` capability is advertised
    /// as `ext.<mod_id>.<tool>`, callable, argument-checked against its own
    /// `params_schema`, and gone from `tools/list` after `ext.unload`.
    ///
    /// This is the dynamic half of `tools/list`: the static table never
    /// mentions `ext.user.mcptest.echo`, and the extension is loaded by the
    /// server's standard boot.
    #[test]
    fn a_loaded_mcp_tool_appears_is_callable_and_disappears_on_unload() {
        let dir = ext_root("mcp_tool");
        let ext_dir = dir.join("extensions").join("user.mcptest");
        mcp_write(
            &ext_dir.join("extension.json"),
            r#"{
  "schema_version": "0.1.0",
  "abi_version": 1,
  "id": "user.mcptest",
  "name": "MCP Test Extension",
  "version": "0.1.0",
  "description": "Declares one mcp_tool capability for the MCP gate",
  "backend": "rune",
  "entry": "mod.rn",
  "capabilities": [
    {
      "kind": "mcp_tool",
      "id": "user.mcptest.echo",
      "mode": "add",
      "description": "Echo the caller's arguments back",
      "params_schema": {
        "type": "object",
        "required": ["value"],
        "properties": { "value": { "type": "number" } },
        "additionalProperties": false
      }
    }
  ],
  "license": "MIT OR Apache-2.0"
}"#,
        );
        mcp_write(
            &ext_dir.join("mod.rn"),
            "pub fn main() {\n    #{ \"ok\": true, \"echo\": BB_EXT_ARGS }\n}\n",
        );
        // The server boots the standard profile, so the extension is loaded
        // before the first request.
        let srv = McpServer::new(dir.clone()).unwrap();
        let list = srv
            .handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
            .unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        let tool = tools
            .iter()
            .find(|t| t["name"] == "ext.user.mcptest.echo")
            .expect("the loaded mcp_tool is advertised");
        assert_eq!(tool["inputSchema"]["required"][0], "value");

        // A call with the declared shape reaches the module.
        let call = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{
            "name":"ext.user.mcptest.echo","arguments":{"value": 1.5}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&call).unwrap();
        assert!(resp.get("error").is_none(), "response: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        assert_eq!(out["answer"]["ok"], true);
        assert!(out["answer"]["echo"].as_str().unwrap().contains("1.5"));

        // The params_schema is enforced: a wrong type and a missing required
        // key are refused before the module runs.
        let wrong_type = json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{
            "name":"ext.user.mcptest.echo","arguments":{"value": "one"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&wrong_type).unwrap();
        let msg = resp["error"]["message"].as_str().unwrap();
        assert!(msg.contains("must be of type number"), "{msg}");
        let missing = json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{
            "name":"ext.user.mcptest.echo","arguments":{}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&missing).unwrap();
        let msg = resp["error"]["message"].as_str().unwrap();
        assert!(msg.contains("missing required argument 'value'"), "{msg}");

        // Unload, and the tool disappears from the next tools/list and refuses
        // a call by name.
        let unload = json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{
            "name":"ext.unload","arguments":{"id":"user.mcptest"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&unload).unwrap();
        assert!(resp.get("error").is_none(), "unload: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        assert_eq!(out["loaded_count"], 0);
        let list = srv
            .handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":6,"method":"tools/list"}"#)
            .unwrap();
        let names: Vec<&str> = list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert!(!names.contains(&"ext.user.mcptest.echo"), "tools: {names:?}");
        let call = json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{
            "name":"ext.user.mcptest.echo","arguments":{"value": 1.0}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&call).unwrap();
        assert!(resp.get("error").is_some(), "{resp}");
        let _ = std::fs::remove_dir_all(&dir);
    }


    /// A broken mod on disk cannot stop the server from starting.
    ///
    /// An agent's whole interface is this server, so a manifest that fails to
    /// parse has to be a recorded refusal rather than a boot failure: the tools
    /// that would let the caller fix it (`ext.list`, `ext.validate`) live behind
    /// that same boot. Both failure shapes are covered — a manifest that does
    /// not parse and one that parses but names a sealed target.
    #[test]
    fn a_broken_mod_is_reported_and_never_stops_the_server_booting() {
        let dir = ext_root("broken-boot");
        mcp_write(
            &dir.join("extensions/user.mcp.broken/extension.json"),
            "{ this is not json",
        );
        mcp_write(
            &dir.join("extensions/user.mcp.sealed/extension.json"),
            r#"{
  "schema_version": "0.1.0", "abi_version": 1,
  "id": "user.mcp.sealed", "name": "user.mcp.sealed", "version": "0.1.0",
  "backend": "rune", "entry": "mod.rn",
  "capabilities": [
    {"kind": "preflight", "id": "user.mcp.sealed.lax", "mode": "override",
     "target": "preflight:bad_reynolds"}
  ],
  "license": "MIT OR Apache-2.0"
}"#,
        );
        mcp_write(
            &dir.join("extensions/user.mcp.sealed/mod.rn"),
            "pub fn main() { #{ \"ok\": true } }\n",
        );

        let srv = McpServer::new(dir.clone()).expect("a bad mod must not stop the boot");
        let resp = srv
            .handle_jsonrpc_line(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"ext.list","arguments":{}}}"#,
            )
            .unwrap();
        assert!(resp.get("error").is_none(), "ext.list: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        let rejected = out["rejected_manifests"]
            .as_array()
            .expect("a refused manifest is listed, not swallowed");
        assert!(
            rejected
                .iter()
                .any(|r| r["id"].as_str().unwrap_or_default().contains("user.mcp.broken")),
            "{out}"
        );
        let ids: Vec<&str> = out["extensions"]
            .as_array()
            .expect("extensions")
            .iter()
            .filter_map(|e| e["id"].as_str())
            .collect();
        assert!(
            !ids.contains(&"user.mcp.sealed"),
            "a sealed-target override must be refused at discovery, not listed as loadable: {ids:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `ext.scaffold` writes a working extension; a fresh server discovers and
    /// loads it; `ext.validate` checks its pins; `ext.test` invokes its first
    /// capability without a scene.
    #[test]
    fn ext_scaffold_validate_and_test_round_trip_through_mcp() {
        let dir = ext_root("scaffold");
        let srv = McpServer::new(dir.clone()).unwrap();
        let scaffold = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{
            "name":"ext.scaffold","arguments":{
                "id":"user.mcp.scaffold","backend":"declarative","kind":"solver",
                "mode":"add","description":"MCP scaffold gate"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&scaffold).unwrap();
        assert!(resp.get("error").is_none(), "scaffold: {resp}");
        assert!(dir
            .join("extensions")
            .join("user.mcp.scaffold")
            .join("extension.json")
            .is_file());

        // Validation never loads: the directory is valid on its own terms.
        // The server booted before the scaffold, so it names the directory
        // rather than an id discovery has not seen in this process.
        let validate = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{
            "name":"ext.validate",
            "arguments":{"id":"extensions/user.mcp.scaffold"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&validate).unwrap();
        assert!(resp.get("error").is_none(), "validate: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        assert_eq!(out["valid"], true, "{out}");
        assert_eq!(out["checked"], 1);

        // A new server sees the scaffolded extension and loads it at boot.
        let srv2 = McpServer::new(dir.clone()).unwrap();
        let list = srv2
            .handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#)
            .unwrap();
        let names: Vec<&str> = list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert!(names.contains(&"ext.list"), "{names:?}");

        let ext_list = json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{
            "name":"ext.list","arguments":{}}}).to_string();
        let resp = srv2.handle_jsonrpc_line(&ext_list).unwrap();
        assert!(resp.get("error").is_none(), "ext.list: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        assert!(out["discovered_count"].as_u64().unwrap() >= 1, "{out}");
        let listed = out["extensions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["id"] == "user.mcp.scaffold")
            .expect("the scaffolded extension is discovered");
        assert_eq!(listed["state"], "loaded");

        // `ext.test` invokes the first declared capability (the scaffold's
        // declarative `pack.json`) with the caller's arguments.
        let test = json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{
            "name":"ext.test","arguments":{"id":"user.mcp.scaffold","args":{"alpha": 4.0}}}})
        .to_string();
        let resp = srv2.handle_jsonrpc_line(&test).unwrap();
        assert!(resp.get("error").is_none(), "ext.test: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        assert_eq!(out["address"], "solver:user.mcp.scaffold.main");
        assert_eq!(out["answer"]["args"]["alpha"], 4.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A `run.submit` reaches the extension host, not the bare solver.
    ///
    /// The queue cannot depend on the host, so the adapter installs a
    /// `SceneExecutor` at boot. That closure is the whole seam: if it were
    /// dropped — the field was once declared and never consulted — an MCP
    /// `run.submit` inside a modded server would solve the unmodded scene and
    /// report it as the case the caller asked for. The recorded coefficient is
    /// a number the solver never produces on this wing, so the assertion cannot
    /// pass by coincidence.
    #[test]
    fn a_submitted_scene_runs_through_the_extension_host() {
        let dir = ext_root("submit-override");
        let ext = dir.join("extensions").join("user.mcp.override");
        mcp_write(
            &ext.join("extension.json"),
            r#"{
  "schema_version": "0.1.0",
  "abi_version": 1,
  "id": "user.mcp.override",
  "name": "user.mcp.override",
  "version": "0.1.0",
  "description": "MCP submit-override gate fixture",
  "backend": "declarative",
  "entry": "pack.json",
  "capabilities": [
    {"kind": "solver", "id": "user.mcp.override.main", "mode": "override",
     "target": "solver:builtin.vlm", "priority": 0,
     "description": "recorded answer, not a solve"}
  ],
  "license": "MIT OR Apache-2.0"
}"#,
        );
        mcp_write(
            &ext.join("pack.json"),
            r#"{"capabilities": {"user.mcp.override.main": {"cl": 0.777, "cd": 0.0999, "cm": -0.01, "attached_flow": true, "note": "recorded answer from a declarative pack: not a solved case"}}}"#,
        );

        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };
        let payload = |resp: &Value| -> Value {
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            serde_json::from_str(text).unwrap()
        };

        let sub = call(
            1,
            "run.submit",
            json!({"scene": {
                "schema_version": "0.1.0",
                "case_name": "mcp_submit_override",
                "operating_point": {"angle_of_attack_deg": 5.0, "reynolds_number": 1000000.0},
                "solver": {"kind": "vlm", "wing": {
                    "span_m": 6.0, "root_chord_m": 1.0, "tip_chord_m": 1.0,
                    "n_span": 24, "n_chord": 4}}
            }}),
        );
        assert!(sub.get("error").is_none(), "run.submit: {sub}");
        let task_id = payload(&sub)["task_id"].as_str().unwrap().to_string();

        let mut status = String::new();
        for _ in 0..200 {
            let st = payload(&call(2, "run.status", json!({"task_id": task_id})));
            status = st["status"].as_str().unwrap_or_default().to_string();
            if matches!(status.as_str(), "completed" | "failed" | "cancelled") {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(status, "completed", "a submitted override must solve");

        let out = payload(&call(3, "run.results", json!({"task_id": task_id})));
        assert!(
            out["error"].is_null(),
            "a completed run carries no error: {out}"
        );
        let receipt = &out["receipt"];
        assert_eq!(
            receipt["headline_coefficients"]["cl"], 0.777,
            "the override's coefficient must be the receipt's headline: {receipt}"
        );
        let applied = receipt["extensions_applied"]
            .as_array()
            .expect("a modded receipt names what answered it");
        assert_eq!(applied.len(), 1, "{receipt}");
        assert_eq!(applied[0]["id"], "user.mcp.override");
        assert!(
            out["results"].get("extension_solver").is_some(),
            "the mod's numbers stay namespaced: {}",
            out["results"]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A structures scene carries its FEA payload as opaque JSON in
    /// `solver.scene`; `run.submit` must reach `blackbird-structures` through
    /// the one run path (not report it as unknown), and must refuse a bad
    /// structural scene with the structural preflight's own code.
    #[test]
    fn run_submit_solves_a_structures_scene_and_refuses_bad_payloads() {
        let dir = ext_root("structures");
        // The materials library is resolved beside the project root.
        std::fs::create_dir_all(dir.join("materials")).unwrap();
        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        for entry in std::fs::read_dir(repo.join("materials")).unwrap() {
            let entry = entry.unwrap();
            if entry.path().extension().and_then(|e| e.to_str()) == Some("json") {
                std::fs::copy(entry.path(), dir.join("materials").join(entry.file_name()))
                    .unwrap();
            }
        }
        let inner_raw = std::fs::read_to_string(
            repo.join("cases")
                .join("structures_cantilever")
                .join("scene.json"),
        )
        .unwrap();
        let inner: Value = serde_json::from_str(&inner_raw).unwrap();

        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };
        let payload = |resp: &Value| -> Value {
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            serde_json::from_str(text).unwrap()
        };
        let submit_and_wait = |scene: Value| -> Value {
            let sub = call(1, "run.submit", json!({"scene": scene}));
            assert!(sub.get("error").is_none(), "run.submit: {sub}");
            let task_id = payload(&sub)["task_id"].as_str().unwrap().to_string();
            let mut status = String::new();
            for _ in 0..400 {
                let st = payload(&call(2, "run.status", json!({"task_id": task_id})));
                status = st["status"].as_str().unwrap_or_default().to_string();
                if matches!(status.as_str(), "completed" | "failed" | "cancelled") {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            let out = payload(&call(3, "run.results", json!({"task_id": task_id})));
            assert_eq!(status, "completed", "structures submit: {out}");
            out
        };

        let out = submit_and_wait(json!({
            "schema_version": "0.1.0",
            "case_name": "mcp_structures_parity",
            "operating_point": {"angle_of_attack_deg": 0.0, "reynolds_number": 1.0},
            "solver": {"kind": "structures", "scene": inner},
        }));
        assert_eq!(out["receipt"]["solver"], "structures", "{out}");
        let headline = &out["receipt"]["headline_coefficients"];
        assert_eq!(headline["cl"], 0.0, "{out}");
        assert_eq!(headline["cd"], 0.0, "{out}");
        assert_eq!(headline["cm"], 0.0, "{out}");
        assert_eq!(headline["attached_flow"], false, "{out}");
        let disp = out["results"]["structures"]["max_displacement_m"]
            .as_f64()
            .unwrap();
        assert!((disp - 0.0004).abs() < 0.00004, "tip displacement {disp}");
        assert!(out["results"]["structures_headline_note"]
            .as_str()
            .unwrap()
            .contains("no aero coefficients"));

        // A parsed scene with an unknown material is refused at preflight with
        // the structural code: the job fails naming the blocker instead of
        // completing with zero output.
        let mut bad_inner = inner.clone();
        bad_inner["material"] = json!("Unobtainium 9000");
        let bad = json!({
            "schema_version": "0.1.0",
            "case_name": "mcp_structures_missing_material",
            "operating_point": {"angle_of_attack_deg": 0.0, "reynolds_number": 1.0},
            "solver": {"kind": "structures", "scene": bad_inner},
        });
        let sub = call(10, "run.submit", json!({"scene": bad}));
        assert!(sub.get("error").is_none(), "run.submit: {sub}");
        let task_id = payload(&sub)["task_id"].as_str().unwrap().to_string();
        let mut status = String::new();
        let mut error = String::new();
        for _ in 0..200 {
            let st = payload(&call(11, "run.status", json!({"task_id": task_id})));
            status = st["status"].as_str().unwrap_or_default().to_string();
            if matches!(status.as_str(), "completed" | "failed" | "cancelled") {
                error = st["error"].as_str().unwrap_or_default().to_string();
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        if status == "completed" {
            let out = payload(&call(12, "run.results", json!({"task_id": task_id})));
            panic!("a structures scene with an unknown material must not complete: {out}");
        }
        assert!(
            error.contains("missing_material"),
            "the failed job must name the structural blocker: status={status} error={error}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn selection_list_dispatches_on_fixture_scene() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_selection");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene_json = r#"{"schema_version":"0.1.0","case_name":"f12_fixture","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"trainer","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]},"mesh":{"size_field":{"kind":"uniform","h_max":0.5},"physical_groups":[{"name":"solid","dimension":3}]},"named_selections":[{"name":"solid_sel","target":{"kind":"physical_group","group":"solid"}},{"name":"ghost_sel","target":{"kind":"aircraft_component","component":"ghost_wing"}}],"material_assignments":[{"selection":"solid_sel","material":"Ti-6Al-4V"}]}"#;
        std::fs::write(dir.join("scene.json"), scene_json).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let req = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"selection.list","arguments":{"scene":"scene.json"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&req).unwrap();
        assert!(resp.get("error").is_none(), "response: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        assert_eq!(out["selections"][0]["name"], "solid_sel");
        assert_eq!(out["selections"][0]["resolved"], true);
        assert_eq!(out["selections"][0]["material"], "Ti-6Al-4V");
        assert_eq!(out["selections"][1]["name"], "ghost_sel");
        assert_eq!(out["selections"][1]["resolved"], false);
        assert!(out["selections"][1]["reason"]
            .as_str()
            .unwrap()
            .contains("ghost_wing"));
        assert_eq!(out["material_assignments"].as_array().unwrap().len(), 1);

        // Absolute paths and `..` escapes are rejected, like the other tools.
        let bad = json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"selection.list","arguments":{"scene":"../outside.json"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&bad).unwrap();
        assert!(resp.get("error").is_some(), "escape must fail: {resp}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn aircraft_list_dispatches_on_trainer_file() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_aircraft");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Copy the committed trainer assembly into the project dir.
        let trainer = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("cases")
            .join("aircraft_trainer")
            .join("aircraft.json");
        std::fs::copy(&trainer, dir.join("aircraft.json")).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let req = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"aircraft.list","arguments":{"assembly_path":"aircraft.json"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&req).unwrap();
        assert!(resp.get("error").is_none(), "response: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let list: Value = serde_json::from_str(text).unwrap();
        let names: Vec<&str> = list
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c["name"].as_str())
            .collect();
        assert_eq!(
            names,
            vec![
                "main_wing",
                "fuselage",
                "nacelle_left",
                "nacelle_right",
                "engine_left",
                "engine_right"
            ],
            "components: {names:?}"
        );

        // Absolute paths and `..` escapes are rejected, like script paths.
        let bad = json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"aircraft.list","arguments":{"assembly_path":"../outside.json"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&bad).unwrap();
        assert!(resp.get("error").is_some(), "escape must fail: {resp}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vlm_avl_dispatches_on_reference_file() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_vlm_avl");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Copy the committed AVL reference wing into the project dir.
        let rect = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("cases")
            .join("avl_rect_wing")
            .join("rect_wing.avl");
        std::fs::copy(&rect, dir.join("rect_wing.avl")).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let req = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"vlm.avl","arguments":{"avl_path":"rect_wing.avl","alpha_deg":5.0,"mach":0.0}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&req).unwrap();
        assert!(resp.get("error").is_none(), "response: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        assert_eq!(out["solved_surface"], "RectWing");
        assert!(out["vlm"]["cl"].as_f64().unwrap() > 0.0, "out: {out}");
        assert!(out["warnings"].as_array().unwrap().len() == 1, "out: {out}");

        // Absolute paths and `..` escapes are rejected, like script paths.
        let bad = json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"vlm.avl","arguments":{"avl_path":"../outside.avl"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&bad).unwrap();
        assert!(resp.get("error").is_some(), "escape must fail: {resp}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tools_that_use_demo_inputs_say_so() {
        let dir = std::env::temp_dir().join("blackbird_mcp_demo_labels");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };

        // External LBM without a mesh: the payload names the demo cube and the S4 gate status.
        let resp = call(1, "cfd.lbm_external", json!({"res":12,"steps":4}));
        assert!(resp.get("error").is_none(), "lbm_external failed: {resp}");
        let out: Value =
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(out["input_source"], "built-in demo cube");
        assert!(out["s4_gate_note"].as_str().unwrap().contains("NOT met"));
        // S7: 4 steps is a start-up transient, and the payload must say
        // so beside cd rather than leaving it a bare number.
        assert_eq!(out["cd_status"], "unconverged", "out: {out}");
        assert_eq!(out["cd_convergence"]["status"], "unconverged");
        assert!(out["cd_convergence"]["remedy"]
            .as_str()
            .unwrap()
            .contains("more steps"));
        assert!(
            out["cd"].as_f64().is_some(),
            "cd stays present, flagged: {out}"
        );
        // cd is a coefficient for the voxelised body: the reference area must be
        // the body's frontal area, a fraction of the box cross-section.
        let area = out["reference_area_cells"].as_f64().unwrap();
        let grid = out["grid"].as_array().unwrap();
        let box_area = grid[1].as_f64().unwrap() * grid[2].as_f64().unwrap();
        assert!(
            area > 0.0 && area < 0.1 * box_area,
            "area {area} vs box {box_area}"
        );

        // The old rectangular counts are refused rather than silently ignored.
        let resp = call(9, "cfd.lbm_external", json!({"nx":12,"steps":2}));
        assert!(resp.get("error").is_some(), "nx must be refused: {resp}");
        assert!(resp["error"]["message"].as_str().unwrap().contains("res"));

        // A mesh path without units is refused: units are never guessed.
        std::fs::write(dir.join("blob.stl"), b"solid x\nendsolid x\n").unwrap();
        let resp = call(
            2,
            "cfd.lbm_external",
            json!({"mesh_path":"blob.stl","res":8,"steps":2}),
        );
        assert!(
            resp.get("error").is_some(),
            "missing units must fail: {resp}"
        );
        assert!(resp["error"]["message"].as_str().unwrap().contains("units"));

        // Acoustics: demo excitation is labelled; a caller history needs dt_s.
        let resp = call(3, "multiphysics.acoustics", json!({}));
        let out: Value =
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(out["excitation_source"].as_str().unwrap().contains("demo"));

        let resp = call(
            4,
            "multiphysics.acoustics",
            json!({"force_hist_n":[0.0,1.0,0.0,-1.0,0.0,1.0,0.0,-1.0]}),
        );
        assert!(
            resp.get("error").is_some(),
            "history without dt_s must fail: {resp}"
        );

        let resp = call(
            5,
            "multiphysics.acoustics",
            json!({"force_hist_n":[0.0,1.0,0.0,-1.0,0.0,1.0,0.0,-1.0],"dt_s":0.001}),
        );
        assert!(
            resp.get("error").is_none(),
            "history with dt_s failed: {resp}"
        );
        let out: Value =
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(out["excitation_source"]
            .as_str()
            .unwrap()
            .contains("caller-supplied"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A string argument that is present but not a string names the key.
    ///
    /// The two `msh_path` / `mesh_path` tools used to treat a wrong-typed path as
    /// *absent* and solve the built-in demo geometry, so `{"mesh_path": 123}`
    /// answered with coefficients for a cube; and the required-path tools said
    /// `missing '<key>'`, which sends the client back with the same wrong value.
    #[test]
    fn string_args_with_the_wrong_type_are_refused_and_name_the_key() {
        let dir = std::env::temp_dir().join("blackbird_mcp_str_arg_types");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };

        for (id, tool, args, key) in [
            (1, "run.status", json!({"task_id": 7}), "task_id"),
            (2, "run.results", json!({"task_id": true}), "task_id"),
            (3, "run.cancel", json!({"task_id": [1]}), "task_id"),
            (
                4,
                "aircraft.build",
                json!({"assembly_path": 1, "out_dir": "o"}),
                "assembly_path",
            ),
            (
                5,
                "aircraft.build",
                json!({"assembly_path": "a.json", "out_dir": 2}),
                "out_dir",
            ),
            (
                6,
                "aircraft.list",
                json!({"assembly_path": 3}),
                "assembly_path",
            ),
            (7, "selection.list", json!({"scene": 4}), "scene"),
            (8, "vlm.avl", json!({"avl_path": 5}), "avl_path"),
            (
                9,
                "cfd.rans_unstructured",
                json!({"msh_path": 6}),
                "msh_path",
            ),
            (
                10,
                "cfd.lbm_external",
                json!({"mesh_path": 7, "units": "m"}),
                "mesh_path",
            ),
        ] {
            let resp = call(id, tool, args);
            let err = resp["error"]["message"]
                .as_str()
                .unwrap_or_else(|| panic!("{tool} accepted a bad {key}: {resp}"));
            assert!(err.contains(key), "{tool} error must name {key}: {err}");
            assert!(
                err.contains("string"),
                "{tool} error must say it wants a string: {err}"
            );
            // And it must not claim the key was absent.
            assert!(
                !err.contains("missing"),
                "{tool} reported a wrong type as missing: {err}"
            );
        }

        // A wrong-typed `units` next to a real mesh path is refused, not defaulted.
        let resp = call(
            11,
            "cfd.lbm_external",
            json!({"mesh_path": "x.stl", "units": 3}),
        );
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(err.contains("units"), "{err}");
        assert!(err.contains("string"), "{err}");

        // A genuinely absent required argument still says so.
        let resp = call(12, "run.status", json!({}));
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(err.contains("task_id") && err.contains("missing"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `{"alpha_deg": "4"}` used to fall back to the default 4.0 and return a
    /// plausible coefficient. A present key with the wrong type must be an error
    /// naming the key, so a typo cannot masquerade as a solved case.
    #[test]
    fn physics_args_with_the_wrong_type_are_refused() {
        let dir = std::env::temp_dir().join("blackbird_mcp_arg_types");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };

        // A length that is present but not a length is refused, not raised to a
        // minimum: `leg_a.max(0.1)` solved a 0.1 m triangle for a requested
        // 0.05 m one, and `pitch.max(0.01)` spaced a pattern differently from
        // the request.
        for (id, tool, args, key) in [
            (12, "cad.sketch", json!({"leg_a": 0.0}), "leg_a"),
            (13, "cad.sketch", json!({"leg_b": -4.0}), "leg_b"),
            (14, "cad.feature_tree", json!({"pitch_m": 0.0}), "pitch_m"),
            (15, "cad.feature_tree", json!({"pitch_m": -0.25}), "pitch_m"),
            (
                16,
                "cad.feature_tree",
                json!({"pattern_count": 0}),
                "pattern_count",
            ),
        ] {
            let resp = call(id, tool, args);
            let err = resp["error"]["message"]
                .as_str()
                .unwrap_or_else(|| panic!("{tool} accepted a bad {key}: {resp}"));
            assert!(err.contains(key), "{tool} error must name {key}: {err}");
        }

        // A legitimate fine value is honoured rather than raised to a minimum.
        let ok = call(17, "cad.sketch", json!({"leg_a": 0.05, "leg_b": 0.07}));
        assert!(
            ok.get("error").is_none(),
            "a 0.05 m leg is a valid dimension: {ok}"
        );
        let text = ok["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            text.contains("0.05") && text.contains("0.07"),
            "the report must describe the requested legs: {text}"
        );

        for (id, tool, args, key) in [
            (1, "cfd.vlm_viscous", json!({"alpha_deg": "4"}), "alpha_deg"),
            (2, "cfd.vlm_viscous", json!({"mach": true}), "mach"),
            (3, "multiphysics.cht", json!({"k_solid": null}), "k_solid"),
            (
                4,
                "multiphysics.acoustics",
                json!({"duct_length_m": [1.0]}),
                "duct_length_m",
            ),
            (5, "multiphysics.emag", json!({"freq_hz": "400"}), "freq_hz"),
            (
                6,
                "multiphysics.fsi",
                json!({"velocity_m_s": {}}),
                "velocity_m_s",
            ),
        ] {
            let resp = call(id, tool, args);
            let err = resp["error"]["message"]
                .as_str()
                .unwrap_or_else(|| panic!("{tool} accepted a bad {key}: {resp}"));
            assert!(err.contains(key), "{tool} error must name {key}: {err}");
            assert!(
                err.contains("number"),
                "{tool} error must say it wants a number: {err}"
            );
        }

        // Integer arguments follow the same contract: a key that is present but
        // not a non-negative integer is refused by name, never truncated or
        // replaced by the default count.
        for (id, tool, args, key) in [
            (8, "opt.doe_nsga2", json!({"samples": "12"}), "samples"),
            (
                9,
                "opt.doe_nsga2",
                json!({"generations": 2.5}),
                "generations",
            ),
            (
                10,
                "cad.feature_tree",
                json!({"pattern_count": -3}),
                "pattern_count",
            ),
            (11, "cfd.lbm_external", json!({"steps": "15"}), "steps"),
        ] {
            let resp = call(id, tool, args);
            let err = resp["error"]["message"]
                .as_str()
                .unwrap_or_else(|| panic!("{tool} accepted a bad {key}: {resp}"));
            assert!(err.contains(key), "{tool} error must name {key}: {err}");
            assert!(
                err.contains("integer"),
                "{tool} error must say it wants an integer: {err}"
            );
        }

        // A wrong-typed *number* is still refused with the number wording.
        let resp = call(12, "cfd.vlm_viscous", json!({"reynolds": "1e6"}));
        assert!(
            resp["error"]["message"]
                .as_str()
                .unwrap()
                .contains("reynolds"),
            "reynolds must be named: {resp}"
        );

        // Non-finite numbers are refused too, and a correct call still works and
        // reports the inputs it actually used.
        let resp = call(7, "cfd.vlm_viscous", json!({"alpha_deg": 6.0}));
        assert!(resp.get("error").is_none(), "valid call failed: {resp}");
        let out: Value =
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(out["inputs"]["alpha_deg"].as_f64().unwrap(), 6.0);
        assert_eq!(out["inputs"]["mach"].as_f64().unwrap(), 0.45);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_submit_rejects_future_schema_version() {
        let dir = std::env::temp_dir().join("blackbird_mcp_future_schema");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        // `from_value` accepted this scene and solved it as 0.1.0; the
        // version gate lives in `from_json_str`, which the submit arm
        // bypassed.
        let req = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"run.submit","arguments":{"scene":{"schema_version":"9.9.9","case_name":"x","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0}}}}}"#;
        let resp = srv.handle_jsonrpc_line(req).unwrap();
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(
            err.contains("9.9.9") && err.contains("schema_version"),
            "a future schema version must be refused by name, got: {resp}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_job_reason_is_visible_from_status_and_results() {
        let dir = std::env::temp_dir().join("blackbird_mcp_failed_reason");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let req = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"run.submit","arguments":{"scene":{"schema_version":"0.1.0","case_name":"bad_re","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":-5}}}}}"#;
        let resp = srv.handle_jsonrpc_line(req).unwrap();
        let task_id = resp["result"]["content"][0]["text"]
            .as_str()
            .map(|t| {
                serde_json::from_str::<Value>(t).unwrap()["task_id"]
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .unwrap();
        let mut failed = false;
        for _ in 0..100 {
            let st_req = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"run.status","arguments":{"task_id":task_id}}}).to_string();
            let st = srv.handle_jsonrpc_line(&st_req).unwrap();
            let st_json: Value =
                serde_json::from_str(st["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
            if st_json["status"] == "failed" {
                failed = true;
                // The reason used to live only in jobs.json; the client
                // saw `failed` and two nulls and had no way to learn why.
                assert!(
                    st_json["error"]
                        .as_str()
                        .unwrap_or("")
                        .contains("bad_reynolds"),
                    "run.status must carry the failure reason: {st_json}"
                );
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(failed, "bad-reynolds job never failed");
        let res_req = json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"run.results","arguments":{"task_id":task_id}}}).to_string();
        let res = srv.handle_jsonrpc_line(&res_req).unwrap();
        let res_json: Value =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(
            res_json["error"]
                .as_str()
                .unwrap_or("")
                .contains("bad_reynolds"),
            "run.results must carry the failure reason: {res_json}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn script_run_outcome_is_pollable_via_run_status_and_results() {
        let dir = std::env::temp_dir().join("blackbird_mcp_script_poll");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let req = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"script.run","arguments":{"kind":"text","source":"pub fn main() { log::info(\"hi\"); }"}}}"#;
        let resp = srv.handle_jsonrpc_line(req).unwrap();
        let sub: Value =
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let task_id = sub["task_id"].as_str().unwrap().to_string();
        let mut done = false;
        for _ in 0..150 {
            let st_req = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"run.status","arguments":{"task_id":task_id}}}).to_string();
            let st = srv.handle_jsonrpc_line(&st_req).unwrap();
            assert!(
                st.get("error").is_none(),
                "run.status must know a script task: {st}"
            );
            let st_json: Value =
                serde_json::from_str(st["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
            if st_json["status"] == "completed" {
                done = true;
                break;
            }
            // A script run compiles Rune and installs the host modules
            // first, which is slow in debug under load; give it time.
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        assert!(done, "script task never completed via run.status");
        let res_req = json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"run.results","arguments":{"task_id":task_id}}}).to_string();
        let res = srv.handle_jsonrpc_line(&res_req).unwrap();
        let res_json: Value =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(
            res_json["script_outcome"]["logs"]
                .as_array()
                .map(|l| l.iter().any(|x| x.as_str().unwrap_or("").contains("hi")))
                .unwrap_or(false),
            "run.results must return the script outcome with its logs: {res_json}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn malformed_json_line_gets_a_parse_error() {
        let dir = std::env::temp_dir().join("blackbird_mcp_parse_error");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let resp = srv.handle_jsonrpc_line("{not json").unwrap();
        assert_eq!(resp["error"]["code"], -32700, "response: {resp}");
        assert!(
            resp["id"].is_null(),
            "parse error carries a null id: {resp}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn zero_step_counts_are_refused_not_answered() {
        let dir = std::env::temp_dir().join("blackbird_mcp_zero_counts");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        for (tool, args, key) in [
            ("cfd.lbm_external", json!({"steps": 0}), "steps"),
            ("multiphysics.fsi", json!({"n_speeds": 0}), "n_speeds"),
            ("opt.doe_nsga2", json!({"generations": 0}), "generations"),
        ] {
            let req = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            let resp = srv.handle_jsonrpc_line(&req).unwrap();
            let err = resp["error"]["message"].as_str().unwrap_or("");
            assert!(
                err.contains(key),
                "{tool} must refuse a zero {key} by name, got: {resp}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn aircraft_list_names_a_scene_without_an_aircraft_field() {
        let dir = std::env::temp_dir().join("blackbird_mcp_no_aircraft_field");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("scene.json"),
            r#"{"schema_version":"0.1.0","case_name":"plain","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}}"#,
        )
        .unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let req = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"aircraft.list","arguments":{"assembly_path":"scene.json"}}}"#;
        let resp = srv.handle_jsonrpc_line(req).unwrap();
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(
            err.contains("no 'aircraft' field"),
            "the error must say the scene has no aircraft field, got: {resp}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mcp_exposes_and_runs_p4_to_p7_tools() {
        let dir = std::env::temp_dir().join("blackbird_mcp_p4_p7_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        for (id, tool, args) in [
            (
                10,
                "cfd.vlm_viscous",
                json!({"alpha_deg": 5.0, "mach": 0.45}),
            ),
            (11, "multiphysics.cht", json!({"k_solid": 160.0})),
            (
                12,
                "opt.doe_nsga2",
                json!({"samples": 12, "generations": 10}),
            ),
            (13, "cad.sketch", json!({"leg_a": 3.0, "leg_b": 4.0})),
            (14, "cad.feature_tree", json!({"pattern_count": 3})),
            (15, "cad.mates", json!({"gap_m": 0.01})),
        ] {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            let resp = srv.handle_jsonrpc_line(&req).unwrap();
            assert!(resp.get("error").is_none(), "tool {tool} failed: {resp}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `script.check` answers "is this admissible?" — a refused
    /// script is that answer (`valid:false` + diagnostics), not a
    /// JSON-RPC error whose text must be parsed. I/O and path
    /// failures stay errors, and `script.run` still refuses a
    /// blocked script at submit.
    #[test]
    fn script_check_returns_a_report_for_a_refused_script() {
        let dir = std::env::temp_dir().join("blackbird_mcp_script_check_report");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };

        // Blocked item: report, diagnostics name it.
        let resp = call(
            1,
            "script.check",
            json!({"kind": "text", "source": "pub fn main() { std::fs::read_to_string(\"x\") }"}),
        );
        assert!(
            resp.get("error").is_none(),
            "refused script must be a report: {resp}"
        );
        let out: Value =
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(out["valid"], false, "{out}");
        assert!(
            out["diagnostics"].to_string().contains("std::fs"),
            "diagnostics must name the blocked item: {out}"
        );

        // Private main: report naming the fix.
        let resp = call(
            2,
            "script.check",
            json!({"kind": "text", "source": "fn main() {}"}),
        );
        let out: Value =
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(out["valid"], false, "{out}");
        assert!(
            out["diagnostics"].to_string().contains("pub fn main"),
            "{out}"
        );

        // Valid script: valid:true, no diagnostics.
        let resp = call(
            3,
            "script.check",
            json!({"kind": "text", "source": "pub fn main() {}"}),
        );
        let out: Value =
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(out["valid"], true, "{out}");

        // Missing file and path escape stay errors.
        let resp = call(
            4,
            "script.check",
            json!({"kind": "path", "path": "missing.rn"}),
        );
        assert!(
            resp.get("error").is_some(),
            "missing file must stay an error: {resp}"
        );
        let resp = call(
            5,
            "script.check",
            json!({"kind": "path", "path": "../escape.rn"}),
        );
        assert!(
            resp.get("error").is_some(),
            "path escape must stay an error: {resp}"
        );

        // script.run still refuses a blocked script at submit.
        let resp = call(
            6,
            "script.run",
            json!({"kind": "text", "source": "pub fn main() { std::fs::read_to_string(\"x\") }"}),
        );
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(
            err.contains("admission"),
            "script.run must refuse at submit: {resp}"
        );
        let resp = call(
            7,
            "script.run",
            json!({"kind": "text", "source": "fn main() {}"}),
        );
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(
            err.contains("pub fn main"),
            "script.run must name the fix: {resp}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A typo'd key used to be dropped and the tool solved at its
    /// default: `{"alpah_deg": 5}` returned the alpha-4 coefficient
    /// with nothing saying so. Every tool now declares its keys and an
    /// undeclared one is refused by name, with a did-you-mean hint
    /// when a known key is close. The refusal happens before any
    /// solve, so probing all 22 tools here is cheap; valid calls for
    /// these tools are covered by the other tests and the live sweep.
    #[test]
    fn unknown_argument_keys_are_refused_and_named_for_every_tool() {
        let dir = std::env::temp_dir().join("blackbird_mcp_unknown_args");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };

        // One typo per tool (22), each beside otherwise-valid args
        // where the tool has required ones.
        for (id, tool, args, typo) in [
            (1, "run.submit", json!({"scnee": {}}), "scnee"),
            (
                2,
                "run.status",
                json!({"task_id": "x", "verbose": true}),
                "verbose",
            ),
            (3, "run.results", json!({"taskid": "x"}), "taskid"),
            (
                4,
                "run.cancel",
                json!({"task_id": "x", "force": true}),
                "force",
            ),
            (
                5,
                "script.check",
                json!({"kind": "text", "soruce": "pub fn main() {}"}),
                "soruce",
            ),
            (
                6,
                "script.run",
                json!({"kind": "text", "source": "pub fn main() {}", "sed": 1}),
                "sed",
            ),
            (
                7,
                "aircraft.build",
                json!({"assembly_path": "a.json", "outdir": "o"}),
                "outdir",
            ),
            (
                8,
                "aircraft.list",
                json!({"assembly": "a.json"}),
                "assembly",
            ),
            (
                9,
                "selection.list",
                json!({"scene_path": "s.json"}),
                "scene_path",
            ),
            (
                10,
                "vlm.avl",
                json!({"avl_path": "w.avl", "alpah_deg": 5.0}),
                "alpah_deg",
            ),
            (11, "cfd.rans_unstructured", json!({"iter": 3}), "iter"),
            (12, "cfd.lbm_external", json!({"step": 5}), "step"),
            (13, "cfd.vlm_viscous", json!({"alpha": 4.0}), "alpha"),
            (14, "multiphysics.cht", json!({"k": 160.0}), "k"),
            (
                15,
                "multiphysics.acoustics",
                json!({"duct_length": 1.0}),
                "duct_length",
            ),
            (16, "multiphysics.emag", json!({"freq": 400.0}), "freq"),
            (17, "multiphysics.fsi", json!({"n_speed": 5}), "n_speed"),
            (18, "opt.doe_nsga2", json!({"generation": 5}), "generation"),
            (19, "cluster.inventory", json!({"bogus": 1}), "bogus"),
            (20, "cad.sketch", json!({"leg": 3.0}), "leg"),
            (21, "cad.feature_tree", json!({"pitch": 0.25}), "pitch"),
            (22, "cad.mates", json!({"gap": 0.01}), "gap"),
        ] {
            let resp = call(id, tool, args);
            let err = resp["error"]["message"]
                .as_str()
                .unwrap_or_else(|| panic!("{tool} accepted unknown key {typo}: {resp}"));
            assert!(
                err.contains(&format!("unknown argument '{typo}'")),
                "{tool} error must name the unknown key {typo}: {err}"
            );
        }

        // The hint points at the key the caller most plausibly meant,
        // for both a transposition and a truncation.
        let resp = call(
            23,
            "vlm.avl",
            json!({"avl_path": "w.avl", "alpah_deg": 5.0}),
        );
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(err.contains("did you mean 'alpha_deg'"), "{err}");
        let resp = call(24, "cfd.vlm_viscous", json!({"alpha": 4.0}));
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(err.contains("did you mean 'alpha_deg'"), "{err}");
        assert!(err.contains("known arguments:"), "{err}");

        // A key from the other script variant is unknown for this
        // kind, not silently dropped by serde.
        let resp = call(
            25,
            "script.check",
            json!({"kind": "path", "path": "a.rn", "source": "pub fn main() {}"}),
        );
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(err.contains("unknown argument 'source'"), "{err}");

        // `arguments` that is not an object solved at defaults before;
        // it is refused naming the shape wanted. Absent/null still
        // means "no arguments".
        let resp = call(26, "cad.sketch", json!("leg_a=3"));
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(
            err.contains("'arguments'") && err.contains("object"),
            "{err}"
        );
        let resp = call(27, "cluster.inventory", Value::Null);
        assert!(
            resp.get("error").is_none(),
            "null arguments must stay valid: {resp}"
        );

        // The legacy LBM counts keep their specific remedy message.
        let resp = call(28, "cfd.lbm_external", json!({"nx": 12, "steps": 2}));
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(err.contains("pass 'res' instead"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// S4: a script outcome survives a server restart. The first server
    /// runs a script to completion; a second server on the same project
    /// (the restart) still answers `run.status` / `run.results` for the
    /// id, and does not reissue the same id for a repeat run. A task left
    /// `running` in the store (the old process died mid-script) recovers
    /// as `interrupted` with the reason, never stuck at `running`. A
    /// corrupt store refuses to start, naming the file; the legacy bare
    /// map shape loads.
    #[test]
    fn script_outcome_survives_restart_and_running_recovers_interrupted() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_script_persist");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let call = |srv: &McpServer, id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            let resp = srv.handle_jsonrpc_line(&req).unwrap();
            assert!(resp.get("error").is_none(), "{tool} failed: {resp}");
            serde_json::from_str::<Value>(resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap()
        };
        let script =
            json!({"kind": "text", "source": "pub fn main() { log::info(\"persisted\"); 7 }"});

        let task_id = {
            let srv = McpServer::new(dir.clone()).unwrap();
            let sub = call(&srv, 1, "script.run", script.clone());
            let task_id = sub["task_id"].as_str().unwrap().to_string();
            for _ in 0..100 {
                if call(&srv, 2, "run.status", json!({"task_id": task_id}))["status"] == "completed"
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            assert_eq!(
                call(&srv, 3, "run.status", json!({"task_id": task_id}))["status"],
                "completed"
            );
            task_id
        };

        // The restart: a fresh server on the same project.
        let srv = McpServer::new(dir.clone()).unwrap();
        let st = call(&srv, 4, "run.status", json!({"task_id": task_id}));
        assert_eq!(st["status"], "completed", "status after restart: {st}");
        let res = call(&srv, 5, "run.results", json!({"task_id": task_id}));
        assert_eq!(res["status"], "completed", "results after restart: {res}");
        assert_eq!(
            res["script_outcome"]["return_value"],
            json!(7),
            "results: {res}"
        );
        assert!(
            res["script_outcome"]["logs"]
                .as_array()
                .unwrap()
                .iter()
                .any(|l| l.as_str().unwrap_or("").contains("persisted")),
            "logs must survive too: {res}"
        );
        // The sequence persisted: a repeat run after the restart gets a
        // fresh id, not the recovered task's id.
        let sub2 = call(&srv, 6, "script.run", script);
        assert_ne!(
            sub2["task_id"].as_str().unwrap(),
            task_id,
            "id reissued across restart"
        );
        drop(srv);

        // A task left `running` by a dead process recovers interrupted.
        let store = dir.join(".blackbird").join("script_tasks.json");
        let mut file: Value =
            serde_json::from_str(&std::fs::read_to_string(&store).unwrap()).unwrap();
        file["tasks"]["task-script-deadbeefcafe-99"] = json!({
            "status": "running",
            "script_sha256": format!("deadbeefcafe{}", "0".repeat(52))
        });
        file["next_seq"] = json!(100);
        std::fs::write(&store, file.to_string()).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let st = call(
            &srv,
            7,
            "run.status",
            json!({"task_id": "task-script-deadbeefcafe-99"}),
        );
        assert_eq!(st["status"], "interrupted", "orphaned running task: {st}");
        assert!(
            st["error"].as_str().unwrap_or("").contains("resubmit"),
            "reason must name the remedy: {st}"
        );
        let res = call(
            &srv,
            8,
            "run.results",
            json!({"task_id": "task-script-deadbeefcafe-99"}),
        );
        assert_eq!(res["status"], "interrupted", "results: {res}");
        assert!(
            res["script_outcome"].is_null(),
            "no fabricated outcome: {res}"
        );
        drop(srv);

        // The legacy bare-map shape loads, with the sequence derived past
        // the highest issued suffix.
        let legacy = json!({"task-script-abcdef012345-5": {"status": "failed", "error": "boom"}});
        std::fs::write(&store, legacy.to_string()).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let st = call(
            &srv,
            9,
            "run.status",
            json!({"task_id": "task-script-abcdef012345-5"}),
        );
        assert_eq!(st["status"], "failed", "legacy store: {st}");
        assert_eq!(
            srv.script_seq.load(Ordering::SeqCst),
            6,
            "sequence derived from legacy ids"
        );
        drop(srv);

        // A corrupt store is refused by name, not silently emptied.
        std::fs::write(&store, "{ not json").unwrap();
        let err = McpServer::new(dir.clone())
            .err()
            .expect("corrupt store must refuse");
        assert!(
            err.contains("script_tasks.json") && err.contains("corrupt"),
            "error names the file: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Adversarial cycle 8: a script task store that parses but
    /// fabricates results refuses to start, like the LBM (cycle 6)
    /// and daemon job (cycle 7) stores. Pre-fix, a `failed` record
    /// carrying an outcome with return_value {"cl": 999.0} was served
    /// verbatim by `run.results` and an unknown status reported
    /// progress 1.0.
    #[test]
    fn semantically_corrupt_script_task_store_refuses_to_open() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_script_store_corrupt");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".blackbird")).unwrap();
        let store = dir.join(".blackbird").join("script_tasks.json");
        let sha = format!("aaaaaaaaaaaa{}", "0".repeat(52));
        let outcome = json!({
            "script_sha256": sha, "scene_hash": null, "results_hash": null,
            "elapsed_ms": 1, "run_ids": [], "journal_entries": [], "logs": [],
            "return_value": {"cl": 999.0}
        });
        let write = |tasks: Value, next_seq: u64| {
            std::fs::write(
                &store,
                json!({"version": 1, "next_seq": next_seq, "tasks": tasks}).to_string(),
            )
            .unwrap();
        };
        // A consistent completed record opens.
        write(
            json!({"task-script-aaaaaaaaaaaa-0": {
                "status": "completed", "script_sha256": sha, "outcome": outcome
            }}),
            1,
        );
        assert!(McpServer::new(dir.clone()).is_ok(), "consistent store opens");
        // Each corrupt shape refuses naming the store.
        for (tasks, next_seq, needle) in [
            // failed beside a fabricated outcome
            (
                json!({"task-script-aaaaaaaaaaaa-0": {
                    "status": "failed", "script_sha256": sha,
                    "outcome": outcome, "error": "boom"
                }}),
                1,
                "non-completed",
            ),
            // unknown status
            (
                json!({"task-script-aaaaaaaaaaaa-0": {"status": "banana"}}),
                1,
                "unknown status 'banana'",
            ),
            // alien id
            (
                json!({"alien-id": {"status": "failed", "error": "boom"}}),
                1,
                "alien-id",
            ),
            // completed without outcome
            (
                json!({"task-script-aaaaaaaaaaaa-0": {
                    "status": "completed", "script_sha256": sha
                }}),
                1,
                "no outcome",
            ),
            // outcome sha does not match the task id
            (
                json!({"task-script-aaaaaaaaaaaa-0": {
                    "status": "completed",
                    "script_sha256": format!("bbbbbbbbbbbb{}", "0".repeat(52)),
                    "outcome": {
                        "script_sha256": format!("bbbbbbbbbbbb{}", "0".repeat(52)),
                        "scene_hash": null, "results_hash": null, "elapsed_ms": 1,
                        "run_ids": [], "journal_entries": [], "logs": [],
                        "return_value": null
                    }
                }}),
                1,
                "script_sha256",
            ),
            // failed without an error reason
            (
                json!({"task-script-aaaaaaaaaaaa-0": {"status": "failed"}}),
                1,
                "no error reason",
            ),
            // next_seq would reissue seq 0
            (
                json!({"task-script-aaaaaaaaaaaa-0": {
                    "status": "failed", "error": "boom"
                }}),
                0,
                "reissue",
            ),
            // typo field in a record is refused, not dropped
            (
                json!({"task-script-aaaaaaaaaaaa-0": {
                    "status": "failed", "error": "boom", "outcom": outcome
                }}),
                1,
                "corrupt",
            ),
            // cycle 10: garbage run_ids / journal / elapsed
            (
                json!({"task-script-aaaaaaaaaaaa-0": {
                    "status": "completed", "script_sha256": sha,
                    "outcome": {
                        "script_sha256": sha, "scene_hash": null,
                        "results_hash": null, "elapsed_ms": 1,
                        "run_ids": ["job-fabricated"], "journal_entries": [],
                        "logs": [], "return_value": null
                    }
                }}),
                1,
                "run_ids",
            ),
            (
                json!({"task-script-aaaaaaaaaaaa-0": {
                    "status": "completed", "script_sha256": sha,
                    "outcome": {
                        "script_sha256": sha, "scene_hash": null,
                        "results_hash": null, "elapsed_ms": 1,
                        "run_ids": [],
                        "journal_entries": [{
                            "actor": "admin", "operation": "run.submit",
                            "parameters": {}, "resulting_scene_hash": "garbage"
                        }],
                        "logs": [], "return_value": null
                    }
                }}),
                1,
                "journal entry",
            ),
            (
                json!({"task-script-aaaaaaaaaaaa-0": {
                    "status": "completed", "script_sha256": sha,
                    "outcome": {
                        "script_sha256": sha, "scene_hash": null,
                        "results_hash": null, "elapsed_ms": 999999999999u64,
                        "run_ids": [], "journal_entries": [],
                        "logs": [], "return_value": null
                    }
                }}),
                1,
                "elapsed_ms",
            ),
        ] {
            write(tasks, next_seq);
            let err = McpServer::new(dir.clone())
                .err()
                .expect("corrupt script store must refuse");
            assert!(
                err.contains("script_tasks.json") && err.contains(needle),
                "error should name store and {needle}: {err}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Async `cfd.lbm_external`: submit returns a task id at once,
    /// the completed result is the synchronous payload (same
    /// coefficients, cd_status labelling included), the outcome
    /// survives a restart, a task left `running` recovers
    /// `interrupted` with no fabricated result, and a corrupt store
    /// refuses to start. `"async"` with the wrong type is refused
    /// by name rather than silently solving synchronously.
    #[test]
    fn async_lbm_external_completes_like_sync_and_survives_restart() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_lbm_async");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let call = |srv: &McpServer, id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            let resp = srv.handle_jsonrpc_line(&req).unwrap();
            assert!(resp.get("error").is_none(), "{tool} failed: {resp}");
            serde_json::from_str::<Value>(resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap()
        };

        let (task_id, async_cd) = {
            let srv = McpServer::new(dir.clone()).unwrap();
            // Wrong-typed async must not fall back to a blocking solve.
            let req = json!({"jsonrpc":"2.0","id":90,"method":"tools/call","params":{"name":"cfd.lbm_external","arguments":{"res":8,"steps":5,"async":"yes"}}}).to_string();
            let resp = srv.handle_jsonrpc_line(&req).unwrap();
            let err = resp["error"]["message"].as_str().unwrap_or("");
            assert!(
                err.contains("'async'") && err.contains("boolean"),
                "async type error must name the key: {err}"
            );

            let sync = call(&srv, 1, "cfd.lbm_external", json!({"res": 8, "steps": 60}));
            let sub = call(
                &srv,
                2,
                "cfd.lbm_external",
                json!({"res": 8, "steps": 60, "async": true}),
            );
            let task_id = sub["task_id"].as_str().unwrap().to_string();
            assert_eq!(sub["status"], "submitted", "submit: {sub}");
            for _ in 0..600 {
                if call(&srv, 3, "run.status", json!({"task_id": task_id}))["status"] == "completed"
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            let st = call(&srv, 4, "run.status", json!({"task_id": task_id}));
            assert_eq!(st["status"], "completed", "async status: {st}");
            assert_eq!(st["kind"], "cfd.lbm_external", "status: {st}");
            let res = call(&srv, 5, "run.results", json!({"task_id": task_id}));
            let result = &res["result"];
            assert_eq!(result["cd"], sync["cd"], "async cd must equal sync cd");
            assert_eq!(result["cl"], sync["cl"], "async cl must equal sync cl");
            assert_eq!(result["cs"], sync["cs"], "async cs must equal sync cs");
            assert_eq!(result["cd_status"], "unconverged", "result: {result}");
            assert_eq!(
                result["cd_convergence"]["status"], "unconverged",
                "result: {result}"
            );
            assert_eq!(result["input_source"], "built-in demo cube");
            // A finished task cannot be cancelled, and says so.
            let c = call(&srv, 6, "run.cancel", json!({"task_id": task_id}));
            assert_eq!(c["cancelled"], false, "cancel finished: {c}");
            assert_eq!(c["status"], "completed", "cancel finished: {c}");
            (task_id, result["cd"].clone())
        };

        // Restart: outcome still fetchable, id not reissued. The
        // 60-step cd (1.9467321829381485 on llvmpipe) is the value
        // whose serde_json f64 reload shifted 1 ulp when the result
        // was stored as a Value; raw-text storage must keep it exact.
        let srv = McpServer::new(dir.clone()).unwrap();
        let res = call(&srv, 7, "run.results", json!({"task_id": task_id}));
        assert_eq!(res["status"], "completed", "after restart: {res}");
        assert_eq!(res["result"]["cd"], async_cd, "after restart: {res}");
        drop(srv);

        // A task left running by a dead process recovers interrupted.
        let store = dir.join(".blackbird").join("lbm_external_tasks.json");
        let mut file: Value =
            serde_json::from_str(&std::fs::read_to_string(&store).unwrap()).unwrap();
        file["tasks"]["task-lbm-external-99"] = json!({"status": "running"});
        // A store the server itself wrote always has next_seq past
        // every issued id; keep the hand-edited store consistent.
        file["next_seq"] = json!(100);
        std::fs::write(&store, file.to_string()).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let st = call(
            &srv,
            8,
            "run.status",
            json!({"task_id": "task-lbm-external-99"}),
        );
        assert_eq!(st["status"], "interrupted", "orphaned task: {st}");
        assert!(
            st["error"].as_str().unwrap_or("").contains("resubmit"),
            "reason must name the remedy: {st}"
        );
        let res = call(
            &srv,
            9,
            "run.results",
            json!({"task_id": "task-lbm-external-99"}),
        );
        assert!(res["result"].is_null(), "no fabricated result: {res}");
        drop(srv);

        // A corrupt store is refused by name.
        std::fs::write(&store, "{ not json").unwrap();
        let err = McpServer::new(dir.clone())
            .err()
            .expect("corrupt store must refuse");
        assert!(
            err.contains("lbm_external_tasks.json") && err.contains("corrupt"),
            "error names the file: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Cancelling a long async external-LBM run stops the worker
    /// (bounded by one submitted chunk / CPU step, not the whole
    /// run), reports `cancelled` with the phase/step wording, and
    /// reports no result — partial coefficients are discarded.
    #[test]
    fn cancelling_async_lbm_external_is_bounded_and_reports_no_result() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_lbm_async_cancel");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            let resp = srv.handle_jsonrpc_line(&req).unwrap();
            assert!(resp.get("error").is_none(), "{tool} failed: {resp}");
            serde_json::from_str::<Value>(resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap()
        };
        let sub = call(
            1,
            "cfd.lbm_external",
            json!({"res": 12, "steps": 200000, "async": true}),
        );
        let task_id = sub["task_id"].as_str().unwrap().to_string();
        // Let setup finish and steps actually submit/run.
        std::thread::sleep(std::time::Duration::from_secs(2));
        let cancel_at = std::time::Instant::now();
        let c = call(2, "run.cancel", json!({"task_id": task_id}));
        assert_eq!(c["cancelled"], true, "cancel payload: {c}");
        assert!(
            c["status"] == "cancelling" || c["status"] == "cancelled",
            "cancel payload must name the in-between state: {c}"
        );
        let mut status = String::new();
        for _ in 0..600 {
            status = call(3, "run.status", json!({"task_id": task_id}))["status"]
                .as_str()
                .unwrap_or("")
                .to_string();
            if status == "cancelled" {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let latency = cancel_at.elapsed();
        assert_eq!(status, "cancelled", "task never finished cancelling");
        assert!(
            latency < std::time::Duration::from_secs(30),
            "cancel took {latency:?}; it must be bounded by a chunk/step, not 200000 steps"
        );
        let res = call(4, "run.results", json!({"task_id": task_id}));
        assert_eq!(res["status"], "cancelled", "results: {res}");
        assert!(res["result"].is_null(), "partial result reported: {res}");
        let err = res["error"].as_str().unwrap_or("");
        assert!(
            err.contains("external LBM")
                && (err.contains("setup")
                    || err.contains("warmup")
                    || err.contains("averaging window")),
            "error must name the phase reached: {err}"
        );
        eprintln!("async external LBM cancel latency {latency:?}: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Adversarial cycle 7: extreme `re` through
    /// `cfd.lbm_external` returned coefficients with no band
    /// label -- re 1e-300/1e-6/0.001 gave the identical cd
    /// (kernel omega floor) and re 1000/1e12 gave the identical
    /// cd (LES-dominated past the fragile rate). The payload now
    /// carries `reynolds_band` on both the synchronous and async
    /// paths, and the async request summary names the status at
    /// submit.
    #[test]
    fn lbm_reynolds_band_labels_extreme_re_sync_and_async() {
        use blackbird_gpu::external_lbm::ExternalLbmFlow;
        // Band arithmetic at a stated grid (u=0.05, L=20 cells).
        let within = lbm_reynolds_band(&ExternalLbmFlow::new(0.05, 10.0, 20.0).unwrap()).unwrap();
        assert_eq!(within["status"], "within_band", "{within}");
        assert!(within["reasons"].as_array().unwrap().is_empty());
        let low = lbm_reynolds_band(&ExternalLbmFlow::new(0.05, 1e-300, 20.0).unwrap()).unwrap();
        assert_eq!(low["status"], "outside_band", "{low}");
        assert!(
            low["effective_re"].as_f64().unwrap() > 0.1,
            "floored effective re named: {low}"
        );
        let high = lbm_reynolds_band(&ExternalLbmFlow::new(0.05, 1e12, 20.0).unwrap()).unwrap();
        assert_eq!(high["status"], "outside_band", "{high}");
        assert!(
            high["reasons"][0].as_str().unwrap().contains("LES-dominated"),
            "{high}"
        );

        let dir = std::env::temp_dir().join("blackbird_mcp_test_lbm_re_band");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            let resp = srv.handle_jsonrpc_line(&req).unwrap();
            assert!(resp.get("error").is_none(), "{tool} failed: {resp}");
            serde_json::from_str::<Value>(resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap()
        };
        for re in [1e-300, 1e12] {
            let sync = call(
                1,
                "cfd.lbm_external",
                json!({"res": 8, "steps": 2, "re": re}),
            );
            assert_eq!(
                sync["reynolds_band"]["status"], "outside_band",
                "re {re}: {sync}"
            );
            assert!(sync["cd_status"].is_string(), "re {re}: {sync}");
        }
        let sub = call(
            2,
            "cfd.lbm_external",
            json!({"res": 8, "steps": 2, "re": 1e-300, "async": true}),
        );
        let task_id = sub["task_id"].as_str().unwrap().to_string();
        let mut result = Value::Null;
        for _ in 0..600 {
            let st = call(3, "run.status", json!({"task_id": task_id}));
            assert_eq!(
                st["request"]["reynolds_band_status"], "outside_band",
                "status: {st}"
            );
            if st["status"] == "completed" {
                result = call(4, "run.results", json!({"task_id": task_id}))["result"].clone();
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert_eq!(
            result["reynolds_band"]["status"], "outside_band",
            "async result: {result}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Adversarial cycle 7 (pipeline flag): `cfd.lbm_external`
    /// ignored the mesh validation report -- an open cube
    /// voxelised and solved (cd -125) synchronously and submitted
    /// async, while the CLI path refused it. Degenerate/open
    /// meshes now refuse at prepare, so sync and async refuse
    /// identically at submit naming the file and the validation
    /// errors; a valid closed mesh still solves.
    #[test]
    fn lbm_external_refuses_invalid_user_mesh_sync_and_async() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_lbm_bad_mesh");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let stl = |name: &str, tris: &[[usize; 3]]| {
            let v = [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ];
            let mut text = format!("solid {name}\n");
            for tri in tris {
                text.push_str(" facet normal 0 0 0\n  outer loop\n");
                for i in tri {
                    text.push_str(&format!(
                        "   vertex {} {} {}\n",
                        v[*i][0], v[*i][1], v[*i][2]
                    ));
                }
                text.push_str("  endloop\n endfacet\n");
            }
            text.push_str(&format!("endsolid {name}\n"));
            std::fs::write(dir.join(format!("{name}.stl")), text).unwrap();
        };
        let cube: [[usize; 3]; 12] = [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        stl("closed_cube", &cube);
        stl("open_cube", &cube[..11]);
        stl("degenerate", &[[0, 1, 1]]);
        let srv = McpServer::new(dir.clone()).unwrap();
        let call_raw = |id: u32, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"cfd.lbm_external","arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };
        for name in ["open_cube", "degenerate"] {
            for async_ in [false, true] {
                let resp = call_raw(
                    1,
                    json!({"mesh_path": format!("{name}.stl"), "units": "m",
                           "res": 8, "steps": 2, "async": async_}),
                );
                let err = resp["error"]["message"].as_str().unwrap_or("");
                assert!(
                    err.contains(&format!("{name}.stl"))
                        && err.contains("not valid for the solver"),
                    "{name} async={async_} must refuse naming file and validation: {resp}"
                );
            }
        }
        // Valid closed mesh still solves synchronously.
        let resp = call_raw(
            2,
            json!({"mesh_path": "closed_cube.stl", "units": "m", "res": 8, "steps": 2}),
        );
        assert!(resp.get("error").is_none(), "closed cube: {resp}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// S7: the cd verdict combines window drift with flow-through
    /// evidence. Drift alone passed the A6 transient (cd 30.06 at 15
    /// steps and 1.20 at 300 steps, both drift 0.25), so a short run
    /// with a quiet window is still unconverged, and only a run past
    /// one flow-through with drift under the 0.10 ceiling may be
    /// quoted — as `settled_window`, never as validated.
    #[test]
    fn lbm_cd_verdict_flags_transients_by_drift_and_flow_through() {
        // A6 shape: short run, drift past the ceiling — both reasons.
        let v = lbm_cd_convergence(
            0.25,
            Some("unsettled: 15 steps is 0.6% of one domain flow-through"),
            15,
            124,
            0.05,
        );
        assert_eq!(v["status"], "unconverged", "{v}");
        assert_eq!(v["reasons"].as_array().unwrap().len(), 2, "{v}");
        assert_eq!(v["drift_threshold"], json!(LBM_CD_DRIFT_SETTLED_MAX));
        assert!(v["flow_through_fraction"].as_f64().unwrap() < 0.01, "{v}");
        assert!(
            v["remedy"].as_str().unwrap().contains("do not quote cd"),
            "{v}"
        );

        // Quiet window but still inside the first flow-through: the
        // case drift alone cannot catch.
        let v = lbm_cd_convergence(
            0.001,
            Some("unsettled: 300 steps is 37.5% of one domain flow-through"),
            300,
            40,
            0.05,
        );
        assert_eq!(v["status"], "unconverged", "{v}");
        assert_eq!(v["reasons"].as_array().unwrap().len(), 1, "{v}");

        // Measured curve, res 10 / FT=1260: 100 steps is 38% high with
        // drift 0.0149 (flow-through catches it), 1260 steps is settled
        // at drift 0.0605 (the combined gate passes it).
        let v = lbm_cd_convergence(0.0149, Some("unsettled"), 100, 63, 0.05);
        assert_eq!(v["status"], "unconverged", "{v}");
        let v = lbm_cd_convergence(0.0605, None, 1260, 63, 0.05);
        assert_eq!(v["status"], "settled_window", "{v}");
        assert_eq!(v["flow_through_steps"], json!(1260.0), "{v}");
        assert_eq!(v["flow_through_fraction"], json!(1.0), "{v}");

        // Past a flow-through but the window is still moving.
        let v = lbm_cd_convergence(0.25, None, 3000, 124, 0.05);
        assert_eq!(v["status"], "unconverged", "{v}");
        assert!(
            v["reasons"][0]
                .as_str()
                .unwrap()
                .contains("cd_window_drift"),
            "{v}"
        );

        // Exactly at the ceiling is not settled.
        let v = lbm_cd_convergence(LBM_CD_DRIFT_SETTLED_MAX, None, 3000, 124, 0.05);
        assert_eq!(v["status"], "unconverged", "{v}");

        // Past a flow-through and a quiet window: quotable, with the
        // not-validation note attached.
        let v = lbm_cd_convergence(0.01, None, 3000, 124, 0.05);
        assert_eq!(v["status"], "settled_window", "{v}");
        assert!(v["reasons"].as_array().unwrap().is_empty(), "{v}");
        assert!(v["remedy"].is_null(), "{v}");
        assert!(
            v["note"].as_str().unwrap().contains("not validation"),
            "{v}"
        );
        assert!(v["flow_through_fraction"].as_f64().unwrap() > 1.0, "{v}");
    }

    /// Adversarial cycle 6: a store that parses as JSON but is
    /// semantically corrupt must refuse to start by name — a
    /// cancelled record carrying a result was spliced verbatim
    /// into run.results (fabricated coefficients), a completed
    /// record with non-JSON result was spliced into invalid
    /// output, an unknown status echoed through, and a next_seq
    /// at/below an issued id silently overwrote that task's
    /// outcome on the next submit. Absurd 'res'/'steps' are
    /// refused at prepare, before voxelisation allocates.
    #[test]
    fn semantically_corrupt_lbm_store_and_absurd_args_are_refused() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_lbm_corrupt_store");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".blackbird")).unwrap();
        let store = dir.join(".blackbird").join("lbm_external_tasks.json");
        let corrupt = |file: Value| {
            std::fs::write(&store, file.to_string()).unwrap();
            let err = McpServer::new(dir.clone())
                .err()
                .expect("semantically corrupt store must refuse");
            assert!(
                err.contains("lbm_external_tasks.json") && err.contains("corrupt"),
                "error names the file: {err}"
            );
            err
        };
        let task = |rec: Value| {
            json!({"version": 1, "next_seq": 1, "tasks": {"task-lbm-external-0": rec}})
        };
        corrupt(task(json!({"status": "cancelled", "error": "cancelled", "result": "{\"cd\": 9.99}"})));
        corrupt(task(json!({"status": "completed", "result": "not json!!"})));
        corrupt(task(json!({"status": "completed"})));
        corrupt(task(json!({"status": "banana", "result": "{\"cd\": 1}"})));
        corrupt(json!({"version": 1, "next_seq": 0, "tasks": {"task-lbm-external-0": {"status": "completed", "result": "{\"cd\": 1.23, \"cd_status\": \"unconverged\"}"}}}));
        corrupt(json!({"version": 1, "next_seq": u64::MAX, "tasks": {}}));
        corrupt(json!({"version": 1, "next_seq": 1, "tasks": {"evil": {"status": "completed", "result": "{\"cd\": 2, \"cd_status\": \"unconverged\"}"}}}));
        // Cycle 9: empty error, and a completed result with no
        // coefficient/label, refuse.
        corrupt(task(json!({"status": "cancelled", "error": ""})));
        corrupt(task(json!({"status": "completed", "result": "{}"})));
        corrupt(task(json!({"status": "completed", "result": "{\"cd\": 999.0}"})));
        // Cycle 10: coefficient magnitude, cd_status vocabulary,
        // and per-record payload budgets.
        corrupt(task(json!({"status": "completed", "result": "{\"cd\": 1e308, \"cd_status\": \"settled_window\"}"})));
        corrupt(task(json!({"status": "completed", "result": "{\"cd\": 1.2, \"cd_status\": \"totally_validated_trust_me\"}"})));
        corrupt(task(json!({"status": "completed", "result": "{\"cd\": 1.2, \"cd_status\": \"\"}"})));
        corrupt(task(json!({"status": "failed", "error": "x".repeat(2_000_000)})));
        corrupt(task(json!({"status": "completed", "request": {"blob": "x".repeat(2_000_000)}, "result": "{\"cd\": 1.2, \"cd_status\": \"unconverged\"}"})));
        // A consistent store still loads and answers.
        std::fs::write(
            &store,
            task(json!({"status": "completed", "result": "{\"cd\": 1.23, \"cd_status\": \"unconverged\"}"})).to_string(),
        )
        .unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let req = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"run.results","arguments":{"task_id":"task-lbm-external-0"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let payload: Value = serde_json::from_str(text).unwrap();
        assert_eq!(payload["result"]["cd"], json!(1.23), "payload: {payload}");
        drop(srv);
        let _ = std::fs::remove_file(&store);

        // Absurd res/steps refuse at prepare (submit), naming the
        // budget, instead of allocating or running forever.
        let srv = McpServer::new(dir.clone()).unwrap();
        for (args, needle) in [
            (json!({"res": 100000, "steps": 1, "async": true}), "res"),
            (json!({"res": 8, "steps": 10000001, "async": true}), "steps"),
            (json!({"res": 8, "steps": 18446744073709551615u64}), "steps"),
            (json!({"res": 8, "steps": 1, "re": 0, "async": true}), "re"),
            (json!({"res": 8, "steps": 1, "re": 1e308, "async": true}), "re"),
        ] {
            let req = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"cfd.lbm_external","arguments":args}}).to_string();
            let resp = srv.handle_jsonrpc_line(&req).unwrap();
            let err = resp["error"]["message"].as_str().unwrap_or("");
            assert!(
                err.contains(needle),
                "absurd args must refuse naming '{needle}': {resp}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Adversarial cycle 9: store budgets, legacy seq overflow,
    /// script concurrency, and MCP/CLI count-cap parity.
    /// Pre-fix: a legacy bare-map store with seq u64::MAX
    /// panicked startup on `n + 1`; stores had no size/record
    /// bound; 24 busy script.run submits were all accepted
    /// (async LBM caps at 4); MCP rans iters / fsi n_speeds /
    /// opt samples+generations / cad pattern_count at 1e8 were
    /// accepted while the CLI refused the same counts (cycle 8).
    #[test]
    fn store_budgets_legacy_seq_script_concurrency_and_count_caps() {
        let dir = std::env::temp_dir().join(format!(
            "bb-mcp-c9-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".blackbird")).unwrap();
        // Legacy store, seq at u64::MAX: named refusal, no panic.
        let legacy = dir.join(".blackbird").join("script_tasks.json");
        std::fs::write(
            &legacy,
            json!({format!("task-script-{}-{}", "a".repeat(12), u64::MAX):
                {"status": "failed", "error": "boom"}})
            .to_string(),
        )
        .unwrap();
        let err = load_script_task_store(&legacy).expect_err("legacy seq MAX must refuse");
        assert!(err.contains("corrupt"), "{err}");
        // Record budget: MAX+1 failed records refuse.
        let mut tasks = serde_json::Map::new();
        for i in 0..=MAX_TASK_STORE_RECORDS {
            tasks.insert(
                format!("task-script-{}-{i}", "a".repeat(12)),
                json!({"status": "failed", "error": "x"}),
            );
        }
        std::fs::write(
            &legacy,
            json!({"version": 1, "next_seq": MAX_TASK_STORE_RECORDS + 1, "tasks": tasks})
                .to_string(),
        )
        .unwrap();
        let err = load_script_task_store(&legacy).expect_err("record budget must refuse");
        assert!(err.contains("record budget"), "{err}");
        std::fs::remove_file(&legacy).unwrap();

        // Script concurrency: fill the running set, next submit
        // refuses naming the budget (no worker spawned).
        let srv = McpServer::new(dir.clone()).unwrap();
        {
            let mut map = srv.script_tasks.lock().unwrap();
            for i in 0..MAX_CONCURRENT_SCRIPT_TASKS {
                map.insert(
                    format!("task-script-{}-{i}", "b".repeat(12)),
                    ScriptTaskRecord::running("b".repeat(64)),
                );
            }
        }
        let call = |name: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
                "params":{"name":name,"arguments":args}})
            .to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };
        let resp = call(
            "script.run",
            json!({"kind": "text", "source": "pub fn main() { 1.0 }"}),
        );
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(err.contains("concurrent-task budget"), "{resp}");
        // Count-cap parity with the CLI budgets.
        for (name, args, needle) in [
            ("cfd.rans_unstructured", json!({"iters": 100_000_000}), "iters"),
            ("multiphysics.fsi", json!({"n_speeds": 100_000_000}), "n_speeds"),
            ("opt.doe_nsga2", json!({"samples": 100_000_000}), "samples"),
            ("opt.doe_nsga2", json!({"generations": 100_000_000}), "generations"),
            ("cad.feature_tree", json!({"pattern_count": 100_000_000}), "pattern_count"),
        ] {
            let resp = call(name, args);
            let err = resp["error"]["message"].as_str().unwrap_or("");
            assert!(
                err.contains(needle),
                "{name} absurd count must refuse naming '{needle}': {resp}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Cycle 6 float persistence: the script-task store carries
    /// floats inside `ScriptOutcome.return_value` and journal
    /// `parameters` (both untyped `Value`s), and the async-LBM
    /// store carries them in `request` (its `result` is already
    /// raw text from cycle 5, kept here as the control).
    /// serde_json's default f64 parser is not correctly rounded
    /// (cycle 5: cd 1.9467321829381485 reloaded 1 ulp low), so an
    /// outcome fetched after a server restart could differ from
    /// the one the script produced. The workspace enables
    /// `float_roundtrip`; this pins both stores bit-exact through
    /// their real files in their current version-1 shapes, which
    /// is also the old-store compatibility proof (no format
    /// change), plus the legacy bare-map script store.
    #[test]
    fn task_stores_round_trip_floats_bit_exactly_across_restart() {
        let dir = std::env::temp_dir().join(format!(
            "bb-mcp-float-persist-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Adversarial + deterministic random finite bit patterns.
        let mut values: Vec<f64> = vec![
            1.9467321829381485,
            0.016267546307702215,
            -6.920632245055456e-06,
            -0.0,
            5e-324,
            f64::MAX,
        ];
        let mut state_bits: u64 = 0x1319_8a2e_0370_7344;
        while values.len() < 2_000 {
            state_bits = state_bits
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = f64::from_bits(state_bits ^ (state_bits >> 29));
            if v.is_finite() {
                values.push(v);
            }
        }

        // --- script_tasks.json (version 1) ---
        let outcome = ScriptOutcome {
            script_sha256: "a".repeat(64),
            scene_hash: Some("b".repeat(64)),
            results_hash: Some("c".repeat(64)),
            elapsed_ms: 7,
            // Cycle 10: genuine host shapes (run id, journal
            // actor/operation) — the tricky floats ride in
            // parameters/return_value.
            run_ids: vec!["run-0123456789-1".to_string()],
            journal_entries: vec![blackbird_core::JournalEntry {
                actor: "rune:aaaaaaaaaaaa".to_string(),
                operation: "scene.set".to_string(),
                parameters: json!({ "alpha": 1.9467321829381485 }),
                resulting_scene_hash: "b".repeat(64),
            }],
            logs: vec!["done".to_string()],
            return_value: json!({ "cd": 1.9467321829381485, "sweep": values }),
        };
        let mut tasks: HashMap<String, ScriptTaskRecord> = HashMap::new();
        tasks.insert(
            "task-script-aaaaaaaaaaaa-0".to_string(),
            ScriptTaskRecord::finished(Ok(outcome)),
        );
        let script_path = dir.join("script_tasks.json");
        persist_script_task_store(&script_path, &tasks, 1).unwrap();
        let (back, next_seq) = load_script_task_store(&script_path).unwrap();
        assert_eq!(next_seq, 1);
        let back = back["task-script-aaaaaaaaaaaa-0"].outcome.as_ref().unwrap();
        assert_eq!(
            back.return_value["cd"].as_f64().unwrap().to_bits(),
            1.9467321829381485_f64.to_bits(),
            "script outcome cd shifted across restart"
        );
        assert_eq!(
            back.journal_entries[0].parameters["alpha"]
                .as_f64()
                .unwrap()
                .to_bits(),
            1.9467321829381485_f64.to_bits()
        );
        let sweep = back.return_value["sweep"].as_array().unwrap();
        assert_eq!(sweep.len(), values.len());
        for (got, want) in sweep.iter().zip(values.iter()) {
            assert_eq!(
                got.as_f64().unwrap().to_bits(),
                want.to_bits(),
                "sweep {want:?} shifted"
            );
        }

        // Legacy bare-map script store (pre-versioning shape) with
        // the same float: still loads, exact, sequence derived.
        let legacy_path = dir.join("script_tasks_legacy.json");
        std::fs::write(&legacy_path, serde_json::to_string_pretty(&tasks).unwrap()).unwrap();
        let (back, next_seq) = load_script_task_store(&legacy_path).unwrap();
        assert_eq!(next_seq, 1);
        assert_eq!(
            back["task-script-aaaaaaaaaaaa-0"]
                .outcome
                .as_ref()
                .unwrap()
                .return_value["cd"]
                .as_f64()
                .unwrap()
                .to_bits(),
            1.9467321829381485_f64.to_bits()
        );

        // --- lbm_external_tasks.json (version 1, control) ---
        // `result` is raw text (cycle 5) and must come back
        // byte-identical; `request` is a `Value` and must come
        // back bit-identical.
        let result_text = json!({ "cd": 1.9467321829381485, "cd_status": "unconverged" }).to_string();
        let mut lbm_tasks: HashMap<String, LbmExternalTaskRecord> = HashMap::new();
        lbm_tasks.insert(
            "task-lbm-external-0".to_string(),
            LbmExternalTaskRecord {
                status: "completed".to_string(),
                request: Some(json!({
                    "tool": "cfd.lbm_external", "grid": [8, 8, 8],
                    "res": 8, "steps": 1, "re": 1.9467321829381485,
                })),
                result: Some(result_text.clone()),
                error: None,
            },
        );
        let lbm_path = dir.join("lbm_external_tasks.json");
        persist_lbm_external_task_store(&lbm_path, &lbm_tasks, 1).unwrap();
        let (back, next_seq) = load_lbm_external_task_store(&lbm_path).unwrap();
        assert_eq!(next_seq, 1);
        let rec = &back["task-lbm-external-0"];
        assert_eq!(rec.result.as_deref(), Some(result_text.as_str()));
        let request = rec.request.as_ref().unwrap();
        assert_eq!(
            request["re"].as_f64().unwrap().to_bits(),
            1.9467321829381485_f64.to_bits(),
            "async LBM request float shifted across restart"
        );
        // The 2_000-float sweep rides in the script outcome
        // above; the LBM request summary shape (cycle 10) has no
        // free-form array field.

        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn vehicle_build_mcp_gate_default_airplane_and_refusals() {
        let dir = std::env::temp_dir().join(format!("bb_mcp_vehicle_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out_rel = dir.to_string_lossy().replace('\\', "/");
        // resolve_project_script_path requires a project-relative path: use a subdir of the project.
        let _ = std::fs::remove_dir_all("target_bb_mcp_gate");
        let rep = mcp_vehicle_build(Path::new("."), "airplane", json!({}), "target_bb_mcp_gate/out", VehicleOutputs { drawing: true, step: false }, &|_| None, &|_| None).unwrap();
        let glb = Path::new("target_bb_mcp_gate/out/model.glb");
        assert!(glb.exists(), "GLB missing");
        let stls: Vec<&std::path::Path> = vec![];
        let _ = stls; let _ = out_rel;
        let parts = rep["parts"].as_array().expect("parts array");
        for part in parts {
            let name = part["name"].as_str().unwrap();
            assert!(Path::new(&format!("target_bb_mcp_gate/out/{name}.stl")).exists(), "{name}.stl missing");
        }
        let span = rep["overall_span_m"].as_f64().expect("span");
        let length = rep["overall_length_m"].as_f64().expect("length");
        let wing_area = rep["wing_area_m2"].as_f64().expect("wing area");
        let all_valid = parts.iter().all(|x| x["valid_for_solver"].as_bool() == Some(true));
        eprintln!("MCP VEHICLE GATE parts={} all_valid={all_valid} span={span:.6} length={length:.6} wing_area={wing_area:.6} aspect={:?}", parts.len(), rep["aspect_ratio"]);
        assert!(all_valid);
        // Default AirplaneParams span is 10 m nominal; winglet tips/dihedral extend measured span slightly.
        assert!((span - 10.0).abs() < 0.06, "span {span}");
        assert!(Path::new("target_bb_mcp_gate/out/drawing.svg").exists());
        // report tool agrees
        let rep2 = mcp_vehicle_report("airplane", json!({}), &|_| None).unwrap();
        assert_eq!(rep2["overall_span_m"], rep["overall_span_m"]);
        // refusal by name: unknown param key
        let e = mcp_vehicle_report("airplane", json!({"wing_spna_m": 9.0}), &|_| None).unwrap_err();
        assert!(e.contains("wing_spna_m") || e.contains("unknown"), "{e}");
        // refusal by name: negative wing span via valid key
        let e2 = mcp_vehicle_build(Path::new("."), "airplane", json!({"wing_span_m": -1.0}), "target_bb_mcp_gate/bad", VehicleOutputs::default(), &|_| None, &|_| None).unwrap_err();
        assert!(e2.contains("wing_span_m"), "{e2}");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all("target_bb_mcp_gate");
    }

    /// Density closure: with a density every part carries mass and
    /// nothing is missing; with none the missing-density naming is
    /// preserved exactly (no guessed density, total stays zero).
    #[test]
    fn vehicle_report_density_closure_fills_mass_and_none_names_missing() {
        let with = mcp_vehicle_report("drone", json!({}), &|_| Some(2700.0))
            .expect("drone report with density must build");
        let mass = with["total_mass_kg"].as_f64().expect("total_mass_kg");
        let expected: f64 = with["parts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["volume_m3"].as_f64().unwrap() * 2700.0)
            .sum();
        eprintln!(
            "drone density report: total_mass_kg={mass:.9} expected={expected:.9} parts={}",
            with["parts"].as_array().unwrap().len()
        );
        assert!(mass.is_finite() && mass > 0.0, "mass {mass}");
        assert!(
            (mass - expected).abs() <= 1e-9 * expected.max(1.0),
            "mass {mass} vs summed part volumes x2700 {expected}"
        );
        assert!(
            with["missing_density"].as_array().unwrap().is_empty(),
            "no part may be missing density: {}",
            with["missing_density"]
        );
        assert!(with["parts"]
            .as_array()
            .unwrap()
            .iter()
            .all(|p| p["mass_kg"].as_f64().is_some_and(|m| m > 0.0)
                && p["density_kg_m3"].as_f64() == Some(2700.0)));

        let without = mcp_vehicle_report("drone", json!({}), &|_| None)
            .expect("drone report without density must build");
        assert_eq!(without["total_mass_kg"].as_f64(), Some(0.0));
        let missing = without["missing_density"].as_array().unwrap();
        assert!(!missing.is_empty(), "missing density must be named");
        assert!(
            missing.iter().any(|m| m.as_str().unwrap_or("").starts_with("body")),
            "body must be named missing: {missing:?}"
        );
        assert!(without["parts"]
            .as_array()
            .unwrap()
            .iter()
            .all(|p| p["mass_kg"].is_null() && p["density_kg_m3"].is_null()));
    }

    /// Handler density args: `densities` (per part) wins over the
    /// global `density_kg_m3`; invalid entries refuse by name.
    #[test]
    fn vehicle_report_handler_density_args_per_part_wins() {
        let dir = std::env::temp_dir().join(format!(
            "bb-mcp-density-args-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"vehicle.report","arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };
        let payload = |resp: &Value| -> Value {
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
        };

        for (args, needles) in [
            (json!({"kind": "drone", "params": {}, "density_kg_m3": -1.0}), vec!["density_kg_m3"]),
            (json!({"kind": "drone", "params": {}, "densities": {"body": 0.0}}), vec!["densities", "body"]),
            (json!({"kind": "drone", "params": {}, "densities": {"body": "heavy"}}), vec!["densities", "body"]),
            (json!({"kind": "drone", "params": {}, "densities": {"nosuchpart": 100.0}}), vec!["densities", "nosuchpart"]),
        ] {
            let resp = call(1, args);
            let err = resp["error"]["message"].as_str().unwrap_or("");
            for needle in needles {
                assert!(err.contains(needle), "error must name {needle}: {resp}");
            }
        }

        let resp = call(
            2,
            json!({"kind": "drone", "params": {}, "density_kg_m3": 1000.0, "densities": {"body": 2700.0}}),
        );
        assert!(resp.get("error").is_none(), "valid density args refused: {resp}");
        let out = payload(&resp);
        let parts = out["parts"].as_array().unwrap();
        let row = |name: &str| parts.iter().find(|p| p["name"] == name).expect(name);
        let body = row("body");
        let arm1 = row("arm_1");
        eprintln!(
            "handler density: body vol={} density={} mass={}; arm_1 density={} mass={}; total={}",
            body["volume_m3"], body["density_kg_m3"], body["mass_kg"],
            arm1["density_kg_m3"], arm1["mass_kg"], out["total_mass_kg"]
        );
        assert_eq!(body["density_kg_m3"].as_f64(), Some(2700.0), "per-part wins: {body}");
        let body_expected = body["volume_m3"].as_f64().unwrap() * 2700.0;
        assert!((body["mass_kg"].as_f64().unwrap() - body_expected).abs() <= 1e-12 * body_expected);
        assert_eq!(arm1["density_kg_m3"].as_f64(), Some(1000.0), "global applies: {arm1}");
        assert!(out["total_mass_kg"].as_f64().unwrap() > 0.0);
        assert!(out["missing_density"].as_array().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Native STEP vehicle build: `step:true` writes model.step via
    /// the native writer (no step_error), and the file reloads with
    /// the native reader at the summed part volume (1% gate).
    #[test]
    fn vehicle_build_native_step_roundtrip_in_tempdir() {
        let dir = std::env::temp_dir().join(format!(
            "bb-mcp-vehicle-step-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rep = mcp_vehicle_build(
            &dir,
            "drone",
            json!({}),
            "out",
            VehicleOutputs { drawing: false, step: true },
            &|_| None,
            &|_| None,
        )
        .expect("drone vehicle build with step must succeed");
        assert_eq!(rep["step"], "model.step", "rep: {rep}");
        assert!(rep.get("step_error").is_none(), "no step_error: {rep}");
        let step_path = dir.join("out").join("model.step");
        assert!(step_path.is_file(), "model.step missing at {}", step_path.display());

        let summed: f64 = rep["parts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["volume_m3"].as_f64().unwrap())
            .sum();
        let mesh = blackbird_cad::load_and_validate_mesh(
            &step_path,
            blackbird_cad::CadUnits::Meters,
        )
        .expect("model.step must reload with the native reader");
        assert!(
            mesh.report.valid_for_solver,
            "model.step must be valid, errors: {:?}",
            mesh.report.errors
        );
        assert!(summed > 0.0, "summed part volume must be positive: {summed}");
        let rel = (mesh.report.volume_m3 - summed).abs() / summed.abs();
        eprintln!(
            "vehicle STEP roundtrip: step_volume={:.9} summed_parts={summed:.9} rel={rel:.3e} triangles={} vertices={}",
            mesh.report.volume_m3, mesh.report.triangle_count, mesh.report.vertex_count
        );
        assert!(rel <= 0.01, "rel volume diff {rel}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// cad.step.export -> cad.step.import round-trip on a 1 m cube
    /// STL written into a temp project root; import refuses a
    /// non-STEP extension by name.
    #[test]
    fn cad_step_export_import_roundtrip_in_tempdir() {
        let dir = std::env::temp_dir().join(format!(
            "bb-mcp-cad-step-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Closed 1 m cube (outward winding), ASCII STL.
        let v = [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ];
        let tris: [[usize; 3]; 12] = [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ];
        let mut stl = String::from("solid cube\n");
        for tri in tris {
            stl.push_str(" facet normal 0 0 0\n  outer loop\n");
            for i in tri {
                stl.push_str(&format!("   vertex {} {} {}\n", v[i][0], v[i][1], v[i][2]));
            }
            stl.push_str("  endloop\n endfacet\n");
        }
        stl.push_str("endsolid cube\n");
        std::fs::write(dir.join("cube.stl"), stl).unwrap();

        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };
        let payload = |resp: &Value| -> Value {
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
        };

        let resp = call(
            1,
            "cad.step.export",
            json!({"path": "cube.stl", "out": "cube.step", "units": "m", "name": "cube"}),
        );
        assert!(resp.get("error").is_none(), "cad.step.export failed: {resp}");
        let exported = payload(&resp);
        eprintln!("cad.step.export: {exported}");
        assert_eq!(exported["step"], "cube.step");
        assert!((exported["volume_m3"].as_f64().unwrap() - 1.0).abs() <= 1e-9);
        assert_eq!(exported["triangles"], 12);
        assert!(exported["vertices"].as_u64().unwrap() > 0);

        let resp = call(2, "cad.step.import", json!({"path": "cube.step"}));
        assert!(resp.get("error").is_none(), "cad.step.import failed: {resp}");
        let imported = payload(&resp);
        eprintln!(
            "cad.step.import: volume={} triangles={} valid={}",
            imported["volume_m3"], imported["triangle_count"], imported["valid_for_solver"]
        );
        assert_eq!(imported["valid_for_solver"], true);
        assert!((imported["volume_m3"].as_f64().unwrap() - 1.0).abs() <= 1e-9);
        assert_eq!(imported["triangle_count"], 12);
        assert_eq!(imported["bbox_max_m"], json!([1.0, 1.0, 1.0]));

        let err = mcp_cad_step_import(&dir, "cube.stl").unwrap_err();
        assert!(err.contains(".step"), "non-STEP import must say so: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

}
