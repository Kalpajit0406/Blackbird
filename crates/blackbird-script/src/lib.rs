//! Sandboxed Rune scripting layer for Project Blackbird (Phase 1.5).
//!
//! Architecture:
//! - Scripts drive `blackbird-core`, `blackbird-solvers`, and `blackbird-data` through a vetted
//!   `rune::Module` surface (`scene`, `run`, `sweep`, `data`, `log`, `math`).
//! - No `std::fs`, `std::process`, `std::net`, env, or raw GPU/WGSL access is exposed.
//! - `std::io::print` / `println` / `dbg` are not installed either: the host is built with
//!   `Context::with_config(false)`, so a script cannot write to stdout behind the JSON contract.
//!   Use `log::info` / `log::warn`, which are captured in `ScriptOutcome.logs`.
//! - Instruction budget, Rune-heap memory limit, and wall-clock timeout are enforced by the host.
//!
//! # Sandbox limits, stated plainly
//!
//! Rust cannot kill a running thread. When the wall-clock timeout fires, `run_script` returns
//! `ScriptError::Timeout` and drops the host handle, but the worker thread keeps running until its
//! next VM instruction budget check (which is bounded by `instruction_budget`) or until it returns.
//! A timed-out script therefore cannot corrupt state or block the caller, but it can consume CPU
//! briefly after the timeout. Native functions that call long solves also cannot be interrupted
//! mid-call; the deadline is only checked between them.

pub mod host;
pub mod module;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use blackbird_core::scene::sha256_hex;
use blackbird_core::{CaseScene, JournalEntry};
use rune::termcolor::{ColorChoice, StandardStream};
use rune::{Context, Diagnostics, Source, Sources, Vm};
use serde::{Deserialize, Serialize};

pub use host::{ScriptConfig, ScriptError, ScriptHostState};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdmissionReport {
    pub valid: bool,
    pub script_sha256: String,
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptOutcome {
    pub script_sha256: String,
    pub scene_hash: Option<String>,
    pub results_hash: Option<String>,
    pub elapsed_ms: u128,
    pub run_ids: Vec<String>,
    pub journal_entries: Vec<JournalEntry>,
    pub logs: Vec<String>,
    pub return_value: serde_json::Value,
}

fn build_context(host: host::SharedHost) -> Result<Context, ScriptError> {
    // `false` = do not install `std::io::print/println/dbg`. Results go to stdout as JSON only,
    // and scripts log through `log::info` / `log::warn` instead.
    let mut context = Context::with_config(false)
        .map_err(|e| ScriptError::Runtime(format!("failed to create Rune context: {e}")))?;
    let modules = module::build_blackbird_modules(host)
        .map_err(|e| ScriptError::Runtime(format!("failed to build Blackbird Rune modules: {e}")))?;
    for m in modules {
        context
            .install(m)
            .map_err(|e| ScriptError::Runtime(format!("failed to install Rune module: {e}")))?;
    }
    Ok(context)
}

/// Formats a Rune script using Rune 0.14.2's built-in formatter.
pub fn format_script(source: &str) -> Result<String, ScriptError> {
    let mut sources = Sources::new();
    sources
        .insert(Source::memory(source).map_err(|e| ScriptError::Runtime(e.to_string()))?)
        .map_err(|e| ScriptError::Runtime(e.to_string()))?;
    let mut diagnostics = Diagnostics::new();
    let formatted = rune::fmt::prepare(&sources)
        .with_diagnostics(&mut diagnostics)
        .format()
        .map_err(|e| ScriptError::AdmissionFailed(format!("format failed: {e}")))?;
    let (_, out) = formatted
        .into_iter()
        .next()
        .ok_or_else(|| ScriptError::Runtime("formatter produced no output".to_string()))?;
    Ok(out.to_string())
}

/// Admission check: parses and compiles `source` against the vetted Blackbird context
/// WITHOUT executing it. Fails on syntax errors or unexposed modules (e.g., `std::fs`).
pub fn check_script(source: &str) -> Result<AdmissionReport, ScriptError> {
    let script_sha256 = sha256_hex(source.as_bytes());
    let dummy_host = Arc::new(Mutex::new(ScriptHostState::new(
        ScriptConfig::default(),
        script_sha256.clone(),
        None,
    )));
    let context = build_context(dummy_host)?;

    let mut sources = Sources::new();
    sources
        .insert(Source::memory(source).map_err(|e| ScriptError::AdmissionFailed(e.to_string()))?)
        .map_err(|e| ScriptError::AdmissionFailed(e.to_string()))?;

    let mut diagnostics = Diagnostics::new();
    let result = rune::prepare(&mut sources)
        .with_context(&context)
        .with_diagnostics(&mut diagnostics)
        .build();

    let mut diag_msgs = Vec::new();
    if diagnostics.has_error() || result.is_err() {
        let mut buf = Vec::new();
        {
            let mut writer = rune::termcolor::NoColor::new(&mut buf);
            let _ = diagnostics.emit(&mut writer, &sources);
        }
        let text = String::from_utf8_lossy(&buf).trim().to_string();
        if !text.is_empty() {
            diag_msgs.push(text);
        } else if let Err(e) = &result {
            diag_msgs.push(e.to_string());
        }
        return Err(ScriptError::AdmissionFailed(diag_msgs.join("\n")));
    }

    Ok(AdmissionReport {
        valid: true,
        script_sha256,
        diagnostics: diag_msgs,
    })
}

/// Runs `main()` of a Rune script inside an isolated worker thread with instruction budget
/// and wall-clock timeout enforcement.
pub fn run_script(
    source: &str,
    initial_scene: Option<CaseScene>,
    cfg: &ScriptConfig,
) -> Result<ScriptOutcome, ScriptError> {
    let t0 = Instant::now();
    let script_sha256 = sha256_hex(source.as_bytes());
    let host = Arc::new(Mutex::new(ScriptHostState::new(
        cfg.clone(),
        script_sha256.clone(),
        initial_scene,
    )));
    let context = build_context(host.clone())?;

    let mut sources = Sources::new();
    sources
        .insert(Source::memory(source).map_err(|e| ScriptError::AdmissionFailed(e.to_string()))?)
        .map_err(|e| ScriptError::AdmissionFailed(e.to_string()))?;

    let mut diagnostics = Diagnostics::new();
    let unit = rune::prepare(&mut sources)
        .with_context(&context)
        .with_diagnostics(&mut diagnostics)
        .build()
        .map_err(|e| {
            let mut out = StandardStream::stderr(ColorChoice::Never);
            let _ = diagnostics.emit(&mut out, &sources);
            ScriptError::AdmissionFailed(e.to_string())
        })?;

    if diagnostics.has_error() {
        return Err(ScriptError::AdmissionFailed(
            "compilation produced diagnostics errors".to_string(),
        ));
    }

    let runtime = Arc::new(
        context
            .runtime()
            .map_err(|e| ScriptError::Runtime(e.to_string()))?,
    );
    let unit = Arc::new(unit);
    let budget_limit = cfg.instruction_budget;
    let memory_limit = cfg.memory_limit_bytes;
    let timeout_ms = cfg.wall_clock_timeout_ms;

    let (tx, rx) = std::sync::mpsc::channel::<Result<serde_json::Value, ScriptError>>();
    std::thread::spawn(move || {
        let mut vm = Vm::new(runtime, unit);
        // Two independent Rune limits: per-instruction budget and the Rune-heap memory cap.
        // Both are real VM-level wrappers, not host bookkeeping.
        let call_res = rune::runtime::budget::with(
            budget_limit,
            rune::alloc::limit::with(memory_limit, || vm.call(["main"], ())),
        )
        .call();
        let mapped = match call_res {
            Ok(val) => Ok(serde_json::to_value(&val).unwrap_or(serde_json::Value::Null)),
            Err(vm_err) => {
                let msg = vm_err.to_string();
                if msg.contains("Halted") || msg.contains("limited") || msg.contains("budget") {
                    Err(ScriptError::BudgetExceeded {
                        limit_kind: "instruction_budget".to_string(),
                        limit: budget_limit.to_string(),
                    })
                } else if msg.contains("memory") || msg.contains("allocat") {
                    Err(ScriptError::BudgetExceeded {
                        limit_kind: "memory_limit_bytes".to_string(),
                        limit: memory_limit.to_string(),
                    })
                } else if msg.contains("wall-clock timeout") {
                    Err(ScriptError::Timeout { timeout_ms })
                } else {
                    Err(ScriptError::Runtime(msg))
                }
            }
        };
        let _ = tx.send(mapped);
    });

    let ret_val = rx
        .recv_timeout(Duration::from_millis(timeout_ms))
        .map_err(|_| ScriptError::Timeout { timeout_ms })??;

    let guard = host
        .lock()
        .map_err(|e| ScriptError::Runtime(e.to_string()))?;
    let scene_hash = guard
        .active_scene
        .as_ref()
        .and_then(|s| s.canonical_hash().ok());

    Ok(ScriptOutcome {
        script_sha256,
        scene_hash,
        results_hash: guard.last_results_hash.clone(),
        elapsed_ms: t0.elapsed().as_millis(),
        run_ids: guard.run_order.clone(),
        journal_entries: guard.journal.clone(),
        logs: guard.logs.clone(),
        return_value: ret_val,
    })
}
