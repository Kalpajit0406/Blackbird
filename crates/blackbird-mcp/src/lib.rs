//! MCP server (`blackbird-mcp`) tool handlers for Phase 1.5 Rune scripting.
//! Thin adapter over `blackbird-script` & `blackbird-daemon`; enforces project path scoping.

use std::path::{Component, Path, PathBuf};

use blackbird_daemon::DaemonConfig;
use blackbird_script::{AdmissionReport, ScriptConfig, ScriptOutcome, check_script, run_script};
use serde::{Deserialize, Serialize};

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

/// Resolves a project-relative script path, rejecting `..` escapes and absolute paths.
pub fn resolve_project_script_path(project_root: &Path, rel: &str) -> Result<PathBuf, String> {
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(format!("absolute path '{rel}' rejected"));
    }
    for c in p.components() {
        if matches!(c, Component::ParentDir | Component::Prefix(_) | Component::RootDir) {
            return Err(format!("path '{rel}' escapes project directory"));
        }
    }
    Ok(project_root.join(p))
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

/// MCP `script.check` handler: admission check only (no execution).
pub fn mcp_script_check(
    project_root: &Path,
    input: &ScriptSourceInput,
) -> Result<AdmissionReport, String> {
    let source = load_source(project_root, input)?;
    check_script(&source).map_err(|e| e.to_string())
}

/// MCP `script.run` handler: validates, checks `DaemonConfig.scripts.enabled`,
/// and dispatches a task-based background run returning `task_id` immediately.
pub fn mcp_script_run(
    daemon_cfg: &DaemonConfig,
    project_root: &Path,
    input: &ScriptSourceInput,
    seed: u64,
) -> Result<(ScriptTaskSubmission, std::thread::JoinHandle<Result<ScriptOutcome, String>>), String> {
    if !daemon_cfg.scripts.enabled {
        return Err("scripting is disabled in daemon config (scripts.enabled = false)".to_string());
    }
    let source = load_source(project_root, input)?;
    let report = check_script(&source).map_err(|e| e.to_string())?;
    let task_id = format!("task-script-{}", &report.script_sha256[..12]);
    let cfg = ScriptConfig {
        instruction_budget: daemon_cfg.scripts.default_instruction_budget,
        wall_clock_timeout_ms: daemon_cfg.scripts.default_timeout_ms,
        seed,
        project_root: project_root.to_path_buf(),
        ..Default::default()
    };
    let handle = std::thread::spawn(move || run_script(&source, None, &cfg).map_err(|e| e.to_string()));
    Ok((
        ScriptTaskSubmission {
            task_id,
            status: "submitted".to_string(),
            script_sha256: report.script_sha256,
        },
        handle,
    ))
}
