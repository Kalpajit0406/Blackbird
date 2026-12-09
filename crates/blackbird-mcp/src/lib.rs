//! MCP server (`blackbird-mcp`) serving stdio JSON-RPC for:
//! - `run.submit`, `run.status`, `run.results`, `run.cancel` (via `PersistentJobQueue`)
//! - `script.run`, `script.check` (via `blackbird-script`, path-scoped)

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use blackbird_core::CaseScene;
use blackbird_daemon::{DaemonConfig, PersistentJobQueue};
use blackbird_script::{AdmissionReport, ScriptConfig, ScriptOutcome, check_script, run_script};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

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

/// Resolves a project-relative path, rejecting `..` escapes and absolute paths.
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

pub fn mcp_script_check(
    project_root: &Path,
    input: &ScriptSourceInput,
) -> Result<AdmissionReport, String> {
    let source = load_source(project_root, input)?;
    check_script(&source).map_err(|e| e.to_string())
}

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

/// Stateful MCP JSON-RPC dispatcher for stdio transport.
pub struct McpServer {
    pub project_root: PathBuf,
    pub daemon_cfg: DaemonConfig,
    pub queue: PersistentJobQueue,
    pub script_tasks: Arc<Mutex<HashMap<String, Result<ScriptOutcome, String>>>>,
}

impl McpServer {
    pub fn new(project_root: PathBuf) -> Result<Self, String> {
        let state_file = project_root.join(".blackbird").join("jobs.json");
        let queue = PersistentJobQueue::open(state_file, project_root.clone())
            .map_err(|e| e.to_string())?;
        Ok(Self {
            project_root,
            daemon_cfg: DaemonConfig::default(),
            queue,
            script_tasks: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    pub fn handle_jsonrpc_line(&self, line: &str) -> Option<Value> {
        let req: Value = serde_json::from_str(line).ok()?;
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2026-07-28",
                "serverInfo": { "name": "blackbird-mcp", "version": env!("CARGO_PKG_VERSION") },
                "capabilities": { "tools": {} }
            })),
            "tools/list" => Ok(json!({
                "tools": [
                    { "name": "run.submit", "description": "Submit a scene JSON to the persistent daemon queue (returns task_id immediately)" },
                    { "name": "run.status", "description": "Poll run status by task_id" },
                    { "name": "run.results", "description": "Fetch completed run receipt & results by task_id" },
                    { "name": "run.cancel", "description": "Cancel a queued/running job by task_id" },
                    { "name": "script.check", "description": "Admission-check a Rune script without executing it" },
                    { "name": "script.run", "description": "Submit a Rune script as an async task" }
                ]
            })),
            "tools/call" => self.call_tool(&params),
            _ => Err(format!("unknown method '{method}'")),
        };

        let id = id?;
        Some(match result {
            Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
            Err(msg) => json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32000, "message": msg } }),
        })
    }

    fn call_tool(&self, params: &Value) -> Result<Value, String> {
        let name = params.get("name").and_then(|n| n.as_str()).ok_or("missing tool name")?;
        let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
        match name {
            "run.submit" => {
                let scene_val = args.get("scene").cloned().ok_or("missing 'scene' argument")?;
                let scene: CaseScene = serde_json::from_value(scene_val).map_err(|e| e.to_string())?;
                let task_id = self.queue.submit(scene, false).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({ "task_id": task_id, "status": "submitted" }).to_string() }] }))
            }
            "run.status" => {
                let task_id = args.get("task_id").and_then(|s| s.as_str()).ok_or("missing 'task_id'")?;
                let rec = self.queue.get(task_id).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({ "task_id": rec.job_id, "status": rec.status, "progress": rec.progress }).to_string() }] }))
            }
            "run.results" => {
                let task_id = args.get("task_id").and_then(|s| s.as_str()).ok_or("missing 'task_id'")?;
                let rec = self.queue.get(task_id).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({ "receipt": rec.receipt, "results": rec.results }).to_string() }] }))
            }
            "run.cancel" => {
                let task_id = args.get("task_id").and_then(|s| s.as_str()).ok_or("missing 'task_id'")?;
                let cancelled = self.queue.cancel(task_id).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({ "cancelled": cancelled }).to_string() }] }))
            }
            "script.check" => {
                let input: ScriptSourceInput = serde_json::from_value(args).map_err(|e| e.to_string())?;
                let rep = mcp_script_check(&self.project_root, &input)?;
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&rep).unwrap() }] }))
            }
            "script.run" => {
                let seed = args.get("seed").and_then(|s| s.as_u64()).unwrap_or(0);
                let input: ScriptSourceInput = serde_json::from_value(args).map_err(|e| e.to_string())?;
                let (sub, handle) = mcp_script_run(&self.daemon_cfg, &self.project_root, &input, seed)?;
                let tid = sub.task_id.clone();
                let tasks = self.script_tasks.clone();
                std::thread::spawn(move || {
                    if let Ok(res) = handle.join() {
                        tasks.lock().unwrap().insert(tid, res);
                    }
                });
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&sub).unwrap() }] }))
            }
            other => Err(format!("unknown tool '{other}'")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_server_submits_and_polls_run_to_completion() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let init = srv.handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#).unwrap();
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
            let st_json: Value = serde_json::from_str(st["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
            if st_json["status"] == "completed" {
                completed = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(completed);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
