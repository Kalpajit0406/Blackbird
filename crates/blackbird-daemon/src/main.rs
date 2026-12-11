//! `blackbird-d`: the headless daemon binary the systemd unit names.
//!
//! The crate was library-only, so `deploy/systemd/blackbird-d.service` pointed an
//! `ExecStart` at a binary no build produced. This is that binary.
//!
//! Two transports over the same [`PersistentJobQueue`]:
//!
//! - **stdio JSON-RPC** (the default): one JSON object per line on stdin, one
//!   reply per line on stdout. The method names match the MCP server's job
//!   tools, so a client that speaks one can speak the other: `jobs.submit`,
//!   `jobs.get`, `jobs.results`, `jobs.cancel`, `health`.
//! - **HTTP** (`--listen [addr]`): the blocking REST server already in the
//!   library, on `DaemonConfig::bind_addr` unless an address is given.
//!
//! State lives in `--state` (default `<project>/daemon-jobs.json`) and job
//! scratch under `<project>/daemon`. Nothing is written to the working
//! directory unless the caller asks for it.

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;

use blackbird_core::CaseScene;
use blackbird_daemon::{DaemonConfig, DaemonRestServer, PersistentJobQueue};
use serde_json::{Value, json};

fn usage() -> &'static str {
    "blackbird-d: headless job daemon\n\
     \n\
     usage: blackbird-d [--project DIR] [--state FILE] [--listen [ADDR]]\n\
     \n\
       --project DIR    project root for scene-relative paths (default: cwd)\n\
       --state FILE     job database (default: DIR/daemon-jobs.json)\n\
       --listen [ADDR]  serve the REST API instead of stdio JSON-RPC\n\
                        (default address: the daemon's own 127.0.0.1:7840)\n\
       --help           this text\n"
}

fn main() {
    let mut project = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut state: Option<PathBuf> = None;
    let mut listen: Option<String> = None;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                print!("{}", usage());
                return;
            }
            "--project" => {
                i += 1;
                match args.get(i) {
                    Some(p) => project = PathBuf::from(p),
                    None => fail("--project needs a directory"),
                }
            }
            "--state" => {
                i += 1;
                match args.get(i) {
                    Some(p) => state = Some(PathBuf::from(p)),
                    None => fail("--state needs a file path"),
                }
            }
            "--listen" => {
                // Optional address: take the next argument unless it is a flag.
                if let Some(next) = args.get(i + 1) {
                    if !next.starts_with("--") {
                        listen = Some(next.clone());
                        i += 1;
                    } else {
                        listen = Some(DaemonConfig::default().bind_addr.to_string());
                    }
                } else {
                    listen = Some(DaemonConfig::default().bind_addr.to_string());
                }
            }
            other => fail(&format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    let state_path = state.unwrap_or_else(|| project.join("daemon-jobs.json"));
    let queue = match PersistentJobQueue::open(state_path.clone(), project.clone()) {
        Ok(q) => Arc::new(q),
        Err(e) => fail(&format!(
            "cannot open the job database at {}: {e}",
            state_path.display()
        )),
    };

    match listen {
        Some(addr) => {
            let server = match DaemonRestServer::bind(queue, &addr) {
                Ok(s) => s,
                Err(e) => fail(&format!("cannot bind {addr}: {e}")),
            };
            eprintln!(
                "blackbird-d listening on http://{} (jobs: {})",
                server.local_addr(),
                state_path.display()
            );
            server.serve_forever();
        }
        None => {
            eprintln!(
                "blackbird-d ready on stdio JSON-RPC (jobs: {})",
                state_path.display()
            );
            serve_stdio(queue);
        }
    }
}

fn fail(message: &str) -> ! {
    eprintln!("blackbird-d: {message}");
    eprintln!("\n{}", usage());
    std::process::exit(2);
}

/// One JSON-RPC reply. Errors carry the code a JSON-RPC client expects.
fn reply(id: Value, result: Result<Value, String>) -> Value {
    match result {
        Ok(value) => json!({ "jsonrpc": "2.0", "id": id, "result": value }),
        Err(message) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32000, "message": message },
        }),
    }
}

fn serve_stdio(queue: Arc<PersistentJobQueue>) {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let request: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let out = reply(Value::Null, Err(format!("invalid JSON: {e}")));
                let _ = writeln!(stdout, "{out}");
                let _ = stdout.flush();
                continue;
            }
        };
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        let method = request
            .get("method")
            .and_then(|m| m.as_str())
            .unwrap_or_default()
            .to_string();
        let params = request.get("params").cloned().unwrap_or(Value::Null);
        let handled = handle(&queue, &method, &params);
        let out = reply(id, handled);
        let _ = writeln!(stdout, "{out}");
        let _ = stdout.flush();
    }
}

fn handle(queue: &PersistentJobQueue, method: &str, params: &Value) -> Result<Value, String> {
    let job_id = |params: &Value| -> Result<String, String> {
        params
            .get("job_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| "params.job_id is required".to_string())
    };
    match method {
        // Liveness, and a statement of what this daemon can do.
        "health" => Ok(json!({
            "status": "ok",
            "methods": ["health", "jobs.submit", "jobs.get", "jobs.results", "jobs.cancel"],
        })),
        "jobs.submit" => {
            let scene_value = params
                .get("scene")
                .ok_or_else(|| "params.scene is required".to_string())?;
            let scene: CaseScene = serde_json::from_value(scene_value.clone())
                .map_err(|e| format!("params.scene is not a case scene: {e}"))?;
            let force = params.get("force").and_then(|v| v.as_bool()).unwrap_or(false);
            let job_id = queue
                .submit(scene, force)
                .map_err(|e| e.to_string())?;
            Ok(json!({ "job_id": job_id }))
        }
        "jobs.get" => {
            let id = job_id(params)?;
            let rec = queue.get(&id).map_err(|e| e.to_string())?;
            serde_json::to_value(&rec).map_err(|e| e.to_string())
        }
        "jobs.results" => {
            let id = job_id(params)?;
            let rec = queue.get(&id).map_err(|e| e.to_string())?;
            Ok(match rec.results {
                Some(results) => json!({ "status": format!("{:?}", rec.status).to_lowercase(), "results": results }),
                None => json!({
                    "status": format!("{:?}", rec.status).to_lowercase(),
                    "results": Value::Null,
                    "error": rec.error,
                }),
            })
        }
        "jobs.cancel" => {
            let id = job_id(params)?;
            let cancelled = queue.cancel(&id).map_err(|e| e.to_string())?;
            let status = queue.get(&id).map(|r| format!("{:?}", r.status)).unwrap_or_default();
            Ok(json!({ "cancelled": cancelled, "status": status.to_lowercase() }))
        }
        other => Err(format!(
            "unknown method '{other}'; the methods are health, jobs.submit, jobs.get, jobs.results, jobs.cancel"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_health_method_lists_the_protocol_it_speaks() {
        let dir = std::env::temp_dir().join("blackbird_d_health_test");
        std::fs::create_dir_all(&dir).unwrap();
        let queue = PersistentJobQueue::open(dir.join("jobs.json"), dir.clone()).unwrap();
        let v = handle(&queue, "health", &Value::Null).unwrap();
        assert_eq!(v["status"], "ok");
        assert!(v["methods"].as_array().unwrap().len() >= 4);
        // An unknown method names the ones that exist instead of a bare error.
        let err = handle(&queue, "jobs.nope", &Value::Null).unwrap_err();
        assert!(err.contains("jobs.submit"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
