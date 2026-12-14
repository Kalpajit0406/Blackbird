//! The `process` backend: a child program speaking
//! `blackbird-ext-proc/1` JSON Lines on stdio.
//!
//! One request line in, one response line out:
//!
//! ```text
//! {"id":1,"capability":"user.py.thing","args":{...}}\n
//! {"id":1,"ok":true,"result":{...}}\n
//! ```
//!
//! # Why it exists
//!
//! Every other backend is either Rust-shaped (native, wasm) or limited to
//! data (declarative). A `process` extension can be written in Python, Julia,
//! MATLAB or anything else that can read a line and write one back, which is
//! the difference between "port your model to Rust" and "wrap the model you
//! already have". It is also the only backend where a crash is contained by
//! the operating system rather than by a guard: a segfaulting child costs one
//! call.
//!
//! # Isolation is not a security boundary
//!
//! A child process runs with the user's own permissions. This backend is
//! **less** isolated than `wasm` or `rune` — it can open any file the user
//! can. It is offered because the alternative for that user is not to run
//! the model at all, and the manifest still cannot delete a capability. A
//! deployment that needs confinement should run the child under its own
//! sandbox; nothing here pretends to provide one.
//!
//! # A dead child is refused, not retried
//!
//! A read that returns EOF is a dead child, and every later call reports
//! that with the exit status. Silently respawning would hide a model that
//! crashes on the input, which is exactly the case an operator needs to see.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use blackbird_ext_abi::{BackendKind, ExtensionManifest};
use serde::{Deserialize, Serialize};

use crate::registry::{ExtensionBackend, InvokeContext};
use crate::ExtHostError;

/// How long one call may take before the host stops waiting.
///
/// A child that has not answered in two minutes is not solving anything a
/// user is watching; it is stuck. The child is killed and the call refused,
/// which is the only way to stop a blocking pipe read.
pub const PROCESS_CALL_TIMEOUT: Duration = Duration::from_secs(120);

/// The protocol tag a child may print as its first line to announce itself.
pub const PROCESS_PROTOCOL: &str = "blackbird-ext-proc/1";

#[derive(Debug, Serialize)]
struct Request<'a> {
    id: u64,
    capability: &'a str,
    args: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct Response {
    #[serde(default)]
    id: u64,
    #[serde(default)]
    ok: bool,
    #[serde(default)]
    result: serde_json::Value,
    #[serde(default)]
    error: Option<String>,
}

/// A running child.
pub struct ProcessBackend {
    ext_id: String,
    command: PathBuf,
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<Result<String, String>>,
    next_id: u64,
    dead: Option<String>,
}

impl std::fmt::Debug for ProcessBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProcessBackend")
            .field("ext_id", &self.ext_id)
            .field("command", &self.command.display().to_string())
            .field("dead", &self.dead)
            .finish_non_exhaustive()
    }
}

impl ProcessBackend {
    pub fn start(
        manifest: &ExtensionManifest,
        entry: &Path,
        dir: &Path,
    ) -> Result<Self, ExtHostError> {
        let bad = |reason: String| ExtHostError::Backend {
            id: manifest.id.clone(),
            backend: "process".to_string(),
            reason,
        };
        let mut child = Command::new(entry)
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| bad(format!("could not start `{}`: {e}", entry.display())))?;
        let stdin = child.stdin.take();
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| bad("the child has no stdout pipe".to_string()))?;
        let lines = spawn_reader(stdout);
        Ok(Self {
            ext_id: manifest.id.clone(),
            command: entry.to_path_buf(),
            child,
            stdin,
            lines,
            next_id: 1,
            dead: None,
        })
    }

    fn refuse(&self, detail: &str) -> ExtHostError {
        ExtHostError::Invoke {
            address: self.ext_id.clone(),
            reason: format!(
                "the `process` extension `{}` ({}): {detail}",
                self.ext_id,
                self.command.display()
            ),
        }
    }
}

fn spawn_reader(stdout: ChildStdout) -> Receiver<Result<String, String>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines() {
            let message = line.map_err(|e| e.to_string());
            if tx.send(message).is_err() {
                return;
            }
        }
    });
    rx
}

impl ExtensionBackend for ProcessBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Process
    }

    fn invoke(
        &mut self,
        capability: &str,
        args_json: &[u8],
        ctx: &mut InvokeContext<'_>,
    ) -> Result<Vec<u8>, ExtHostError> {
        if let Some(reason) = &self.dead {
            return Err(self.refuse(&format!("the child is gone: {reason}")));
        }
        if ctx.cancelled() {
            return Err(self.refuse("cancelled before the request was written"));
        }
        let args: serde_json::Value = if args_json.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::from_slice(args_json).map_err(|e| self.refuse(&format!(
                "the arguments are not JSON, and this backend passes arguments as JSON: {e}"
            )))?
        };
        let id = self.next_id;
        self.next_id += 1;
        let request = Request {
            id,
            capability,
            args,
        };
        let mut line = serde_json::to_string(&request)
            .map_err(|e| self.refuse(&format!("could not encode the request: {e}")))?;
        line.push('\n');
        let Some(stdin) = self.stdin.as_mut() else {
            return Err(self.refuse("the child's stdin is closed"));
        };
        if let Err(e) = stdin.write_all(line.as_bytes()).and_then(|_| stdin.flush()) {
            self.dead = Some(format!("writing the request failed: {e}"));
            return Err(self.refuse(&format!("writing the request failed: {e}")));
        }
        let answer = match self.lines.recv_timeout(PROCESS_CALL_TIMEOUT) {
            Ok(Ok(text)) => text,
            Ok(Err(e)) => {
                self.dead = Some(format!("reading the answer failed: {e}"));
                return Err(self.refuse(&format!("reading the answer failed: {e}")));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = self.child.kill();
                self.dead = Some(format!(
                    "no answer within {} s",
                    PROCESS_CALL_TIMEOUT.as_secs()
                ));
                return Err(self.refuse(&format!(
                    "no answer within {} s, so the child was killed: a model that takes longer \
                     than that is not answering a command-line call",
                    PROCESS_CALL_TIMEOUT.as_secs()
                )));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let status = self
                    .child
                    .try_wait()
                    .ok()
                    .flatten()
                    .map(|s| format!(" (exit status {s})"))
                    .unwrap_or_default();
                self.dead = Some(format!("the child closed its stdout{status}"));
                return Err(self.refuse(&format!(
                    "the child closed its stdout without answering{}",
                    status
                )));
            }
        };
        let answer = answer.trim();
        if answer.is_empty() {
            return Err(self.refuse("the child wrote an empty line"));
        }
        let response: Response = serde_json::from_str(answer).map_err(|e| {
            self.refuse(&format!(
                "the child's line is not a `{PROCESS_PROTOCOL}` response: {e} (line: {answer})"
            ))
        })?;
        if response.id != id {
            return Err(self.refuse(&format!(
                "the child answered request {} to request {id}: responses must carry the id \
                 they answer, or two concurrent calls cannot be told apart",
                response.id
            )));
        }
        if !response.ok {
            return Err(self.refuse(
                response
                    .error
                    .as_deref()
                    .unwrap_or("the child answered `ok: false` with no `error`"),
            ));
        }
        serde_json::to_vec(&response.result)
            .map_err(|e| self.refuse(&format!("could not re-encode the result: {e}")))
    }

    fn shutdown(&mut self) {
        self.stdin = None;
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_program_is_refused_by_path() {
        let dir = std::env::temp_dir().join(format!("bb-proc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = ExtensionManifest {
            schema_version: blackbird_ext_abi::EXT_SCHEMA_VERSION.to_string(),
            abi_version: blackbird_ext_abi::EXT_ABI_VERSION,
            id: "user.py".to_string(),
            name: "Py".to_string(),
            version: "0.1.0".to_string(),
            description: None,
            backend: BackendKind::Process,
            entry: Some("does-not-exist.exe".to_string()),
            capabilities: Vec::new(),
            memory_budget_mb: None,
            vram_budget_mb: None,
            files: Vec::new(),
            license: None,
            authors: Vec::new(),
        };
        let err = ProcessBackend::start(&manifest, &dir.join("does-not-exist.exe"), &dir)
            .unwrap_err()
            .to_string();
        assert!(err.contains("could not start"), "{err}");
        assert!(err.contains("does-not-exist.exe"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_response_line_parses_and_a_wrong_id_is_detectable() {
        let ok: Response =
            serde_json::from_str(r#"{"id":7,"ok":true,"result":{"cl":0.44}}"#).unwrap();
        assert!(ok.ok);
        assert_eq!(ok.id, 7);
        assert_eq!(ok.result["cl"], 0.44);
        let bad: Response = serde_json::from_str(r#"{"id":8,"ok":false,"error":"no"}"#).unwrap();
        assert!(!bad.ok);
        assert_eq!(bad.error.as_deref(), Some("no"));
        // The id is what makes two concurrent calls distinguishable.
        assert_ne!(ok.id, bad.id);
    }
}
