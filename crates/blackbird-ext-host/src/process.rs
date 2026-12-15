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
//!
//! # Limits: JSON lines, and one stated line budget
//!
//! This backend has **no binary bulk channel**. Arrays cross as JSON numbers
//! on one line, and a request or response line is capped at
//! [`PROCESS_MAX_LINE_BYTES`] (16 MiB, roughly 0.8 million `f64` values as
//! text). A request past the budget is refused before it is written; a child
//! that writes a longer line is refused naming the budget instead of growing
//! the host without bound. A model that needs more data than one line holds
//! should take a file path in its arguments and read the array itself.
//!
//! # Timeout, cancellation and death
//!
//! A call waits for its answer in [`CANCEL_POLL_INTERVAL`] slices and checks
//! the [`CancelToken`](blackbird_core::CancelToken) each slice. A call cancelled **before** the request is
//! written is refused without touching the child; a call cancelled while
//! waiting for the answer kills the child, refuses the call, and every later
//! call is refused because the child is gone. A child that stays silent past
//! the call timeout (`PROCESS_CALL_TIMEOUT`, unless an embedder overrode it
//! with [`ProcessBackend::with_call_timeout`]) is killed the same way.
//! Dropping the backend kills the child as well (`shutdown` is called by
//! `unload`; `Drop` covers every other path).

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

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

/// Largest single request or response line this backend admits, in bytes.
///
/// The protocol is one JSON object per line; there is no binary bulk file
/// channel. 16 MiB holds roughly 0.8 million `f64` values as JSON text. A
/// request past this is refused before it is written, and a child that writes
/// a longer line is refused naming the budget — `BufRead::lines()` had no
/// bound, so a child that never wrote a newline could grow the host until it
/// was killed by the system.
pub const PROCESS_MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

/// How often a waiting call checks its [`CancelToken`].
pub const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(20);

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
    call_timeout: Duration,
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
            call_timeout: PROCESS_CALL_TIMEOUT,
        })
    }

    /// Replaces the per-call timeout.
    ///
    /// The shipped value is [`PROCESS_CALL_TIMEOUT`]; a test (or an embedder
    /// with its own policy) sets a shorter one so the timeout path is exercised
    /// in milliseconds instead of two minutes.
    pub fn with_call_timeout(mut self, timeout: Duration) -> Self {
        self.call_timeout = timeout;
        self
    }

    /// Kills the child, closes its stdin and records why, so the call that
    /// provoked this and every later call are refused.
    fn kill_child(&mut self, reason: &str) {
        self.stdin = None;
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.dead = Some(reason.to_string());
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

impl Drop for ProcessBackend {
    fn drop(&mut self) {
        // A backend dropped without an explicit `shutdown` (a test scope, a
        // failed load in a caller that holds one directly) must not leave the
        // child running with its pipes open.
        self.shutdown();
    }
}

/// Reads response lines from the child, refusing any line past
/// [`PROCESS_MAX_LINE_BYTES`] rather than buffering it without bound.
fn spawn_reader<R: Read + Send + 'static>(stdout: R) -> Receiver<Result<String, String>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut buf: Vec<u8> = Vec::new();
        loop {
            buf.clear();
            // Read at most the budget plus CR/LF. `read_until` on a `Take`
            // returns what it has when the limit is reached without a
            // delimiter, so a child that never writes a newline stops here.
            let limit = (PROCESS_MAX_LINE_BYTES + 2) as u64;
            let n = match reader.by_ref().take(limit).read_until(b'\n', &mut buf) {
                Ok(n) => n,
                Err(e) => {
                    let _ = tx.send(Err(e.to_string()));
                    return;
                }
            };
            if n == 0 {
                return; // EOF: the child closed its stdout
            }
            let had_newline = buf.last() == Some(&b'\n');
            if had_newline {
                buf.pop();
                if buf.last() == Some(&b'\r') {
                    buf.pop();
                }
            }
            if !had_newline || buf.len() > PROCESS_MAX_LINE_BYTES {
                let _ = tx.send(Err(format!(
                    "the child's response line is {n} bytes or longer, past the \
                     {PROCESS_MAX_LINE_BYTES} byte line budget (`PROCESS_MAX_LINE_BYTES`): \
                     this backend speaks one JSON object per line, so keep a response under \
                     the budget or split the work into several calls"
                )));
                return;
            }
            let line = String::from_utf8_lossy(&buf).into_owned();
            if tx.send(Ok(line)).is_err() {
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
        if line.len() > PROCESS_MAX_LINE_BYTES {
            return Err(self.refuse(&format!(
                "the request is {} bytes, past the {PROCESS_MAX_LINE_BYTES} byte line budget \
                 (`PROCESS_MAX_LINE_BYTES`): this backend passes arguments as one JSON line \
                 and has no binary bulk channel, so write the array to a file the child reads \
                 by path or split the call",
                line.len()
            )));
        }
        let Some(stdin) = self.stdin.as_mut() else {
            return Err(self.refuse("the child's stdin is closed"));
        };
        if let Err(e) = stdin.write_all(line.as_bytes()).and_then(|_| stdin.flush()) {
            self.dead = Some(format!("writing the request failed: {e}"));
            return Err(self.refuse(&format!("writing the request failed: {e}")));
        }
        let deadline = Instant::now() + self.call_timeout;
        let answer = loop {
            let now = Instant::now();
            if now >= deadline {
                let seconds = self.call_timeout.as_secs_f64();
                self.kill_child(&format!("no answer within {seconds} s"));
                return Err(self.refuse(&format!(
                    "no answer within {seconds} s, so the child was killed: a model that takes \
                     longer than that is not answering a command-line call"
                )));
            }
            match self.lines.recv_timeout((deadline - now).min(CANCEL_POLL_INTERVAL)) {
                Ok(Ok(text)) => break text,
                Ok(Err(e)) => {
                    self.dead = Some(format!("reading the answer failed: {e}"));
                    return Err(self.refuse(&format!("reading the answer failed: {e}")));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if ctx.cancelled() {
                        self.kill_child("cancelled while waiting for the answer");
                        return Err(self.refuse(
                            "cancelled while waiting for the answer, so the child was killed",
                        ));
                    }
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
                        "the child closed its stdout without answering{status}"
                    )));
                }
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

    /// Positive control for the bounded reader: an ordinary CRLF-terminated
    /// line is trimmed and delivered, and EOF closes the channel.
    #[test]
    fn the_line_reader_trims_crlf_and_reports_eof_as_a_closed_pipe() {
        let rx = spawn_reader(std::io::Cursor::new(
            b"{\"id\":1,\"ok\":true}\r\n{\"id\":2}\n".to_vec(),
        ));
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap(),
            r#"{"id":1,"ok":true}"#
        );
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap(),
            r#"{"id":2}"#
        );
        assert!(
            matches!(
                rx.recv_timeout(Duration::from_secs(5)),
                Err(mpsc::RecvTimeoutError::Disconnected)
            ),
            "EOF is what tells `invoke` the child is gone"
        );
    }

    /// Gate (P1-4): a response line past `PROCESS_MAX_LINE_BYTES` is refused
    /// naming the budget, and the reader stops instead of buffering the rest.
    ///
    /// A synthetic reader stands in for the child's stdout, so the gate needs
    /// no child process; the child-side version is in `mods_gates`.
    #[test]
    fn a_response_line_past_the_budget_is_refused_by_name() {
        let mut huge = vec![b'x'; PROCESS_MAX_LINE_BYTES + 16];
        huge.push(b'\n');
        let rx = spawn_reader(std::io::Cursor::new(huge));
        let first = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the reader answers");
        let err = first.expect_err("an oversize line must be refused");
        assert!(err.contains("PROCESS_MAX_LINE_BYTES"), "{err}");
        assert!(err.contains(&PROCESS_MAX_LINE_BYTES.to_string()), "{err}");
        assert!(err.contains("line budget"), "{err}");
        assert!(
            matches!(
                rx.recv_timeout(Duration::from_secs(10)),
                Err(mpsc::RecvTimeoutError::Disconnected)
            ),
            "the reader must stop after refusing the line"
        );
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
