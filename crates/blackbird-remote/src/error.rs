//! Typed errors for the remote-worker protocol and client.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum RemoteError {
    #[error("bundle is invalid: {0}")]
    InvalidBundle(String),
    #[error("bundle path `{path}` is refused: {reason}")]
    BadBundlePath { path: String, reason: String },
    #[error("bundle file `{path}` sha256 mismatch: declared {declared}, actual {actual}")]
    BundleHashMismatch {
        path: String,
        declared: String,
        actual: String,
    },
    #[error("bundle is {size} bytes, over the {limit}-byte cap")]
    BundleTooLarge { size: usize, limit: usize },
    #[error("extension pin mismatch for `{id}`: requested {requested}, worker has {available}")]
    ExtensionPinMismatch {
        id: String,
        requested: String,
        available: String,
    },
    #[error("extension `{id}` pinned by the bundle is not available on the worker: {reason}")]
    ExtensionPinMissing { id: String, reason: String },
    #[error("scene is invalid: {0}")]
    InvalidScene(String),
    #[error("preflight blocker `{code}`: {message}")]
    Preflight { code: String, message: String },
    #[error("token environment variable `{0}` is not set or empty")]
    MissingToken(String),
    #[error("request to `{url}` failed: {message}")]
    Http { url: String, message: String },
    #[error("worker answered HTTP {status} for `{url}`: {message}")]
    HttpStatus {
        status: u16,
        url: String,
        message: String,
    },
    #[error("worker authentication failed (HTTP {status}) for `{url}`: {message}")]
    Unauthorized {
        status: u16,
        url: String,
        message: String,
    },
    #[error("job `{job_id}` failed: {message}")]
    JobFailed { job_id: String, message: String },
    #[error("job `{job_id}` was cancelled: {message}")]
    JobCancelled { job_id: String, message: String },
    #[error("job `{job_id}` is still {status}")]
    JobPending { job_id: String, status: String },
    #[error("job `{job_id}` timed out after {timeout_s} s (last status {status})")]
    Timeout {
        job_id: String,
        status: String,
        timeout_s: u64,
    },
    #[error("result verification refused: results hash mismatch (receipt {expected}, recomputed {actual}); {quarantine}")]
    ResultsHashMismatch {
        expected: String,
        actual: String,
        quarantine: String,
    },
    #[error("result verification refused: artifact `{path}` sha256 mismatch (declared {expected}, actual {actual}); {quarantine}")]
    ArtifactHashMismatch {
        path: String,
        expected: String,
        actual: String,
        quarantine: String,
    },
    #[error("result bundle from worker is malformed: {0}")]
    BadResultBundle(String),
    #[error("io error: {0}")]
    Io(String),
    #[error("notebook generation failed: {0}")]
    Notebook(String),
}

impl From<std::io::Error> for RemoteError {
    fn from(e: std::io::Error) -> Self {
        RemoteError::Io(e.to_string())
    }
}
