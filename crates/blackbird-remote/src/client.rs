//! Client for the remote-worker protocol.
//!
//! The bearer token comes from a caller-supplied value (in the CLI, the
//! value of an environment variable named by `--token-env`). It is sent
//! only in the `Authorization` header and never appears in a URL, an error
//! message, or a log line.
//!
//! Every result bundle is verified locally before it is presented as
//! valid: the receipt's `results_hash` is recomputed from the results and
//! every artifact's SHA-256 is checked against the bytes that arrived. A
//! mismatch quarantines the raw bundle beside the requested output path
//! and fails loudly, naming the file and both hashes.

use std::path::Path;
use std::time::Duration;

use blackbird_core::scene::sha256_hex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bundle::{
    Artifact, CaseBundle, ResultBundle, ARTIFACT_RECEIPT, ARTIFACT_RESULTS,
};
use crate::error::RemoteError;

/// Default environment variable name holding the bearer token.
pub const DEFAULT_TOKEN_ENV: &str = "BLACKBIRD_TOKEN";

pub struct WorkerClient {
    pub base_url: String,
    agent: ureq::Agent,
    token: String,
}

/// Resolves a token from the named environment variable.
///
/// The error names the variable and the remedy, never a value.
pub fn token_from_env(env_name: &str) -> Result<String, RemoteError> {
    match std::env::var(env_name) {
        Ok(v) if !v.trim().is_empty() => Ok(v.trim().to_string()),
        _ => Err(RemoteError::MissingToken(env_name.to_string())),
    }
}

impl WorkerClient {
    pub fn new(base_url: impl Into<String>, token: impl Into<String>) -> Self {
        let cfg = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(120)))
            .http_status_as_error(false)
            .build();
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            agent: ureq::Agent::new_with_config(cfg),
            token: token.into(),
        }
    }

    /// Builds a client whose token is read from `env_name`. The variable is
    /// never echoed in an error.
    pub fn from_env(base_url: impl Into<String>, env_name: &str) -> Result<Self, RemoteError> {
        let token = token_from_env(env_name)?;
        Ok(Self::new(base_url, token))
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    fn auth_header(&self) -> String {
        format!("Bearer {}", self.token)
    }

    fn handle(
        &self,
        url: &str,
        resp: Result<ureq::http::Response<ureq::Body>, ureq::Error>,
    ) -> Result<(u16, String), RemoteError> {
        let mut resp = resp.map_err(|e| RemoteError::Http {
            url: url.to_string(),
            message: e.to_string(),
        })?;
        let status = resp.status().as_u16();
        let body = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| RemoteError::Http {
                url: url.to_string(),
                message: e.to_string(),
            })?;
        if status == 401 || status == 403 {
            let message = error_message(&body);
            return Err(RemoteError::Unauthorized {
                status,
                url: url.to_string(),
                message,
            });
        }
        Ok((status, body))
    }

    /// `GET /health` (no authentication).
    pub fn health(&self) -> Result<Value, RemoteError> {
        let url = self.url("/health");
        let (status, body) = self.handle(&url, self.agent.get(&url).call())?;
        if !(200..300).contains(&status) {
            return Err(RemoteError::HttpStatus {
                status,
                url,
                message: error_message(&body),
            });
        }
        serde_json::from_str(&body).map_err(|e| RemoteError::Http {
            url,
            message: format!("health response is not JSON: {e}"),
        })
    }

    /// `GET /jobs`.
    pub fn jobs(&self) -> Result<Value, RemoteError> {
        let url = self.url("/jobs");
        let (status, body) = self.handle(
            &url,
            self.agent
                .get(&url)
                .header("Authorization", &self.auth_header())
                .call(),
        )?;
        if !(200..300).contains(&status) {
            return Err(RemoteError::HttpStatus {
                status,
                url,
                message: error_message(&body),
            });
        }
        serde_json::from_str(&body).map_err(|e| RemoteError::Http {
            url,
            message: format!("jobs response is not JSON: {e}"),
        })
    }

    /// `POST /jobs`. Returns the worker-assigned `job_id`.
    pub fn submit(&self, bundle: &CaseBundle) -> Result<String, RemoteError> {
        let url = self.url("/jobs");
        let (status, body) = self.handle(
            &url,
            self.agent
                .post(&url)
                .header("Authorization", &self.auth_header())
                .send_json(bundle),
        )?;
        if status != 201 {
            let message = error_message(&body);
            if status == 409 {
                return Err(RemoteError::InvalidBundle(message));
            }
            return Err(RemoteError::HttpStatus {
                status,
                url,
                message,
            });
        }
        let value: Value = serde_json::from_str(&body).map_err(|e| RemoteError::Http {
            url,
            message: format!("submit response is not JSON: {e}"),
        })?;
        value
            .get("job_id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| RemoteError::BadResultBundle("submit response has no job_id".to_string()))
    }

    /// `GET /jobs/<id>`.
    pub fn status(&self, job_id: &str) -> Result<Value, RemoteError> {
        let url = self.url(&format!("/jobs/{job_id}"));
        let (status, body) = self.handle(
            &url,
            self.agent
                .get(&url)
                .header("Authorization", &self.auth_header())
                .call(),
        )?;
        if !(200..300).contains(&status) {
            return Err(RemoteError::HttpStatus {
                status,
                url,
                message: error_message(&body),
            });
        }
        serde_json::from_str(&body).map_err(|e| RemoteError::Http {
            url,
            message: format!("status response is not JSON: {e}"),
        })
    }

    /// `POST /jobs/<id>/cancel`.
    pub fn cancel(&self, job_id: &str) -> Result<Value, RemoteError> {
        let url = self.url(&format!("/jobs/{job_id}/cancel"));
        let (status, body) = self.handle(
            &url,
            self.agent
                .post(&url)
                .header("Authorization", &self.auth_header())
                .send_json(serde_json::json!({})),
        )?;
        if !(200..300).contains(&status) {
            return Err(RemoteError::HttpStatus {
                status,
                url,
                message: error_message(&body),
            });
        }
        serde_json::from_str(&body).map_err(|e| RemoteError::Http {
            url,
            message: format!("cancel response is not JSON: {e}"),
        })
    }

    /// `GET /jobs/<id>/result`. Returns `JobPending` while the job is not
    /// finished, `JobFailed` / `JobCancelled` when it ended without a
    /// result.
    pub fn result(&self, job_id: &str) -> Result<(ResultBundle, String), RemoteError> {
        let url = self.url(&format!("/jobs/{job_id}/result"));
        let (status, body) = self.handle(
            &url,
            self.agent
                .get(&url)
                .header("Authorization", &self.auth_header())
                .call(),
        )?;
        match status {
            200 => {
                let bundle: ResultBundle =
                    serde_json::from_str(&body).map_err(|e| RemoteError::BadResultBundle(
                        format!("result bundle is malformed: {e}"),
                    ))?;
                Ok((bundle, body))
            }
            202 => {
                let v: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                Err(RemoteError::JobPending {
                    job_id: job_id.to_string(),
                    status: v
                        .get("status")
                        .and_then(Value::as_str)
                        .unwrap_or("running")
                        .to_string(),
                })
            }
            409 => {
                let v: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                let state = v
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("failed");
                let message = v
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("no detail")
                    .to_string();
                if state == "cancelled" {
                    Err(RemoteError::JobCancelled {
                        job_id: job_id.to_string(),
                        message,
                    })
                } else {
                    Err(RemoteError::JobFailed {
                        job_id: job_id.to_string(),
                        message,
                    })
                }
            }
            other => Err(RemoteError::HttpStatus {
                status: other,
                url,
                message: error_message(&body),
            }),
        }
    }
}

fn error_message(body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<Value>(body) {
        let code = v.get("code").and_then(Value::as_str);
        let err = v.get("error").and_then(Value::as_str);
        match (code, err) {
            (Some(c), Some(e)) => return format!("{c}: {e}"),
            (None, Some(e)) => return e.to_string(),
            _ => {}
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        "empty response body".to_string()
    } else {
        trimmed.chars().take(300).collect()
    }
}

/// One artifact's verification outcome.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactCheck {
    pub path: String,
    pub sha256: String,
    pub bytes: usize,
    pub ok: bool,
}

/// What local verification proved about a returned bundle.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VerificationReport {
    pub verified: bool,
    pub results_hash: String,
    pub artifacts: Vec<ArtifactCheck>,
}

/// Recomputes the results hash the way `build_receipt` hashed it: the
/// results object with its `results_hash` key (added after hashing)
/// removed.
pub fn recompute_results_hash(results: &Value) -> Result<String, RemoteError> {
    let mut hashed = results.clone();
    if let Some(obj) = hashed.as_object_mut() {
        obj.remove("results_hash");
    }
    let bytes = serde_json::to_vec(&hashed)
        .map_err(|e| RemoteError::BadResultBundle(format!("results do not serialize: {e}")))?;
    Ok(sha256_hex(&bytes))
}

/// Verifies a returned result bundle and, on failure, writes the raw JSON
/// to `quarantine_path` so a rejected result is preserved and clearly named
/// instead of being presented as valid.
pub fn verify_result_bundle(
    bundle: &ResultBundle,
    raw_json: &str,
    quarantine_path: &Path,
) -> Result<VerificationReport, RemoteError> {
    let quarantine = |err: RemoteError| -> RemoteError {
        if let Some(parent) = quarantine_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(quarantine_path, raw_json);
        err
    };

    // 1. Receipt's results_hash against the results object.
    let recomputed = match recompute_results_hash(&bundle.results) {
        Ok(h) => h,
        Err(e) => return Err(quarantine(e)),
    };
    if recomputed != bundle.receipt.results_hash {
        return Err(quarantine(RemoteError::ResultsHashMismatch {
            expected: bundle.receipt.results_hash.clone(),
            actual: recomputed,
            quarantine: quarantine_path.display().to_string(),
        }));
    }
    if let Some(stated) = bundle.results.get("results_hash").and_then(Value::as_str) {
        if stated != bundle.receipt.results_hash {
            return Err(quarantine(RemoteError::ResultsHashMismatch {
                expected: bundle.receipt.results_hash.clone(),
                actual: stated.to_string(),
                quarantine: quarantine_path.display().to_string(),
            }));
        }
    }

    // 2. Every artifact's SHA-256 against the bytes that arrived.
    let mut checks = Vec::with_capacity(bundle.artifacts.len());
    let mut decoded: Vec<(String, Vec<u8>)> = Vec::with_capacity(bundle.artifacts.len());
    for artifact in &bundle.artifacts {
        let bytes = match decode_artifact(artifact) {
            Ok(b) => b,
            Err(e) => return Err(quarantine(e)),
        };
        let actual = sha256_hex(&bytes);
        let ok = actual == artifact.sha256;
        checks.push(ArtifactCheck {
            path: artifact.path.clone(),
            sha256: artifact.sha256.clone(),
            bytes: bytes.len(),
            ok,
        });
        if !ok {
            return Err(quarantine(RemoteError::ArtifactHashMismatch {
                path: artifact.path.clone(),
                expected: artifact.sha256.clone(),
                actual,
                quarantine: quarantine_path.display().to_string(),
            }));
        }
        decoded.push((artifact.path.clone(), bytes));
    }

    // 3. The standard artifacts must agree with the envelope they came in:
    // a self-consistent `results.json` carrying different numbers would
    // still pass the envelope check above.
    for (path, bytes) in &decoded {
        let parsed: Value = match serde_json::from_slice(bytes) {
            Ok(v) => v,
            Err(e) => {
                return Err(quarantine(RemoteError::BadResultBundle(format!(
                    "artifact `{path}` is not valid JSON: {e}"
                ))))
            }
        };
        if path == ARTIFACT_RESULTS && parsed != bundle.results {
            return Err(quarantine(RemoteError::BadResultBundle(format!(
                "artifact `{path}` does not match the bundle's results object; {path} was not \
                 what the receipt hashed"
            ))));
        }
        if path == ARTIFACT_RECEIPT {
            let receipt: blackbird_core::RunReceipt = match serde_json::from_value(parsed) {
                Ok(r) => r,
                Err(e) => {
                    return Err(quarantine(RemoteError::BadResultBundle(format!(
                        "artifact `{path}` is not a RunReceipt: {e}"
                    ))))
                }
            };
            if receipt.results_hash != bundle.receipt.results_hash
                || receipt.scene_hash != bundle.receipt.scene_hash
            {
                return Err(quarantine(RemoteError::BadResultBundle(format!(
                    "artifact `{path}` carries a different receipt than the bundle envelope"
                ))));
            }
        }
    }
    let has_receipt = decoded.iter().any(|(p, _)| p == ARTIFACT_RECEIPT);
    let has_results = decoded.iter().any(|(p, _)| p == ARTIFACT_RESULTS);
    if !has_receipt || !has_results {
        return Err(quarantine(RemoteError::BadResultBundle(
            "result bundle is missing its standard `receipt.json` / `results.json` artifacts"
                .to_string(),
        )));
    }

    Ok(VerificationReport {
        verified: true,
        results_hash: bundle.receipt.results_hash.clone(),
        artifacts: checks,
    })
}

fn decode_artifact(artifact: &Artifact) -> Result<Vec<u8>, RemoteError> {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD
        .decode(artifact.content_base64.as_bytes())
        .map_err(|e| {
            RemoteError::BadResultBundle(format!(
                "artifact `{}` is not valid base64: {e}",
                artifact.path
            ))
        })
}
