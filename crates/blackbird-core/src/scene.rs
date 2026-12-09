//! Versioned scene JSON, canonical SHA-256 hashing, run receipts, and .jsonl journal.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::atmosphere::AtmosphereCondition;

pub const CURRENT_SCHEMA_VERSION: &str = "0.1.0";

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported future schema_version '{0}' (max supported '{CURRENT_SCHEMA_VERSION}')")]
    UnknownFutureVersion(String),
    #[error("missing schema_version field")]
    MissingSchemaVersion,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AirfoilSource {
    Naca4 { code: String },
    UiucDat { path: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OperatingPoint {
    pub angle_of_attack_deg: f64,
    pub reynolds_number: f64,
    #[serde(default)]
    pub mach: f64,
    #[serde(default = "default_ncrit")]
    pub n_crit: f64,
}

fn default_ncrit() -> f64 {
    9.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CaseScene {
    pub schema_version: String,
    pub case_name: String,
    #[serde(default)]
    pub seed: u64,
    pub airfoil: AirfoilSource,
    pub operating_point: OperatingPoint,
    #[serde(default)]
    pub atmosphere: AtmosphereCondition,
}

impl CaseScene {
    /// Parses a scene JSON string, migrating known older versions and rejecting unknown future ones.
    pub fn from_json_str(raw: &str) -> Result<Self, SceneError> {
        let mut val: serde_json::Value = serde_json::from_str(raw)?;
        let version = val
            .get("schema_version")
            .and_then(|v| v.as_str())
            .ok_or(SceneError::MissingSchemaVersion)?
            .to_string();

        match version.as_str() {
            "0.1.0" => {}
            "0.0.1" => {
                if let Some(obj) = val.as_object_mut() {
                    obj.insert(
                        "schema_version".to_string(),
                        serde_json::Value::String(CURRENT_SCHEMA_VERSION.to_string()),
                    );
                }
            }
            other => return Err(SceneError::UnknownFutureVersion(other.to_string())),
        }

        Ok(serde_json::from_value(val)?)
    }

    /// Canonical SHA-256 hex digest of the serialized scene.
    pub fn canonical_hash(&self) -> Result<String, SceneError> {
        let bytes = serde_json::to_vec(self)?;
        Ok(sha256_hex(&bytes))
    }
}

/// Computes lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest.as_slice() {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeadlineCoefficients {
    pub cl: f64,
    pub cd: f64,
    pub cm: f64,
    pub attached_flow: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunReceipt {
    pub run_id: String,
    pub scene_hash: String,
    pub solver_version: String,
    pub seed: u64,
    pub host_gpu: String,
    pub status: String,
    pub results_hash: String,
    pub headline_coefficients: HeadlineCoefficients,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalEntry {
    pub actor: String,
    pub operation: String,
    pub parameters: serde_json::Value,
    pub resulting_scene_hash: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_rejects_future_version_and_hashes_deterministically() {
        let future = r#"{"schema_version":"9.9.9","case_name":"x","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0}}"#;
        assert!(matches!(
            CaseScene::from_json_str(future),
            Err(SceneError::UnknownFutureVersion(_))
        ));

        let valid = r#"{"schema_version":"0.1.0","case_name":"naca0012","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0}}"#;
        let s1 = CaseScene::from_json_str(valid).unwrap();
        let s2 = CaseScene::from_json_str(valid).unwrap();
        assert_eq!(s1.canonical_hash().unwrap(), s2.canonical_hash().unwrap());
    }
}
