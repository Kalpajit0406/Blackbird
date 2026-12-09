//! Versioned material database loader (`materials/*.json`).
//! Never invents missing properties: fails loudly when a requested
//! material or property block is absent.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MATERIAL_SCHEMA_VERSION: &str = "0.1.0";

#[derive(Debug, Error)]
pub enum MaterialError {
    #[error("I/O error reading material '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("material JSON parse error in '{path}': {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("unsupported material schema_version '{0}' (supported: {MATERIAL_SCHEMA_VERSION})")]
    UnsupportedSchemaVersion(String),
    #[error("unknown material '{name}' (searched in '{dir}')")]
    NotFound { name: String, dir: String },
    #[error("material '{name}' is missing required property block '{property}'")]
    MissingProperty { name: String, property: &'static str },
    #[error("material '{name}' has invalid property '{property}': {reason}")]
    InvalidProperty {
        name: String,
        property: &'static str,
        reason: String,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct IsotropicElastic {
    pub e_pa: f64,
    pub nu: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct OrthotropicElastic {
    pub e1_pa: f64,
    pub e2_pa: f64,
    pub g12_pa: f64,
    pub nu12: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct IsotropicStrength {
    pub yield_pa: f64,
    pub ultimate_pa: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct OrthotropicStrength {
    pub xt_pa: f64,
    pub xc_pa: f64,
    pub yt_pa: f64,
    pub yc_pa: f64,
    pub s12_pa: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ThermalProperties {
    pub alpha_per_k: f64,
    pub k_w_mk: f64,
    pub cp_j_kgk: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct SnPoint {
    pub cycles: f64,
    pub stress_amplitude_pa: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MaterialRecord {
    pub schema_version: String,
    pub name: String,
    pub category: String,
    pub source: String,
    pub rho_kg_m3: f64,
    #[serde(default)]
    pub elastic: Option<IsotropicElastic>,
    #[serde(default)]
    pub orthotropic_elastic: Option<OrthotropicElastic>,
    #[serde(default)]
    pub strength: Option<IsotropicStrength>,
    #[serde(default)]
    pub orthotropic_strength: Option<OrthotropicStrength>,
    #[serde(default)]
    pub thermal: Option<ThermalProperties>,
    #[serde(default)]
    pub sn_curve: Option<Vec<SnPoint>>,
}

impl MaterialRecord {
    pub fn from_json_str(raw: &str, path_label: &str) -> Result<Self, MaterialError> {
        let rec: Self = serde_json::from_str(raw).map_err(|source| MaterialError::Json {
            path: path_label.to_string(),
            source,
        })?;
        if rec.schema_version != MATERIAL_SCHEMA_VERSION {
            return Err(MaterialError::UnsupportedSchemaVersion(rec.schema_version));
        }
        if !rec.rho_kg_m3.is_finite() || rec.rho_kg_m3 <= 0.0 {
            return Err(MaterialError::InvalidProperty {
                name: rec.name,
                property: "rho_kg_m3",
                reason: "must be finite and positive".to_string(),
            });
        }
        Ok(rec)
    }

    pub fn load_from_file(path: &Path) -> Result<Self, MaterialError> {
        let raw = std::fs::read_to_string(path).map_err(|source| MaterialError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_str(&raw, &path.display().to_string())
    }

    pub fn require_isotropic_elastic(&self) -> Result<IsotropicElastic, MaterialError> {
        let el = self.elastic.ok_or_else(|| MaterialError::MissingProperty {
            name: self.name.clone(),
            property: "elastic",
        })?;
        if !el.e_pa.is_finite() || el.e_pa <= 0.0 || !el.nu.is_finite() || el.nu <= -1.0 || el.nu >= 0.5 {
            return Err(MaterialError::InvalidProperty {
                name: self.name.clone(),
                property: "elastic",
                reason: format!("invalid E={} or nu={}", el.e_pa, el.nu),
            });
        }
        Ok(el)
    }

    pub fn require_strength(&self) -> Result<IsotropicStrength, MaterialError> {
        self.strength.ok_or_else(|| MaterialError::MissingProperty {
            name: self.name.clone(),
            property: "strength",
        })
    }

    pub fn require_thermal(&self) -> Result<ThermalProperties, MaterialError> {
        self.thermal.ok_or_else(|| MaterialError::MissingProperty {
            name: self.name.clone(),
            property: "thermal",
        })
    }

    pub fn require_orthotropic_elastic(&self) -> Result<OrthotropicElastic, MaterialError> {
        self.orthotropic_elastic
            .ok_or_else(|| MaterialError::MissingProperty {
                name: self.name.clone(),
                property: "orthotropic_elastic",
            })
    }

    pub fn require_orthotropic_strength(&self) -> Result<OrthotropicStrength, MaterialError> {
        self.orthotropic_strength
            .ok_or_else(|| MaterialError::MissingProperty {
                name: self.name.clone(),
                property: "orthotropic_strength",
            })
    }

    pub fn require_sn_curve(&self) -> Result<&[SnPoint], MaterialError> {
        let pts = self
            .sn_curve
            .as_deref()
            .ok_or_else(|| MaterialError::MissingProperty {
                name: self.name.clone(),
                property: "sn_curve",
            })?;
        if pts.is_empty() {
            return Err(MaterialError::InvalidProperty {
                name: self.name.clone(),
                property: "sn_curve",
                reason: "must contain at least one point".to_string(),
            });
        }
        Ok(pts)
    }
}

fn normalize_key(s: &str) -> String {
    s.trim()
        .to_ascii_lowercase()
        .replace([' ', '-'], "_")
}

/// Resolves a material by name or file stem from `materials_dir` (defaults to `"materials"`).
pub fn load_material(name: &str, materials_dir: Option<&Path>) -> Result<MaterialRecord, MaterialError> {
    let dir = materials_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("materials"));
    let target_key = normalize_key(name);

    let direct = dir.join(format!("{target_key}.json"));
    if direct.exists() {
        return MaterialRecord::load_from_file(&direct);
    }

    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("json") {
                if let Ok(rec) = MaterialRecord::load_from_file(&p) {
                    if normalize_key(&rec.name) == target_key {
                        return Ok(rec);
                    }
                }
            }
        }
    }

    Err(MaterialError::NotFound {
        name: name.to_string(),
        dir: dir.display().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace_materials_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("materials")
    }

    #[test]
    fn loads_all_six_baseline_materials_with_sources() {
        let dir = workspace_materials_dir();
        for name in [
            "Al 7075-T6",
            "Al 6061-T6",
            "Steel 4340",
            "Steel 4130",
            "Ti-6Al-4V",
            "CFRP Unidirectional",
        ] {
            let mat = load_material(name, Some(&dir)).expect("baseline material must load");
            assert!(!mat.source.trim().is_empty(), "{name} must cite a source");
        }
    }

    #[test]
    fn fails_loudly_on_unknown_material_and_missing_block() {
        let dir = workspace_materials_dir();
        let err = load_material("unobtanium", Some(&dir)).unwrap_err();
        assert!(matches!(err, MaterialError::NotFound { .. }));

        let cfrp = load_material("cfrp_ud", Some(&dir)).unwrap();
        let err_iso = cfrp.require_isotropic_elastic().unwrap_err();
        assert!(matches!(err_iso, MaterialError::MissingProperty { .. }));
    }

    #[test]
    fn rejects_unknown_future_schema_version() {
        let raw = r#"{"schema_version":"9.9.0","name":"X","category":"metal","source":"test","rho_kg_m3":1000.0}"#;
        let err = MaterialRecord::from_json_str(raw, "inline").unwrap_err();
        assert!(matches!(err, MaterialError::UnsupportedSchemaVersion(_)));
    }
}
