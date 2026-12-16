//! Case bundles: what a client submits to a remote worker.
//!
//! A bundle carries the scene JSON, every file the scene references
//! (UIUC airfoil `.dat`, a RANS `.msh`), the extension pins the scene
//! relies on, the solver choice, and the resource request. Every file is
//! hash-pinned; every path is validated before anything is written to
//! disk, so a bundle can never place a file outside its job sandbox.

use std::path::{Component, Path};

use base64::Engine as _;
use blackbird_core::scene::{sha256_hex, RunReceipt};
use blackbird_core::{AirfoilSource, CaseScene, SolverChoice};
use serde::{Deserialize, Serialize};

use crate::error::RemoteError;

pub const BUNDLE_SCHEMA_VERSION: &str = "0.1.0";

/// Default decoded-size cap for one submitted bundle (64 MiB). Configurable
/// per worker through `WorkerConfig::max_bundle_bytes`.
pub const DEFAULT_MAX_BUNDLE_BYTES: usize = 64 * 1024 * 1024;

/// The sealed governor ceiling from `blackbird-core`; a bundle may ask for
/// less than this, never more.
pub const MAX_VRAM_BUDGET_MB: u32 = 5_000;

/// One file carried in a bundle. `path` is always forward-slash relative.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BundleFile {
    pub path: String,
    pub sha256: String,
    pub content_base64: String,
}

/// An extension the bundle requires, by id and manifest SHA-256.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BundleExtensionPin {
    pub id: String,
    pub sha256: String,
}

/// What the job asks of the worker. `vram_budget_mb` is checked against
/// the sealed 5,000 MB ceiling before any solve.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ResourceRequest {
    #[serde(default)]
    pub gpu: bool,
    #[serde(default = "default_vram_budget_mb")]
    pub vram_budget_mb: u32,
}

fn default_vram_budget_mb() -> u32 {
    MAX_VRAM_BUDGET_MB
}

impl Default for ResourceRequest {
    fn default() -> Self {
        Self {
            gpu: false,
            vram_budget_mb: MAX_VRAM_BUDGET_MB,
        }
    }
}

impl ResourceRequest {
    pub fn validate(&self) -> Result<(), RemoteError> {
        if self.vram_budget_mb == 0 {
            return Err(RemoteError::InvalidBundle(
                "resource.vram_budget_mb must be at least 1 MB".to_string(),
            ));
        }
        if self.vram_budget_mb > MAX_VRAM_BUDGET_MB {
            return Err(RemoteError::InvalidBundle(format!(
                "resource.vram_budget_mb {} is above the sealed {MAX_VRAM_BUDGET_MB} MB ceiling",
                self.vram_budget_mb
            )));
        }
        Ok(())
    }
}

/// The complete request body of `POST /jobs`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CaseBundle {
    pub schema_version: String,
    pub case_name: String,
    /// The scene JSON exactly as the client read it.
    pub scene_json: String,
    /// `CaseScene::canonical_hash()` as computed by the client; the worker
    /// recomputes it and refuses a mismatch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene_hash: Option<String>,
    /// `SolverChoice::name()` of the scene; the worker refuses a mismatch.
    pub solver: String,
    #[serde(default)]
    pub files: Vec<BundleFile>,
    #[serde(default)]
    pub extension_pins: Vec<BundleExtensionPin>,
    #[serde(default)]
    pub resource: ResourceRequest,
}

/// One output file of a completed job, hash-pinned like a bundle file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    pub path: String,
    pub sha256: String,
    pub content_base64: String,
}

impl Artifact {
    pub fn from_bytes(path: &str, bytes: &[u8]) -> Self {
        Self {
            path: path.to_string(),
            sha256: sha256_hex(bytes),
            content_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
        }
    }

    pub fn decode(&self) -> Result<Vec<u8>, RemoteError> {
        base64::engine::general_purpose::STANDARD
            .decode(self.content_base64.as_bytes())
            .map_err(|e| {
                RemoteError::BadResultBundle(format!(
                    "artifact `{}` is not valid base64: {e}",
                    self.path
                ))
            })
    }
}

/// File names the worker puts in every result bundle.
pub const ARTIFACT_RECEIPT: &str = "receipt.json";
pub const ARTIFACT_RESULTS: &str = "results.json";

/// The body of `GET /jobs/<id>/result` once the job is done.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResultBundle {
    pub job_id: String,
    pub receipt: RunReceipt,
    pub results: serde_json::Value,
    pub artifacts: Vec<Artifact>,
}

/// Builds the standard artifacts (`receipt.json`, `results.json`) for a
/// finished run.
pub fn build_artifacts(
    receipt: &RunReceipt,
    results: &serde_json::Value,
) -> Result<Vec<Artifact>, RemoteError> {
    let receipt_bytes = serde_json::to_vec_pretty(receipt)
        .map_err(|e| RemoteError::BadResultBundle(format!("receipt does not serialize: {e}")))?;
    let results_bytes = serde_json::to_vec_pretty(results)
        .map_err(|e| RemoteError::BadResultBundle(format!("results do not serialize: {e}")))?;
    Ok(vec![
        Artifact::from_bytes(ARTIFACT_RECEIPT, &receipt_bytes),
        Artifact::from_bytes(ARTIFACT_RESULTS, &results_bytes),
    ])
}

/// Validates one relative bundle path.
///
/// Refuses, by name: an empty path, NUL bytes, backslashes, an absolute
/// path, a drive prefix, and any `.` or `..` segment. The check is
/// deliberately stricter than "it does not escape today": bundles are
/// written to disk unmodified only when every segment is a plain name.
pub fn validate_bundle_path(path: &str) -> Result<(), RemoteError> {
    let refuse = |reason: &str| {
        Err(RemoteError::BadBundlePath {
            path: path.to_string(),
            reason: reason.to_string(),
        })
    };
    if path.is_empty() {
        return refuse("path is empty");
    }
    if path.contains('\0') {
        return refuse("path contains a NUL byte");
    }
    if path.contains('\\') {
        return refuse("path contains a backslash; bundle paths are forward-slash relative");
    }
    if path.starts_with('/') {
        return refuse("path is absolute");
    }
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' {
        return refuse("path has a drive prefix");
    }
    for segment in path.split('/') {
        match segment {
            "" => return refuse("path contains an empty segment"),
            "." => return refuse("path contains a `.` segment"),
            ".." => return refuse("path contains a `..` parent segment"),
            _ => {}
        }
    }
    // Reject a Windows path that `Path` would reinterpret as a prefix even
    // though the textual check above passed (e.g. UNC-like forms).
    let p = Path::new(path);
    if p.components().any(|c| {
        matches!(
            c,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    }) {
        return refuse("path component is not a plain relative name");
    }
    Ok(())
}

/// A bundle after validation: the parsed scene plus decoded, verified files.
#[derive(Debug, Clone)]
pub struct ResolvedBundle {
    pub scene: CaseScene,
    pub scene_hash: String,
    pub solver: String,
    pub files: Vec<(String, Vec<u8>)>,
    pub extension_pins: Vec<BundleExtensionPin>,
    pub resource: ResourceRequest,
}

/// Relative paths a scene references, in a stable order.
///
/// An absolute path is returned as-is prefixed with `!absolute:` so the
/// caller can refuse it: a bundle has no way to ship a file by absolute
/// path, and silently dropping the reference would run a different case.
pub fn referenced_paths(scene: &CaseScene) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(AirfoilSource::UiucDat { path }) = &scene.airfoil {
        out.push(path.clone());
    }
    if let SolverChoice::Rans { rans } = &scene.solver {
        if let Some(path) = &rans.mesh_path {
            out.push(path.clone());
        }
    }
    out
}

/// Validates a bundle completely before the worker writes anything.
///
/// Checks, in order: schema version, scene parse and hash, solver match,
/// resource request, extension-pin shape, every file path and its declared
/// SHA-256, the decoded-size cap, and that every scene-referenced file is
/// present in the bundle.
pub fn resolve_bundle(bundle: &CaseBundle, max_bytes: usize) -> Result<ResolvedBundle, RemoteError> {
    if bundle.schema_version != BUNDLE_SCHEMA_VERSION {
        return Err(RemoteError::InvalidBundle(format!(
            "schema_version `{}`: this worker reads `{BUNDLE_SCHEMA_VERSION}`",
            bundle.schema_version
        )));
    }
    let scene = CaseScene::from_json_str(&bundle.scene_json)
        .map_err(|e| RemoteError::InvalidScene(e.to_string()))?;
    let scene_hash = scene
        .canonical_hash()
        .map_err(|e| RemoteError::InvalidScene(e.to_string()))?;
    if let Some(stated) = &bundle.scene_hash {
        if stated != &scene_hash {
            return Err(RemoteError::InvalidBundle(format!(
                "scene_hash `{stated}` does not match the scene's canonical hash `{scene_hash}`"
            )));
        }
    }
    let solver = scene.solver.name().to_string();
    if bundle.solver != solver {
        return Err(RemoteError::InvalidBundle(format!(
            "solver `{}` does not match the scene's solver `{solver}`",
            bundle.solver
        )));
    }
    bundle.resource.validate()?;

    for pin in &bundle.extension_pins {
        let ok_id = !pin.id.trim().is_empty()
            && pin
                .id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
        if !ok_id {
            return Err(RemoteError::InvalidBundle(format!(
                "extension pin id `{}` is not a valid extension id",
                pin.id
            )));
        }
        let ok_hash = pin.sha256.len() == 64
            && pin
                .sha256
                .chars()
                .all(|c| c.is_ascii_hexdigit());
        if !ok_hash {
            return Err(RemoteError::InvalidBundle(format!(
                "extension pin `{}` sha256 `{}` is not 64 hex characters",
                pin.id, pin.sha256
            )));
        }
    }

    let mut files: Vec<(String, Vec<u8>)> = Vec::with_capacity(bundle.files.len());
    let mut total: usize = 0;
    for file in &bundle.files {
        validate_bundle_path(&file.path)?;
        if files.iter().any(|(p, _)| p == &file.path) {
            return Err(RemoteError::InvalidBundle(format!(
                "bundle carries `{}` twice",
                file.path
            )));
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(file.content_base64.as_bytes())
            .map_err(|e| {
                RemoteError::InvalidBundle(format!(
                    "file `{}` content_base64 is not valid base64: {e}",
                    file.path
                ))
            })?;
        let actual = sha256_hex(&bytes);
        if actual != file.sha256 {
            return Err(RemoteError::BundleHashMismatch {
                path: file.path.clone(),
                declared: file.sha256.clone(),
                actual,
            });
        }
        total = total.saturating_add(bytes.len());
        if total > max_bytes {
            return Err(RemoteError::BundleTooLarge {
                size: total,
                limit: max_bytes,
            });
        }
        files.push((file.path.clone(), bytes));
    }

    for referenced in referenced_paths(&scene) {
        if referenced.starts_with('/')
            || referenced.contains('\\')
            || referenced.contains(':')
            || referenced.split('/').any(|s| s == "..")
        {
            return Err(RemoteError::BadBundlePath {
                path: referenced,
                reason: "a scene reference must be a forward-slash relative path inside the bundle"
                    .to_string(),
            });
        }
        if !files.iter().any(|(p, _)| p == &referenced) {
            return Err(RemoteError::InvalidBundle(format!(
                "scene references file `{referenced}` which is not in the bundle"
            )));
        }
    }

    Ok(ResolvedBundle {
        scene,
        scene_hash,
        solver,
        files,
        extension_pins: bundle.extension_pins.clone(),
        resource: bundle.resource.clone(),
    })
}

impl CaseBundle {
    /// Builds a bundle from a scene file and the files it references.
    ///
    /// Referenced files are read relative to the scene's directory and must
    /// live inside it; a reference that escapes is refused by name.
    pub fn from_scene_file(scene_path: &Path) -> Result<Self, RemoteError> {
        let raw = std::fs::read_to_string(scene_path).map_err(|e| {
            RemoteError::Io(format!("reading scene {}: {e}", scene_path.display()))
        })?;
        let dir = scene_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| Path::new(".").to_path_buf());
        Self::from_scene_json(&raw, &dir)
    }

    /// Builds a bundle from an already-parsed scene JSON string, with
    /// referenced files resolved against `dir`.
    pub fn from_scene_json(raw: &str, dir: &Path) -> Result<Self, RemoteError> {
        let scene = CaseScene::from_json_str(raw)
            .map_err(|e| RemoteError::InvalidScene(e.to_string()))?;
        let scene_hash = scene
            .canonical_hash()
            .map_err(|e| RemoteError::InvalidScene(e.to_string()))?;

        let mut files = Vec::new();
        for referenced in referenced_paths(&scene) {
            validate_bundle_path(&referenced)?;
            let path = dir.join(&referenced);
            let bytes = std::fs::read(&path).map_err(|e| {
                RemoteError::Io(format!(
                    "reading referenced file `{referenced}` at {}: {e}",
                    path.display()
                ))
            })?;
            files.push(BundleFile {
                path: referenced,
                sha256: sha256_hex(&bytes),
                content_base64: base64::engine::general_purpose::STANDARD.encode(&bytes),
            });
        }

        let extension_pins = scene
            .extensions
            .iter()
            .filter_map(|pin| {
                pin.manifest_sha256
                    .as_ref()
                    .map(|sha| BundleExtensionPin {
                        id: pin.id.clone(),
                        sha256: sha.clone(),
                    })
            })
            .collect();

        Ok(CaseBundle {
            schema_version: BUNDLE_SCHEMA_VERSION.to_string(),
            case_name: scene.case_name.clone(),
            scene_json: raw.to_string(),
            scene_hash: Some(scene_hash),
            solver: scene.solver.name().to_string(),
            files,
            extension_pins,
            resource: ResourceRequest::default(),
        })
    }
}
