//! Working-set discovery and classification.
//!
//! # What is tracked (documented rules)
//!
//! Every commit snapshots the project root by these rules, plus every file
//! already tracked by the parent commit (so a deleted tracked file registers
//! as deleted):
//!
//! * Skipped directories: `.blackbird/`, `.git/`, `target/`, and any
//!   directory whose name starts with `.`.
//! * Tracked extensions: `.json`, `.rn`, `.stl`, `.ply`, `.obj`, `.3mf`,
//!   `.msh`, `.step`, `.stp`, `.dat`, `.txt`, `.csv`, `.vtk`.
//! * Any file a tracked scene references by path (a scene's `airfoil`
//!   `uiuc_dat` file, a RANS `mesh_path`) is also tracked, whatever its
//!   extension, and must stay inside the project root.
//!
//! # How a file is classified
//!
//! * `.json` that parses as `CaseScene` (`from_json_str`, the one schema
//!   gate) → **scene**. Its id is `CaseScene::canonical_hash()`. When the
//!   file's exact bytes differ from the canonical serialization (pretty
//!   printing, key order), those bytes are stored as a `blob` and the entry's
//!   `raw` points at it, so checkout restores the file byte-for-byte.
//! * `.json` that parses as `AircraftAssembly` and validates → **aircraft**.
//! * `.json` with a `receipt` object that parses as `RunReceipt` and a
//!   `results` object (a saved `blackbird run` output) → **result**. The file
//!   bytes are the object id; the receipt is extracted, stored as a canonical
//!   **receipt** object, and named by the entry's `receipt`.
//! * `.json` that parses as `RunReceipt` → **receipt**.
//! * `.stl/.ply/.obj/.3mf` (and a referenced `.msh/.step/.dat`) → **mesh**
//!   for the tessellated model formats and `blob` for the rest.
//! * Everything else → **blob**.
//!
//! A JSON file that looks like a scene (has `schema_version` and
//! `operating_point`) but fails `CaseScene::from_json_str` is a named
//! `BadScene` error, not silently stored as a blob: committing a broken
//! scene would version it as if it were valid.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blackbird_core::{AircraftAssembly, CaseScene, RunReceipt, SolverChoice};

use crate::error::VcsError;
use crate::model::{Tree, TreeEntry};
use crate::object::{self, ObjectKind};
use crate::util::{sha256_hex, validate_rel_path};

/// Directory names never walked.
const SKIPPED_DIRS: &[&str] = &[".blackbird", ".git", "target", "node_modules"];

/// Extensions the discovery walk picks up (lower-case, without the dot).
const TRACKED_EXTENSIONS: &[&str] = &[
    "json", "rn", "stl", "ply", "obj", "3mf", "msh", "step", "stp", "dat", "txt", "csv", "vtk",
];

fn io_err(path: &Path, source: std::io::Error) -> VcsError {
    VcsError::Io {
        path: path.display().to_string(),
        source,
    }
}

/// A file found on disk, with everything needed for status/checkout/diff.
#[derive(Debug, Clone)]
pub struct WorkingFile {
    /// Project-relative forward-slash path.
    pub path: String,
    /// Absolute path on disk.
    pub abs: PathBuf,
    /// Exact bytes on disk.
    pub bytes: Vec<u8>,
    /// SHA-256 of the exact bytes.
    pub file_hash: String,
}

impl WorkingFile {
    /// Loads one file under `root` by its relative path.
    pub fn load(root: &Path, rel: &str) -> Result<Self, VcsError> {
        let rel = validate_rel_path(rel)?;
        let abs = root.join(&rel);
        let bytes = std::fs::read(&abs).map_err(|e| VcsError::Io {
            path: abs.display().to_string(),
            source: e,
        })?;
        let file_hash = sha256_hex(&bytes);
        Ok(WorkingFile {
            path: rel,
            abs,
            bytes,
            file_hash,
        })
    }
}

/// Walks the project root and returns every tracked candidate path (sorted).
pub fn discover_paths(root: &Path, extra: &[String]) -> Result<Vec<String>, VcsError> {
    let mut out = Vec::new();
    walk(root, root, &mut out)?;
    for rel in extra {
        let rel = validate_rel_path(rel)?;
        if root.join(&rel).is_file() && !out.contains(&rel) {
            out.push(rel);
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), VcsError> {
    // A symlinked directory is not followed: it could point outside the
    // project and discovery must stay inside it.
    let entries = std::fs::read_dir(dir).map_err(|e| io_err(dir, e))?;
    for entry in entries {
        let entry = entry.map_err(|e| io_err(dir, e))?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.file_type().is_symlink() {
            // A symlinked file is read only if it resolves inside root;
            // a symlinked directory is skipped.
            if path.is_file() {
                if let Ok(real) = path.canonicalize() {
                    if real.starts_with(root.canonicalize().unwrap_or_else(|_| root.to_path_buf()))
                        && is_tracked_extension(&path)
                    {
                        if let Ok(rel) = path.strip_prefix(root) {
                            out.push(rel.to_string_lossy().replace('\\', "/"));
                        }
                    }
                }
            }
            continue;
        }
        if path.is_dir() {
            if SKIPPED_DIRS.contains(&name.as_str()) || name.starts_with('.') {
                continue;
            }
            walk(root, &path, out)?;
        } else if path.is_file() && is_tracked_extension(&path) {
            if let Ok(rel) = path.strip_prefix(root) {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    Ok(())
}

fn is_tracked_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| TRACKED_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Files referenced by a scene that must travel with it.
fn scene_references(root: &Path, scene_path: &str, scene: &CaseScene) -> Result<Vec<String>, VcsError> {
    let mut refs = Vec::new();
    let mut add = |raw: &str, what: &str| -> Result<(), VcsError> {
        let rel = validate_rel_path(raw).map_err(|e| VcsError::BadReference {
            scene: scene_path.to_string(),
            path: raw.to_string(),
            reason: format!("{what} path is not project-relative: {e}"),
        })?;
        let abs = root.join(&rel);
        if !abs.is_file() {
            return Err(VcsError::BadReference {
                scene: scene_path.to_string(),
                path: raw.to_string(),
                reason: format!("{what} file does not exist at {}", abs.display()),
            });
        }
        refs.push(rel);
        Ok(())
    };
    if let Some(blackbird_core::AirfoilSource::UiucDat { path }) = &scene.airfoil {
        add(path, "airfoil uiuc_dat")?;
    }
    if let SolverChoice::Rans { rans } = &scene.solver {
        if let Some(path) = &rans.mesh_path {
            add(path, "RANS mesh_path")?;
        }
    }
    Ok(refs)
}

/// What a JSON file turned out to be.
enum JsonClass {
    Scene {
        id: String,
        raw: Option<String>,
        refs: Vec<String>,
    },
    Aircraft {
        id: String,
        raw: Option<String>,
    },
    Result {
        result_id: String,
        receipt_id: String,
    },
    Receipt {
        id: String,
        raw: Option<String>,
    },
    Blob,
}

fn classify_json(root: &Path, rel: &str, bytes: &[u8]) -> Result<JsonClass, VcsError> {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes) else {
        return Ok(JsonClass::Blob);
    };
    let obj = match value.as_object() {
        Some(o) => o,
        None => return Ok(JsonClass::Blob),
    };
    // A scene is recognised by its two required top-level fields and must
    // then pass the same schema gate `run` uses.
    if obj.contains_key("schema_version") && obj.contains_key("operating_point") {
        let text = std::str::from_utf8(bytes).map_err(|e| VcsError::BadScene {
            path: rel.to_string(),
            message: format!("not UTF-8: {e}"),
        })?;
        let scene = CaseScene::from_json_str(text).map_err(|e| VcsError::BadScene {
            path: rel.to_string(),
            message: e.to_string(),
        })?;
        let id = scene.canonical_hash().map_err(|e| VcsError::BadScene {
            path: rel.to_string(),
            message: e.to_string(),
        })?;
        let canonical = serde_json::to_vec(&scene).map_err(|e| VcsError::BadScene {
            path: rel.to_string(),
            message: e.to_string(),
        })?;
        // The scene object carries the canonical serialization, so its id is
        // the scene's existing canonical hash. Store it under that id.
        let stored = object::put(root, &canonical)?;
        if stored != id {
            return Err(VcsError::BadScene {
                path: rel.to_string(),
                message: format!(
                    "canonical serialization hashes to {stored} but canonical_hash() returned {id}"
                ),
            });
        }
        let raw = if canonical == bytes {
            None
        } else {
            Some(object::put(root, bytes)?)
        };
        let refs = scene_references(root, rel, &scene)?;
        return Ok(JsonClass::Scene { id, raw, refs });
    }
    // An aircraft assembly is recognised by `name` + `components`.
    if obj.contains_key("name") && obj.contains_key("components") {
        if let Ok(assembly) = serde_json::from_value::<AircraftAssembly>(value.clone()) {
            if assembly.validate().is_ok() {
                let canonical = serde_json::to_vec(&assembly).map_err(|e| VcsError::BadAircraft {
                    path: rel.to_string(),
                    message: e.to_string(),
                })?;
                let id = object::put(root, &canonical)?;
                let raw = if canonical == bytes {
                    None
                } else {
                    Some(object::put(root, bytes)?)
                };
                return Ok(JsonClass::Aircraft { id, raw });
            }
        }
    }
    // A saved `run` output: `{ "receipt": {...}, "results": {...} }`.
    if let (Some(receipt_val), Some(results_val)) = (obj.get("receipt"), obj.get("results")) {
        if results_val.is_object() {
            if let Ok(receipt) = serde_json::from_value::<RunReceipt>(receipt_val.clone()) {
                let canonical = serde_json::to_vec(&receipt).map_err(|e| VcsError::BadArgument {
                    message: format!("receipt in `{rel}` serializes wrong: {e}"),
                })?;
                let receipt_id = object::put(root, &canonical)?;
                // The result blob is the whole file; the receipt inside is
                // referenced by id.
                let result_id = object::put(root, bytes)?;
                return Ok(JsonClass::Result {
                    result_id,
                    receipt_id,
                });
            }
        }
    }
    // A standalone receipt.
    if obj.contains_key("run_id")
        && obj.contains_key("scene_hash")
        && obj.contains_key("headline_coefficients")
    {
        if let Ok(receipt) = serde_json::from_value::<RunReceipt>(value.clone()) {
            let canonical = serde_json::to_vec(&receipt).map_err(|e| VcsError::BadArgument {
                message: format!("receipt `{rel}` serializes wrong: {e}"),
            })?;
            let id = object::put(root, &canonical)?;
            let raw = if canonical == bytes {
                None
            } else {
                Some(object::put(root, bytes)?)
            };
            return Ok(JsonClass::Receipt { id, raw });
        }
    }
    Ok(JsonClass::Blob)
}

fn mesh_extension(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    [".stl", ".ply", ".obj", ".3mf"]
        .iter()
        .any(|e| lower.ends_with(e))
}

/// Classifies one working file and stores the objects it needs.
fn classify(root: &Path, file: &WorkingFile) -> Result<(TreeEntry, Vec<String>), VcsError> {
    let mut refs = Vec::new();
    if file.path.to_ascii_lowercase().ends_with(".json") {
        match classify_json(root, &file.path, &file.bytes)? {
            JsonClass::Scene { id, raw, refs: r } => {
                refs = r;
                return Ok((
                    TreeEntry {
                        path: file.path.clone(),
                        kind: ObjectKind::Scene,
                        id,
                        raw,
                        receipt: None,
                    },
                    refs,
                ));
            }
            JsonClass::Aircraft { id, raw } => {
                return Ok((
                    TreeEntry {
                        path: file.path.clone(),
                        kind: ObjectKind::Aircraft,
                        id,
                        raw,
                        receipt: None,
                    },
                    refs,
                ));
            }
            JsonClass::Result {
                result_id,
                receipt_id,
            } => {
                return Ok((
                    TreeEntry {
                        path: file.path.clone(),
                        kind: ObjectKind::Result,
                        id: result_id,
                        raw: None,
                        receipt: Some(receipt_id),
                    },
                    refs,
                ));
            }
            JsonClass::Receipt { id, raw } => {
                return Ok((
                    TreeEntry {
                        path: file.path.clone(),
                        kind: ObjectKind::Receipt,
                        id: id.clone(),
                        raw,
                        receipt: Some(id),
                    },
                    refs,
                ));
            }
            JsonClass::Blob => {}
        }
    }
    let id = object::put(root, &file.bytes)?;
    let kind = if mesh_extension(&file.path) {
        ObjectKind::Mesh
    } else {
        ObjectKind::Blob
    };
    Ok((
        TreeEntry {
            path: file.path.clone(),
            kind,
            id,
            raw: None,
            receipt: None,
        },
        refs,
    ))
}

/// Builds the full working-set snapshot as a tree (not yet stored).
///
/// `extra_paths` is the parent tree's tracked paths: a path that is in the
/// parent but has been deleted from disk simply produces no entry; a path
/// that still exists is classified like any other discovery candidate.
pub fn build_tree(root: &Path, extra_paths: &[String]) -> Result<Tree, VcsError> {
    // Discovery, plus referenced files from scenes (transitively: a newly
    // found referenced file is a mesh/blob and carries no references).
    let mut scan: BTreeMap<String, TreeEntry> = BTreeMap::new();
    let mut queue: Vec<String> = discover_paths(root, &[])?;
    for p in extra_paths {
        let p = validate_rel_path(p)?;
        if root.join(&p).is_file() && !queue.contains(&p) {
            queue.push(p);
        }
    }
    queue.sort();
    queue.dedup();
    let mut seen = std::collections::BTreeSet::new();
    while let Some(rel) = queue.pop() {
        if !seen.insert(rel.clone()) {
            continue;
        }
        if !root.join(&rel).is_file() {
            continue;
        }
        let file = WorkingFile::load(root, &rel)?;
        let (entry, refs) = classify(root, &file)?;
        scan.insert(rel, entry);
        for r in refs {
            if !seen.contains(&r) {
                queue.push(r);
            }
        }
    }
    // Dedupe: a path may have been queued twice through references. The map
    // already holds one entry per path.
    Ok(Tree::new(scan.into_values().collect()))
}

/// Hashes every file on disk that HEAD tracks or discovery finds, without
/// storing objects. Used by `status` and the checkout/merge guard.
pub fn working_hashes(root: &Path, head_paths: &[String]) -> Result<BTreeMap<String, String>, VcsError> {
    let mut paths: Vec<String> = discover_paths(root, head_paths)?;
    for p in head_paths {
        let p = validate_rel_path(p)?;
        if !paths.contains(&p) {
            paths.push(p);
        }
    }
    paths.sort();
    paths.dedup();
    let mut out = BTreeMap::new();
    for rel in paths {
        let abs = root.join(&rel);
        match std::fs::read(&abs) {
            Ok(bytes) => {
                out.insert(rel, sha256_hex(&bytes));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_err(&abs, e)),
        }
    }
    Ok(out)
}

/// Checks that a path's parent chain contains no symlink escaping `root`.
pub fn ensure_inside_root(root: &Path, rel: &str) -> Result<PathBuf, VcsError> {
    let rel = validate_rel_path(rel)?;
    let abs = root.join(&rel);
    // Walk existing ancestors: the deepest existing one must canonicalize
    // under the canonical root.
    let canon_root = root
        .canonicalize()
        .map_err(|e| io_err(root, e))?;
    let mut probe = abs.clone();
    loop {
        if probe.exists() {
            let real = probe.canonicalize().map_err(|e| io_err(&probe, e))?;
            if !real.starts_with(&canon_root) {
                return Err(VcsError::InvalidPath {
                    path: rel,
                    reason: format!(
                        "resolves outside the project root (through a link at {})",
                        probe.display()
                    ),
                });
            }
            break;
        }
        match probe.parent() {
            Some(parent) => probe = parent.to_path_buf(),
            None => break,
        }
    }
    Ok(abs)
}

/// What a working file classifies as when committed, computed without
/// storing any objects. Used by `status` and working-tree diffs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingClass {
    pub kind: ObjectKind,
    /// The identity the tree entry would hold (`canonical_hash()` for a
    /// scene, canonical receipt hash, or the file's SHA-256).
    pub id: String,
    /// SHA-256 of the exact working-file bytes.
    pub file_sha256: String,
}

/// Classifies one working file without writing to the store.
pub fn classify_working(root: &Path, rel: &str, bytes: &[u8]) -> Result<WorkingClass, VcsError> {
    let rel = validate_rel_path(rel)?;
    let file_sha256 = sha256_hex(bytes);
    if rel.to_ascii_lowercase().ends_with(".json") {
        if let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes) {
            if let Some(obj) = value.as_object() {
                if obj.contains_key("schema_version") && obj.contains_key("operating_point") {
                    let text = std::str::from_utf8(bytes).map_err(|e| VcsError::BadScene {
                        path: rel.clone(),
                        message: format!("not UTF-8: {e}"),
                    })?;
                    let scene = CaseScene::from_json_str(text).map_err(|e| VcsError::BadScene {
                        path: rel.clone(),
                        message: e.to_string(),
                    })?;
                    // Also check referenced files so status does not hide a
                    // missing mesh/airfoil behind a clean tree.
                    scene_references(root, &rel, &scene)?;
                    let id = scene.canonical_hash().map_err(|e| VcsError::BadScene {
                        path: rel.clone(),
                        message: e.to_string(),
                    })?;
                    return Ok(WorkingClass {
                        kind: ObjectKind::Scene,
                        id,
                        file_sha256,
                    });
                }
                if obj.contains_key("name") && obj.contains_key("components") {
                    if let Ok(assembly) =
                        serde_json::from_value::<AircraftAssembly>(value.clone())
                    {
                        if assembly.validate().is_ok() {
                            let canonical =
                                serde_json::to_vec(&assembly).map_err(|e| VcsError::BadAircraft {
                                    path: rel.clone(),
                                    message: e.to_string(),
                                })?;
                            return Ok(WorkingClass {
                                kind: ObjectKind::Aircraft,
                                id: sha256_hex(&canonical),
                                file_sha256,
                            });
                        }
                    }
                }
                if obj
                    .get("receipt")
                    .is_some_and(|r| serde_json::from_value::<RunReceipt>(r.clone()).is_ok())
                    && obj.get("results").is_some_and(|r| r.is_object())
                {
                    return Ok(WorkingClass {
                        kind: ObjectKind::Result,
                        id: file_sha256.clone(),
                        file_sha256,
                    });
                }
                if obj.contains_key("run_id")
                    && obj.contains_key("scene_hash")
                    && obj.contains_key("headline_coefficients")
                {
                    if let Ok(receipt) = serde_json::from_value::<RunReceipt>(value.clone()) {
                        let canonical = serde_json::to_vec(&receipt).map_err(|e| {
                            VcsError::BadArgument {
                                message: format!("receipt `{rel}` serializes wrong: {e}"),
                            }
                        })?;
                        return Ok(WorkingClass {
                            kind: ObjectKind::Receipt,
                            id: sha256_hex(&canonical),
                            file_sha256,
                        });
                    }
                }
            }
        }
    }
    let kind = if mesh_extension(&rel) {
        ObjectKind::Mesh
    } else {
        ObjectKind::Blob
    };
    Ok(WorkingClass {
        kind,
        id: file_sha256.clone(),
        file_sha256,
    })
}

/// Resolves a stored entry's bytes: the raw blob when the working file was
/// not in canonical form, else the object `id`'s bytes.
pub fn entry_bytes(root: &Path, entry: &TreeEntry) -> Result<Vec<u8>, VcsError> {
    match &entry.raw {
        Some(raw) => object::read(root, raw),
        None => object::read(root, &entry.id),
    }
}

/// Writes one tree entry's file into the working tree (creating parents).
pub fn materialise_entry(root: &Path, entry: &TreeEntry) -> Result<(), VcsError> {
    let abs = ensure_inside_root(root, &entry.path)?;
    let bytes = entry_bytes(root, entry)?;
    if let Some(parent) = abs.parent() {
        std::fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
    }
    std::fs::write(&abs, &bytes).map_err(|e| io_err(&abs, e))?;
    Ok(())
}
