//! Field-level diffs between two snapshots.
//!
//! * Scene / aircraft JSON: recursive field diff with JSON paths
//!   (`wing.stations[2].chord_m: 1.626 -> 1.500`), added and removed fields
//!   named with `added` / `removed`.
//! * Mesh files: vertex/triangle counts, bounding box, signed volume and
//!   watertight flag with numeric deltas. No textual diff.
//! * Receipts and saved results: solver, headline coefficients (cl/cd/cm)
//!   with deltas, `results_hash`, and the `extensions_applied` diff.
//! * Any other file: byte counts and SHA-256 before/after, never a fake
//!   textual diff.
//!
//! Mesh statistics are evaluated in metres (the workspace's unit) because a
//! mesh file carries no unit metadata; both sides get the same treatment, so
//! a numeric delta is unit-consistent.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use blackbird_cad::{load_and_validate_mesh, CadUnits};
use blackbird_core::{AppliedExtension, RunReceipt};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::VcsError;
use crate::model::TreeEntry;
use crate::object::ObjectKind;
use crate::util::{sha256_hex, short_id};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeKind {
    Added,
    Removed,
    Modified,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldChangeKind {
    Added,
    Removed,
    Changed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldChange {
    /// JSON path, e.g. `solver.wing.span_m` or `aircraft.components[0].params.root_chord_m`.
    pub path: String,
    pub change: FieldChangeKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<Value>,
    /// One line for humans: `path: before -> after`, `path: (added) value`,
    /// `path: value (removed)`.
    pub rendered: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricDelta {
    pub metric: String,
    pub before: f64,
    pub after: f64,
    pub delta: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshStats {
    pub object_id: String,
    pub file_sha256: String,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub bbox_min_m: [f64; 3],
    pub bbox_max_m: [f64; 3],
    pub volume_m3: f64,
    pub watertight: bool,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshSide {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<MeshStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub object_id: String,
    pub file_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshDelta {
    pub before: MeshSide,
    pub after: MeshSide,
    pub numeric_deltas: Vec<MetricDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watertight_before: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watertight_after: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watertight_changed: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoeffDelta {
    pub before: f64,
    pub after: f64,
    pub delta: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReceiptDelta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver_before: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver_after: Option<String>,
    pub cl: CoeffDelta,
    pub cd: CoeffDelta,
    pub cm: CoeffDelta,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub results_hash_before: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub results_hash_after: Option<String>,
    pub modded_before: bool,
    pub modded_after: bool,
    pub extensions_added: Vec<String>,
    pub extensions_removed: Vec<String>,
    pub extensions_changed: Vec<String>,
    /// True when the saved `results` object hash changed (result files only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub results_changed: Option<bool>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BinaryChange {
    pub before_bytes: usize,
    pub after_bytes: usize,
    pub before_sha256: String,
    pub after_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileDiff {
    pub path: String,
    pub change: ChangeKind,
    pub kind: ObjectKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<FieldChange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<MeshDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<ReceiptDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary: Option<BinaryChange>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileSummary {
    pub path: String,
    pub change: ChangeKind,
    pub kind: ObjectKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffSummary {
    pub files_added: usize,
    pub files_removed: usize,
    pub files_modified: usize,
    pub files_unchanged: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RevisionLabel {
    /// `working`, a branch name, a short commit id, or `HEAD`.
    pub label: String,
    /// Full commit id, `None` for the working tree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffResult {
    pub a: RevisionLabel,
    pub b: RevisionLabel,
    pub summary: DiffSummary,
    pub files: Vec<FileDiff>,
    /// Unchanged paths are not listed in `files`; their count is in
    /// `summary.files_unchanged`.
    pub only_changes_listed: bool,
}

/// One side of a comparison: the bytes of a file plus how they are named.
#[derive(Debug, Clone)]
pub struct Side {
    pub kind: ObjectKind,
    pub id: String,
    pub file_sha256: String,
    pub bytes: Vec<u8>,
}

/// Builds a `Side` from a tree entry by reading its stored bytes.
pub fn side_from_entry(root: &Path, entry: &TreeEntry) -> Result<Side, VcsError> {
    let bytes = crate::snapshot::entry_bytes(root, entry)?;
    Ok(Side {
        kind: entry.kind,
        id: entry.id.clone(),
        file_sha256: entry.file_hash().to_string(),
        bytes,
    })
}

/// Recognises what a working file would be if committed (without storing
/// anything), for diffing the working tree against a commit.
pub fn detect_working_kind(rel: &str, bytes: &[u8]) -> ObjectKind {
    if rel.to_ascii_lowercase().ends_with(".json") {
        if let Ok(value) = serde_json::from_slice::<Value>(bytes) {
            if let Some(obj) = value.as_object() {
                if obj.contains_key("schema_version") && obj.contains_key("operating_point") {
                    return ObjectKind::Scene;
                }
                if obj.contains_key("name") && obj.contains_key("components") {
                    if let Ok(a) =
                        serde_json::from_value::<blackbird_core::AircraftAssembly>(value.clone())
                    {
                        if a.validate().is_ok() {
                            return ObjectKind::Aircraft;
                        }
                    }
                }
                if obj.get("receipt").is_some()
                    && obj.get("results").map(|r| r.is_object()).unwrap_or(false)
                {
                    return ObjectKind::Result;
                }
                if obj.contains_key("run_id")
                    && obj.contains_key("scene_hash")
                    && obj.contains_key("headline_coefficients")
                {
                    return ObjectKind::Receipt;
                }
            }
        }
    }
    let lower = rel.to_ascii_lowercase();
    if [".stl", ".ply", ".obj", ".3mf"].iter().any(|e| lower.ends_with(e)) {
        ObjectKind::Mesh
    } else {
        ObjectKind::Blob
    }
}

fn fmt_val(v: &Value) -> String {
    match v {
        Value::String(s) => format!("\"{s}\""),
        other => other.to_string(),
    }
}

fn join_path(prefix: &str, key: &str) -> String {
    if prefix.is_empty() {
        key.to_string()
    } else {
        format!("{prefix}.{key}")
    }
}

fn index_path(prefix: &str, index: usize) -> String {
    format!("{prefix}[{index}]")
}

/// Recursive field-by-field diff of two JSON values. Leaves are reported with
/// their full JSON path; added/removed object members and array elements are
/// named individually.
pub fn diff_json(before: &Value, after: &Value, path: &str, out: &mut Vec<FieldChange>) {
    if before == after {
        return;
    }
    match (before, after) {
        (Value::Object(a), Value::Object(b)) => {
            let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
            keys.sort();
            keys.dedup();
            for key in keys {
                let p = join_path(path, key);
                match (a.get(key), b.get(key)) {
                    (Some(x), Some(y)) => diff_json(x, y, &p, out),
                    (Some(x), None) => out.push(FieldChange {
                        path: p.clone(),
                        change: FieldChangeKind::Removed,
                        before: Some(x.clone()),
                        after: None,
                        rendered: format!("{p}: {} (removed)", fmt_val(x)),
                    }),
                    (None, Some(y)) => out.push(FieldChange {
                        path: p.clone(),
                        change: FieldChangeKind::Added,
                        before: None,
                        after: Some(y.clone()),
                        rendered: format!("{p}: {} (added)", fmt_val(y)),
                    }),
                    (None, None) => {}
                }
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            let n = a.len().max(b.len());
            for i in 0..n {
                let p = index_path(path, i);
                match (a.get(i), b.get(i)) {
                    (Some(x), Some(y)) => diff_json(x, y, &p, out),
                    (Some(x), None) => out.push(FieldChange {
                        path: p.clone(),
                        change: FieldChangeKind::Removed,
                        before: Some(x.clone()),
                        after: None,
                        rendered: format!("{p}: {} (removed)", fmt_val(x)),
                    }),
                    (None, Some(y)) => out.push(FieldChange {
                        path: p.clone(),
                        change: FieldChangeKind::Added,
                        before: None,
                        after: Some(y.clone()),
                        rendered: format!("{p}: {} (added)", fmt_val(y)),
                    }),
                    (None, None) => {}
                }
            }
        }
        _ => out.push(FieldChange {
            path: path.to_string(),
            change: FieldChangeKind::Changed,
            before: Some(before.clone()),
            after: Some(after.clone()),
            rendered: format!("{path}: {} -> {}", fmt_val(before), fmt_val(after)),
        }),
    }
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn mesh_stats(rel: &str, bytes: &[u8], id: &str, file_hash: &str) -> MeshSide {
    let side_err = |msg: String| MeshSide {
        stats: None,
        error: Some(msg),
        object_id: id.to_string(),
        file_sha256: file_hash.to_string(),
    };
    let ext = Path::new(rel)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    if !matches!(
        ext.to_ascii_lowercase().as_str(),
        "stl" | "ply" | "obj" | "3mf"
    ) {
        return side_err(format!(
            "extension `.{ext}` is not a mesh format the CAD validator reads (stl, ply, obj, 3mf); no mesh statistics"
        ));
    }
    let n = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("blackbird-vcs-mesh-{}-{n}", std::process::id()));
    let file = dir.join(format!("mesh.{ext}"));
    let cleanup = |dir: &Path| {
        let _ = std::fs::remove_dir_all(dir);
    };
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return side_err(format!("could not create a temp dir for mesh stats: {e}"));
    }
    if let Err(e) = std::fs::write(&file, bytes) {
        cleanup(&dir);
        return side_err(format!("could not stage the mesh for stats: {e}"));
    }
    let result = load_and_validate_mesh(&file, CadUnits::Meters);
    cleanup(&dir);
    match result {
        Ok(mesh) => {
            let r = &mesh.report;
            MeshSide {
                stats: Some(MeshStats {
                    object_id: id.to_string(),
                    file_sha256: file_hash.to_string(),
                    vertex_count: r.vertex_count,
                    triangle_count: r.triangle_count,
                    bbox_min_m: r.bbox_min_m,
                    bbox_max_m: r.bbox_max_m,
                    volume_m3: r.volume_m3,
                    watertight: r.watertight,
                    boundary_edges: r.boundary_edges,
                    non_manifold_edges: r.non_manifold_edges,
                }),
                error: None,
                object_id: id.to_string(),
                file_sha256: file_hash.to_string(),
            }
        }
        Err(e) => side_err(format!("mesh validation failed: {e}")),
    }
}

fn mesh_delta(rel: &str, before: &Side, after: &Side) -> MeshDelta {
    let b = mesh_stats(rel, &before.bytes, &before.id, &before.file_sha256);
    let a = mesh_stats(rel, &after.bytes, &after.id, &after.file_sha256);
    let mut numeric_deltas = Vec::new();
    let (Some(bs), Some(as_)) = (&b.stats, &a.stats) else {
        return MeshDelta {
            watertight_before: b.stats.as_ref().map(|s| s.watertight),
            watertight_after: a.stats.as_ref().map(|s| s.watertight),
            watertight_changed: match (&b.stats, &a.stats) {
                (Some(x), Some(y)) => Some(x.watertight != y.watertight),
                _ => None,
            },
            before: b,
            after: a,
            numeric_deltas,
        };
    };
    let mut push = |metric: &str, x: f64, y: f64| {
        if x != y {
            numeric_deltas.push(MetricDelta {
                metric: metric.to_string(),
                before: x,
                after: y,
                delta: y - x,
            });
        }
    };
    push("vertex_count", bs.vertex_count as f64, as_.vertex_count as f64);
    push("triangle_count", bs.triangle_count as f64, as_.triangle_count as f64);
    for i in 0..3 {
        push(
            &format!("bbox_min_m[{i}]"),
            bs.bbox_min_m[i],
            as_.bbox_min_m[i],
        );
        push(
            &format!("bbox_max_m[{i}]"),
            bs.bbox_max_m[i],
            as_.bbox_max_m[i],
        );
    }
    push("volume_m3", bs.volume_m3, as_.volume_m3);
    MeshDelta {
        watertight_before: Some(bs.watertight),
        watertight_after: Some(as_.watertight),
        watertight_changed: Some(bs.watertight != as_.watertight),
        before: b,
        after: a,
        numeric_deltas,
    }
}

fn extensions_are_modding(ext: &AppliedExtension) -> bool {
    ext.is_modding()
}

fn ext_signature(ext: &AppliedExtension) -> String {
    serde_json::to_string(ext).unwrap_or_default()
}

fn ext_label(ext: &AppliedExtension) -> String {
    let sha = ext
        .manifest_sha256
        .as_deref()
        .map(|s| short_id(s))
        .unwrap_or_else(|| "no-sha".to_string());
    format!("{}@{}+{}", ext.id, ext.version, sha)
}

/// Compares two `extensions_applied` lists by `(id, version, manifest_sha256,
/// backend, capabilities)`. Returns (added, removed, changed) labels.
fn diff_extensions(
    before: &[AppliedExtension],
    after: &[AppliedExtension],
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut changed = Vec::new();
    for a in after {
        match before.iter().find(|b| b.id == a.id) {
            None => added.push(ext_label(a)),
            Some(b) if ext_signature(a) != ext_signature(b) => changed.push(format!(
                "{} -> {}",
                ext_label(b),
                ext_label(a)
            )),
            Some(_) => {}
        }
    }
    for b in before {
        if !after.iter().any(|a| a.id == b.id) {
            removed.push(ext_label(b));
        }
    }
    (added, removed, changed)
}

/// Parses a receipt from either a canonical receipt object or a saved
/// `{receipt, results}` file. Returns `(receipt, results_hash_opt)`.
fn parse_receipt(bytes: &[u8]) -> Option<(RunReceipt, Option<String>)> {
    let value: Value = serde_json::from_slice(bytes).ok()?;
    if let Some(receipt_val) = value.get("receipt") {
        let receipt: RunReceipt = serde_json::from_value(receipt_val.clone()).ok()?;
        let results_hash = value
            .get("results")
            .map(|r| sha256_hex(serde_json::to_vec(r).unwrap_or_default().as_slice()));
        return Some((receipt, results_hash));
    }
    let receipt: RunReceipt = serde_json::from_value(value).ok()?;
    Some((receipt, None))
}

fn receipt_delta_from(before: &RunReceipt, after: &RunReceipt, rb: Option<String>, ra: Option<String>) -> ReceiptDelta {
    let (added, removed, changed) =
        diff_extensions(&before.extensions_applied, &after.extensions_applied);
    let mut notes = Vec::new();
    if before.solver != after.solver {
        notes.push(format!("solver changed: {} -> {}", before.solver, after.solver));
    }
    if before.scene_hash != after.scene_hash {
        notes.push(format!(
            "scene_hash changed: {} -> {}",
            before.scene_hash, after.scene_hash
        ));
    }
    if before.results_hash != after.results_hash {
        notes.push(format!(
            "results_hash changed: {} -> {}",
            before.results_hash, after.results_hash
        ));
    }
    let modded_before = before.extensions_applied.iter().any(extensions_are_modding);
    let modded_after = after.extensions_applied.iter().any(extensions_are_modding);
    if modded_before != modded_after {
        notes.push(format!("MODDED flag changed: {modded_before} -> {modded_after}"));
    }
    ReceiptDelta {
        solver_before: Some(before.solver.clone()),
        solver_after: Some(after.solver.clone()),
        cl: CoeffDelta {
            before: before.headline_coefficients.cl,
            after: after.headline_coefficients.cl,
            delta: after.headline_coefficients.cl - before.headline_coefficients.cl,
        },
        cd: CoeffDelta {
            before: before.headline_coefficients.cd,
            after: after.headline_coefficients.cd,
            delta: after.headline_coefficients.cd - before.headline_coefficients.cd,
        },
        cm: CoeffDelta {
            before: before.headline_coefficients.cm,
            after: after.headline_coefficients.cm,
            delta: after.headline_coefficients.cm - before.headline_coefficients.cm,
        },
        results_hash_before: Some(before.results_hash.clone()),
        results_hash_after: Some(after.results_hash.clone()),
        modded_before,
        modded_after,
        extensions_added: added,
        extensions_removed: removed,
        extensions_changed: changed,
        results_changed: match (&rb, &ra) {
            (Some(x), Some(y)) => Some(x != y),
            _ => None,
        },
        notes,
    }
}

fn receipt_delta(before: &Side, after: &Side) -> ReceiptDelta {
    let Some((rb, rhb)) = parse_receipt(&before.bytes) else {
        return ReceiptDelta {
            solver_before: None,
            solver_after: None,
            cl: CoeffDelta { before: 0.0, after: 0.0, delta: 0.0 },
            cd: CoeffDelta { before: 0.0, after: 0.0, delta: 0.0 },
            cm: CoeffDelta { before: 0.0, after: 0.0, delta: 0.0 },
            results_hash_before: None,
            results_hash_after: None,
            modded_before: false,
            modded_after: false,
            extensions_added: Vec::new(),
            extensions_removed: Vec::new(),
            extensions_changed: Vec::new(),
            results_changed: None,
            notes: vec![format!("before side `{}` is not a readable receipt", before.id)],
        };
    };
    let Some((ra, rha)) = parse_receipt(&after.bytes) else {
        return ReceiptDelta {
            solver_before: Some(rb.solver.clone()),
            solver_after: None,
            cl: CoeffDelta { before: rb.headline_coefficients.cl, after: rb.headline_coefficients.cl, delta: 0.0 },
            cd: CoeffDelta { before: rb.headline_coefficients.cd, after: rb.headline_coefficients.cd, delta: 0.0 },
            cm: CoeffDelta { before: rb.headline_coefficients.cm, after: rb.headline_coefficients.cm, delta: 0.0 },
            results_hash_before: Some(rb.results_hash.clone()),
            results_hash_after: None,
            modded_before: rb.extensions_applied.iter().any(extensions_are_modding),
            modded_after: false,
            extensions_added: Vec::new(),
            extensions_removed: Vec::new(),
            extensions_changed: Vec::new(),
            results_changed: None,
            notes: vec![format!("after side `{}` is not a readable receipt", after.id)],
        };
    };
    receipt_delta_from(&rb, &ra, rhb, rha)
}

/// Diffs one path that exists on both sides with different content.
pub fn diff_changed_path(path: &str, before: &Side, after: &Side) -> Result<FileDiff, VcsError> {
    let kind = if before.kind == ObjectKind::Blob {
        after.kind
    } else {
        before.kind
    };
    let mut file = FileDiff {
        path: path.to_string(),
        change: ChangeKind::Modified,
        kind,
        before_id: Some(before.id.clone()),
        after_id: Some(after.id.clone()),
        before_sha256: Some(before.file_sha256.clone()),
        after_sha256: Some(after.file_sha256.clone()),
        fields: Vec::new(),
        mesh: None,
        receipt: None,
        binary: None,
    };
    match kind {
        ObjectKind::Scene | ObjectKind::Aircraft => {
            let vb: Value = serde_json::from_slice(&before.bytes).map_err(|e| VcsError::BadArgument {
                message: format!("`{path}` before side is not JSON: {e}"),
            })?;
            let va: Value = serde_json::from_slice(&after.bytes).map_err(|e| VcsError::BadArgument {
                message: format!("`{path}` after side is not JSON: {e}"),
            })?;
            diff_json(&vb, &va, "", &mut file.fields);
        }
        ObjectKind::Mesh => {
            file.mesh = Some(mesh_delta(path, before, after));
        }
        ObjectKind::Receipt | ObjectKind::Result => {
            file.receipt = Some(receipt_delta(before, after));
        }
        ObjectKind::Blob => {
            file.binary = Some(BinaryChange {
                before_bytes: before.bytes.len(),
                after_bytes: after.bytes.len(),
                before_sha256: before.file_sha256.clone(),
                after_sha256: after.file_sha256.clone(),
            });
        }
        ObjectKind::Tree | ObjectKind::Commit => {
            file.binary = Some(BinaryChange {
                before_bytes: before.bytes.len(),
                after_bytes: after.bytes.len(),
                before_sha256: before.file_sha256.clone(),
                after_sha256: after.file_sha256.clone(),
            });
        }
    }
    Ok(file)
}
