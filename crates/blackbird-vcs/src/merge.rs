//! Three-way merge primitives (pure functions over JSON values and entries).
//!
//! # Rules
//!
//! * JSON **objects** merge key by key: a key changed on only one side takes
//!   that side; the same key changed differently on both sides recurses when
//!   both are objects, otherwise records a conflict naming the JSON path and
//!   the base / ours / theirs values.
//! * JSON **arrays** of equal length merge element by element; any length
//!   difference is a whole-array conflict (never a guessed splice).
//! * Scalars are leaves.
//! * A delete on one side against an unchanged other side takes the delete;
//!   a delete against a modification is a conflict (`ours`/`theirs` absent).
//! * Mesh and binary files are never auto-merged: both-changed is a conflict
//!   carrying the path and both object ids.
//!
//! The repo layer (`repo.rs`) decides which paths are JSON-mergeable (scene
//! and aircraft objects, plus `.json` blobs that parse as JSON) and validates
//! the merged result before it becomes a commit.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One named merge conflict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeConflict {
    /// Project-relative file path.
    pub path: String,
    /// JSON path inside the file (empty for a whole-file/binary conflict).
    #[serde(default)]
    pub json_path: String,
    /// What kind of divergence this is.
    pub kind: ConflictKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ours: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theirs: Option<Value>,
    /// Object id on our side (binary/mesh conflicts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ours_object: Option<String>,
    /// Object id on their side (binary/mesh conflicts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theirs_object: Option<String>,
    /// Object id at the merge base (binary/mesh conflicts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_object: Option<String>,
    /// One-line human rendering.
    pub rendered: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictKind {
    /// Both sides changed the same JSON leaf to different values.
    Field,
    /// One side deleted a field the other changed.
    ModifyDelete,
    /// Both sides added the same key with different values.
    AddAdd,
    /// An array changed differently on both sides (length or whole value).
    Array,
    /// A binary/mesh file changed on both sides.
    Binary,
    /// JSON could not be parsed on a side that needed merging.
    InvalidJson,
}

fn render_sides(
    path: &str,
    kind: ConflictKind,
    base: Option<&Value>,
    ours: Option<&Value>,
    theirs: Option<&Value>,
) -> String {
    let show = |v: Option<&Value>| match v {
        Some(v) => v.to_string(),
        None => "(absent)".to_string(),
    };
    let what = match kind {
        ConflictKind::Field => "field changed on both sides",
        ConflictKind::ModifyDelete => "modified on one side, deleted on the other",
        ConflictKind::AddAdd => "added on both sides with different values",
        ConflictKind::Array => "array changed on both sides",
        ConflictKind::Binary => "file changed on both sides",
        ConflictKind::InvalidJson => "not mergeable JSON on one side",
    };
    format!(
        "{path}: {what} (base {}, ours {}, theirs {})",
        show(base),
        show(ours),
        show(theirs)
    )
}

/// Three-way merges JSON values. Returns the merged value and any conflicts.
///
/// The merged value is meaningful only when `conflicts` is empty; callers
/// must not commit a partial merge.
/// Raw merge conflict: JSON path, kind, base, ours, theirs.
/// Named alias so clippy's complexity lint does not flag the tuple.
pub type RawConflict = (String, ConflictKind, Option<Value>, Option<Value>, Option<Value>);

pub fn merge_json(base: Option<&Value>, ours: Option<&Value>, theirs: Option<&Value>) -> (Value, Vec<RawConflict>) {
    let mut conflicts = Vec::new();
    let merged = merge_at("", base, ours, theirs, &mut conflicts);
    (merged, conflicts)
}

fn merge_at(
    path: &str,
    base: Option<&Value>,
    ours: Option<&Value>,
    theirs: Option<&Value>,
    conflicts: &mut Vec<RawConflict>,
) -> Value {
    // Same on both sides: take it, including both-absent.
    if ours == theirs {
        return ours.cloned().unwrap_or(Value::Null);
    }
    // Only theirs changed relative to base.
    if ours == base {
        return theirs.cloned().unwrap_or(Value::Null);
    }
    // Only ours changed relative to base.
    if theirs == base {
        return ours.cloned().unwrap_or(Value::Null);
    }
    // Both sides changed differently from base.
    match (ours, theirs) {
        (Some(Value::Object(a)), Some(Value::Object(b))) => {
            // If base is absent or not an object, recurse with an empty base:
            // keys present on both sides with the same value are kept, keys
            // on only one side are added, keys on both with different values
            // conflict as AddAdd.
            let base_obj = match base {
                Some(Value::Object(o)) => Some(o),
                _ => None,
            };
            let mut keys: Vec<String> = a.keys().chain(b.keys()).cloned().collect();
            if let Some(bo) = base_obj {
                keys.extend(bo.keys().cloned());
            }
            keys.sort();
            keys.dedup();
            let mut out = serde_json::Map::new();
            for key in keys {
                let p = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                let bv = base_obj.and_then(|o| o.get(&key));
                let ov = a.get(&key);
                let tv = b.get(&key);
                let before_conflicts = conflicts.len();
                let v = merge_at(&p, bv, ov, tv, conflicts);
                if conflicts.len() > before_conflicts {
                    // Mark added-on-both conflicts distinctly.
                    if bv.is_none() {
                        for c in conflicts.iter_mut().skip(before_conflicts) {
                            if c.0 == p && c.1 != ConflictKind::AddAdd {
                                let base_none = c.2.is_none();
                                if base_none {
                                    c.1 = ConflictKind::AddAdd;
                                }
                            }
                        }
                    }
                    continue;
                }
                if !v.is_null() || ov.is_some() || tv.is_some() {
                    out.insert(key, v);
                }
            }
            Value::Object(out)
        }
        (Some(Value::Array(a)), Some(Value::Array(b))) => {
            let base_arr = match base {
                Some(Value::Array(x)) => Some(x),
                _ => None,
            };
            if a.len() == b.len() {
                let mut out = Vec::with_capacity(a.len());
                for i in 0..a.len() {
                    let p = format!("{path}[{i}]");
                    let bv = base_arr.and_then(|x| x.get(i));
                    let before = conflicts.len();
                    let v = merge_at(&p, bv, a.get(i), b.get(i), conflicts);
                    if conflicts.len() == before {
                        out.push(v);
                    }
                }
                if conflicts.is_empty() || !conflicts.is_empty() {
                    // If any element conflicted the caller discards the result;
                    // still return a best-effort array.
                }
                Value::Array(out)
            } else {
                conflicts.push((
                    path.to_string(),
                    ConflictKind::Array,
                    base.cloned(),
                    Some(Value::Array(a.clone())),
                    Some(Value::Array(b.clone())),
                ));
                Value::Null
            }
        }
        // Delete/modify or a value changed to a different shape on both sides.
        (Some(_), None) | (None, Some(_)) => {
            // One side deleted, the other side changed it relative to base.
            let kind = if ours.is_none() || theirs.is_none() {
                ConflictKind::ModifyDelete
            } else {
                ConflictKind::Field
            };
            conflicts.push((
                path.to_string(),
                kind,
                base.cloned(),
                ours.cloned(),
                theirs.cloned(),
            ));
            Value::Null
        }
        _ => {
            conflicts.push((
                path.to_string(),
                ConflictKind::Field,
                base.cloned(),
                ours.cloned(),
                theirs.cloned(),
            ));
            Value::Null
        }
    }
}

/// Converts raw conflicts into the public `MergeConflict` shape for one file.
pub fn into_conflicts(
    file: &str,
    raw: Vec<RawConflict>,
) -> Vec<MergeConflict> {
    raw.into_iter()
        .map(|(json_path, kind, base, ours, theirs)| {
            let rendered_path = if json_path.is_empty() {
                file.to_string()
            } else {
                format!("{file}: {json_path}")
            };
            MergeConflict {
                rendered: render_sides(
                    &rendered_path,
                    kind,
                    base.as_ref(),
                    ours.as_ref(),
                    theirs.as_ref(),
                ),
                path: file.to_string(),
                json_path,
                kind,
                base,
                ours,
                theirs,
                ours_object: None,
                theirs_object: None,
                base_object: None,
            }
        })
        .collect()
}

/// A conflict for a binary/mesh path changed on both sides.
pub fn binary_conflict(
    file: &str,
    base_object: Option<String>,
    ours_object: Option<String>,
    theirs_object: Option<String>,
) -> MergeConflict {
    let show = |v: &Option<String>| {
        v.as_deref()
            .map(|s| s.chars().take(12).collect::<String>())
            .unwrap_or_else(|| "(absent)".to_string())
    };
    let rendered = format!(
        "{file}: file changed on both sides (base {}, ours {}, theirs {})",
        show(&base_object),
        show(&ours_object),
        show(&theirs_object)
    );
    MergeConflict {
        path: file.to_string(),
        json_path: String::new(),
        kind: ConflictKind::Binary,
        base: None,
        ours: None,
        theirs: None,
        base_object,
        ours_object,
        theirs_object,
        rendered,
    }
}
