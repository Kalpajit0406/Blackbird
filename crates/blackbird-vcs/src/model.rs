//! Tree and commit objects, and the canonical read/write helpers.
//!
//! The payload of a tree or commit object is `serde_json::to_vec` of the
//! struct below, so its id is the SHA-256 of those bytes. Reading an object
//! always goes through `object::read` (hash verified) and then parses the
//! bytes; a parse failure is reported as `CorruptObject` with the id.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::VcsError;
use crate::object::{self, ObjectKind};
use crate::util::sha256_hex;

/// One file entry in a tree, sorted by `path`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TreeEntry {
    /// Project-relative path with forward slashes.
    pub path: String,
    /// The logical kind of the file.
    pub kind: ObjectKind,
    /// The object id that gives the file its identity: for `scene` the
    /// `CaseScene::canonical_hash()`, for `aircraft` the SHA-256 of the
    /// canonical assembly JSON, for `receipt` the canonical `RunReceipt`
    /// bytes, for `mesh`/`result`/`blob` the SHA-256 of the file bytes.
    pub id: String,
    /// When the exact working-file bytes differ from the object `id` (a
    /// pretty-printed scene, a run JSON whose receipt was extracted), the
    /// blob holding those exact bytes. `None` means the object `id`'s own
    /// bytes are what checkout writes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<String>,
    /// For `result` and `receipt` entries: the canonical receipt object id
    /// linked from the commit's `receipts`. `None` for other kinds, and for
    /// a receipt entry it equals `id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<String>,
}

impl TreeEntry {
    /// SHA-256 of the bytes this entry puts in the working tree.
    pub fn file_hash(&self) -> &str {
        self.raw.as_deref().unwrap_or(&self.id)
    }
}

/// A snapshot: every tracked file, sorted by path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tree {
    pub version: u32,
    pub entries: Vec<TreeEntry>,
}

impl Tree {
    pub fn new(mut entries: Vec<TreeEntry>) -> Self {
        entries.sort_by(|a, b| a.path.cmp(&b.path));
        Tree {
            version: 1,
            entries,
        }
    }

    pub fn find(&self, path: &str) -> Option<&TreeEntry> {
        self.entries.iter().find(|e| e.path == path)
    }

    /// Receipt ids linked from this tree, sorted and deduplicated.
    pub fn receipt_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self
            .entries
            .iter()
            .filter_map(|e| e.receipt.clone())
            .collect();
        ids.sort();
        ids.dedup();
        ids
    }
}

/// A commit object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Commit {
    pub version: u32,
    pub parents: Vec<String>,
    pub tree: String,
    pub author: String,
    /// RFC 3339 timestamp, UTC.
    pub timestamp: String,
    pub message: String,
    /// Canonical receipt objects linked to the runs in this snapshot.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub receipts: Vec<String>,
    /// `extensions_applied` copied from those receipts, deduplicated in
    /// receipt-id order. Non-empty means a modded run is in this snapshot.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extensions_applied: Vec<blackbird_core::AppliedExtension>,
    /// Set only when the commit was produced by `merge --strategy`; the
    /// message also records the strategy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merge_strategy: Option<String>,
    /// Set on a merge commit (two parents): the explicit strategy, or
    /// `"clean"` for a conflict-free three-way merge / fast-forward.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merge: Option<String>,
}

fn corrupt(id: &str, what: &str, e: impl std::fmt::Display) -> VcsError {
    VcsError::CorruptObject {
        id: id.to_string(),
        reason: format!("{what} does not parse: {e}"),
    }
}

/// Stores a tree and returns its id.
pub fn put_tree(root: &Path, tree: &Tree) -> Result<String, VcsError> {
    let bytes = serde_json::to_vec(tree).map_err(|e| VcsError::BadArgument {
        message: format!("tree serialization failed: {e}"),
    })?;
    object::put(root, &bytes)
}

/// Reads and verifies a tree object.
pub fn read_tree(root: &Path, id: &str) -> Result<Tree, VcsError> {
    let bytes = object::read(root, id)?;
    let tree: Tree = serde_json::from_slice(&bytes).map_err(|e| corrupt(id, "tree", e))?;
    if tree.version != 1 {
        return Err(VcsError::CorruptObject {
            id: id.to_string(),
            reason: format!("unsupported tree version {} (this build reads 1)", tree.version),
        });
    }
    for entry in &tree.entries {
        crate::util::validate_rel_path(&entry.path)
            .map_err(|e| corrupt(id, "tree", format!("bad entry path: {e}")))?;
        if !crate::util::is_object_id(&entry.id) {
            return Err(corrupt(id, "tree", format!("entry `{}` has a non-id object", entry.path)));
        }
        if let Some(raw) = &entry.raw {
            if !crate::util::is_object_id(raw) {
                return Err(corrupt(id, "tree", format!("entry `{}` has a non-id raw blob", entry.path)));
            }
        }
    }
    Ok(tree)
}

/// Stores a commit and returns its id.
pub fn put_commit(root: &Path, commit: &Commit) -> Result<String, VcsError> {
    let bytes = serde_json::to_vec(commit).map_err(|e| VcsError::BadArgument {
        message: format!("commit serialization failed: {e}"),
    })?;
    object::put(root, &bytes)
}

/// Reads and verifies a commit object.
pub fn read_commit(root: &Path, id: &str) -> Result<Commit, VcsError> {
    let bytes = object::read(root, id)?;
    let commit: Commit = serde_json::from_slice(&bytes).map_err(|e| corrupt(id, "commit", e))?;
    if commit.version != 1 {
        return Err(VcsError::CorruptObject {
            id: id.to_string(),
            reason: format!("unsupported commit version {}", commit.version),
        });
    }
    if !crate::util::is_object_id(&commit.tree) {
        return Err(corrupt(id, "commit", "`tree` is not a 64-hex object id"));
    }
    for p in &commit.parents {
        if !crate::util::is_object_id(p) {
            return Err(corrupt(id, "commit", "a parent is not a 64-hex object id"));
        }
    }
    Ok(commit)
}

/// Serializes a value to canonical JSON bytes and stores it as an object.
pub fn put_json<T: Serialize>(root: &Path, value: &T) -> Result<String, VcsError> {
    let bytes = serde_json::to_vec(value).map_err(|e| VcsError::BadArgument {
        message: format!("JSON serialization failed: {e}"),
    })?;
    object::put(root, &bytes)
}

/// Reads a scene object and returns the parsed `CaseScene` and its canonical
/// value. The object id is the scene's `canonical_hash()`; the canonical
/// bytes are `serde_json::to_vec(&scene)`, which is what the id hashes.
pub fn read_scene_value(root: &Path, id: &str) -> Result<serde_json::Value, VcsError> {
    let bytes = object::read(root, id)?;
    let raw = std::str::from_utf8(&bytes).map_err(|e| VcsError::CorruptObject {
        id: id.to_string(),
        reason: format!("scene object is not UTF-8: {e}"),
    })?;
    let scene = blackbird_core::CaseScene::from_json_str(raw).map_err(|e| VcsError::CorruptObject {
        id: id.to_string(),
        reason: format!("scene object does not parse as a CaseScene: {e}"),
    })?;
    let canonical = serde_json::to_value(&scene).map_err(|e| VcsError::CorruptObject {
        id: id.to_string(),
        reason: format!("scene value serialization failed: {e}"),
    })?;
    if let Ok(check) = scene.canonical_hash() {
        if check != id {
            return Err(VcsError::CorruptObject {
                id: id.to_string(),
                reason: format!(
                    "scene canonical hash is {check}, not the id it is stored under"
                ),
            });
        }
    }
    Ok(canonical)
}

/// Parses bytes as a JSON object for diff/merge, naming the source.
pub fn parse_json_bytes(bytes: &[u8], what: &str) -> Result<serde_json::Value, VcsError> {
    serde_json::from_slice(bytes).map_err(|e| VcsError::BadArgument {
        message: format!("{what} is not valid JSON: {e}"),
    })
}

/// `sha256_hex` re-export used when canonical bytes are built locally.
pub fn hash_bytes(bytes: &[u8]) -> String {
    sha256_hex(bytes)
}
