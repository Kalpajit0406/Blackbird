//! Content-addressed object store: `.blackbird/vcs/objects/<first2>/<rest>`.
//!
//! # Object file format
//!
//! An object file **is** its payload bytes. Its name is the lower-case hex
//! SHA-256 of those bytes, split as `<first2>/<rest>`. There is no header in
//! the file, by design: a header would mean the name hashes something other
//! than the payload, and then a scene object could not have the scene's
//! existing canonical identity. The *kind* of an object is carried by the
//! thing that references it: a tree entry says `(path, kind, id, raw)`, a
//! commit says `tree` / `parents` / `receipts`. `fsck` reads each referenced
//! object back under its declared kind and validates that it parses, so a
//! mislabelled object is reported even though the file itself carries no
//! label.
//!
//! # How ids relate to existing hashes
//!
//! * **scene** — payload is `serde_json::to_vec(&CaseScene)` for the parsed
//!   scene, so `id == CaseScene::canonical_hash()`. A working scene file's
//!   exact bytes are stored separately as a `blob` and remembered as the tree
//!   entry's `raw`, so checkout restores the file byte-for-byte while the
//!   scene's identity is the existing canonical hash, never a second one.
//! * **aircraft** — payload is `serde_json::to_vec(&AircraftAssembly)`.
//! * **receipt** — payload is `serde_json::to_vec(&RunReceipt)` (canonical
//!   receipt bytes; `id` is the receipt hash a commit's `receipts` list
//!   holds and `result`/`receipt` diffs compare).
//! * **result**, **mesh**, **blob** — payload is the exact working-file
//!   bytes, so `id` is the file's SHA-256.
//! * **tree** / **commit** — payload is the canonical JSON of [`Tree`] /
//!   [`Commit`].
//!
//! Every read re-hashes the bytes and compares against the requested id. A
//! mismatch is `VcsError::CorruptObject { id, .. }`; a missing file is
//! `VcsError::MissingObject { id, .. }`. Neither is ever skipped.

use std::path::{Path, PathBuf};

use crate::error::VcsError;
use crate::util::{is_object_id, sha256_hex};

/// The seven file kinds a tree entry can carry (plus tree/commit, which are
/// not files in the working tree).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectKind {
    Scene,
    Aircraft,
    Mesh,
    Receipt,
    Result,
    Blob,
    Tree,
    Commit,
}

impl ObjectKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ObjectKind::Scene => "scene",
            ObjectKind::Aircraft => "aircraft",
            ObjectKind::Mesh => "mesh",
            ObjectKind::Receipt => "receipt",
            ObjectKind::Result => "result",
            ObjectKind::Blob => "blob",
            ObjectKind::Tree => "tree",
            ObjectKind::Commit => "commit",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "scene" => ObjectKind::Scene,
            "aircraft" => ObjectKind::Aircraft,
            "mesh" => ObjectKind::Mesh,
            "receipt" => ObjectKind::Receipt,
            "result" => ObjectKind::Result,
            "blob" => ObjectKind::Blob,
            "tree" => ObjectKind::Tree,
            "commit" => ObjectKind::Commit,
            _ => return None,
        })
    }
}

/// `<root>/.blackbird/vcs`.
pub fn vcs_dir(root: &Path) -> PathBuf {
    root.join(".blackbird").join("vcs")
}

/// `<root>/.blackbird/vcs/objects`.
pub fn objects_dir(root: &Path) -> PathBuf {
    vcs_dir(root).join("objects")
}

/// The path an object with `id` lives at, or `InvalidPath` if `id` is not a
/// 64-character lower-case hex SHA-256 (so an id can never escape the store).
pub fn object_path(root: &Path, id: &str) -> Result<PathBuf, VcsError> {
    if !is_object_id(id) {
        return Err(VcsError::InvalidPath {
            path: id.to_string(),
            reason: "object ids are 64 lower-case hex characters (SHA-256)".to_string(),
        });
    }
    Ok(objects_dir(root).join(&id[..2]).join(&id[2..]))
}

fn io_err(path: &Path, source: std::io::Error) -> VcsError {
    VcsError::Io {
        path: path.display().to_string(),
        source,
    }
}

/// Stores `payload` and returns its id (the SHA-256 of the bytes).
///
/// Idempotent: if an object with that id already exists its bytes are read
/// back and verified, so writing over a corrupted object fails loudly
/// instead of quietly healing it.
pub fn put(root: &Path, payload: &[u8]) -> Result<String, VcsError> {
    let id = sha256_hex(payload);
    let path = object_path(root, &id)?;
    if path.exists() {
        // Verify what is there. A corrupt file must be reported and left for
        // `fsck`, not silently overwritten by the next write.
        let existing = read(root, &id)?;
        if existing != payload {
            return Err(VcsError::CorruptObject {
                id,
                reason: "stored bytes verify but differ from the payload being written"
                    .to_string(),
            });
        }
        return Ok(id);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
    }
    crate::refs::write_atomic(&path, payload)?;
    Ok(id)
}

/// Reads the object `id`, verifies its SHA-256, and returns its bytes.
pub fn read(root: &Path, id: &str) -> Result<Vec<u8>, VcsError> {
    let path = object_path(root, id)?;
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(VcsError::MissingObject {
                id: id.to_string(),
                context: format!("no object file at {}", rel_display(root, &path)),
            });
        }
        Err(e) => return Err(io_err(&path, e)),
    };
    let actual = sha256_hex(&bytes);
    if actual != id {
        return Err(VcsError::CorruptObject {
            id: id.to_string(),
            reason: format!(
                "content hashes to {actual} but the object is stored as {id} ({} bytes at {})",
                bytes.len(),
                rel_display(root, &path)
            ),
        });
    }
    Ok(bytes)
}

/// Whether an object file with `id` exists (without verifying it).
pub fn exists(root: &Path, id: &str) -> bool {
    object_path(root, id).map(|p| p.exists()).unwrap_or(false)
}

/// Lists every object file in the store as `(id, path)`. Used by `fsck` to
/// find corrupt or dangling objects that no ref reaches. A file whose name is
/// not a valid object id is returned with `id = None` via the path.
pub fn list_object_files(root: &Path) -> Result<Vec<(String, PathBuf)>, VcsError> {
    let base = objects_dir(root);
    let mut out = Vec::new();
    let dirs = match std::fs::read_dir(&base) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(io_err(&base, e)),
    };
    for entry in dirs {
        let entry = entry.map_err(|e| io_err(&base, e))?;
        let prefix_dir = entry.path();
        if !prefix_dir.is_dir() {
            continue;
        }
        let Some(prefix) = prefix_dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let inner = std::fs::read_dir(&prefix_dir).map_err(|e| io_err(&prefix_dir, e))?;
        for file in inner {
            let file = file.map_err(|e| io_err(&prefix_dir, e))?;
            let path = file.path();
            if !path.is_file() {
                continue;
            }
            let Some(rest) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let id = format!("{prefix}{rest}");
            out.push((id, path));
        }
    }
    out.sort();
    Ok(out)
}

/// Renders `path` relative to `root` with forward slashes for messages.
pub fn rel_display(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .display()
        .to_string()
        .replace('\\', "/")
}
