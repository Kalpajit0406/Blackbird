//! Store layout, refs and `HEAD`.
//!
//! ```text
//! .blackbird/vcs/format                 "1\n"
//! .blackbird/vcs/objects/<2>/<62>       content-addressed payloads
//! .blackbird/vcs/refs/heads/<branch>    one line: the commit id
//! .blackbird/vcs/HEAD                   "ref: refs/heads/<branch>" or a commit id
//! ```
//!
//! Every ref update is a temp file in the same directory followed by
//! `rename`, which is atomic on NTFS and POSIX for a single file.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::VcsError;
use crate::object::vcs_dir;
use crate::util::{is_object_id, validate_branch_name};

/// The store format this build reads and writes.
pub const FORMAT_VERSION: &str = "1";

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn io_err(path: &Path, source: std::io::Error) -> VcsError {
    VcsError::Io {
        path: path.display().to_string(),
        source,
    }
}

/// Writes `bytes` to `path` atomically: a unique temp file in the same
/// directory, then `rename` over the destination.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), VcsError> {
    let parent = path.parent().ok_or_else(|| VcsError::InvalidPath {
        path: path.display().to_string(),
        reason: "path has no parent directory".to_string(),
    })?;
    std::fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let n = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
    let temp = parent.join(format!(".{name}.tmp-{}-{n}", std::process::id()));
    std::fs::write(&temp, bytes).map_err(|e| io_err(&temp, e))?;
    if let Err(e) = std::fs::rename(&temp, path) {
        let _ = std::fs::remove_file(&temp);
        return Err(io_err(path, e));
    }
    Ok(())
}

fn format_path(root: &Path) -> PathBuf {
    vcs_dir(root).join("format")
}

fn head_path(root: &Path) -> PathBuf {
    vcs_dir(root).join("HEAD")
}

/// `refs/heads/<name>` under the store.
fn branch_ref_path(root: &Path, branch: &str) -> Result<PathBuf, VcsError> {
    validate_branch_name(branch)?;
    Ok(vcs_dir(root).join("refs").join("heads").join(branch))
}

/// `true` when the store has a format file (whether or not it is supported).
pub fn is_initialized(root: &Path) -> bool {
    format_path(root).exists()
}

/// Creates the store layout. Idempotent: an existing store with format `1`
/// is left untouched; a store with any other format is refused by name.
///
/// Returns `Ok(true)` when the store was created and `Ok(false)` when it
/// already existed.
pub fn init(root: &Path) -> Result<bool, VcsError> {
    let fmt = format_path(root);
    if fmt.exists() {
        let raw = std::fs::read_to_string(&fmt).map_err(|e| io_err(&fmt, e))?;
        let found = raw.trim();
        if found != FORMAT_VERSION {
            return Err(VcsError::UnsupportedFormat {
                path: fmt.display().to_string(),
                found: found.to_string(),
                expected: FORMAT_VERSION.to_string(),
            });
        }
        // Existing store: make sure the skeleton is present, do not touch
        // anything in it.
        for dir in ["objects", "refs/heads"] {
            let p = vcs_dir(root).join(dir);
            std::fs::create_dir_all(&p).map_err(|e| io_err(&p, e))?;
        }
        return Ok(false);
    }
    let base = vcs_dir(root);
    for dir in ["objects", "refs/heads"] {
        let p = base.join(dir);
        std::fs::create_dir_all(&p).map_err(|e| io_err(&p, e))?;
    }
    write_atomic(&fmt, format!("{FORMAT_VERSION}\n").as_bytes())?;
    Ok(true)
}

/// Refuses an uninitialized or unsupported store before an operation.
pub fn require_initialized(root: &Path) -> Result<(), VcsError> {
    let fmt = format_path(root);
    if !fmt.exists() {
        return Err(VcsError::NotInitialized {
            path: fmt.display().to_string(),
        });
    }
    let raw = std::fs::read_to_string(&fmt).map_err(|e| io_err(&fmt, e))?;
    let found = raw.trim();
    if found != FORMAT_VERSION {
        return Err(VcsError::UnsupportedFormat {
            path: fmt.display().to_string(),
            found: found.to_string(),
            expected: FORMAT_VERSION.to_string(),
        });
    }
    Ok(())
}

/// What HEAD points at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Head {
    /// On a branch: `refs/heads/<name>`. The branch may not exist yet in a
    /// freshly initialized store (an unborn branch).
    Branch(String),
    /// Detached at a commit id.
    Detached(String),
}

/// Reads HEAD. An uninitialized store is `NotInitialized`.
pub fn read_head(root: &Path) -> Result<Head, VcsError> {
    require_initialized(root)?;
    let path = head_path(root);
    let raw = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // Tolerate a store whose HEAD was removed: treat as unborn `main`,
            // never guess a commit.
            return Ok(Head::Branch("main".to_string()));
        }
        Err(e) => return Err(io_err(&path, e)),
    };
    let line = raw.trim();
    if let Some(rest) = line.strip_prefix("ref:") {
        let target = rest.trim();
        let name = target.strip_prefix("refs/heads/").ok_or_else(|| VcsError::InvalidRef {
            name: target.to_string(),
            reason: "HEAD must point at `refs/heads/<branch>`".to_string(),
        })?;
        validate_branch_name(name)?;
        return Ok(Head::Branch(name.to_string()));
    }
    if is_object_id(line) {
        return Ok(Head::Detached(line.to_string()));
    }
    Err(VcsError::InvalidRef {
        name: line.to_string(),
        reason: "HEAD is neither `ref: refs/heads/<branch>` nor a 64-hex commit id".to_string(),
    })
}

/// Writes HEAD atomically.
pub fn write_head(root: &Path, head: &Head) -> Result<(), VcsError> {
    let text = match head {
        Head::Branch(name) => {
            validate_branch_name(name)?;
            format!("ref: refs/heads/{name}\n")
        }
        Head::Detached(id) => {
            if !is_object_id(id) {
                return Err(VcsError::InvalidPath {
                    path: id.clone(),
                    reason: "detached HEAD needs a 64-hex commit id".to_string(),
                });
            }
            format!("{id}\n")
        }
    };
    write_atomic(&head_path(root), text.as_bytes())
}

/// Reads a branch's tip commit id, or `None` if the branch has no ref file
/// (an unborn branch).
pub fn read_branch(root: &Path, branch: &str) -> Result<Option<String>, VcsError> {
    let path = branch_ref_path(root, branch)?;
    let raw = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_err(&path, e)),
    };
    let line = raw.trim();
    if !is_object_id(line) {
        return Err(VcsError::InvalidRef {
            name: branch.to_string(),
            reason: format!(
                "branch ref `{}` contains `{line}`, which is not a 64-hex commit id",
                path.display()
            ),
        });
    }
    Ok(Some(line.to_string()))
}

/// Writes a branch ref atomically.
pub fn write_branch(root: &Path, branch: &str, commit: &str) -> Result<(), VcsError> {
    let path = branch_ref_path(root, branch)?;
    if !is_object_id(commit) {
        return Err(VcsError::InvalidPath {
            path: commit.to_string(),
            reason: "a branch ref must hold a 64-hex commit id".to_string(),
        });
    }
    write_atomic(&path, format!("{commit}\n").as_bytes())
}

/// Deletes a branch ref file. `BranchNotFound` if it does not exist.
pub fn delete_branch(root: &Path, branch: &str) -> Result<(), VcsError> {
    let path = branch_ref_path(root, branch)?;
    match std::fs::remove_file(&path) {
        Ok(()) => {
            // Prune empty parent directories under refs/heads (a branch name
            // with `/` creates them); stop before refs/heads itself.
            let heads = vcs_dir(root).join("refs").join("heads");
            let mut cur = path.parent().map(|p| p.to_path_buf());
            while let Some(dir) = cur {
                if dir == heads || !dir.starts_with(&heads) {
                    break;
                }
                if std::fs::remove_dir(&dir).is_err() {
                    break;
                }
                cur = dir.parent().map(|p| p.to_path_buf());
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(VcsError::BranchNotFound {
            name: branch.to_string(),
        }),
        Err(e) => Err(io_err(&path, e)),
    }
}

/// Every branch that has a ref file, sorted by name.
pub fn list_branches(root: &Path) -> Result<Vec<String>, VcsError> {
    require_initialized(root)?;
    let heads = vcs_dir(root).join("refs").join("heads");
    let mut out = Vec::new();
    collect_refs(&heads, &heads, &mut out)?;
    out.sort();
    Ok(out)
}

fn collect_refs(base: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), VcsError> {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(io_err(dir, e)),
    };
    for entry in entries {
        let entry = entry.map_err(|e| io_err(dir, e))?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        // Skip temp files from an interrupted atomic write.
        if name.starts_with('.') && name.contains(".tmp-") {
            continue;
        }
        if path.is_dir() {
            collect_refs(base, &path, out)?;
        } else if path.is_file() {
            if let Ok(rel) = path.strip_prefix(base) {
                let branch = rel
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().to_string())
                    .collect::<Vec<_>>()
                    .join("/");
                out.push(branch);
            }
        }
    }
    Ok(())
}
