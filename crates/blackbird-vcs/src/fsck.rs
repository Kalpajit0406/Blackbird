//! Store integrity check: walks every ref and every referenced object.
//!
//! Every object read goes through `object::read`, so a corrupt byte in a
//! reachable object is reported by name (`CorruptObject`). `fsck` never
//! repairs: it reports.

use std::collections::BTreeSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::VcsError;
use crate::model::{self, TreeEntry};
use crate::object;
use crate::refs::{self, Head};
use crate::repo;
use crate::util::is_object_id;

/// One problem found by `fsck`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsckProblem {
    /// `corrupt_object`, `missing_object`, `bad_ref`, `bad_name`,
    /// `unparseable_object`, `bad_entry_path`, `bad_tree`.
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsckReport {
    pub ok: bool,
    /// Ref names walked (`refs/heads/<name>`), plus `HEAD` when detached.
    pub refs_checked: Vec<String>,
    pub commits_checked: usize,
    pub trees_checked: usize,
    /// Objects cited by trees (scene/aircraft/mesh/receipt/result/blob,
    /// raw blobs included) that verified.
    pub referenced_objects_checked: usize,
    /// Objects on disk that no ref reaches. Not a problem: they may be from
    /// a deleted branch or an interrupted write; listed so they are visible.
    pub dangling_objects: Vec<String>,
    pub problems: Vec<FsckProblem>,
    /// `true` when every object file's name was a valid 64-hex id.
    pub all_object_names_valid: bool,
}

fn problem(
    kind: &str,
    id: Option<&str>,
    path: Option<&str>,
    message: String,
) -> FsckProblem {
    FsckProblem {
        kind: kind.to_string(),
        id: id.map(|s| s.to_string()),
        path: path.map(|s| s.to_string()),
        message,
    }
}

/// Verifies a single entry's stored object(s) under the entry's declared kind.
fn check_entry(
    root: &Path,
    entry: &TreeEntry,
    problems: &mut Vec<FsckProblem>,
) -> usize {
    let mut checked = 0usize;
    let mut check_one = |id: &str, what: &str| {
        match object::read(root, id) {
            Ok(bytes) => {
                checked += 1;
                // Kind-specific parse check.
                match what {
                    "scene" => {
                        if let Err(e) = serde_json::from_slice::<blackbird_core::CaseScene>(&bytes) {
                            problems.push(problem(
                                "unparseable_object",
                                Some(id),
                                Some(&entry.path),
                                format!(
                                    "object `{id}` in `{}` is declared scene but does not parse as a CaseScene: {e}",
                                    entry.path
                                ),
                            ));
                        }
                    }
                    "aircraft" => {
                        match serde_json::from_slice::<blackbird_core::AircraftAssembly>(&bytes) {
                            Ok(a) => {
                                if let Err(e) = a.validate() {
                                    problems.push(problem(
                                        "unparseable_object",
                                        Some(id),
                                        Some(&entry.path),
                                        format!(
                                            "aircraft object `{id}` in `{}` fails validation: {e}",
                                            entry.path
                                        ),
                                    ));
                                }
                            }
                            Err(e) => problems.push(problem(
                                "unparseable_object",
                                Some(id),
                                Some(&entry.path),
                                format!(
                                    "object `{id}` in `{}` is declared aircraft but does not parse: {e}",
                                    entry.path
                                ),
                            )),
                        }
                    }
                    "receipt" => {
                        if let Err(e) =
                            serde_json::from_slice::<blackbird_core::RunReceipt>(&bytes)
                        {
                            problems.push(problem(
                                "unparseable_object",
                                Some(id),
                                Some(&entry.path),
                                format!(
                                    "object `{id}` in `{}` is declared receipt but does not parse: {e}",
                                    entry.path
                                ),
                            ));
                        }
                    }
                    "raw" => {}
                    "result" | "mesh" | "blob" => {}
                    _ => {}
                }
            }
            Err(VcsError::MissingObject { .. }) => problems.push(problem(
                "missing_object",
                Some(id),
                Some(&entry.path),
                format!(
                    "entry `{}` ({}) references missing object `{id}`",
                    entry.path,
                    what
                ),
            )),
            Err(VcsError::CorruptObject { reason, .. }) => problems.push(problem(
                "corrupt_object",
                Some(id),
                Some(&entry.path),
                format!(
                    "entry `{}` ({}) references corrupt object `{id}`: {reason}",
                    entry.path, what
                ),
            )),
            Err(other) => problems.push(problem(
                "io_error",
                Some(id),
                Some(&entry.path),
                format!("reading `{id}` for `{}` failed: {other}", entry.path),
            )),
        }
    };

    let kind_name = entry.kind.as_str();
    check_one(&entry.id, kind_name);
    if let Some(raw) = &entry.raw {
        check_one(raw, "raw");
    }
    if let Some(rcpt) = &entry.receipt {
        if rcpt != &entry.id {
            check_one(rcpt, "receipt");
        }
    }
    checked
}

/// Reads the store's format marker and reports whether it is supported.
fn check_format(root: &Path, problems: &mut Vec<FsckProblem>) {
    let fmt = object::vcs_dir(root).join("format");
    match std::fs::read_to_string(&fmt) {
        Ok(s) if s.trim() == refs::FORMAT_VERSION => {}
        Ok(s) => problems.push(problem(
            "bad_format",
            None,
            Some(&fmt.display().to_string()),
            format!(
                "store format is `{}` but this build reads `{}`",
                s.trim(),
                refs::FORMAT_VERSION
            ),
        )),
        Err(e) => problems.push(problem(
            "bad_format",
            None,
            Some(&fmt.display().to_string()),
            format!("cannot read format marker: {e}"),
        )),
    }
}

/// Walks every ref and object in the store, reporting missing and corrupt
/// objects by name. Never panics and never modifies the store.
pub fn fsck(root: &Path) -> Result<FsckReport, VcsError> {
    refs::require_initialized(root)?;
    let mut problems = Vec::new();
    let mut refs_checked = Vec::new();
    let mut commits_checked = 0usize;
    let mut trees_checked = 0usize;
    let mut referenced_objects_checked = 0usize;
    let mut reachable: BTreeSet<String> = BTreeSet::new();

    check_format(root, &mut problems);

    // Roots to walk: every branch tip, plus a detached HEAD.
    let mut roots: Vec<String> = Vec::new();
    for name in refs::list_branches(root)? {
        refs_checked.push(format!("refs/heads/{name}"));
        match refs::read_branch(root, &name) {
            Ok(Some(tip)) => roots.push(tip),
            Ok(None) => {}
            Err(e) => problems.push(problem(
                "bad_ref",
                None,
                Some(&format!("refs/heads/{name}")),
                format!("branch `{name}` ref is unreadable: {e}"),
            )),
        }
    }
    match refs::read_head(root) {
        Ok(Head::Detached(id)) => {
            refs_checked.push("HEAD".to_string());
            roots.push(id);
        }
        Ok(Head::Branch(name)) => {
            // An unborn branch has no ref file; nothing to walk.
            if refs::read_branch(root, &name)?.is_none() {
                refs_checked.push(format!("HEAD -> refs/heads/{name} (unborn)"));
            }
        }
        Err(e) => problems.push(problem(
            "bad_ref",
            None,
            Some("HEAD"),
            format!("HEAD is unreadable: {e}"),
        )),
    }

    // Walk commits and trees from every root.
    let mut visited_commits: BTreeSet<String> = BTreeSet::new();
    let mut visited_trees: BTreeSet<String> = BTreeSet::new();
    let mut queue: std::collections::VecDeque<String> = roots.into_iter().collect();
    while let Some(id) = queue.pop_front() {
        if !visited_commits.insert(id.clone()) {
            continue;
        }
        reachable.insert(id.clone());
        match model::read_commit(root, &id) {
            Ok(commit) => {
                commits_checked += 1;
                for p in &commit.parents {
                    queue.push_back(p.clone());
                }
                reachable.insert(commit.tree.clone());
                if !visited_trees.insert(commit.tree.clone()) {
                    continue;
                }
                match model::read_tree(root, &commit.tree) {
                    Ok(tree) => {
                        trees_checked += 1;
                        for entry in &tree.entries {
                            // Entry-level path validation is already done by
                            // read_tree; here we verify the bytes.
                            referenced_objects_checked += check_entry(root, entry, &mut problems);
                            reachable.insert(entry.id.clone());
                            if let Some(raw) = &entry.raw {
                                reachable.insert(raw.clone());
                            }
                            if let Some(r) = &entry.receipt {
                                reachable.insert(r.clone());
                            }
                        }
                    }
                    Err(VcsError::MissingObject { .. }) => {
                        problems.push(problem(
                            "missing_object",
                            Some(&commit.tree),
                            None,
                            format!(
                                "commit `{}` references missing tree `{}`",
                                crate::util::short_id(&id),
                                commit.tree
                            ),
                        ));
                    }
                    Err(VcsError::CorruptObject { reason, .. }) => {
                        problems.push(problem(
                            "corrupt_object",
                            Some(&commit.tree),
                            None,
                            format!(
                                "tree `{}` of commit `{}` is corrupt: {reason}",
                                commit.tree,
                                crate::util::short_id(&id)
                            ),
                        ));
                    }
                    Err(other) => problems.push(problem(
                        "bad_tree",
                        Some(&commit.tree),
                        None,
                        format!("reading tree `{}` failed: {other}", commit.tree),
                    )),
                }
            }
            Err(VcsError::MissingObject { .. }) => {
                problems.push(problem(
                    "missing_object",
                    Some(&id),
                    None,
                    format!("commit `{id}` is missing from the object store"),
                ));
            }
            Err(VcsError::CorruptObject { reason, .. }) => {
                problems.push(problem(
                    "corrupt_object",
                    Some(&id),
                    None,
                    format!("commit `{id}` is corrupt: {reason}"),
                ));
            }
            Err(other) => problems.push(problem(
                "unparseable_object",
                Some(&id),
                None,
                format!("commit `{id}` cannot be read: {other}"),
            )),
        }
    }

    // Every object file on disk: verify its name, and verify every
    // unreferenced object's content hash too so silent corruption of a
    // dangling object is visible. Reachable ones were already hash-checked
    // when read; an object referenced twice is checked once by the walk.
    let mut dangling_objects = Vec::new();
    let mut all_object_names_valid = true;
    let files = object::list_object_files(root)?;
    let known_prefixes: BTreeSet<String> = files
        .iter()
        .map(|(_, p)| {
            p.parent()
                .and_then(|d| d.file_name())
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default()
        })
        .collect();
    let _ = known_prefixes;
    for (id, path) in files {
        if !is_object_id(&id) {
            all_object_names_valid = false;
            problems.push(problem(
                "bad_name",
                None,
                Some(&path.display().to_string()),
                format!(
                    "object file name `{id}` is not a 64-character lower-case hex id"
                ),
            ));
            continue;
        }
        if !reachable.contains(&id) {
            dangling_objects.push(id.clone());
            match object::read(root, &id) {
                Ok(_) => {}
                Err(VcsError::CorruptObject { reason, .. }) => problems.push(problem(
                    "corrupt_object",
                    Some(&id),
                    None,
                    format!("unreferenced object `{id}` is corrupt: {reason}"),
                )),
                Err(_) => {}
            }
        }
    }

    let ok = problems.is_empty();
    Ok(FsckReport {
        ok,
        refs_checked,
        commits_checked,
        trees_checked,
        referenced_objects_checked,
        dangling_objects,
        problems,
        all_object_names_valid,
    })
}

// Silence an unused-import warning when `repo` is not needed directly.
#[allow(dead_code)]
fn _keep_repo_link() -> usize {
    let _ = repo::HeadInfo {
        kind: String::new(),
        branch: None,
        commit: None,
        short_commit: None,
        unborn: false,
    };
    0
}
