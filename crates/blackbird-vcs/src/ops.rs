//! Working-tree operations: status, checkout, restore, diff, merge.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use blackbird_core::{AircraftAssembly, CaseScene};

use crate::diff::{
    self, ChangeKind, DiffResult, DiffSummary, FileDiff, FileSummary, RevisionLabel, Side,
};
use crate::error::VcsError;
use crate::merge::{self, ConflictKind, MergeConflict};
use crate::model::{self, Commit, Tree, TreeEntry};
use crate::object::{self, ObjectKind};
use crate::refs::{self, Head};
use crate::repo::{self, HeadInfo};
use crate::snapshot::{self, WorkingFile};
use crate::util::{now_rfc3339, short_id, validate_rel_path, validate_timestamp};

fn io_err(path: &Path, source: std::io::Error) -> VcsError {
    VcsError::Io {
        path: path.display().to_string(),
        source,
    }
}

// ---------------------------------------------------------------------------
// status
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatusEntry {
    pub path: String,
    pub kind: ObjectKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub working_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub working_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatusResult {
    pub head: HeadInfo,
    /// `true` when `modified`, `added` and `deleted` are all empty.
    pub clean: bool,
    pub modified: Vec<StatusEntry>,
    pub added: Vec<StatusEntry>,
    pub deleted: Vec<StatusEntry>,
    /// What the comparison is against: path -> file SHA-256 for HEAD's tree
    /// (empty on an unborn branch). Content hashes, never mtimes.
    pub compared_by: String,
}

/// Paths that differ between the working tree and `tree`, limited to paths
/// the tree already tracks (a tracked file modified or deleted). Used by the
/// dirty-working-tree guards for checkout/merge.
pub fn tracked_changes(root: &Path, tree: &Tree) -> Result<Vec<String>, VcsError> {
    let mut out = Vec::new();
    for entry in &tree.entries {
        let abs = root.join(&entry.path);
        match std::fs::read(&abs) {
            Ok(bytes) => {
                if crate::util::sha256_hex(&bytes) != entry.file_hash() {
                    out.push(entry.path.clone());
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                out.push(entry.path.clone());
            }
            Err(e) => return Err(io_err(&abs, e)),
        }
    }
    out.sort();
    Ok(out)
}

/// `status`: modified / added / deleted against HEAD by content hash.
pub fn status(root: &Path) -> Result<StatusResult, VcsError> {
    refs::require_initialized(root)?;
    let head = repo::head_info(root)?;
    let (tree, _) = repo::head_tree(root)?;
    let head_paths: Vec<String> = tree.entries.iter().map(|e| e.path.clone()).collect();
    let mut paths: Vec<String> = snapshot::discover_paths(root, &head_paths)?;
    for p in &head_paths {
        if !paths.contains(p) {
            paths.push(p.clone());
        }
    }
    paths.sort();
    paths.dedup();

    let mut modified = Vec::new();
    let mut added = Vec::new();
    let mut deleted = Vec::new();
    for rel in paths {
        let entry = tree.find(&rel);
        let abs = root.join(&rel);
        if abs.is_file() {
            let file = WorkingFile::load(root, &rel)?;
            let class = snapshot::classify_working(root, &rel, &file.bytes)?;
            match entry {
                None => added.push(StatusEntry {
                    path: rel,
                    kind: class.kind,
                    head_id: None,
                    working_id: Some(class.id),
                    head_sha256: None,
                    working_sha256: Some(file.file_hash),
                }),
                Some(e) => {
                    if e.file_hash() != file.file_hash {
                        modified.push(StatusEntry {
                            path: rel,
                            kind: class.kind,
                            head_id: Some(e.id.clone()),
                            working_id: Some(class.id),
                            head_sha256: Some(e.file_hash().to_string()),
                            working_sha256: Some(file.file_hash),
                        });
                    }
                }
            }
        } else if let Some(e) = entry {
            deleted.push(StatusEntry {
                path: rel,
                kind: e.kind,
                head_id: Some(e.id.clone()),
                working_id: None,
                head_sha256: Some(e.file_hash().to_string()),
                working_sha256: None,
            });
        }
    }
    let clean = modified.is_empty() && added.is_empty() && deleted.is_empty();
    Ok(StatusResult {
        head,
        clean,
        modified,
        added,
        deleted,
        compared_by: "sha256".to_string(),
    })
}

// ---------------------------------------------------------------------------
// checkout
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CheckoutResult {
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    pub detached: bool,
    pub commit: String,
    pub short_commit: String,
    pub previous_head: HeadInfo,
    pub already_there: bool,
    pub forced: bool,
    pub files_written: Vec<String>,
    pub files_removed: Vec<String>,
    pub message: String,
}

/// The write/remove plan for moving from `old` to `target`, keeping local
/// untouched-path edits and refusing collisions unless forced.
struct CheckoutPlan {
    collisions: Vec<String>,
    writes: Vec<TreeEntry>,
    removals: Vec<String>,
}

fn plan_checkout(root: &Path, old: &Tree, target: &Tree) -> Result<CheckoutPlan, VcsError> {
    let old_paths: Vec<String> = old.entries.iter().map(|e| e.path.clone()).collect();
    let target_paths: Vec<String> = target.entries.iter().map(|e| e.path.clone()).collect();
    let mut extra = old_paths.clone();
    for p in &target_paths {
        if !extra.contains(p) {
            extra.push(p.clone());
        }
    }
    let working = snapshot::working_hashes(root, &extra)?;
    let mut collisions = Vec::new();
    let mut writes = Vec::new();
    let mut removals = Vec::new();

    for entry in &target.entries {
        let old_entry = old.find(&entry.path);
        // Identical on both sides: leave the working file alone, so a local
        // edit to a file the target does not touch survives the switch.
        if let Some(o) = old_entry {
            if o.file_hash() == entry.file_hash() {
                continue;
            }
        }
        match working.get(&entry.path) {
            Some(w) if w == entry.file_hash() => {
                // Already the target content on disk.
                writes.push(entry.clone());
            }
            Some(w) => match old_entry {
                Some(o) if o.file_hash() == w => {
                    // Unmodified relative to HEAD: safe to update.
                    writes.push(entry.clone());
                }
                _ => collisions.push(entry.path.clone()),
            },
            None => match old_entry {
                // Deleted locally and the target changes the file: writing it
                // would resurrect something the user removed.
                Some(_) => collisions.push(entry.path.clone()),
                // New in the target and not on disk: plain write.
                None => writes.push(entry.clone()),
            },
        }
    }
    for entry in &old.entries {
        if target.find(&entry.path).is_some() {
            continue;
        }
        match working.get(&entry.path) {
            Some(w) if w == entry.file_hash() => removals.push(entry.path.clone()),
            Some(_) => collisions.push(entry.path.clone()),
            None => {} // already gone from disk
        }
    }
    collisions.sort();
    collisions.dedup();
    Ok(CheckoutPlan {
        collisions,
        writes,
        removals,
    })
}

/// Materialises a target tree over `old`, respecting the plan.
fn apply_plan(root: &Path, target: &Tree, plan: &CheckoutPlan, force: bool) -> Result<(Vec<String>, Vec<String>), VcsError> {
    let mut written = Vec::new();
    let mut removed = Vec::new();
    if force {
        for entry in &target.entries {
            snapshot::materialise_entry(root, entry)?;
            written.push(entry.path.clone());
        }
        let target_paths: BTreeSet<&str> = target.entries.iter().map(|e| e.path.as_str()).collect();
        // Remove every tracked path of the old tree that is not in target.
        // The caller passes removals as old-only paths in plan.removals when
        // they existed on disk; with --force we remove them regardless.
        for rel in &plan.removals {
            if target_paths.contains(rel.as_str()) {
                continue;
            }
            let abs = snapshot::ensure_inside_root(root, rel)?;
            match std::fs::remove_file(&abs) {
                Ok(()) => removed.push(rel.clone()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(io_err(&abs, e)),
            }
        }
        return Ok((written, removed));
    }
    for entry in &plan.writes {
        snapshot::materialise_entry(root, entry)?;
        written.push(entry.path.clone());
    }
    for rel in &plan.removals {
        let abs = snapshot::ensure_inside_root(root, rel)?;
        match std::fs::remove_file(&abs) {
            Ok(()) => removed.push(rel.clone()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_err(&abs, e)),
        }
    }
    Ok((written, removed))
}

/// Checks out a branch or commit. Refuses to overwrite locally modified
/// files that the target would change or delete, listing them, unless
/// `force` is set. Detached HEAD is allowed and reported.
pub fn checkout(root: &Path, target: &str, force: bool) -> Result<CheckoutResult, VcsError> {
    refs::require_initialized(root)?;
    let target = target.trim();
    if target.is_empty() {
        return Err(VcsError::BadArgument {
            message: "checkout needs a branch or commit".to_string(),
        });
    }
    let previous_head = repo::head_info(root)?;
    let branch = target.to_string();
    let branch_tip = refs::read_branch(root, &branch)?;
    let (new_head, commit_id) = match branch_tip {
        Some(tip) => (Head::Branch(branch.clone()), tip),
        None => {
            let id = repo::resolve_revision(root, target)?;
            (Head::Detached(id.clone()), id)
        }
    };
    let target_commit = model::read_commit(root, &commit_id)?;
    let target_tree = model::read_tree(root, &target_commit.tree)?;
    let (old_tree, old_commit) = repo::head_tree(root)?;
    let already_there = previous_head.commit.as_deref() == Some(commit_id.as_str())
        && match (&new_head, &previous_head.branch) {
            (Head::Branch(b), Some(pb)) => b == pb,
            (Head::Detached(_), None) => true,
            _ => false,
        };

    // With --force, the plan removals must include every old-only path so
    // local modifications are discarded. Without force, plan_checkout's
    // collisions gate the switch.
    let mut plan = plan_checkout(root, &old_tree, &target_tree)?;
    let mut forced_discarded = Vec::new();
    if force {
        // Under force, collect old-only paths that exist on disk.
        let mut old_only = Vec::new();
        for entry in &old_tree.entries {
            if target_tree.find(&entry.path).is_none() && root.join(&entry.path).is_file() {
                old_only.push(entry.path.clone());
            }
        }
        plan.removals = old_only;
        // Also report what local changes the force discarded.
        let mut discards = plan.collisions.clone();
        for p in tracked_changes(root, &old_tree)? {
            if !discards.contains(&p) {
                discards.push(p);
            }
        }
        discards.sort();
        forced_discarded = discards;
    } else if !plan.collisions.is_empty() {
        return Err(VcsError::LocalChanges {
            paths: plan.collisions.clone(),
        });
    }

    if already_there && !force {
        refs::write_head(root, &new_head)?;
        return Ok(CheckoutResult {
            target: target.to_string(),
            branch: match &new_head {
                Head::Branch(b) => Some(b.clone()),
                Head::Detached(_) => None,
            },
            detached: matches!(new_head, Head::Detached(_)),
            short_commit: short_id(&commit_id),
            commit: commit_id,
            previous_head,
            already_there: true,
            forced: false,
            files_written: Vec::new(),
            files_removed: Vec::new(),
            message: format!("already at {}", short_id(&target_commit.tree)),
        });
    }
    let _ = old_commit;

    let (written, removed) = apply_plan(root, &target_tree, &plan, force)?;
    refs::write_head(root, &new_head)?;
    let detached = matches!(new_head, Head::Detached(_));
    let message = if detached {
        format!(
            "HEAD is now detached at {} — it points at a commit, not a branch; create one with \
             `blackbird vcs branch <name>` to keep work from here",
            short_id(&commit_id)
        )
    } else {
        format!(
            "switched to branch `{}` at {}",
            target,
            short_id(&commit_id)
        )
    };
    Ok(CheckoutResult {
        target: target.to_string(),
        branch: match &new_head {
            Head::Branch(b) => Some(b.clone()),
            Head::Detached(_) => None,
        },
        detached,
        short_commit: short_id(&commit_id),
        commit: commit_id,
        previous_head,
        already_there: false,
        forced: force && !forced_discarded.is_empty(),
        files_written: written,
        files_removed: removed,
        message,
    })
}

// ---------------------------------------------------------------------------
// restore
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RestoreResult {
    pub commit: String,
    pub short_commit: String,
    pub restored: Vec<String>,
    pub head: HeadInfo,
}

/// Restores named paths from `rev` into the working tree. Only the named
/// paths are written; HEAD does not move.
pub fn restore(root: &Path, rev: &str, paths: &[String]) -> Result<RestoreResult, VcsError> {
    refs::require_initialized(root)?;
    if paths.is_empty() {
        return Err(VcsError::BadArgument {
            message: "restore needs at least one path (`-- <path>...`)".to_string(),
        });
    }
    let commit_id = repo::resolve_revision(root, rev)?;
    let commit = model::read_commit(root, &commit_id)?;
    let tree = model::read_tree(root, &commit.tree)?;
    let mut restored = Vec::new();
    for raw in paths {
        let rel = validate_rel_path(raw)?;
        let entry = tree.find(&rel).ok_or_else(|| VcsError::PathNotInCommit {
            path: rel.clone(),
            commit: short_id(&commit_id),
        })?;
        snapshot::materialise_entry(root, entry)?;
        restored.push(rel);
    }
    Ok(RestoreResult {
        short_commit: short_id(&commit_id),
        commit: commit_id,
        restored,
        head: repo::head_info(root)?,
    })
}

// ---------------------------------------------------------------------------
// diff
// ---------------------------------------------------------------------------

/// Lightweight per-path identity, enough to decide what changed.
#[derive(Debug, Clone)]
struct Light {
    kind: ObjectKind,
    id: String,
    file_sha: String,
    stored: Option<TreeEntry>,
}

impl Light {
    fn from_entry(entry: &TreeEntry) -> Self {
        Light {
            kind: entry.kind,
            id: entry.id.clone(),
            file_sha: entry.file_hash().to_string(),
            stored: Some(entry.clone()),
        }
    }

    fn load_bytes(&self, root: &Path, rel: &str) -> Result<Vec<u8>, VcsError> {
        match &self.stored {
            Some(entry) => snapshot::entry_bytes(root, entry),
            None => {
                let file = WorkingFile::load(root, rel)?;
                Ok(file.bytes)
            }
        }
    }
}

enum Source {
    Commit {
        tree: Tree,
    },
    Working {
        map: BTreeMap<String, Light>,
    },
}

fn load_working_map(root: &Path, extra: &[String]) -> Result<BTreeMap<String, Light>, VcsError> {
    let mut paths = snapshot::discover_paths(root, extra)?;
    for p in extra {
        if !paths.contains(p) {
            paths.push(p.clone());
        }
    }
    paths.sort();
    paths.dedup();
    let mut map = BTreeMap::new();
    for rel in paths {
        let abs = root.join(&rel);
        if !abs.is_file() {
            continue;
        }
        let file = WorkingFile::load(root, &rel)?;
        let class = snapshot::classify_working(root, &rel, &file.bytes)?;
        map.insert(
            rel,
            Light {
                kind: class.kind,
                id: class.id,
                file_sha: class.file_sha256,
                stored: None,
            },
        );
    }
    Ok(map)
}

fn resolve_side(root: &Path, label: Option<&str>) -> Result<(RevisionLabel, Source), VcsError> {
    match label {
        None => {
            let (tree, _) = repo::head_tree(root)?;
            let extra: Vec<String> = tree.entries.iter().map(|e| e.path.clone()).collect();
            Ok((
                RevisionLabel {
                    label: "working".to_string(),
                    commit: None,
                },
                Source::Working {
                    map: load_working_map(root, &extra)?,
                },
            ))
        }
        Some(l) if l.eq_ignore_ascii_case("working") || l.eq_ignore_ascii_case("worktree") => {
            let (tree, _) = repo::head_tree(root)?;
            let extra: Vec<String> = tree.entries.iter().map(|e| e.path.clone()).collect();
            Ok((
                RevisionLabel {
                    label: "working".to_string(),
                    commit: None,
                },
                Source::Working {
                    map: load_working_map(root, &extra)?,
                },
            ))
        }
        Some(rev) => {
            let id = repo::resolve_revision(root, rev)?;
            let commit = model::read_commit(root, &id)?;
            let tree = model::read_tree(root, &commit.tree)?;
            let label = RevisionLabel {
                label: rev.to_string(),
                commit: Some(id),
            };
            Ok((label, Source::Commit { tree }))
        }
    }
}

fn source_lights(source: &Source) -> BTreeMap<String, Light> {
    match source {
        Source::Commit { tree, .. } => tree
            .entries
            .iter()
            .map(|e| (e.path.clone(), Light::from_entry(e)))
            .collect(),
        Source::Working { map } => map.clone(),
    }
}

/// `diff [a] [b]`: with no arguments the working tree against HEAD; with one
/// argument the working tree against that revision; with two, a against b.
/// `"working"` names the working tree explicitly.
pub fn diff(
    root: &Path,
    a: Option<&str>,
    b: Option<&str>,
) -> Result<DiffResult, VcsError> {
    refs::require_initialized(root)?;
    let (a_label, a_source, b_label, b_source) = match (a, b) {
        (None, None) => {
            let (l, s) = resolve_side(root, Some("HEAD"))?;
            let (lb, sb) = resolve_side(root, None)?;
            (l, s, lb, sb)
        }
        (Some(x), None) => {
            let (l, s) = resolve_side(root, Some(x))?;
            let (lb, sb) = resolve_side(root, None)?;
            (l, s, lb, sb)
        }
        (Some(x), Some(y)) => {
            let (l, s) = resolve_side(root, Some(x))?;
            let (lb, sb) = resolve_side(root, Some(y))?;
            (l, s, lb, sb)
        }
        (None, Some(y)) => {
            let (l, s) = resolve_side(root, Some("HEAD"))?;
            let (lb, sb) = resolve_side(root, Some(y))?;
            (l, s, lb, sb)
        }
    };
    let left = source_lights(&a_source);
    let right = source_lights(&b_source);
    let mut paths: BTreeSet<String> = left.keys().cloned().collect();
    paths.extend(right.keys().cloned());

    let mut files = Vec::new();
    let mut added = 0usize;
    let mut removed = 0usize;
    let mut modified = 0usize;
    let mut unchanged = 0usize;
    for path in paths {
        let l = left.get(&path);
        let r = right.get(&path);
        match (l, r) {
            (Some(l), Some(r)) => {
                if l.file_sha == r.file_sha && l.kind == r.kind {
                    unchanged += 1;
                    continue;
                }
                let lb = l.load_bytes(root, &path)?;
                let rb = r.load_bytes(root, &path)?;
                let before = Side {
                    kind: l.kind,
                    id: l.id.clone(),
                    file_sha256: l.file_sha.clone(),
                    bytes: lb,
                };
                let after = Side {
                    kind: r.kind,
                    id: r.id.clone(),
                    file_sha256: r.file_sha.clone(),
                    bytes: rb,
                };
                let fd = diff::diff_changed_path(&path, &before, &after)?;
                modified += 1;
                files.push(fd);
            }
            (Some(l), None) => {
                removed += 1;
                files.push(FileDiff {
                    path: path.clone(),
                    change: ChangeKind::Removed,
                    kind: l.kind,
                    before_id: Some(l.id.clone()),
                    after_id: None,
                    before_sha256: Some(l.file_sha.clone()),
                    after_sha256: None,
                    fields: Vec::new(),
                    mesh: None,
                    receipt: None,
                    binary: None,
                });
            }
            (None, Some(r)) => {
                added += 1;
                files.push(FileDiff {
                    path: path.clone(),
                    change: ChangeKind::Added,
                    kind: r.kind,
                    before_id: None,
                    after_id: Some(r.id.clone()),
                    before_sha256: None,
                    after_sha256: Some(r.file_sha.clone()),
                    fields: Vec::new(),
                    mesh: None,
                    receipt: None,
                    binary: None,
                });
            }
            (None, None) => {}
        }
    }
    Ok(DiffResult {
        a: a_label,
        b: b_label,
        summary: DiffSummary {
            files_added: added,
            files_removed: removed,
            files_modified: modified,
            files_unchanged: unchanged,
        },
        files,
        only_changes_listed: true,
    })
}

/// Lists changed path summaries without building the full diff payloads.
/// Used by the UI and by batch callers.
pub fn changed_summary(result: &DiffResult) -> Vec<FileSummary> {
    result
        .files
        .iter()
        .map(|f| FileSummary {
            path: f.path.clone(),
            change: f.change,
            kind: f.kind,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// merge
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct MergeOptions {
    pub message: Option<String>,
    pub author: Option<String>,
    pub timestamp: Option<String>,
    /// `None` (never guess), `Some("ours")` or `Some("theirs")`: an explicit
    /// choice that resolves every conflicting file to that side and is
    /// recorded in the merge commit message and `merge_strategy`.
    pub strategy: Option<String>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MergeResult {
    /// `"up_to_date"`, `"fast_forward"`, `"merged"` or `"conflict"`.
    pub status: String,
    pub ours: String,
    pub theirs: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
    pub fast_forward: bool,
    pub merged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy: Option<String>,
    /// Conflicts found. With a strategy they are listed here as what the
    /// strategy resolved; without one a non-empty list means nothing was
    /// committed and HEAD did not move.
    pub conflicts: Vec<MergeConflict>,
    pub resolved_by_strategy: usize,
    pub files_changed: Vec<String>,
    pub message: String,
    pub head: HeadInfo,
}

fn label_for(head: &HeadInfo) -> String {
    head.branch
        .clone()
        .unwrap_or_else(|| "HEAD (detached)".to_string())
}

fn write_head_to_commit(root: &Path, commit: &str) -> Result<(), VcsError> {
    let head = refs::read_head(root)?;
    match head {
        Head::Branch(branch) => refs::write_branch(root, &branch, commit),
        Head::Detached(_) => refs::write_head(root, &Head::Detached(commit.to_string())),
    }
}

/// `true` when `new_tree` has the exact same files as `old_tree`.
fn tree_changed(old: &Tree, new: &Tree) -> Vec<String> {
    let mut names = BTreeSet::new();
    for e in &old.entries {
        names.insert(e.path.clone());
    }
    for e in &new.entries {
        names.insert(e.path.clone());
    }
    let mut out = Vec::new();
    for p in names {
        let a = old.find(&p);
        let b = new.find(&p);
        let same = match (a, b) {
            (Some(x), Some(y)) => repo::entries_equal(x, y),
            _ => false,
        };
        if !same {
            out.push(p);
        }
    }
    out
}

/// Merges `branch` (a branch name or any revision) into HEAD.
pub fn merge(root: &Path, branch: &str, options: &MergeOptions) -> Result<MergeResult, VcsError> {
    refs::require_initialized(root)?;
    let strategy = match options.strategy.as_deref() {
        None => None,
        Some("ours") => Some("ours".to_string()),
        Some("theirs") => Some("theirs".to_string()),
        Some(other) => {
            return Err(VcsError::BadStrategy {
                strategy: other.to_string(),
            })
        }
    };
    let head = repo::head_info(root)?;
    let Some(ours_id) = head.commit.clone() else {
        return Err(VcsError::NothingToCommit {
            reason: "HEAD has no commits yet; commit before merging".to_string(),
        });
    };
    let theirs_id = repo::resolve_revision(root, branch)?;
    if theirs_id == ours_id {
        return Ok(MergeResult {
            status: "up_to_date".to_string(),
            short_commit: Some(short_id(&theirs_id)),
            commit: Some(theirs_id.clone()),
            theirs: theirs_id,
            ours: ours_id,
            base: None,
            fast_forward: false,
            merged: false,
            strategy: None,
            conflicts: Vec::new(),
            resolved_by_strategy: 0,
            files_changed: Vec::new(),
            message: "already up to date".to_string(),
            head,
        });
    }
    if repo::is_ancestor(root, &theirs_id, &ours_id)? {
        // HEAD already contains theirs: up to date.
        return Ok(MergeResult {
            status: "up_to_date".to_string(),
            ours: ours_id,
            theirs: theirs_id.clone(),
            base: None,
            fast_forward: false,
            merged: false,
            commit: Some(theirs_id.clone()),
            short_commit: Some(short_id(&theirs_id)),
            strategy: None,
            conflicts: Vec::new(),
            resolved_by_strategy: 0,
            files_changed: Vec::new(),
            message: "already up to date (branch is an ancestor of HEAD)".to_string(),
            head,
        });
    }
    let ours_commit = model::read_commit(root, &ours_id)?;
    let theirs_commit = model::read_commit(root, &theirs_id)?;
    let ours_tree = model::read_tree(root, &ours_commit.tree)?;
    let theirs_tree = model::read_tree(root, &theirs_commit.tree)?;

    // Working tree must be clean relative to HEAD before any merge.
    let dirty = tracked_changes(root, &ours_tree)?;
    if !dirty.is_empty() {
        return Err(VcsError::DirtyWorkingTree { paths: dirty });
    }

    if repo::is_ancestor(root, &ours_id, &theirs_id)? {
        // Fast-forward: ours is an ancestor of theirs. Move HEAD and
        // materialise theirs over ours.
        let plan = plan_checkout(root, &ours_tree, &theirs_tree)?;
        if !plan.collisions.is_empty() {
            return Err(VcsError::DirtyWorkingTree {
                paths: plan.collisions,
            });
        }
        let (_, _) = apply_plan(root, &theirs_tree, &plan, false)?;
        write_head_to_commit(root, &theirs_id)?;
        let changed = tree_changed(&ours_tree, &theirs_tree);
        return Ok(MergeResult {
            status: "fast_forward".to_string(),
            short_commit: Some(short_id(&theirs_id)),
            commit: Some(theirs_id.clone()),
            theirs: theirs_id.clone(),
            ours: ours_id.clone(),
            base: Some(ours_id.clone()),
            fast_forward: true,
            merged: true,
            strategy: None,
            conflicts: Vec::new(),
            resolved_by_strategy: 0,
            files_changed: changed,
            message: format!(
                "fast-forward: moved {} to {} (no merge commit needed)",
                label_for(&head),
                short_id(&theirs_id)
            ),
            head: repo::head_info(root)?,
        });
    }

    let base_id = repo::merge_base(root, &ours_id, &theirs_id)?.ok_or_else(|| {
        VcsError::BadArgument {
            message: format!(
                "refusing to merge `{branch}`: it shares no history with HEAD (no merge base)"
            ),
        }
    })?;
    let base_commit = model::read_commit(root, &base_id)?;
    let base_tree = model::read_tree(root, &base_commit.tree)?;

    let mut paths: BTreeSet<String> = BTreeSet::new();
    for e in &base_tree.entries {
        paths.insert(e.path.clone());
    }
    for e in &ours_tree.entries {
        paths.insert(e.path.clone());
    }
    for e in &theirs_tree.entries {
        paths.insert(e.path.clone());
    }

    let mut merged_entries: Vec<TreeEntry> = Vec::new();
    let mut conflicts: Vec<MergeConflict> = Vec::new();
    let mut resolved_by_strategy = 0usize;

    for path in paths {
        let b = base_tree.find(&path);
        let o = ours_tree.find(&path);
        let t = theirs_tree.find(&path);
        let same_ot = match (o, t) {
            (Some(x), Some(y)) => repo::entries_equal(x, y),
            (None, None) => true,
            _ => false,
        };
        if same_ot {
            if let Some(e) = o {
                merged_entries.push(e.clone());
            }
            continue;
        }
        let same_ob = match (o, b) {
            (Some(x), Some(y)) => repo::entries_equal(x, y),
            (None, None) => true,
            _ => false,
        };
        if same_ob {
            if let Some(e) = t {
                merged_entries.push(e.clone());
            }
            continue;
        }
        let same_tb = match (t, b) {
            (Some(x), Some(y)) => repo::entries_equal(x, y),
            (None, None) => true,
            _ => false,
        };
        if same_tb {
            if let Some(e) = o {
                merged_entries.push(e.clone());
            }
            continue;
        }

        // Both sides changed the path differently.
        let kind = o
            .map(|e| e.kind)
            .or_else(|| t.map(|e| e.kind))
            .or_else(|| b.map(|e| e.kind))
            .unwrap_or(ObjectKind::Blob);
        let mergeable = match (o, t) {
            (Some(oe), Some(te)) => {
                kind == ObjectKind::Scene
                    || kind == ObjectKind::Aircraft
                    || (kind == ObjectKind::Blob
                        && path.to_ascii_lowercase().ends_with(".json"))
                    || ((oe.kind == ObjectKind::Blob || te.kind == ObjectKind::Blob)
                        && path.to_ascii_lowercase().ends_with(".json"))
            }
            _ => false,
        };
        let mut file_conflicts: Vec<MergeConflict> = Vec::new();
        let mut merged_entry: Option<TreeEntry> = None;

        if mergeable {
            let (oe, te) = (o.unwrap(), t.unwrap());
            let parse = |e: Option<&TreeEntry>| -> Result<Option<serde_json::Value>, VcsError> {
                match e {
                    None => Ok(None),
                    Some(en) => {
                        let bytes = snapshot::entry_bytes(root, en)?;
                        match serde_json::from_slice::<serde_json::Value>(&bytes) {
                            Ok(v) => Ok(Some(v)),
                            Err(_) => Ok(None),
                        }
                    }
                }
            };
            let bv = parse(b)?;
            let ov = parse(Some(oe))?;
            let tv = parse(Some(te))?;
            // All present sides must parse; a None value where an entry
            // exists (or a non-object where the scene gate needs one) is an
            // InvalidJson conflict.
            let parse_ok = (b.is_none() || bv.is_some())
                && ov.is_some()
                && tv.is_some();
            if !parse_ok {
                file_conflicts.push(MergeConflict {
                    path: path.clone(),
                    json_path: String::new(),
                    kind: ConflictKind::InvalidJson,
                    base: None,
                    ours: None,
                    theirs: None,
                    ours_object: Some(oe.id.clone()),
                    theirs_object: Some(te.id.clone()),
                    base_object: b.map(|e| e.id.clone()),
                    rendered: format!(
                        "{path}: not mergeable JSON on one side (base {}, ours {}, theirs {})",
                        b.map(|e| short_id(&e.id)).unwrap_or_else(|| "(absent)".to_string()),
                        short_id(&oe.id),
                        short_id(&te.id)
                    ),
                });
            } else {
                let (merged_value, raw) = merge::merge_json(bv.as_ref(), ov.as_ref(), tv.as_ref());
                if !raw.is_empty() {
                    file_conflicts.extend(merge::into_conflicts(&path, raw));
                } else {
                    // Validate and store the merged JSON under its kind.
                    match build_merged_entry(root, &path, kind, &merged_value) {
                        Ok(entry) => merged_entry = Some(entry),
                        Err(e) => file_conflicts.push(MergeConflict {
                            path: path.clone(),
                            json_path: String::new(),
                            kind: ConflictKind::InvalidJson,
                            base: None,
                            ours: Some(ov.clone().unwrap_or(serde_json::Value::Null)),
                            theirs: Some(tv.clone().unwrap_or(serde_json::Value::Null)),
                            ours_object: Some(oe.id.clone()),
                            theirs_object: Some(te.id.clone()),
                            base_object: b.map(|e| e.id.clone()),
                            rendered: format!(
                                "{path}: merged JSON is not a valid {}: {e}",
                                kind.as_str()
                            ),
                        }),
                    }
                }
            }
        } else if o.is_none() || t.is_none() {
            // Delete/modify on JSON files still names the JSON path; other
            // kinds also use ModifyDelete at the file root.
            file_conflicts.push(MergeConflict {
                path: path.clone(),
                json_path: String::new(),
                kind: ConflictKind::ModifyDelete,
                base: None,
                ours: None,
                theirs: None,
                ours_object: o.map(|e| e.id.clone()),
                theirs_object: t.map(|e| e.id.clone()),
                base_object: b.map(|e| e.id.clone()),
                rendered: format!(
                    "{path}: modified on one side, deleted on the other (base {}, ours {}, theirs {})",
                    b.map(|e| short_id(&e.id)).unwrap_or_else(|| "(absent)".to_string()),
                    o.map(|e| short_id(&e.id)).unwrap_or_else(|| "(deleted)".to_string()),
                    t.map(|e| short_id(&e.id)).unwrap_or_else(|| "(deleted)".to_string()),
                ),
            });
        } else {
            file_conflicts.push(merge::binary_conflict(
                &path,
                b.map(|e| e.id.clone()),
                o.map(|e| e.id.clone()),
                t.map(|e| e.id.clone()),
            ));
        }

        if !file_conflicts.is_empty() {
            if let Some(s) = &strategy {
                // Explicit strategy: take that side's whole entry for the
                // conflicting file, record the conflict as resolved.
                conflicts.extend(file_conflicts);
                resolved_by_strategy += 1;
                let chosen = if s == "ours" { o } else { t };
                if let Some(e) = chosen {
                    merged_entries.push(e.clone());
                }
            } else {
                conflicts.extend(file_conflicts);
            }
            continue;
        }
        if let Some(e) = merged_entry {
            merged_entries.push(e);
        }
    }

    if !conflicts.is_empty() && strategy.is_none() {
        let conflict_count = conflicts.len();
        return Ok(MergeResult {
            status: "conflict".to_string(),
            ours: ours_id.clone(),
            theirs: theirs_id.clone(),
            base: Some(base_id.clone()),
            fast_forward: false,
            merged: false,
            commit: None,
            short_commit: None,
            strategy: None,
            conflicts,
            resolved_by_strategy: 0,
            files_changed: Vec::new(),
            message: format!(
                "merge stopped with {conflict_count} conflict(s); no merge commit was created \
                 and HEAD is unchanged"
            ),
            head: repo::head_info(root)?,
        });
    }

    let merged_tree = Tree::new(merged_entries);
    let merged_tree_id = model::put_tree(root, &merged_tree)?;
    let receipt_ids = merged_tree.receipt_ids();
    let extensions = repo::collect_receipt_extensions(root, &receipt_ids);
    let author = options
        .author
        .clone()
        .filter(|a| !a.trim().is_empty())
        .or_else(|| std::env::var("BLACKBIRD_AUTHOR").ok().filter(|a| !a.trim().is_empty()))
        .unwrap_or_else(|| "unknown".to_string());
    let timestamp = match &options.timestamp {
        Some(t) => validate_timestamp(t)?,
        None => now_rfc3339(),
    };
    let default_message = format!(
        "Merge `{}` into {}",
        branch,
        head.branch.as_deref().unwrap_or("HEAD")
    );
    let mut message = options
        .message
        .clone()
        .filter(|m| !m.trim().is_empty())
        .unwrap_or(default_message);
    if let Some(s) = &strategy {
        message.push_str(&format!(
            "\n\nMerge strategy: {s} (conflicting files resolved by taking the {s} side; {resolved_by_strategy} resolved)"
        ));
    }
    let commit = Commit {
        version: 1,
        parents: vec![ours_id.clone(), theirs_id.clone()],
        tree: merged_tree_id.clone(),
        author,
        timestamp,
        message: message.clone(),
        receipts: receipt_ids,
        extensions_applied: extensions,
        merge_strategy: strategy.clone(),
        merge: Some(strategy.clone().unwrap_or_else(|| "clean".to_string())),
    };
    let commit_id = model::put_commit(root, &commit)?;
    // Materialise the merged tree: write files that differ from ours and
    // remove ours-only paths. Working tree was verified clean for tracked
    // paths, so this is safe.
    let plan = plan_checkout(root, &ours_tree, &merged_tree)?;
    if !plan.collisions.is_empty() {
        return Err(VcsError::DirtyWorkingTree {
            paths: plan.collisions,
        });
    }
    apply_plan(root, &merged_tree, &plan, false)?;
    write_head_to_commit(root, &commit_id)?;
    let changed = tree_changed(&ours_tree, &merged_tree);
    Ok(MergeResult {
        status: "merged".to_string(),
        short_commit: Some(short_id(&commit_id)),
        commit: Some(commit_id),
        ours: ours_id,
        theirs: theirs_id,
        base: Some(base_id),
        fast_forward: false,
        merged: true,
        strategy,
        conflicts,
        resolved_by_strategy,
        files_changed: changed,
        message,
        head: repo::head_info(root)?,
    })
}

/// Stores the merged JSON value as the entry kind says, validating scenes and
/// aircraft assemblies before they can become a commit.
fn build_merged_entry(
    root: &Path,
    path: &str,
    kind: ObjectKind,
    merged: &serde_json::Value,
) -> Result<TreeEntry, String> {
    match kind {
        ObjectKind::Scene => {
            let text = serde_json::to_string(merged).map_err(|e| e.to_string())?;
            let scene = CaseScene::from_json_str(&text).map_err(|e| e.to_string())?;
            let canonical = serde_json::to_vec(&scene).map_err(|e| e.to_string())?;
            let id = object::put(root, &canonical).map_err(|e| e.to_string())?;
            Ok(TreeEntry {
                path: path.to_string(),
                kind: ObjectKind::Scene,
                id,
                raw: None,
                receipt: None,
            })
        }
        ObjectKind::Aircraft => {
            let assembly: AircraftAssembly =
                serde_json::from_value(merged.clone()).map_err(|e| e.to_string())?;
            assembly.validate().map_err(|e| e.to_string())?;
            let canonical = serde_json::to_vec(&assembly).map_err(|e| e.to_string())?;
            let id = object::put(root, &canonical).map_err(|e| e.to_string())?;
            Ok(TreeEntry {
                path: path.to_string(),
                kind: ObjectKind::Aircraft,
                id,
                raw: None,
                receipt: None,
            })
        }
        _ => {
            let bytes = serde_json::to_vec(merged).map_err(|e| e.to_string())?;
            let id = object::put(root, &bytes).map_err(|e| e.to_string())?;
            Ok(TreeEntry {
                path: path.to_string(),
                kind: ObjectKind::Blob,
                id,
                raw: None,
                receipt: None,
            })
        }
    }
}
