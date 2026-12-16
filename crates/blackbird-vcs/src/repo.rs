//! Repository operations: init, commit, log, branch, revision resolution.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

use blackbird_core::{AppliedExtension, RunReceipt};
use serde::{Deserialize, Serialize};

use crate::error::VcsError;
use crate::model::{self, Commit, Tree, TreeEntry};
use crate::object::{self, ObjectKind};
use crate::refs::{self, Head};
use crate::snapshot;
use crate::util::{is_object_id, now_rfc3339, short_id, validate_branch_name, validate_timestamp};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InitResult {
    pub root: String,
    pub vcs_dir: String,
    pub format: String,
    /// `true` when the store was created by this call, `false` when it
    /// already existed with format `1` (idempotent).
    pub created: bool,
}

/// Creates the store (idempotent). Refuses a store with a different format.
pub fn init(root: &Path) -> Result<InitResult, VcsError> {
    let created = refs::init(root)?;
    Ok(InitResult {
        root: root.display().to_string(),
        vcs_dir: crate::object::vcs_dir(root).display().to_string(),
        format: refs::FORMAT_VERSION.to_string(),
        created,
    })
}

/// What HEAD currently points at, in the shape results carry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadInfo {
    /// `"branch"` or `"detached"`.
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_commit: Option<String>,
    /// `true` for a branch that has no commits yet.
    pub unborn: bool,
}

/// Reads HEAD and the commit it resolves to (if any).
pub fn head_info(root: &Path) -> Result<HeadInfo, VcsError> {
    let head = refs::read_head(root)?;
    match head {
        Head::Branch(branch) => {
            let commit = refs::read_branch(root, &branch)?;
            Ok(HeadInfo {
                kind: "branch".to_string(),
                unborn: commit.is_none(),
                short_commit: commit.as_deref().map(short_id),
                branch: Some(branch),
                commit,
            })
        }
        Head::Detached(commit) => Ok(HeadInfo {
            kind: "detached".to_string(),
            branch: None,
            unborn: false,
            short_commit: Some(short_id(&commit)),
            commit: Some(commit),
        }),
    }
}

/// The commit HEAD resolves to, or `None` on an unborn branch.
pub fn head_commit(root: &Path) -> Result<Option<String>, VcsError> {
    Ok(head_info(root)?.commit)
}

/// Options for [`commit`].
#[derive(Debug, Clone, Default)]
pub struct CommitOptions {
    /// Author recorded in the commit. Empty means `$BLACKBIRD_AUTHOR` if
    /// set, else `"unknown"`.
    pub author: Option<String>,
    /// Commit message (required, non-empty).
    pub message: String,
    /// Allow a tree identical to the parent's.
    pub allow_empty: bool,
    /// Override the timestamp (RFC 3339 UTC). Default is the current UTC
    /// time.
    pub timestamp: Option<String>,
}

/// Result of a commit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommitResult {
    pub commit: String,
    pub short_id: String,
    pub tree: String,
    pub parents: Vec<String>,
    pub author: String,
    pub timestamp: String,
    pub message: String,
    /// Files in the snapshot tree.
    pub files: usize,
    pub receipts: usize,
    pub modded: bool,
    /// `true` when `--allow-empty` let a tree identical to the parent's
    /// through.
    pub empty: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    pub detached: bool,
}

fn effective_author(author: Option<&str>) -> String {
    if let Some(a) = author {
        if !a.trim().is_empty() {
            return a.trim().to_string();
        }
    }
    if let Ok(a) = std::env::var("BLACKBIRD_AUTHOR") {
        if !a.trim().is_empty() {
            return a.trim().to_string();
        }
    }
    "unknown".to_string()
}

/// Copies `extensions_applied` from the linked receipts, deduplicated by
/// their canonical JSON in receipt order.
pub fn collect_receipt_extensions(root: &Path, receipt_ids: &[String]) -> Vec<AppliedExtension> {
    let mut out: Vec<AppliedExtension> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for id in receipt_ids {
        let Ok(bytes) = object::read(root, id) else {
            continue;
        };
        let Ok(receipt) = serde_json::from_slice::<RunReceipt>(&bytes) else {
            continue;
        };
        for ext in receipt.extensions_applied {
            let key = serde_json::to_string(&ext).unwrap_or_default();
            if seen.insert(key) {
                out.push(ext);
            }
        }
    }
    out
}

/// `true` when any extension entry is modding (override/wrap).
pub fn extensions_are_modded(list: &[AppliedExtension]) -> bool {
    list.iter().any(|e| e.is_modding())
}

/// Checks that a working tree is clean relative to its HEAD tree.
/// Returns the paths that differ (modified, added or deleted).
pub fn local_changes(root: &Path, head_tree: &Tree) -> Result<Vec<String>, VcsError> {
    let head_paths: Vec<String> = head_tree.entries.iter().map(|e| e.path.clone()).collect();
    let working = snapshot::working_hashes(root, &head_paths)?;
    let mut head_map: BTreeMap<String, &TreeEntry> = BTreeMap::new();
    for e in &head_tree.entries {
        head_map.insert(e.path.clone(), e);
    }
    let mut changed = Vec::new();
    for (path, hash) in &working {
        match head_map.get(path) {
            None => changed.push(path.clone()),
            Some(entry) => {
                if entry.file_hash() != hash {
                    changed.push(path.clone());
                }
            }
        }
    }
    for path in head_map.keys() {
        if !working.contains_key(path) {
            changed.push(path.clone());
        }
    }
    changed.sort();
    changed.dedup();
    Ok(changed)
}

/// The tree of the HEAD commit, or an empty tree on an unborn branch.
pub fn head_tree(root: &Path) -> Result<(Tree, Option<String>), VcsError> {
    match head_commit(root)? {
        None => Ok((Tree::new(Vec::new()), None)),
        Some(id) => {
            let commit = model::read_commit(root, &id)?;
            let tree = model::read_tree(root, &commit.tree)?;
            Ok((tree, Some(id)))
        }
    }
}

/// Creates a commit from the working tree.
pub fn commit(root: &Path, options: &CommitOptions) -> Result<CommitResult, VcsError> {
    refs::require_initialized(root)?;
    let message = options.message.trim().to_string();
    if message.is_empty() {
        return Err(VcsError::BadArgument {
            message: "commit message is empty: a commit must say what changed".to_string(),
        });
    }
    let timestamp = match &options.timestamp {
        Some(t) => validate_timestamp(t)?,
        None => now_rfc3339(),
    };
    let author = effective_author(options.author.as_deref());

    let head = refs::read_head(root)?;
    let parent_commit: Option<String> = match &head {
        Head::Branch(branch) => refs::read_branch(root, branch)?,
        Head::Detached(id) => Some(id.clone()),
    };

    let parent_tree = match &parent_commit {
        Some(id) => {
            let c = model::read_commit(root, id)?;
            Some(model::read_tree(root, &c.tree)?)
        }
        None => None,
    };
    let parent_paths: Vec<String> = parent_tree
        .as_ref()
        .map(|t| t.entries.iter().map(|e| e.path.clone()).collect())
        .unwrap_or_default();

    let tree = snapshot::build_tree(root, &parent_paths)?;
    let tree_id = model::put_tree(root, &tree)?;

    let mut empty = false;
    if let Some((pid, pt)) = &parent_commit.as_ref().zip(parent_tree.as_ref()) {
        if model::read_commit(root, pid)?.tree == tree_id || pt.entries == tree.entries {
            if !options.allow_empty {
                return Err(VcsError::EmptyCommit {
                    tree: tree_id,
                    parent: pid.to_string(),
                });
            }
            empty = true;
        }
    } else if tree.entries.is_empty() {
        return Err(VcsError::NothingToCommit {
            reason: "the project has no tracked files (scene/aircraft JSON, meshes, receipts, \
                     results, or a scene-referenced file)"
                .to_string(),
        });
    }

    let receipts = tree.receipt_ids();
    let extensions_applied = collect_receipt_extensions(root, &receipts);
    let modded = extensions_are_modded(&extensions_applied);
    let parents: Vec<String> = parent_commit.iter().cloned().collect();
    let commit = Commit {
        version: 1,
        parents: parents.clone(),
        tree: tree_id.clone(),
        author: author.clone(),
        timestamp: timestamp.clone(),
        message: message.clone(),
        receipts: receipts.clone(),
        extensions_applied,
        merge_strategy: None,
        merge: None,
    };
    let commit_id = model::put_commit(root, &commit)?;
    match &head {
        Head::Branch(branch) => refs::write_branch(root, branch, &commit_id)?,
        Head::Detached(_) => refs::write_head(root, &Head::Detached(commit_id.clone()))?,
    }
    Ok(CommitResult {
        short_id: short_id(&commit_id),
        commit: commit_id,
        tree: tree_id,
        parents,
        author,
        timestamp,
        message,
        files: tree.entries.len(),
        receipts: receipts.len(),
        modded,
        empty,
        branch: match &head {
            Head::Branch(b) => Some(b.clone()),
            Head::Detached(_) => None,
        },
        detached: matches!(head, Head::Detached(_)),
    })
}

/// One entry of `log`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogEntry {
    pub id: String,
    pub short_id: String,
    pub parents: Vec<String>,
    pub tree: String,
    pub author: String,
    pub timestamp: String,
    pub message: String,
    pub receipt_count: usize,
    /// `true` when any linked receipt had non-empty `extensions_applied`.
    pub modded: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extensions_applied: Vec<AppliedExtension>,
    /// Branches whose tip is this commit.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branches: Vec<String>,
    pub is_head: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogResult {
    pub head: HeadInfo,
    /// Newest first.
    pub entries: Vec<LogEntry>,
    /// `--limit` applied, when one was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
    /// How parent relationships are shown: `"parent_listing"` (each entry
    /// carries its full parent ids; no ASCII graph is drawn).
    pub graph_style: String,
    pub total_reachable: usize,
}

/// Collects every commit reachable from `start`.
pub fn reachable_commits(root: &Path, start: &str) -> Result<Vec<Commit>, VcsError> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut order: Vec<String> = Vec::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back(start.to_string());
    while let Some(id) = queue.pop_front() {
        if !seen.insert(id.clone()) {
            continue;
        }
        let commit = model::read_commit(root, &id)?;
        for p in &commit.parents {
            queue.push_back(p.clone());
        }
        order.push(id);
    }
    let mut out = Vec::new();
    for id in order {
        out.push(model::read_commit(root, &id)?);
    }
    Ok(out)
}

/// `log`: commits reachable from HEAD, newest first.
pub fn log(root: &Path, limit: Option<usize>) -> Result<LogResult, VcsError> {
    let head = head_info(root)?;
    let Some(head_id) = head.commit.clone() else {
        return Ok(LogResult {
            head,
            entries: Vec::new(),
            limit,
            graph_style: "parent_listing".to_string(),
            total_reachable: 0,
        });
    };
    let mut commits = reachable_commits(root, &head_id)?;
    // Newest first: timestamp descending (RFC 3339 UTC sorts lexically at
    // the same offset), then id for determinism.
    commits.sort_by(|a, b| b.timestamp.cmp(&a.timestamp).then_with(|| a.tree.cmp(&b.tree)));
    let total = commits.len();
    let branches = refs::list_branches(root)?;
    let mut tips: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for b in branches {
        if let Some(tip) = refs::read_branch(root, &b)? {
            tips.entry(tip).or_default().push(b);
        }
    }
    let mut entries = Vec::new();
    for c in commits.into_iter().take(limit.unwrap_or(usize::MAX)) {
        let id = model::put_commit(root, &c)?;
        entries.push(LogEntry {
            short_id: short_id(&id),
            parents: c.parents.clone(),
            tree: c.tree.clone(),
            author: c.author.clone(),
            timestamp: c.timestamp.clone(),
            message: c.message.clone(),
            receipt_count: c.receipts.len(),
            modded: !c.extensions_applied.is_empty(),
            extensions_applied: c.extensions_applied.clone(),
            branches: tips.get(&id).cloned().unwrap_or_default(),
            is_head: id == head_id,
            id,
        });
    }
    Ok(LogResult {
        head,
        entries,
        limit,
        graph_style: "parent_listing".to_string(),
        total_reachable: total,
    })
}

/// `log --all`: commits reachable from HEAD and from every branch tip,
/// newest first.
///
/// [`log`] walks only what HEAD reaches, so a commit on another branch is
/// invisible until merged. The GUI's commit list needs the whole two-branch
/// history, so this variant unions the walks and labels each tip with the
/// branches pointing at it (the same `branches` field `log` fills).
pub fn log_all(root: &Path, limit: Option<usize>) -> Result<LogResult, VcsError> {
    let head = head_info(root)?;
    let mut starts: Vec<String> = Vec::new();
    if let Some(id) = head.commit.clone() {
        starts.push(id);
    }
    let branch_names = refs::list_branches(root)?;
    let mut tips: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for b in branch_names {
        if let Some(tip) = refs::read_branch(root, &b)? {
            starts.push(tip.clone());
            tips.entry(tip).or_default().push(b);
        }
    }
    let mut by_id: BTreeMap<String, Commit> = BTreeMap::new();
    for start in &starts {
        for c in reachable_commits(root, start)? {
            let id = model::put_commit(root, &c)?;
            by_id.entry(id).or_insert(c);
        }
    }
    let mut commits: Vec<(String, Commit)> = by_id.into_iter().collect();
    commits.sort_by(|a, b| {
        b.1.timestamp
            .cmp(&a.1.timestamp)
            .then_with(|| a.1.tree.cmp(&b.1.tree))
            .then_with(|| a.0.cmp(&b.0))
    });
    let total = commits.len();
    let head_id = head.commit.clone();
    let entries = commits
        .into_iter()
        .take(limit.unwrap_or(usize::MAX))
        .map(|(id, c)| LogEntry {
            short_id: short_id(&id),
            parents: c.parents.clone(),
            tree: c.tree.clone(),
            author: c.author.clone(),
            timestamp: c.timestamp.clone(),
            message: c.message.clone(),
            receipt_count: c.receipts.len(),
            modded: !c.extensions_applied.is_empty(),
            extensions_applied: c.extensions_applied.clone(),
            branches: tips.get(&id).cloned().unwrap_or_default(),
            is_head: head_id.as_deref() == Some(id.as_str()),
            id,
        })
        .collect();
    Ok(LogResult {
        head,
        entries,
        limit,
        graph_style: "parent_listing".to_string(),
        total_reachable: total,
    })
}

/// Resolves a revision string: `HEAD`, a branch name, or a commit id
/// (full or a unique prefix of at least 4 hex characters).
pub fn resolve_revision(root: &Path, rev: &str) -> Result<String, VcsError> {
    refs::require_initialized(root)?;
    let rev = rev.trim();
    if rev == "HEAD" {
        return head_commit(root)?.ok_or_else(|| VcsError::RevisionNotFound {
            rev: "HEAD".to_string(),
        });
    }
    if is_object_id(rev) {
        // Verify it is a commit that exists (and reads clean).
        if object::exists(root, rev) {
            model::read_commit(root, rev)?;
            return Ok(rev.to_string());
        }
        return Err(VcsError::RevisionNotFound {
            rev: rev.to_string(),
        });
    }
    if rev.len() >= 4 && rev.len() < 64 && rev.bytes().all(|b| b.is_ascii_hexdigit()) {
        let prefix = rev.to_ascii_lowercase();
        let mut matches = Vec::new();
        for (id, _) in object::list_object_files(root)? {
            if id.starts_with(&prefix) {
                if let Ok(()) = model::read_commit(root, &id).map(|_| ()) {
                    matches.push(id);
                }
            }
        }
        match matches.len() {
            1 => return Ok(matches.remove(0)),
            0 => {
                return Err(VcsError::RevisionNotFound {
                    rev: rev.to_string(),
                })
            }
            _ => {
                return Err(VcsError::AmbiguousRevision {
                    rev: rev.to_string(),
                    candidates: matches
                        .iter()
                        .map(|m| short_id(m))
                        .collect::<Vec<_>>()
                        .join(", "),
                })
            }
        }
    }
    validate_branch_name(rev)?;
    match refs::read_branch(root, rev)? {
        Some(tip) => {
            model::read_commit(root, &tip)?;
            Ok(tip)
        }
        None => Err(VcsError::RevisionNotFound {
            rev: rev.to_string(),
        }),
    }
}

// ---------------------------------------------------------------------------
// Branches
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchInfo {
    pub name: String,
    pub commit: String,
    pub short_commit: String,
    pub is_current: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchListResult {
    pub head: HeadInfo,
    pub branches: Vec<BranchInfo>,
}

/// Lists branches with their tips and which one HEAD is on.
pub fn branch_list(root: &Path) -> Result<BranchListResult, VcsError> {
    let head = head_info(root)?;
    let mut out = Vec::new();
    for name in refs::list_branches(root)? {
        if let Some(tip) = refs::read_branch(root, &name)? {
            let is_current = head.kind == "branch" && head.branch.as_deref() == Some(name.as_str());
            out.push(BranchInfo {
                short_commit: short_id(&tip),
                name,
                commit: tip,
                is_current,
            });
        }
    }
    Ok(BranchListResult { head, branches: out })
}

/// Creates a branch at `start_point` (default: HEAD). A branch with the same
/// name is refused even when it points at the same commit.
pub fn branch_create(
    root: &Path,
    name: &str,
    start_point: Option<&str>,
) -> Result<BranchInfo, VcsError> {
    refs::require_initialized(root)?;
    validate_branch_name(name)?;
    if let Some(existing) = refs::read_branch(root, name)? {
        return Err(VcsError::BranchExists {
            name: name.to_string(),
            commit: short_id(&existing),
        });
    }
    let commit = match start_point {
        Some(rev) => resolve_revision(root, rev)?,
        None => head_commit(root)?.ok_or_else(|| VcsError::NothingToCommit {
            reason: "there are no commits yet; commit first, then create a branch".to_string(),
        })?,
    };
    refs::write_branch(root, name, &commit)?;
    Ok(BranchInfo {
        name: name.to_string(),
        short_commit: short_id(&commit),
        commit,
        is_current: false,
    })
}

/// `true` when `ancestor` is reachable from `descendant` (including equal).
pub fn is_ancestor(root: &Path, ancestor: &str, descendant: &str) -> Result<bool, VcsError> {
    if ancestor == descendant {
        return Ok(true);
    }
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back(descendant.to_string());
    while let Some(id) = queue.pop_front() {
        if !seen.insert(id.clone()) {
            continue;
        }
        if id == ancestor {
            return Ok(true);
        }
        let commit = model::read_commit(root, &id)?;
        for p in commit.parents {
            queue.push_back(p);
        }
    }
    Ok(false)
}

/// Deletes a branch. Refuses the checked-out branch. Refuses a branch whose
/// tip is not reachable from HEAD unless `force` (`-D`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchDeleteResult {
    pub deleted: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tip: Option<String>,
    pub forced: bool,
}

pub fn branch_delete(
    root: &Path,
    name: &str,
    force: bool,
) -> Result<BranchDeleteResult, VcsError> {
    refs::require_initialized(root)?;
    validate_branch_name(name)?;
    let head = head_info(root)?;
    if head.kind == "branch" && head.branch.as_deref() == Some(name) {
        return Err(VcsError::DeleteCurrentBranch {
            name: name.to_string(),
        });
    }
    let tip = refs::read_branch(root, name)?.ok_or_else(|| VcsError::BranchNotFound {
        name: name.to_string(),
    })?;
    if !force {
        let into = head.branch.clone().unwrap_or_else(|| "HEAD".to_string());
        let merged = match &head.commit {
            Some(hc) => is_ancestor(root, &tip, hc)?,
            None => false,
        };
        if !merged {
            return Err(VcsError::BranchNotMerged {
                name: name.to_string(),
                into,
                tip: short_id(&tip),
            });
        }
    }
    refs::delete_branch(root, name)?;
    Ok(BranchDeleteResult {
        deleted: name.to_string(),
        tip: Some(tip),
        forced: force,
    })
}

/// Tree entry equality for merge purposes: the bytes it materialises and
/// the kind must match. `raw` differing is a real difference (file bytes).
pub fn entries_equal(a: &TreeEntry, b: &TreeEntry) -> bool {
    a.kind == b.kind && a.id == b.id && a.raw == b.raw && a.receipt == b.receipt
}

/// Finds a merge base for two commits: the common ancestor with the newest
/// timestamp (ties broken by commit id). Returns `None` when histories are
/// unrelated.
///
/// This is a single-best-base heuristic, stated as such: for a criss-cross
/// merge there can be more than one best common ancestor; this picks the
/// newest instead of recursing into a virtual base.
pub fn merge_base(root: &Path, a: &str, b: &str) -> Result<Option<String>, VcsError> {
    let mut ancestors_a: BTreeMap<String, Commit> = BTreeMap::new();
    for c in reachable_commits(root, a)? {
        let id = model::put_commit(root, &c)?;
        ancestors_a.insert(id, c);
    }
    let mut best: Option<(String, String)> = None; // (timestamp, id)
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back(b.to_string());
    while let Some(id) = queue.pop_front() {
        if !seen.insert(id.clone()) {
            continue;
        }
        if let Some(c) = ancestors_a.get(&id) {
            let candidate = (c.timestamp.clone(), id.clone());
            if best.as_ref().map(|b| candidate > *b).unwrap_or(true) {
                best = Some(candidate);
            }
            continue;
        }
        let commit = model::read_commit(root, &id)?;
        for p in commit.parents {
            queue.push_back(p);
        }
    }
    Ok(best.map(|(_, id)| id))
}

/// A helper used by checkout/merge: writes every entry of `tree` into the
/// working directory and removes paths in `old` that are absent from `tree`.
pub fn materialise_tree(root: &Path, tree: &Tree, old: Option<&Tree>) -> Result<Vec<String>, VcsError> {
    let new_paths: BTreeSet<&str> = tree.entries.iter().map(|e| e.path.as_str()).collect();
    let mut removed = Vec::new();
    if let Some(old) = old {
        for entry in &old.entries {
            if new_paths.contains(entry.path.as_str()) {
                continue;
            }
            let abs = snapshot::ensure_inside_root(root, &entry.path)?;
            match std::fs::remove_file(&abs) {
                Ok(()) => removed.push(entry.path.clone()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(VcsError::Io {
                        path: abs.display().to_string(),
                        source: e,
                    })
                }
            }
        }
    }
    for entry in &tree.entries {
        snapshot::materialise_entry(root, entry)?;
    }
    Ok(removed)
}

/// Kind of a stored object as referenced from a tree entry (used in fsck).
pub fn tree_entry_matches_kind(entry: &TreeEntry) -> bool {
    entry.kind != ObjectKind::Tree && entry.kind != ObjectKind::Commit
}
