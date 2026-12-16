//! Versioning panel: a GUI view over `blackbird-vcs`.
//!
//! The panel holds no versioning logic of its own: every read and every
//! mutation calls the same `blackbird-vcs` free functions the CLI and the MCP
//! tools call. It shows the branch list, the commit log with branch labels
//! and the MODDED flag, a field-level scene diff, a merge conflict report,
//! and checkout / restore actions.
//!
//! The panel state is plain data so it can be driven by unit tests and by the
//! `--phase3-probe` harness without going through egui.

use std::path::{Path, PathBuf};

use blackbird_vcs::{
    branch_list, checkout, diff, head_info, log_all, merge, restore, status, BranchInfo,
    DiffResult, HeadInfo, LogEntry, MergeOptions, MergeResult, StatusResult, VcsError,
};
use eframe::egui;

pub struct VersioningPanel {
    /// Repository root; every operation is rooted here.
    pub root: PathBuf,
    /// Editable copy of the root shown in the window.
    pub root_text: String,
    pub initialized: bool,
    pub head: Option<HeadInfo>,
    pub branches: Vec<BranchInfo>,
    pub commits: Vec<LogEntry>,
    pub status: Option<StatusResult>,
    /// Revision (branch name or commit id) selected in the commit/branch list.
    pub selected_rev: String,
    /// Path to restore from `selected_rev` (`restore` needs a path).
    pub restore_path: String,
    /// Diff A/B revisions; empty means "the working tree" for B / "HEAD" for A.
    pub diff_a: String,
    pub diff_b: String,
    pub diff: Option<DiffResult>,
    /// Branch / revision to merge into HEAD.
    pub merge_branch: String,
    /// `""` (report conflicts, never guess), `"ours"` or `"theirs"`.
    pub merge_strategy: String,
    pub merge_result: Option<MergeResult>,
    pub error: Option<String>,
    pub log: Vec<String>,
    /// Bumped by every refresh; shown as a quick "read N" counter.
    pub refresh_count: u64,
    /// Optional first-show window position (the phase-3 probe tiles windows
    /// with it; interactive use keeps egui's default placement).
    pub window_pos: Option<[f32; 2]>,
}

impl VersioningPanel {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        Self {
            root_text: root.display().to_string(),
            root,
            initialized: false,
            head: None,
            branches: Vec::new(),
            commits: Vec::new(),
            status: None,
            selected_rev: String::new(),
            restore_path: String::new(),
            diff_a: String::new(),
            diff_b: String::new(),
            diff: None,
            merge_branch: String::new(),
            merge_strategy: String::new(),
            merge_result: None,
            error: None,
            log: Vec::new(),
            refresh_count: 0,
            window_pos: None,
        }
    }

    /// Points the panel at a different root and refreshes.
    pub fn set_root(&mut self, root: impl Into<PathBuf>) {
        self.root = root.into();
        self.root_text = self.root.display().to_string();
        self.refresh();
    }

    /// Re-reads HEAD, branches, log and status from `blackbird-vcs`.
    ///
    /// On an uninitialized directory this is not an error: the panel says so
    /// and offers the same `vcs init` command the CLI uses.
    pub fn refresh(&mut self) {
        self.refresh_count = self.refresh_count.wrapping_add(1);
        self.error = None;
        if !blackbird_vcs::refs::is_initialized(&self.root) {
            self.initialized = false;
            self.head = None;
            self.branches.clear();
            self.commits.clear();
            self.status = None;
            return;
        }
        self.initialized = true;
        match head_info(&self.root) {
            Ok(h) => self.head = Some(h),
            Err(e) => {
                self.error = Some(format!("head_info: {e}"));
                return;
            }
        }
        match branch_list(&self.root) {
            Ok(b) => self.branches = b.branches,
            Err(e) => {
                self.error = Some(format!("branch_list: {e}"));
                return;
            }
        }
        match log_all(&self.root, Some(200)) {
            Ok(l) => {
                if self.selected_rev.is_empty() && !l.entries.is_empty() {
                    self.selected_rev = l.entries[0].id.clone();
                }
                self.commits = l.entries;
            }
            Err(e) => {
                self.error = Some(format!("log: {e}"));
                return;
            }
        }
        match status(&self.root) {
            Ok(s) => self.status = Some(s),
            Err(e) => self.error = Some(format!("status: {e}")),
        }
    }

    /// Checkout target: a branch name or a commit/revision.
    pub fn do_checkout(&mut self, target: &str) {
        match checkout(&self.root, target, false) {
            Ok(r) => {
                self.push_log(format!(
                    "checkout {}: {} ({})",
                    r.short_commit,
                    if r.detached { "detached" } else { "branch" },
                    r.message
                ));
                self.error = None;
                self.refresh();
            }
            Err(e) => {
                self.error = Some(format!("checkout {target}: {e}"));
                self.push_log(format!("checkout {target} refused: {e}"));
            }
        }
    }

    /// Restores `path` from `rev` into the working tree.
    pub fn do_restore(&mut self, rev: &str, path: &str) {
        let path = path.trim().to_string();
        if path.is_empty() {
            self.error = Some("restore needs a project-relative path".to_string());
            return;
        }
        match restore(&self.root, rev, std::slice::from_ref(&path)) {
            Ok(r) => {
                self.push_log(format!(
                    "restore {} from {}: {} path(s)",
                    path,
                    r.short_commit,
                    r.restored.len()
                ));
                self.error = None;
                self.refresh();
            }
            Err(e) => {
                self.error = Some(format!("restore {path} from {rev}: {e}"));
                self.push_log(format!("restore refused: {e}"));
            }
        }
    }

    /// Field-level diff between `diff_a` and `diff_b`.
    ///
    /// Empty `diff_a` becomes `HEAD`, empty `diff_b` becomes the working tree
    /// (the same defaults the CLI applies).
    pub fn run_diff(&mut self) {
        let a = if self.diff_a.trim().is_empty() {
            None
        } else {
            Some(self.diff_a.trim())
        };
        let b = if self.diff_b.trim().is_empty() {
            None
        } else {
            Some(self.diff_b.trim())
        };
        match diff(&self.root, a, b) {
            Ok(d) => {
                self.push_log(format!(
                    "diff {}..{}: +{} -{} ~{}",
                    d.a.label,
                    d.b.label,
                    d.summary.files_added,
                    d.summary.files_removed,
                    d.summary.files_modified
                ));
                self.diff = Some(d);
                self.error = None;
            }
            Err(e) => {
                self.diff = None;
                self.error = Some(format!("diff: {e}"));
            }
        }
    }

    /// Runs `merge` for `merge_branch` with the chosen strategy.
    ///
    /// With no strategy a conflict is reported and nothing is written; that
    /// is the conflict report view. `ours`/`theirs` is an explicit operator
    /// choice recorded in the merge commit.
    pub fn run_merge(&mut self) {
        let branch = self.merge_branch.trim().to_string();
        if branch.is_empty() {
            self.error = Some("merge needs a branch or revision".to_string());
            return;
        }
        let strategy = match self.merge_strategy.trim() {
            "" => None,
            "ours" => Some("ours"),
            "theirs" => Some("theirs"),
            other => {
                self.error = Some(format!(
                    "merge strategy `{other}` is not one of ours/theirs (leave empty to \
                     report conflicts)"
                ));
                return;
            }
        };
        let opts = MergeOptions {
            strategy: strategy.map(str::to_string),
            ..MergeOptions::default()
        };
        match merge(&self.root, &branch, &opts) {
            Ok(r) => {
                self.push_log(format!(
                    "merge {branch}: {} (conflicts {})",
                    r.status,
                    r.conflicts.len()
                ));
                self.merge_result = Some(r);
                self.error = None;
                self.refresh();
            }
            Err(e) => {
                self.error = Some(format!("merge {branch}: {e}"));
                self.push_log(format!("merge refused: {e}"));
            }
        }
    }

    fn push_log(&mut self, line: String) {
        self.log.push(line);
        if self.log.len() > 64 {
            let drop = self.log.len() - 64;
            self.log.drain(0..drop);
        }
    }

    /// `diff_fields` returns every rendered field change of the current diff,
    /// for the panel and for the probe receipt.
    pub fn diff_fields(&self) -> Vec<String> {
        self.diff
            .as_ref()
            .map(|d| {
                d.files
                    .iter()
                    .flat_map(|f| {
                        let path = f.path.clone();
                        f.fields
                            .iter()
                            .map(move |fc| format!("{path}: {}", fc.rendered))
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn show(&mut self, ctx: &egui::Context, open: &mut bool) {
        let mut win = egui::Window::new("Versioning")
            .open(open)
            .default_width(780.0)
            .default_height(640.0)
            .resizable(true);
        if let Some(pos) = self.window_pos {
            win = win.default_pos(pos);
        }
        win.show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Repository root:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.root_text)
                            .desired_width(360.0),
                    );
                    if ui.button("Open root").clicked() {
                        let root = PathBuf::from(self.root_text.trim());
                        self.root = root;
                        self.selected_rev.clear();
                        self.diff = None;
                        self.merge_result = None;
                        self.refresh();
                    }
                    if ui.button("Refresh").clicked() {
                        self.refresh();
                    }
                });
                if let Some(err) = &self.error {
                    ui.colored_label(egui::Color32::LIGHT_RED, err);
                }
                if !self.initialized {
                    ui.separator();
                    ui.label(format!(
                        "No versioning store under {}. Create one with `blackbird vcs init --root {}`.",
                        self.root.display(),
                        self.root.display()
                    ));
                    return;
                }
                ui.separator();
                if let Some(head) = &self.head {
                    let head_text = match (&head.branch, &head.short_commit) {
                        (Some(b), Some(c)) => format!("HEAD: branch {b} at {c}"),
                        (Some(b), None) => format!("HEAD: unborn branch {b}"),
                        (None, Some(c)) => format!("HEAD: detached at {c}"),
                        (None, None) => "HEAD: unknown".to_string(),
                    };
                    let dirty = self
                        .status
                        .as_ref()
                        .map(|s| {
                            format!(
                                "{} modified, {} added, {} deleted",
                                s.modified.len(),
                                s.added.len(),
                                s.deleted.len()
                            )
                        })
                        .unwrap_or_else(|| "status unavailable".to_string());
                    ui.label(format!("{head_text} | {dirty}"));
                }

                ui.collapsing(format!("Branches ({})", self.branches.len()), |ui| {
                    egui::Grid::new("vcs_branches")
                        .num_columns(3)
                        .striped(true)
                        .show(ui, |ui| {
                            ui.strong("Branch");
                            ui.strong("Tip");
                            ui.strong("Checkout");
                            ui.end_row();
                            let branch_rows = self.branches.clone();
                            for b in &branch_rows {
                                let label = if b.is_current {
                                    format!("{} (current)", b.name)
                                } else {
                                    b.name.clone()
                                };
                                ui.label(label);
                                ui.label(&b.short_commit);
                                ui.horizontal(|ui| {
                                    if ui
                                        .add_enabled(!b.is_current, egui::Button::new("Checkout"))
                                        .clicked()
                                    {
                                        self.selected_rev = b.name.clone();
                                        self.do_checkout(&b.name);
                                    }
                                    if ui.button("Select").clicked() {
                                        self.selected_rev = b.name.clone();
                                        self.restore_path.clear();
                                    }
                                });
                                ui.end_row();
                            }
                        });
                });

                ui.label(format!(
                    "Commits ({}) - click a row to select it",
                    self.commits.len()
                ));
                egui::ScrollArea::vertical()
                    .id_salt("vcs_commits")
                    .max_height(210.0)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        egui::Grid::new("vcs_commits_grid")
                            .num_columns(6)
                            .striped(true)
                            .show(ui, |ui| {
                                ui.strong("Commit");
                                ui.strong("Message");
                                ui.strong("Branches");
                                ui.strong("Parents");
                                ui.strong("Flags");
                                ui.strong("Author / time");
                                ui.end_row();
                                let commit_rows = self.commits.clone();
                                for c in &commit_rows {
                                    let selected = self.selected_rev == c.id;
                                    if ui
                                        .selectable_label(selected, &c.short_id)
                                        .clicked()
                                    {
                                        self.selected_rev = c.id.clone();
                                    }
                                    ui.label(&c.message);
                                    ui.label(c.branches.join(", "));
                                    let parents: Vec<&str> = c
                                        .parents
                                        .iter()
                                        .map(|p| &p[..p.len().min(8)])
                                        .collect();
                                    ui.label(if parents.is_empty() {
                                        "(root)".to_string()
                                    } else {
                                        parents.join(", ")
                                    });
                                    let mut flags = Vec::new();
                                    if c.is_head {
                                        flags.push("HEAD");
                                    }
                                    if c.modded {
                                        flags.push("MODDED");
                                    }
                                    if !c.extensions_applied.is_empty() {
                                        flags.push("ext");
                                    }
                                    if c.receipt_count > 0 {
                                        flags.push("receipt");
                                    }
                                    if selected {
                                        flags.push("selected");
                                    }
                                    ui.label(flags.join(" "));
                                    ui.label(format!("{} {}", c.author, c.timestamp));
                                    ui.end_row();
                                }
                            });
                    });

                ui.horizontal(|ui| {
                    ui.label("Selected revision:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.selected_rev)
                            .desired_width(240.0),
                    );
                    if ui.button("Checkout").clicked() {
                        let target = self.selected_rev.clone();
                        self.do_checkout(&target);
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Restore path from selected revision:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.restore_path)
                            .desired_width(260.0),
                    );
                    if ui.button("Restore").clicked() {
                        let rev = self.selected_rev.clone();
                        let path = self.restore_path.clone();
                        self.do_restore(&rev, &path);
                    }
                });

                ui.separator();
                ui.label("Field-level scene diff");
                ui.horizontal(|ui| {
                    ui.label("A:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.diff_a)
                            .desired_width(140.0),
                    );
                    ui.label("B:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.diff_b)
                            .desired_width(140.0),
                    );
                    if ui.button("Show diff").clicked() {
                        self.run_diff();
                    }
                });
                ui.small("Empty A = HEAD; empty B = working tree.");
                if let Some(d) = &self.diff {
                    ui.label(format!(
                        "{} -> {} : {} added, {} removed, {} modified, {} unchanged",
                        d.a.label,
                        d.b.label,
                        d.summary.files_added,
                        d.summary.files_removed,
                        d.summary.files_modified,
                        d.summary.files_unchanged
                    ));
                    egui::ScrollArea::vertical()
                        .id_salt("vcs_diff")
                        .max_height(150.0)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            for f in &d.files {
                                ui.label(format!(
                                    "{} [{}] ({:?})",
                                    f.path,
                                    f.kind.as_str(),
                                    f.change
                                ));
                                for fc in &f.fields {
                                    ui.monospace(format!("    {}", fc.rendered));
                                }
                                if let Some(r) = &f.receipt {
                                    ui.monospace(format!(
                                        "    receipt: cl {} -> {} (delta {}), cd {} -> {}",
                                        r.cl.before, r.cl.after, r.cl.delta,
                                        r.cd.before, r.cd.after
                                    ));
                                    if r.modded_before || r.modded_after {
                                        ui.monospace(format!(
                                            "    modded: {} -> {}",
                                            r.modded_before, r.modded_after
                                        ));
                                    }
                                    for note in &r.notes {
                                        ui.monospace(format!("    note: {note}"));
                                    }
                                }
                                if let Some(m) = &f.mesh {
                                    for delta in &m.numeric_deltas {
                                        ui.monospace(format!(
                                            "    mesh {}: {} -> {} (delta {})",
                                            delta.metric,
                                            delta.before,
                                            delta.after,
                                            delta.delta
                                        ));
                                    }
                                }
                            }
                        });
                }

                ui.separator();
                ui.label("Merge / conflict report");
                ui.horizontal(|ui| {
                    ui.label("Branch:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.merge_branch)
                            .desired_width(180.0),
                    );
                    egui::ComboBox::from_label("Strategy")
                        .selected_text(match self.merge_strategy.as_str() {
                            "" => "report conflicts",
                            "ours" => "ours",
                            "theirs" => "theirs",
                            other => other,
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.merge_strategy,
                                String::new(),
                                "report conflicts",
                            );
                            ui.selectable_value(
                                &mut self.merge_strategy,
                                "ours".to_string(),
                                "ours",
                            );
                            ui.selectable_value(
                                &mut self.merge_strategy,
                                "theirs".to_string(),
                                "theirs",
                            );
                        });
                    if ui.button("Merge / Report").clicked() {
                        self.run_merge();
                    }
                });
                if let Some(m) = &self.merge_result {
                    ui.label(format!(
                        "status {} | merged {} | fast_forward {} | conflicts {} (resolved {})",
                        m.status,
                        m.merged,
                        m.fast_forward,
                        m.conflicts.len(),
                        m.resolved_by_strategy
                    ));
                    ui.label(&m.message);
                    egui::ScrollArea::vertical()
                        .id_salt("vcs_merge")
                        .max_height(110.0)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            for c in &m.conflicts {
                                ui.monospace(format!(
                                    "{} [{}] {}",
                                    c.path, c.json_path, c.rendered
                                ));
                            }
                        });
                }
                if !self.log.is_empty() {
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .id_salt("vcs_log")
                        .max_height(70.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            for line in &self.log {
                                ui.small(line);
                            }
                        });
                }
            });
    }
}

/// Formats a `name -> (ours, theirs)` conflict pair for callers that only
/// have JSON values. Kept public for tests and adapters; the panel itself
/// renders `MergeConflict.rendered` from the crate.
pub fn conflict_pair_text(conflict: &blackbird_vcs::merge::MergeConflict) -> String {
    format!(
        "{}{}: base={} ours={} theirs={}",
        conflict.path,
        if conflict.json_path.is_empty() {
            String::new()
        } else {
            format!(".{}", conflict.json_path)
        },
        conflict
            .base
            .as_ref()
            .map(|v| v.to_string())
            .unwrap_or_else(|| "(absent)".to_string()),
        conflict
            .ours
            .as_ref()
            .map(|v| v.to_string())
            .unwrap_or_else(|| "(absent)".to_string()),
        conflict
            .theirs
            .as_ref()
            .map(|v| v.to_string())
            .unwrap_or_else(|| "(absent)".to_string()),
    )
}

/// The scene fixture the panel tests and the phase-3 probe use.
pub fn fixture_scene(alpha_deg: f64) -> String {
    serde_json::json!({
        "schema_version": "0.1.0",
        "case_name": "ui_versioning_fixture",
        "operating_point": {
            "angle_of_attack_deg": alpha_deg,
            "reynolds_number": 1000000.0,
            "mach": 0.0
        },
        "solver": {"kind": "vlm"}
    })
    .to_string()
}

/// Builds a real two-branch history in `root` with `blackbird-vcs`:
/// `main` and `feature` diverge from a common initial commit, and the two
/// tips change the same scene field to different values (so a merge reports
/// a real field conflict).
pub fn build_two_branch_fixture(root: &Path) -> Result<(), String> {
    use blackbird_vcs::{branch_create, commit, init, CommitOptions};
    std::fs::create_dir_all(root).map_err(|e| format!("{}: {e}", root.display()))?;
    init(root).map_err(|e| format!("init: {e}"))?;
    let scene_path = root.join("scene.json");
    let write_scene = |alpha: f64| -> Result<(), String> {
        std::fs::write(&scene_path, fixture_scene(alpha))
            .map_err(|e| format!("writing {}: {e}", scene_path.display()))
    };
    let do_commit = |message: &str| -> Result<String, String> {
        let res = commit(
            root,
            &CommitOptions {
                message: message.to_string(),
                author: Some("ui phase3 probe".to_string()),
                timestamp: None,
                allow_empty: false,
            },
        )
        .map_err(|e| format!("commit `{message}`: {e}"))?;
        Ok(res.short_id)
    };
    write_scene(4.0)?;
    do_commit("initial scene at 4 deg")?;
    branch_create(root, "feature", None).map_err(|e| format!("branch_create: {e}"))?;
    checkout(root, "feature", false).map_err(|e| format!("checkout feature: {e}"))?;
    write_scene(6.0)?;
    do_commit("feature: raise alpha to 6 deg")?;
    checkout(root, "main", false).map_err(|e| format!("checkout main: {e}"))?;
    write_scene(5.0)?;
    do_commit("main: set cruise alpha to 5 deg")?;
    Ok(())
}

/// Turns a `VcsError` into the same human message the panel displays.
pub fn error_text(e: &VcsError) -> String {
    e.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "blackbird_ui_vcs_panel_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn versioning_panel_shows_two_branch_history_field_diff_and_conflict() {
        let root = temp_root("history");
        build_two_branch_fixture(&root).expect("fixture");
        let mut panel = VersioningPanel::new(&root);
        panel.refresh();
        assert!(panel.initialized);
        assert_eq!(panel.branches.len(), 2, "main and feature");
        assert_eq!(panel.commits.len(), 3, "initial + feature + main");
        assert!(panel
            .commits
            .iter()
            .any(|c| c.branches.iter().any(|b| b == "feature")));
        assert!(panel
            .commits
            .iter()
            .any(|c| c.branches.iter().any(|b| b == "main")));

        panel.diff_a = "main".to_string();
        panel.diff_b = "feature".to_string();
        panel.run_diff();
        let fields = panel.diff_fields();
        assert!(
            fields
                .iter()
                .any(|f| f.contains("operating_point.angle_of_attack_deg")),
            "field diff names the changed scene field: {fields:?}"
        );

        panel.merge_branch = "feature".to_string();
        panel.run_merge();
        let result = panel.merge_result.as_ref().expect("merge result");
        assert_eq!(result.status, "conflict");
        assert!(!result.conflicts.is_empty());
        assert!(result
            .conflicts
            .iter()
            .any(|c| c.json_path.contains("angle_of_attack_deg")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn versioning_panel_uninitialized_root_says_so_and_errors_are_named() {
        let root = temp_root("uninit");
        std::fs::create_dir_all(&root).expect("dir");
        let mut panel = VersioningPanel::new(&root);
        panel.refresh();
        assert!(!panel.initialized);
        assert!(panel.commits.is_empty());

        let err = blackbird_vcs::log(&root, None).expect_err("not initialized");
        let text = error_text(&err);
        assert!(
            text.contains("not a versioned project") || text.contains("vcs init"),
            "{text}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
