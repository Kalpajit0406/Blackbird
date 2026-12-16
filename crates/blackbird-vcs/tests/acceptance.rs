//! Phase-1 acceptance tests (the seven criteria from the plan, items 1–5 and
//! the store invariants that do not need the CLI/MCP adapters; items 6–7
//! live in the CLI integration suite and the MCP suite).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use blackbird_core::{sha256_hex, CaseScene};
use blackbird_vcs::{
    self as vcs, BranchInfo, CommitOptions, FsckReport, MergeOptions, StatusResult, VcsError,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempProject {
    root: PathBuf,
}

impl TempProject {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let root = std::env::temp_dir().join(format!(
            "blackbird-vcs-test-{}-{}-{n}",
            std::process::id(),
            tag
        ));
        if root.exists() {
            let _ = std::fs::remove_dir_all(&root);
        }
        std::fs::create_dir_all(&root).expect("create temp project root");
        TempProject { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn write(&self, rel: &str, bytes: &[u8]) {
        let abs = self.root.join(rel);
        if let Some(parent) = abs.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(abs, bytes).expect("write file");
    }

    fn read(&self, rel: &str) -> Vec<u8> {
        std::fs::read(self.root.join(rel)).expect("read file")
    }

    fn remove(&self, rel: &str) {
        let _ = std::fs::remove_file(self.root.join(rel));
    }

    /// SHA-256 of every tracked file on disk, keyed by relative path.
    fn hash_all_tracked(&self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, String>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let entry = entry.unwrap();
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().to_string();
                if path.is_dir() {
                    if name == ".blackbird" || name == ".git" || name == "target" || name.starts_with('.')
                    {
                        continue;
                    }
                    walk(root, &path, out);
                } else if path.is_file() {
                    let rel = path
                        .strip_prefix(root)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/");
                    let bytes = std::fs::read(&path).unwrap();
                    out.insert(rel, sha256_hex(&bytes));
                }
            }
        }
        walk(&self.root, &self.root, &mut out);
        out
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn scene_json(alpha: f64, chord: f64) -> String {
    format!(
        r#"{{
  "schema_version": "0.1.0",
  "case_name": "vcs_test_wing",
  "operating_point": {{
    "angle_of_attack_deg": {alpha},
    "reynolds_number": 1000000.0,
    "mach": 0.0
  }},
  "solver": {{
    "kind": "vlm",
    "wing": {{
      "span_m": 6.0,
      "root_chord_m": {chord},
      "tip_chord_m": {chord},
      "n_span": 24,
      "n_chord": 4
    }}
  }}
}}"#
    )
}

fn commit_msg(root: &Path, message: &str) -> vcs::CommitResult {
    // Distinct, increasing timestamps keep log order deterministic when a
    // test makes two commits in the same second.
    static TICK: AtomicU64 = AtomicU64::new(0);
    let n = TICK.fetch_add(1, Ordering::SeqCst);
    let ts = format!("2026-12-16T10:{:02}:{:02}Z", (n / 60) % 60, n % 60);
    vcs::commit(
        root,
        &CommitOptions {
            author: Some("Tester".to_string()),
            message: message.to_string(),
            allow_empty: false,
            timestamp: Some(ts),
        },
    )
    .expect("commit should succeed")
}

// ---------------------------------------------------------------------------
// 1. commit -> modify -> commit -> checkout first commit rounds trips bytes
// ---------------------------------------------------------------------------

#[test]
fn commit_modify_commit_checkout_restores_first_commit_byte_for_byte() {
    let p = TempProject::new("roundtrip");
    vcs::init(p.path()).unwrap();
    // Deliberately non-canonical bytes: extra spaces and a trailing newline.
    let scene_v1 = format!("{}\n", scene_json(4.0, 1.0).replace("\"span_m\": 6.0", "\"span_m\": 6.0 "));
    let wing_stl: Vec<u8> = (0..=255u8).cycle().take(4096).collect();
    let airfoil_dat = b"NACA 0012\n0.0 0.0\n1.0 0.0\n";
    p.write("cases/a/scene.json", scene_v1.as_bytes());
    p.write("meshes/wing.stl", &wing_stl);
    p.write("airfoil/naca0012.dat", airfoil_dat);

    let c1 = commit_msg(p.path(), "first");
    assert_eq!(c1.files, 3, "scene + stl + dat are tracked");
    let first_hashes = p.hash_all_tracked();

    // Modify everything.
    p.write(
        "cases/a/scene.json",
        scene_json(8.0, 1.5).as_bytes(),
    );
    p.write("meshes/wing.stl", &wing_stl[..1000]);
    p.write("airfoil/naca0012.dat", b"changed\n");
    let c2 = commit_msg(p.path(), "second");
    assert_ne!(c1.commit, c2.commit);

    // Checkout the first commit (detached HEAD).
    let out = vcs::checkout(p.path(), &c1.commit, false).expect("checkout first commit");
    assert!(out.detached, "checking out by id detaches HEAD");
    assert!(!out.already_there);
    assert_eq!(p.hash_all_tracked(), first_hashes, "every file byte-identical");

    // The checked-out scene parses to the same canonical hash as the commit's
    // scene object id.
    let scene = CaseScene::from_json_str(std::str::from_utf8(&p.read("cases/a/scene.json")).unwrap())
        .unwrap();
    assert_eq!(scene.canonical_hash().unwrap(), c1_tree_scene_id(p.path(), &c1.tree));
    assert!(out.message.contains("detached"), "message: {}", out.message);

    // Back to the second commit: bytes of commit 2 again.
    let out2 = vcs::checkout(p.path(), &c2.commit, false).unwrap();
    assert!(out2.detached);
    assert!(String::from_utf8(p.read("airfoil/naca0012.dat")).unwrap().contains("changed"));
}

/// Finds the scene entry id in a commit's tree.
fn c1_tree_scene_id(root: &Path, tree_id: &str) -> String {
    tree_entry_id(root, tree_id, "cases/a/scene.json")
}

fn tree_entry_id(root: &Path, tree_id: &str, path: &str) -> String {
    let tree = vcs::model::read_tree(root, tree_id).unwrap();
    tree.entries
        .iter()
        .find(|e| e.path == path)
        .unwrap_or_else(|| panic!("no tree entry `{path}`"))
        .id
        .clone()
}

#[test]
fn scene_object_id_equals_existing_canonical_hash() {
    let p = TempProject::new("canonical");
    vcs::init(p.path()).unwrap();
    let text = scene_json(5.0, 1.0);
    p.write("scene.json", text.as_bytes());
    let expected = CaseScene::from_json_str(&text).unwrap().canonical_hash().unwrap();
    let c = commit_msg(p.path(), "scene");
    let scene_id = tree_entry_id(p.path(), &c.tree, "scene.json");
    assert_eq!(scene_id, expected, "scene object id is the existing canonical hash");
    // The scene object exists and verifies.
    let bytes = vcs::object::read(p.path(), &scene_id).unwrap();
    assert_eq!(sha256_hex(&bytes), scene_id);
}

// ---------------------------------------------------------------------------
// 2. branch divergence with disjoint scene-field edits merges clean
// ---------------------------------------------------------------------------

#[test]
fn disjoint_scene_field_edits_merge_clean_and_hash_matches_hand_built_scene() {
    let p = TempProject::new("merge_clean");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(5.0, 1.0).as_bytes());
    commit_msg(p.path(), "base");
    // Branch `feature` off the base and edit alpha.
    vcs::branch_create(p.path(), "feature", None).unwrap();
    vcs::checkout(p.path(), "feature", false).unwrap();
    p.write("scene.json", scene_json(7.0, 1.0).as_bytes());
    commit_msg(p.path(), "feature: alpha 7");

    // Back on main (the first commit was made while HEAD was on the unborn
    // `main`, so the branch ref exists at the base commit).
    vcs::checkout(p.path(), "main", false).unwrap();

    p.write("scene.json", scene_json(5.0, 1.75).as_bytes());
    commit_msg(p.path(), "main: chord 1.75");

    let merge = vcs::merge(p.path(), "feature", &MergeOptions::default()).unwrap();
    assert_eq!(merge.status, "merged", "conflicts: {:?}", merge.conflicts);
    assert!(merge.conflicts.is_empty());
    assert!(!merge.fast_forward);
    let mc = merge.commit.clone().expect("merge commit");
    let commit = vcs::model::read_commit(p.path(), &mc).unwrap();
    assert_eq!(commit.parents.len(), 2, "merge commit has two parents");
    assert_eq!(commit.merge.as_deref(), Some("clean"));
    assert!(commit.merge_strategy.is_none());

    // The merged scene is alpha=7, chord=1.75 and its canonical hash equals
    // a hand-built scene with those two values.
    let merged_text = String::from_utf8(p.read("scene.json")).unwrap();
    let merged_scene = CaseScene::from_json_str(&merged_text).unwrap();
    assert_eq!(merged_scene.operating_point.angle_of_attack_deg, 7.0);
    match &merged_scene.solver {
        blackbird_core::SolverChoice::Vlm { wing, .. } => {
            assert_eq!(wing.root_chord_m, 1.75);
            assert_eq!(wing.tip_chord_m, 1.75);
        }
        other => panic!("unexpected solver {other:?}"),
    }
    let hand_built = CaseScene::from_json_str(&scene_json(7.0, 1.75)).unwrap();
    assert_eq!(
        merged_scene.canonical_hash().unwrap(),
        hand_built.canonical_hash().unwrap(),
        "merged scene hash equals the hand-built expected scene hash"
    );
    // and the working tree file equals the canonical merged serialization of
    // the scene stored in the merge commit's tree.
    let tree = vcs::model::read_tree(p.path(), &commit.tree).unwrap();
    let entry = tree.find("scene.json").expect("scene entry");
    assert_eq!(entry.id, hand_built.canonical_hash().unwrap());
    // Status is clean after the merge.
    let st = vcs::status(p.path()).unwrap();
    assert!(st.clean, "status after merge: {st:?}");
}

#[test]
fn fast_forward_merge_moves_branch_and_reports() {
    let p = TempProject::new("ff");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(2.0, 1.0).as_bytes());
    commit_msg(p.path(), "base");
    vcs::branch_create(p.path(), "feature", None).unwrap();
    vcs::checkout(p.path(), "feature", false).unwrap();
    p.write("scene.json", scene_json(3.0, 1.0).as_bytes());
    let feat = commit_msg(p.path(), "feature work");
    vcs::checkout(p.path(), "main", false).unwrap();
    // `main` is at base, `feature` is ahead: merge fast-forwards.
    let m = vcs::merge(p.path(), "feature", &MergeOptions::default()).unwrap();
    assert_eq!(m.status, "fast_forward");
    assert!(m.fast_forward && m.merged);
    assert_eq!(m.commit.as_deref(), Some(feat.commit.as_str()));
    let head = vcs::head_info(p.path()).unwrap();
    assert_eq!(head.branch.as_deref(), Some("main"));
    assert_eq!(head.commit.as_deref(), Some(feat.commit.as_str()));
    assert_eq!(
        String::from_utf8(p.read("scene.json")).unwrap(),
        scene_json(3.0, 1.0)
    );
}

// ---------------------------------------------------------------------------
// 3. same-field divergence is refused naming the JSON path and values
// ---------------------------------------------------------------------------

#[test]
fn same_field_divergence_conflict_names_path_and_all_three_values() {
    let p = TempProject::new("conflict");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(5.0, 1.0).as_bytes());
    commit_msg(p.path(), "base");
    vcs::branch_create(p.path(), "feature", None).unwrap();
    vcs::checkout(p.path(), "feature", false).unwrap();
    p.write("scene.json", scene_json(9.0, 1.0).as_bytes());
    commit_msg(p.path(), "feature: alpha 9");
    // main at base with a different alpha.
    vcs::checkout(p.path(), "main", false).unwrap();
    p.write("scene.json", scene_json(6.0, 1.0).as_bytes());
    commit_msg(p.path(), "main: alpha 6");
    let head_before = vcs::head_info(p.path()).unwrap();

    let m = vcs::merge(p.path(), "feature", &MergeOptions::default()).unwrap();
    assert_eq!(m.status, "conflict");
    assert!(!m.merged);
    assert!(m.commit.is_none(), "no merge commit on conflict");
    assert_eq!(m.conflicts.len(), 1, "conflicts: {:?}", m.conflicts);
    let c = &m.conflicts[0];
    assert_eq!(c.path, "scene.json");
    assert_eq!(c.json_path, "operating_point.angle_of_attack_deg");
    assert_eq!(c.kind, blackbird_vcs::merge::ConflictKind::Field);
    assert_eq!(c.base.as_ref().unwrap().as_f64(), Some(5.0));
    assert_eq!(c.ours.as_ref().unwrap().as_f64(), Some(6.0));
    assert_eq!(c.theirs.as_ref().unwrap().as_f64(), Some(9.0));
    // The scene file writes whole numbers without a decimal point, so the
    // rendered line shows `base 5, ours 6, theirs 9`.
    assert!(
        c.rendered.contains("base 5") && c.rendered.contains("ours 6") && c.rendered.contains("theirs 9"),
        "rendered: {}",
        c.rendered
    );
    // HEAD did not move and no merge commit exists.
    let head_after = vcs::head_info(p.path()).unwrap();
    assert_eq!(head_before, head_after);
    assert_eq!(
        vcs::log(p.path(), None).unwrap().entries.len(),
        2,
        "base + main commit only; no merge commit"
    );
    // The working file is untouched (still ours).
    assert_eq!(
        String::from_utf8(p.read("scene.json")).unwrap(),
        scene_json(6.0, 1.0)
    );
}

#[test]
fn explicit_strategy_resolves_and_is_recorded_in_commit() {
    let p = TempProject::new("strategy");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(5.0, 1.0).as_bytes());
    commit_msg(p.path(), "base");
    vcs::branch_create(p.path(), "feature", None).unwrap();
    vcs::checkout(p.path(), "feature", false).unwrap();
    p.write("scene.json", scene_json(9.0, 1.0).as_bytes());
    commit_msg(p.path(), "feature: alpha 9");
    vcs::checkout(p.path(), "main", false).unwrap();
    p.write("scene.json", scene_json(6.0, 1.0).as_bytes());
    commit_msg(p.path(), "main: alpha 6");

    let m = vcs::merge(
        p.path(),
        "feature",
        &MergeOptions {
            strategy: Some("theirs".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(m.status, "merged");
    assert_eq!(m.strategy.as_deref(), Some("theirs"));
    assert_eq!(m.resolved_by_strategy, 1);
    assert!(!m.conflicts.is_empty(), "resolved conflicts are still reported");
    let commit = vcs::model::read_commit(p.path(), m.commit.as_deref().unwrap()).unwrap();
    assert!(commit.message.contains("Merge strategy: theirs"));
    assert_eq!(commit.merge_strategy.as_deref(), Some("theirs"));
    assert_eq!(
        String::from_utf8(p.read("scene.json")).unwrap(),
        scene_json(9.0, 1.0)
    );

    // A bad strategy is refused by name.
    let e = vcs::merge(
        p.path(),
        "feature",
        &MergeOptions {
            strategy: Some("both".to_string()),
            ..Default::default()
        },
    )
    .unwrap_err();
    match e {
        VcsError::BadStrategy { strategy } => assert_eq!(strategy, "both"),
        other => panic!("expected BadStrategy, got {other}"),
    }
}

#[test]
fn mesh_or_binary_changed_on_both_sides_conflicts_by_object_id() {
    let p = TempProject::new("binary_conflict");
    vcs::init(p.path()).unwrap();
    p.write("meshes/wing.stl", b"base mesh bytes");
    p.write("notes.txt", b"base note");
    commit_msg(p.path(), "base");
    vcs::branch_create(p.path(), "feature", None).unwrap();
    vcs::checkout(p.path(), "feature", false).unwrap();
    p.write("meshes/wing.stl", b"feature mesh bytes");
    p.write("notes.txt", b"feature note");
    commit_msg(p.path(), "feature edits");
    vcs::checkout(p.path(), "main", false).unwrap();
    p.write("meshes/wing.stl", b"main mesh bytes");
    p.write("notes.txt", b"main note");
    commit_msg(p.path(), "main edits");

    let m = vcs::merge(p.path(), "feature", &MergeOptions::default()).unwrap();
    assert_eq!(m.status, "conflict");
    assert_eq!(m.conflicts.len(), 2);
    let mesh = m.conflicts.iter().find(|c| c.path == "meshes/wing.stl").unwrap();
    assert_eq!(mesh.kind, blackbird_vcs::merge::ConflictKind::Binary);
    assert!(mesh.ours_object.is_some() && mesh.theirs_object.is_some());
    assert_ne!(mesh.ours_object, mesh.theirs_object);
    let note = m.conflicts.iter().find(|c| c.path == "notes.txt").unwrap();
    assert_eq!(note.kind, blackbird_vcs::merge::ConflictKind::Binary);
}

// ---------------------------------------------------------------------------
// 4. a corrupt object file fails fsck and any read by name
// ---------------------------------------------------------------------------

#[test]
fn corrupt_object_fails_fsck_and_reads_by_name() {
    let p = TempProject::new("corrupt");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(4.0, 1.0).as_bytes());
    let c = commit_msg(p.path(), "one");

    // Flip a byte in the commit object file.
    let commit_path = vcs::object::object_path(p.path(), &c.commit).unwrap();
    let mut bytes = std::fs::read(&commit_path).unwrap();
    // Change one byte inside the message text so the JSON still parses but
    // the hash no longer matches.
    let pos = bytes.len() / 2;
    bytes[pos] ^= 0x01;
    std::fs::write(&commit_path, &bytes).unwrap();

    // Any read of that object fails by name.
    match vcs::model::read_commit(p.path(), &c.commit) {
        Err(VcsError::CorruptObject { id, reason }) => {
            assert_eq!(id, c.commit);
            assert!(reason.contains(&c.commit) || reason.contains("hashes to"));
        }
        other => panic!("expected CorruptObject, got {other:?}"),
    }
    // Also via a repo operation that reads the commit.
    match vcs::log(p.path(), None) {
        Err(VcsError::CorruptObject { id, .. }) => assert_eq!(id, c.commit),
        other => panic!("expected CorruptObject from log, got {other:?}"),
    }

    // fsck reports it and is not ok.
    let report: FsckReport = vcs::fsck(p.path()).unwrap();
    assert!(!report.ok);
    assert!(
        report.problems.iter().any(|pr| pr.kind == "corrupt_object"
            && pr.id.as_deref() == Some(c.commit.as_str())),
        "problems: {:?}",
        report.problems
    );

    // Corrupting a scene object (referenced by the tree) is also found.
    // First restore a valid store.
    let p2 = TempProject::new("corrupt_scene");
    vcs::init(p2.path()).unwrap();
    p2.write("scene.json", scene_json(4.0, 1.0).as_bytes());
    let c2 = commit_msg(p2.path(), "one");
    let scene_id = tree_entry_id(p2.path(), &c2.tree, "scene.json");
    let scene_path = vcs::object::object_path(p2.path(), &scene_id).unwrap();
    let mut sb = std::fs::read(&scene_path).unwrap();
    sb[0] ^= 0xff;
    std::fs::write(&scene_path, &sb).unwrap();
    // Reading the scene object fails by name.
    match vcs::object::read(p2.path(), &scene_id) {
        Err(VcsError::CorruptObject { id, .. }) => assert_eq!(id, scene_id),
        other => panic!("expected CorruptObject, got {other:?}"),
    }
    let report2 = vcs::fsck(p2.path()).unwrap();
    assert!(!report2.ok);
    assert!(
        report2
            .problems
            .iter()
            .any(|pr| pr.kind == "corrupt_object" && pr.id.as_deref() == Some(scene_id.as_str())),
        "problems: {:?}",
        report2.problems
    );
}

#[test]
fn fsck_passes_on_a_clean_store_and_finds_missing_objects() {
    let p = TempProject::new("fsck_clean");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(4.0, 1.0).as_bytes());
    commit_msg(p.path(), "one");
    let report = vcs::fsck(p.path()).unwrap();
    assert!(report.ok, "{report:?}");
    assert_eq!(report.commits_checked, 1);
    assert_eq!(report.trees_checked, 1);
    assert!(report.problems.is_empty());

    // Delete a referenced object: fsck reports missing by name and reads fail.
    let scene_id = tree_entry_id(
        p.path(),
        &vcs::log(p.path(), None).unwrap().entries[0].tree,
        "scene.json",
    );
    let scene_path = vcs::object::object_path(p.path(), &scene_id).unwrap();
    std::fs::remove_file(&scene_path).unwrap();
    let report = vcs::fsck(p.path()).unwrap();
    assert!(!report.ok);
    assert!(report
        .problems
        .iter()
        .any(|pr| pr.kind == "missing_object" && pr.id.as_deref() == Some(scene_id.as_str())));
}

// ---------------------------------------------------------------------------
// 5. checkout refuses to overwrite locally modified files without --force
// ---------------------------------------------------------------------------

#[test]
fn checkout_refuses_local_changes_lists_them_and_force_overwrites() {
    let p = TempProject::new("local_changes");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(4.0, 1.0).as_bytes());
    p.write("data.txt", b"one");
    commit_msg(p.path(), "first");
    p.write("scene.json", scene_json(6.0, 1.0).as_bytes());
    p.write("data.txt", b"two");
    commit_msg(p.path(), "second");
    let first = vcs::log(p.path(), None)
        .unwrap()
        .entries
        .iter()
        .find(|e| e.message == "first")
        .unwrap()
        .id
        .clone();

    // Locally modify scene.json (uncommitted).
    let local = scene_json(9.0, 1.0);
    p.write("scene.json", local.as_bytes());

    match vcs::checkout(p.path(), &first, false) {
        Err(VcsError::LocalChanges { paths }) => assert_eq!(paths, vec!["scene.json".to_string()]),
        other => panic!("expected LocalChanges, got {other:?}"),
    }
    // Nothing was changed by the refused checkout.
    assert_eq!(String::from_utf8(p.read("scene.json")).unwrap(), local);
    assert_eq!(p.read("data.txt"), b"two");
    // HEAD stayed on main at the second commit.
    let head = vcs::head_info(p.path()).unwrap();
    assert_eq!(head.branch.as_deref(), Some("main"));

    // With --force the checkout proceeds and discards the local edit.
    let out = vcs::checkout(p.path(), &first, true).unwrap();
    assert!(out.forced);
    assert!(out.detached);
    assert_eq!(
        String::from_utf8(p.read("scene.json")).unwrap(),
        scene_json(4.0, 1.0)
    );
    assert_eq!(p.read("data.txt"), b"one");
}

#[test]
fn restore_puts_named_paths_back_without_moving_head() {
    let p = TempProject::new("restore");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(4.0, 1.0).as_bytes());
    p.write("data.txt", b"one");
    commit_msg(p.path(), "first");
    p.write("data.txt", b"two");
    commit_msg(p.path(), "second");
    let head_before = vcs::head_info(p.path()).unwrap();
    p.write("data.txt", b"locally modified");
    let r = vcs::restore(p.path(), "HEAD", &["data.txt".to_string()]).unwrap();
    assert_eq!(r.restored, vec!["data.txt".to_string()]);
    assert_eq!(p.read("data.txt"), b"two");
    assert_eq!(vcs::head_info(p.path()).unwrap(), head_before);
    // Unknown path is refused by name.
    match vcs::restore(p.path(), "HEAD", &["nope.txt".to_string()]) {
        Err(VcsError::PathNotInCommit { path, .. }) => assert_eq!(path, "nope.txt"),
        other => panic!("expected PathNotInCommit, got {other:?}"),
    }
}

#[test]
fn status_reports_modified_added_deleted_by_content_hash() {
    let p = TempProject::new("status");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(4.0, 1.0).as_bytes());
    p.write("data.txt", b"one");
    commit_msg(p.path(), "first");
    let clean: StatusResult = vcs::status(p.path()).unwrap();
    assert!(clean.clean);
    // Same-length rewrite with different content: a timestamp-only check
    // could miss it; content hashing cannot.
    p.write("data.txt", b"two");
    p.write("new.txt", b"new");
    p.remove("scene.json");
    let st = vcs::status(p.path()).unwrap();
    assert!(!st.clean);
    assert_eq!(st.modified.len(), 1);
    assert_eq!(st.modified[0].path, "data.txt");
    assert_eq!(st.added.len(), 1);
    assert_eq!(st.added[0].path, "new.txt");
    assert_eq!(st.deleted.len(), 1);
    assert_eq!(st.deleted[0].path, "scene.json");
    assert_eq!(st.compared_by, "sha256");
}

// ---------------------------------------------------------------------------
// Path/ref validation and other contract checks
// ---------------------------------------------------------------------------

#[test]
fn paths_and_branch_names_are_validated_by_name() {
    let bad_paths = [
        ("", "empty"),
        ("/abs/path.json", "absolute"),
        ("C:\\abs\\path.json", "drive"),
        ("../escape.json", "parent"),
        ("a/../../escape.json", "parent"),
        ("a//b.json", "empty segment"),
        (".blackbird/vcs/HEAD", "store dir"),
        ("a/./b.json", "dot segment"),
    ];
    for (raw, why) in bad_paths {
        match vcs::util::validate_rel_path(raw) {
            Err(VcsError::InvalidPath { path, reason }) => {
                assert_eq!(path, raw, "error names the path ({why})");
                assert!(!reason.is_empty());
            }
            other => panic!("expected InvalidPath for {raw:?} ({why}), got {other:?}"),
        }
    }
    assert_eq!(vcs::util::validate_rel_path("a\\b\\c.json").unwrap(), "a/b/c.json");

    for bad in ["", "with space", "a..b", "/lead", "trail/", "a//b", "a.lock/", ".hidden", "HEAD", "-x", "a@{b"] {
        assert!(
            vcs::util::validate_branch_name(bad).is_err(),
            "branch name {bad:?} should be refused"
        );
    }
    assert!(vcs::util::validate_branch_name("feature/vcs-phase-1").is_ok());
}

#[test]
fn init_is_idempotent_and_refuses_a_different_format() {
    let p = TempProject::new("init");
    let first = vcs::init(p.path()).unwrap();
    assert!(first.created);
    assert_eq!(first.format, "1");
    let again = vcs::init(p.path()).unwrap();
    assert!(!again.created, "second init leaves the store alone");
    let fmt = vcs::object::vcs_dir(p.path()).join("format");
    assert_eq!(std::fs::read_to_string(&fmt).unwrap(), "1\n");
    // A different format is refused by name, never clobbered.
    std::fs::write(&fmt, "2\n").unwrap();
    match vcs::init(p.path()) {
        Err(VcsError::UnsupportedFormat { found, expected, .. }) => {
            assert_eq!(found, "2");
            assert_eq!(expected, "1");
        }
        other => panic!("expected UnsupportedFormat, got {other:?}"),
    }
    assert_eq!(std::fs::read_to_string(&fmt).unwrap(), "2\n", "never overwritten");
}

#[test]
fn commit_refuses_empty_without_allow_empty_and_requires_message() {
    let p = TempProject::new("empty");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(4.0, 1.0).as_bytes());
    commit_msg(p.path(), "first");
    match vcs::commit(
        p.path(),
        &CommitOptions {
            author: None,
            message: "no change".to_string(),
            allow_empty: false,
            timestamp: None,
        },
    ) {
        Err(VcsError::EmptyCommit { .. }) => {}
        other => panic!("expected EmptyCommit, got {other:?}"),
    }
    let ok = vcs::commit(
        p.path(),
        &CommitOptions {
            author: None,
            message: "empty but allowed".to_string(),
            allow_empty: true,
            timestamp: None,
        },
    )
    .unwrap();
    assert!(ok.empty);
    // Empty message is refused.
    match vcs::commit(
        p.path(),
        &CommitOptions {
            author: None,
            message: "   ".to_string(),
            allow_empty: true,
            timestamp: None,
        },
    ) {
        Err(VcsError::BadArgument { .. }) => {}
        other => panic!("expected BadArgument, got {other:?}"),
    }
}

#[test]
fn branch_delete_rules_and_log_newest_first_with_limit() {
    let p = TempProject::new("branches");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(1.0, 1.0).as_bytes());
    let c1 = commit_msg(p.path(), "one");
    p.write("scene.json", scene_json(2.0, 1.0).as_bytes());
    let c2 = vcs::commit(
        p.path(),
        &CommitOptions {
            author: None,
            message: "two".to_string(),
            allow_empty: false,
            timestamp: Some("2026-12-16T11:00:00Z".to_string()),
        },
    )
    .unwrap();
    assert_ne!(c1.commit, c2.commit);
    // Log is newest-first and honours the limit.
    let log = vcs::log(p.path(), None).unwrap();
    assert_eq!(log.entries[0].id, c2.commit);
    assert_eq!(log.entries[1].id, c1.commit);
    assert_eq!(log.entries[0].short_id.len(), 12);
    assert!(log.entries[0].is_head);
    assert_eq!(log.entries[0].timestamp, "2026-12-16T11:00:00Z");
    let limited = vcs::log(p.path(), Some(1)).unwrap();
    assert_eq!(limited.entries.len(), 1);
    assert_eq!(limited.total_reachable, 2);

    // Branch listing/current.
    let list = vcs::branch_list(p.path()).unwrap();
    assert_eq!(list.branches.len(), 1);
    assert_eq!(list.branches[0].name, "main");
    assert!(list.branches[0].is_current);
    assert_eq!(list.branches[0].commit, c2.commit);

    // Create a branch at the older commit, make it ahead with a new commit,
    // then delete rules: current refused; unmerged refused without force;
    // force succeeds.
    vcs::branch_create(p.path(), "side", Some(&c1.commit)).unwrap();
    vcs::checkout(p.path(), "side", false).unwrap();
    p.write("scene.json", scene_json(3.0, 1.0).as_bytes());
    commit_msg(p.path(), "side work");
    vcs::checkout(p.path(), "main", false).unwrap();
    match vcs::branch_delete(p.path(), "main", false) {
        Err(VcsError::DeleteCurrentBranch { name }) => assert_eq!(name, "main"),
        other => panic!("expected DeleteCurrentBranch, got {other:?}"),
    }
    match vcs::branch_delete(p.path(), "side", false) {
        Err(VcsError::BranchNotMerged { name, .. }) => assert_eq!(name, "side"),
        other => panic!("expected BranchNotMerged, got {other:?}"),
    }
    let removed = vcs::branch_delete(p.path(), "side", true).unwrap();
    assert!(removed.forced);
    assert_eq!(removed.deleted, "side");
    let branches: Vec<BranchInfo> = vcs::branch_list(p.path()).unwrap().branches;
    assert_eq!(branches.len(), 1);
}

#[test]
fn log_all_union_includes_other_branch_commits_and_labels_tips() {
    let p = TempProject::new("log_all");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(1.0, 1.0).as_bytes());
    let base = commit_msg(p.path(), "base");
    vcs::branch_create(p.path(), "feature", None).unwrap();
    vcs::checkout(p.path(), "feature", false).unwrap();
    p.write("scene.json", scene_json(2.0, 1.0).as_bytes());
    let feature = commit_msg(p.path(), "feature work");
    vcs::checkout(p.path(), "main", false).unwrap();
    p.write("scene.json", scene_json(3.0, 1.0).as_bytes());
    let main = commit_msg(p.path(), "main work");

    // `log` sees only what HEAD reaches: base + main.
    let head_log = vcs::log(p.path(), None).unwrap();
    assert_eq!(head_log.entries.len(), 2);
    assert!(head_log
        .entries
        .iter()
        .all(|e| e.id != feature.commit));

    // `log_all` unions every branch tip, labels each tip, marks HEAD.
    let all = vcs::log_all(p.path(), None).unwrap();
    assert_eq!(all.entries.len(), 3);
    assert_eq!(all.total_reachable, 3);
    assert_eq!(all.entries.iter().filter(|e| e.is_head).count(), 1);
    let main_entry = all
        .entries
        .iter()
        .find(|e| e.id == main.commit)
        .expect("main commit");
    assert!(main_entry.branches.iter().any(|b| b == "main"));
    assert!(main_entry.is_head);
    let feature_entry = all
        .entries
        .iter()
        .find(|e| e.id == feature.commit)
        .expect("feature commit");
    assert!(feature_entry.branches.iter().any(|b| b == "feature"));
    assert!(!feature_entry.is_head);
    assert_eq!(feature_entry.parents, vec![base.commit.clone()]);
    let limited = vcs::log_all(p.path(), Some(1)).unwrap();
    assert_eq!(limited.entries.len(), 1);
    assert_eq!(limited.total_reachable, 3);
}

#[test]
fn diff_names_json_paths_with_before_and_after() {
    let p = TempProject::new("diff");
    vcs::init(p.path()).unwrap();
    p.write(
        "scene.json",
        scene_json(5.0, 1.0)
            .as_bytes(),
    );
    commit_msg(p.path(), "base");
    p.write("scene.json", scene_json(6.5, 1.5).as_bytes());
    let d = vcs::diff(p.path(), None, None).unwrap();
    assert_eq!(d.a.label, "HEAD");
    assert_eq!(d.b.label, "working");
    assert_eq!(d.summary.files_modified, 1);
    let f = &d.files[0];
    assert_eq!(f.path, "scene.json");
    assert_eq!(f.kind, vcs::ObjectKind::Scene);
    let alpha = f
        .fields
        .iter()
        .find(|c| c.path == "operating_point.angle_of_attack_deg")
        .expect("alpha field change");
    // `scene_json(5.0, …)` formats 5.0 as `5` in JSON, so the leaf is `5`.
    assert_eq!(alpha.rendered, "operating_point.angle_of_attack_deg: 5 -> 6.5");
    assert!(f
        .fields
        .iter()
        .any(|c| c.path == "solver.wing.root_chord_m" && c.rendered.contains("1 -> 1.5")));
    assert!(f
        .fields
        .iter()
        .any(|c| c.path == "solver.wing.tip_chord_m" && c.rendered.contains("1 -> 1.5")));
    // Commit the new content: the working tree now matches HEAD.
    commit_msg(p.path(), "bump alpha and chord");
    let d2 = vcs::diff(p.path(), None, None).unwrap();
    assert!(d2.files.is_empty(), "files: {:?}", d2.files);
    assert_eq!(d2.summary.files_unchanged, 1);
}

#[test]
fn diff_of_committed_revisions_and_missing_refusals() {
    let p = TempProject::new("diff_revs");
    vcs::init(p.path()).unwrap();
    p.write("scene.json", scene_json(5.0, 1.0).as_bytes());
    commit_msg(p.path(), "base");
    p.write("scene.json", scene_json(7.0, 1.0).as_bytes());
    let c2 = commit_msg(p.path(), "second");
    let d = vcs::diff(p.path(), Some("HEAD~"), Some("HEAD"));
    // `HEAD~` is not a supported revision syntax: refused by name, not guessed.
    assert!(d.is_err());
    let d = vcs::diff(p.path(), Some(&c2.commit), Some("working")).unwrap();
    assert_eq!(d.a.label, c2.commit);
    assert!(d.files.is_empty());
    match vcs::resolve_revision(p.path(), "no-such-branch") {
        Err(VcsError::RevisionNotFound { rev }) => assert_eq!(rev, "no-such-branch"),
        other => panic!("expected RevisionNotFound, got {other:?}"),
    }
}

#[test]
fn nothing_referenced_outside_the_project_is_written_by_paths() {
    // A scene that references `../outside.dat` is refused by name.
    let p = TempProject::new("escape_ref");
    vcs::init(p.path()).unwrap();
    let scene = r#"{
  "schema_version": "0.1.0",
  "case_name": "bad_ref",
  "operating_point": {"angle_of_attack_deg": 4.0, "reynolds_number": 1000000.0, "mach": 0.0},
  "airfoil": {"kind": "uiuc_dat", "path": "../outside.dat"}
}"#
    .to_string();
    p.write("scene.json", scene.as_bytes());
    match vcs::commit(
        p.path(),
        &CommitOptions {
            author: None,
            message: "should fail".to_string(),
            allow_empty: false,
            timestamp: None,
        },
    ) {
        Err(VcsError::BadReference { scene, path, .. }) => {
            assert_eq!(scene, "scene.json");
            assert_eq!(path, "../outside.dat");
        }
        other => panic!("expected BadReference, got {other:?}"),
    }
}
