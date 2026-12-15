//! Golden canonical hashes for every shipped scene file (Mods.md §7.4).
//!
//! §5.1 promises that existing scene files keep their canonical hash and an
//! unmodded receipt stays byte-identical. This gate walks every
//! `cases/**/scene.json` and `cases/**/case.blackbird.json`, parses it through
//! the owning crate's ordinary `from_json_str` path (a `CaseScene`, or a
//! `StructScene` for a structural case), computes the scene's `canonical_hash`
//! and compares it with `cases/scene_hashes.json`.
//!
//! A drift, a missing entry or an orphan entry fails naming the file and the
//! measured hash. Re-recording is deliberate: set `RECORD_SCENE_HASHES=1` and
//! run this test, then inspect the diff.
//!
//! It lives in `blackbird-cli` because no single simulation crate parses both
//! scene schemas; the CLI is where both meet.

use blackbird_core::scene::CaseScene;
use blackbird_structures::StructScene;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn cases_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cases")
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display()));
    let mut paths: Vec<PathBuf> = entries.map(|e| e.expect("dir entry").path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            walk(&path, out);
        } else {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name == "scene.json" || name == "case.blackbird.json" {
                out.push(path);
            }
        }
    }
}

fn relative_key(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// Parses one scene with whichever of the two shipped scene schemas owns it.
fn hash_scene(raw: &str) -> Result<String, String> {
    match CaseScene::from_json_str(raw) {
        Ok(scene) => scene
            .canonical_hash()
            .map_err(|e| format!("CaseScene::canonical_hash: {e}")),
        Err(case_err) => match StructScene::from_json_str(raw) {
            Ok(scene) => scene
                .canonical_hash()
                .map_err(|e| format!("StructScene::canonical_hash: {e}")),
            Err(struct_err) => Err(format!(
                "not a CaseScene ({case_err}) and not a StructScene ({struct_err})"
            )),
        },
    }
}

#[test]
fn every_shipped_scene_keeps_its_canonical_hash() {
    let root = cases_dir();
    let mut files = Vec::new();
    walk(&root, &mut files);
    files.sort();
    assert!(
        files.len() >= 15,
        "positive control: the walk found {} scene files under {}, expected at least 15",
        files.len(),
        root.display()
    );

    let mut measured: BTreeMap<String, String> = BTreeMap::new();
    for path in &files {
        let raw = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let hash = hash_scene(&raw)
            .unwrap_or_else(|e| panic!("{} does not parse: {e}", path.display()));
        measured.insert(relative_key(&root, path), hash);
    }

    let golden_path = root.join("scene_hashes.json");
    if std::env::var_os("RECORD_SCENE_HASHES").is_some() {
        std::fs::write(&golden_path, serde_json::to_string_pretty(&measured).unwrap() + "\n")
            .expect("record golden");
    }
    let golden_raw = std::fs::read_to_string(&golden_path).unwrap_or_else(|e| {
        panic!(
            "read {}: {e}\nrecorded hashes:\n{}",
            golden_path.display(),
            serde_json::to_string_pretty(&measured).unwrap()
        )
    });
    let golden: BTreeMap<String, String> = serde_json::from_str(&golden_raw).unwrap_or_else(|e| {
        panic!(
            "{} is not a JSON object of path -> sha256: {e}",
            golden_path.display()
        )
    });

    let mut problems = Vec::new();
    for (key, hash) in &measured {
        match golden.get(key) {
            Some(want) if want == hash => {}
            Some(want) => problems.push(format!(
                "{key}: canonical hash drifted (measured {hash}, golden {want})"
            )),
            None => problems.push(format!(
                "{key}: not recorded in cases/scene_hashes.json (measured {hash})"
            )),
        }
    }
    for key in golden.keys() {
        if !measured.contains_key(key) {
            problems.push(format!(
                "{key}: recorded in cases/scene_hashes.json but no such scene file exists"
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "golden scene hash drift ({} file(s) walked):\n{}",
        measured.len(),
        problems.join("\n")
    );
    assert_eq!(measured.len(), golden.len());
}

/// The hash is over the parsed scene, not over the bytes on disk: a
/// re-indented or key-reordered file with the same values hashes the same,
/// while changing a value changes the hash. That is what makes the golden
/// file a scene contract rather than a formatting check. Checked for both
/// schemas.
#[test]
fn the_golden_hash_is_over_parsed_values_not_file_bytes() {
    let root = cases_dir();

    // CaseScene.
    let raw = std::fs::read_to_string(root.join("wing_vlm_re1e6/scene.json"))
        .expect("read wing_vlm_re1e6/scene.json");
    let a = CaseScene::from_json_str(&raw).expect("parse CaseScene");
    let hash_a = a.canonical_hash().expect("hash CaseScene");
    let mut value: serde_json::Value = serde_json::from_str(&raw).expect("json value");
    if let Some(obj) = value.as_object_mut() {
        if let Some(first) = obj.keys().next().cloned() {
            if let Some(v) = obj.remove(&first) {
                obj.insert(first, v);
            }
        }
    }
    let reformatted = serde_json::to_string_pretty(&value).expect("pretty");
    let b = CaseScene::from_json_str(&reformatted).expect("parse reformatted CaseScene");
    assert_eq!(
        b.canonical_hash().expect("hash"),
        hash_a,
        "CaseScene: whitespace/key order must not change the canonical hash"
    );
    let mut changed = a.clone();
    changed.seed = changed.seed.wrapping_add(1);
    assert_ne!(
        changed.canonical_hash().expect("hash"),
        hash_a,
        "CaseScene: a changed value must change the canonical hash"
    );

    // StructScene.
    let raw = std::fs::read_to_string(root.join("structures_cantilever/scene.json"))
        .expect("read structures_cantilever/scene.json");
    let a = StructScene::from_json_str(&raw).expect("parse StructScene");
    let hash_a = a.canonical_hash().expect("hash StructScene");
    let mut value: serde_json::Value = serde_json::from_str(&raw).expect("json value");
    if let Some(obj) = value.as_object_mut() {
        if let Some(first) = obj.keys().next().cloned() {
            if let Some(v) = obj.remove(&first) {
                obj.insert(first, v);
            }
        }
    }
    let reformatted = serde_json::to_string_pretty(&value).expect("pretty");
    let b = StructScene::from_json_str(&reformatted).expect("parse reformatted StructScene");
    assert_eq!(
        b.canonical_hash().expect("hash"),
        hash_a,
        "StructScene: whitespace/key order must not change the canonical hash"
    );
    let mut changed = a.clone();
    changed.seed = changed.seed.wrapping_add(1);
    assert_ne!(
        changed.canonical_hash().expect("hash"),
        hash_a,
        "StructScene: a changed value must change the canonical hash"
    );
}
