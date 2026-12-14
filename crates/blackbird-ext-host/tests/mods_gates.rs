//! The `Mods.md` §5 gates that need a real directory on disk.
//!
//! Each test writes an extension into a temporary project root and drives the
//! public API the CLI drives: `discover` -> `load` -> `run_scene_with_extensions`
//! -> `unload`. Nothing here reaches into private state, so a test that passes
//! is a statement about the shipped path and not about a helper that only
//! tests use.
//!
//! The four gates covered here are the ones a `#[cfg(test)]` module inside
//! one backend cannot express:
//!
//! 1. an unmodded host reproduces the direct run's results *and* receipt bytes,
//! 2. an override answers, and `unload` restores the baseline exactly,
//! 3. `delete` and a sealed target are refused by name,
//! 4. two equal-priority edits of one target are refused as ambiguous.
//!
//! The remaining §5 gates live beside the code they constrain: the WASM fuel
//! and Rune timeout gates are in `wasm.rs` / `rune.rs`, the non-finite answer
//! gate in `blackbird-solvers::extension`, and the SHA-256 baseline is also
//! pinned by `blackbird-core`'s scene-hash tests.

use std::path::{Path, PathBuf};

use blackbird_core::{CancelToken, CaseScene};
use blackbird_ext_host::{
    build_extension, run_scene_with_extensions, scaffold_extension, BackendKind, BootProfile,
    BuildOptions, CapabilityKind, CapabilityMode, ExtensionRegistry, ExtensionState,
    ScaffoldRequest,
};
use blackbird_solvers::run_scene;
use serde_json::json;

/// A fresh project root with an empty `extensions/` directory.
///
/// Under `CARGO_TARGET_TMPDIR` (the workspace's own `target/`), not the OS temp
/// directory: on the Dell host the build tree lives on `F:` and the system
/// temp directory is on `C:`, and a native-dll gate compiles cargo output.
fn test_root(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("bb-mods-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("extensions")).expect("create extensions root");
    dir
}

fn write(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create parent");
    }
    std::fs::write(path, body).expect("write file");
}

/// An `extension.json` with exactly one capability.
fn manifest_json(id: &str, backend: &str, entry: &str, capability: &str) -> String {
    format!(
        r#"{{
  "schema_version": "0.1.0",
  "abi_version": 1,
  "id": "{id}",
  "name": "{id}",
  "version": "0.1.0",
  "description": "Mods.md section 5 gate fixture",
  "backend": "{backend}",
  "entry": "{entry}",
  "capabilities": [ {capability} ],
  "license": "MIT OR Apache-2.0"
}}"#
    )
}

/// A declarative pack that overrides `solver:builtin.vlm` with a recorded
/// answer.
///
/// The answer is a *recorded* value, not a solved case, and its `note` says so:
/// a gate that proved the plumbing with a plausible-looking coefficient and no
/// note would be exactly the fabricated measurement this project refuses.
fn write_override(root: &Path, id: &str, priority: i32, answer: &str) {
    let dir = root.join("extensions").join(id);
    write(
        &dir.join("extension.json"),
        &manifest_json(
            id,
            "declarative",
            "pack.json",
            &format!(
                r#"{{"kind":"solver","id":"{id}.main","mode":"override",
                     "target":"solver:builtin.vlm","priority":{priority},
                     "description":"recorded answer, not a solve"}}"#
            ),
        ),
    );
    write(
        &dir.join("pack.json"),
        &format!(r#"{{"capabilities":{{"{id}.main": {answer}}}}}"#),
    );
}

/// A registry that has discovered but loaded nothing.
fn discovered(root: &Path) -> ExtensionRegistry {
    let mut registry = ExtensionRegistry::new(root);
    // Core-only boot: `discover` records state, and each test loads exactly
    // what it means to load. A standard boot here would make the test's
    // "loaded_count is 0" assertion depend on what else is on the machine.
    registry.set_profile(BootProfile::CoreOnly);
    registry.discover();
    registry
}

fn vlm_scene() -> CaseScene {
    serde_json::from_value(json!({
        "schema_version": "0.1.0",
        "case_name": "mods_gate_vlm",
        "operating_point": { "angle_of_attack_deg": 4.0, "reynolds_number": 1_000_000.0 },
        "solver": { "kind": "vlm" }
    }))
    .expect("valid scene")
}

/// A scene whose solver is an extension, by id only.
fn extension_scene(extension: &str) -> CaseScene {
    serde_json::from_value(json!({
        "schema_version": "0.1.0",
        "case_name": "mods_gate_extension",
        "operating_point": { "angle_of_attack_deg": 4.0, "reynolds_number": 1_000_000.0 },
        "solver": { "kind": "extension", "extension": extension }
    }))
    .expect("valid scene")
}

/// Gate 1 (`Mods.md` §5, hash & baseline preservation): with nothing loaded,
/// the hosted path and the direct path produce the same results and the same
/// receipt bytes.
///
/// This is the gate that makes every later "modded" claim meaningful: if the
/// seam changed an unmodded run at all, the baseline every reference number
/// was measured against would have moved.
#[test]
fn an_unmodded_host_reproduces_the_direct_run_byte_for_byte() {
    let root = test_root("baseline");
    let scene = vlm_scene();

    let direct = run_scene(&scene, &root).expect("direct run");
    let mut registry = discovered(&root);
    assert_eq!(registry.loaded_count(), 0);
    let hosted = run_scene_with_extensions(&mut registry, &scene, &root, &CancelToken::never())
        .expect("hosted run");

    assert_eq!(
        json!(direct.results),
        json!(hosted.results),
        "an empty registry changed the results"
    );
    assert_eq!(
        serde_json::to_vec(&direct.receipt).unwrap(),
        serde_json::to_vec(&hosted.receipt).unwrap(),
        "an empty registry changed the receipt bytes"
    );
    assert_eq!(direct.receipt.scene_hash, hosted.receipt.scene_hash);
    assert_eq!(direct.receipt.results_hash, hosted.receipt.results_hash);
    assert!(
        hosted.receipt.extensions_applied.is_empty(),
        "no extension is loaded, so nothing may claim provenance"
    );
    // The field is absent from the serialized receipt, not an empty array:
    // that absence is what keeps old receipts reading unchanged.
    let text = serde_json::to_string(&hosted.receipt).unwrap();
    assert!(
        !text.contains("extensions_applied"),
        "an unmodded receipt must not carry the key at all: {text}"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Gate 2 (`Mods.md` §5, policy & isolation): an `override` answers, and
/// `unload` puts the first-party answer back bit for bit.
///
/// The reversibility is the whole reason `override` is a *layer* rather than a
/// replacement: the implementation underneath is never touched, so unloading
/// cannot leave a half-restored capability behind.
#[test]
fn an_override_answers_then_unload_restores_the_exact_baseline() {
    let root = test_root("override");
    write_override(
        &root,
        "user.gate.override",
        0,
        r#"{"cl":0.9,"cd":0.5,"cm":-0.25,"attached_flow":true,
            "note":"recorded answer from a declarative pack: not a solved case"}"#,
    );
    let scene = vlm_scene();
    let direct = run_scene(&scene, &root).expect("direct run");

    let mut registry = discovered(&root);
    registry.load("user.gate.override").expect("load override");
    assert!(registry.has_edits(), "an override is an edit");
    assert_eq!(registry.loaded_count(), 1);
    assert_eq!(
        registry.entry("user.gate.override").map(|e| e.state),
        Some(ExtensionState::Loaded)
    );

    let modded = run_scene_with_extensions(&mut registry, &scene, &root, &CancelToken::never())
        .expect("modded run");
    assert_eq!(
        modded.receipt.headline_coefficients.cl, 0.9,
        "the override's own coefficient must be the headline"
    );
    assert!(
        modded.results.get("extension_solver").is_some(),
        "the mod's numbers are namespaced, not merged into a first-party block"
    );
    assert_eq!(
        modded.receipt.extensions_applied.len(),
        1,
        "the receipt names what answered it"
    );
    assert_ne!(
        modded.receipt.results_hash, direct.receipt.results_hash,
        "a modded run must not hash like the baseline"
    );

    registry.unload("user.gate.override").expect("unload");
    assert!(!registry.has_edits(), "unloading removes the edit");
    assert_eq!(registry.loaded_count(), 0);

    let restored =
        run_scene_with_extensions(&mut registry, &scene, &root, &CancelToken::never())
            .expect("restored run");
    assert_eq!(
        json!(restored.results),
        json!(direct.results),
        "unload must restore the first-party answer exactly"
    );
    assert_eq!(
        serde_json::to_vec(&restored.receipt).unwrap(),
        serde_json::to_vec(&direct.receipt).unwrap(),
        "the restored receipt must be the baseline receipt"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Gate 2: `delete` is not a mode, and the refusal names it.
#[test]
fn a_delete_mode_is_refused_by_name() {
    let root = test_root("delete");
    let id = "user.gate.delete";
    let dir = root.join("extensions").join(id);
    write(
        &dir.join("extension.json"),
        &manifest_json(
            id,
            "declarative",
            "pack.json",
            r#"{"kind":"solver","id":"user.gate.delete.main","mode":"delete",
                 "target":"solver:builtin.vlm"}"#,
        ),
    );
    write(&dir.join("pack.json"), r#"{"capabilities":{}}"#);

    let mut registry = discovered(&root);
    let err = registry.load(id).expect_err("delete must be refused");
    let text = err.to_string();
    assert!(text.contains("delete"), "{text}");
    assert_eq!(registry.loaded_count(), 0, "nothing was installed");
    std::fs::remove_dir_all(&root).ok();
}

/// Gate 2: a sealed core invariant cannot be overridden.
///
/// Stronger than "the load is refused": the manifest itself is refused at
/// discovery, so a sealed target never becomes an entry that anything could
/// load, list or report as available. `ext list` shows it under
/// `rejected_manifests` with the reason.
#[test]
fn a_sealed_target_cannot_be_overridden() {
    let root = test_root("sealed");
    let id = "user.gate.sealed";
    let dir = root.join("extensions").join(id);
    write(
        &dir.join("extension.json"),
        &manifest_json(
            id,
            "declarative",
            "pack.json",
            r#"{"kind":"preflight","id":"user.gate.sealed.main","mode":"override",
                 "target":"preflight:builtin.core"}"#,
        ),
    );
    write(
        &dir.join("pack.json"),
        r#"{"capabilities":{"user.gate.sealed.main":{"blockers":[]}}}"#,
    );

    let registry = discovered(&root);
    assert!(
        registry.entry(id).is_none(),
        "a sealed target must not produce an entry"
    );
    let rejected = registry.rejected();
    assert_eq!(rejected.len(), 1, "the refusal is recorded, not swallowed");
    let text = rejected[0].1.clone();
    assert!(text.contains("sealed"), "{text}");
    assert!(text.contains("builtin.core"), "{text}");
    std::fs::remove_dir_all(&root).ok();
}

/// Gate 2: two edits of one target at one priority are ambiguous, and the
/// refusal names both extensions.
///
/// Resolution is `(priority DESC, id ASC)`. Two edits at the *same* priority
/// have no order the author chose, so picking one would be the host inventing
/// a decision; a different priority is a stated order and is accepted.
#[test]
fn two_equal_priority_overrides_are_refused_as_ambiguous() {
    let root = test_root("ambiguous");
    let answer = r#"{"cl":0.1,"cd":0.01,"cm":0.0,"attached_flow":false}"#;
    write_override(&root, "user.gate.a", 0, answer);
    write_override(&root, "user.gate.b", 0, answer);

    let mut registry = discovered(&root);
    registry.load("user.gate.a").expect("first override loads");
    let err = registry
        .load("user.gate.b")
        .expect_err("two edits at one priority must be refused");
    let text = err.to_string();
    assert!(text.contains("user.gate.a"), "{text}");
    assert!(text.contains("user.gate.b"), "{text}");
    assert_eq!(registry.loaded_count(), 1, "the first one stays loaded");
    std::fs::remove_dir_all(&root).ok();
}

/// The same two overrides at different priorities are a stated order, so both
/// load and the higher one answers.
#[test]
fn a_stated_priority_order_is_accepted_and_the_higher_priority_answers() {
    let root = test_root("priority");
    write_override(
        &root,
        "user.gate.low",
        0,
        r#"{"cl":0.1,"cd":0.01,"cm":0.0,"attached_flow":false}"#,
    );
    write_override(
        &root,
        "user.gate.high",
        5,
        r#"{"cl":0.7,"cd":0.02,"cm":0.0,"attached_flow":true}"#,
    );
    let scene = vlm_scene();
    let mut registry = discovered(&root);
    registry.load("user.gate.low").expect("low priority loads");
    registry.load("user.gate.high").expect("high priority loads");
    let out = run_scene_with_extensions(&mut registry, &scene, &root, &CancelToken::never())
        .expect("modded run");
    assert_eq!(out.receipt.headline_coefficients.cl, 0.7);
    assert_eq!(
        out.receipt.extensions_applied.len(),
        2,
        "both edits sit on the slot, so both are recorded"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Gate 2: a mod that answers a non-finite number is refused, and the refusal
/// is about the number rather than a JSON parse error.
///
/// `0.0 / 0.0` in a Rune module is the shortest way to produce one. The script
/// sandbox intercepts it at the value level (JSON has no NaN), and the
/// extension host forwards that refusal to the run instead of writing a
/// `null` headline beside a success receipt.
#[test]
fn a_mod_that_answers_a_non_finite_number_is_refused() {
    let root = test_root("nan");
    let id = "user.gate.nan";
    let dir = root.join("extensions").join(id);
    write(
        &dir.join("extension.json"),
        &manifest_json(
            id,
            "rune",
            "mod.rn",
            r#"{"kind":"solver","id":"user.gate.nan.main","mode":"add"}"#,
        ),
    );
    write(
        &dir.join("mod.rn"),
        "pub fn main() {\n    #{\"cl\": 0.0 / 0.0, \"cd\": 0.0, \"cm\": 0.0}\n}\n",
    );

    let mut registry = discovered(&root);
    registry.load(id).expect("the module compiles, so it loads");
    let scene = extension_scene(id);
    let err = run_scene_with_extensions(&mut registry, &scene, &root, &CancelToken::never())
        .expect_err("a non-finite coefficient must be refused");
    let text = err.to_string();
    assert!(text.contains("non-finite"), "{text}");
    assert!(
        text.contains("user.gate.nan"),
        "the refusal must name the extension the scene asked for: {text}"
    );
    // The host is still healthy afterwards: the refusal is a message, not a
    // poisoned process.
    assert_eq!(registry.loaded_count(), 1);
    std::fs::remove_dir_all(&root).ok();
}

/// Gate 2: a scene naming an extension that is discovered but not loaded is
/// refused, and the refusal says how to load it.
#[test]
fn a_scene_naming_an_unloaded_extension_is_refused_with_the_remedy() {
    let root = test_root("unloaded");
    write_override(
        &root,
        "user.gate.idle",
        0,
        r#"{"cl":0.5,"cd":0.02,"cm":0.0}"#,
    );
    // Rewrite the id to a `solver` capability the scene can name.
    let id = "user.gate.idle";
    let dir = root.join("extensions").join(id);
    write(
        &dir.join("extension.json"),
        &manifest_json(
            id,
            "declarative",
            "pack.json",
            r#"{"kind":"solver","id":"user.gate.idle.main","mode":"add"}"#,
        ),
    );

    let mut registry = discovered(&root);
    let scene = extension_scene(id);
    let err = run_scene_with_extensions(&mut registry, &scene, &root, &CancelToken::never())
        .expect_err("an unloaded extension cannot answer a scene");
    let text = err.to_string();
    assert!(text.contains("user.gate.idle"), "{text}");
    assert!(text.contains("ext load"), "{text}");
    std::fs::remove_dir_all(&root).ok();
}

/// Gate 4 (`Mods.md` §5, lean core build): the microkernel has **no**
/// first-party capability slots, and it still loads a mod, answers it, and
/// returns to zero on unload.
///
/// This is the gate that keeps `--no-default-features --features core-only`
/// honest. The CLI flag is a Cargo feature, so a unit test cannot build the
/// binary twice; what it *can* pin is the difference the feature makes. The
/// scripted half of the gate is `scripts/lean-build-gate.ps1`, which builds
/// both configurations and asserts `ext list` reports 0 slots in the lean one.
#[test]
fn a_core_only_registry_has_no_first_party_slots_and_still_runs_a_mod() {
    let root = test_root("core-only");

    // A full registry carries the slot table, and `builtin.core` is one of
    // the sealed preflight slots a mod must never be able to override.
    let full = ExtensionRegistry::new(&root);
    let full_slots: Vec<String> = full.slots().map(|s| s.address.clone()).collect();
    assert!(
        full_slots.len() > 20,
        "a full build registers the first-party table, got {}",
        full_slots.len()
    );
    assert!(
        full_slots.iter().any(|a| a == "preflight:builtin.core"),
        "the sealed preflight slot must exist in a full build"
    );

    // The microkernel has none of them. It is not broken; it simply has no
    // first-party capability to offer, and says so by having no slot.
    let mut registry = ExtensionRegistry::new_core_only(&root);
    assert_eq!(
        registry.slots().count(),
        0,
        "a core-only registry must carry no first-party slot"
    );
    registry.set_profile(BootProfile::CoreOnly);

    // A `.rn` mod adds its own capability. Nothing about the lean path may
    // make that harder: the loader, the sandbox and the lifecycle are the
    // same code the full build runs.
    let id = "user.coreonly.answer";
    let dir = root.join("extensions").join(id);
    write(
        &dir.join("extension.json"),
        &manifest_json(
            id,
            "rune",
            "mod.rn",
            r#"{"kind":"mcp_tool","id":"user.coreonly.answer.echo","mode":"add",
                "description":"answers what it was asked"}"#,
        ),
    );
    write(
        &dir.join("mod.rn"),
        "pub fn main() {\n    #{ \"capability\": BB_EXT_CAPABILITY, \"args\": BB_EXT_ARGS }\n}\n",
    );

    registry.discover();
    assert_eq!(registry.loaded_count(), 0, "discovery loads nothing");
    registry.load(id).expect("a core-only registry loads a rune mod");
    assert_eq!(registry.loaded_count(), 1);

    let answer = registry
        .invoke(
            "mcp_tool:user.coreonly.answer.echo",
            br#"{"alpha":4}"#,
            &CancelToken::never(),
        )
        .expect("the mod answers");
    let text = String::from_utf8_lossy(&answer);
    assert!(text.contains("user.coreonly.answer.echo"), "{text}");
    assert!(text.contains("alpha"), "{text}");

    registry.unload(id).expect("unload");
    assert_eq!(
        registry.loaded_count(),
        0,
        "unload must return the lean build to zero"
    );
    std::fs::remove_dir_all(&root).ok();
}

fn walk_files(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let Ok(read) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in read.filter_map(|e| e.ok()) {
        let path = entry.path();
        if path.is_dir() {
            out.extend(walk_files(&path));
        } else {
            out.push(path.display().to_string());
        }
    }
    out
}

/// Gate 3 (`Mods.md` §5, native `.dll` end-to-end): a loaded `.dll` survives a
/// rebuild of its own artefact, `reload` maps the new bytes, and `unload`
/// releases the library so nothing is locked.
///
/// Ignored by default because it runs cargo to produce a real `cdylib`
/// (about 15 s on the Dell host) and needs a cargo that can link a `cdylib`.
/// Run it with:
/// `BLACKBIRD_CARGO_WRAPPER=F:\bb-tools\cargo-ext.cmd cargo test -p blackbird-ext-host --test mods_gates -- --ignored`.
#[test]
#[ignore = "builds a cdylib with cargo; run with --ignored"]
fn a_loaded_native_dll_rebuilds_reloads_and_unloads_without_a_file_lock() {
    let root = test_root("native_hot_reload");
    let abi = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace crates dir")
        .join("blackbird-ext-abi");
    let dir = root.join("extensions").join("user.hot");
    let scaffold = scaffold_extension(&ScaffoldRequest {
        id: "user.hot".to_string(),
        name: None,
        backend: BackendKind::Native,
        kind: CapabilityKind::parse("solver").expect("solver kind"),
        mode: CapabilityMode::Add,
        target: None,
        out_dir: dir.clone(),
        description: Some("native hot-reload gate".to_string()),
        abi_path: Some(abi.display().to_string().replace('\\', "/")),
    })
    .expect("scaffold");
    assert!(scaffold.manifest.ends_with("extension.json"));

    let opts = BuildOptions {
        cargo: std::env::var_os("BLACKBIRD_CARGO_WRAPPER").map(PathBuf::from),
        ..BuildOptions::default()
    };
    let first = build_extension(&dir, &opts).expect("first build");
    assert!(first.artefact_bytes > 0);
    let first_sha = first.artefact_sha256.clone().expect("digest");

    let mut registry = discovered(&root);
    registry.load("user.hot").expect("load the built dll");
    assert_eq!(registry.loaded_count(), 1);
    let before = registry
        .invoke("user.hot.main", b"{}", &CancelToken::never())
        .expect("call the dll");
    let before: serde_json::Value = serde_json::from_slice(&before).expect("json answer");
    assert_eq!(before["note"], "Replace this with your result.");

    // Change the module and rebuild its artefact *while it is mapped*. A host
    // that loaded the original file in place fails here with a sharing
    // violation on Windows; the shadow copy is what makes this step pass.
    let source_path = dir.join("src").join("lib.rs");
    let source = std::fs::read_to_string(&source_path).expect("read lib.rs");
    assert!(source.contains("Replace this with your result."));
    std::fs::write(
        &source_path,
        source.replace("Replace this with your result.", "reloaded from new bytes"),
    )
    .expect("edit lib.rs");
    let second = build_extension(&dir, &opts).expect("rebuild while loaded");
    let second_artefact = second.artefact.clone().expect("a native build names its dll");
    let second_sha = second.artefact_sha256.clone().expect("digest");
    assert_ne!(
        first_sha, second_sha,
        "the rebuild must produce different bytes"
    );
    // The pin on disk moved with it.
    let manifest_text = std::fs::read_to_string(dir.join("extension.json")).expect("manifest");
    assert!(manifest_text.contains(&second_sha), "{manifest_text}");

    registry.reload("user.hot").expect("reload while loaded");
    assert_eq!(registry.loaded_count(), 1);
    let after = registry
        .invoke("user.hot.main", b"{}", &CancelToken::never())
        .expect("call the reloaded dll");
    let after: serde_json::Value = serde_json::from_slice(&after).expect("json answer");
    assert_eq!(after["note"], "reloaded from new bytes");

    registry.unload("user.hot").expect("unload");
    assert_eq!(registry.loaded_count(), 0);
    assert_eq!(
        registry.entry("user.hot").map(|e| e.state),
        Some(ExtensionState::Discovered)
    );
    // Unload dropped the mapped library, so the artefact can be deleted (on
    // Windows a still-mapped dll refuses this) and no shadow copy is left.
    std::fs::remove_file(&second_artefact).expect("the dll is no longer locked after unload");
    let leftovers: Vec<String> = walk_files(&root.join(".blackbird"))
        .into_iter()
        .filter(|p| p.ends_with(".dll"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "shadow copy left behind: {leftovers:?}"
    );
    std::fs::remove_dir_all(&root).ok();
}
