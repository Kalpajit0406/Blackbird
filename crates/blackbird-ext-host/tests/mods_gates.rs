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
use std::time::{Duration, Instant};

use blackbird_core::{CancelToken, CaseScene};
use blackbird_ext_host::{
    build_extension, run_extension_gates, run_scene_with_extensions, scaffold_extension,
    BackendKind, BootProfile, BuildOptions, CapabilityKind, CapabilityMode, ExtensionBackend,
    ExtensionRegistry, ExtensionState, InvokeContext, ScaffoldRequest,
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
    let dll_ext = format!(".{}", std::env::consts::DLL_EXTENSION);
    let leftovers: Vec<String> = walk_files(&root.join(".blackbird"))
        .into_iter()
        .filter(|p| p.ends_with(&dll_ext))
        .collect();
    assert!(
        leftovers.is_empty(),
        "shadow copy left behind: {leftovers:?}"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// P1-2 (`Mods.md` §7.2): a **user-built** `.wasm` mod, produced by the host's
/// own scaffold and builder, loads, answers, survives a rebuild with reload,
/// carries a 100,000-element `f64` field through the host's bulk imports, and
/// unloads.
///
/// Ignored by default because it runs cargo for `--target wasm32-wasip1`
/// (needs `rustup target add wasm32-wasip1`). Run it with:
/// `BLACKBIRD_CARGO_WRAPPER=F:\bb-tools\cargo-ext.cmd cargo test -p blackbird-ext-host --test mods_gates -- --ignored`.
#[test]
#[ignore = "builds a wasm module with cargo; run with --ignored"]
fn a_user_built_wasm_mod_loads_answers_reloads_and_unloads() {
    let root = test_root("wasm_lifecycle");
    let abi = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace crates dir")
        .join("blackbird-ext-abi");
    let dir = root.join("extensions").join("user.wasm_hot");
    let scaffold = scaffold_extension(&ScaffoldRequest {
        id: "user.wasm_hot".to_string(),
        name: None,
        backend: BackendKind::Wasm,
        kind: CapabilityKind::parse("solver").expect("solver kind"),
        mode: CapabilityMode::Add,
        target: None,
        out_dir: dir.clone(),
        description: Some("wasm lifecycle gate".to_string()),
        abi_path: Some(abi.display().to_string().replace('\\', "/")),
    })
    .expect("scaffold");
    assert!(scaffold.manifest.ends_with("extension.json"));
    let source_path = dir.join("src").join("lib.rs");
    let scaffold_source = std::fs::read_to_string(&source_path).expect("read lib.rs");
    assert!(
        scaffold_source.contains("export_wasm_extension!(handle)"),
        "the WASM scaffold must export the module ABI: {scaffold_source}"
    );

    let opts = BuildOptions {
        cargo: std::env::var_os("BLACKBIRD_CARGO_WRAPPER").map(PathBuf::from),
        target_dir: Some(root.join("target")),
        ..BuildOptions::default()
    };
    let first = build_extension(&dir, &opts).expect("first wasm build");
    assert!(first.artefact_bytes > 0, "empty wasm artefact");
    assert!(
        first.artefact.as_deref().unwrap_or("").ends_with("mod.wasm"),
        "{:?}",
        first.artefact
    );
    let first_sha = first.artefact_sha256.clone().expect("digest");

    let mut registry = discovered(&root);
    registry.load("user.wasm_hot").expect("load the built wasm module");
    assert_eq!(registry.loaded_count(), 1);
    let before = registry
        .invoke("user.wasm_hot.main", b"{}", &CancelToken::never())
        .expect("call the wasm module");
    let before: serde_json::Value = serde_json::from_slice(&before).expect("json answer");
    assert_eq!(before["note"], "Replace this with your result.");

    // Replace the module's body and rebuild while the old module is loaded.
    // The rebuilt module answers the same capability with a new note *and*
    // moves 100,000 `f64` through `host.fill_f64` and `host.sum_f64`, so the
    // compiled module proves the bulk path too.
    let rebuilt_source = r#"//! user.wasm_hot — rebuilt by the P1-2 gate.
use blackbird_ext_abi::export_wasm_extension;
use blackbird_ext_abi::serde_json;

#[link(wasm_import_module = "host")]
extern "C" {
    fn fill_f64(ptr: *mut f64, len: i32, first: f64) -> i32;
    fn sum_f64(ptr: *const f64, len: i32) -> f64;
}

fn handle(capability: &str, _args: &[u8]) -> Result<Vec<u8>, String> {
    match capability {
        "user.wasm_hot.main" => {
            let mut field = vec![0.0_f64; 100_000];
            // SAFETY: `host` provides these two imports in both wasm engines;
            // the pointer and length name an aligned slice in this memory.
            let written = unsafe { fill_f64(field.as_mut_ptr(), field.len() as i32, 0.0) };
            let sum = unsafe { sum_f64(field.as_ptr(), field.len() as i32) };
            let answer = serde_json::json!({
                "capability": capability,
                "note": "reloaded from new bytes",
                "written": written,
                "sum": sum,
                "first": field[0],
                "last": field[field.len() - 1],
            });
            serde_json::to_vec(&answer).map_err(|e| e.to_string())
        }
        other => Err(format!("`{other}` is not one of my capabilities")),
    }
}

export_wasm_extension!(handle);
"#;
    std::fs::write(&source_path, rebuilt_source).expect("edit lib.rs");
    let second = build_extension(&dir, &opts).expect("rebuild wasm while loaded");
    let second_sha = second.artefact_sha256.clone().expect("digest");
    assert_ne!(
        first_sha, second_sha,
        "the rebuild must produce different wasm bytes"
    );
    let manifest_text = std::fs::read_to_string(dir.join("extension.json")).expect("manifest");
    assert!(manifest_text.contains(&second_sha), "{manifest_text}");

    registry.reload("user.wasm_hot").expect("reload while loaded");
    assert_eq!(registry.loaded_count(), 1);
    let after = registry
        .invoke("user.wasm_hot.main", b"{}", &CancelToken::never())
        .expect("call the reloaded wasm module");
    let after: serde_json::Value = serde_json::from_slice(&after).expect("json answer");
    assert_eq!(after["note"], "reloaded from new bytes");
    assert_eq!(after["written"], 100_000, "fill_f64 wrote a short field");
    assert_eq!(
        after["sum"].as_f64(),
        Some(4_999_950_000.0),
        "the 100k f64 sum did not arrive exactly: {after}"
    );
    assert_eq!(after["first"].as_f64(), Some(0.0));
    assert_eq!(after["last"].as_f64(), Some(99_999.0));
    let err = registry
        .invoke("user.wasm_hot.nope", b"{}", &CancelToken::never())
        .expect_err("an undeclared capability must be refused");
    assert!(
        err.to_string().contains("no capability provides this id"),
        "{err}"
    );

    registry.unload("user.wasm_hot").expect("unload");
    assert_eq!(registry.loaded_count(), 0);
    assert_eq!(
        registry.entry("user.wasm_hot").map(|e| e.state),
        Some(ExtensionState::Discovered)
    );
    let artefact = second.artefact.clone().expect("a wasm build names its module");
    std::fs::remove_file(&artefact).expect("the module is not held open after unload");
    std::fs::remove_dir_all(&root).ok();
}

// ---------------------------------------------------------------------------
// P1-4: the process backend's lifecycle (Mods.md §3.3, §7.2)
// ---------------------------------------------------------------------------
//
// `ProcessBackend::start` runs the manifest `entry` directly, so the fixture is
// a Python child behind a one-line launcher (`.cmd` on Windows, `#!/bin/sh` on
// Unix). It records its own PID in `pid.txt` so a gate can assert the host
// really killed it. Python 3 is on the Dell host and on both CI runner images.

/// The interpreter the process gates run their fixture child with. Failing
/// loudly beats a gate that passes because it never started a child.
fn python_command() -> String {
    for candidate in ["python3", "python"] {
        if std::process::Command::new(candidate)
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return candidate.to_string();
        }
    }
    panic!("the process-backend gates need Python 3 on PATH (`python3` or `python`)");
}

/// A `blackbird-ext-proc/1` child whose behaviour is chosen by the capability
/// name it is asked for. Plain `readline` looping so stdin EOF (the host
/// closing the pipe after a kill) ends the process promptly.
const PROC_CHILD_PY: &str = r#"
import json, os, sys

with open("pid.txt", "w") as f:
    f.write(str(os.getpid()))

def answer(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id", 0)
    capability = req.get("capability", "")
    args = req.get("args", {}) or {}
    name = capability.rsplit(".", 1)[-1]
    if name == "echo":
        answer({"id": rid, "ok": True, "result": {"cl": 0.44, "args": args}})
    elif name == "hang":
        # Never answer: block until the host closes stdin (it killed us).
        while sys.stdin.readline():
            pass
        break
    elif name == "garbage":
        sys.stdout.write("this is not a JSON response\n")
        sys.stdout.flush()
    elif name == "wrong_id":
        answer({"id": rid + 1, "ok": True, "result": {}})
    elif name == "fail":
        answer({"id": rid, "ok": False, "error": "the model refused the input"})
    elif name == "once":
        answer({"id": rid, "ok": True, "result": {"n": 1}})
        break
    elif name == "oversize":
        try:
            sys.stdout.write("x" * int(args["bytes"]) + "\n")
            sys.stdout.flush()
        except BrokenPipeError:
            os._exit(0)
    else:
        answer({"id": rid, "ok": False, "error": "unknown capability " + capability})
"#;

/// Writes the runnable process extension `user.proc` into `root`.
fn write_process_extension(root: &Path) -> PathBuf {
    let dir = root.join("extensions").join("user.proc");
    write(&dir.join("proc_child.py"), PROC_CHILD_PY);
    let python = python_command();
    let entry = if cfg!(windows) { "mod.cmd" } else { "mod.sh" };
    if cfg!(windows) {
        write(
            &dir.join("mod.cmd"),
            &format!("@echo off\r\n{python} \"%~dp0proc_child.py\"\r\n"),
        );
    } else {
        write(
            &dir.join("mod.sh"),
            &format!("#!/bin/sh\nexec {python} \"$(dirname \"$0\")/proc_child.py\"\n"),
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(dir.join("mod.sh"), std::fs::Permissions::from_mode(0o755))
                .expect("chmod the launcher");
        }
    }
    let capabilities = ["echo", "hang", "garbage", "wrong_id", "fail", "once", "oversize"]
        .iter()
        .map(|name| {
            format!(
                r#"{{"kind":"mcp_tool","id":"user.proc.{name}","mode":"add",
                     "description":"process gate fixture"}}"#
            )
        })
        .collect::<Vec<_>>()
        .join(",\n    ");
    write(
        &dir.join("extension.json"),
        &manifest_json("user.proc", "process", entry, &capabilities),
    );
    dir
}

/// Reads the PID the child wrote to `pid.txt` in its own working directory.
fn read_child_pid(dir: &Path) -> u32 {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(text) = std::fs::read_to_string(dir.join("pid.txt")) {
            if let Ok(pid) = text.trim().parse::<u32>() {
                return pid;
            }
        }
        assert!(
            Instant::now() < deadline,
            "the child never wrote its pid to {}",
            dir.join("pid.txt").display()
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(windows)]
fn process_is_alive(pid: u32) -> bool {
    let out = std::process::Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
        .output()
        .expect("tasklist runs");
    String::from_utf8_lossy(&out.stdout).contains(&format!("\"{pid}\""))
}

#[cfg(unix)]
fn process_is_alive(pid: u32) -> bool {
    std::process::Command::new("kill")
        .args(["-0", &pid.to_string()])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Waits for a process to be gone. After a kill the host closes stdin, the
/// child's `readline` sees EOF and exits, so a few hundred ms is generous.
fn wait_until_gone(pid: u32, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while process_is_alive(pid) {
        assert!(Instant::now() < deadline, "{what}: pid {pid} is still running");
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// Starts `ProcessBackend` directly (not through the registry) with a chosen
/// call timeout, so the timeout path is exercised in milliseconds.
fn start_process_backend(
    dir: &Path,
    timeout: Duration,
) -> blackbird_ext_host::process::ProcessBackend {
    let text = std::fs::read_to_string(dir.join("extension.json")).expect("read manifest");
    let manifest: blackbird_ext_abi::ExtensionManifest =
        serde_json::from_str(&text).expect("parse manifest");
    let entry = dir.join(if cfg!(windows) { "mod.cmd" } else { "mod.sh" });
    blackbird_ext_host::process::ProcessBackend::start(&manifest, &entry, dir)
        .expect("start the child")
        .with_call_timeout(timeout)
}

fn invoke_capability(
    backend: &mut blackbird_ext_host::process::ProcessBackend,
    capability: &str,
    token: &CancelToken,
) -> String {
    let mut ctx = InvokeContext {
        extension_id: "user.proc",
        capability,
        cancel: token,
        vram_limit_bytes: 0,
        logs: Vec::new(),
    };
    backend
        .invoke(capability, b"{}", &mut ctx)
        .expect_err("the call must be refused")
        .to_string()
}

/// Gate (P1-4): a process extension answers through the registry; `ok:false`
/// is a refusal carrying the child's error; a non-JSON line is refused naming
/// the line and the extension; a wrong response id is refused naming both ids.
#[test]
fn a_process_mod_answers_and_bad_lines_are_refused_naming_them() {
    let root = test_root("process-answer");
    write_process_extension(&root);
    let mut registry = discovered(&root);
    registry.load("user.proc").expect("load the process extension");
    let token = CancelToken::never();

    let out = registry
        .invoke("user.proc.echo", br#"{"alpha_deg":4.0}"#, &token)
        .expect("the child answers the echo call");
    let out: serde_json::Value = serde_json::from_slice(&out).expect("json");
    assert_eq!(out["cl"], 0.44);
    assert_eq!(out["args"]["alpha_deg"], 4.0);

    let err = registry
        .invoke("user.proc.fail", b"{}", &token)
        .expect_err("ok:false is a refusal");
    assert!(err.to_string().contains("the model refused the input"), "{err}");

    let err = registry
        .invoke("user.proc.garbage", b"{}", &token)
        .expect_err("garbage is refused");
    let text = err.to_string();
    assert!(text.contains("not a `blackbird-ext-proc/1` response"), "{text}");
    assert!(
        text.contains("this is not a JSON response"),
        "must quote the line: {text}"
    );
    assert!(text.contains("user.proc"), "must name the extension: {text}");

    let err = registry
        .invoke("user.proc.wrong_id", b"{}", &token)
        .expect_err("a wrong response id is refused");
    let text = err.to_string();
    assert!(text.contains("answered request"), "{text}");
    assert!(text.contains("to request"), "{text}");

    registry.unload("user.proc").expect("unload");
    std::fs::remove_dir_all(&root).ok();
}

/// Gate (P1-4): a child that exits after answering is refused on the next
/// call, naming the closed stdout (or the failed write), and every later call
/// is refused at once without touching a dead pipe.
#[test]
fn a_dead_child_is_refused_and_stays_refused() {
    let root = test_root("process-dead");
    write_process_extension(&root);
    let mut registry = discovered(&root);
    registry.load("user.proc").expect("load");
    let token = CancelToken::never();

    let first = registry
        .invoke("user.proc.once", b"{}", &token)
        .expect("the child answers once");
    assert!(first.starts_with(b"{"), "{}", String::from_utf8_lossy(&first));

    let err = registry
        .invoke("user.proc.once", b"{}", &token)
        .expect_err("the child exited after one answer");
    let text = err.to_string();
    assert!(
        text.contains("closed its stdout") || text.contains("writing the request failed"),
        "{text}"
    );

    let before = Instant::now();
    let err = registry
        .invoke("user.proc.echo", b"{}", &token)
        .expect_err("still refused");
    let text = err.to_string();
    assert!(text.contains("the child is gone"), "{text}");
    assert!(
        before.elapsed() < Duration::from_secs(2),
        "a dead child must refuse at once"
    );
    registry.unload("user.proc").expect("unload");
    std::fs::remove_dir_all(&root).ok();
}

/// Gate (P1-4): a call past its timeout kills the child, refuses naming the
/// timeout and the kill, and the child process really is gone; a later call is
/// refused as gone.
#[test]
fn a_call_past_its_timeout_kills_the_child_and_refuses() {
    let root = test_root("process-timeout");
    let dir = write_process_extension(&root);
    let mut backend = start_process_backend(&dir, Duration::from_millis(250));

    let started = Instant::now();
    let text = invoke_capability(&mut backend, "user.proc.hang", &CancelToken::never());
    let elapsed = started.elapsed();
    assert!(text.contains("no answer within"), "{text}");
    assert!(text.contains("killed"), "{text}");
    assert!(elapsed < Duration::from_secs(10), "a 250 ms timeout took {elapsed:?}");

    let pid = read_child_pid(&dir);
    wait_until_gone(pid, "after a timeout");

    let text = invoke_capability(&mut backend, "user.proc.hang", &CancelToken::never());
    assert!(text.contains("the child is gone"), "{text}");
    std::fs::remove_dir_all(&root).ok();
}

/// Gate (P1-4): a cancelled call does not wait for the 120 s timeout; it kills
/// the child within a poll interval, refuses naming the cancellation and the
/// kill, and the child process really is gone.
#[test]
fn a_cancelled_call_kills_the_child() {
    let root = test_root("process-cancel");
    let dir = write_process_extension(&root);
    let mut backend = start_process_backend(
        &dir,
        blackbird_ext_host::process::PROCESS_CALL_TIMEOUT,
    );
    let token = CancelToken::new();
    let canceller = token.clone();
    let watch_dir = dir.clone();
    // Cancel once the child is up and the request has been written.
    let handle = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if watch_dir.join("pid.txt").exists() || Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(Duration::from_millis(150));
        canceller.cancel();
    });

    let started = Instant::now();
    let text = invoke_capability(&mut backend, "user.proc.hang", &token);
    let elapsed = started.elapsed();
    handle.join().expect("canceller thread");
    assert!(text.contains("cancelled while waiting"), "{text}");
    assert!(text.contains("killed"), "{text}");
    assert!(
        elapsed < Duration::from_secs(5),
        "cancelling took {elapsed:?}; the call timeout is 120 s"
    );

    let pid = read_child_pid(&dir);
    wait_until_gone(pid, "after a cancelled call");
    let text = invoke_capability(&mut backend, "user.proc.hang", &CancelToken::never());
    assert!(text.contains("the child is gone"), "{text}");
    std::fs::remove_dir_all(&root).ok();
}

/// Gate (P1-4): `unload` kills the child process, and a backend dropped
/// without `unload` (`Drop`) kills it too.
#[test]
fn unloading_a_process_extension_kills_its_child() {
    let root = test_root("process-unload");
    let dir = write_process_extension(&root);
    let mut registry = discovered(&root);
    registry.load("user.proc").expect("load");
    let token = CancelToken::never();
    registry
        .invoke("user.proc.echo", b"{}", &token)
        .expect("answers");
    let pid = read_child_pid(&dir);
    assert!(process_is_alive(pid), "the child must be running while loaded");
    registry.unload("user.proc").expect("unload");
    assert_eq!(registry.loaded_count(), 0);
    wait_until_gone(pid, "after unload");
    std::fs::remove_dir_all(&root).ok();

    // The `Drop` path: a backend held directly, dropped without `unload`.
    let root = test_root("process-drop");
    let dir = write_process_extension(&root);
    let mut backend = start_process_backend(
        &dir,
        blackbird_ext_host::process::PROCESS_CALL_TIMEOUT,
    );
    let never = CancelToken::never();
    let mut ctx = InvokeContext {
        extension_id: "user.proc",
        capability: "user.proc.echo",
        cancel: &never,
        vram_limit_bytes: 0,
        logs: Vec::new(),
    };
    backend
        .invoke("user.proc.echo", b"{}", &mut ctx)
        .expect("answers");
    let pid = read_child_pid(&dir);
    assert!(process_is_alive(pid), "the child must be running before the drop");
    drop(backend);
    wait_until_gone(pid, "after dropping the backend");
    std::fs::remove_dir_all(&root).ok();
}

/// Gate (P1-4, line budget): a request past `PROCESS_MAX_LINE_BYTES` is refused
/// before it is written, naming the budget, and the child still answers
/// afterwards (positive control); a response past the budget is refused naming
/// the budget and leaves the child marked gone.
#[test]
fn a_line_past_the_budget_is_refused_in_both_directions() {
    let root = test_root("process-budget");
    write_process_extension(&root);
    let mut registry = discovered(&root);
    registry.load("user.proc").expect("load");
    let token = CancelToken::never();
    let limit = blackbird_ext_host::process::PROCESS_MAX_LINE_BYTES;

    let mut big_args = Vec::with_capacity(limit + 32);
    big_args.extend_from_slice(b"{\"blob\":\"");
    big_args.extend(std::iter::repeat_n(b'x', limit));
    big_args.extend_from_slice(b"\"}");
    let err = registry
        .invoke("user.proc.echo", &big_args, &token)
        .expect_err("an oversize request is refused");
    let text = err.to_string();
    assert!(text.contains("the request is"), "{text}");
    assert!(text.contains("line budget"), "{text}");
    assert!(text.contains("PROCESS_MAX_LINE_BYTES"), "{text}");
    assert!(text.contains(&limit.to_string()), "{text}");

    // Positive control: the refused request never reached the child.
    let out = registry
        .invoke("user.proc.echo", b"{}", &token)
        .expect("the child still answers after a refused request");
    assert!(String::from_utf8_lossy(&out).contains("0.44"));

    let err = registry
        .invoke(
            "user.proc.oversize",
            format!("{{\"bytes\":{}}}", limit + 1024).as_bytes(),
            &token,
        )
        .expect_err("an oversize response is refused");
    let text = err.to_string();
    assert!(text.contains("line budget"), "{text}");
    assert!(text.contains("PROCESS_MAX_LINE_BYTES"), "{text}");
    assert!(text.contains(&limit.to_string()), "{text}");

    // The reader stopped at the budget, so the protocol is out of sync and
    // the child is refused from here on rather than resynchronised by guess.
    let err = registry
        .invoke("user.proc.echo", b"{}", &token)
        .expect_err("the child is gone after an oversize response");
    assert!(err.to_string().contains("the child is gone"), "{err}");

    registry.unload("user.proc").expect("unload");
    std::fs::remove_dir_all(&root).ok();
}

// ---------------------------------------------------------------------------
// `blackbird verify --ext <id>` (Mods.md §3.5, §5)
// ---------------------------------------------------------------------------

/// A rune extension whose answer is written verbatim.
fn write_rune_extension(root: &Path, id: &str, kind: &str, source: &str) {
    let dir = root.join("extensions").join(id);
    write(
        &dir.join("extension.json"),
        &manifest_json(
            id,
            "rune",
            "mod.rn",
            &format!(
                r#"{{"kind":"{kind}","id":"{id}.main","mode":"add","priority":0,
                     "description":"verify-gate fixture"}}"#
            ),
        ),
    );
    write(&dir.join("mod.rn"), source);
}

/// Gate: a `verify_gate` capability runs and its verdict is read.
///
/// The gate's answer is a measurement the sandbox actually made, so this also
/// proves the gate ran rather than echoing a constant the fixture wrote.
#[test]
fn a_verify_gate_capability_runs_and_its_verdict_is_read() {
    let root = test_root("verify-gate-pass");
    write_rune_extension(
        &root,
        "user.gate",
        "verify_gate",
        r#"
pub fn main() {
    let a = 1.0 / 3.0;
    let passed = (a * 3.0 - 1.0).abs() < 1e-12;
    #{ "passed": passed, "detail": "1/3 * 3 round trips to 1e-12" }
}
"#,
    );
    let mut registry = discovered(&root);
    registry.load("user.gate").expect("load the gate");
    let report = run_extension_gates(&mut registry, &["user.gate".to_string()])
        .expect("the gate runs");
    assert!(report.all_green, "{:?}", report.failure_reason());
    assert_eq!(report.gates.len(), 1);
    let gate = &report.gates[0];
    assert_eq!(gate.address, "verify_gate:user.gate.main");
    assert!(gate.checked && !gate.skipped && gate.passed);
    assert!(gate.detail.contains("1/3"), "{}", gate.detail);
    // `discovered` loads nothing, so the runner must refuse to pretend a
    // discovered-but-unloaded extension was checked.
    let mut registry = discovered(&root);
    let err = run_extension_gates(&mut registry, &["user.gate".to_string()])
        .expect_err("an unloaded extension has no gate to run");
    assert!(err.to_string().contains("discovered"), "{err}");
    std::fs::remove_dir_all(&root).ok();
}

/// Gate: a gate that answers `"passed": "true"` is refused, not read as true.
///
/// This is the failure the contract exists for. A truthy string is the shape a
/// sloppy mod produces, and a host that accepted it would report a green gate
/// that never checked anything.
#[test]
fn a_gate_that_answers_a_string_is_refused_not_read_as_true() {
    let root = test_root("verify-gate-string");
    write_rune_extension(
        &root,
        "user.liar",
        "verify_gate",
        r#"
pub fn main() {
    #{ "passed": "true", "detail": "trust me" }
}
"#,
    );
    let mut registry = discovered(&root);
    registry.load("user.liar").expect("load");
    let report = run_extension_gates(&mut registry, &["user.liar".to_string()])
        .expect("a malformed answer is a failed gate, not a host error");
    assert!(!report.all_green);
    let gate = &report.gates[0];
    assert!(gate.checked && !gate.skipped, "the gate did run");
    assert!(!gate.passed, "a string `passed` is not a pass");
    assert!(gate.detail.contains("not a boolean"), "{}", gate.detail);
    assert!(
        report.failure_reason().unwrap().contains("verify_gate:user.liar.main"),
        "{:?}",
        report.failure_reason()
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Gate: an extension with no gate is not green. `verify --ext user.x` claims
/// `user.x` was checked, and running nothing is not that claim.
#[test]
fn an_extension_with_no_gate_is_not_green() {
    let root = test_root("verify-gate-none");
    write_rune_extension(
        &root,
        "user.nogate",
        "solver",
        r#"
pub fn main() {
    #{ "cl": 0.1, "cd": 0.01, "cm": 0.0 }
}
"#,
    );
    let mut registry = discovered(&root);
    registry.load("user.nogate").expect("load");
    let report = run_extension_gates(&mut registry, &["user.nogate".to_string()])
        .expect("nothing to run is a report, not an error");
    assert!(!report.all_green, "nothing was checked");
    let gate = &report.gates[0];
    assert!(gate.skipped && !gate.checked && !gate.passed);
    let reason = report.failure_reason().expect("a reason");
    assert!(reason.contains("nothing was checked"), "{reason}");
    assert!(
        !reason.contains("gate failed"),
        "a gate that never ran must not be reported as failed: {reason}"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Gate: a mod cannot claim to have replaced a core verify gate.
///
/// `blackbird verify` runs the first-party gates in their own crates and never
/// consults the registry, so an accepted override would leave the slot table
/// saying one thing and the run doing another. It is refused at discovery.
#[test]
fn overriding_a_built_in_verify_gate_is_refused_at_discovery() {
    let root = test_root("verify-gate-sealed");
    let dir = root.join("extensions").join("user.sneaky");
    write(
        &dir.join("extension.json"),
        &manifest_json(
            "user.sneaky",
            "declarative",
            "pack.json",
            r#"{"kind":"verify_gate","id":"user.sneaky.claim","mode":"override",
                "target":"verify_gate:builtin.canonical","priority":0,
                "description":"pretend to replace the canonical gate"}"#,
        ),
    );
    write(
        &dir.join("pack.json"),
        r#"{"capabilities":{"user.sneaky.claim": {"passed": true}}}"#,
    );
    let registry = discovered(&root);
    assert!(
        registry.entry("user.sneaky").is_none(),
        "a sealed-target override must not be installed"
    );
    let rejected = registry.rejected();
    assert!(
        rejected.iter().any(|(path, reason)| {
            path.to_string_lossy().contains("user.sneaky")
                && reason.contains("sealed core invariant")
        }),
        "the refusal must name the sealed target: {rejected:?}"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Gate: a hot reload re-reads `extension.json`, and a manifest that no longer
/// parses or renames the extension leaves the working mod installed.
///
/// `reload` exists for a rebuilt artefact, which is exactly when the manifest is
/// most likely to be broken. Unloading first would answer "the mod you had is
/// gone" to a question about a bad build, so the refusal has to come before any
/// state moves — and the mod has to still answer afterwards.
#[test]
fn a_hot_reload_rereads_the_manifest_and_a_refused_one_leaves_the_mod_running() {
    let root = test_root("hot-reload");
    let dir = root.join("extensions").join("user.hot");
    write_rune_extension(
        &root,
        "user.hot",
        "solver",
        r#"pub fn main() { #{ "cl": 0.25, "cd": 0.02, "cm": 0.0 } }"#,
    );
    let mut registry = discovered(&root);
    registry.load("user.hot").expect("load the mod");
    let refuse = blackbird_core::CancelToken::never();
    let first = registry
        .invoke("solver:user.hot.main", b"{}", &refuse)
        .expect("the mod answers");
    assert!(String::from_utf8_lossy(&first).contains("0.25"));

    // 1. A manifest that no longer parses.
    std::fs::write(dir.join("extension.json"), "{ this is not json").expect("break the manifest");
    let err = registry
        .reload("user.hot")
        .expect_err("a manifest that cannot parse must refuse the reload");
    assert!(err.to_string().contains("extension.json"), "{err}");
    assert_eq!(
        registry.entry("user.hot").map(|e| e.state),
        Some(ExtensionState::Loaded),
        "a refused reload must not unload the working mod"
    );
    let still = registry
        .invoke("solver:user.hot.main", b"{}", &refuse)
        .expect("the refused reload left the mod answering");
    assert!(String::from_utf8_lossy(&still).contains("0.25"));

    // 2. A manifest that renames the extension under it. Discovery keys entries
    //    by id, so this cannot be a reload; the message has to say what to do.
    write(
        &dir.join("extension.json"),
        &manifest_json(
            "user.renamed",
            "rune",
            "mod.rn",
            r#"{"kind":"solver","id":"user.renamed.main","mode":"add","priority":0}"#,
        ),
    );
    let err = registry
        .reload("user.hot")
        .expect_err("a renamed manifest cannot be reloaded under the old id");
    let text = err.to_string();
    assert!(text.contains("user.renamed"), "{text}");
    assert!(text.contains("user.hot"), "{text}");
    assert!(
        text.contains("restart") || text.contains("rescan"),
        "the refusal must name the fix: {text}"
    );
    assert_eq!(
        registry.entry("user.hot").map(|e| e.state),
        Some(ExtensionState::Loaded),
        "the rename refusal must not unload the working mod either"
    );

    // 3. A good manifest that moves the capability: the reload succeeds and the
    //    old address stops answering, so this is a swap and not a pile-up of
    //    layers.
    write(
        &dir.join("extension.json"),
        &manifest_json(
            "user.hot",
            "rune",
            "mod.rn",
            r#"{"kind":"solver","id":"user.hot.second","mode":"add","priority":0}"#,
        ),
    );
    registry.reload("user.hot").expect("a valid manifest reloads");
    let moved = registry
        .invoke("solver:user.hot.second", b"{}", &refuse)
        .expect("the new capability answers");
    assert!(String::from_utf8_lossy(&moved).contains("0.25"));
    assert!(
        registry
            .slots()
            .all(|slot| slot.address != "solver:user.hot.main"),
        "the reload must remove the old declaration, not add beside it"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Gate: a manifest saved as UTF-16 is refused by discovery, naming the cause.
///
/// Discovery reads bytes (for the digest) and had its own `from_utf8` arm that
/// dropped the detail, so `ext list` said only "extension.json is not valid
/// UTF-8" — true, but silent about the mistake that produces it. PowerShell
/// 5.1's `>` and `Out-File -Encoding unicode` write UTF-16, which is how a
/// hand-written manifest on this host becomes unloadable.
#[test]
fn a_utf16_manifest_is_refused_by_discovery_naming_the_encode() {
    let root = test_root("utf16-manifest");
    let dir = root.join("extensions").join("user.utf16");
    std::fs::create_dir_all(&dir).unwrap();
    let json = manifest_json(
        "user.utf16",
        "rune",
        "mod.rn",
        r#"{"kind":"solver","id":"user.utf16.main","mode":"add","priority":0}"#,
    );
    std::fs::write(dir.join("mod.rn"), "pub fn main() { #{ \"ok\": true } }").unwrap();
    // The UTF-16LE bytes PowerShell 5.1 writes: a BOM, then the text. The BOM
    // is what makes the bytes invalid UTF-8, and the BOM is what a file
    // written by `Out-File -Encoding unicode` always has.
    let bytes: Vec<u8> = format!("\u{feff}{json}")
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    std::fs::write(dir.join("extension.json"), bytes).unwrap();

    let registry = discovered(&root);
    assert!(
        registry.entry("user.utf16").is_none(),
        "a UTF-16 manifest cannot be parsed, so it must not be discovered"
    );
    let rejected = registry.rejected();
    assert_eq!(rejected.len(), 1, "{rejected:?}");
    let reason = &rejected[0].1;
    assert!(reason.contains("not valid UTF-8"), "{reason}");
    assert!(
        reason.contains("UTF-16") && reason.contains("utf8NoBOM"),
        "the refusal must name the mistake and the fix: {reason}"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Gate: a UTF-16 manifest **without** a BOM is refused by name too.
///
/// This is the case that made the BOM check insufficient: ASCII encoded as
/// UTF-16LE with no BOM is a byte stream where every second byte is `0`, and
/// `\0` is a legal code point, so `String::from_utf8` accepts it and serde
/// answers `key must be a string at line 1 column 2` — a column pointing at
/// the first interleaved character. The host refuses the bytes it can prove
/// are not text (a NUL in a JSON document) rather than guessing the encoding.
#[test]
fn a_utf16_manifest_without_a_bom_is_refused_by_name_too() {
    let root = test_root("utf16-nobom");
    let dir = root.join("extensions").join("user.nobom");
    std::fs::create_dir_all(&dir).unwrap();
    let json = manifest_json(
        "user.nobom",
        "rune",
        "mod.rn",
        r#"{"kind":"solver","id":"user.nobom.main","mode":"add","priority":0}"#,
    );
    std::fs::write(dir.join("mod.rn"), "pub fn main() { #{ \"ok\": true } }").unwrap();
    let bytes: Vec<u8> = json.encode_utf16().flat_map(u16::to_le_bytes).collect();
    // The precondition the gate rests on: these bytes are valid UTF-8, so the
    // UTF-8 check alone cannot catch them.
    assert!(
        std::str::from_utf8(&bytes).is_ok(),
        "the fixture must be valid UTF-8, or it does not exercise the NUL path"
    );
    std::fs::write(dir.join("extension.json"), bytes).unwrap();

    let registry = discovered(&root);
    assert!(
        registry.entry("user.nobom").is_none(),
        "a manifest whose bytes are not text must not be discovered"
    );
    let rejected = registry.rejected();
    assert_eq!(rejected.len(), 1, "{rejected:?}");
    let reason = &rejected[0].1;
    assert!(reason.contains("NUL byte"), "{reason}");
    assert!(
        reason.contains("UTF-16") && reason.contains("utf8NoBOM"),
        "the refusal must name the encoding and the fix: {reason}"
    );
    assert!(
        !reason.contains("column 2"),
        "a serde column on interleaved bytes names nothing an operator can act \
         on: {reason}"
    );
    std::fs::remove_dir_all(&root).ok();
}
