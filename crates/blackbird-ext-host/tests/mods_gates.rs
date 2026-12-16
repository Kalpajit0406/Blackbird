//! The `Mods.md` Â§5 gates that need a real directory on disk.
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
//! The remaining Â§5 gates live beside the code they constrain: the WASM fuel
//! and Rune timeout gates are in `wasm.rs` / `rune.rs`, the non-finite answer
//! gate in `blackbird-solvers::extension`, and the SHA-256 baseline is also
//! pinned by `blackbird-core`'s scene-hash tests.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use blackbird_core::{CancelToken, CaseScene};
use blackbird_ext_host::{
    build_extension, run_extension_gates, run_scene_with_extensions, scaffold_extension,
    BackendKind, BootProfile, BuildOptions, CapabilityKind, CapabilityMode, ExtHostError,
    ExtensionBackend, ExtensionRegistry, ExtensionState, InvokeContext, ScaffoldRequest,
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

/// Gate 1 (`Mods.md` Â§5, hash & baseline preservation): with nothing loaded,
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

/// Gate 2 (`Mods.md` Â§5, policy & isolation): an `override` answers, and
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

/// Gate 4 (`Mods.md` Â§5, lean core build): the microkernel has **no**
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

/// Gate 3 (`Mods.md` Â§5, native `.dll` end-to-end): a loaded `.dll` survives a
/// rebuild of its own artefact, `reload` maps the new bytes, and `unload`
/// releases the library so nothing is locked.
///
/// Opt-in because it runs cargo to produce a real `cdylib` (about 15 s on the
/// Dell host) and needs a cargo that can link a `cdylib`. It is **not**
/// `#[ignore]`d: an ordinary `cargo test` prints the skip line and continues,
/// and CI's dedicated leg sets `BLACKBIRD_RUN_CARGO_MOD_GATES=1` to actually
/// build and run it. Locally:
/// `BLACKBIRD_RUN_CARGO_MOD_GATES=1 BLACKBIRD_CARGO_WRAPPER=F:\bb-tools\cargo-ext.cmd cargo test -p blackbird-ext-host --test mods_gates a_loaded_native_dll`.
#[test]
fn a_loaded_native_dll_rebuilds_reloads_and_unloads_without_a_file_lock() {
    if std::env::var_os("BLACKBIRD_RUN_CARGO_MOD_GATES").is_none() {
        eprintln!(
            "skipped a_loaded_native_dll_rebuilds_reloads_and_unloads_without_a_file_lock: \
             set BLACKBIRD_RUN_CARGO_MOD_GATES=1 to build the cdylib with cargo and run it \
             (CI does; the gate shells out to cargo)"
        );
        return;
    }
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
    let shadow = registry.inspect("user.hot").expect("inspect hot").shadow_files;
    assert_eq!(shadow.len(), 1, "a loaded native mod names its shadow copy: {shadow:?}");
    assert!(Path::new(&shadow[0]).is_file(), "the shadow copy exists while loaded: {shadow:?}");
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
    assert!(
        registry
            .inspect("user.hot")
            .expect("inspect after unload")
            .shadow_files
            .is_empty(),
        "unload must clear the recorded shadow copy"
    );
    assert!(
        !Path::new(&shadow[0]).exists(),
        "unload must remove the shadow copy file: {:?}",
        shadow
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

/// P1-2 (`Mods.md` Â§7.2): a **user-built** `.wasm` mod, produced by the host's
/// own scaffold and builder, loads, answers, survives a rebuild with reload,
/// carries a 100,000-element `f64` field through the host's bulk imports, and
/// unloads.
///
/// Opt-in because it runs cargo for `--target wasm32-wasip1` (needs
/// `rustup target add wasm32-wasip1`). It is **not** `#[ignore]`d: an
/// ordinary `cargo test` prints the skip line and continues, and CI's
/// dedicated leg (which installs the `wasm32-wasip1` target) sets
/// `BLACKBIRD_RUN_CARGO_MOD_GATES=1` to actually build and run it. Locally:
/// `BLACKBIRD_RUN_CARGO_MOD_GATES=1 BLACKBIRD_CARGO_WRAPPER=F:\bb-tools\cargo-ext.cmd cargo test -p blackbird-ext-host --test mods_gates a_user_built_wasm`.
#[test]
fn a_user_built_wasm_mod_loads_answers_reloads_and_unloads() {
    if std::env::var_os("BLACKBIRD_RUN_CARGO_MOD_GATES").is_none() {
        eprintln!(
            "skipped a_user_built_wasm_mod_loads_answers_reloads_and_unloads: set \
             BLACKBIRD_RUN_CARGO_MOD_GATES=1 to build the wasm32-wasip1 module with cargo and \
             run it (CI does; the gate shells out to cargo)"
        );
        return;
    }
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
    let rebuilt_source = r#"//! user.wasm_hot â€” rebuilt by the P1-2 gate.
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
// P1-4: the process backend's lifecycle (Mods.md Â§3.3, Â§7.2)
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
// `blackbird verify --ext <id>` (Mods.md Â§3.5, Â§5)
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
/// state moves â€” and the mod has to still answer afterwards.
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
/// UTF-8" â€” true, but silent about the mistake that produces it. PowerShell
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
/// answers `key must be a string at line 1 column 2` â€” a column pointing at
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

/// A Rune module that speaks the `live_stepper` protocol (Mods.md Â§3.4):
/// state is carried in the request and returned in the answer, `describe`
/// reports `dt_s` and the initial state, `step` advances `x` by
/// `dt_s * (2 + aoa)`, and `apply_parameter_update` stores a new `aoa` and
/// reports the boundary-condition event. The arithmetic is the mod's own and
/// deterministic, so two runs can be compared step for step.
const RUNE_LIVE_STEPPER: &str = r##"
pub fn main() {
    let req = json::parse(BB_EXT_ARGS);
    let op = req.get("op").unwrap();
    if op == "describe" {
        #{
            "name": "rune_line",
            "fidelity_label": "Rune test line stepper (reported numbers are the mod's own)",
            "dt_s": 0.01,
            "state": #{ "x": 0.0, "aoa": 0.0 }
        }
    } else if op == "step" {
        let state = req.get("state").unwrap();
        let x = state.get("x").unwrap();
        let aoa = state.get("aoa").unwrap();
        let dt = req.get("dt_s").unwrap();
        let nx = x + dt * (2.0 + aoa);
        #{
            "state": #{ "x": nx, "aoa": aoa },
            "monitors": #{
                "residual_or_error": dt,
                "primary_metric": nx,
                "secondary_metric": aoa,
                "mass_or_energy": 1.0,
                "aux_metric": #{ "name": "nx_aux", "value": nx }
            },
            "field": #{ "ScalarTrace": #{ "label": "rune_line", "primary": nx, "secondary": aoa } }
        }
    } else {
        let state = req.get("state").unwrap();
        let x = state.get("x").unwrap();
        let old_aoa = state.get("aoa").unwrap();
        let update = req.get("update").unwrap();
        let new_aoa = match update.get("AoA") {
            Some(v) => v,
            None => old_aoa
        };
        #{
            "state": #{ "x": x, "aoa": new_aoa },
            "events": [#{
                "sim_time_s": req.get("sim_time_s").unwrap(),
                "parameter": "aoa",
                "old_value": old_aoa,
                "new_value": new_aoa
            }]
        }
    }
}
"##;

/// A Rune module with a valid `describe` but a `step` answer carrying `null`
/// in the numeric `monitors.primary_metric` slot â€” what a NaN or an infinity
/// becomes when a mod writes its answer through a float-to-JSON step.
const RUNE_LIVE_STEPPER_NULL_METRIC: &str = r##"
pub fn main() {
    let req = json::parse(BB_EXT_ARGS);
    let op = req.get("op").unwrap();
    if op == "describe" {
        #{
            "name": "bad_live",
            "dt_s": 0.01,
            "state": #{ "x": 0.0 }
        }
    } else {
        json::parse("{\"state\":{\"x\":0.0},\"monitors\":{\"residual_or_error\":0.0,\"primary_metric\":null,\"secondary_metric\":0.0,\"mass_or_energy\":1.0},\"field\":{\"ScalarTrace\":{\"label\":\"bad\",\"primary\":0.0,\"secondary\":0.0}}}")
    }
}
"##;

fn wait_for_monitor(handle: &blackbird_live::LiveHandle, want_step: usize) -> blackbird_live::MonitorSample {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        for m in handle.poll_monitors() {
            if m.step_index == want_step {
                return m;
            }
        }
        if let Some(err) = handle.last_error() {
            panic!("live stepper failed before step {want_step}: {err}");
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for the mod stepper's monitor at step {want_step}"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn wait_for_frame(handle: &blackbird_live::LiveHandle, want_step: usize) -> blackbird_live::LiveFrame {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(f) = handle.poll_latest_frame() {
            if f.step_index >= want_step {
                return f;
            }
        }
        if let Some(err) = handle.last_error() {
            panic!("live stepper failed before frame {want_step}: {err}");
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for the mod stepper's frame at step {want_step}"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Gate P2-1 (`Mods.md` Â§7.3): a mod `live_stepper` capability is selected,
/// steps under `LiveHandle` with the fixed-step accumulator using the `dt_s`
/// its `describe` reports, receives `apply_parameter_update`, and produces
/// exactly the trajectory an equivalent direct call sequence produces.
///
/// This drives the shipped path: `discover` -> `load` -> `SharedLiveHost` ->
/// `DynamicLiveStepper` -> `LiveHandle` -> the Rune capability, with the
/// protocol request bytes JSON-encoded by `blackbird-live`.
#[test]
fn a_mod_live_stepper_steps_deterministically_under_the_live_handle() {
    use std::sync::{Arc, Mutex};

    use blackbird_ext_host::live_host::{loaded_live_steppers, SharedLiveHost};
    use blackbird_live::dynamic::DynamicLiveStepper;
    use blackbird_live::{
        FixedDtAccumulator, LiveCommand, LiveFieldSnapshot, LiveHandle, LiveStepper,
        ParameterUpdate,
    };

    let root = test_root("live-stepper");
    write_rune_extension(&root, "user.live.line", "live_stepper", RUNE_LIVE_STEPPER);
    let mut registry = discovered(&root);
    registry.load("user.live.line").expect("load the live_stepper mod");
    let choices = loaded_live_steppers(&registry);
    assert_eq!(choices.len(), 1, "{choices:?}");
    let address = choices[0].address.clone();
    assert_eq!(address, "live_stepper:user.live.line.main");

    let shared = Arc::new(Mutex::new(registry));
    let host = SharedLiveHost::new(Arc::clone(&shared));

    // Direct run: the bridge itself, stepped four times with an update after
    // the third step.
    let mut direct = host
        .stepper(&address)
        .expect("the mod's describe answer builds a dynamic stepper");
    assert_eq!(direct.name(), "rune_line");
    assert_eq!(direct.dt_s(), 0.01);
    assert!(direct
        .fidelity_label()
        .contains("reported numbers are the mod's own"));
    let mut direct_trace = Vec::new();
    for _ in 1..=3 {
        let out = direct.step().expect("direct step through the Rune mod");
        direct_trace.push(out.monitors.primary_metric);
    }
    let events = direct
        .apply_parameter_update(&ParameterUpdate::AoA(2.0))
        .expect("the mod accepts AoA");
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].parameter, "aoa");
    assert_eq!(events[0].old_value, 0.0);
    assert_eq!(events[0].new_value, 2.0);
    let out4 = direct.step().expect("direct step after the update");
    direct_trace.push(out4.monitors.primary_metric);
    assert_eq!(direct.state()["aoa"].as_f64(), Some(2.0));

    // The mod's own dt_s is what paces the accumulator (0.025 s frame = two
    // 10 ms steps plus a 5 ms remainder, alpha 0.5).
    let mut acc = FixedDtAccumulator::try_new(direct.dt_s()).expect("finite positive dt_s");
    let (scheduled, alpha) = acc.advance(0.025, 1.0);
    assert_eq!(scheduled, 2);
    assert!((alpha - 0.5).abs() < 1e-12, "alpha = {alpha}");

    // Live path: a fresh stepper on the worker thread, paced by `StepOnce`
    // (the same code path a running worker uses with the accumulator).
    let live_stepper: DynamicLiveStepper<SharedLiveHost> = host
        .stepper(&address)
        .expect("a fresh dynamic stepper for the live handle");
    assert_eq!(live_stepper.dt_s(), direct.dt_s());
    let handle = LiveHandle::spawn(live_stepper, false);
    let mut live_trace = Vec::new();
    for i in 1..=3_usize {
        handle
            .send(LiveCommand::StepOnce)
            .expect("the live worker is alive");
        let m = wait_for_monitor(&handle, i);
        // The frame channel is depth 2 (the UI drains it each repaint); drain
        // each step's frame so the next one is not dropped as stale.
        let _frame = wait_for_frame(&handle, i);
        let expected_t = i as f64 * 0.01;
        assert!(
            (m.sim_time_s - expected_t).abs() <= 1e-12,
            "step {i} sim_time {}",
            m.sim_time_s
        );
        live_trace.push(m.primary_metric);
    }
    handle
        .send(LiveCommand::UpdateParam(ParameterUpdate::AoA(2.0)))
        .expect("send the parameter update");
    handle
        .send(LiveCommand::StepOnce)
        .expect("step after the update");
    let m4 = wait_for_monitor(&handle, 4);
    live_trace.push(m4.primary_metric);
    let frame4 = wait_for_frame(&handle, 4);
    assert!(
        frame4
            .bc_log
            .iter()
            .any(|e| e.parameter == "aoa" && e.new_value == 2.0),
        "the worker must log the boundary-condition update the mod reported: {:?}",
        frame4.bc_log
    );
    assert!(
        frame4.fidelity_label.contains("reported numbers are the mod's own"),
        "frame label: {}",
        frame4.fidelity_label
    );
    assert_eq!(
        frame4.field,
        LiveFieldSnapshot::ScalarTrace {
            label: "rune_line".to_string(),
            primary: live_trace[3],
            secondary: 2.0,
        }
    );
    assert!(handle.last_error().is_none(), "{:?}", handle.last_error());
    drop(handle);

    // Trajectory equality: direct call sequence vs LiveHandle run, step for
    // step; and the values are the mod's arithmetic (0.02, 0.04, 0.06, then
    // 0.06 + 0.01 * (2 + 2) = 0.10).
    assert_eq!(live_trace, direct_trace, "live and direct trajectories must agree");
    let expected = [0.02, 0.04, 0.06, 0.10];
    for (i, (got, want)) in live_trace.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1e-12,
            "step {}: got {got}, want {want}",
            i + 1
        );
    }
    std::fs::remove_dir_all(&root).ok();
}

/// Gate P2-1 (refusal): a mod that answers `null` (the JSON image of a
/// non-finite number) in a numeric slot is refused by capability address and
/// JSON path, the worker stops with that message, and no frame is emitted.
#[test]
fn a_mod_live_stepper_with_a_null_metric_is_refused_through_the_live_handle() {
    use std::sync::{Arc, Mutex};

    use blackbird_ext_host::live_host::{loaded_live_steppers, SharedLiveHost};
    use blackbird_live::{LiveCommand, LiveHandle, LiveStepper};

    let root = test_root("live-stepper-null");
    write_rune_extension(
        &root,
        "user.live.bad",
        "live_stepper",
        RUNE_LIVE_STEPPER_NULL_METRIC,
    );
    let mut registry = discovered(&root);
    registry.load("user.live.bad").expect("load the bad fixture");
    let address = loaded_live_steppers(&registry)[0].address.clone();
    assert_eq!(address, "live_stepper:user.live.bad.main");

    let host = SharedLiveHost::new(Arc::new(Mutex::new(registry)));
    let mut stepper = host
        .stepper(&address)
        .expect("the fixture's describe is valid, so the refusal is at step");
    assert_eq!(stepper.dt_s(), 0.01);
    let err = stepper
        .step()
        .expect_err("null in a numeric slot must be refused");
    let direct = err.to_string();
    assert!(direct.contains(&address), "{direct}");
    assert!(direct.contains("monitors.primary_metric"), "{direct}");
    assert!(direct.contains("non-finite"), "{direct}");

    let stepper = host.stepper(&address).expect("fresh stepper for the worker");
    let handle = LiveHandle::spawn(stepper, false);
    handle
        .send(LiveCommand::StepOnce)
        .expect("step the bad mod once");
    let deadline = Instant::now() + Duration::from_secs(20);
    let reported = loop {
        if let Some(e) = handle.last_error() {
            break e;
        }
        assert!(
            Instant::now() < deadline,
            "the live worker never reported the refused step"
        );
        std::thread::sleep(Duration::from_millis(2));
    };
    assert!(
        reported.contains("live_stepper `live_stepper:user.live.bad.main`"),
        "{reported}"
    );
    assert!(
        reported.contains("`monitors.primary_metric`"),
        "the refusal must name the JSON path: {reported}"
    );
    assert!(reported.contains("non-finite"), "{reported}");
    assert!(
        handle.poll_latest_frame().is_none(),
        "a refused step must not emit a frame"
    );
    drop(handle);
    std::fs::remove_dir_all(&root).ok();
}

/// Gate P2-1 (unload restores the builtin): a mod overriding
/// `live_stepper:builtin.poiseuille` answers that builtin slot while loaded,
/// and `unload` removes the edit so the first-party stepper is what the
/// builtin mode runs again.
#[test]
fn unloading_a_mod_live_stepper_override_restores_the_builtin_slot() {
    use std::sync::{Arc, Mutex};

    use blackbird_ext_host::live_host::{
        edited_live_stepper, loaded_live_steppers, SharedLiveHost,
    };
    use blackbird_live::LiveStepper;

    let root = test_root("live-stepper-override");
    let dir = root.join("extensions").join("user.live.override");
    write(
        &dir.join("extension.json"),
        &manifest_json(
            "user.live.override",
            "rune",
            "mod.rn",
            r#"{"kind":"live_stepper","id":"user.live.override.main","mode":"override",
                 "target":"live_stepper:builtin.poiseuille","priority":0,
                 "description":"verify-gate fixture"}"#,
        ),
    );
    write(&dir.join("mod.rn"), RUNE_LIVE_STEPPER);

    let mut registry = discovered(&root);
    assert_eq!(
        edited_live_stepper(&registry, "builtin.poiseuille"),
        None,
        "with nothing loaded the builtin poiseuille mode runs the first-party stepper"
    );
    registry.load("user.live.override").expect("load the override");
    assert_eq!(
        edited_live_stepper(&registry, "builtin.poiseuille").as_deref(),
        Some("live_stepper:builtin.poiseuille"),
        "a loaded override is what the builtin poiseuille slot answers"
    );
    let choices = loaded_live_steppers(&registry);
    assert_eq!(choices.len(), 1, "{choices:?}");
    assert_eq!(choices[0].address, "live_stepper:builtin.poiseuille");

    let shared = Arc::new(Mutex::new(registry));
    let host = SharedLiveHost::new(Arc::clone(&shared));
    let stepper = host
        .stepper("live_stepper:builtin.poiseuille")
        .expect("the override answers the builtin slot's protocol");
    assert_eq!(stepper.name(), "rune_line");

    // Unloading removes the layer: the builtin slot is no longer edited, no
    // mod choice is listed, and the registry refuses to dispatch the slot
    // (the first-party stepper lives in `blackbird-live`).
    {
        let mut reg = shared.lock().expect("registry lock");
        reg.unload("user.live.override").expect("unload the override");
        assert_eq!(
            edited_live_stepper(&reg, "builtin.poiseuille"),
            None,
            "unload restores the first-party stepper as the builtin mode's answer"
        );
        assert!(loaded_live_steppers(&reg).is_empty());
    }
    let err = host
        .stepper("live_stepper:builtin.poiseuille")
        .err()
        .expect("after unload the builtin slot has no mod layer to call through the registry");
    let text = err.to_string();
    assert!(text.contains("live_stepper:builtin.poiseuille"), "{text}");
    assert!(text.contains("no loaded extension"), "{text}");
    std::fs::remove_dir_all(&root).ok();
}

// ---------------------------------------------------------------------------
// P2-2: `gpu_kernel` dispatch under `VramBudget`
// ---------------------------------------------------------------------------

/// WGSL for the P2-2 gate: `dst[i] = src[i] * params.x + params.y`, with the
/// standard group-0 bindings (0 read input, 1 read-write output, 2 uniform).
const GATE_KERNEL_WGSL: &str = r#"@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: vec4<f32>;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&src)) {
        dst[i] = src[i] * params.x + params.y;
    }
}
"#;

/// A declarative extension whose single capability is a `gpu_kernel`, with
/// an optional `vram_budget_mb` override on the manifest.
fn write_kernel_pack(root: &Path, id: &str, vram_budget_mb: Option<u64>) {
    let decl_id = format!("{id}.k");
    let mut manifest = json!({
        "schema_version": "0.1.0",
        "abi_version": 1,
        "id": id,
        "name": id,
        "version": "0.1.0",
        "description": "Mods.md section 5 gpu_kernel gate fixture",
        "backend": "declarative",
        "entry": "pack.json",
        "capabilities": [{
            "kind": "gpu_kernel",
            "id": decl_id,
            "mode": "add",
            "priority": 0,
            "description": "known linear kernel for the dispatch gate"
        }],
        "license": "MIT OR Apache-2.0"
    });
    if let Some(mb) = vram_budget_mb {
        manifest["vram_budget_mb"] = json!(mb);
    }
    let mut kernels = serde_json::Map::new();
    kernels.insert(
        decl_id,
        json!({
            "entry_point": "main",
            "workgroup": [2, 1, 1],
            "wgsl": GATE_KERNEL_WGSL
        }),
    );
    let pack = json!({ "kernels": kernels });
    let dir = root.join("extensions").join(id);
    write(
        &dir.join("extension.json"),
        &serde_json::to_string_pretty(&manifest).unwrap(),
    );
    write(
        &dir.join("pack.json"),
        &serde_json::to_string_pretty(&pack).unwrap(),
    );
}

/// Gate P2-2: a declarative mod's WGSL kernel dispatches through `wgpu` and
/// the buffer comes back changed exactly as predicted.
///
/// The record answer (`{}` args) is unchanged and still carries the resolved
/// source; the `{"dispatch": ...}` request runs the kernel under the
/// extension's allowance and the governor, and malformed dispatch fields are
/// refused by path before the GPU crate is called.
#[test]
fn a_declarative_mod_kernel_is_dispatched_through_wgpu_as_predicted() {
    let root = test_root("gpu-kernel-dispatch");
    write_kernel_pack(&root, "user.gate.kernel", None);
    let mut registry = discovered(&root);
    registry.load("user.gate.kernel").expect("load the kernel pack");
    let never = CancelToken::never();
    let address = "gpu_kernel:user.gate.kernel.k";

    // The record answer is unchanged: it still carries the resolved source.
    let record: serde_json::Value = serde_json::from_slice(
        &registry
            .invoke(address, b"{}", &never)
            .expect("the record answers"),
    )
    .unwrap();
    assert_eq!(record["entry_point"], "main");
    assert!(record["wgsl"].as_str().unwrap().contains("arrayLength"));

    let args = json!({
        "dispatch": {
            "input": [1.0, 2.0, 3.0, 4.0, 5.0],
            "params": [2.0, 1.0],
            "workgroups": [2, 1, 1]
        }
    });
    let answer = match registry.invoke(address, &serde_json::to_vec(&args).unwrap(), &never) {
        Ok(bytes) => serde_json::from_slice::<serde_json::Value>(&bytes).unwrap(),
        Err(e) if e.to_string().contains("no suitable GPU adapter") => {
            eprintln!("skipped: no wgpu adapter on this host ({e})");
            return;
        }
        Err(e) => panic!("kernel dispatch failed: {e}"),
    };
    assert_eq!(answer["dispatched"], true);
    assert_eq!(answer["capability"], "user.gate.kernel.k");
    assert_eq!(answer["entry_point"], "main");
    assert_eq!(answer["workgroups"], json!([2, 1, 1]));
    assert_eq!(answer["output"], json!([3.0, 5.0, 7.0, 9.0, 11.0]));
    assert_eq!(answer["bytes_allocated"], json!(12 * 5 + 16));
    assert!(!answer["adapter"].as_str().unwrap().is_empty());

    // Refusals are by path, before the GPU crate is called.
    let bad = json!({"dispatch": {"input": [1.0, null]}});
    let err = registry
        .invoke(address, &serde_json::to_vec(&bad).unwrap(), &never)
        .unwrap_err()
        .to_string();
    assert!(err.contains("dispatch.input[1]"), "{err}");
    assert!(err.contains("null"), "{err}");

    let bad = json!({"dispatch": {"input": [1.0], "bogus": 1}});
    let err = registry
        .invoke(address, &serde_json::to_vec(&bad).unwrap(), &never)
        .unwrap_err()
        .to_string();
    assert!(err.contains("dispatch.bogus"), "{err}");

    let bad = json!({"dispatch": []});
    let err = registry
        .invoke(address, &serde_json::to_vec(&bad).unwrap(), &never)
        .unwrap_err()
        .to_string();
    assert!(err.contains("dispatch must be an object"), "{err}");
    std::fs::remove_dir_all(&root).ok();
}

/// Gate P2-2 (budget): a dispatch past the extension's own VRAM allowance
/// refuses by name with the shortfall before any adapter or buffer exists.
///
/// Needs no GPU: the refusal is arithmetic in `blackbird-gpu::kernel` ahead of
/// the adapter lookup. The pack's manifest asks for 1 MiB; 100,000 input
/// floats need `12 * 100_000 + 16 = 1,200,016` bytes.
#[test]
fn an_over_budget_mod_kernel_is_refused_by_name_before_allocation() {
    let root = test_root("gpu-kernel-budget");
    write_kernel_pack(&root, "user.gate.kernel_big", Some(1));
    let mut registry = discovered(&root);
    registry
        .load("user.gate.kernel_big")
        .expect("load the kernel pack");
    let input = vec![0.0_f64; 100_000];
    let args = json!({"dispatch": {"input": input}});
    let err = registry
        .invoke(
            "gpu_kernel:user.gate.kernel_big.k",
            &serde_json::to_vec(&args).unwrap(),
            &CancelToken::never(),
        )
        .unwrap_err()
        .to_string();
    assert!(err.contains("gpu_kernel:user.gate.kernel_big.k"), "{err}");
    assert!(err.contains("per-extension limit"), "{err}");
    assert!(err.contains("shortfall"), "{err}");
    assert!(err.contains("nothing was allocated"), "{err}");
    // 1,200,016 bytes requested less 1,048,576 limit = 151,440 bytes = 0.14 MB.
    assert!(err.contains("1.14 MB"), "{err}");
    assert!(err.contains("1.00 MB"), "{err}");
    assert!(err.contains("0.14 MB"), "{err}");
    std::fs::remove_dir_all(&root).ok();
}

// ---------------------------------------------------------------------------
// P3: manifest and pack fuzz list
// ---------------------------------------------------------------------------

fn fuzz_manifest(id: &str, capability: serde_json::Value) -> serde_json::Value {
    json!({
        "schema_version": "0.1.0",
        "abi_version": 1,
        "id": id,
        "name": "fuzz fixture",
        "version": "0.1.0",
        "backend": "declarative",
        "entry": "pack.json",
        "capabilities": [capability]
    })
}

fn write_fuzz_ext(root: &Path, dir_name: &str, manifest: &serde_json::Value, pack: Option<&str>) {
    let dir = root.join("extensions").join(dir_name);
    write(
        &dir.join("extension.json"),
        &serde_json::to_string_pretty(manifest).unwrap(),
    );
    if let Some(pack) = pack {
        write(&dir.join("pack.json"), pack);
    }
}

/// One refusal at discovery: the entry never appears and `rejected()` names
/// the path and the reason.
fn assert_discovery_refused(root: &Path, id: &str, needles: &[&str]) {
    let registry = discovered(root);
    assert!(
        registry.entry(id).is_none(),
        "a refused manifest must not produce an entry for `{id}`"
    );
    let rejected = registry.rejected();
    assert_eq!(
        rejected.len(),
        1,
        "expected one refused manifest for `{id}`, got {rejected:?}"
    );
    let text = &rejected[0].1;
    for needle in needles {
        assert!(
            text.contains(needle),
            "refusal for `{id}` must mention `{needle}`: {text}"
        );
    }
    std::fs::remove_dir_all(root).ok();
}

/// P3 fuzz list: ids with spaces, slashes, non-ASCII, empty segments and
/// punctuation are refused; a valid namespaced id is the positive control.
#[test]
fn fuzzed_extension_and_capability_ids_are_refused_by_name() {
    let bad_ids: &[(&str, &str)] = &[
        ("user.bad id", "whitespace"),
        ("user/bad.id", "path separator"),
        ("user\\bad.id", "path separator"),
        ("user.b\u{00e4}d", "non-ASCII"),
        ("user..bad", "empty namespace segment"),
        ("user.bad$", "not allowed in an id"),
    ];
    for (i, (bad, needle)) in bad_ids.iter().enumerate() {
        // Manifest id.
        let root = test_root(&format!("fuzz-manifest-id-{i}"));
        let manifest = fuzz_manifest(bad, json!({"kind":"solver","id":"user.fuzz.cap","mode":"add"}));
        let dir_name = format!("bad-manifest-id-{i}");
        write_fuzz_ext(
            &root,
            &dir_name,
            &manifest,
            Some(r#"{"capabilities":{"user.fuzz.cap":{}}}"#),
        );
        assert_discovery_refused(&root, bad, &[*needle]);
    }
    for (i, (bad, needle)) in bad_ids.iter().enumerate() {
        // Capability id in an otherwise valid manifest.
        let root = test_root(&format!("fuzz-cap-id-{i}"));
        let manifest = fuzz_manifest("user.fuzz", json!({"kind":"solver","id":*bad,"mode":"add"}));
        let dir_name = format!("bad-cap-id-{i}");
        write_fuzz_ext(
            &root,
            &dir_name,
            &manifest,
            Some(r#"{"capabilities":{"user.fuzz.cap":{}}}"#),
        );
        assert_discovery_refused(&root, "user.fuzz", &[*needle]);
    }

    // Positive control: the same shape with ASCII ids and dots loads.
    let root = test_root("fuzz-id-control");
    let manifest = fuzz_manifest(
        "user.fuzz.ok",
        json!({"kind":"solver","id":"user.fuzz.ok.cap","mode":"add"}),
    );
    write_fuzz_ext(
        &root,
        "user.fuzz.ok",
        &manifest,
        Some(r#"{"capabilities":{"user.fuzz.ok.cap":{}}}"#),
    );
    let mut registry = discovered(&root);
    registry.load("user.fuzz.ok").expect("valid id loads");
    std::fs::remove_dir_all(&root).ok();
}

/// P3 fuzz list: duplicate capability ids are refused, within one manifest
/// and across two mods adding the same address.
#[test]
fn duplicate_capability_ids_are_refused_naming_the_address_and_owner() {
    let root = test_root("fuzz-duplicate-same");
    let manifest = json!({
        "schema_version": "0.1.0",
        "id": "user.fuzz.dup",
        "name": "dup",
        "version": "0.1.0",
        "backend": "declarative",
        "entry": "pack.json",
        "capabilities": [
            {"kind":"solver","id":"user.fuzz.dup.main","mode":"add"},
            {"kind":"solver","id":"user.fuzz.dup.main","mode":"add"}
        ]
    });
    write_fuzz_ext(
        &root,
        "user.fuzz.dup",
        &manifest,
        Some(r#"{"capabilities":{"user.fuzz.dup.main":{}}}"#),
    );
    let mut registry = discovered(&root);
    let err = registry
        .load("user.fuzz.dup")
        .expect_err("duplicate capability ids inside one manifest must be refused")
        .to_string();
    assert!(err.contains("solver:user.fuzz.dup.main"), "{err}");
    assert!(err.contains("already provided"), "{err}");
    assert_eq!(registry.loaded_count(), 0, "nothing was installed");
    std::fs::remove_dir_all(&root).ok();

    let root = test_root("fuzz-duplicate-cross");
    for id in ["user.fuzz.one", "user.fuzz.two"] {
        let manifest = fuzz_manifest(
            id,
            json!({"kind":"solver","id":"user.fuzz.shared.cap","mode":"add"}),
        );
        write_fuzz_ext(
            &root,
            id,
            &manifest,
            Some(r#"{"capabilities":{"user.fuzz.shared.cap":{}}}"#),
        );
    }
    let mut registry = discovered(&root);
    registry.load("user.fuzz.one").expect("first add loads");
    let err = registry
        .load("user.fuzz.two")
        .expect_err("a second add of one address must be refused")
        .to_string();
    assert!(err.contains("solver:user.fuzz.shared.cap"), "{err}");
    assert!(err.contains("user.fuzz.one"), "{err}");
    assert!(err.contains("user.fuzz.two"), "{err}");
    assert_eq!(registry.loaded_count(), 1, "the first one stays loaded");
    std::fs::remove_dir_all(&root).ok();
}

/// P3 fuzz list: `entry`, `files[].path` and a declarative kernel's `file`
/// all refuse absolute, drive-qualified, empty-segment and `..` paths.
#[test]
fn manifest_and_kernel_paths_refuse_traversal_and_absolute_forms() {
    let bad_paths: &[(&str, &str)] = &[
        ("../escape.json", "escapes the extension directory"),
        ("..\\escape.json", "escapes the extension directory"),
        ("/abs.json", "absolute path"),
        ("C:/abs.json", "drive-qualified"),
        ("C:\\abs.json", "drive-qualified"),
        ("sub//pack.json", "empty path segment"),
    ];
    for (i, (bad, needle)) in bad_paths.iter().enumerate() {
        // Manifest `entry`.
        let root = test_root(&format!("fuzz-entry-{i}"));
        let mut manifest = fuzz_manifest(
            "user.fuzz.path",
            json!({"kind":"solver","id":"user.fuzz.path.cap","mode":"add"}),
        );
        manifest["entry"] = json!(*bad);
        write_fuzz_ext(
            &root,
            "user.fuzz.path",
            &manifest,
            Some(r#"{"capabilities":{"user.fuzz.path.cap":{}}}"#),
        );
        assert_discovery_refused(&root, "user.fuzz.path", &["entry", *needle]);
    }
    for (i, (bad, needle)) in bad_paths.iter().enumerate() {
        // `files[].path` pin.
        let root = test_root(&format!("fuzz-pin-{i}"));
        let mut manifest = fuzz_manifest(
            "user.fuzz.pin",
            json!({"kind":"solver","id":"user.fuzz.pin.cap","mode":"add"}),
        );
        manifest["files"] = json!([{
            "path": *bad,
            "sha256": "0".repeat(64),
            "size": 0
        }]);
        write_fuzz_ext(
            &root,
            "user.fuzz.pin",
            &manifest,
            Some(r#"{"capabilities":{"user.fuzz.pin.cap":{}}}"#),
        );
        assert_discovery_refused(&root, "user.fuzz.pin", &["files[0].path", *needle]);
    }
    for (i, (bad, needle)) in bad_paths.iter().enumerate() {
        // Declarative kernel `file`.
        let root = test_root(&format!("fuzz-kernel-file-{i}"));
        let manifest = json!({
            "schema_version": "0.1.0",
            "id": "user.fuzz.kern",
            "name": "kern",
            "version": "0.1.0",
            "backend": "declarative",
            "entry": "pack.json",
            "capabilities": [{"kind":"gpu_kernel","id":"user.fuzz.kern.k","mode":"add"}]
        });
        let pack = json!({"kernels":{"user.fuzz.kern.k":{"file": *bad}}});
        write_fuzz_ext(
            &root,
            "user.fuzz.kern",
            &manifest,
            Some(&serde_json::to_string(&pack).unwrap()),
        );
        let mut registry = discovered(&root);
        let err = registry
            .load("user.fuzz.kern")
            .expect_err("a kernel file outside the extension directory must be refused")
            .to_string();
        assert!(err.contains("file"), "{err}");
        assert!(err.contains(*needle), "{err}");
        assert_eq!(registry.loaded_count(), 0);
        std::fs::remove_dir_all(&root).ok();
    }

    // Positive control: a plain relative entry and kernel file load.
    let root = test_root("fuzz-path-control");
    let manifest = json!({
        "schema_version": "0.1.0",
        "id": "user.fuzz.okpath",
        "name": "okpath",
        "version": "0.1.0",
        "backend": "declarative",
        "entry": "sub/pack.json",
        "capabilities": [{"kind":"gpu_kernel","id":"user.fuzz.okpath.k","mode":"add"}]
    });
    let pack = json!({"kernels":{"user.fuzz.okpath.k":{"file":"ok.wgsl"}}});
    let dir = root.join("extensions").join("user.fuzz.okpath");
    write(
        &dir.join("extension.json"),
        &serde_json::to_string_pretty(&manifest).unwrap(),
    );
    write(&dir.join("sub").join("pack.json"), &serde_json::to_string_pretty(&pack).unwrap());
    // `DeclarativePack::load` resolves a kernel `file` beside the pack file,
    // so `sub/pack.json` looks for `sub/ok.wgsl`.
    write(&dir.join("sub").join("ok.wgsl"), GATE_KERNEL_WGSL);
    let mut registry = discovered(&root);
    registry
        .load("user.fuzz.okpath")
        .expect("plain relative entry and kernel file load");
    std::fs::remove_dir_all(&root).ok();
}

/// P3 fuzz list: an unknown manifest or pack field, an oversized manifest,
/// and a `wrap` on a sealed target are refused by name.
#[test]
fn unknown_fields_oversized_manifests_and_sealed_wraps_are_refused() {
    // Unknown manifest field.
    let root = test_root("fuzz-unknown-manifest");
    let mut manifest = fuzz_manifest(
        "user.fuzz.unknown",
        json!({"kind":"solver","id":"user.fuzz.unknown.cap","mode":"add"}),
    );
    manifest["bogus_field"] = json!(true);
    write_fuzz_ext(
        &root,
        "user.fuzz.unknown",
        &manifest,
        Some(r#"{"capabilities":{"user.fuzz.unknown.cap":{}}}"#),
    );
    assert_discovery_refused(&root, "user.fuzz.unknown", &["bogus_field"]);

    // Unknown pack field.
    let root = test_root("fuzz-unknown-pack");
    let manifest = fuzz_manifest(
        "user.fuzz.unknownpack",
        json!({"kind":"solver","id":"user.fuzz.unknownpack.cap","mode":"add"}),
    );
    write_fuzz_ext(
        &root,
        "user.fuzz.unknownpack",
        &manifest,
        Some(r#"{"capabilities":{"user.fuzz.unknownpack.cap":{}},"bogus_pack_field":1}"#),
    );
    let mut registry = discovered(&root);
    let err = registry
        .load("user.fuzz.unknownpack")
        .expect_err("unknown pack field must be refused")
        .to_string();
    assert!(err.contains("bogus_pack_field"), "{err}");
    assert_eq!(registry.loaded_count(), 0);
    std::fs::remove_dir_all(&root).ok();

    // Oversized manifest.
    let root = test_root("fuzz-oversized");
    let mut manifest = fuzz_manifest(
        "user.fuzz.big",
        json!({"kind":"solver","id":"user.fuzz.big.cap","mode":"add"}),
    );
    manifest["description"] = json!("x".repeat(blackbird_ext_host::MAX_MANIFEST_BYTES));
    write_fuzz_ext(
        &root,
        "user.fuzz.big",
        &manifest,
        Some(r#"{"capabilities":{"user.fuzz.big.cap":{}}}"#),
    );
    assert_discovery_refused(
        &root,
        "user.fuzz.big",
        &[
            "manifest limit",
            &blackbird_ext_host::MAX_MANIFEST_BYTES.to_string(),
            "bytes",
        ],
    );

    // Wrap on a sealed target (override was covered earlier; wrap is a
    // different mode and must not slip through).
    for target in ["preflight:builtin.core", "preflight:bad_reynolds", "preflight:governor"] {
        let root = test_root(&format!("fuzz-wrap-sealed-{}", target.replace(':', "-")));
        let manifest = fuzz_manifest(
            "user.fuzz.wraps",
            json!({"kind":"preflight","id":"user.fuzz.wraps.cap","mode":"wrap","target":target}),
        );
        write_fuzz_ext(
            &root,
            "user.fuzz.wraps",
            &manifest,
            Some(r#"{"capabilities":{"user.fuzz.wraps.cap":{}}}"#),
        );
        assert_discovery_refused(&root, "user.fuzz.wraps", &["sealed", "wrap", target]);
    }
}

/// P3 fuzz list: `delete` through upper- and mixed-case spellings is still
/// refused with `UnsupportedMode` naming the spelling, never a generic serde
/// "unknown variant".
#[test]
fn every_spelling_of_delete_mode_is_refused_by_name() {
    for (i, spelling) in ["Delete", "DELETE", "DeLeTe"].iter().enumerate() {
        let root = test_root(&format!("fuzz-delete-{i}"));
        let manifest = fuzz_manifest(
            "user.fuzz.del",
            json!({"kind":"solver","id":"user.fuzz.del.cap","mode":spelling,"target":"solver:builtin.vlm"}),
        );
        write_fuzz_ext(
            &root,
            "user.fuzz.del",
            &manifest,
            Some(r#"{"capabilities":{"user.fuzz.del.cap":{}}}"#),
        );
        assert_discovery_refused(
            &root,
            "user.fuzz.del",
            &[spelling, "not supported", "never delete"],
        );
    }
}

/// P3 fuzz list: a chain of wraps past `MAX_WRAP_DEPTH` refuses at invoke
/// naming the depth; a short chain is not refused for depth.
#[test]
fn a_wrap_chain_past_the_depth_limit_is_refused_by_name() {
    let root = test_root("fuzz-wrap-depth");
    for i in 0..10 {
        let id = format!("user.fuzz.wrap{i}");
        let decl_id = format!("{id}.main");
        let manifest = json!({
            "schema_version": "0.1.0",
            "id": id,
            "name": id,
            "version": "0.1.0",
            "backend": "declarative",
            "entry": "pack.json",
            "capabilities": [{
                "kind":"solver",
                "id": decl_id,
                "mode":"wrap",
                "target":"solver:builtin.vlm",
                "priority": i
            }]
        });
        let pack = json!({"capabilities":{decl_id: {}}});
        write_fuzz_ext(
            &root,
            &id,
            &manifest,
            Some(&serde_json::to_string(&pack).unwrap()),
        );
    }
    let mut registry = discovered(&root);
    for i in 0..10 {
        let id = format!("user.fuzz.wrap{i}");
        registry.load(&id).unwrap_or_else(|e| panic!("load {id}: {e}"));
    }
    let err = registry
        .invoke("solver:builtin.vlm", b"{}", &CancelToken::never())
        .expect_err("a wrap chain past MAX_WRAP_DEPTH must be refused");
    let text = err.to_string();
    assert!(
        text.contains(&format!("wrap chain is deeper than {}", blackbird_ext_host::MAX_WRAP_DEPTH)),
        "{text}"
    );
    assert!(text.contains("configuration error"), "{text}");
    std::fs::remove_dir_all(&root).ok();

    // Positive control: two wraps are not refused for depth.
    let root = test_root("fuzz-wrap-short");
    for i in 0..2 {
        let id = format!("user.fuzz.short{i}");
        let decl_id = format!("{id}.main");
        let manifest = json!({
            "schema_version": "0.1.0",
            "id": id,
            "name": id,
            "version": "0.1.0",
            "backend": "declarative",
            "entry": "pack.json",
            "capabilities": [{
                "kind":"solver",
                "id": decl_id,
                "mode":"wrap",
                "target":"solver:builtin.vlm",
                "priority": i
            }]
        });
        let pack = json!({"capabilities":{decl_id: {}}});
        write_fuzz_ext(
            &root,
            &id,
            &manifest,
            Some(&serde_json::to_string(&pack).unwrap()),
        );
    }
    let mut registry = discovered(&root);
    registry.load("user.fuzz.short0").expect("load first wrap");
    registry.load("user.fuzz.short1").expect("load second wrap");
    let err = registry
        .invoke("solver:builtin.vlm", b"{}", &CancelToken::never())
        .expect_err("no builtin invoker is installed in this fixture")
        .to_string();
    assert!(
        !err.contains("wrap chain is deeper"),
        "a short chain must not trip the depth guard: {err}"
    );
    assert!(err.contains("nothing callable below it"), "{err}");
    std::fs::remove_dir_all(&root).ok();
}

/// P3 fuzz list: a declarative pack answering `null` in each coefficient
/// slot is refused through the run path by field name, not just `cl`.
#[test]
fn a_pack_with_null_in_each_answer_slot_is_refused_by_field_name() {
    let fields = ["cl", "cd", "cm", "residual", "attached_flow"];
    for (i, field) in fields.iter().enumerate() {
        let root = test_root(&format!("fuzz-null-{i}"));
        let id = "user.fuzz.null";
        let decl_id = "user.fuzz.null.main";
        let manifest = json!({
            "schema_version": "0.1.0",
            "id": id,
            "name": id,
            "version": "0.1.0",
            "backend": "declarative",
            "entry": "pack.json",
            "capabilities": [{"kind":"solver","id": decl_id,"mode":"add"}]
        });
        let mut answer = json!({
            "cl": 0.1,
            "cd": 0.02,
            "cm": 0.0,
            "attached_flow": false,
            "residual": 0.0,
            "note": "recorded test answer, not a solve"
        });
        answer[*field] = serde_json::Value::Null;
        let pack = json!({"capabilities":{decl_id: answer}});
        write_fuzz_ext(
            &root,
            id,
            &manifest,
            Some(&serde_json::to_string(&pack).unwrap()),
        );
        let mut registry = discovered(&root);
        registry.load(id).expect("a pack with a null answer still loads");
        let err = run_scene_with_extensions(
            &mut registry,
            &extension_scene(id),
            &root,
            &CancelToken::never(),
        )
        .expect_err("a null answer slot must be refused")
        .to_string();
        assert!(
            err.contains(&format!("`null` for `{field}`")),
            "refusal must name `{field}`: {err}"
        );
        assert!(err.contains(id), "refusal must name the extension: {err}");
        assert!(err.contains("non-finite"), "{err}");
        assert_eq!(registry.loaded_count(), 1, "the host stays healthy");
        std::fs::remove_dir_all(&root).ok();
    }

    // Positive control: the same pack without a null runs and reports its
    // recorded value.
    let root = test_root("fuzz-null-control");
    let id = "user.fuzz.nullok";
    let decl_id = "user.fuzz.nullok.main";
    let manifest = json!({
        "schema_version": "0.1.0",
        "id": id,
        "name": id,
        "version": "0.1.0",
        "backend": "declarative",
        "entry": "pack.json",
        "capabilities": [{"kind":"solver","id": decl_id,"mode":"add"}]
    });
    let pack = json!({"capabilities":{decl_id:{
        "cl": 0.1, "cd": 0.02, "cm": 0.0, "attached_flow": false,
        "note": "recorded test answer, not a solve"
    }}});
    write_fuzz_ext(
        &root,
        id,
        &manifest,
        Some(&serde_json::to_string(&pack).unwrap()),
    );
    let mut registry = discovered(&root);
    registry.load(id).expect("valid pack loads");
    let out = run_scene_with_extensions(
        &mut registry,
        &extension_scene(id),
        &root,
        &CancelToken::never(),
    )
    .expect("valid answer runs");
    assert_eq!(out.receipt.headline_coefficients.cl, 0.1);
    std::fs::remove_dir_all(&root).ok();
}

/// P3 accounting (`Mods.md` §7.4): a loaded declarative pack and Rune module
/// report the bytes each backend actually holds (`ext list` / the manager's
/// RAM column), before load and after `unload` the figure is zero, and no
/// shadow copy survives an unload.
#[test]
fn loaded_extensions_report_resident_memory_and_unload_releases_it() {
    let root = test_root("accounting");
    let rune_dir = root.join("extensions").join("user.account_rune");
    scaffold_extension(&ScaffoldRequest {
        id: "user.account_rune".to_string(),
        name: None,
        backend: BackendKind::Rune,
        kind: CapabilityKind::parse("mcp_tool").expect("mcp_tool kind"),
        mode: CapabilityMode::Add,
        target: None,
        out_dir: rune_dir.clone(),
        description: Some("accounting gate".to_string()),
        abi_path: None,
    })
    .expect("scaffold rune");
    let pack_dir = root.join("extensions").join("user.account_pack");
    scaffold_extension(&ScaffoldRequest {
        id: "user.account_pack".to_string(),
        name: None,
        backend: BackendKind::Declarative,
        kind: CapabilityKind::parse("mcp_tool").expect("mcp_tool kind"),
        mode: CapabilityMode::Add,
        target: None,
        out_dir: pack_dir.clone(),
        description: Some("accounting gate".to_string()),
        abi_path: None,
    })
    .expect("scaffold declarative");

    let rune_bytes = std::fs::read(rune_dir.join("mod.rn")).expect("read mod.rn").len() as u64;
    let pack_bytes = std::fs::read(pack_dir.join("pack.json")).expect("read pack.json").len() as u64;
    assert!(rune_bytes > 0 && pack_bytes > 0);

    let mut registry = discovered(&root);
    let summary = |registry: &ExtensionRegistry, id: &str| {
        registry
            .list(&[])
            .into_iter()
            .find(|s| s.id == id)
            .unwrap_or_else(|| panic!("missing summary `{id}`"))
    };
    for id in ["user.account_rune", "user.account_pack"] {
        let s = summary(&registry, id);
        assert_eq!(s.state, ExtensionState::Discovered);
        assert_eq!(s.memory_bytes, 0, "{id} holds nothing before load");
        assert_eq!(s.vram_bytes, 0, "{id} holds no GPU grant");
    }

    // Rune: what it holds between calls is the module source.
    registry.load("user.account_rune").expect("load rune");
    let s = summary(&registry, "user.account_rune");
    assert_eq!(s.state, ExtensionState::Loaded);
    assert_eq!(s.memory_bytes, rune_bytes, "rune resident bytes");
    assert_eq!(s.vram_bytes, 0);
    assert!(registry
        .inspect("user.account_rune")
        .expect("inspect rune")
        .shadow_files
        .is_empty());
    registry.unload("user.account_rune").expect("unload rune");
    let s = summary(&registry, "user.account_rune");
    assert_eq!(s.state, ExtensionState::Discovered);
    assert_eq!(s.memory_bytes, 0, "unload must release the RAM figure");
    assert_eq!(s.vram_bytes, 0);

    // Declarative: the pack text (no kernels in the scaffold).
    registry.load("user.account_pack").expect("load pack");
    let s = summary(&registry, "user.account_pack");
    assert_eq!(s.state, ExtensionState::Loaded);
    assert_eq!(s.memory_bytes, pack_bytes, "declarative resident bytes");
    assert_eq!(s.vram_bytes, 0);
    assert!(registry
        .inspect("user.account_pack")
        .expect("inspect pack")
        .shadow_files
        .is_empty());
    registry.unload("user.account_pack").expect("unload pack");
    let s = summary(&registry, "user.account_pack");
    assert_eq!(s.state, ExtensionState::Discovered);
    assert_eq!(s.memory_bytes, 0);
    assert_eq!(s.vram_bytes, 0);
    std::fs::remove_dir_all(&root).ok();
}

/// P3 script/reload timing (`Mods.md` §7.4): a pinned Rune module edited by
/// hand is refused on reload naming both digests, the loaded module keeps
/// answering, a fresh load is refused too, and `ext build` updates the pin so
/// reload succeeds with the new bytes.
#[test]
fn reload_refuses_a_changed_pinned_module_naming_both_hashes_and_keeps_the_mod_loaded() {
    let root = test_root("reload_pin");
    let dir = root.join("extensions").join("user.pinned");
    scaffold_extension(&ScaffoldRequest {
        id: "user.pinned".to_string(),
        name: None,
        backend: BackendKind::Rune,
        kind: CapabilityKind::parse("solver").expect("solver kind"),
        mode: CapabilityMode::Add,
        target: None,
        out_dir: dir.clone(),
        description: Some("reload pin gate".to_string()),
        abi_path: None,
    })
    .expect("scaffold rune");
    build_extension(&dir, &BuildOptions::default()).expect("build rune module");
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("extension.json")).expect("read manifest"),
    )
    .expect("manifest json");
    let pinned_sha = manifest["files"][0]["sha256"]
        .as_str()
        .expect("files[0].sha256")
        .to_string();
    let pinned_path = manifest["files"][0]["path"]
        .as_str()
        .expect("files[0].path")
        .to_string();
    let module_path = dir.join(&pinned_path);
    let original = std::fs::read_to_string(&module_path).expect("read module");
    assert!(original.contains("Replace this with your result."));
    assert_eq!(
        blackbird_ext_host::sha256_hex(original.as_bytes()),
        pinned_sha,
        "build must pin the module bytes on disk"
    );

    let mut registry = discovered(&root);
    registry.load("user.pinned").expect("load pinned module");
    let before = registry
        .invoke("user.pinned.main", b"{}", &CancelToken::never())
        .expect("invoke pinned module");
    let before: serde_json::Value = serde_json::from_slice(&before).expect("json answer");
    assert_eq!(before["note"], "Replace this with your result.");

    let edited = original.replace("Replace this with your result.", "edited by hand");
    std::fs::write(&module_path, &edited).expect("edit module");
    let edited_sha = blackbird_ext_host::sha256_hex(edited.as_bytes());
    assert_ne!(edited_sha, pinned_sha);

    let err = registry.reload("user.pinned").expect_err("pin mismatch refused");
    assert!(
        matches!(err, ExtHostError::Pin { .. }),
        "expected a Pin refusal, got {err:?}"
    );
    let text = err.to_string();
    assert!(text.contains(&pinned_sha), "old digest missing: {text}");
    assert!(text.contains(&edited_sha), "new digest missing: {text}");
    assert!(text.contains(&pinned_path), "path missing: {text}");
    assert!(text.contains("ext build"), "remedy missing: {text}");
    // A refused reload must not cost the working module.
    assert_eq!(
        registry.entry("user.pinned").map(|e| e.state),
        Some(ExtensionState::Loaded)
    );
    let still = registry
        .invoke("user.pinned.main", b"{}", &CancelToken::never())
        .expect("the old module still answers");
    let still: serde_json::Value = serde_json::from_slice(&still).expect("json answer");
    assert_eq!(still["note"], "Replace this with your result.");

    // A fresh process (fresh registry) also refuses to load the edited file.
    let mut fresh = discovered(&root);
    let err = fresh.load("user.pinned").expect_err("pin mismatch on load");
    assert!(matches!(err, ExtHostError::Pin { .. }), "{err:?}");
    assert_eq!(fresh.loaded_count(), 0);

    // Positive control: rebuilding records the edited bytes and reload works.
    build_extension(&dir, &BuildOptions::default()).expect("rebuild rune module");
    registry.reload("user.pinned").expect("reload after rebuild");
    let after = registry
        .invoke("user.pinned.main", b"{}", &CancelToken::never())
        .expect("invoke rebuilt module");
    let after: serde_json::Value = serde_json::from_slice(&after).expect("json answer");
    assert_eq!(after["note"], "edited by hand");
    std::fs::remove_dir_all(&root).ok();
}
