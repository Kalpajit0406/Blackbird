//! Fixed ABI for Project Blackbird extensions ("mods").
//!
//! This crate is the **contract** between the fixed core and everything
//! that plugs into it. It is deliberately thin — `serde`, `serde_json`
//! and `thiserror` — so an extension crate compiles in about a second and
//! a `.dll` mod does not drag the solver stack in behind it.
//!
//! Four things live here and nowhere else:
//!
//! - [`manifest`]: the on-disk `extension.json` schema
//!   ([`ExtensionManifest`]), the capability vocabulary
//!   ([`CapabilityKind`] / [`CapabilityMode`]) and the provenance record a
//!   run writes back ([`AppliedExtension`]).
//! - [`c_abi`]: the `#[repr(C)]` vtable pair a native or WASM module
//!   exports ([`c_abi::BbExtVTableV1`]) and receives
//!   ([`c_abi::BbHostVTableV1`]).
//! - [`bulk`]: borrowed and owned contiguous arrays, so a mod exchanges a
//!   mesh or a field array as bytes instead of as JSON.
//! - [`ui_spec`]: the declarative widget description the UI renders
//!   natively. No `egui` or `wgpu` type ever crosses the boundary — a mod
//!   that could hand the renderer a buffer could also hand it a bad one.
//!
//! # The two rules this crate exists to enforce
//!
//! A capability can be **added** or **edited** ([`CapabilityMode::Add`],
//! [`CapabilityMode::Override`], [`CapabilityMode::Wrap`]) and that is the
//! whole list. There is no `delete` variant, no `unregister` call and no
//! manifest key that removes anything: [`CapabilityMode::parse`] answers
//! [`ExtError::UnsupportedMode`] for the spelling, and the registry in
//! `blackbird-ext-host` has no method that could carry it out.
//!
//! Sealed core invariants (`bad_reynolds`, `bad_alpha`, `bad_mach`, the
//! 5,000 MB [`CapabilityKind`]-independent VRAM ceiling, NaN/Inf refusal,
//! the receipt SHA-256 and the core `verify` gates) are named in one
//! place — [`SEALED_TARGETS`] — and an `override`/`wrap` naming one of
//! them is refused by [`sealed_target_check`] before a single capability
//! is installed.

pub mod bulk;
pub mod c_abi;
pub mod manifest;
pub mod sdk;
pub mod ui_spec;

pub use bulk::{BbBytes, BbOwnedBytes, BbSliceF64, BbSliceMutF64, BbSliceU32};
pub use c_abi::{BbExtVTableV1, BbHostVTableV1};
pub use manifest::{
    capability_address, parse_capability_address, sealed_target_check, validate_relative_path,
    AppliedCapability, AppliedExtension, BackendKind, CapabilityDecl, CapabilityKind, CapabilityMode,
    ExtError, ExtensionManifest, ExtFilePin, ALL_CAPABILITY_KINDS, EXT_ABI_VERSION,
    EXT_SCHEMA_VERSION, SEALED_TARGETS,
};
pub use ui_spec::{UiAction, UiOverlayOutput, UiSpec, UiWidget};

/// The JSON implementation the ABI's answer format is written in.
///
/// Re-exported so an extension crate needs exactly one dependency — this one.
/// A mod that pinned its own `serde_json` could resolve a different minor
/// version than the host, and "the answer is a JSON object" is the whole
/// contract; the bytes are what cross the boundary, not a crate identity.
/// `serde_json::json!` is reachable through this path for the same reason:
/// the scaffolded code must not need a second dependency to build.
pub use serde_json;

/// The `gate_note` / HUD marker every edited run carries.
///
/// A run whose numbers came out of an `override` or `wrap` is not the run
/// the core gates measured. The receipt says so in words a human and a
/// parser both read: this literal appears at the front of every such
/// `GateNote.gates_skipped` line, and the UI draws it as a badge.
pub const MODDED_MARKER: &str = "MODDED";

/// Returns `true` when `target` names a sealed core invariant.
///
/// Accepts `override`/`wrap` targets in either spellings the host uses:
/// a bare code (`bad_reynolds`), a `kind:id` address (`preflight:bad_reynolds`)
/// or a `sealed:*` id (`sealed:governor`).
pub fn is_sealed_target(target: &str) -> bool {
    let core = target.split_once(':').map_or(target, |(_, rest)| rest);
    if SEALED_TARGETS.iter().any(|sealed| *sealed == core || *sealed == target) {
        return true;
    }
    // Every first-party verify gate is sealed, by prefix rather than by ten
    // entries. `blackbird verify` runs those gates in their own crates and
    // never through the registry, so a mod that "replaced" one would be
    // recorded as an override and never consulted: the run would still be the
    // unmodded gate while the host's slot table said otherwise. An extension
    // may *add* a `verify_gate` and `blackbird verify --ext <id>` runs it.
    if let Some((kind, id)) = target.split_once(':') {
        if kind == "verify_gate" && id.starts_with("builtin.") {
            return true;
        }
    }
    false
}
