//! The `extension.json` schema, the capability vocabulary and the
//! provenance record a run writes back.
//!
//! One manifest describes one extension: which backend runs it, which
//! capabilities it provides, and which files it pins. A capability is
//! addressed as `<kind>:<id>` — `solver:builtin.vlm`,
//! `solver:user.plasma_vlm` — and that address is what an `override` or a
//! `wrap` names as its target.
//!
//! # Namespaces
//!
//! A capability id must contain a `.`. The part before the first `.` is
//! its namespace: `builtin.*` is reserved for the first-party solvers,
//! builders and tools that ship in this workspace, and a user or agent
//! mod namespaces itself (`user.*`, `acme.*`, `my-lab.*`). The rule is
//! enforced because it is the only thing that keeps two independent mods
//! from claiming the same id by accident, and because it lets a reader
//! tell at a glance whether a coefficient came from the fixed core.

use serde::{Deserialize, Serialize};

/// The `extension.json` schema this host reads.
pub const EXT_SCHEMA_VERSION: &str = "0.1.0";

/// The C ABI this host speaks. A `.dll` or `.wasm` module that reports a
/// different number is refused rather than called: a vtable is a struct of
/// pointers and calling through the wrong layout is undefined behaviour,
/// not a bad value.
pub const EXT_ABI_VERSION: u32 = 1;

/// Core invariants no extension may `override` or `wrap`.
///
/// Each entry is a preflight blocker code, a core budget, or a core
/// contract. They are sealed because the honesty of every number in the
/// repository rests on them: if a mod could soften `bad_reynolds` or
/// raise the 5,000 MB VRAM ceiling, a green gate would stop meaning
/// anything. Additions and edits *around* them are welcome — a mod may add
/// a solver, wrap the VLM's incidence, or contribute a preflight
/// *warning*; it may not remove the check.
pub const SEALED_TARGETS: &[&str] = &[
    // Preflight blockers (blackbird-core::preflight).
    "bad_reynolds",
    "bad_mach",
    "bad_alpha",
    "bad_ncrit",
    "bad_terrain",
    "bad_wind",
    // Core structural rules.
    "deny_unknown_fields",
    "non_finite",
    "receipt_hash",
    "verify_core",
    // The whole core preflight pass. Overriding it would replace every
    // check at once, which is the same as deleting them.
    "builtin.core",
    // Hardware governor (blackbird-core::governor).
    "vram_budget",
    "governor",
    // Version-store integrity (blackbird-vcs): every read verifies the
    // object's SHA-256 and `fsck` walks all refs. An extension may render a
    // diff or wrap a commit, but may not replace the hash check.
    "vcs.hash_verification",
    "vcs.object_store",
    "vcs.fsck",
    "builtin.integrity",
];

/// Where an extension's code lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    /// Compiled into the host binary; ships with this workspace.
    Builtin,
    /// A JSON asset pack: material records, reference tables, `UiSpec`,
    /// `ColorMap` LUTs, and `.wgsl` kernels validated at load time.
    Declarative,
    /// A sandboxed `blackbird-script` Rune program (`.rn`).
    Rune,
    /// A WASM module (`.wasm`), interpreted by `wasmi` by default.
    Wasm,
    /// A native shared library (`.dll` / `.so` / `.dylib`).
    Native,
    /// A child process speaking `blackbird-ext-proc/1` JSON-RPC on stdio.
    Process,
}

impl BackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            BackendKind::Builtin => "builtin",
            BackendKind::Declarative => "declarative",
            BackendKind::Rune => "rune",
            BackendKind::Wasm => "wasm",
            BackendKind::Native => "native",
            BackendKind::Process => "process",
        }
    }

    pub fn parse(s: &str) -> Result<Self, ExtError> {
        match s {
            "builtin" => Ok(BackendKind::Builtin),
            "declarative" => Ok(BackendKind::Declarative),
            "rune" => Ok(BackendKind::Rune),
            "wasm" => Ok(BackendKind::Wasm),
            "native" => Ok(BackendKind::Native),
            "process" => Ok(BackendKind::Process),
            other => Err(ExtError::BadManifest {
                path: "<manifest>".to_string(),
                reason: format!(
                    "backend `{other}`: expected one of builtin, declarative, rune, wasm, native, process"
                ),
            }),
        }
    }
}

/// What a capability does to its target. There is no fourth variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityMode {
    /// Introduce a new id. Nothing is replaced.
    Add,
    /// Replace the active implementation of `target`, keeping it underneath
    /// so `unload` restores it exactly.
    Override,
    /// Run `before` -> `inner` -> `after` around `target`.
    Wrap,
}

impl CapabilityMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            CapabilityMode::Add => "add",
            CapabilityMode::Override => "override",
            CapabilityMode::Wrap => "wrap",
        }
    }

    /// Parses a mode, refusing `delete` and friends by name.
    ///
    /// This is the one place a removal could enter the system, so the
    /// refusal lives here and is explicit rather than a serde "unknown
    /// variant" that a reader has to decode.
    pub fn parse(s: &str) -> Result<Self, ExtError> {
        match s {
            "add" => Ok(CapabilityMode::Add),
            "override" => Ok(CapabilityMode::Override),
            "wrap" => Ok(CapabilityMode::Wrap),
            other => Err(ExtError::UnsupportedMode {
                mode: other.to_string(),
            }),
        }
    }

    /// `true` for the modes that replace or surround an existing
    /// implementation — the ones that make a run `MODDED`.
    pub fn is_edit(&self) -> bool {
        !matches!(self, CapabilityMode::Add)
    }
}

/// The universal capability matrix: every layer an extension can reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityKind {
    /// Preflight checks and warnings (`blackbird-core::preflight`).
    Preflight,
    /// Scene reading/writing for a custom schema.
    SceneCodec,
    /// A whole solver, selectable from a scene as
    /// `{"kind": "extension", "extension": "<id>"}`.
    Solver,
    /// A physics closure *inside* a solver (`IblTransitionHook`,
    /// `StationIncidenceHook`, `TurbulenceClosureHook`, `WallLawHook`, ...).
    SolverClosure,
    /// A time-marching `LiveStepper` for the live viewport.
    LiveStepper,
    /// A parametric body builder returning raw triangles.
    CadBuilder,
    /// A file-format mesh importer returning raw triangles.
    MeshImporter,
    /// A `.wgsl` compute kernel with dispatch bindings.
    GpuKernel,
    /// Material records, reference data, colour maps.
    AssetPack,
    /// A weather / terrain / telemetry connector.
    DataConnector,
    /// An MCP tool, exposed as `ext.<mod_id>.<tool>`.
    McpTool,
    /// A CLI subcommand.
    CliCommand,
    /// A declarative UI panel.
    UiPanel,
    /// A 3D `DisplayPart` / ribbon / scalar overlay.
    ViewportOverlay,
    /// A `blackbird verify` group.
    VerifyGate,
    /// A versioning operation (diff renderer, commit wrapper). Hash
    /// verification (`vcs:builtin.integrity`) is sealed and may not be
    /// overridden or wrapped.
    Vcs,
}

impl CapabilityKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            CapabilityKind::Preflight => "preflight",
            CapabilityKind::SceneCodec => "scene_codec",
            CapabilityKind::Solver => "solver",
            CapabilityKind::SolverClosure => "solver_closure",
            CapabilityKind::LiveStepper => "live_stepper",
            CapabilityKind::CadBuilder => "cad_builder",
            CapabilityKind::MeshImporter => "mesh_importer",
            CapabilityKind::GpuKernel => "gpu_kernel",
            CapabilityKind::AssetPack => "asset_pack",
            CapabilityKind::DataConnector => "data_connector",
            CapabilityKind::McpTool => "mcp_tool",
            CapabilityKind::CliCommand => "cli_command",
            CapabilityKind::UiPanel => "ui_panel",
            CapabilityKind::ViewportOverlay => "viewport_overlay",
            CapabilityKind::VerifyGate => "verify_gate",
            CapabilityKind::Vcs => "vcs",
        }
    }

    pub fn parse(s: &str) -> Result<Self, ExtError> {
        for kind in ALL_CAPABILITY_KINDS {
            if kind.as_str() == s {
                return Ok(kind);
            }
        }
        Err(ExtError::UnknownCapabilityKind {
            kind: s.to_string(),
            expected: ALL_CAPABILITY_KINDS
                .iter()
                .map(|k| k.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        })
    }
}

/// Every kind, in matrix order. `CapabilityKind::parse` walks this, so a
/// new kind is added in one place.
pub const ALL_CAPABILITY_KINDS: [CapabilityKind; 16] = [
    CapabilityKind::Preflight,
    CapabilityKind::SceneCodec,
    CapabilityKind::Solver,
    CapabilityKind::SolverClosure,
    CapabilityKind::LiveStepper,
    CapabilityKind::CadBuilder,
    CapabilityKind::MeshImporter,
    CapabilityKind::GpuKernel,
    CapabilityKind::AssetPack,
    CapabilityKind::DataConnector,
    CapabilityKind::McpTool,
    CapabilityKind::CliCommand,
    CapabilityKind::UiPanel,
    CapabilityKind::ViewportOverlay,
    CapabilityKind::VerifyGate,
    CapabilityKind::Vcs,
];

/// Formats a capability address: `solver:builtin.vlm`.
pub fn capability_address(kind: CapabilityKind, id: &str) -> String {
    format!("{}:{}", kind.as_str(), id)
}

/// Splits `solver:builtin.vlm` into its kind and id.
pub fn parse_capability_address(address: &str) -> Result<(CapabilityKind, String), ExtError> {
    let (kind, id) = address.split_once(':').ok_or_else(|| ExtError::BadAddress {
        address: address.to_string(),
        reason: "expected `<kind>:<namespace.id>`, for example `solver:user.plasma_vlm`"
            .to_string(),
    })?;
    if id.is_empty() {
        return Err(ExtError::BadAddress {
            address: address.to_string(),
            reason: "the id after `:` is empty".to_string(),
        });
    }
    Ok((CapabilityKind::parse(kind)?, id.to_string()))
}

/// Refuses an `override`/`wrap` whose target is a sealed core invariant.
///
/// Called by manifest validation *and* by the registry's install path, so
/// a hand-built manifest cannot slip past the check by skipping
/// [`ExtensionManifest::validate`].
pub fn sealed_target_check(
    ext_id: &str,
    mode: CapabilityMode,
    target: &str,
) -> Result<(), ExtError> {
    if !mode.is_edit() {
        return Ok(());
    }
    if !crate::is_sealed_target(target) {
        return Ok(());
    }
    // One authority decides what is sealed (`crate::is_sealed_target`); this
    // function only turns that answer into the message a manifest author
    // needs. It used to keep its own copy of the match, which meant a prefix
    // rule added to one would be silently missing from the other.
    let core = target.split_once(':').map_or(target, |(_, rest)| rest);
    let named = SEALED_TARGETS
        .iter()
        .find(|s| **s == core || **s == target)
        .copied()
        .unwrap_or(core);
    Err(ExtError::SealedTarget {
        ext: ext_id.to_string(),
        target: target.to_string(),
        mode: mode.as_str().to_string(),
        reason: format!(
            "`{named}` is a sealed core invariant: extensions may add capabilities and edit \
             around core behaviour, but a core safety check, budget or receipt contract \
             cannot be replaced (AGENTS.md §4, Mods.md §2.2)"
        ),
    })
}

/// Characters an extension or capability id may use.
///
/// An id is a namespace and a name joined by `.` (`user.plasma_vlm`). It is
/// also used as a directory name, an MCP tool suffix and a receipt key, so
/// whitespace, path separators, non-ASCII characters and other punctuation
/// are refused here rather than becoming a surprise in one of those places.
fn id_chars_error(id: &str) -> Option<String> {
    if id.chars().any(|c| c.is_whitespace()) {
        return Some("contains whitespace".to_string());
    }
    if id.contains('/') || id.contains('\\') {
        return Some("contains a path separator (`/` or `\\`)".to_string());
    }
    if let Some(ch) = id.chars().find(|c| !c.is_ascii()) {
        return Some(format!(
            "contains non-ASCII character `{ch}`: ids are ASCII so a path, tool name and \
             receipt key agree everywhere"
        ));
    }
    if let Some(ch) = id
        .chars()
        .find(|c| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')))
    {
        return Some(format!(
            "contains `{ch}`, which is not allowed in an id (use ASCII letters, digits, `.`, \
             `_` and `-`)"
        ));
    }
    if id.split('.').any(|segment| segment.is_empty()) {
        return Some(
            "has an empty namespace segment (a leading, trailing or doubled `.`)".to_string(),
        );
    }
    None
}

/// Checks that `path` is a plain relative path inside the extension directory.
///
/// Used for a manifest's `entry`, its `files[].path` pins and a declarative
/// kernel's `file`: each names something beside `extension.json`, never an
/// absolute path, a drive-qualified path or a `..` escape. Backslashes are
/// normalised so a Windows-style separator cannot bypass the check.
pub fn validate_relative_path(path: &str) -> Result<(), String> {
    if path.trim().is_empty() {
        return Err("path is empty".to_string());
    }
    if path.contains('\0') {
        return Err("path contains a NUL byte".to_string());
    }
    let normalized = path.replace('\\', "/");
    if normalized.starts_with('/') {
        return Err(format!(
            "`{path}` is an absolute path: it must name a file inside the extension directory"
        ));
    }
    if normalized.as_bytes().get(1) == Some(&b':') {
        return Err(format!(
            "`{path}` names a drive-qualified path: it must name a file inside the extension \
             directory"
        ));
    }
    if normalized.split('/').any(|segment| segment == "..") {
        return Err(format!(
            "`{path}` escapes the extension directory with `..`: it must name a file beside \
             `extension.json`"
        ));
    }
    if normalized.split('/').any(|segment| segment.is_empty()) {
        return Err(format!(
            "`{path}` has an empty path segment: it must name a file beside `extension.json`"
        ));
    }
    Ok(())
}

/// One capability an extension provides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityDecl {
    pub kind: CapabilityKind,
    /// The capability's own id, namespaced: `user.plasma_vlm`.
    pub id: String,
    pub mode: CapabilityMode,
    /// Required for `override`/`wrap`, refused for `add`: the address of
    /// what is being edited (`solver:builtin.vlm`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Higher wins. Ties on one target are [`ExtError::AmbiguousOverride`].
    #[serde(default)]
    pub priority: i32,
    /// Exported symbol (native), function name (wasm/rune), asset key
    /// (declarative), or `None` for a whole-crate backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema for the arguments this capability accepts, used to
    /// validate MCP tool calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params_schema: Option<serde_json::Value>,
}

impl CapabilityDecl {
    /// The address this capability answers at.
    pub fn address(&self) -> String {
        capability_address(self.kind, &self.id)
    }

    /// Refuses a malformed declaration, naming the field.
    pub fn validate(&self, ext_id: &str, index: usize) -> Result<(), ExtError> {
        let at = format!("capabilities[{index}]");
        if self.id.trim().is_empty() {
            return Err(ExtError::BadManifest {
                path: "<manifest>".to_string(),
                reason: format!("{at}.id is empty"),
            });
        }
        if !self.id.contains('.') {
            return Err(ExtError::BadManifest {
                path: "<manifest>".to_string(),
                reason: format!(
                    "{at}.id `{}` is not namespaced: build it as `<namespace>.<name>` \
                     (`builtin.*` is reserved for first-party capabilities)",
                    self.id
                ),
            });
        }
        if let Some(reason) = id_chars_error(&self.id) {
            return Err(ExtError::BadManifest {
                path: "<manifest>".to_string(),
                reason: format!("{at}.id `{}` {reason}", self.id),
            });
        }
        match (self.mode, &self.target) {
            (CapabilityMode::Add, Some(t)) => {
                return Err(ExtError::BadManifest {
                    path: "<manifest>".to_string(),
                    reason: format!(
                        "{at}: mode `add` creates `{}` and must not name a target (found `{t}`) \
                         — use `override` or `wrap` to edit an existing capability",
                        self.address()
                    ),
                })
            }
            (CapabilityMode::Add, None) => {}
            (_, None) => {
                return Err(ExtError::BadManifest {
                    path: "<manifest>".to_string(),
                    reason: format!(
                        "{at}: mode `{}` needs a `target` address, for example \
                         `solver:builtin.vlm`",
                        self.mode.as_str()
                    ),
                })
            }
            (_, Some(t)) => {
                parse_capability_address(t)?;
                sealed_target_check(ext_id, self.mode, t)?;
            }
        }
        Ok(())
    }
}

/// A pinned file: `sha256` over the bytes, and their length.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtFilePin {
    /// Forward-slashed path relative to the extension directory.
    pub path: String,
    /// Lower-case hex SHA-256.
    pub sha256: String,
    #[serde(default)]
    pub size: u64,
}

/// One extension's `extension.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtensionManifest {
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    #[serde(default = "default_abi_version")]
    pub abi_version: u32,
    /// Globally unique, namespaced: `user.plasma_vlm`.
    pub id: String,
    pub name: String,
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub backend: BackendKind,
    /// Relative path to the module: `mod.dll`, `mod.wasm`, `mod.rn`,
    /// `pack.json`. `None` for a `builtin`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry: Option<String>,
    #[serde(default)]
    pub capabilities: Vec<CapabilityDecl>,
    /// WASM linear-memory ceiling handed to `StoreLimits`. The governor's
    /// own 5,000 MB VRAM ceiling is separate and sealed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_budget_mb: Option<u64>,
    /// Ceiling on GPU buffers this extension may ask the governor for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_budget_mb: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<ExtFilePin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub authors: Vec<String>,
}

fn default_schema_version() -> String {
    EXT_SCHEMA_VERSION.to_string()
}

fn default_abi_version() -> u32 {
    EXT_ABI_VERSION
}

impl ExtensionManifest {
    /// Refuses anything the host could not load, naming the field and the
    /// fix. Never repairs.
    pub fn validate(&self) -> Result<(), ExtError> {
        let bad = |reason: String| ExtError::BadManifest {
            path: "<manifest>".to_string(),
            reason,
        };
        if self.schema_version != EXT_SCHEMA_VERSION {
            return Err(ExtError::BadManifest {
                path: "<manifest>".to_string(),
                reason: format!(
                    "schema_version `{}`: this host reads `{EXT_SCHEMA_VERSION}`",
                    self.schema_version
                ),
            });
        }
        if self.abi_version != EXT_ABI_VERSION {
            return Err(ExtError::AbiMismatch {
                ext: self.id.clone(),
                found: self.abi_version,
                expected: EXT_ABI_VERSION,
            });
        }
        if self.id.trim().is_empty() {
            return Err(bad("id is empty".to_string()));
        }
        if !self.id.contains('.') {
            return Err(bad(format!(
                "id `{}` is not namespaced: use `<namespace>.<name>` so two mods cannot \
                 claim the same id by accident (`builtin.*` is reserved)",
                self.id
            )));
        }
        if let Some(reason) = id_chars_error(&self.id) {
            return Err(bad(format!("id `{}` {reason}", self.id)));
        }
        if self.name.trim().is_empty() {
            return Err(bad("name is empty".to_string()));
        }
        if self.version.trim().is_empty() {
            return Err(bad("version is empty".to_string()));
        }
        let has_entry = self
            .entry
            .as_deref()
            .map(|e| !e.trim().is_empty())
            .unwrap_or(false);
        match self.backend {
            BackendKind::Builtin => {
                if self.entry.is_some() {
                    return Err(bad(
                        "a `builtin` extension is compiled in: drop `entry`, it has no file"
                            .to_string(),
                    ));
                }
            }
            _ => {
                if !has_entry {
                    return Err(bad(format!(
                        "backend `{}` needs `entry` naming its module file",
                        self.backend.as_str()
                    )));
                }
                if let Some(entry) = self.entry.as_deref() {
                    validate_relative_path(entry).map_err(|reason| {
                        bad(format!("entry `{entry}`: {reason}"))
                    })?;
                }
            }
        }
        if let Some(mb) = self.memory_budget_mb {
            if mb == 0 {
                return Err(bad(
                    "memory_budget_mb is 0: a backend with no memory cannot run — omit the \
                     field to take the default"
                        .to_string(),
                ));
            }
        }
        for (i, cap) in self.capabilities.iter().enumerate() {
            cap.validate(&self.id, i)?;
            if let Some(t) = &cap.target {
                if t == &cap.address() {
                    return Err(bad(format!(
                        "capabilities[{i}] targets its own address `{t}`: an override must \
                         name a *different* capability to edit"
                    )));
                }
            }
        }
        for (i, f) in self.files.iter().enumerate() {
            if f.path.trim().is_empty() {
                return Err(bad(format!("files[{i}].path is empty")));
            }
            validate_relative_path(&f.path).map_err(|reason| {
                bad(format!("files[{i}].path `{}`: {reason}", f.path))
            })?;
            if f.sha256.len() != 64 || !f.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(bad(format!(
                    "files[{i}].sha256 is not 64 hex characters: pin the lower-case SHA-256 \
                     of the file's bytes"
                )));
            }
        }
        Ok(())
    }

    /// Parses and validates in one step.
    pub fn from_json_str(text: &str, path: &str) -> Result<Self, ExtError> {
        // A UTF-8 byte-order mark is the one Windows mistake that produces a
        // message nobody can act on: `serde_json` sees the leading U+FEFF as a
        // non-whitespace character and reports `expected value at line 1
        // column 1`, which reads like an empty file. Name it instead, with
        // the fix.
        if text.starts_with('\u{feff}') {
            return Err(ExtError::BadManifest {
                path: path.to_string(),
                reason: "the file starts with a UTF-8 byte-order mark (U+FEFF), which JSON does \
                         not allow before the opening `{`; re-save it as UTF-8 *without* a BOM \
                         (PowerShell: `Set-Content -Encoding utf8NoBOM`, or \
                         `[System.IO.File]::WriteAllText($path, $text, (New-Object \
                         System.Text.UTF8Encoding($false)))`)"
                    .to_string(),
            });
        }
        // Pre-scan the modes so `"mode": "delete"` answers
        // `UnsupportedMode` naming the mode rather than a serde
        // "unknown variant" a reader has to decode.
        if let Ok(raw) = serde_json::from_str::<serde_json::Value>(text) {
            if let Some(caps) = raw.get("capabilities").and_then(|c| c.as_array()) {
                for cap in caps {
                    if let Some(mode) = cap.get("mode").and_then(|m| m.as_str()) {
                        CapabilityMode::parse(mode)?;
                    }
                }
            }
        }
        let manifest: ExtensionManifest =
            serde_json::from_str(text).map_err(|e| ExtError::BadManifest {
                path: path.to_string(),
                reason: e.to_string(),
            })?;
        manifest
            .validate()
            .map_err(|e| e.with_path(path))?;
        Ok(manifest)
    }

    /// The JSON an `extension.json` carries, pretty-printed.
    pub fn to_json_string(&self) -> Result<String, ExtError> {
        serde_json::to_string_pretty(self).map_err(|e| ExtError::BadManifest {
            path: "<manifest>".to_string(),
            reason: format!("could not serialize: {e}"),
        })
    }
}

/// One capability an extension applied during a run, as recorded in
/// [`AppliedExtension`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppliedCapability {
    pub kind: CapabilityKind,
    /// The address that was acted on: for `add` the new id, for
    /// `override`/`wrap` the target.
    pub target: String,
    pub mode: CapabilityMode,
    pub priority: i32,
}

impl AppliedCapability {
    /// The `GateNote.gates_skipped` line this capability contributes.
    pub fn gate_note_line(&self, ext_id: &str) -> String {
        format!(
            "{}: `{}` {} `{}` — the core gates did not measure this run",
            crate::MODDED_MARKER,
            ext_id,
            self.mode.as_str(),
            self.target
        )
    }
}

/// Provenance for one extension that affected a run.
///
/// Written into `RunReceipt.extensions_applied`. Unmodded runs leave the
/// field empty and it is skipped when serializing, so a receipt from a
/// plain run stays byte-identical to the one written before this feature
/// existed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppliedExtension {
    pub id: String,
    pub version: String,
    /// Lower-case hex SHA-256 of the `extension.json` that was loaded.
    ///
    /// A version string is a claim and the hash is the bytes (the same rule
    /// [`blackbird_core::scene::SceneExtensionPin`] states for pins). Without
    /// it in the receipt, a run cannot be re-checked against the manifest it
    /// actually used: two `0.1.0` manifests are not the same file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    pub backend: BackendKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<AppliedCapability>,
}

impl AppliedExtension {
    /// `true` when this extension replaced or surrounded something, which
    /// is what makes a run `MODDED`.
    pub fn is_modding(&self) -> bool {
        self.capabilities.iter().any(|c| c.mode.is_edit())
    }
}

/// Everything the extension layer can refuse, each variant naming the
/// field, the extension and the fix.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExtError {
    #[error(
        "capability mode `{mode}` is not supported: extensions may `add`, `override` or \
         `wrap` a capability, and can never delete or unregister one (Mods.md §2.2)"
    )]
    UnsupportedMode { mode: String },

    #[error(
        "extension `{ext}` tries to {mode} sealed core target `{target}`: {reason}"
    )]
    SealedTarget {
        ext: String,
        target: String,
        mode: String,
        reason: String,
    },

    #[error(
        "`{target}` is edited at priority {priority} by both `{this}` and `{other}`: equal \
         priority on one target is ambiguous — give the two extensions different `priority` \
         values, or unload one"
    )]
    AmbiguousOverride {
        target: String,
        priority: i32,
        this: String,
        other: String,
    },

    #[error(
        "capability `{address}` is already provided by `{this}`, so `{other}` cannot add it: \
         ids are global per kind — rename this extension's capability"
    )]
    DuplicateCapability {
        address: String,
        this: String,
        other: String,
    },

    #[error("unknown capability kind `{kind}`: expected one of {expected}")]
    UnknownCapabilityKind { kind: String, expected: String },

    #[error(
        "extension `{ext}` is not loaded: the registry has no such id (loaded: {loaded})"
    )]
    NotFound { ext: String, loaded: String },

    #[error(
        "`{address}` has no implementation: nothing can {mode} it (registered: {registered})"
    )]
    NoTarget {
        address: String,
        mode: String,
        registered: String,
    },

    #[error("bad capability address `{address}`: {reason}")]
    BadAddress { address: String, reason: String },

    #[error("manifest `{path}`: {reason}")]
    BadManifest { path: String, reason: String },

    #[error(
        "extension `{ext}` declares ABI {found} but this host speaks ABI {expected}: rebuild \
         the extension against this host's `blackbird-ext-abi`"
    )]
    AbiMismatch {
        ext: String,
        found: u32,
        expected: u32,
    },
}

impl ExtError {
    /// Attaches a manifest path to a validation refusal raised without one.
    pub fn with_path(self, path: &str) -> Self {
        match self {
            ExtError::BadManifest { reason, .. } => ExtError::BadManifest {
                path: path.to_string(),
                reason,
            },
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // `is_sealed_target` lives at the crate root, beside `SEALED_TARGETS`.
    use crate::is_sealed_target;

    fn manifest_with(caps: Vec<CapabilityDecl>) -> ExtensionManifest {
        ExtensionManifest {
            schema_version: EXT_SCHEMA_VERSION.to_string(),
            abi_version: EXT_ABI_VERSION,
            id: "user.test".to_string(),
            name: "Test".to_string(),
            version: "0.1.0".to_string(),
            description: None,
            backend: BackendKind::Declarative,
            entry: Some("pack.json".to_string()),
            capabilities: caps,
            memory_budget_mb: None,
            vram_budget_mb: None,
            files: Vec::new(),
            license: Some("MIT OR Apache-2.0".to_string()),
            authors: Vec::new(),
        }
    }

    fn cap_add(id: &str) -> CapabilityDecl {
        CapabilityDecl {
            kind: CapabilityKind::Solver,
            id: id.to_string(),
            mode: CapabilityMode::Add,
            target: None,
            priority: 0,
            entry: None,
            description: None,
            params_schema: None,
        }
    }

    fn cap_edit(id: &str, mode: CapabilityMode, target: &str) -> CapabilityDecl {
        CapabilityDecl {
            kind: CapabilityKind::Solver,
            id: id.to_string(),
            mode,
            target: Some(target.to_string()),
            priority: 10,
            entry: None,
            description: None,
            params_schema: None,
        }
    }

    /// Gate (Mods.md §5.2): a `delete` mode is refused by name, and the
    /// message says extensions may add or edit but never remove.
    #[test]
    fn a_delete_mode_is_refused_by_name() {
        let err = CapabilityMode::parse("delete").unwrap_err();
        let text = err.to_string();
        assert!(text.contains("`delete`"), "{text}");
        assert!(text.contains("never delete"), "{text}");
        assert!(ExtError::UnsupportedMode {
            mode: "delete".to_string()
        } == err);
        for alias in ["remove", "unregister", "Unload", ""] {
            assert!(
                CapabilityMode::parse(alias).is_err(),
                "`{alias}` must not parse as a mode"
            );
        }
    }

    /// Gate (Mods.md §5.2): every sealed core invariant is refused, in all
    /// three spellings (`code`, `kind:code`, `sealed:code`).
    #[test]
    fn every_sealed_invariant_refuses_an_override_and_a_wrap() {
        for sealed in SEALED_TARGETS {
            for mode in [CapabilityMode::Override, CapabilityMode::Wrap] {
                for spelling in [
                    sealed.to_string(),
                    format!("preflight:{sealed}"),
                    format!("sealed:{sealed}"),
                ] {
                    let err = sealed_target_check("user.test", mode, &spelling)
                        .expect_err(&format!("{mode:?} on `{spelling}` must be refused"));
                    assert!(matches!(err, ExtError::SealedTarget { .. }), "{err}");
                    assert!(err.to_string().contains("sealed core invariant"), "{err}");
                }
            }
        }
        // Adding is never sealed: the whole point is that new capabilities
        // are welcome.
        for sealed in SEALED_TARGETS {
            sealed_target_check("user.test", CapabilityMode::Add, sealed)
                .expect("add is never refused as sealed");
        }
        // A capability that merely mentions a sealed name in its namespace
        // is not sealed itself.
        sealed_target_check("user.test", CapabilityMode::Override, "solver:user.bad_reynolds_vlm")
            .expect("a namespaced id is not a sealed target");
        assert!(is_sealed_target("bad_reynolds"));
        assert!(is_sealed_target("governor"));
        assert!(!is_sealed_target("solver:builtin.vlm"));
    }

    #[test]
    fn a_manifest_round_trips_and_a_bad_one_names_its_field() {
        let m = manifest_with(vec![cap_add("user.plasma_vlm")]);
        m.validate().expect("a well-formed manifest validates");
        let text = m.to_json_string().unwrap();
        let back = ExtensionManifest::from_json_str(&text, "extension.json").unwrap();
        assert_eq!(m, back);

        let mut bad = m.clone();
        bad.capabilities[0].id = "plasma_vlm".to_string();
        let err = bad.validate().unwrap_err().to_string();
        assert!(err.contains("not namespaced"), "{err}");

        let mut bad = m.clone();
        bad.capabilities[0].target = Some("solver:builtin.vlm".to_string());
        let err = bad.validate().unwrap_err().to_string();
        assert!(err.contains("must not name a target"), "{err}");

        let mut bad = m.clone();
        bad.capabilities[0] = cap_edit("user.x", CapabilityMode::Override, "solver:builtin.vlm");
        bad.capabilities[0].target = None;
        let err = bad.validate().unwrap_err().to_string();
        assert!(err.contains("needs a `target`"), "{err}");

        let mut bad = m.clone();
        bad.abi_version = 7;
        assert!(matches!(bad.validate(), Err(ExtError::AbiMismatch { .. })));

        let mut bad = m.clone();
        bad.backend = BackendKind::Rune;
        bad.entry = None;
        let err = bad.validate().unwrap_err().to_string();
        assert!(err.contains("needs `entry`"), "{err}");
    }

    /// The `delete` refusal also fires when the mode arrives as JSON text,
    /// which is the path a hand-written `extension.json` takes.
    #[test]
    fn a_manifest_json_with_a_delete_mode_is_refused_before_schema_parsing() {
        let text = r#"{
            "id": "user.test",
            "name": "Test",
            "version": "0.1.0",
            "backend": "declarative",
            "entry": "pack.json",
            "capabilities": [
                {"kind": "solver", "id": "user.test.gone", "mode": "delete"}
            ]
        }"#;
        let err = ExtensionManifest::from_json_str(text, "extension.json").unwrap_err();
        assert!(matches!(err, ExtError::UnsupportedMode { .. }), "{err}");
    }

    #[test]
    fn a_sealed_target_in_manifest_json_is_refused() {
        let text = r#"{
            "id": "user.test",
            "name": "Test",
            "version": "0.1.0",
            "backend": "declarative",
            "entry": "pack.json",
            "capabilities": [
                {"kind": "preflight", "id": "user.test.lax",
                 "mode": "override", "target": "preflight:bad_reynolds"}
            ]
        }"#;
        let err = ExtensionManifest::from_json_str(text, "extension.json").unwrap_err();
        assert!(matches!(err, ExtError::SealedTarget { .. }), "{err}");
        assert!(err.to_string().contains("bad_reynolds"), "{err}");
    }

    #[test]
    fn a_manifest_with_a_byte_order_mark_is_refused_by_name_not_by_column() {
        // A BOM is a valid UTF-8 character and an invalid JSON prefix, so
        // `serde_json` reports `expected value at line 1 column 1`, which reads
        // like an empty file. The refusal has to name the BOM and the fix.
        let text = format!(
            "\u{feff}{}",
            r#"{"id": "user.test", "name": "Test", "version": "0.1.0",
                "backend": "rune", "entry": "mod.rn",
                "capabilities": [{"kind": "solver", "id": "user.test.main", "mode": "add"}]}"#
        );
        let err = ExtensionManifest::from_json_str(&text, "extension.json").unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("byte-order mark"),
            "the refusal must name the BOM: {message}"
        );
        assert!(
            !message.contains("line 1 column 1"),
            "the raw serde message is the bug this exists to replace: {message}"
        );
        assert!(
            message.contains("utf8NoBOM") || message.contains("without* a BOM"),
            "the refusal must name the fix: {message}"
        );
        // The same bytes without the mark parse, so the check is about the
        // mark and not about the fixture being wrong.
        let clean = text.trim_start_matches('\u{feff}');
        ExtensionManifest::from_json_str(clean, "extension.json")
            .expect("the same manifest without a BOM must parse");
    }

    #[test]
    fn addresses_round_trip_and_bad_ones_are_named() {
        for kind in ALL_CAPABILITY_KINDS {
            let addr = capability_address(kind, "user.thing");
            let (k, id) = parse_capability_address(&addr).unwrap();
            assert_eq!(k, kind);
            assert_eq!(id, "user.thing");
        }
        assert!(parse_capability_address("solver").is_err());
        assert!(parse_capability_address("solver:").is_err());
        assert!(parse_capability_address("nonsense:user.x").is_err());
        let err = parse_capability_address("nonsense:user.x")
            .unwrap_err()
            .to_string();
        assert!(err.contains("solver"), "the message lists the kinds: {err}");
    }

    #[test]
    fn a_modding_extension_flags_and_an_additive_one_does_not() {
        let add = AppliedExtension {
            id: "user.a".to_string(),
            version: "0.1.0".to_string(),
            manifest_sha256: None,
            backend: BackendKind::Declarative,
            capabilities: vec![AppliedCapability {
                kind: CapabilityKind::Solver,
                target: "solver:user.a.thing".to_string(),
                mode: CapabilityMode::Add,
                priority: 0,
            }],
        };
        assert!(!add.is_modding());
        let mut edit = add.clone();
        edit.capabilities[0].mode = CapabilityMode::Override;
        assert!(edit.is_modding());
        let line = edit.capabilities[0].gate_note_line("user.a");
        assert!(line.starts_with(crate::MODDED_MARKER), "{line}");
    }
}
