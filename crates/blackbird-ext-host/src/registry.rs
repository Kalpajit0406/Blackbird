//! Discovery, capability resolution, and the load/unload lifecycle.
//!
//! # What a capability slot is
//!
//! Every capability address (`solver:builtin.vlm`, `ui_panel:user.plot`)
//! has one [`CapabilitySlot`]. A slot holds at most one *base* — the
//! first-party implementation the core and its domain crates provide — and
//! a stack of extension layers on top, ordered by
//! `(priority DESC, id ASC)`. Resolution reads the top of the stack:
//!
//! - `add` creates a slot with one layer and no base;
//! - `override` pushes a layer that answers instead of what is below it;
//! - `wrap` pushes a layer that is handed the inner answer and may
//!   transform it.
//!
//! Nothing removes a base. `unload` pops *layers*, which is how an
//! override restores the exact implementation it replaced.
//!
//! # Why there is no `delete`
//!
//! [`CapabilityMode`] has three variants and the registry has no method
//! that could unregister a base. A removal is not a permission an
//! extension can be granted; the operation does not exist in the type
//! system, in the manifest schema, or in the API surface. That is the
//! enforcement — not a flag someone could flip.
//!
//! # Determinism
//!
//! Two extensions may not edit one target at one priority: the load is
//! refused with [`ExtError::AmbiguousOverride`] naming both. Capabilities
//! resolve in `BTreeMap` order, so two hosts that load the same set of
//! manifests resolve the same way.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blackbird_core::scene::{sha256_hex, SolverChoice};
use blackbird_core::{CancelToken, CaseScene};
use blackbird_ext_abi::{
    capability_address, sealed_target_check, AppliedCapability, AppliedExtension, BackendKind,
    CapabilityKind, CapabilityMode, ExtError, ExtensionManifest,
};
use serde::{Deserialize, Serialize};

use crate::ExtHostError;

/// Deepest `wrap` chain the registry will evaluate.
///
/// A wrap asks for the answer below it, so a chain is a recursion. 8 is
/// past any real composition and stops a pathological stack from
/// consuming the native stack.
pub const MAX_WRAP_DEPTH: usize = 8;

/// Marker file beside `extension.json` that persists `ext disable`.
///
/// A process-local flag would make `blackbird ext disable user.foo` a no-op:
/// the command exits, the next process rediscovers the extension and loads it
/// again. The marker is a file so the decision belongs to the extension
/// directory, is visible in `ls`, and is undone by `ext enable` (which deletes
/// it) without editing the manifest.
pub const DISABLED_MARKER: &str = "extension.disabled";

/// How an unmodded host boots.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BootProfile {
    /// Boot Core and load every discovered extension. Zero friction: the
    /// first-party set and any mod in an extension directory are live.
    #[default]
    Standard,
    /// Core only (`--profile core`): discover nothing, load nothing.
    CoreOnly,
    /// Only the named extensions (`--ext a,b`).
    Selective(Vec<String>),
    /// Load nothing at boot; load what a scene names when it is run
    /// (`--profile auto`).
    SceneAuto,
}

impl BootProfile {
    pub fn as_str(&self) -> String {
        match self {
            BootProfile::Standard => "standard".to_string(),
            BootProfile::CoreOnly => "core".to_string(),
            BootProfile::Selective(ids) => format!("selective({})", ids.join(",")),
            BootProfile::SceneAuto => "auto".to_string(),
        }
    }

    /// Reads `--profile` and `--ext` into one profile.
    ///
    /// `--profile core` with `--ext a` is refused rather than resolved by
    /// precedence: they ask for opposite things, and silently honouring one
    /// would make the host's boot different from what the command line
    /// said.
    pub fn from_flags(profile: Option<&str>, ext: &[String]) -> Result<Self, ExtHostError> {
        let named: Vec<String> = ext
            .iter()
            .flat_map(|s| s.split(','))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let chosen = match profile {
            None => None,
            Some(p) => Some(match p.trim() {
                "standard" => BootProfile::Standard,
                "core" => BootProfile::CoreOnly,
                "auto" => BootProfile::SceneAuto,
                other => {
                    return Err(ExtHostError::BadProfile {
                        given: other.to_string(),
                        remedy: "use `standard` (default), `core`, or `auto`".to_string(),
                    })
                }
            }),
        };
        match (chosen, named.is_empty()) {
            (None, true) => Ok(BootProfile::Standard),
            (None, false) => Ok(BootProfile::Selective(named)),
            (Some(p), true) => Ok(p),
            (Some(BootProfile::CoreOnly), false) => Err(ExtHostError::BadProfile {
                given: "core".to_string(),
                remedy: format!(
                    "`--profile core` loads nothing, so it cannot be combined with `--ext {}`; \
                     use `--ext {}` on its own (which loads only those), or `--profile standard`",
                    named.join(","),
                    named.join(",")
                ),
            }),
            (Some(BootProfile::SceneAuto), false) => Ok(BootProfile::Selective(named)),
            (Some(BootProfile::Standard), false) => Ok(BootProfile::Selective(named)),
            (Some(BootProfile::Selective(mut a)), false) => {
                a.extend(named);
                Ok(BootProfile::Selective(a))
            }
        }
    }
}

/// Where extensions are looked for, in the order they are read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryRoot {
    /// Human name for the root, shown by `ext list`.
    pub label: String,
    pub path: PathBuf,
}

/// Load state of one discovered extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtensionState {
    /// Found on disk, manifest valid, not running.
    Discovered,
    /// Running: its capabilities are installed.
    Loaded,
    /// Found but deliberately not loaded (`ext disable`).
    Disabled,
}

impl ExtensionState {
    pub fn as_str(&self) -> &'static str {
        match self {
            ExtensionState::Discovered => "discovered",
            ExtensionState::Loaded => "loaded",
            ExtensionState::Disabled => "disabled",
        }
    }
}

/// One layer on a capability slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerEntry {
    pub ext_id: String,
    pub ext_version: String,
    pub backend: BackendKind,
    /// Address this layer answers at.
    pub address: String,
    /// The extension's own id for the capability (`user.my_mod.wrap_vlm`).
    pub decl_id: String,
    pub mode: CapabilityMode,
    pub priority: i32,
    pub entry: Option<String>,
}

impl LayerEntry {
    fn sort_key(&self) -> (std::cmp::Reverse<i32>, &str) {
        (std::cmp::Reverse(self.priority), self.ext_id.as_str())
    }
}

/// One address's resolution stack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilitySlot {
    pub address: String,
    pub kind: CapabilityKind,
    /// The first-party implementation is present underneath the layers.
    /// `false` means the slot was created by an `add` and disappears when
    /// its creating extension unloads.
    pub base_builtin: bool,
    /// Sorted `(priority DESC, id ASC)`; index 0 is what a call resolves to.
    pub layers: Vec<LayerEntry>,
}

impl CapabilitySlot {
    /// The layer a call resolves to, if any.
    pub fn active(&self) -> Option<&LayerEntry> {
        self.layers.first()
    }

    /// True when a layer replaces or surrounds the base.
    pub fn is_edited(&self) -> bool {
        self.layers.iter().any(|l| l.mode.is_edit())
    }
}

/// What a host must provide to an extension during a call.
pub struct InvokeContext<'a> {
    pub extension_id: &'a str,
    pub capability: &'a str,
    pub cancel: &'a CancelToken,
    /// VRAM this extension may ask for, from its manifest or the default.
    pub vram_limit_bytes: u64,
    /// Lines the extension logged during this call.
    pub logs: Vec<String>,
}

impl InvokeContext<'_> {
    pub fn log(&mut self, line: impl Into<String>) {
        self.logs.push(line.into());
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }
}

/// A loaded extension's runtime.
///
/// One implementation per backend. `invoke` answers a capability by its
/// extension-local id (`user.my_mod.thing`) or by its full address; a
/// backend that does not implement the requested capability says so
/// rather than answering with an empty object.
pub trait ExtensionBackend: Send {
    fn backend_kind(&self) -> BackendKind;

    fn invoke(
        &mut self,
        capability: &str,
        args_json: &[u8],
        ctx: &mut InvokeContext<'_>,
    ) -> Result<Vec<u8>, ExtHostError>;

    /// Resident bytes this backend reports, for the manager's RAM column.
    fn memory_bytes(&self) -> u64 {
        0
    }

    /// GPU bytes this backend has been granted, for the VRAM column.
    ///
    /// Only a persistent GPU allocation counts. None of the current backends
    /// keeps one: a declarative pack's kernel is dispatched through
    /// `blackbird-gpu::kernel` per call and reports `bytes_allocated` in that
    /// call's answer, which is released when the dispatch returns.
    fn vram_bytes(&self) -> u64 {
        0
    }

    /// Shadow-copy files this backend holds (the native loader maps a
    /// per-generation copy of the `.dll`). The registry records these on the
    /// entry so `ext inspect` names them and `unload` removes them even if a
    /// backend's own `Drop` missed one.
    fn shadow_files(&self) -> Vec<PathBuf> {
        Vec::new()
    }

    /// Releases everything. Called before a library unloads or a child is
    /// killed.
    fn shutdown(&mut self) {}
}

/// One discovered extension.
pub struct ExtensionEntry {
    pub manifest: ExtensionManifest,
    /// Directory holding `extension.json`.
    pub dir: PathBuf,
    /// Lower-case hex SHA-256 of the `extension.json` bytes.
    pub manifest_sha256: String,
    pub state: ExtensionState,
    pub root_label: String,
    /// Set when an earlier root already claimed this id.
    pub shadowed_by: Option<String>,
    /// Copy of a native module, when one was taken for hot reload.
    pub shadow_files: Vec<PathBuf>,
    backend: Option<Box<dyn ExtensionBackend>>,
    pub last_error: Option<String>,
}

impl ExtensionEntry {
    pub fn is_loaded(&self) -> bool {
        self.state == ExtensionState::Loaded
    }
}

/// Callable first-party implementation, installed by a domain crate.
pub type BuiltinInvoker = Box<dyn Fn(&str, &[u8]) -> Result<Vec<u8>, ExtHostError> + Send + Sync>;

// A backend's own state is not printable in any useful way — an interpreter
// store, a mapped library, a live child. What a panic message needs is which
// backend and (via the entry) which extension, so that is what this prints.
impl std::fmt::Debug for dyn ExtensionBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ExtensionBackend({})", self.backend_kind().as_str())
    }
}

/// The registry: every discovered extension, every capability slot.
pub struct ExtensionRegistry {
    project_root: PathBuf,
    cache_dir: PathBuf,
    roots: Vec<DiscoveryRoot>,
    profile: BootProfile,
    entries: BTreeMap<String, ExtensionEntry>,
    slots: BTreeMap<String, CapabilitySlot>,
    /// Manifests that failed to parse, with the reason. Kept so
    /// `ext list` can say "3 found, 1 refused" instead of silently
    /// counting two.
    rejected: Vec<(PathBuf, String)>,
    builtin_invoker: Option<BuiltinInvoker>,
    generation: u64,
}

/// What `boot` did, for a caller's JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootReport {
    pub profile: String,
    pub discovered: usize,
    pub loaded: Vec<String>,
    pub refused: Vec<FailureRecord>,
    pub rejected_manifests: Vec<FailureRecord>,
    pub modded: bool,
    /// The WASM engine this process runs, as [`crate::wasm_engine_note`]
    /// words it.
    ///
    /// A `.wasm` mod's answer depends on the engine, so which one ran belongs
    /// in the boot record beside the profile. Defaulted on deserialize so a
    /// report written before this field existed still parses.
    #[serde(default)]
    pub wasm_engine: String,
}

/// One refusal, with the path or id that caused it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureRecord {
    pub id: String,
    pub reason: String,
}

/// One row of `ext list`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtensionSummary {
    pub id: String,
    pub name: String,
    pub version: String,
    pub backend: BackendKind,
    pub state: ExtensionState,
    pub root: String,
    pub dir: String,
    pub capabilities: Vec<String>,
    pub edits: Vec<String>,
    pub shadowed_by: Option<String>,
    pub last_error: Option<String>,
    pub pinned: bool,
    /// Resident bytes the backend reports for this extension.
    ///
    /// `0` when the extension is not loaded, and for backends that cannot
    /// measure their own footprint. The manager shows this as RAM; it is not
    /// a governor budget (the per-extension GPU allowance is `vram_bytes`).
    #[serde(default)]
    pub memory_bytes: u64,
    /// GPU bytes this extension has been granted by the governor.
    #[serde(default)]
    pub vram_bytes: u64,
}

/// One `mcp_tool` capability a loaded extension offers, under the name an MCP
/// client sees: `ext.<mod_id>.<tool>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolBinding {
    /// The name advertised by `tools/list` and accepted by `tools/call`.
    pub tool_name: String,
    /// The capability address the host invokes.
    pub address: String,
    /// The declaring extension.
    pub extension: String,
    pub description: Option<String>,
    /// JSON Schema for the arguments, when the manifest declared one.
    pub params_schema: Option<serde_json::Value>,
}

/// Everything `ext inspect` shows for one extension.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtensionDetail {
    pub summary: ExtensionSummary,
    pub manifest: ExtensionManifest,
    pub manifest_sha256: String,
    pub slots: Vec<CapabilitySlot>,
    pub shadow_files: Vec<String>,
}

impl ExtensionRegistry {
    /// A registry for `project_root` with the standard discovery roots.
    ///
    /// Root order is the resolution order: a workspace `extensions/`
    /// directory, then the user's `~/.blackbird/extensions`, then the
    /// project's `.blackbird/extensions`. The first root that declares an
    /// id wins and the later one is recorded as shadowed, so a stray copy
    /// in the wrong place is visible instead of silently winning.
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        let project_root = project_root.into();
        let cache_dir = project_root.join(".blackbird").join("cache");
        let mut roots = Vec::new();
        roots.push(DiscoveryRoot {
            label: "repo".to_string(),
            path: project_root.join("extensions"),
        });
        if let Some(home) = user_home() {
            roots.push(DiscoveryRoot {
                label: "user".to_string(),
                path: home.join(".blackbird").join("extensions"),
            });
        }
        roots.push(DiscoveryRoot {
            label: "project".to_string(),
            path: project_root.join(".blackbird").join("extensions"),
        });
        let registry = Self {
            project_root,
            cache_dir,
            roots,
            profile: BootProfile::Standard,
            entries: BTreeMap::new(),
            slots: BTreeMap::new(),
            rejected: Vec::new(),
            builtin_invoker: None,
            generation: 1,
        };
        // `builtins` is on by default. A `core-only` build turns it off, which
        // is what `Mods.md` §5 gate 4 asks for: a binary with no first-party
        // slot table, which must still load a `.dll` and a `.rn` mod, solve,
        // unload and return to zero. The shadowing keeps the `mut` honest in
        // both configurations instead of warning in one.
        #[cfg(feature = "builtins")]
        let registry = {
            let mut registry = registry;
            registry.register_builtin_capabilities();
            registry
        };
        registry
    }

    /// A registry with **no** first-party capability slots.
    ///
    /// This is what a `core-only` build gets: discovery, the five backends,
    /// boot profiles and every lifecycle call work exactly as they do in a
    /// full build, but there is no `solver:builtin.vlm` for a mod to override.
    /// The reason to have it is measured rather than stylistic: a build with
    /// no domain slots is the microkernel on its own, and a mod still loads,
    /// runs and unloads against it. What it cannot do is edit a first-party
    /// capability it was never told about, which is the honest answer.
    pub fn new_core_only(project_root: impl Into<PathBuf>) -> Self {
        let mut registry = Self::new(project_root);
        registry.slots.clear();
        registry
    }

    pub fn project_root(&self) -> &Path {
        &self.project_root
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    pub fn roots(&self) -> &[DiscoveryRoot] {
        &self.roots
    }

    /// Appends a `--ext-dir` root after the standard ones.
    pub fn add_root(&mut self, label: impl Into<String>, path: impl Into<PathBuf>) {
        self.roots.push(DiscoveryRoot {
            label: label.into(),
            path: path.into(),
        });
    }

    pub fn set_profile(&mut self, profile: BootProfile) {
        self.profile = profile;
    }

    pub fn profile(&self) -> &BootProfile {
        &self.profile
    }

    /// Installs the first-party invoker, so a `wrap` has something to wrap.
    pub fn set_builtin_invoker(&mut self, invoker: BuiltinInvoker) {
        self.builtin_invoker = Some(invoker);
    }

    /// Adds one first-party capability slot.
    ///
    /// A slot is *not* an implementation: `blackbird-solvers` and the other
    /// domain crates answer their own capabilities on the zero-overhead path,
    /// and a [`BuiltinInvoker`] is installed when a `wrap` needs to call one.
    /// The slot exists so an `override`/`wrap` has a name to attach to and so
    /// `ext list` can show what a mod may edit.
    fn add_builtin_slot(&mut self, kind: CapabilityKind, id: &str) {
        let address = capability_address(kind, id);
        self.slots.insert(
            address.clone(),
            CapabilitySlot {
                address,
                kind,
                base_builtin: true,
                layers: Vec::new(),
            },
        );
    }

    /// The whole first-party capability table.
    ///
    /// Each group names the crate that owns the concept. They are separate
    /// methods (not one list) so a build can register a subset: the adapter
    /// Cargo features `builtin-*` wire to these, and a `core-only` build
    /// registers none of them and is left with a microkernel that still loads
    /// and runs a mod, but has no first-party slot for one to wrap.
    pub fn register_builtin_capabilities(&mut self) {
        self.register_builtin_core();
        self.register_builtin_solvers();
        self.register_builtin_cad();
        self.register_builtin_mesh();
        self.register_builtin_live();
        self.register_builtin_gpu();
        self.register_builtin_data();
        self.register_builtin_assets();
        self.register_builtin_verify();
        self.register_builtin_vcs();
    }

    /// `blackbird-core`: the preflight checker, the scene codec, and the two
    /// view hooks the viewport and the workbench answer.
    pub fn register_builtin_core(&mut self) {
        self.add_builtin_slot(CapabilityKind::Preflight, "builtin.core");
        self.add_builtin_slot(CapabilityKind::SceneCodec, "builtin.scene_json");
        self.add_builtin_slot(CapabilityKind::UiPanel, "builtin.workbench");
        self.add_builtin_slot(CapabilityKind::ViewportOverlay, "builtin.flow");
    }

    /// `blackbird-solvers`: every CPU solver, every sub-solver closure hook,
    /// and the RANS/LBM proofs.
    pub fn register_builtin_solvers(&mut self) {
        for id in [
            "builtin.panel_2d",
            "builtin.vlm",
            "builtin.propwash",
            "builtin.unsteady",
            "builtin.rans",
            "builtin.unstructured_rans",
            "builtin.lbm_cpu",
            "builtin.lbm_gpu",
            "builtin.rigid",
            "builtin.structures",
            "builtin.cht",
            "builtin.acoustics",
        ] {
            self.add_builtin_slot(CapabilityKind::Solver, id);
        }
        // One slot per typed hook trait. A mod edits physics inside a solver
        // without replacing the solver, so the receipt can still name which
        // solver ran and which closure was replaced.
        for id in [
            "builtin.ibl_transition",
            "builtin.post_stall",
            "builtin.station_incidence",
            "builtin.wake_velocity",
            "builtin.turbulence_closure",
            "builtin.wall_law",
            "builtin.device_stamp",
        ] {
            self.add_builtin_slot(CapabilityKind::SolverClosure, id);
        }
    }

    /// `blackbird-cad`: the parametric bodies.
    pub fn register_builtin_cad(&mut self) {
        for id in ["builtin.wing", "builtin.fuselage", "builtin.nacelle"] {
            self.add_builtin_slot(CapabilityKind::CadBuilder, id);
        }
    }

    /// `blackbird-cad`: the mesh readers. Every one of them answers the same
    /// validation, so an importer mod is held to `validate_mesh` in the same
    /// place the built-in readers are.
    pub fn register_builtin_mesh(&mut self) {
        for id in [
            "builtin.stl",
            "builtin.ply",
            "builtin.obj",
            "builtin.3mf",
            "builtin.step",
        ] {
            self.add_builtin_slot(CapabilityKind::MeshImporter, id);
        }
    }

    /// `blackbird-live`: the time-marching steppers.
    pub fn register_builtin_live(&mut self) {
        for id in [
            "builtin.poiseuille",
            "builtin.cylinder",
            "builtin.uvlm_wing",
            "builtin.newmark_cantilever",
            "builtin.paris_crack",
            "builtin.miner_fatigue",
            "builtin.pod_rom",
        ] {
            self.add_builtin_slot(CapabilityKind::LiveStepper, id);
        }
    }

    /// `blackbird-gpu`: the D3Q19 kernel.
    pub fn register_builtin_gpu(&mut self) {
        self.add_builtin_slot(CapabilityKind::GpuKernel, "builtin.lbm_d3q19");
    }

    /// `blackbird-data`: the frozen connectors.
    pub fn register_builtin_data(&mut self) {
        for id in ["builtin.open_meteo", "builtin.metar"] {
            self.add_builtin_slot(CapabilityKind::DataConnector, id);
        }
    }

    /// `materials/` and `cases/reference/`: the asset packs.
    pub fn register_builtin_assets(&mut self) {
        for id in ["builtin.materials", "builtin.reference"] {
            self.add_builtin_slot(CapabilityKind::AssetPack, id);
        }
    }

    /// The `blackbird verify` gates. A mod's `verify_gate` capability is
    /// listed beside these and never inside them: the core gates stay
    /// isolated, so a mod cannot pass itself.
    pub fn register_builtin_verify(&mut self) {
        for id in [
            "builtin.canonical",
            "builtin.airfoil",
            "builtin.scene",
            "builtin.structures",
            "builtin.live",
            "builtin.tier",
            "builtin.gpu_lbm_bench",
            "builtin.demo",
            "builtin.reference_library",
            "builtin.rigid_verify",
        ] {
            self.add_builtin_slot(CapabilityKind::VerifyGate, id);
        }
    }
    /// `blackbird-vcs`: the versioning operations. An extension may add a
    /// diff renderer or wrap a commit (for example to run verify before
    /// committing). `builtin.integrity` is sealed: every object read
    /// verifies SHA-256 and `fsck` walks all refs, so an override or wrap
    /// of the hash check is refused at discovery (`SEALED_TARGETS`).
    pub fn register_builtin_vcs(&mut self) {
        for id in ["builtin.diff_renderer", "builtin.commit"] {
            self.add_builtin_slot(CapabilityKind::Vcs, id);
        }
        self.add_builtin_slot(CapabilityKind::Vcs, "builtin.integrity");
    }

    /// Reads every root and records what it finds.
    ///
    /// A manifest that does not parse is recorded in `rejected` and logged,
    /// never silently skipped: "found 3, refused 1" is a different world
    /// from "found 2".
    pub fn discover(&mut self) -> Vec<String> {
        let roots = self.roots.clone();
        for root in &roots {
            self.discover_in(root);
        }
        self.entries
            .values()
            .filter(|e| e.state == ExtensionState::Discovered)
            .map(|e| e.manifest.id.clone())
            .collect()
    }

    fn discover_in(&mut self, root: &DiscoveryRoot) {
        let Ok(read) = std::fs::read_dir(&root.path) else {
            return;
        };
        let mut dirs: Vec<PathBuf> = read
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        for dir in dirs {
            let manifest_path = dir.join("extension.json");
            if !manifest_path.is_file() {
                continue;
            }
            let raw = match crate::read_manifest_bytes(&manifest_path) {
                Ok(bytes) => bytes,
                Err(e) => {
                    self.rejected.push((manifest_path.clone(), e.to_string()));
                    continue;
                }
            };
            // The bytes are read here (the digest is taken over them), so the
            // decode is here too — but through the shared `decode_text`, which
            // refuses a non-UTF-8 file *and* a UTF-16 one without a BOM by
            // name. Rolling the check locally is how `ext list` came to say
            // only "extension.json is not valid UTF-8".
            let text = match crate::decode_text(&manifest_path, &raw) {
                Ok(t) => t,
                Err(e) => {
                    self.rejected.push((manifest_path.clone(), e.to_string()));
                    continue;
                }
            };
            let manifest =
                match ExtensionManifest::from_json_str(&text, &manifest_path.display().to_string())
                {
                    Ok(m) => m,
                    Err(e) => {
                        tracing::warn!(path = %manifest_path.display(), "extension refused: {e}");
                        self.rejected.push((manifest_path.clone(), e.to_string()));
                        continue;
                    }
                };
            let id = manifest.id.clone();
            let digest = sha256_hex(&raw);
            // `ext disable` writes this marker; discovery is the only place
            // that reads it, so every adapter (CLI, daemon, MCP, UI) agrees
            // on what "disabled" means.
            let disabled = dir.join(DISABLED_MARKER).is_file();
            if let Some(existing) = self.entries.get_mut(&id) {
                existing.shadowed_by = Some(format!(
                    "{}:{}",
                    root.label,
                    dir.display()
                ));
                tracing::warn!(
                    id = %id,
                    "extension id is already declared by {}; ignoring {}",
                    existing.root_label,
                    dir.display()
                );
                continue;
            }
            self.entries.insert(
                id,
                ExtensionEntry {
                    manifest,
                    dir,
                    manifest_sha256: digest,
                    state: if disabled {
                        ExtensionState::Disabled
                    } else {
                        ExtensionState::Discovered
                    },
                    root_label: root.label.clone(),
                    shadowed_by: None,
                    shadow_files: Vec::new(),
                    backend: None,
                    last_error: None,
                },
            );
        }
    }

    /// Applies the boot profile.
    pub fn boot(&mut self) -> Result<BootReport, ExtHostError> {
        let discovered = self.discover();
        let mut loaded = Vec::new();
        let mut refused = Vec::new();
        let profile = self.profile.clone();
        match &profile {
            BootProfile::CoreOnly => {}
            BootProfile::Standard => {
                for id in discovered {
                    portable_load(self, &id, &mut loaded, &mut refused);
                }
            }
            BootProfile::Selective(ids) => {
                for id in ids {
                    if !self.entries.contains_key(id) {
                        return Err(ExtHostError::UnknownExtension {
                            id: id.clone(),
                            remedy: format!(
                                "`--ext {id}` names an extension that discovery did not find; \
                                 `blackbird ext list` shows what is available and which roots \
                                 were searched"
                            ),
                        });
                    }
                    portable_load(self, id, &mut loaded, &mut refused);
                }
            }
            BootProfile::SceneAuto => {}
        }
        Ok(BootReport {
            profile: profile.as_str(),
            discovered: self.entries.len(),
            loaded,
            refused,
            rejected_manifests: self
                .rejected
                .iter()
                .map(|(p, r)| FailureRecord {
                    id: p.display().to_string(),
                    reason: r.clone(),
                })
                .collect(),
            modded: self.has_edits(),
            wasm_engine: crate::wasm_engine_note().to_string(),
        })
    }

    /// `--profile auto`: load what this scene needs, just in time.
    pub fn ensure_for_scene(&mut self, scene: &CaseScene) -> Result<(), ExtHostError> {
        if self.profile != BootProfile::SceneAuto {
            return Ok(());
        }
        let mut wanted: Vec<String> = scene.extensions.iter().map(|p| p.id.clone()).collect();
        if let SolverChoice::Extension { extension, .. } = &scene.solver {
            wanted.push(extension.clone());
        }
        wanted.sort();
        wanted.dedup();
        for id in wanted {
            if self.entries.get(&id).map(|e| e.is_loaded()).unwrap_or(false) {
                continue;
            }
            self.load(&id)?;
        }
        Ok(())
    }

    /// Refuses a scene whose pins this registry cannot satisfy.
    ///
    /// A pin is a claim about how a case was measured. Running the case
    /// with a different extension — or with none — produces numbers that
    /// look the same and mean something else, so it is refused.
    pub fn check_pins(&self, scene: &CaseScene) -> Result<(), ExtHostError> {
        for pin in &scene.extensions {
            let Some(entry) = self.entries.get(&pin.id) else {
                return Err(ExtHostError::Pin {
                    id: pin.id.clone(),
                    reason: format!(
                        "the scene pins this extension but discovery did not find it (roots: {})",
                        self.roots
                            .iter()
                            .map(|r| r.path.display().to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                });
            };
            if !entry.is_loaded() {
                return Err(ExtHostError::Pin {
                    id: pin.id.clone(),
                    reason: format!(
                        "the scene pins this extension and it is `{}`, so this run would produce \
                         different numbers under the same name: load it (`blackbird ext load \
                         {}`) or remove the pin from the scene",
                        entry.state.as_str(),
                        pin.id
                    ),
                });
            }
            if let Some(v) = &pin.version {
                if v != &entry.manifest.version {
                    return Err(ExtHostError::Pin {
                        id: pin.id.clone(),
                        reason: format!(
                            "the scene pins version {v} but {} is loaded; load that version, or \
                             update the pin once the case is re-measured",
                            entry.manifest.version
                        ),
                    });
                }
            }
            if let Some(h) = &pin.manifest_sha256 {
                let h = h.to_ascii_lowercase();
                if h != entry.manifest_sha256 {
                    return Err(ExtHostError::Pin {
                        id: pin.id.clone(),
                        reason: format!(
                            "the pinned manifest hash {h} does not match the loaded \
                             `extension.json` ({}); the extension changed under the pin",
                            entry.manifest_sha256
                        ),
                    });
                }
            }
            if let Some(cap) = &pin.capability {
                let provided = entry
                    .manifest
                    .capabilities
                    .iter()
                    .any(|c| &c.id == cap || &c.address() == cap);
                if !provided {
                    return Err(ExtHostError::Pin {
                        id: pin.id.clone(),
                        reason: format!(
                            "the scene pins capability `{cap}` but {} does not declare it \
                             (declared: {})",
                            pin.id,
                            entry
                                .manifest
                                .capabilities
                                .iter()
                                .map(|c| c.id.clone())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Re-reads `extension.json` from disk into the discovered entry.
    ///
    /// Discovery caches the parsed manifest, but a rebuild rewrites both the
    /// artefact and its `files[]` pin. Checking the fresh bytes against the
    /// *old* digest would make a hot reload refuse itself, so `load` (and
    /// therefore `reload`) takes the manifest from disk first. A manifest that
    /// no longer parses, fails validation, or names a different id is refused
    /// and leaves the entry as it was.
    fn refresh_manifest(&mut self, id: &str) -> Result<(), ExtHostError> {
        let dir = match self.entries.get(id) {
            Some(entry) => entry.dir.clone(),
            None => return Err(self.unknown_extension(id)),
        };
        let manifest_path = dir.join("extension.json");
        let raw = crate::read_manifest_bytes(&manifest_path)?;
        let text = crate::decode_text(&manifest_path, &raw)?;
        let manifest =
            ExtensionManifest::from_json_str(&text, &manifest_path.display().to_string())?;
        let digest = sha256_hex(&raw);
        let disabled = dir.join(DISABLED_MARKER).is_file();
        let entry = self.entries.get_mut(id).expect("checked above");
        if manifest.id != entry.manifest.id {
            return Err(ExtHostError::BadState {
                id: id.to_string(),
                state: "renamed in extension.json".to_string(),
                remedy: format!(
                    "the manifest in {} now declares id `{}`; discovery keys entries by id, so \
                     restart (or rescan) rather than reloading it under the old name",
                    manifest_path.display(),
                    manifest.id
                ),
            });
        }
        let was_loaded = entry.is_loaded();
        entry.manifest = manifest;
        entry.manifest_sha256 = digest;
        entry.state = if disabled {
            ExtensionState::Disabled
        } else if was_loaded {
            ExtensionState::Loaded
        } else {
            ExtensionState::Discovered
        };
        Ok(())
    }

    /// Runs the whole install for one extension: validate, plan, apply.
    pub fn load(&mut self, id: &str) -> Result<(), ExtHostError> {
        let loaded = match self.entries.get(id) {
            Some(entry) => entry.is_loaded(),
            None => return Err(self.unknown_extension(id)),
        };
        if loaded {
            return Ok(());
        }
        // Take the manifest from disk before checking state or pins: a rebuild
        // rewrote the pin, and the entry's cached copy would compare the new
        // bytes against the old digest.
        self.refresh_manifest(id)?;
        let entry = self.entries.get(id).expect("checked above");
        if entry.state == ExtensionState::Disabled {
            return Err(ExtHostError::BadState {
                id: id.to_string(),
                state: "disabled".to_string(),
                remedy: format!("run `blackbird ext enable {id}` first"),
            });
        }
        let manifest = entry.manifest.clone();
        manifest.validate()?;
        // A `files[]` pin says *these bytes* answer this capability. It is
        // checked here, on every load, because a pin that is only checked at
        // build time is a comment: the module on disk is what gets mapped.
        verify_file_pins(&manifest, &entry.dir)?;
        // Plan first, so a refusal leaves the registry untouched: a partly
        // installed extension is worse than one that never loaded.
        let plan = self.plan_install(&manifest)?;
        let backend = crate::create_backend(&manifest, &self.entries[id].dir, &self.cache_dir)?;
        let shadow_files = backend.shadow_files();

        self.generation += 1;
        let generation = self.generation;
        let ext_id = manifest.id.clone();
        let ext_version = manifest.version.clone();
        for planned in plan {
            let layer = LayerEntry {
                ext_id: ext_id.clone(),
                ext_version: ext_version.clone(),
                backend: manifest.backend,
                address: planned.address.clone(),
                decl_id: planned.decl_id.clone(),
                mode: planned.mode,
                priority: planned.priority,
                entry: planned.entry.clone(),
            };
            let slot = self.slots.entry(planned.address.clone()).or_insert_with(|| {
                CapabilitySlot {
                    address: planned.address.clone(),
                    kind: planned.kind,
                    base_builtin: false,
                    layers: Vec::new(),
                }
            });
            slot.layers.push(layer);
            slot.layers.sort_by(|a, b| a.sort_key().cmp(&b.sort_key()));
        }

        let entry = self.entries.get_mut(&ext_id).expect("checked above");
        entry.backend = Some(backend);
        entry.shadow_files = shadow_files;
        entry.state = ExtensionState::Loaded;
        entry.last_error = None;
        tracing::info!(id = %ext_id, generation, "extension loaded");
        Ok(())
    }

    /// Pops every layer this extension holds and drops its runtime.
    ///
    /// The base implementation becomes active again immediately: this is
    /// how an override restores the exact numbers it replaced.
    pub fn unload(&mut self, id: &str) -> Result<(), ExtHostError> {
        if !self.entries.contains_key(id) {
            return Err(self.unknown_extension(id));
        }
        let entry = self.entries.get_mut(id).expect("checked above");
        if entry.state != ExtensionState::Loaded {
            return Err(ExtHostError::BadState {
                id: id.to_string(),
                state: entry.state.as_str().to_string(),
                remedy: format!("`{id}` is not running, so there is nothing to unload"),
            });
        }
        if let Some(mut backend) = entry.backend.take() {
            backend.shutdown();
        }
        for path in std::mem::take(&mut entry.shadow_files) {
            let _ = std::fs::remove_file(&path);
        }
        entry.state = ExtensionState::Discovered;
        self.generation += 1;

        let mut empty: Vec<String> = Vec::new();
        for (address, slot) in self.slots.iter_mut() {
            slot.layers.retain(|l| l.ext_id != id);
            if slot.layers.is_empty() && !slot.base_builtin {
                empty.push(address.clone());
            }
        }
        for address in empty {
            self.slots.remove(&address);
        }
        tracing::info!(id = %id, "extension unloaded");
        Ok(())
    }

    /// `unload` then `load`, as one step, for hot reload.
    ///
    /// The manifest is re-read, validated and its `files[]` pins checked
    /// **before** the unload. `reload` exists for a rebuilt artefact, and a
    /// rebuild is exactly when the manifest or a pinned module is most likely
    /// to be broken; unloading first would cost the caller the mod that is
    /// currently working, which is the same fault as a partly installed
    /// extension. A pinned `.rn` edited by hand is refused here naming both
    /// digests and leaves the loaded module answering.
    pub fn reload(&mut self, id: &str) -> Result<(), ExtHostError> {
        self.refresh_manifest(id)?;
        let entry = self.entries.get(id).expect("refresh_manifest checked the id");
        let manifest = entry.manifest.clone();
        manifest.validate()?;
        verify_file_pins(&manifest, &entry.dir)?;
        if self.entries.get(id).map(|e| e.is_loaded()).unwrap_or(false) {
            self.unload(id)?;
        }
        self.load(id)
    }

    pub fn enable(&mut self, id: &str) -> Result<(), ExtHostError> {
        if !self.entries.contains_key(id) {
            return Err(self.unknown_extension(id));
        }
        let entry = self.entries.get_mut(id).expect("checked above");
        // Remove the marker rather than only flipping the flag: the next
        // process rediscovers from disk and must see the same state.
        let marker = entry.dir.join(DISABLED_MARKER);
        if marker.is_file() {
            std::fs::remove_file(&marker).map_err(|e| ExtHostError::io(&marker, e))?;
        }
        if entry.state == ExtensionState::Disabled {
            entry.state = ExtensionState::Discovered;
        }
        Ok(())
    }

    pub fn disable(&mut self, id: &str) -> Result<(), ExtHostError> {
        if self.entries.get(id).map(|e| e.is_loaded()).unwrap_or(false) {
            self.unload(id)?;
        }
        if !self.entries.contains_key(id) {
            return Err(self.unknown_extension(id));
        }
        let entry = self.entries.get_mut(id).expect("checked above");
        let marker = entry.dir.join(DISABLED_MARKER);
        // The marker names why, so a directory listing explains itself and a
        // reader does not mistake it for a corrupt extension.
        std::fs::write(
            &marker,
            format!(
                "disabled by `blackbird ext disable {id}`; re-enable with \
                 `blackbird ext enable {id}` (deleting this file also works)\n"
            ),
        )
        .map_err(|e| ExtHostError::io(&marker, e))?;
        entry.state = ExtensionState::Disabled;
        Ok(())
    }

    /// Checks one manifest against the current slots without touching them.
    fn plan_install(&self, manifest: &ExtensionManifest) -> Result<Vec<Planned>, ExtHostError> {
        let mut planned: Vec<Planned> = Vec::new();
        for (index, decl) in manifest.capabilities.iter().enumerate() {
            decl.validate(&manifest.id, index)?;
            let address = match (&decl.mode, &decl.target) {
                (CapabilityMode::Add, None) => decl.address(),
                (_, Some(target)) => target.clone(),
                (_, None) => {
                    // `validate` already refused this; keeping the match
                    // total without an `unreachable!`.
                    continue;
                }
            };
            if planned.iter().any(|p| p.address == address) {
                return Err(ExtError::DuplicateCapability {
                    address,
                    this: manifest.id.clone(),
                    other: manifest.id.clone(),
                }
                .into());
            }
            sealed_target_check(&manifest.id, decl.mode, &address)?;
            match decl.mode {
                CapabilityMode::Add => {
                    if let Some(slot) = self.slots.get(&address) {
                        let owner = slot
                            .layers
                            .first()
                            .map(|l| l.ext_id.clone())
                            .unwrap_or_else(|| "the core".to_string());
                        return Err(ExtError::DuplicateCapability {
                            address,
                            this: owner,
                            other: manifest.id.clone(),
                        }
                        .into());
                    }
                }
                CapabilityMode::Override | CapabilityMode::Wrap => {
                    let Some(slot) = self.slots.get(&address) else {
                        return Err(ExtError::NoTarget {
                            address,
                            mode: decl.mode.as_str().to_string(),
                            registered: self
                                .slots
                                .keys()
                                .filter(|a| a.starts_with(&format!("{}:", decl.kind.as_str())))
                                .cloned()
                                .collect::<Vec<_>>()
                                .join(", "),
                        }
                        .into());
                    };
                    if slot.kind != decl.kind {
                        return Err(ExtError::BadAddress {
                            address: address.clone(),
                            reason: format!(
                                "the declaration says kind `{}` but `{address}` is a `{}` \
                                 capability",
                                decl.kind.as_str(),
                                slot.kind.as_str()
                            ),
                        }
                        .into());
                    }
                    if let Some(other) = slot.layers.iter().find(|l| l.priority == decl.priority) {
                        return Err(ExtError::AmbiguousOverride {
                            target: address,
                            priority: decl.priority,
                            this: other.ext_id.clone(),
                            other: manifest.id.clone(),
                        }
                        .into());
                    }
                }
            }
            planned.push(Planned {
                address,
                kind: decl.kind,
                decl_id: decl.id.clone(),
                mode: decl.mode,
                priority: decl.priority,
                entry: decl.entry.clone(),
            });
        }
        Ok(planned)
    }

    /// True when any loaded extension replaces or surrounds a capability.
    pub fn has_edits(&self) -> bool {
        self.slots.values().any(|s| s.is_edited())
    }

    /// Every capability slot, in address order.
    ///
    /// `ext list` and the UI's Extensions Manager both need the whole
    /// resolution table, and `slot(address)` requires already knowing the
    /// address. Read-only: a slot cannot be mutated through this.
    pub fn slots(&self) -> impl Iterator<Item = &CapabilitySlot> {
        self.slots.values()
    }

    /// The provenance a receipt carries for `scene`.
    ///
    /// An `override`/`wrap` is global — it sits on a slot, so it affects
    /// every run of that capability — and is therefore always listed. An
    /// `add` only affects a run that names it (the scene's solver, or a
    /// pin), so an unreferenced additive extension stays out of the
    /// receipt.
    pub fn applied_for_scene(&self, scene: &CaseScene) -> Vec<AppliedExtension> {
        let named_solver = match &scene.solver {
            SolverChoice::Extension { extension, .. } => Some(extension.clone()),
            _ => None,
        };
        let mut out = Vec::new();
        for (id, entry) in &self.entries {
            if !entry.is_loaded() {
                continue;
            }
            let mut caps: Vec<AppliedCapability> = Vec::new();
            for slot in self.slots.values() {
                for layer in slot.layers.iter().filter(|l| &l.ext_id == id) {
                    caps.push(AppliedCapability {
                        kind: slot.kind,
                        target: slot.address.clone(),
                        mode: layer.mode,
                        priority: layer.priority,
                    });
                }
            }
            let named = named_solver.as_deref() == Some(id.as_str())
                || scene.extensions.iter().any(|p| &p.id == id);
            let edits = caps.iter().any(|c| c.mode.is_edit());
            if !named && !edits {
                continue;
            }
            out.push(AppliedExtension {
                id: id.clone(),
                version: entry.manifest.version.clone(),
                // The bytes, not just the claim. `check_pins` compares a
                // stated hash against this one, so the same digest has to be
                // in the receipt for a run to be re-checkable afterwards.
                manifest_sha256: Some(entry.manifest_sha256.clone()),
                backend: entry.manifest.backend,
                capabilities: caps,
            });
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    /// The slot an address resolves through.
    pub fn slot(&self, address: &str) -> Option<&CapabilitySlot> {
        self.slots.get(address)
    }

    pub fn entry(&self, id: &str) -> Option<&ExtensionEntry> {
        self.entries.get(id)
    }

    pub fn loaded_ids(&self) -> Vec<String> {
        self.entries
            .values()
            .filter(|e| e.is_loaded())
            .map(|e| e.manifest.id.clone())
            .collect()
    }

    pub fn loaded_count(&self) -> usize {
        self.entries.values().filter(|e| e.is_loaded()).count()
    }

    pub fn rejected(&self) -> &[(PathBuf, String)] {
        &self.rejected
    }

    /// The discovery refusal for a manifest named `id`, if there is one.
    ///
    /// A manifest that fails to parse or to validate never becomes an entry,
    /// so `load`/`inspect`/`enable` on its id used to answer "not known to
    /// this host" while the reason sat in `rejected()`. The directory holding
    /// the manifest is named after the id by convention, and a validation
    /// refusal names the id in backticks; either matches.
    pub fn rejection_for(&self, id: &str) -> Option<(&Path, &str)> {
        if id.is_empty() {
            return None;
        }
        let quoted = format!("`{id}`");
        self.rejected
            .iter()
            .map(|(path, reason)| (path.as_path(), reason.as_str()))
            .find(|(path, reason)| {
                path.parent()
                    .and_then(|dir| dir.file_name())
                    .and_then(|name| name.to_str())
                    == Some(id)
                    || reason.contains(&quoted)
            })
    }

    /// `UnknownExtension` for `id`, naming a discovery refusal when `id`
    /// names a manifest the loader refused.
    fn unknown_extension(&self, id: &str) -> ExtHostError {
        let remedy = match self.rejection_for(id) {
            Some((path, reason)) => format!(
                "its manifest at {} was refused at discovery: {reason}. Fix the manifest; \
                 `blackbird ext list` shows the refusal and the ones that were found",
                path.display()
            ),
            None => "`blackbird ext list` shows what discovery found".to_string(),
        };
        ExtHostError::UnknownExtension {
            id: id.to_string(),
            remedy,
        }
    }

    /// The discovered extension that declares a capability, when it is not
    /// loaded.
    ///
    /// Used by `invoke` so a call to `solver:user.probe.main` before
    /// `ext load user.probe` answers "not loaded, run `ext load`" instead of
    /// "no such capability" — the capability exists, the process just has not
    /// installed it. With `bare_id`, a declaration whose own id is that suffix
    /// is matched too (the shorthand `ext call user.probe.main`).
    pub fn unloaded_provider(
        &self,
        address: Option<&str>,
        bare_id: Option<&str>,
    ) -> Option<(String, &'static str)> {
        self.entries.values().find_map(|entry| {
            if entry.is_loaded() {
                return None;
            }
            let declares = entry.manifest.capabilities.iter().any(|decl| {
                let matches = match (address, bare_id) {
                    (Some(address), _) => {
                        blackbird_ext_abi::capability_address(decl.kind, &decl.id) == address
                    }
                    (None, Some(bare)) => {
                        decl.id == bare || decl.id.rsplit('.').next() == Some(bare)
                    }
                    (None, None) => false,
                };
                matches
            });
            declares.then(|| (entry.manifest.id.clone(), entry.state.as_str()))
        })
    }

    /// Calls a capability by address (`solver:user.x`) or by its bare id
    /// (`user.x`, resolved against the kinds in `prefer`).
    pub fn invoke(
        &mut self,
        address_or_id: &str,
        args_json: &[u8],
        cancel: &CancelToken,
    ) -> Result<Vec<u8>, ExtHostError> {
        let address = if address_or_id.contains(':') {
            address_or_id.to_string()
        } else {
            let matches: Vec<String> = self
                .slots
                .values()
                .filter(|s| {
                    s.layers
                        .iter()
                        .any(|l| l.decl_id == address_or_id)
                        || s.address.rsplit(':').next() == Some(address_or_id)
                })
                .map(|s| s.address.clone())
                .collect();
            match matches.len() {
                1 => matches[0].clone(),
                0 => {
                    let reason = match self.unloaded_provider(None, Some(address_or_id)) {
                        Some((ext_id, state)) => format!(
                            "no loaded capability provides this id: extension `{ext_id}` \
                             declares it but is {state}; run `blackbird ext load {ext_id}` first \
                             (or drop `--profile core`)"
                        ),
                        None => "no capability provides this id; `blackbird ext inspect <id>` \
                                 lists what an extension provides"
                            .to_string(),
                    };
                    return Err(ExtHostError::Invoke {
                        address: address_or_id.to_string(),
                        reason,
                    });
                }
                _ => {
                    return Err(ExtHostError::Invoke {
                        address: address_or_id.to_string(),
                        reason: format!(
                            "this id is provided by more than one kind ({}); call it by its full \
                             address",
                            matches.join(", ")
                        ),
                    })
                }
            }
        };
        self.evaluate(&address, None, args_json, cancel, 0)
    }

    fn evaluate(
        &mut self,
        address: &str,
        cursor: Option<usize>,
        args_json: &[u8],
        cancel: &CancelToken,
        depth: usize,
    ) -> Result<Vec<u8>, ExtHostError> {
        if depth > MAX_WRAP_DEPTH {
            return Err(ExtHostError::Invoke {
                address: address.to_string(),
                reason: format!(
                    "wrap chain is deeper than {MAX_WRAP_DEPTH}: each wrap asks for the answer \
                     below it, and this many nested transforms is a configuration error rather \
                     than physics"
                ),
            });
        }
        let layers = match self.slots.get(address).map(|s| s.layers.clone()) {
            Some(layers) => layers,
            None => {
                let reason = match self.unloaded_provider(Some(address), None) {
                    Some((ext_id, state)) => format!(
                        "no such capability is loaded: extension `{ext_id}` declares it but is \
                         {state}; run `blackbird ext load {ext_id}` first (or drop \
                         `--profile core`)"
                    ),
                    None => "no such capability: no discovered extension declares this address \
                             either; `blackbird ext list` shows what is installed"
                        .to_string(),
                };
                return Err(ExtHostError::Invoke {
                    address: address.to_string(),
                    reason,
                });
            }
        };
        let index = match cursor {
            Some(i) => i,
            None => {
                if layers.is_empty() {
                    return Err(ExtHostError::Invoke {
                        address: address.to_string(),
                        reason: "this capability has no extension implementation and the \
                                 first-party one runs in its own crate, not through the registry"
                            .to_string(),
                    });
                }
                0
            }
        };
        let Some(layer) = layers.get(index).cloned() else {
            return Err(ExtHostError::Invoke {
                address: address.to_string(),
                reason: "the wrap chain ran past its innermost layer".to_string(),
            });
        };
        let ext_id = layer.ext_id.clone();
        let decl_id = layer.decl_id.clone();
        if layer.mode == CapabilityMode::Wrap {
            let inner = if index + 1 < layers.len() {
                self.evaluate(address, Some(index + 1), args_json, cancel, depth + 1)?
            } else if let Some(invoker) = &self.builtin_invoker {
                invoker(address, args_json)?
            } else {
                return Err(ExtHostError::Invoke {
                    address: address.to_string(),
                    reason: format!(
                        "`{ext_id}` wraps this capability but there is nothing callable below \
                         it: the first-party implementation runs in its own crate and no \
                         builtin invoker is installed in this host"
                    ),
                });
            };
            let args = serde_json::from_slice::<serde_json::Value>(args_json)
                .unwrap_or(serde_json::Value::Null);
            let inner_value = serde_json::from_slice::<serde_json::Value>(&inner)
                .unwrap_or(serde_json::Value::Null);
            let wrapped = serde_json::to_vec(&serde_json::json!({
                "args": args,
                "inner": inner_value,
            }))
            .map_err(|e| ExtHostError::Invoke {
                address: address.to_string(),
                reason: format!("could not build the wrap payload: {e}"),
            })?;
            return self.call_layer(&ext_id, &decl_id, &wrapped, cancel);
        }
        self.call_layer(&ext_id, &decl_id, args_json, cancel)
    }

    fn call_layer(
        &mut self,
        ext_id: &str,
        decl_id: &str,
        args_json: &[u8],
        cancel: &CancelToken,
    ) -> Result<Vec<u8>, ExtHostError> {
        let vram_limit_bytes = self
            .entries
            .get(ext_id)
            .and_then(|e| e.manifest.vram_budget_mb)
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .unwrap_or(crate::DEFAULT_VRAM_BUDGET_BYTES);
        let Some(entry) = self.entries.get_mut(ext_id) else {
            return Err(ExtHostError::Invoke {
                address: decl_id.to_string(),
                reason: format!("extension `{ext_id}` is no longer loaded"),
            });
        };
        let Some(backend) = entry.backend.as_mut() else {
            return Err(ExtHostError::Invoke {
                address: decl_id.to_string(),
                reason: format!("extension `{ext_id}` has no running backend"),
            });
        };
        let mut ctx = InvokeContext {
            extension_id: ext_id,
            capability: decl_id,
            cancel,
            vram_limit_bytes,
            logs: Vec::new(),
        };
        let out = backend.invoke(decl_id, args_json, &mut ctx);
        for line in ctx.logs {
            tracing::info!(ext = %ext_id, "{line}");
        }
        out
    }

    /// `ext list`.
    ///
    /// `capabilities` is what the manifest **declares** — what the extension
    /// would answer — not what it currently answers. A discovered-but-not-loaded
    /// extension therefore still shows its addresses, which is the question a
    /// reader of `ext list` is asking ("what can I load?"). What is *live* is
    /// `edits`, which is walked from the slots, and `state`.
    pub fn list(&self, pinned: &[String]) -> Vec<ExtensionSummary> {
        self.entries
            .values()
            .map(|e| {
                let mut capabilities = Vec::new();
                let mut edits = Vec::new();
                for decl in &e.manifest.capabilities {
                    capabilities.push(match (&decl.target, decl.mode) {
                        (Some(target), mode) if mode.is_edit() => {
                            format!("{}:{} -> {target}", decl.kind.as_str(), decl.id)
                        }
                        _ => format!("{}:{}", decl.kind.as_str(), decl.id),
                    });
                }
                for slot in self.slots.values() {
                    for layer in slot.layers.iter().filter(|l| l.ext_id == e.manifest.id) {
                        if layer.mode.is_edit() {
                            edits.push(format!(
                                "{} {} {} @{}",
                                layer.mode.as_str(),
                                slot.address,
                                if layer.mode == CapabilityMode::Override {
                                    "(replaces)"
                                } else {
                                    "(around)"
                                },
                                layer.priority
                            ));
                        }
                    }
                }
                ExtensionSummary {
                    id: e.manifest.id.clone(),
                    name: e.manifest.name.clone(),
                    version: e.manifest.version.clone(),
                    backend: e.manifest.backend,
                    state: e.state,
                    root: e.root_label.clone(),
                    dir: e.dir.display().to_string(),
                    capabilities,
                    edits,
                    shadowed_by: e.shadowed_by.clone(),
                    last_error: e.last_error.clone(),
                    pinned: pinned.iter().any(|p| p == &e.manifest.id),
                    memory_bytes: e
                        .backend
                        .as_ref()
                        .map(|backend| backend.memory_bytes())
                        .unwrap_or(0),
                    vram_bytes: e
                        .backend
                        .as_ref()
                        .map(|backend| backend.vram_bytes())
                        .unwrap_or(0),
                }
            })
            .collect()
    }

    /// `ext inspect`.
    pub fn inspect(&self, id: &str) -> Result<ExtensionDetail, ExtHostError> {
        let entry = match self.entries.get(id) {
            Some(entry) => entry,
            None => return Err(self.unknown_extension(id)),
        };
        let slots: Vec<CapabilitySlot> = self
            .slots
            .values()
            .filter(|s| s.layers.iter().any(|l| l.ext_id == id))
            .cloned()
            .collect();
        let summary = self
            .list(&[])
            .into_iter()
            .find(|s| s.id == id)
            .expect("entry exists");
        Ok(ExtensionDetail {
            summary,
            manifest: entry.manifest.clone(),
            manifest_sha256: entry.manifest_sha256.clone(),
            slots,
            shadow_files: entry
                .shadow_files
                .iter()
                .map(|p| p.display().to_string())
                .collect(),
        })
    }

    /// The discovery roots with whether each exists on disk.
    ///
    /// Shared by `ext list` (CLI) and `ext.list` (MCP) so the two adapters
    /// report the same roots with the same labels.
    pub fn roots_json(&self) -> serde_json::Value {
        serde_json::json!(self
            .roots
            .iter()
            .map(|r| serde_json::json!({
                "label": r.label,
                "path": r.path.display().to_string(),
                "exists": r.path.is_dir(),
            }))
            .collect::<Vec<_>>())
    }

    /// The resolution table: every capability slot, what is active on it and
    /// what layers sit on top of it.
    pub fn slots_json(&self) -> serde_json::Value {
        serde_json::json!(self
            .slots()
            .map(|slot| serde_json::json!({
                "address": slot.address,
                "kind": slot.kind.as_str(),
                "base_builtin": slot.base_builtin,
                "edited": slot.is_edited(),
                "active": slot.active().map(|l| l.ext_id.clone()),
                "layers": slot.layers,
            }))
            .collect::<Vec<_>>())
    }

    /// Every `mcp_tool` capability a **loaded** extension declares, as the
    /// MCP `tools/list` names it.
    ///
    /// A declaration whose id already starts with `ext.` is used verbatim
    /// (`mcp_tool:ext.<mod_id>.<tool>`, the spelling in `Mods.md`); otherwise
    /// the extension's own id prefix is stripped when present and the name is
    /// `ext.<mod_id>.<tool>`. Only loaded extensions are listed: advertising a
    /// tool that a call would refuse is worse than not advertising it, and the
    /// list is recomputed on every `tools/list`, so a hot-load appears (and an
    /// unload disappears) at the next query.
    pub fn mcp_tools(&self) -> Vec<McpToolBinding> {
        let mut out = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for entry in self.entries.values() {
            if !entry.is_loaded() {
                continue;
            }
            let ext_id = &entry.manifest.id;
            let prefix = format!("{ext_id}.");
            for decl in entry
                .manifest
                .capabilities
                .iter()
                .filter(|c| c.kind == CapabilityKind::McpTool)
            {
                let tool_name = if decl.id.starts_with("ext.") {
                    decl.id.clone()
                } else if let Some(rest) = decl.id.strip_prefix(&prefix) {
                    format!("ext.{ext_id}.{rest}")
                } else {
                    format!("ext.{ext_id}.{}", decl.id)
                };
                if !seen.insert(tool_name.clone()) {
                    continue;
                }
                out.push(McpToolBinding {
                    tool_name,
                    address: decl.address(),
                    extension: ext_id.clone(),
                    description: decl.description.clone(),
                    params_schema: decl.params_schema.clone(),
                });
            }
        }
        out
    }

    /// Text lines for `ext call` and the manager: what each loaded
    /// extension is currently doing to the core.
    pub fn edit_report(&self) -> Vec<String> {
        let mut out = Vec::new();
        for slot in self.slots.values() {
            for layer in &slot.layers {
                if !layer.mode.is_edit() {
                    continue;
                }
                out.push(format!(
                    "{} {} {} (priority {})",
                    layer.mode.as_str(),
                    slot.address,
                    layer.ext_id,
                    layer.priority
                ));
            }
        }
        out
    }
}

struct Planned {
    address: String,
    kind: CapabilityKind,
    decl_id: String,
    mode: CapabilityMode,
    priority: i32,
    entry: Option<String>,
}

/// Verifies every `files[]` pin in `manifest` against the bytes on disk.
///
/// A pin is a claim about *which bytes* answer a capability. Checking it only
/// in `ext build` would make it a note in a JSON file; checking it on every
/// load means a module swapped under a pin is refused by name before it is
/// mapped or interpreted, and a stored number cannot quietly come from a
/// different program.
///
/// A path is refused when it escapes the extension directory: `files` is a
/// list of files *beside the manifest*, and a pin that names `../../etc` is
/// naming something else.
pub(crate) fn verify_file_pins(manifest: &ExtensionManifest, dir: &Path) -> Result<(), ExtHostError> {
    for pin in &manifest.files {
        blackbird_ext_abi::validate_relative_path(&pin.path).map_err(|reason| {
            ExtHostError::Pin {
                id: manifest.id.clone(),
                reason: format!(
                    "`files[].path` is `{}`, which is not a plain path inside the extension \
                     directory: pins name files beside `extension.json` (for example \
                     `\"path\": \"mod.wasm\"`) ({reason})",
                    pin.path
                ),
            }
        })?;
        let rel = pin.path.replace('\\', "/");
        let path = dir.join(rel.replace('/', std::path::MAIN_SEPARATOR_STR));
        if !path.is_file() {
            return Err(ExtHostError::Pin {
                id: manifest.id.clone(),
                reason: format!(
                    "`extension.json` pins `{}` but {} does not exist. Rebuild the extension \
                     (`blackbird ext build`) so the pin matches the bytes on disk, or remove \
                     the pin if the file was deliberately deleted",
                    pin.path,
                    path.display()
                ),
            });
        }
        let bytes = crate::read_bytes(&path)?;
        let digest = crate::sha256_hex(&bytes);
        if !digest.eq_ignore_ascii_case(&pin.sha256) {
            return Err(ExtHostError::Pin {
                id: manifest.id.clone(),
                reason: format!(
                    "`{}` does not match its pin: `extension.json` states sha256 {} but the \
                     file is {digest} ({} bytes). Rebuild with `blackbird ext build` to record \
                     the new bytes, or restore the pinned file — running the other one would \
                     make a stored result mean something else",
                    pin.path,
                    pin.sha256,
                    bytes.len()
                ),
            });
        }
        if pin.size != 0 && pin.size != bytes.len() as u64 {
            return Err(ExtHostError::Pin {
                id: manifest.id.clone(),
                reason: format!(
                    "`{}` is {} bytes but its pin states {}: the digest matched, so the size \
                     field is stale — `blackbird ext build` rewrites it",
                    pin.path,
                    bytes.len(),
                    pin.size
                ),
            });
        }
    }
    Ok(())
}

fn portable_load(
    registry: &mut ExtensionRegistry,
    id: &str,
    loaded: &mut Vec<String>,
    refused: &mut Vec<FailureRecord>,
) {
    match registry.load(id) {
        Ok(()) => loaded.push(id.to_string()),
        Err(e) => {
            tracing::warn!(id = %id, "extension refused at boot: {e}");
            if let Some(entry) = registry.entries.get_mut(id) {
                entry.last_error = Some(e.to_string());
            }
            refused.push(FailureRecord {
                id: id.to_string(),
                reason: e.to_string(),
            });
        }
    }
}

fn user_home() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}
