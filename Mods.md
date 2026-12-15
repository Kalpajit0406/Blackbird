# Project Blackbird — Dynamic Extension ("Mod") Architecture Plan

> **Status**: `design-only` (approved engineering plan; not yet implemented in workspace crates — check `Cargo.toml` and `crates/` before assuming any symbol below already exists).
> **Reference**: Follow `AGENTS.md` (licensing `MIT OR Apache-2.0`, GPL/LGPL oracle boundary, FluidX3D prohibition, no silent floors, `.\scripts\cargo-msvc.ps1` on Windows).

## 1. Goal Description

Turn Project Blackbird into a **fixed-core, universally extensible simulator** where any user or AI agent can create, build, load, and hot-reload dynamic extensions ("mods") to **add** new capabilities or **edit/override/wrap** existing features across every layer of the application—without modifying or recompiling Core, and without ever allowing an extension to delete core capabilities or bypass core safety/honesty invariants.

### Locked Design Decisions
1. **WASM Runtime**: **`wasmi`** (pure-Rust interpreter, minimal memory/binary footprint) as the **default** `wasm` backend, with **`wasmtime`** (Cranelift JIT, near-native compute speed for custom CFD/FEA kernels) enabled via an optional Cargo feature (`wasmtime-jit`).
2. **Startup Loading Profile**: **`standard`** by default (boots Core + all built-in first-party extensions so existing workflows are zero-friction), with **`--profile core`**, **`--profile auto`** (scene-driven lazy load), and **`--ext <id1,id2,...>`** for minimal memory and fast startup, plus runtime `unload` to reclaim RAM/VRAM.
3. **Unrestricted Agent Mod Authoring (Including `.dll`)**: No explicit host gate flags (`--allow-native-mods` / `--allow-process-mods`) are required. Agents and users can scaffold, compile, validate, and hot-load **`.dll` / `.so` (`native`)**, **`.wasm` (`wasm`)**, **`.rn` (`rune`)**, **subprocess (`process`)**, and **JSON/WGSL (`declarative`)** extensions directly from CLI, MCP, and UI—protected by ABI versioning, `catch_unwind` FFI guards, Windows shadow-copy `.dll` loading, `naga` WGSL checks, `VramBudget` enforcement, `NoDelete` registry rules, and `RunReceipt.extensions_applied` provenance.

---

## 2. System Architecture

### 2.1 Fixed Core vs. Extension Registry Boundary

```text
+-------------------------------------------------------------------------+
|               THIN HOST BINARIES (Feature-Gated Built-ins)              |
|  blackbird (CLI)  |  blackbird-d (Daemon)  |  blackbird-mcp  |  -ui     |
+-------------------------------------------------------------------------+
          | default: --profile standard | opt: --profile core / --ext
          v
+-------------------------------------------------------------------------+
|                         FIXED MICROKERNEL CORE                          |
|  blackbird-core     : CaseScene, Project, RunReceipt, Atmosphere,       |
|                       Airfoil, Governor (5,000 MB), Sealed Preflight    |
|  blackbird-ext-abi  : EXT_ABI_VERSION=1, #[repr(C)] VTable, BulkBuffers,|
|                       Manifest/Capability/UiSpec schemas                |
|  blackbird-ext-host : Discovery, SHA-256 Pinning, NoDelete Guard,       |
|                       Override/Wrap Stack, Lazy Load/Unload, Builder,   |
|                       5 Backends (Declarative, Rune, Wasm, Native, Proc)|
+-------------------------------------------------------------------------+
          |                 |                |                |
          v                 v                v                v
   [Declarative]         [Rune]       [Wasm: wasmi /      [Native .dll /
    JSON + WGSL         .rn JIT        wasmtime JIT]       Process IPC]
          \                 |                |                /
           +----------------+----------------+---------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|              ALL DOMAIN MODULES = FIRST-PARTY EXTENSIONS                |
|  builtin.panel_2d | builtin.vlm | builtin.propulsion | builtin.unsteady |
|  builtin.rans | builtin.lbm | builtin.cad | builtin.structures          |
|  builtin.circuit | builtin.emag | builtin.opt | builtin.rigid           |
|  builtin.data | builtin.live | builtin.cluster | builtin.workbench      |
|  + ANY USER / AI-AGENT MODS in extensions/<id>/ or .blackbird/extensions|
+-------------------------------------------------------------------------+
```

### 2.2 Core Policy: `Add` + `Edit (Override / Wrap)` — Never `Delete`

| Policy Rule | Mechanism in `blackbird-ext-host` | Failure Behavior |
|---|---|---|
| **No Deletion (`NoDelete`)** | `CapabilityMode` only has `Add`, `Override`, and `Wrap`. No manifest key or API method exists to unregister core or built-in capabilities. | Unknown mode in `extension.json` fails validation (`ExtError::UnsupportedMode`). |
| **Sealed Core Invariants** | Core safety checks (`bad_reynolds`, `bad_alpha`, `bad_mach`, `VramBudget` 5,000 MB cap, NaN/Inf refusal, `RunReceipt` SHA-256, `blackbird verify` core gates) carry `sealed = true`. | Any extension attempting `mode: "override"` on a `sealed:*` target is rejected at load time (`ExtError::SealedTarget`). |
| **Additive (`Mode::Add`)** | Adds new IDs under `<kind>:<namespace.id>` (e.g., `solver:user.plasma_vlm`, `mcp_tool:ext.my_mod.sweep`). | Duplicate `(kind, id)` with `Mode::Add` fails loudly (`ExtError::DuplicateCapability`) naming both extensions. |
| **Edit (`Mode::Override` / `Mode::Wrap`)** | Pushes an entry onto the capability's **Resolution Stack**: `Override` replaces the active target while keeping the prior implementation underneath; `Wrap` runs `before` -> `inner` -> `after`. | Ordered deterministically by `(priority DESC, id ASC)`. Equal priority on the same target is rejected (`ExtError::AmbiguousOverride`). Unloading pops the entry and restores the underlying implementation immediately. |
| **Honest Provenance** | Every solve/build records active extensions in `RunReceipt.extensions_applied`. Any `Override`/`Wrap` automatically flags `gate_note` and UI HUD with `"MODDED"`. | Unmodded runs have `extensions_applied: []` (`skip_serializing_if = "Vec::is_empty"`), preserving **byte-identical** hashes and receipts. |

### 2.3 Universal Capability Matrix

| Capability Kind | Target / Interface | How an Extension Adds or Edits It | Memory / Safety Guard |
|---|---|---|---|
| **Preflight & Scene** (`preflight`, `scene_codec`) | `blackbird-core::preflight` & `CaseScene` | `Add`: New `SolverChoice::Extension { extension, capability, params }` + custom preflight checks. `Wrap`/`Override`: Annotate or adjust *soft warnings* (never clear `sealed` blockers). | `CaseScene` keeps `deny_unknown_fields` outside `params`; legacy scenes keep exact `canonical_hash()`. |
| **Whole Solvers** (`solver`) | `SolverExtension` in `scene_run` | `Add`: New solver selectable in scene JSON, CLI `run`, daemon, MCP. `Override`/`Wrap`: Replace or wrap `panel_2d`, `vlm`, `rans`, `propwash`, etc. | Enforces `CancelToken`, emits `ProgressEvent`s, records `extensions_applied` in `RunReceipt`. |
| **Sub-Solver Closures** (`solver_closure`) | Typed hook traits inside solvers | Edit physics inside a solver without rewriting it: `IblTransitionHook` / `PostStallHook` (`panel_2d`), `StationIncidenceHook` / `WakeVelocityHook` (`vlm`/`propulsion`), `TurbulenceClosureHook` / `WallLawHook` (`unstructured_rans`), `DeviceStampHook` (`blackbird-circuit`). | Hooks return `Result` (no silent `max(1e-6)` floors); non-finite outputs fail immediately. |
| **Live Steppers** (`live_stepper`) | `blackbird_live::LiveStepper` | `Add`/`Override`: Custom time-marching physics (`step()`, `dt_s()`, `apply_parameter_update()`, `LiveFieldSnapshot`), streamable to `blackbird-ui` live viewport & `egui_plot`. | Bounded `sync_channel` depth 2; explicit restart notification on topology changes. |
| **CAD & Mesh** (`cad_builder`, `mesh_importer`) | `blackbird-cad` | `Add`/`Override`: Custom parametric body builders or file format importers returning raw triangles/vertices. | **Mandatory Gate**: Output MUST pass `validate_mesh` (watertight, manifold, positive volume) before use. |
| **GPU Compute** (`gpu_kernel`) | `blackbird-gpu` (`wgpu`) | `Add`/`Override`: Custom `.wgsl` compute shader + dispatch bindings. | Validated at load time with `naga`; all buffers allocated via `VramBudget` (`<= 5,000 MB`). |
| **Assets & Oracles** (`asset_pack`) | `materials/`, `cases/reference/` | `Add`/`Override`: Extra material JSON records or `ReferenceEntry` validation tables. | SHA-256 pinned; custom reference packs marked `origin: "extension:<id>"`. |
| **Data Connectors** (`data_connector`) | `blackbird-data` | `Add`/`Override`: Fetch/parse custom weather, terrain DEM, or telemetry into `FrozenWeatherData` / `Terrain`. | Freezes to JSON + `sha256` before solve; never hits network during solve. |
| **MCP & CLI** (`mcp_tool`, `cli_command`) | `blackbird-mcp`, `blackbird-cli` | `Add`/`Override`: Declarative JSON Schema tool specs routed to `invoke(args_json)`; MCP `tools/list` refreshes on hot-load. | Strict `num_arg`/`count_arg` validation; project-root path scoping enforced by host. |
| **UI & Gates** (`ui_panel`, `viewport_overlay`, `verify_gate`) | `blackbird-ui`, `verify` | `Add`/`Override`: Declarative `UiSpec` widgets, 3D `DisplayPart`/ribbon/scalar overlays, custom `ColorMap`s, and `blackbird verify --ext <id>` tests. | No raw `egui` ABI across DLLs; UI renders safe `UiSpec` natively. Core `verify` groups stay isolated. |

---

## 3. Detailed Design by Component

### 3.1 `crates/blackbird-ext-abi` (New Fixed ABI Crate)

Zero heavy dependencies (`serde`, `serde_json`, `thiserror` only) so both Core and `.dll`/`.wasm` mod crates compile in `< 1 s`.

- **`Cargo.toml`**: `serde.workspace = true`, `serde_json.workspace = true`, `thiserror.workspace = true`.
- **`src/manifest.rs`**:
  - `EXT_SCHEMA_VERSION = "0.1.0"`, `EXT_ABI_VERSION = 1`.
  - `ExtensionManifest`, `CapabilityDecl`, `BackendKind` (`Builtin | Declarative | Rune | Wasm | Native | Process`), `CapabilityMode` (`Add | Override | Wrap`), `CapabilityKind`, `AppliedExtension`.
- **`src/bulk.rs` & `src/c_abi.rs`**:
  - `#[repr(C)]` contiguous array slices (`BbSliceF64`, `BbSliceMutF64`, `BbSliceU32`, `BbBytes`, `BbOwnedBytes`) so compute-heavy `.dll` and `.wasm` mods exchange meshes and CFD/FEA field arrays without JSON serialization overhead.
  - `BbHostVTableV1`: `log`, `cancel_poll`, `progress_emit`, `vram_budget_check`, `invoke_capability`.
  - `BbExtVTableV1`: `abi_version`, `init`, `invoke_json`, `invoke_bulk_f64`, `free_bytes`, `shutdown`.
  - `export_extension!` macro (behind `sdk` feature) wrapping every `extern "C"` entrypoint in `std::panic::catch_unwind`.
- **`src/ui_spec.rs`**:
  - `UiSpec` (`title`, `widgets: Vec<UiWidget>`, `actions: Vec<UiAction>`), `UiWidget` (`Label`, `MonospaceReport`, `SliderF64`, `IntDrag`, `Checkbox`, `Select`, `Button`, `PlotXY`, `Table`), `UiOverlayOutput` (`positions`, `triangles`, `scalars`, `ribbons`, `colormap_lut`, `report`).

### 3.2 `crates/blackbird-core` (Fixed Microkernel Hooks)

- **`crates/blackbird-core/src/scene.rs`**:
  - Add `SolverChoice::Extension { extension: String, #[serde(default, skip_serializing_if = "Option::is_none")] capability: Option<String>, #[serde(default)] params: serde_json::Value }`.
  - Add `#[serde(default, skip_serializing_if = "Vec::is_empty")] pub extensions: Vec<SceneExtensionPin>` on `CaseScene`.
  - Add `#[serde(default, skip_serializing_if = "Vec::is_empty")] pub extensions_applied: Vec<AppliedExtension>` on `RunReceipt`.
  - Existing scenes and unmodded receipts keep byte-identical JSON and SHA-256 hashes.
- **`crates/blackbird-core/src/preflight.rs`**:
  - Tag sealed core blockers (`bad_reynolds`, `bad_mach`, `bad_alpha`, `deny_unknown_fields`, grid/terrain/rigid memory caps, named-selection syntax).
  - Add `preflight_with_extensions(scene, ext_hooks: &[&dyn PreflightHook]) -> PreflightReport` (existing `preflight(scene)` calls `preflight_with_extensions(scene, &[])`).

### 3.3 `crates/blackbird-ext-host` (New Host Engine, Discovery, Lazy Loader & 5 Backends)

- **Workspace dependencies (`Cargo.toml`)**: Add `libloading` and `wasmi` (default) + optional `wasmtime` (`wasmtime-jit` feature). None of these are on the `AGENTS.md` §4 do-not-take list.
- **`crates/blackbird-ext-host/Cargo.toml`**:
  - Features: `default = ["wasm-wasmi", "native-dll"]`, `wasm-wasmi = ["dep:wasmi"]`, `wasmtime-jit = ["dep:wasmtime"]`, `native-dll = ["dep:libloading"]`.
  - Depends on `blackbird-core`, `blackbird-ext-abi`, `blackbird-script`, `naga` (workspace `31.0.1`), `serde`, `serde_json`, `sha2`, `thiserror`, `tracing`.
- **`src/registry.rs`**:
  - Discovery order: `Builtin` -> `<exe_or_repo>/extensions/` -> `~/.blackbird/extensions/` -> `<project_root>/.blackbird/extensions/` -> `--ext-dir`.
  - Boot profiles: `Standard` (default), `CoreOnly` (`--profile core`), `Selective(Vec<String>)` (`--ext a,b`), `SceneAuto` (`--profile auto`).
  - `ExtensionState` (`Discovered` vs `Loaded` vs `Disabled`) with per-extension RAM/VRAM accounting and clean `unload(id)` popping overrides, dropping runtimes (`FreeLibrary` / WASM `Store` drop / child process termination), and deleting shadow DLL copies.
- **`src/backends/`**:
  - `declarative.rs`: JSON asset packs, `UiSpec`, `ColorMap` LUTs, `.wgsl` kernels validated at load time with `naga`.
  - `rune.rs`: Sandboxed `blackbird-script` VM with `ext_host` bindings (`log`, `bulk_map`, `invoke_inner`), `< 50 ms` hot-reload.
  - `wasm.rs`: Default `wasmi` (`StoreLimits` capped to `memory_budget_mb`) + optional `wasmtime` (`wasmtime-jit` feature), `bb_wasm_alloc` / `bb_wasm_invoke` / `bb_wasm_invoke_bulk` over linear memory.
  - `native.rs`: `libloading` loader copying `<mod>.dll` to `.blackbird/cache/shadow/<mod_id>_<sha12>_<gen>.dll` on Windows so Cargo recompiles never hit file-lock errors; checks `EXT_ABI_VERSION` and binds `BbHostVTableV1`.
  - `process.rs`: Persistent or per-call stdio JSON-RPC worker (`blackbird-ext-proc/1`) with binary bulk files in `.blackbird/cache/ipc/` for arrays `> 64 KB`, polling `CancelToken` and killing subprocesses on cancel/unload.
- **`src/scaffold.rs` & `src/builder.rs`**:
  - `scaffold_extension(root, id, kind, backend)` generates `extension.json`, starter code (`src/lib.rs` + `Cargo.toml` for `.dll`/`.wasm`, `mod.rn` for Rune, `kernel.wgsl` / `worker.py`), and `tests/smoke.json`.
  - `build_extension(ext_dir)` compiles `.dll` mods on Windows through `scripts/cargo-msvc.ps1` (clearing MinGW `CC`/`CXX` env vars to prevent `LNK1143`) and `.wasm` mods with `cargo build --release --target wasm32-wasip1`, updating `sha256` pins.

### 3.4 Wrapping First-Party Domain Crates & Sub-Solver Hooks

- **`crates/blackbird-solvers/`**:
  - Add `register_builtin_solvers(&mut ExtensionRegistry)` for `panel_2d`, `vlm`, `propulsion`, `unsteady`, `rans`, `unstructured_rans`, `lbm_cpu`, `cht`, `acoustics`.
  - Route `scene_run` through `ExtensionRegistry` (zero-overhead direct path when no override is active; populates `RunReceipt.extensions_applied` when any mod runs).
  - Add sub-solver hook traits (`Option<&dyn ...>`): `IblTransitionHook` / `PostStallHook` (`panel_2d.rs`), `StationIncidenceHook` / `WakeVelocityHook` (`vlm.rs`, `propulsion.rs`), `TurbulenceClosureHook` / `WallLawHook` (`unstructured_rans.rs`).
- **`blackbird-cad`, `blackbird-structures`, `blackbird-circuit`, `blackbird-emag`, `blackbird-opt`, `blackbird-rigid`, `blackbird-data`, `blackbird-gpu`, `blackbird-live`, `blackbird-cluster`**:
  - Expose `register_builtin_<crate>(&mut ExtensionRegistry)`.
  - `blackbird-cad`: enforce `validate_mesh` on every `CadBuilder` / `MeshImporter` mod output.
  - `blackbird-live`: add `DynamicLiveStepper` bridging `LiveStepperExtension` into `LiveHandle` / `FixedDtAccumulator`.
  - `blackbird-gpu`: enforce `naga` validation + `VramBudget` before `wgpu::Buffer` allocation.
  - `blackbird-circuit`: add `DeviceStampHook` for MNA Jacobian & transient companion models.

### 3.5 Feature-Gated Thin Host Adapters (`CLI`, `Daemon`, `MCP`, `UI`)

- **Cargo features in `blackbird-cli`, `blackbird-daemon`, `blackbird-mcp`, `blackbird-ui`**:
  - `default = ["all-builtins"]`, granular `builtin-*` features, and `core-only = []` (`--no-default-features --features core-only` builds a pure-Core binary).
- **`crates/blackbird-cli/src/main.rs`**:
  - Global flags: `--profile <standard|core|auto>`, `--ext <id1,id2,...>`, `--ext-dir <path>`.
  - Subcommands: `blackbird ext list|inspect|scaffold|build|validate|load|unload|reload|enable|disable|call`, plus `blackbird verify --ext <id>`.
- **`crates/blackbird-mcp/src/lib.rs`**:
  - Tools: `ext.list`, `ext.inspect`, `ext.scaffold`, `ext.build`, `ext.validate`, `ext.load`, `ext.unload`, `ext.reload`, `ext.test` (supporting `.dll`, `.wasm`, `.rn`, `process`, `declarative` out-of-the-box).
  - Dynamic `tools/list` merging `ext.<mod_id>.<tool>` capabilities with strict `num_arg` / `count_arg` JSON Schema validation.
- **`crates/blackbird-ui/src/main.rs` & `workbench.rs`**:
  - **Extensions Manager Window**: shows Core + Loaded + Discovered extensions, backend, RAM/VRAM usage, active override stacks, and `Load` / `Unload` / `Build & Reload` buttons.
  - **Dynamic `UiSpec` & `ViewportOverlay` Host**: renders `UiPanel` tabs inside Workbench Studio, composites `DisplayPart`/ribbon/scalar/`ColorMap` overlays into `DisplaySnapshot`, and shows a persistent `MODDED` badge when any `Override`/`Wrap` mod is active.

---

## 4. Phased Implementation Schedule

1. **Phase 1 — Fixed Core ABI, Registry & Instant Declarative/Rune Mods**:
   - `blackbird-ext-abi`, `blackbird-ext-host` (`registry.rs`, `declarative.rs`, `rune.rs`, `scaffold.rs`), `blackbird-core` hooks (`SolverChoice::Extension`, `RunReceipt.extensions_applied`, `preflight_with_extensions`), `blackbird ext` CLI, MCP `ext.*`, UI `UiSpec` + Extensions Manager skeleton.
2. **Phase 2 — Wrap Built-in Domain Crates + Sub-Solver Hooks + Process Backend**:
   - `register_builtin_*` across domain crates, sub-solver closure hooks (`panel_2d`, `vlm`, `propulsion`, `unstructured_rans`, `circuit`), `process.rs` backend, `--profile auto` lazy loading.
3. **Phase 3 — Native `.dll`/`.so`, WASM (`wasmi` default + `wasmtime-jit`), & Lean `core-only` Packaging**:
   - `native.rs` (`libloading` + Windows shadow-copy `.dll` hot-reload) & `builder.rs` (`cargo-msvc.ps1`), `wasm.rs` (`wasmi` default + `wasmtime-jit` optional + `BulkBufferSlice`), Cargo feature-gating (`--no-default-features --features core-only`).
4. **Phase 4 — Full UI Hot-Reload, GPU Shader Mods & Hardening**:
   - Live hot-reload for `LiveStepper`, `naga`-checked WGSL `GpuKernel` mods under `VramBudget`, `ViewportOverlay` / custom `ColorMap` rendering, RAM/VRAM per-mod telemetry, and `--mode-probe` UI verification.

---

## 5. Verification Plan

Run via `.\scripts\cargo-msvc.ps1` on the Dell host (and CI checks on Ubuntu/Windows):
1. **Hash & Baseline Preservation**: `.\scripts\cargo-msvc.ps1 test --workspace --locked`; assert all existing `cases/*/scene.json` canonical hashes and unmodded `RunReceipt` bytes are unchanged.
2. **Policy & Isolation Contracts**: Reject `delete` capability modes, reject overrides targeting `sealed:*` invariants, reject ambiguous equal-priority overrides, verify `Override` -> `unload` restores exact baseline coefficients, reject non-finite mod outputs by field name, and confirm WASM traps / Rune timeouts leave host healthy.
3. **Native `.dll` & WASM End-to-End**: Scaffold, build via `cargo-msvc.ps1`, load, invoke, recompile, and shadow-copy `reload` a test `.dll` mod while loaded on Windows (zero file locks, clean `FreeLibrary` on `unload`); test `wasmi` (and `--features wasmtime-jit`) with 100k `f64` `BulkBufferSlice` transfer and memory-cap enforcement.
4. **Lean Core Build**: Compile `blackbird-cli` with `--no-default-features --features core-only`, boot with `--profile core` (0 loaded extensions), dynamically load `.dll` + `.rn` mods, solve, `unload`, and assert loaded count returns to `0`.
5. **Workspace Gates**: `.\scripts\cargo-msvc.ps1 clippy --workspace --all-targets -- -D warnings` and `.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- verify`.

---

## 6. Status (measured 2026-12-15)

Labels follow `AGENTS.md` §2: `design-only` / `draft` / `built` /
`compiled` / `run-proven`. Nothing here is called "validated"; only
`blackbird verify` (or the named test) passes a gate.

| Area | State | Evidence |
|---|---|---|
| `blackbird-ext-abi` (manifest, capability table, C vtables, bulk views, `UiSpec`, `sdk`, `MODDED_MARKER`) | run-proven | 25 lib tests; a BOM manifest is refused by name |
| Discovery, 52 first-party slots, `(priority DESC, id ASC)` resolution, ambiguity refusal | run-proven | `mods_gates` 16 passed; sealed override refused at discovery |
| Sealed core invariants (`is_sealed_target`, incl. the `verify_gate:builtin.*` prefix) | run-proven | `a_sealed_target_cannot_be_overridden`, `overriding_a_built_in_verify_gate_is_refused_at_discovery` |
| Byte-identical baseline (no `extensions_applied` on an unmodded run) | run-proven | `an_unmodded_host_reproduces_the_direct_run_byte_for_byte` |
| Hot reload (`refresh_manifest` on `load`; `reload` validates before unloading; native shadow copy) | run-proven | `a_hot_reload_rereads_the_manifest_and_a_refused_one_leaves_the_mod_running` |
| Declarative, Rune and Process backends | run-proven | override/unload, priority, ambiguity and pin gates |
| Native `.dll` backend | **built** | `a_loaded_native_dll_rebuilds_reloads_and_unloads_without_a_file_lock` is `#[ignore]`d (shells out to cargo) and has not been re-run since the `Drop` cleanup |
| WASM backend (`wasmi`) | run-proven (interpreter) | six §5 gates green in the default build **and** under `--features wasmtime-jit` |
| `wasmtime-jit` | `draft` — declared and pinned, **deliberately not wired** | `WASM_ENGINE` / `wasm_engine_note()` report `wasmi` either way |
| Sub-solver hooks (`solver_closure`, `hook_wire`; six hooks in four bundles; `Result` and `require_finite` everywhere) | run-proven | 29 hook tests in `blackbird-solvers`; 9 in `blackbird-circuit`; `blackbird-solvers --lib` 214 passed |
| `run_scene` one-path dispatch incl. `SolverChoice::Extension` | run-proven | scene bridge tests + `verify` scene group |
| CLI `ext` surface (`scaffold`, `build`, `load`, `unload`, `reload`, `list`, `inspect`, `call`, `validate`, `disable`/`enable`, `run`, profiles) | run-proven | 41 CLI integration tests |
| Lean `core-only` packaging (52 → 0 slots, load/solve/unload) | run-proven | `scripts/lean-build-gate.ps1` |
| MCP (`ext.list`, `ext.test`, `ext.*`, `run.submit` reaching the host) | run-proven | 35 lib tests, incl. the cl 0.777 override through `run.submit` |
| UI Extensions Manager, `UiSpec` host, viewport overlays, `MODDED` badge | **built** | `cargo test -p blackbird-ui --lib` 157 passed; the window's visual feel is unverified |
| `verify --ext` | run-proven | release binary: pass, string verdict fails, no-gate fails, combined names both, no `extensions` key without `--ext` |
| Workspace gates | run-proven | clippy `-D warnings` exit 0; release `blackbird verify` exit 0, `all_green` |

Still open, stated rather than implied:

- A user-built `.wasm` module is unproven: producing one needs
  `rustup target add wasm32-wasip1`, and only the MSVC target is installed on
  this host. The runtime is gated with WAT fixtures, so the gap is the build
  step.
- The native `.dll` lifecycle gate must be run by hand
  (`cargo test -p blackbird-ext-host --test mods_gates -- --ignored`) before
  that row can read `run-proven`.
- `--locked`: re-checked after the lock file gained the new feature flags —
  `cargo check --locked` on the extension crates and the CLI is exit 0. A full
  `cargo test --workspace --locked` remains CI's job to run end to end.

Audited after the gates above, with five live defects found and fixed: a
`file`-based WGSL kernel could never load, a refusal from it named no
extension, an unparseable job store leaked a bare serde message, a non-UTF-8
text file rendered an empty extension id, and a UTF-16 manifest without a BOM
reached serde on bytes that are legal UTF-8. Each has a gate; the measured
detail is in `docs/VALIDATION_GATES.md` under "Defects found by this audit".
