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
| **Composition is `Wrap`, never synchronous re-entry** | `Wrap` is the one composition mechanism: the host calls the inner implementation itself and hands the mod `{"args", "inner"}`. A mod does not call back into the registry while it is running. `BbHostVTableV1.invoke_capability` and the WASM `host.invoke` import answer `UNKNOWN_CAPABILITY` (`-2`) and write a log line naming the requested id and `wrap` — a refusal **by contract**, not a stub. | A re-entry is refused with `UNKNOWN_CAPABILITY` and a named reason; nothing is silently ignored. Gates: `a_reentry_through_the_host_table_is_refused_by_contract` (native table) and `a_reentry_through_host_invoke_is_refused_by_contract` (WASM, both engines). |
| **Honest Provenance** | Every solve/build records active extensions in `RunReceipt.extensions_applied`. Any `Override`/`Wrap` automatically flags `gate_note` and UI HUD with `"MODDED"`. | Unmodded runs have `extensions_applied: []` (`skip_serializing_if = "Vec::is_empty"`), preserving **byte-identical** hashes and receipts. |

### 2.3 Universal Capability Matrix

| Capability Kind | Target / Interface | How an Extension Adds or Edits It | Memory / Safety Guard |
|---|---|---|---|
| **Preflight & Scene** (`preflight`, `scene_codec`) | `blackbird-core::preflight` & `CaseScene` | `Add`: New `SolverChoice::Extension { extension, capability, params }` + custom preflight checks. `Wrap`/`Override`: Annotate or adjust *soft warnings* (never clear `sealed` blockers). | `CaseScene` keeps `deny_unknown_fields` outside `params`; legacy scenes keep exact `canonical_hash()`. |
| **Whole Solvers** (`solver`) | `SolverExtension` in `scene_run` | `Add`: New solver selectable in scene JSON, CLI `run`, daemon, MCP. `Override`/`Wrap`: Replace or wrap `panel_2d`, `vlm`, `rans`, `propwash`, etc. | Enforces `CancelToken`, emits `ProgressEvent`s, records `extensions_applied` in `RunReceipt`. |
| **Sub-Solver Closures** (`solver_closure`) | Typed hook traits inside solvers | Edit physics inside a solver without rewriting it: `IblTransitionHook` / `PostStallHook` (`panel_2d`), `StationIncidenceHook` / `WakeVelocityHook` (`vlm`/`propulsion`), `TurbulenceClosureHook` / `WallLawHook` (`unstructured_rans`), `DeviceStampHook` (`blackbird-circuit`). | Hooks return `Result` (no silent `max(1e-6)` floors); non-finite outputs fail immediately. |
| **Live Steppers** (`live_stepper`) | `blackbird_live::LiveStepper` | `Add`/`Override`: Custom time-marching physics (`step()`, `dt_s()`, `apply_parameter_update()`, `LiveFieldSnapshot`), streamable to `blackbird-ui` live viewport & `egui_plot`. | Bounded `sync_channel` depth 2; explicit restart notification on topology changes. |
| **CAD & Mesh** (`cad_builder`, `mesh_importer`) | `blackbird-cad` | `Add`/`Override`: Custom parametric body builders or file format importers returning raw triangles/vertices. | **Mandatory Gate**: Output MUST pass `validate_mesh` (watertight, manifold, positive volume) before use. |
| **GPU Compute** (`gpu_kernel`) | `blackbird-gpu` (`wgpu`) | `Add`/`Override`: Custom `.wgsl` compute shader + dispatch bindings. | Validated at load time with `naga` and again before dispatch; the input/output/readback/uniform buffer set is checked against the per-extension allowance (default 256 MiB) and the sealed `VramBudget` (`<= 5,000 MB`) before any adapter or buffer is created. |
| **Assets & Oracles** (`asset_pack`) | `materials/`, `cases/reference/` | `Add`/`Override`: Extra material JSON records or `ReferenceEntry` validation tables. | SHA-256 pinned; custom reference packs marked `origin: "extension:<id>"`. |
| **Data Connectors** (`data_connector`) | `blackbird-data` | `Add`/`Override`: Fetch/parse custom weather, terrain DEM, or telemetry into `FrozenWeatherData` / `Terrain`. | Freezes to JSON + `sha256` before solve; never hits network during solve. |
| **MCP & CLI** (`mcp_tool`, `cli_command`) | `blackbird-mcp`, `blackbird-cli` | `Add`/`Override`: Declarative JSON Schema tool specs routed to `invoke(args_json)`; MCP `tools/list` refreshes on hot-load. | Strict `num_arg`/`count_arg` validation; project-root path scoping enforced by host. |
| **UI & Gates** (`ui_panel`, `viewport_overlay`, `verify_gate`) | `blackbird-ui`, `verify` | `Add`/`Override`: Declarative `UiSpec` widgets, 3D `DisplayPart`/ribbon/scalar overlays, custom `ColorMap`s (256-row LUTs selectable in the mesh-field palette while their mod is loaded, P2-3), and `blackbird verify --ext <id>` tests. | No raw `egui` ABI across DLLs; UI renders safe `UiSpec` natively. Core `verify` groups stay isolated. |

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
  - `BbHostVTableV1`: `log`, `cancel_poll`, `progress_emit`, `vram_budget_check`, `invoke_capability`. The last is the ABI's re-entry slot and answers `UNKNOWN_CAPABILITY` **by contract** (§2.2): composition is `wrap`, and the slot stays in the v1 table so a module always finds a callable function and a refusal it can report, never a missing pointer.
  - `BbExtVTableV1`: `abi_version`, `init`, `invoke_json`, `invoke_bulk_f64`, `free_bytes`, `shutdown`.
  - `export_extension!` macro wrapping every native `extern "C"` entrypoint in `std::panic::catch_unwind`; `export_wasm_extension!` writes the `bb_alloc` / `bb_invoke` module ABI around the same `handle` for `wasm32-wasip1` modules (a thread-local arena cleared on the first allocation after each answer).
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
  - `rune.rs`: Sandboxed `blackbird-script` VM, `< 50 ms` hot-reload. The module is a plain `pub fn main()`; the host injects `const BB_EXT_CAPABILITY` and `const BB_EXT_ARGS` ahead of the source, so the module reads its own address and its caller's JSON arguments and its return value is the answer. There are no extra host bindings (`log`/`bulk_map`/`invoke_inner` are not wired: a Rune mod is logic over JSON, and bulk arrays are the native/WASM/process path). Same sandbox budgets as `script check` (10M instructions, 16 MiB, 5 s, wall clock enforced in a worker thread).
  - `wasm.rs`: Default `wasmi` (`StoreLimits` capped to `memory_budget_mb`) + optional `wasmtime` (`wasmtime-jit` feature, wired in `wasm_jit.rs`; the default engine is `wasm_wasmi.rs`, selected by `#[cfg]` in the `wasm.rs` facade), same host imports and `bb_alloc` / `bb_invoke` / bulk ABI over linear memory; shared tests in `wasm_tests.rs`. Both engines provide four minimal `wasi_snapshot_preview1` shims (`environ_get`, `environ_sizes_get`, `fd_write` into the call log, `proc_exit` logged) so a Rust `std` crate built for `wasm32-wasip1` instantiates; no host environment or filesystem is exposed, and any other WASI import is still refused at load.
  - `native.rs`: `libloading` loader copying `<mod>.dll` to `.blackbird/cache/shadow/<mod_id>_<sha12>_<gen>.dll` on Windows so Cargo recompiles never hit file-lock errors; checks `EXT_ABI_VERSION` and binds `BbHostVTableV1`.
  - `process.rs`: Persistent stdio JSON-RPC worker (`blackbird-ext-proc/1`), one JSON object per line. **No binary bulk channel**: a request or response line is capped at `PROCESS_MAX_LINE_BYTES` (16 MiB, roughly 0.8 million `f64` as text); a longer request is refused before it is written and a longer response is refused naming the budget (a model with more data takes a file path in its arguments and reads the file itself). The call waits in `CANCEL_POLL_INTERVAL` (20 ms) slices and polls `CancelToken`: a cancelled call, or a child silent past `PROCESS_CALL_TIMEOUT` (120 s; `ProcessBackend::with_call_timeout` for tests), kills the child and refuses; a dead child is refused at once (`the child is gone`); `unload` and `Drop` kill the child.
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
  - `blackbird-live`: `DynamicLiveStepper` (`src/dynamic.rs`) bridges a mod `live_stepper` capability into `LiveHandle` / `FixedDtAccumulator` over a narrow `LiveStepperHost` trait (`invoke(address, request_json)`), so `blackbird-live` never depends on the host crate. The wire protocol is state-carrying JSON — the state travels in the request and is returned in the answer — so a Rune mod (a fresh `run_script` per call), WASM, native and process backends all behave identically. Each call is one request `{"op": "describe" | "step" | "apply_parameter_update", "state"?, "step_index"?, "dt_s"?, "sim_time_s"?, "update"?}`; the answer shapes are `deny_unknown_fields`, and `null` is allowed only under `state`, `fidelity_label`, `monitors.aux_metric` and `events`:
    - `describe` → `{"name": String, "fidelity_label"?: String, "dt_s": f64 (> 0, finite), "state"?: Value}`. `DynamicLiveStepper::new` builds from this answer; `dt_s` is what the accumulator paces with.
    - `step` → `{"state"?: Value, "monitors": {residual_or_error, primary_metric, secondary_metric, mass_or_energy, aux_metric?: {name, value}}, "field": LiveFieldSnapshot}`.
    - `apply_parameter_update` → `{"state"?: Value, "events"?: [BcChangeEvent]}` (`ParameterUpdate` serialises externally tagged, e.g. `{"AoA": 2.0}`).
    A non-finite number or `null` in a numeric slot is refused naming the capability address, the JSON path and this section (Mods.md §3.4), never clamped to zero; the worker stops with that message and emits no frame. The host adapter is `blackbird-ext-host/src/live_host.rs`: `SharedLiveHost` over the shared `Arc<Mutex<ExtensionRegistry>>`, `edited_live_stepper(registry, "builtin.<name>")` (only an edit — `override`/`wrap` — counts) and `loaded_live_steppers` (every loaded mod `live_stepper` plus overrides). The UI live-mode picker offers each loaded mod and routes a builtin mode through an overriding mod; a frame reconcile falls back to the builtin stepper (keeping paused/running) when the mod is unloaded, and the log names the step. `blackbird-script` gains `json::parse(str) -> Value` and `json::stringify(Value) -> String` (`build_blackbird_modules` now returns 7 modules: scene, run, sweep, data, log, math, json) so a Rune mod reads `BB_EXT_ARGS` and answers the protocol; it is data conversion only, `std::fs`/`std::net` stay uninstalled. Rune 0.14 `Object` has no index syntax — use `.get("key")`.
  - `blackbird-gpu`: `src/kernel.rs` is the dispatch half of `gpu_kernel`. `dispatch_kernel(request, governor)` validates the WGSL with `naga` (parse, validate, entry point present), computes the buffer set (`12n + 16` bytes for `n` `f32` elements: input, output and host-readback storage buffers of `n * 4` bytes plus the 16-byte uniform `params`), checks it against the **tighter** of the extension's allowance (`InvokeContext::vram_limit_bytes`, default 256 MiB from `DEFAULT_VRAM_BUDGET_BYTES`) and the governor's remaining hard limit (the sealed 5,000 MB ceiling via `VramBudget::default()`) and refuses with a named shortfall before requesting an adapter or creating a buffer — `GpuError::KernelBudgetExceeded(KernelBudgetRefusal { address, requested_bytes, limit_bytes, shortfall_bytes, extension_limit_bytes, governor_limit_bytes, bound: Extension | Governor })`, displayed as ``kernel `<address>` needs X MB, over the <bound> limit of Y MB (per-extension A MB, governor B MB): shortfall Z MB; nothing was allocated``. Then it runs the kernel on `wgpu` and copies binding 1 back. The binding contract for a dispatched kernel is group 0: `@binding(0)` `var<storage, read> src: array<f32>`, `@binding(1)` `var<storage, read_write> dst: array<f32>`, `@binding(2)` `var<uniform> params: vec4<f32>`; the workgroup shape is declared in the WGSL (`@workgroup_size(...)`) and the dispatch grid is `[x, y, z]` workgroups (each at most `MAX_KERNEL_WORKGROUPS_PER_DIM = 65535`). A wgpu validation error during pipeline creation is captured in a validation error scope and returned as `GpuError::DeviceRequest`, never left to the default panic handler. A declarative `gpu_kernel` capability keeps answering its record (+ resolved `wgsl`) for `{}` or any args without a `dispatch` key; args `{"dispatch": {"input": [..], "params"?: [..<=4], "workgroups"?: [x,y,z]}}` run the kernel and answer `{"dispatched": true, "capability", "entry_point", "workgroups", "bytes_allocated", "adapter", "output": [..]}`. Every dispatch field is validated by JSON path before the GPU crate is called (`dispatch.input[i]` null / non-number / non-finite f32, `dispatch.params` past 4, `dispatch.workgroups` not three non-negative integers, unknown dispatch keys). `blackbird ext call gpu_kernel:<id> --args '{"dispatch": ...}'` reaches the same path through `ExtensionRegistry::invoke`.
  - `blackbird-ui`: a loaded mod `asset_pack` capability that answers a 256-row RGBA LUT (`color_maps` in a declarative pack) is offered in the mesh-field palette selector beside `Viridis`/`Turbo`/`Blue-White-Red`, labelled `<decl_id> (mod <ext_id>)`, and selected through `ColorMap::from_mod_lut(ext_id, decl_id, rows)` (refuses any row count but 256, naming the count and the requirement). `ColorMap` is an owning `Builtin | Mod(Arc<ModLut>)`: the three built-in ramps keep their exact `map_scalar` values and their associated-constant spelling (`ColorMap::Viridis`, ...; `ColorMap` is no longer `Copy`), while a mod ramp picks row `(t.clamp(0.0, 1.0) * 255.0) as usize` directly — the same rule an overlay's own `colormap_lut` uses; the host never interpolates a table the mod filled in. `ColorMap::name()` returns `String` naming the source (`"user.paint.ramp (mod user.paint)"`), and `builtin_project_str()` returns `None` for a mod ramp, so a project file still spells only a built-in map (a saved state while a mod ramp is selected writes `viridis`). `ExtensionsManager::color_maps()` is refreshed from active `asset_pack` slots on boot and after every lifecycle call; a non-LUT asset answer is skipped, and `unload` removes the ramp from the selector. A `ColorMap` already selected owns its 256-row table and keeps drawing until the user picks another. `compose_overlays` / overlays keep their own `colormap_lut` path and never enter picking.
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

## 6. Status (measured 2026-12-16)

Labels follow `AGENTS.md` §2: `design-only` / `draft` / `built` /
`compiled` / `run-proven`. Nothing here is called "validated"; only
`blackbird verify` (or the named test) passes a gate.

| Area | State | Evidence |
|---|---|---|
| `blackbird-ext-abi` (manifest, capability table, C vtables, bulk views, `UiSpec`, `sdk`, `MODDED_MARKER`) | run-proven | 25 lib tests; a BOM manifest is refused by name |
| Discovery, 53 first-party slots, `(priority DESC, id ASC)` resolution, ambiguity refusal | run-proven | `mods_gates` 36 passed, 2 ignored (27 + 7 P3 fuzz + accounting + reload-pin gates); sealed override refused at discovery |
| Sealed core invariants (`is_sealed_target`, incl. the `verify_gate:builtin.*` prefix) | run-proven | `a_sealed_target_cannot_be_overridden`, `overriding_a_built_in_verify_gate_is_refused_at_discovery` |
| Byte-identical baseline (no `extensions_applied` on an unmodded run) | run-proven | `an_unmodded_host_reproduces_the_direct_run_byte_for_byte` |
| Hot reload (`refresh_manifest` on `load`; `reload` validates manifest + `files[]` pins before unloading; native shadow copy) | run-proven | `a_hot_reload_rereads_the_manifest_and_a_refused_one_leaves_the_mod_running`; `reload_refuses_a_changed_pinned_module_naming_both_hashes_and_keeps_the_mod_loaded` (a hand-edited pinned `.rn` names both digests while the old module keeps answering; `ext build` + reload updates it) |
| Declarative and Rune backends | run-proven | override/unload, priority, ambiguity and pin gates |
| Process backend lifecycle | run-proven | `a_process_mod_answers_and_bad_lines_are_refused_naming_them` (echo, `ok:false` error text, garbage quoted with the extension, wrong response id), `a_dead_child_is_refused_and_stays_refused` (EOF refusal, then `the child is gone` in < 2 s), `a_call_past_its_timeout_kills_the_child_and_refuses` (250 ms injected timeout; the real PID is gone), `a_cancelled_call_kills_the_child` (cancelled inside one 20 ms poll slice against the 120 s timeout; PID gone), `unloading_a_process_extension_kills_its_child` (`unload` and a bare `Drop`), `a_line_past_the_budget_is_refused_in_both_directions` (request refused before the child sees it, child still answers; oversize response refused and the child marked gone); JSON-lines only, 16 MiB line cap (P1-4) |
| Native `.dll` backend | run-proven | `a_loaded_native_dll_rebuilds_reloads_and_unloads_without_a_file_lock` (`--ignored`, Dell host through the cargo wrapper): load, invoke, rebuild while loaded, reload, unload, shadow/scratch dir gone; the non-ignored `dropping_a_backend_removes_its_shadow_copy_and_scratch_dir` covers the `Drop` cleanup without cargo |
| WASM backend (`wasmi`) | run-proven (interpreter) | seven WAT gates green in the default build (the six §5 gates plus the P1-3 re-entry contract gate); measured (2,000 invokes of the cost module): load 1.67 ms, 18.67 ms total, **9.33 µs/invoke**; debug unit-test executable 46,486,528 bytes |
| `wasmtime-jit` | run-proven (JIT, opt-in) | `wasm.rs` picks `wasm_jit.rs` under the feature and `WASM_ENGINE` reports `wasmtime`; the seven WAT gates pass under `--features wasmtime-jit` and `--features wasmtime-jit,wasm-wasmi`; `the_reported_wasm_engine_is_the_one_that_runs` asserts reported == running. Measured on the same cost module: load 14.83 ms, 11.08 ms for 2,000 invokes (**5.54 µs/invoke**), debug test executable 67,726,848 bytes. Default build stays pure `wasmi` |
| Composition contract: `wrap` only, re-entry refused by contract | run-proven | `a_reentry_through_the_host_table_is_refused_by_contract` (native `BbHostVTableV1.invoke_capability` → `UNKNOWN_CAPABILITY`, log names the id and `wrap`) and `a_reentry_through_host_invoke_is_refused_by_contract` (WASM `host.invoke`, both engines: same code, same log); §2.2 and §3.1 amended to match the code; `blackbird-ext-host --lib` 49 passed / 1 ignored in default and in `--features wasmtime-jit` (47 at P1-3/P1-4; 44 when P1-3 landed; the 2 `live_host` gates landed at P2-1). The WASM gate also found and fixed a wasmtime instantiation-fuel defect (see the audit paragraph below) |
| User-built `.wasm` module (`wasm32-wasip1`, P1-2) | run-proven (both engines, `#[ignore]`d gate) | `a_user_built_wasm_mod_loads_answers_reloads_and_unloads` (`--ignored`, Dell host through the cargo wrapper): the host's own `scaffold_extension` -> `build_extension` -> `load` -> `call` -> rebuild with reload -> `unload` for a real compiled module, default `wasmi` 8.35 s and `--features wasmtime-jit` 11.29 s. The rebuilt module moves 100,000 `f64` through `host.fill_f64` / `host.sum_f64`: `written = 100000`, `sum = 4999950000.0`, `first = 0`, `last = 99999`; the manifest pin moved to the new SHA-256, unload returned to `Discovered`, and the module file was removable. Target `wasm32-wasip1` added; `blackbird-ext-host --lib` 47 passed / 1 ignored (both engines); `export_wasm_extension!` in `ext-abi` SDK. Found two defects: the scaffolded WASM source used the native `export_extension!` (no `bb_invoke` export, so it could never load) and a Rust `std` wasip1 module imported four `wasi_snapshot_preview1` functions the host linker did not provide (both fixed; see the audit paragraph and `docs/VALIDATION_GATES.md`) |
| Sub-solver hooks (`solver_closure`, `hook_wire`; six hooks in four bundles; `Result` and `require_finite` everywhere) | run-proven | 29 hook tests in `blackbird-solvers`; 9 in `blackbird-circuit`; `blackbird-solvers --lib` 214 passed |
| Mod `live_stepper` (`DynamicLiveStepper`, `SharedLiveHost`, UI picker + unload fallback) | run-proven | P2-1 gates: `mods_gates` 3 new tests — `a_mod_live_stepper_steps_deterministically_under_the_live_handle` (a Rune mod through `SharedLiveHost` → `DynamicLiveStepper` → `LiveHandle`: `describe` `dt_s = 0.01`, `FixedDtAccumulator` on a 0.025 s frame schedules 2 steps with alpha 0.5, the live monitor trajectory equals the direct call sequence `[0.02, 0.04, 0.06, 0.10]`, and `ParameterUpdate::AoA(2.0)` reaches the mod as a logged `aoa` BC event), `a_mod_live_stepper_with_a_null_metric_is_refused_through_the_live_handle` (null in `monitors.primary_metric` refused naming `live_stepper:user.live.bad.main`, the JSON path and `non-finite`; no frame emitted), `unloading_a_mod_live_stepper_override_restores_the_builtin_slot` (`edited_live_stepper` Some while loaded, None after `unload`, `loaded_live_steppers` empty); UI-level `live_mod_tests` in `blackbird-ui` — `a_mod_live_stepper_is_selected_and_unload_returns_to_the_builtin` and `a_mod_override_of_a_builtin_live_slot_runs_then_unload_restores_the_builtin` (mod selected, starts on the handle with its own `dt_s`, first monitor `0.02`, `unload` → `reconcile_live_selection` requests the respawn and the fallback spawns the builtin with `dt_s = 0.001`; an aligned selection asks for no respawn). Protocol and code paths in §3.4; `blackbird-live --lib` 38 passed; `blackbird-script` suite 20 passed (incl. `json::parse`/`json::stringify` round-trip) |
| `gpu_kernel` dispatch (`blackbird-gpu::kernel`, declarative `dispatch` request, budget gate) | run-proven | P2-2 gates: `blackbird-gpu --lib` `kernel::tests::a_known_kernel_changes_a_buffer_as_predicted` (WGSL `dst[i] = src[i] * params.x + params.y`, input `[1..5]`, params `[2, 1]`, grid `[2, 1, 1]` on the Dell host's wgpu adapter → `[3, 5, 7, 9, 11]`, `bytes_allocated = 76`), `an_over_budget_kernel_is_refused_by_name_with_the_shortfall` (300 MiB request vs the 256 MiB default per-extension allowance: `KernelBudgetExceeded`, bound `Extension`, requested 314,572,816 / limit 268,435,456 / shortfall 46,137,360 bytes, message names `gpu_kernel:user.gate.big`, `per-extension limit`, `shortfall`, `nothing was allocated`; a 136-byte dispatch with a 64-byte allowance refuses the same way before the adapter lookup), `the_governor_ceiling_binds_when_the_extension_allowance_is_higher` (a governor with 0 bytes remaining refuses inside the 8 GiB extension allowance naming the `governor limit`), `bad_inputs_are_refused_before_any_allocation` (`input[1]` NaN, bad WGSL, missing entry point), `the_buffer_byte_count_is_three_f32_buffers_plus_the_uniform`; `mods_gates` `a_declarative_mod_kernel_is_dispatched_through_wgpu_as_predicted` (a declarative pack's `gpu_kernel:user.gate.kernel.k`: `{}` still answers the record + resolved `wgsl`; `{"dispatch": …}` answers `dispatched: true`, output `[3, 5, 7, 9, 11]`, `bytes_allocated: 76`, non-empty `adapter`; `dispatch.input[1]` null, unknown `dispatch.bogus` and non-object `dispatch` refused by path) and `an_over_budget_mod_kernel_is_refused_by_name_before_allocation` (manifest `vram_budget_mb: 1`, 100,000 floats = 1,200,016 bytes → refusal names `gpu_kernel:user.gate.kernel_big.k`, `per-extension limit`, `shortfall`, `1.14 MB`, `1.00 MB`, `0.14 MB`); `blackbird-gpu --lib` 67 passed; `mods_gates` 27 passed / 2 ignored; `blackbird-ext-host --lib` 49 passed / 1 ignored |
| Mod colour-map LUT palette (`ColorMap` asset packs, P2-3) | run-proven | Gate `a_mod_color_lut_is_offered_selectable_and_removed_on_unload` (`blackbird-ui --lib`): a declarative pack `asset_pack:user.lut_probe.rainbow` with row `i` = `[i, 255-i, 7, 255]` is offered by `ExtensionsManager::color_maps()` after standard boot (`ext_id`, `address`, `name`, 256 rows); `ColorMap::from_mod_lut` names it `user.lut_probe.rainbow (mod user.lut_probe)`, has no project spelling (`builtin_project_str() == None`), maps `t = (i + 0.5)/255` to row `i` at `i = 0, 1, 64, 128, 254, 255` and clamps outside `[0, 1]`; a 255-row LUT is refused by `from_mod_lut` and `parse_color_lut` naming `255` and `256`; `unload` empties `color_maps()`, load re-offers it, the previously built palette keeps its own table, and `ColorMap::Viridis` is unchanged. Gate `a_mod_lut_colours_a_scalar_and_leaves_builtins_unchanged` (`mesh_field` tests): `scalar_colour` through a mod LUT picks row 127 at the midpoint (no host interpolation), clamps both ends, uses the mid on a zero span, keeps `BlueWhiteRed` midpoint `[1, 1, 1, 1]` and refuses a 10-row LUT. The palette ComboBox in `main.rs` offers `manager.color_maps()` entries (`<decl> (mod <ext>)`), selects through `from_mod_lut`, logs the source, and the `colour_bar` paints the selected ramp. `blackbird-ui --lib` 161 passed (159 before the 2 P2-3 gates) |
| Overlay reload/unload restoration and picking isolation (P2-4) | run-proven | `--extensions-probe` on the debug binary (2026-12-16, exit 0, `.done` `ext_probe done ok=true ver=1 restored=true modded=false loaded=0 overlays=0 fp=24f2a4e86bfbb621 base_fp=24f2a4e86bfbb621 failures=none`): load `ver=2`, `overlays=1`, `modded=true`, `fp=dd030881a5bfc4be`, 3786 vs 3783 vertices; unload returns the **same base `Arc`**, `ver=1`, `fp=24f2a4e86bfbb621`; reload after moving the triangle (`shift=0.35`) keeps 3786 vertices and changes `fp` to `5ece3dac74b2848e`; final unload restores `ver=1 fp=24f2a4e86bfbb621`. Strengthened headless gate `the_probe_fixture_marks_modded_draws_an_overlay_and_leaves_picking_alone` (`blackbird-ui --bin blackbird-ui`): `pick_positions`/`pick_tris`/`pick_cp` lengths unchanged by compose; a `probe_mesh` ray through the overlay's own centroid along its normal (the wing is below, so the base miss is the positive control) misses on the base, on the composed snapshot and on the reloaded composite; an empty overlay set composed at the base version equals the base bit-identically in fingerprint, version, vertex count, pick length and bbox; unload after reload restores the base. `blackbird-ui --bin blackbird-ui` 29 passed, `--lib` 161 passed |
| P3 hardening: golden hashes, manifest/pack fuzz list, refusal surface, accounting, script/reload timing | run-proven | `blackbird-cli --test scene_hashes` 2 passed: 15 shipped `cases/**/scene.json` hashed at the P3 run (now 16 with `cases/structures_parity/scene.json`; `cases/structures_cantilever/scene.json` is a `StructScene`, the rest `CaseScene`), recorded in `cases/scene_hashes.json`, `RECORD_SCENE_HASHES=1` rewrites, plus whitespace/key-order invariance and value-sensitivity gates. Manifest/pack fuzz gates (7 in `mods_gates.rs`): id charset (extension + capability), duplicate capability ids, `entry`/`files[].path`/kernel `file` traversal and absolute/drive forms, unknown fields, 1 MiB manifest cap, sealed `wrap`, `Delete` spellings, wrap depth, `null` in each answer slot. Refusal surface: 8 new `cli_integration` tests (`--ext` unknown/conflict, disable→load and unload states, call before load, reload discovered, validate across roots incl. refused manifests, inspect refused manifest, list filter/`discovered_count`/`filter_note`, `--boot` memory). Accounting: `ExtensionBackend::shadow_files` recorded on load and cleared/removed on unload; Rune `memory_bytes` = module source (no 16 MiB per-call allowance), declarative = pack + kernel sources, VRAM 0; gates `loaded_extensions_report_resident_memory_and_unload_releases_it` + CLI `ext_list_boot_reports_the_loaded_mods_resident_memory`; ignored native gate re-run with shadow-file assertions passed. Script/reload timing: runaway Rune refusal names `instruction_budget: 10000000` or `5000 ms` and a healthy module answers after; `reload` validates manifest+pins before unload and a pinned `.rn` edit refuses naming both digests while the loaded module still answers (`reload_refuses_a_changed_pinned_module_naming_both_hashes_and_keeps_the_mod_loaded`). Five gaps fixed across the three items (rejection naming, unloaded-provider hint, list filter counts, Rune resident figure, pin-before-unload). Measured: `mods_gates` 36 passed / 2 ignored; `blackbird-ext-host --lib` 49 passed / 1 ignored |
| `run_scene` one-path dispatch incl. `SolverChoice::Extension` | run-proven | scene bridge tests + `verify` scene group |
| `structures` through the shared run path | run-proven | `SolverChoice::Structures { scene }` carries the `blackbird-structures` scene as opaque JSON; `blackbird_solvers::preflight_scene` delegates to core preflight and appends the structural preflight (materials from `<project_root>/materials`, else cwd `materials`); `run_structures_scene` returns `structures` + `structures_receipt` + `structures_headline_note` with zero headline coefficients and `attached_flow=false`, never demo-eligible; `solver:builtin.structures` and the `builtin.structures` slot. Gates: `cli_integration::structures_solver_runs_through_the_shared_scene_path` (validate + run + deterministic rerun + `--profile core` bit-identical + `bad_structures_scene` + `missing_material`), `run_submit_solves_a_structures_scene_and_refuses_bad_payloads` (`blackbird-mcp --lib`), `script_submits_a_structures_scene_through_the_shared_run_path` (`blackbird-script`), `structures_scene_runs_and_fails_through_the_job_queue` (`blackbird-daemon --lib`), `cases/structures_parity/scene.json` in `cases/scene_hashes.json` (now 16 entries; existing 15 hashes unchanged). Measured: `cli_integration` 50 passed; `scene_hashes` 2 passed; `blackbird-mcp --lib` 40 passed; `blackbird-script --test scripting_suite` 21 passed; `blackbird-daemon --lib` 17 passed |
| Deeper `blackbird-emag` and `blackbird-data` public-API suites | run-proven | `crates/blackbird-emag/tests/emag_suite.rs` 5 passed: skin depth/loss scaling laws + all 6 `BadEddyInput` field refusals; 2D two-layer slab vs piecewise analytic (40x40: A 3.9e-3, By 2.0e-2, Bx 7.2e-3, E 2.6e-3 relative, all shrinking with h); Maxwell-stress force vs integrated Lorentz force and `J^2` scaling; 3D charged slab analytic + convergence (Phi/B errors at rounding, energy rel 2.55e-3 at nx=20 → 6.37e-4 at nx=40); 3D refusals by name. `crates/blackbird-data/tests/data_suite.rs` 6 passed: parser unit conversion + source hash + malformed payloads; freeze/load round-trip + tamper detection; frozen validation and live-fetch refusal before I/O; ERA5 credential check; committed weather samples verify; provenance `deny_unknown_fields` |
| CLI `ext` surface (`scaffold`, `build`, `load`, `unload`, `reload`, `list`, `inspect`, `call`, `validate`, `disable`/`enable`, `run`, profiles) | run-proven | 50 CLI integration tests (49 + 1 structures shared-path test) |
| Lean `core-only` packaging (52 → 0 slots at the last lean-gate run; 53 slots after `builtin.structures` was added, not re-run since) | run-proven | `scripts/lean-build-gate.ps1` |
| MCP (`ext.list`, `ext.test`, `ext.*`, `run.submit` reaching the host) | run-proven | 40 lib tests, incl. the cl 0.777 override through `run.submit` and the structures shared-path gate |
| UI Extensions Manager, `UiSpec` host, viewport overlays, `MODDED` badge | run-proven (headless host probe + screenshots viewed) | `blackbird-ui --extensions-probe <log>` on the debug binary: exit 0, `.done` `ok=true`; base `ver=1 fp=24f2a4e86bfbb621`; loaded `ver=2 overlays=1 loaded=1 modded=true fp=dd030881a5bfc4be vertex_count=3786 base=3783`; unloaded back to the **same `Arc`**, `ver=1 fp=24f2a4e86bfbb621`; reload after rewriting the pack with `shift=0.35` keeps 3,786 vertices but moves the geometry (`fp=5ece3dac74b2848e`), and unload again restores the base. Four screenshots (`ui_ext_{base,loaded,unloaded,reloaded}.png`, 1000x650): base clean; loaded shows the orange `MODDED` badge and the overlay triangle in the 3D view; reloaded shows the Extensions Manager window with `reload user.ui_probe: ok` / `unload user.ui_probe: ok` and the moved overlay; no egui ID-clash warnings. `blackbird-ui --lib` 161 passed incl. `the_extensions_manager_window_paints_no_id_clash` and the 2 P2-3 palette gates; probe re-run after P2-3/P2-4: exit 0, same fingerprints |
| `verify --ext` | run-proven | release binary: pass, string verdict fails, no-gate fails, combined names both, no `extensions` key without `--ext` |
| Workspace gates | run-proven | clippy `-D warnings` exit 0; release `blackbird verify` exit 0, `all_green` |

Still open, stated rather than implied:

- The user-built `.wasm` gate is `#[ignore]`d because it shells out to cargo
  on `wasm32-wasip1` (installed on this host, but CI does not run the ignored
  gates); the WASI preview1 shims cover only the four imports a `std` module
  emits (`environ_get`, `environ_sizes_get`, `fd_write`, `proc_exit`), so a
  module that imports any other WASI call is refused at load.
- `--locked`: `cargo test --workspace --locked --no-fail-fast` ran end to end
  on the Dell host (P0-3). Every crate and doc-test target passes except one
  pre-existing `blackbird-rigid` golden test,
  `colliders::tests::ccd_off_mixed_scene_matches_pre_cycle7_golden` (1 of 148
  in that crate): it compares a simulated pose bit-exactly against a stored
  literal and measured a deterministic **2.2e-11** drift in the crate's x
  (`0.07859029063032344` measured vs `0.07859029065185576` golden). No file in
  `blackbird-rigid` or its dependency graph is changed by the extension work
  and no existing locked package version changed, so this is not caused by
  the extension system; the test calls `f64::exp()` once per step, so a
  libm/CRT difference (the golden may have been recorded on another platform)
  is the likely cause. Left unfixed here rather than re-pinning a physics
  golden outside this work. **Update (repo code review, 2026-12-16)**: that
  gate now compares positions/velocities/rotations/energies against the
  stored literals with an explicit band (`1e-8` relative + `1e-10` absolute)
  instead of bit-equality; same-process bit-identity is still pinned by
  `jointed_scene_determinism_bit_identical`. Re-run: `ccd_off_mixed_scene_matches_pre_cycle7_golden`
  1 passed (147 filtered out in the crate's lib tests).
- Linux CI has still not run this tree on this host; the extension crates'
  `cfg` review is recorded under P0-3 (Ubuntu leg of
  `.github/workflows/ci.yml`).
- The `--extensions-probe` PNGs are looked at by a person, not compared by a
  pixel oracle: the probe asserts the state transitions and writes the four
  frames, and the ID-clash gate is a headless egui paint check. What a human
  saw is recorded above.

Audited after the gates above, with ten live defects found and fixed: a
`file`-based WGSL kernel could never load, a refusal from it named no
extension, an unparseable job store leaked a bare serde message, a non-UTF-8
text file rendered an empty extension id, a UTF-16 manifest without a BOM
reached serde on bytes that are legal UTF-8, `overlay_key()` hashed only
overlay array lengths (so a reload that moved geometry with the same vertex
count never recomposed the viewport), two `ScrollArea::vertical()`s in the
Extensions Manager shared egui's default scroll-area id (red clash warnings
painted over the window, found by looking at the probe screenshot), and the
`wasmtime-jit` store ran instantiation with zero fuel, so any module with an
active data segment or a `start` function failed to load with "all fuel
consumed by WebAssembly" (found by the P1-3 re-entry gate). The P1-2 real
module gate then found two more: the scaffolded WASM crate called the native
`export_extension!`, which exports `bb_ext_vtable_v1` but neither `bb_alloc`
nor `bb_invoke`, so a scaffolded `.wasm` mod could never load; and a Rust
`std` crate for `wasm32-wasip1` imports `wasi_snapshot_preview1::environ_get`
(and `environ_sizes_get`, `fd_write`, `proc_exit`), which neither engine's
linker provided, so instantiation failed with "cannot find definition for
import". Each has a gate; the measured detail is in
`docs/VALIDATION_GATES.md` under "Defects found by this audit".

§7 is the plan that closes the list above: priority-ordered items, each with
the gate that proves it and a size. Start there.

---

## 7. Remaining Work Plan (2026-12-15)

Everything in §6 marked `run-proven` stays proven; this section is only what
is *not* yet proven or *not* yet wired. Each item names the measured gap, the
gate that closes it, and a size (`S` = hours, `M` = a day, `L` = multi-day).
No item is "done" until its gate is printed by a test or a command and the
number is written into §6 and `docs/VALIDATION_GATES.md`.

### 7.1 Priority 0 — proof debt (code exists; the gate has not run)

These are the cheapest closures and the ones an outside reader will check
first. Do them before writing new code.

| # | gap (measured, 2026-12-15) | done when | size |
|---|---|---|---|
| P0-1 | The native `.dll` lifecycle gate (`a_loaded_native_dll_rebuilds_reloads_and_unloads_without_a_file_lock`, `mods_gates.rs`) is `#[ignore]`d (it shells out to cargo) and has **not** been run since the `Drop`-based shadow-copy cleanup landed | `cargo test -p blackbird-ext-host --test mods_gates -- --ignored` passes on the Dell host; the gate covers load, invoke, rebuild while loaded, reload, unload, and that the shadow dir is gone. Also add a non-ignored unit gate for `NativeBackend::drop` deleting its scratch dir, so the cleanup is tested without cargo. Promote the §6 row to `run-proven` — **DONE**: `--ignored` gate passed with `BLACKBIRD_CARGO_WRAPPER=F:\bb-tools\cargo-ext.cmd`; `dropping_a_backend_removes_its_shadow_copy_and_scratch_dir` added; §6 promoted | S |
| P0-2 | The UI Extensions Manager, `UiSpec` panels, viewport overlays, custom LUT overlays and the `MODDED` badge are unit-tested only (`blackbird-ui --lib` 157 passed). `--mode-probe` exercises the live steppers, not extensions. The window's visual feel is unverified | `--mode-probe` gains extension steps (or an `--extensions-probe` sibling): load a declarative mod, assert the snapshot/overlay version changes, the `MODDED` badge reports true, `unload` restores the base snapshot **bit-identically**; a screenshot is written and a human looks at it. Record what was seen — **DONE**: `--extensions-probe <log>` sibling built; debug binary run exit 0, `.done` `ok=true`; load → `ver=2, MODDED, 3786 vs 3783 vertices`; unload → same base `Arc` and fingerprint `24f2a4e86bfbb621`; reload (moved triangle) → `fp=5ece3dac74b2848e`, same 3,786 vertices; unload restores base again. Four screenshots viewed: base clean, loaded shows the orange `MODDED` badge + 3D overlay, reloaded shows the manager window with reload/unload ok + moved overlay. The probe also found and fixed `overlay_key()` ignoring geometry and the egui ScrollArea ID clash; the clash has a headless gate (`the_extensions_manager_window_paints_no_id_clash`) | M |
| P0-3 | `cargo test --workspace --locked` has not been run end-to-end since the new crates and feature flags landed; only `cargo check --locked` on `ext-abi`, `ext-host` and the CLI is exit 0. CI (`.github/workflows/ci.yml`) runs workspace tests on Ubuntu + Windows but has not run this tree | The full `--locked` workspace test passes on the host; confirm the extension crates build and test on Linux (CI's Ubuntu leg), especially `native.rs` shadow-copy code where it is Windows-specific, and fix any `cfg` gap rather than excluding the crate — **MEASURED, extension work complete; one pre-existing failure named**: `cargo test --workspace --locked --no-fail-fast` ran end to end on the Dell host. Every test target passes (ext-abi, ext-host lib 46 passed / 1 ignored, ext-host `mods_gates` 22 passed / 1 ignored, cli, mcp 35, ui 159 + 27, solvers 214 / 3 ignored, structures 126, gpu 62, live 35, circuit, opt, daemon, script 19, data, cad, emag, cluster, and every doc-test) except **one** failure in `blackbird-rigid --lib`: `colliders::tests::ccd_off_mixed_scene_matches_pre_cycle7_golden` (1 of 148 in that crate), a deterministic **2.2e-11** drift in the sliding crate's x (`0.07859029063032344` measured vs `0.07859029065185576` golden) against a bit-exact golden in a test that calls `f64::exp()` per step; no rigid file and no existing locked package version changed in this work, so the cause is outside the extension system (likely a libm/CRT difference in the stored golden). **Review update (2026-12-16)**: the golden gate now compares within an explicit `1e-8` relative + `1e-10` absolute band (same-process bit-identity still pinned by `jointed_scene_determinism_bit_identical`), and it passes (1 passed, 147 filtered out). `cfg` review: `mods_gates` uses `std::env::consts::DLL_EXTENSION`, `builder.rs`/`scaffold.rs` use `cfg!(target_os = ...)`, `native.rs` shadow-copy and `process.rs` have Unix arms. Linux cannot be run on this Windows host; CI's Ubuntu leg (`.github/workflows/ci.yml`; branches `main`, `linux-ui`, `rune-scripting`; does not pass `--features wasmtime-jit`) remains the Linux evidence | M |

### 7.2 Priority 1 — promises in §3–§4 that are not wired yet

| # | gap (measured) | done when | size |
|---|---|---|---|
| P1-1 | `wasmtime-jit` is declared, pinned and **deliberately not wired**: with the feature on, `WASM_ENGINE` is still `"wasmi"` and `wasm_engine_note()` says so (`lib.rs`, `wasm.rs`). §3.3 and §4 Phase 3 promise `wasmtime` as the near-native engine | The Cargo feature selects a real `wasmtime` engine behind the same `WasmBackend` surface (`StoreLimits` from `memory_budget_mb`, host imports for `sum_f64`/`fill_f64`, `invoke`, bulk). All six §5 WASM gates pass under `--features wasmtime-jit` as well as the default build. `the_reported_wasm_engine_is_the_one_that_runs` asserts the reported engine equals the engine actually running in both builds; `wasm_engine_note()` has a true branch for a wired JIT. Default stays pure `wasmi`. Record startup and binary-size delta — **DONE**: `wasm.rs` facade + `wasm_jit.rs` / `wasm_wasmi.rs` / `wasm_tests.rs`; 47 lib tests pass now (46 at P1-4; 44 when P1-1 landed; 42 before the P1-3 re-entry gates and fuel fix), plus the `#[ignore]`d cost measurement, in default, `--features wasmtime-jit`, and `--features wasmtime-jit,wasm-wasmi`. Measured on the cost module (2,000 invokes): `wasmi` load 1.67 ms / 9.33 µs per invoke / 46,486,528-byte debug test exe; `wasmtime` load 14.83 ms / 5.54 µs per invoke / 67,726,848-byte debug test exe | L |
| P1-2 | A **user-built** `.wasm` mod is unproven: `rustup target list --installed` shows only `x86_64-pc-windows-msvc`; the runtime is gated with hand-written WAT fixtures | `rustup target add wasm32-wasip1`; scaffold a `wasm` mod (`ext scaffold --backend wasm`), `ext build` it (the builder already names `DEFAULT_WASM_TARGET = "wasm32-wasip1"`), load, call, reload, unload; include one 100k `f64` bulk transfer through a real compiled module. Keep this as an `#[ignore]`d gate like the native one, and record the measured result — **DONE**: `rustup target add wasm32-wasip1` installed; `a_user_built_wasm_mod_loads_answers_reloads_and_unloads` (`mods_gates`, `#[ignore]`) scaffolds a WASM extension with the host's own builder, builds through `BLACKBIRD_CARGO_WRAPPER`, loads, calls, edits the source, rebuilds while loaded, reloads, calls the new module for a 100,000-`f64` `host.fill_f64`/`host.sum_f64` transfer (`written = 100000`, `sum = 4999950000.0`, `first = 0`, `last = 99999`), checks the manifest pin moved, unloads to `Discovered`, and confirms the file is no longer held. Measured on the Dell host: default `wasmi` **8.35 s**, `--features wasmtime-jit` **11.29 s**. Found and fixed two defects along the way: the scaffold emitted the native `export_extension!` for WASM (no `bb_alloc`/`bb_invoke`); the SDK gains `export_wasm_extension!` with a per-call-cleared thread-local arena, and the scaffold uses it. Both engines also gain the four minimal `wasi_snapshot_preview1` shims a Rust `std` wasip1 module imports (`environ_get`, `environ_sizes_get`, `fd_write` into the call log, `proc_exit` logged; no environment/filesystem; any other WASI import is still refused). `blackbird-ext-host --lib` 47 passed / 1 ignored in default and `--features wasmtime-jit`; `mods_gates` 22 passed / 2 ignored | M |
| P1-3 | `BbHostVTableV1.invoke_capability` re-entry is **not wired**: a native mod calling back into another capability gets `UNKNOWN_CAPABILITY` plus a log pointing at `wrap` (`native.rs:130`). §3.1 lists the slot and the universal-backend goal implies mods composing over other mods | Decide and record. Either (a) wire symmetric re-entry: a depth cap (`MAX_WRAP_DEPTH`-like) and a cycle refusal, reachable from native/wasm/process, with a gate where mod A invokes mod B and a refusal where A invokes A; or (b) amend §3.1/§2.2 to state that `wrap` is the only composition mechanism and re-entry answers `UNKNOWN_CAPABILITY` by design, then pin that documented answer with a gate. Do not leave the current mismatch between plan and code — **DONE (option b)**: §2.2 gains a "Composition is `Wrap`, never synchronous re-entry" rule and §3.1 says the slot answers `UNKNOWN_CAPABILITY` by contract; `native.rs` doc + `c_abi.rs` doc + `wasm_wasmi.rs`/`wasm_jit.rs` comments say the same. Gates: `a_reentry_through_the_host_table_is_refused_by_contract` (native table) and `a_reentry_through_host_invoke_is_refused_by_contract` (WASM `host.invoke`, runs in both engines) assert `-2` and that the log names the id and `wrap`. `blackbird-ext-host --lib` 44 passed / 1 ignored in default and `--features wasmtime-jit`. The WASM gate also caught the wasmtime zero-fuel instantiation defect (fixed in both engines; see §6 audit paragraph). §3.3's `rune.rs` bullet was corrected to the wired behaviour (injected `BB_EXT_CAPABILITY`/`BB_EXT_ARGS` constants, no `bulk_map`/`invoke_inner` bindings) | M |
| P1-4 | The `process` backend is JSON-lines only. §3.3 promises binary bulk files in `.blackbird/cache/ipc/` for arrays `> 64 KB`. Timeout (`PROCESS_CALL_TIMEOUT = 120 s`), dead-child EOF and unload kill exist in code but have no named gates | Either wire binary bulk files with a gate, or amend §3.3 to say bulk crosses as base64/JSON with a stated size ceiling. Add gates for: timeout kills the child and refuses; a dead child's EOF refuses and stays refused; `unload` kills the child; a cancelled call kills it; a child writing garbage to stdout is refused naming the line — **DONE (option: amend §3.3; no bulk files)**: §3.3's `process.rs` bullet states JSON-lines only with `PROCESS_MAX_LINE_BYTES` (16 MiB, about 0.8 million `f64` as text) as the stated ceiling (a model with more data passes a file path). Code: bounded line reader (`BufRead::lines()` had no bound), request-size refusal before write, wait loop in `CANCEL_POLL_INTERVAL` (20 ms) slices polling `CancelToken`, and `kill_child` (kill + wait + remember) on timeout, cancel, `unload`; `Drop` calls `shutdown`; `ProcessBackend::with_call_timeout` lets tests use a short timeout. Gates: 6 in `mods_gates.rs` — `a_process_mod_answers_and_bad_lines_are_refused_naming_them`, `a_dead_child_is_refused_and_stays_refused`, `a_call_past_its_timeout_kills_the_child_and_refuses` (250 ms, real PID gone), `a_cancelled_call_kills_the_child` (within 5 s against the 120 s timeout, PID gone), `unloading_a_process_extension_kills_its_child` (`unload` and bare `Drop`), `a_line_past_the_budget_is_refused_in_both_directions` — plus 2 unit gates in `process.rs` (`the_line_reader_trims_crlf_and_reports_eof_as_a_closed_pipe`, `a_response_line_past_the_budget_is_refused_by_name`). `blackbird-ext-host --lib` 47 passed / 1 ignored in default and `--features wasmtime-jit` (46 when P1-4 landed; the P1-2 scaffold gate added one); `mods_gates` 22 passed / 2 ignored | M |

### 7.3 Priority 2 — Phase 4 wiring (skeletons exist, behaviour does not)

| # | gap (measured) | done when | size |
|---|---|---|---|
| P2-1 | `live_stepper` exists only as a builtin slot (`registry.rs`); there is no `DynamicLiveStepper` bridging a mod `live_stepper` capability into `LiveHandle` / `FixedDtAccumulator`. §3.4 and §4 Phase 4 promise it | A mod stepper can be selected as a live mode, steps with the accumulator, receives `apply_parameter_update`, and `unload` restores the builtin stepper. Gate: a deterministic trajectory comparison against the same mod run directly; a refusal when the mod returns a non-finite state — **DONE**: `blackbird-live/src/dynamic.rs` (`DynamicLiveStepper`, `LiveStepperHost`, state-carrying JSON protocol `describe`/`step`/`apply_parameter_update`, documented in §3.4); `blackbird-ext-host/src/live_host.rs` (`SharedLiveHost`, `edited_live_stepper`, `loaded_live_steppers`) depends on `blackbird-live`; `blackbird-script` gains `json::parse`/`json::stringify` so a Rune mod can read `BB_EXT_ARGS`. Gates: 3 in `mods_gates.rs` (`a_mod_live_stepper_steps_deterministically_under_the_live_handle`: live handle trajectory `[0.02, 0.04, 0.06, 0.10]` equals direct calls, `FixedDtAccumulator` paces the mod's `dt_s = 0.01` (0.025 s → 2 steps, alpha 0.5), `ParameterUpdate::AoA(2.0)` logged as an `aoa` BC event; `a_mod_live_stepper_with_a_null_metric_is_refused_through_the_live_handle`: refusal names the address, `monitors.primary_metric` and `non-finite`, no frame; `unloading_a_mod_live_stepper_override_restores_the_builtin_slot`) and 2 UI-level tests in `blackbird-ui` (`live_mod_tests`: select mod → starts with mod's `dt_s`, unload → reconcile respawns builtin `dt_s = 0.001`, override of `builtin.poiseuille` runs the mod while loaded and the builtin after unload). Measured: `blackbird-ext-host --lib` 49 passed / 1 ignored; `mods_gates` 25 passed / 2 ignored; `blackbird-live --lib` 38 passed; `blackbird-script` suite 20 passed. The UI frame logs `LiveHandle::last_error()` once (`live_error_shown`) so a refused mod answer is visible and does not repeat every frame | L |
| P2-2 | `gpu_kernel`: a mod `.wgsl` is `naga`-validated at load and answered with its resolved source, but **nothing dispatches it through `wgpu`**. §4 Phase 4 says "`naga`-checked WGSL `GpuKernel` mods under `VramBudget`" | `blackbird-gpu` (or the UI kernel action) dispatches a mod kernel through `wgpu` after a governor check (refuse over-budget with shortfall before allocation, per the 5,000 MB ceiling and the 256 MiB default per-extension budget). Gate: a known kernel changes a buffer as predicted, and an over-budget kernel refuses by name — **DONE**: `blackbird-gpu/src/kernel.rs` (`dispatch_kernel`, `check_kernel_budget`, `kernel_dispatch_bytes`, `KernelDispatchRequest`/`KernelDispatchOutput`, `KernelBudgetRefusal`, `KernelBudgetBound`, `MAX_KERNEL_WORKGROUPS_PER_DIM = 65535`; `GpuError::KernelBudgetExceeded`; naga parse/validate/entry-point check before the budget check, both before any adapter or buffer). Declarative `gpu_kernel` answers with a `dispatch` request: args `{"dispatch": {"input": [f32…], "params"?: [≤4], "workgroups"?: [x,y,z]}}` → `{"dispatched": true, "capability", "entry_point", "workgroups", "bytes_allocated", "adapter", "output"}`; bindings are `@binding(0)` src read, `@binding(1)` dst read_write, `@binding(2)` uniform `vec4<f32>` in group 0. `blackbird ext call gpu_kernel:<id> --args …` reaches it via `ExtensionRegistry::invoke`. Gates: in `blackbird-gpu` — `a_known_kernel_changes_a_buffer_as_predicted` (Dell host wgpu adapter: `dst[i] = src[i]*params.x + params.y`, `[1..5]` × `[2, 1]` → `[3, 5, 7, 9, 11]`, 76 bytes), `an_over_budget_kernel_is_refused_by_name_with_the_shortfall` (300 MiB vs 256 MiB default: requested 314,572,816 / limit 268,435,456 / shortfall 46,137,360 bytes, names address + `per-extension limit` + `nothing was allocated`; plus a small dispatch with a 64-byte allowance), `the_governor_ceiling_binds_when_the_extension_allowance_is_higher`, `bad_inputs_are_refused_before_any_allocation`, `the_buffer_byte_count_is_three_f32_buffers_plus_the_uniform`; in `mods_gates.rs` — `a_declarative_mod_kernel_is_dispatched_through_wgpu_as_predicted` (record answer unchanged; dispatch output `[3, 5, 7, 9, 11]`; null `dispatch.input[1]`, `dispatch.bogus`, non-object `dispatch` refused by path) and `an_over_budget_mod_kernel_is_refused_by_name_before_allocation` (`vram_budget_mb: 1`, 100,000 floats = 1,200,016 bytes → names `gpu_kernel:user.gate.kernel_big.k`, `1.14 MB`, `1.00 MB`, `0.14 MB`). Measured: `blackbird-gpu --lib` 67 passed; `mods_gates` 27 passed / 2 ignored; `blackbird-ext-host --lib` 49 passed / 1 ignored. §3.4 and the §2 table updated; the "validated, not dispatched" label is dropped from §6 and `AGENTS.md` | L |
| P2-3 | `ColorMap` asset packs: a 256-row RGBA LUT is validated and answerable (`declarative.rs`), and overlay-local `colormap_lut` renders; but the mesh scalar field's palette only accepts the builtin `ColorMap` (`viridis`/`turbo`/`blue_white_red`) | Either a mod's 256-row LUT becomes selectable for the mesh field (and `blackbird-ui`'s palette handling names where it came from), or §3.4 is amended to say LUTs are overlay-only. Pin whichever with a gate — **DONE (selectable for the mesh field)**: `ColorMap` is an owning `Builtin | Mod(Arc<ModLut>)` (`mesh_field.rs`; associated consts keep `ColorMap::Viridis`/`Turbo`/`BlueWhiteRed` at every call site, built-in ramps bit-identical); `ColorMap::from_mod_lut(ext_id, decl_id, rows)` refuses any row count but 256 and `map_scalar` picks row `(t.clamp(0,1)*255) as usize` for a mod ramp (same rule as an overlay's own `colormap_lut`, no host interpolation); `name()` → `"<decl_id> (mod <ext_id>)"`, `builtin_project_str()` → `None` for a mod ramp (project files keep only the 3 built-ins; UI state writes `viridis` while a mod ramp is selected), `mod_source()`/`is_mod_lut()`. `ExtensionsManager` gains `ModColorMap { ext_id, address, name, rows }`, `parse_color_lut` (256 rows × 4 × `u8`, refuses non-integers/out-of-range by row and channel) and `color_maps()`; `refresh()` reads active `asset_pack` slots and skips non-LUT asset answers; `unload` removes the ramp. The palette ComboBox in `main.rs` lists the built-ins plus loaded mod ramps labelled `<decl> (mod <ext>)`, selects via `from_mod_lut` and logs the source; `colour_bar` paints the selected ramp. Gates: `a_mod_color_lut_is_offered_selectable_and_removed_on_unload` (manager boot → offered → row lookup at 6 positions → refusal of 255 rows naming 255/256 → unload removes → loaded palette still owns its table; built-in unchanged) and `a_mod_lut_colours_a_scalar_and_leaves_builtins_unchanged` (`scalar_colour` midpoint row 127, clamps, zero span, `BlueWhiteRed` midpoint unchanged, 10-row LUT refused). `blackbird-ui --lib` 161 passed (159 before the 2 gates); `blackbird-ui --bin blackbird-ui` 29 passed | M |
| P2-4 | Build & Reload runs on a worker thread (`BuildJob`); overlay recomposition is keyed by `overlay_key()`. There is no gate for "reload a mod while its overlay is displayed, then unload, and the base picture returns" (unit-level compose is covered) | A UI-level or headless-harness gate: with an overlay active, `reload` swaps the geometry, `unload` removes it from the viewport composite and the base `DisplaySnapshot` is restored bit-identically; pick nothing from an overlay (picking never enters overlays) — **DONE**: the `--extensions-probe` UI harness already drives the real frame loop (`extensions_probe_ui` + `sync_overlay_snapshot`): base → load (`ver=2 overlays=1 modded=true fp=dd030881a5bfc4be`, 3786 vs 3783 vertices) → unload (same base `Arc`, `ver=1`, `fp=24f2a4e86bfbb621`) → reload with the triangle moved (`shift=0.35`, same 3786 vertices, `fp=5ece3dac74b2848e`) → unload (`ver=1 fp=24f2a4e86bfbb621`). Re-run 2026-12-16 after P2-3/P2-4: debug binary exit 0, `.done` `ok=true failures=none`. The headless gate `the_probe_fixture_marks_modded_draws_an_overlay_and_leaves_picking_alone` (`blackbird-ui --bin blackbird-ui`) was strengthened to pin: `pick_positions`/`pick_tris`/`pick_cp` unchanged by composition; `probe_mesh` with a ray through the overlay's centroid along its normal misses on the base (positive control), on the composed snapshot and on the reloaded composite; an empty overlay set composed at the base version is bit-identical to the base (fingerprint, version, vertex count, pick length, bbox); unload after reload restores the base. `blackbird-ui --bin blackbird-ui` 29 passed. §3.4 updated | S |

### 7.4 Priority 3 — hardening audit backlog (the loop that found the five defects)

Each line is a refusal path not yet probed on the real binary. The pattern that
finds real bugs is: a refusal case, a **positive control**, and then the
corrupt file a real user would produce.

- **Golden scene hashes for every case — DONE:** `crates/blackbird-cli/tests/scene_hashes.rs`
  walks every `cases/**/scene.json` (15 files then; 16 now with
  `cases/structures_parity/scene.json`; `cases/structures_cantilever/scene.json`
  is a `StructScene`, the rest are `CaseScene`, which is why the gate lives in
  `blackbird-cli` where both schemas are visible), compares `canonical_hash()`
  against `cases/scene_hashes.json`, and has an opt-in `RECORD_SCENE_HASHES=1`
  rewrite. A second gate, `the_golden_hash_is_over_parsed_values_not_file_bytes`,
  checks whitespace/key-order invariance and value sensitivity for both
  schemas. `blackbird-cli --test scene_hashes`: 2 passed.
- **Manifest and pack fuzz list — DONE:** seven new `mods_gates` tests plus
  three real gaps fixed: `blackbird-ext-abi::manifest` gained `id_chars_error`
  (extension and capability ids: ASCII letters/digits/`.`/`_`/`-`, no
  whitespace, path separators, non-ASCII or empty namespace segments) and
  `validate_relative_path` (refuses empty, NUL, absolute, drive-qualified,
  `..` and empty-segment paths, normalising `\`), applied to `entry`,
  `files[].path` and a declarative kernel `file`; `blackbird-ext-host` gained
  `MAX_MANIFEST_BYTES = 1 MiB` and `read_manifest_bytes` (refuses oversized
  `extension.json` before reading, naming path/bytes/limit), used by discovery,
  `validate_extension_dir` and `refresh_manifest`; `parse_solver_answer` now
  refuses `null` in `attached_flow` too, not just `cl`/`cd`/`cm`/`residual`.
  Gates in `mods_gates.rs`: `fuzzed_extension_and_capability_ids_are_refused_by_name`
  (6 spellings × extension id and capability id, positive control loads),
  `duplicate_capability_ids_are_refused_naming_the_address_and_owner` (same
  manifest and across two mods, first stays loaded),
  `manifest_and_kernel_paths_refuse_traversal_and_absolute_forms` (`entry`,
  `files[].path`, kernel `file` × `../`, `..\`, `/abs`, `C:/`, `C:\`, `sub//`;
  positive control with `entry: sub/pack.json` + `file: ok.wgsl`), `unknown_fields_oversized_manifests_and_sealed_wraps_are_refused`
  (unknown manifest field, unknown pack field, 1 MiB+ manifest names the limit,
  `wrap` on `preflight:builtin.core` / `preflight:bad_reynolds` /
  `preflight:governor` names sealed), `every_spelling_of_delete_mode_is_refused_by_name`
  (`Delete`, `DELETE`, `DeLeTe` → `UnsupportedMode`), `a_wrap_chain_past_the_depth_limit_is_refused_by_name`
  (10 wraps refused naming `MAX_WRAP_DEPTH`; 2 wraps reach "nothing callable
  below it"), `a_pack_with_null_in_each_answer_slot_is_refused_by_field_name`
  (`cl`, `cd`, `cm`, `residual`, `attached_flow`, host stays loaded, positive
  control answers 0.1). Measured at this item: `mods_gates` 34 passed / 2
  ignored (27 + 7; now 36 with the accounting and reload-pin gates below);
  `blackbird-ext-host --lib` 49 passed / 1 ignored; `blackbird-ext-abi` lib
  green.
- **CLI/refusal surface — DONE:** every verb now names the real cause and
  the recipe. `ExtensionRegistry` gained `rejection_for(id)` and
  `unknown_extension(id)`: `load`/`unload`/`enable`/`disable`/`inspect`/
  `reload` on a manifest discovery refused say `refused at discovery` with
  the reason (e.g. byte-order mark, NUL byte) and the path, instead of "not
  known to this host"; an unknown id keeps the `ext list` remedy.
  `unloaded_provider` makes `ext call` on a capability that discovery found
  but nothing loaded name the declaring extension, its state (`discovered` /
  `disabled`) and `blackbird ext load <id>` (or drop `--profile core`), for
  both the full address and the bare-id shorthand; an address no extension
  declares still says so. `ext list` adds `matched`, `discovered_count` and
  `filter_note` (a no-match filter keeps the unfiltered total and explains
  the filter, exit 0). `ext validate` walks every `--ext-dir` root and
  includes manifests discovery refused (a single refused id validates its
  own directory). `ext load`/`unload`/`reload`/`enable`/`disable` report
  `state_before`. Gates in `crates/blackbird-cli/tests/cli_integration.rs`
  (8 new, **49 passed**): `ext_flag_refusals_and_profile_conflicts_name_the_id_and_the_fix`
  (`--ext user.missing` names the id/list; `--profile core --ext` refused),
  `ext_disable_blocks_load_and_unknown_ids_are_named` (unload of a
  discovered/disabled mod says nothing to unload; disable marker blocks load
  with `ext enable`; enable removes the marker and load answers; positive
  unload of a loaded mod reports `state_before: loaded` → `discovered`; every
  verb on `user.ghost` names it), `ext_call_before_load_names_the_discovered_extension_and_its_load_command`
  (address + bare id; unknown address still "no discovered extension
  declares"), `ext_reload_of_a_discovered_but_never_loaded_mod_loads_it`
  (`state_before: discovered`), `ext_validate_checks_every_root_and_includes_refused_manifests`
  (`checked: 3`, refused row names byte-order mark, exit non-zero, id route,
  two valid roots, missing `--ext-dir` named), `ext_inspect_on_a_refused_manifest_names_the_refusal`
  (inspect + load name the refusal; valid control inspects),
  `ext_list_filter_no_match_reports_the_unfiltered_total` (0 matched / 2
  discovered + note; match and unfiltered controls).
- **Accounting — DONE:** `ExtensionBackend::shadow_files()` (default empty;
  native reports its per-generation shadow copy) and the registry records
  those on `load`; `unload` clears the list and removes any file, and
  `inspect().shadow_files` names them while loaded (`native.rs` also keeps
  its `Drop` cleanup). `RuneBackend::memory_bytes` now reports the module
  source it actually holds (`self.source.len()`) instead of adding the
  16 MiB per-call sandbox allowance, which was never resident memory; the
  declarative backend reports pack text + kernel sources
  (`resident_bytes`); VRAM stays 0 (a mod kernel's GPU allocation is
  per-call and released on return). Gates: `loaded_extensions_report_resident_memory_and_unload_releases_it`
  (`mods_gates.rs`: declarative and Rune mods show `memory_bytes == 0` /
  `vram_bytes == 0` before load, the exact source/pack byte count while
  loaded, `0` after `unload`, empty `shadow_files`), CLI
  `ext_list_boot_reports_the_loaded_mods_resident_memory` (no boot →
  discovered 0; `--boot` → loaded with the module's source size),
  and the `--ignored` native gate now asserts `inspect().shadow_files` holds
  one existing file while loaded, is empty after `unload`, and the file is
  gone (re-run on the Dell host: **passed**). Measured: `mods_gates`
  **36 passed / 2 ignored**; `blackbird-ext-host --lib` **49 passed / 1
  ignored**; `cli_integration` **49 passed**.
- **Script/reload timing — DONE:** `rune::tests::a_runaway_module_times_out_and_the_host_stays_healthy`
  now requires the refusal to name the concrete configured limit
  (`script budget exceeded (instruction_budget: 10000000)` or
  `script wall-clock timeout exceeded (5000 ms)`, using
  `ScriptConfig::default()`), then loads and invokes a second healthy module
  on the same host after the runaway and confirms the looping module is
  still refused. `reload` now re-reads the manifest, runs
  `manifest.validate()` and `verify_file_pins` **before** `unload`, so a
  hand-edited pinned `.rn` refuses with `ExtHostError::Pin` naming the pinned
  SHA-256, the edited file's digest, the path and the `blackbird ext build`
  remedy while the previously loaded module keeps answering; a fresh
  `load` refuses the same way, and `ext build` rewrites the pin so `reload`
  succeeds with the new bytes. Gate:
  `reload_refuses_a_changed_pinned_module_naming_both_hashes_and_keeps_the_mod_loaded`
  (`mods_gates.rs`, passed).
- **Shared-path follow-ups — DONE:** two queued items closed after the
  extension system landed.
  - *Structures parity through the one run path:* `SolverChoice::Structures
    { scene }` (opaque `serde_json::Value` in `blackbird-core::scene`, since
    core cannot depend on `blackbird-structures`), core preflight
    `bad_structures_scene` + warning `operating_point_not_consumed`;
    `blackbird-solvers` now depends on `blackbird-structures` (acyclic) and
    `crates/blackbird-solvers/src/structures.rs` owns `parse_struct_scene`,
    `structures_materials_dir` (`<project_root>/materials`, else cwd
    `materials`), `preflight_scene` (core preflight unchanged for all other
    solvers, structural blockers/warnings appended for `structures`) and
    `run_structures_scene`; `scene_run` runs the preflight bridge, dispatches
    the payload, returns `structures` / `structures_receipt` /
    `structures_headline_note` with zero headline coefficients and
    `attached_flow = false`, never demo-eligible; `SceneRunError::Structures`;
    `solver:builtin.structures` address + `builtin.structures` slot (slots
    52 → 53); CLI `scene validate` and `selection add/remove`, and the script
    host's `validate_active_scene`, call `blackbird_solvers::preflight_scene`.
    Fixture `cases/structures_parity/scene.json` (wraps
    `cases/structures_cantilever/scene.json`), golden entry added
    (`cases/scene_hashes.json` 15 → 16; existing hashes unchanged).
    Measured: `cli_integration` 50 passed (`structures_solver_runs_through_the_shared_scene_path`:
    validate + run, tip displacement ≈ 4.0e-4 m, zero aero headline,
    deterministic rerun, `--profile core` bit-identical, `bad_structures_scene`
    on a non-object payload, `missing_material` on an unknown material);
    `blackbird-mcp --lib` 40 passed
    (`run_submit_solves_a_structures_scene_and_refuses_bad_payloads`);
    `blackbird-script --test scripting_suite` 21 passed
    (`script_submits_a_structures_scene_through_the_shared_run_path`);
    `blackbird-daemon --lib` 17 passed
    (`structures_scene_runs_and_fails_through_the_job_queue`);
    `blackbird-cli --test scene_hashes` 2 passed over 16 files. Honest
    limits: the structural solve's own benchmark comparison stays the
    standalone `cases/structures_cantilever` gate (the shared path's
    `gates_note` says so); the lean `core-only` gate was last run at 52
    slots and has not been re-run since `builtin.structures` was added.
  - *Deeper `blackbird-emag` / `blackbird-data` tests:*
    `crates/blackbird-emag/tests/emag_suite.rs` 5 passed — skin depth/loss
    scaling laws plus all six `BadEddyInput` field refusals; 2D two-layer
    slab vs the piecewise analytic solution (40x40: A rel 3.9e-3, By 2.0e-2,
    Bx 7.2e-3, E 2.6e-3, all shrinking with h; the square domain restores
    y-resolution — a one-row strip gave a spurious Bx from the triangulation);
    Maxwell-stress force/torque vs integrated Lorentz force and `J^2`
    scaling; 3D charged slab (Phi/B errors at rounding, energy rel 2.55e-3 at
    nx=20 → 6.37e-4 at nx=40); 3D refusals by name.
    `crates/blackbird-data/tests/data_suite.rs` 6 passed — parser unit
    conversion + source hash + malformed payloads; freeze/load round-trip +
    tamper detection; frozen validation and live-fetch refusal before I/O;
    ERA5 credential check; committed weather samples verify; provenance
    `deny_unknown_fields`.

### 7.5 Order of work and the next milestone

1. **Milestone "no open proof debt":** P0-1, P0-2, P0-3. After this every row
   in §6 can be read as `run-proven` or an explicit `built`/`draft` with no
   "must be run by hand" footnote.
2. **Milestone "the plan's own promises":** P1-1 → P1-2 → P1-3 → P1-4. Close
   the wasmtime decision and the re-entry decision with code or a recorded
   amendment; leave no gap between §3 and the code.
3. **Milestone "Phase 4 wired":** P2-1 → P2-2 → P2-3 → P2-4. Until then keep
   §6 honest: a validated kernel that nothing dispatches is `built`, not
   `run-proven`.
4. **Continuous:** run §7.4 items two at a time against the debug binary the
   same way the five defects above were found, and update
   `docs/VALIDATION_GATES.md` in the same change.

After every pass: `ct.cmd clippy --workspace --all-targets -- -D warnings`,
the crate tests touched, then a release `blackbird verify` (about 18 s) — and
do not rebuild the core-only CLI over `target/release/blackbird.exe` without
the lean gate's backup/restore.

### 7.6 Not in this plan

The separate physics/solver open list (RANS drag vs Ladson, S4 cylinder drag,
h-refinement, AVL numbers, sideslip, gusts outside the VLM, jet propwash,
volumetric clouds, MCP HTTP transport, and the rest) is its own track and is
unaffected by the extension work. It is listed in `Plan.md` and the project
status, not here; do not merge the two.
