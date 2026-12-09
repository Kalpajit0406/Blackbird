# Blackbird Scripting Layer (`blackbird-script`, Rune 0.14.2)

Project Blackbird embeds **Rune (`rune = "=0.14.2"`, `MIT OR Apache-2.0`)** as its driver scripting language. Scripts orchestrate scenes, sweeps, and custom boundary/wind expressions one layer above the solver core—never in the solver hot path.

## 1. Language Subset

Scripts use standard Rune syntax (Rust-like `fn`, `let`, `if/else`, `for`, `loop`, structs/objects `#{ ... }`, template strings `` `...` ``).
- Entry point: `pub fn main() { ... }`.
- **Blocked at admission check**: `std::fs`, `std::process`, `std::net`, environment variables, FFI, and raw GPU/WGSL buffers.

## 2. Exposed Module Reference

| Module | Function | Description |
|--------|----------|-------------|
| `scene` | `scene::load(path)` | Loads & validates a project-relative `CaseScene` JSON (rejects `..` escapes). |
| `scene` | `scene::get(pointer)` | Reads a JSON-pointer field from the active scene. |
| `scene` | `scene::set(pointer, value)` | Patches a JSON-pointer field, re-validates, logs journal entry, returns new `scene_hash`. |
| `scene` | `scene::validate()` | Validates the active scene and ISA atmosphere; returns `{ valid, scene_hash, density_kg_m3 }`. |
| `run` | `run::submit(scene)` | Enqueues a run through the daemon queue (1 GPU job at a time, VRAM governor enforced); returns `run_id`. |
| `run` | `run::status(id)` | Returns `"completed"`, `"cancelled"`, or `"not_found"`. |
| `run` | `run::results(id)` | Returns `{ receipt, results }` for a finished run. |
| `run` | `run::cancel(id)` | Cancels a run by `run_id`. |
| `sweep` | `sweep::polar(scene, aoa_start, aoa_end, step)` | Runs a parametric α-sweep and returns `{ airfoil, results_hash, cl_max, alpha_at_cl_max, cd_min, points }`. |
| `data` | `data::weather(lat, lon, time_iso)` | Returns frozen weather provenance & surface state (never a live API call during solve). |
| `log` | `log::info(msg)` / `log::warn(msg)` | Bridged into `tracing` and captured in `ScriptOutcome.logs`. |
| `math` | `min`, `max`, `clamp`, `lerp`, `ln` | Minimal scalar math helpers for driver/profile expressions. |

## 3. Budgets, Timeouts, and Sandbox Limits

Defaults in `ScriptConfig` (`DaemonConfig.scripts`):
- `instruction_budget`: **`10,000,000`** VM instructions
- `memory_limit_bytes`: **`16 MiB`** (`16 * 1024 * 1024` bytes)
- `wall_clock_timeout_ms`: **`5,000 ms`**
- `seed`: **`0`** (deterministic by default)
- `DaemonConfig.scripts.enabled`: **`true`** for local use (set `false` on multi-tenant network deployments).

> [!WARNING]
> **Honest Sandbox Limitation**
> Rune's own untrusted-code sandbox is unfinished: limits hold only where the host VM budget and native functions cooperate. Blackbird enforces safety via:
> 1. **Admission check** (`blackbird script check`): compiles against the vetted context without executing; unexposed modules (`std::fs`, `std::net`, `std::process`) fail at compile time.
> 2. **Path-scoping**: `scene::load` rejects absolute paths and `..` escapes.
> 3. **Instruction + wall-clock budgets**: VM runs on an isolated worker thread wrapped in `rune::runtime::budget::with(...)` and bounded by `recv_timeout` + deadline checks in native functions.

## 4. Examples (`scripts/examples/`)

- [`polar_sweep.rn`](file:///F:/Blackbird/scripts/examples/polar_sweep.rn): Sweeps AoA `5..=15` step `1`, logs the `Cl/Cd` table, and returns `results_hash`.
- [`refine_and_rerun.rn`](file:///F:/Blackbird/scripts/examples/refine_and_rerun.rn): Runs a polar; if `cl_max` misses target by `> 3%`, updates the operating point and re-runs once.
- [`custom_wind.rn`](file:///F:/Blackbird/scripts/examples/custom_wind.rn): Defines a log-law wind profile `U(z)` with custom roughness `z0`, applies it to a scene, and submits a run.

## 5. CLI & MCP Usage

```powershell
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- script check scripts/examples/polar_sweep.rn
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- run scripts/examples/polar_sweep.rn
```
- **MCP hooks (`blackbird-mcp`)**: `script.run` (task-based, returns `task_id` immediately) and `script.check` (admission check), with project-directory path scoping.
- **UI hook**: Future desktop UI script-editor panel calls `blackbird_script::{check_script, format_script, run_script}`.
