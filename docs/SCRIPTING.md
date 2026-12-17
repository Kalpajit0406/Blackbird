# Blackbird Scripting Layer (`blackbird-script`, Rune 0.14.2)

Project Blackbird embeds **Rune (`rune = "=0.14.2"`, `MIT OR Apache-2.0`)** as its driver scripting language. Scripts orchestrate scenes, sweeps, and custom boundary/wind expressions one layer above the solver core—never in the solver hot path.

## 1. Language Subset

Scripts use standard Rune syntax (Rust-like `fn`, `let`, `if/else`, `for`, `loop`, structs/objects `#{ ... }`, template strings `` `...` ``).
- Entry point: `pub fn main() { ... }`.
- **Blocked at admission check**: `std::fs`, `std::process`, `std::net`, environment variables, FFI, and raw GPU/WGSL buffers. These modules simply do not exist in the Rune runtime Blackbird links, so referencing them is a compile error rather than a runtime guard.
- **Raw stdout is blocked too**: the context is built with `Context::with_config(false)`, so `std::io::print`, `std::io::println` and `std::io::dbg` are not installed. stdout carries the JSON result only. Use `log::info` / `log::warn`, which are captured in `ScriptOutcome.logs`.

## 2. Exposed Module Reference

| Module | Function | Description |
|--------|----------|-------------|
| `scene` | `scene::load(path)` | Loads & validates a project-relative `CaseScene` JSON (rejects `..` escapes and symlinked escapes). |
| `scene` | `scene::get(pointer)` | Reads a JSON-pointer field from the active scene. |
| `scene` | `scene::set(pointer, value)` | Patches a JSON-pointer field, re-validates, logs journal entry, returns new `scene_hash`. |
| `scene` | `scene::validate()` | Validates the active scene and ISA atmosphere; returns `{ valid, scene_hash, density_kg_m3 }`. |
| `run` | `run::submit(scene)` | Runs the scene through `blackbird_solvers::run_scene` **synchronously in the script host** (preflight first, then one CPU solver); returns `run_id`. It does not use the daemon queue. |
| `run` | `run::status(id)` | Returns `"completed"`, `"cancelled"`, or `"not_found"`. |
| `run` | `run::results(id)` | Returns `{ receipt, results }` for a stored run; fails loudly if the run was cancelled. |
| `run` | `run::cancel(id)` | Marks a run cancelled and **releases its results** (nothing is executing, so this is a discard, not an interrupt); returns `false` for an unknown id. |
| `sweep` | `sweep::polar(scene, aoa_start, aoa_end, step)` | Runs a parametric α-sweep and returns `{ airfoil, results_hash, alpha_step_deg, cl_max, alpha_at_cl_max, cd_min, points }`. The step is honoured exactly (a 0.05° step sweeps at 0.05°) and reported back, never rounded up; a zero or non-finite step, a non-finite bound or a reversed range is refused with the argument named. Panel solver only, by design. |
| `study` | `study::validate(path)` | Validates a project-relative design-study JSON against its base scene (same path scoping as `scene::load`; the study's `base_scene` resolves relative to the study file's directory). Returns `{ valid, study_name, base_scene, planned_samples, issues }`; every issue is a named `{ code, message }` pair — an invalid study is never a bare `false`. |
| `study` | `study::run(path)` | Samples the study's wing-planform variables (sweep or seeded Latin hypercube), solves every sample through the VLM, and returns the deterministic report (same study/scene/seed ⇒ same `samples_hash`). The wall-clock budget is enforced **per sample** via the runner's `on_sample` hook, so a study that would outlast the deadline refuses by name instead of running past it; `refused`/`failed` samples are report data, not errors. Journal entry `study.run` records the counts and hash. |
| `data` | `data::weather(lat, lon, time_iso)` | Returns a frozen weather record within 0.05° of the request, plus `requested_time_iso`. If none exists it tries one live Open-Meteo import and freezes it, reporting where: `frozen_path` on success, or `frozen_note` saying `NOT saved (...)` with the `blackbird weather` command that fixes it. The numbers are never invented, and a failed freeze is not silent. |
| `log` | `log::info(msg)` / `log::warn(msg)` | Bridged into `tracing` and captured in `ScriptOutcome.logs`. |
| `math` | `min`, `max`, `clamp`, `lerp`, `ln` | Minimal scalar math helpers for driver/profile expressions. |

## 3. Budgets, Timeouts, and Sandbox Limits

Defaults in `ScriptConfig` (`DaemonConfig.scripts`):
- `instruction_budget`: **`10,000,000`** VM instructions, enforced by `rune::runtime::budget::with`.
- `memory_limit_bytes`: **`16 MiB`** (`16 * 1024 * 1024` bytes), enforced twice: by `rune::alloc::limit::with` on the Rune heap, and by the host on the stored run results and captured logs (`ScriptHostState::stored_run_bytes`, a measured byte count).
- `wall_clock_timeout_ms`: **`5,000 ms`**, enforced by `recv_timeout` on the worker result channel plus `check_deadline` inside every native function.
- `seed`: **`0`** (deterministic by default).
- `DaemonConfig.scripts.enabled`: **`true`** for local use (set `false` on multi-tenant network deployments).

> [!WARNING]
> **Honest Sandbox Limitation**
> Rune's own untrusted-code sandbox is unfinished: limits hold only where the host VM budget and native functions cooperate. Blackbird enforces safety via:
> 1. **Admission check** (`blackbird script check`): compiles against the vetted context without executing; unexposed modules (`std::fs`, `std::net`, `std::process`, `std::io::print`) fail at compile time.
> 2. **Path-scoping**: `scene::load` rejects absolute paths, `..` escapes, and paths whose canonical target lies outside the project root (symlink escape).
> 3. **Instruction + memory + wall-clock budgets**: the VM runs on a worker thread wrapped in `rune::runtime::budget::with(...)` and `rune::alloc::limit::with(...)`, and the caller bounds the wait with `recv_timeout`.
> 4. **Worker threads cannot be killed.** A Rust thread cannot be pre-empted: when the wall-clock timeout fires, `run_script` returns `ScriptError::Timeout` immediately, but the worker keeps running until its next VM budget check (bounded by `instruction_budget`) or until the native call it is inside returns. A long native solve therefore cannot be interrupted mid-call; the deadline is checked between calls. Tests cover both: `budget_infinite_loop_fails_and_host_stays_responsive` and `cancelled_run_releases_its_results`.

## 4. Examples (`scripts/examples/`)

- [`polar_sweep.rn`](file:///F:/Blackbird/scripts/examples/polar_sweep.rn): Sweeps AoA `5..=15` step `1`, logs the `Cl/Cd` table, and returns `results_hash`.
- [`refine_and_rerun.rn`](file:///F:/Blackbird/scripts/examples/refine_and_rerun.rn): Runs a polar; if `cl_max` misses target by `> 3%`, updates the operating point and re-runs once.
- [`custom_wind.rn`](file:///F:/Blackbird/scripts/examples/custom_wind.rn): Defines a log-law wind profile `U(z)` with custom roughness `z0`, applies it to a scene, and submits a run.

## 5. CLI & MCP Usage

```powershell
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- script check scripts/examples/polar_sweep.rn
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- run scripts/examples/polar_sweep.rn
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- study validate cases/design_study_trainer/study.json
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- study run cases/design_study_trainer/study.json --out report.json
```
- **MCP hooks (`blackbird-mcp`)**: `script.run` (task-based, returns `task_id` immediately) and `script.check` (admission check), with project-directory path scoping; plus `design.study`, which runs a project-relative study JSON and returns the same deterministic report as the CLI.
- **UI hook**: Future desktop UI script-editor panel calls `blackbird_script::{check_script, format_script, run_script}`.
