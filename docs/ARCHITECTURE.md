# Blackbird Architecture

## 1. Design Principles

- **Library-First, Thin Adapters**: All simulation logic, scene hashing, atmosphere, and validation live in `blackbird-core`, `blackbird-cad`, `blackbird-solvers`, and `blackbird-gpu`. The CLI (`blackbird`), the daemon library (`blackbird-daemon`, no binary), and the MCP server (`blackbird-mcp`) are thin adapters over the same core API.
- **Headless by Construction**: Zero GUI dependencies in any crate. JSON over stdout/files/HTTP/stdio is the primary interface.
- **Deterministic & Replayable**: Fixed default seed (`0`), canonical SHA-256 scene hashing, immutable run receipts, and append-only `.jsonl` journals.
- **Fail Loudly**: Unspecified CAD units, non-watertight meshes, unknown future `schema_version`, or VRAM budgets exceeding `5,000 MB` fail immediately with structured diagnostics.

## 2. Crate Dependency DAG

```text
blackbird-cli ──┬──▶ blackbird-core (scene, ISA, CST, governor, receipts)
                ├──▶ blackbird-cad  (STL/PLY/OBJ/3MF intake, validation JSON)
                ├──▶ blackbird-solvers (2D Panel+IBL, NeuralFoil, VLM/LBM/FVM)
                └──▶ blackbird-gpu  (wgpu adapter probe, VRAM checks, WGSL)

blackbird-daemon ──▶ blackbird-core, blackbird-solvers, blackbird-gpu
blackbird-script ──▶ blackbird-core, blackbird-solvers, blackbird-daemon, blackbird-data
blackbird-mcp    ──▶ blackbird-core, blackbird-daemon, blackbird-script
blackbird-cli    ──▶ blackbird-script
blackbird-data   ──▶ blackbird-core
```

### Scripting Layer Position (Phase 1.5)
- `blackbird-script` (Rune `0.14.2`) sits **above** `blackbird-core` / `blackbird-solvers` / `blackbird-daemon` and **below** `blackbird-cli` / `blackbird-mcp` / future Desktop UI.
- Scripts are **never** in the solver hot path: they orchestrate scenes, sweeps, and custom profile expressions, while native Rust/WGSL performs all numerical solves.

## 3. Scene & Provenance Contract (`case.blackbird.json`)

Every simulation input is a single versioned JSON document:
- `schema_version`: SemVer string (currently `"0.1.0"`). Older known schemas migrate explicitly; unknown future schemas are rejected.
- `scene_hash`: Canonical SHA-256 over serialized scene state.
- `RunReceipt`: Written alongside every run (`run_id`, `scene_hash`, `solver`, `solver_version`, `seed`, `host_gpu`, `status`, `results_hash`, `headline_coefficients`).
- `JournalEntry`: Appended to `journal.jsonl` for every mutation (`actor`, `operation`, `parameters`, `resulting_scene_hash`).

## 4. Atmosphere Model (`blackbird-core::atmosphere`)

- Standard ISA (`T0 = 288.15 K`, `p0 = 101,325 Pa`, `rho0 = 1.225 kg/m³`, `L = 0.0065 K/m` up to `11,000 m`, isothermal lower stratosphere `11,000–20,000 m`).
- Supports `temperature_offset_k` (`ΔISA`).
- `geometric_altitude_m`, `pressure_altitude_m`, and `density_altitude_m` are always distinct fields.

## 5. Solver Tiers

| Tier | Crate / Module | Method | Hardware Target | Scope |
|------|---------------|--------|-----------------|-------|
| **0** | `blackbird-solvers::panel_2d` + `neuralfoil` | Drela (1989) linear-vorticity panel + IBL + NeuralFoil-style calibrated surrogate (second opinion only, not the real MLP) | CPU (`< 5 s` / polar) | 2D attached-flow airfoils; flags stall out-of-scope |
| **1** | `blackbird-solvers::vlm` *(Ph 1)* | Horseshoe VLM + strip-theory drag + Prandtl–Glauert | CPU (`< 0.1 GB`) | Full aircraft polars, stability derivatives (`M <= 0.6`) |
| **2** | `blackbird-solvers::lbm` + `blackbird-gpu` *(Ph 2)* | D3Q19 LBM, Esoteric-Pull, FP16 storage, Smagorinsky LES | RTX 3050 (`<= 5.0 GB`) | Separated/unsteady external 3D flow (`<= 90M` cells) |
| **3** | `blackbird-solvers::rans` | Cell-centred FVM, SA / k-omega SST, on a structured demo mesh built in code | CPU `faer` | Demo grids only; no Gmsh/CGNS mesh import yet |

## 6. Solver Selection in the Scene

- `CaseScene.solver` selects the solver; default `panel_2d`. Old scenes
  parse unchanged and keep their hash (default is not serialized).
- Variants: `panel_2d`, `vlm`, `propwash`, `unsteady`, `rans`,
  `lbm_poiseuille_cpu`, `gpu_lbm_bench`. Config structs are plain data
  in `blackbird-core`; solvers map them to their own config types.
- `airfoil` is optional. Panel scenes without one stop at preflight
  (`missing_airfoil`); VLM, RANS, and LBM scenes do not need it.
- `run_scene` runs the preflight checker first. Blockers
  (`missing_airfoil`, `bad_reynolds`, `bad_mach`, `bad_ncrit`,
  `bad_alpha`) stop the run before any solve.
- `RunReceipt.solver` names the solver (default `panel_2d` for old
  saved jobs).
- One dispatch, `blackbird_solvers::run_scene`, serves CLI, daemon, and
  script host for all CPU solvers. `gpu_lbm_bench` stays in the adapters
  because `blackbird-solvers` cannot depend on `blackbird-gpu`; it is a
  benchmark, not a validated body-flow solver.
- Headline coefficients: VLM = CL, induced CD, leading-edge CM. RANS =
  drag only, so headline CL/CM are zero and `attached_flow` is false;
  see the results JSON for the drag split. Residual: real for RANS,
  `0.0` (not tracked) elsewhere.
