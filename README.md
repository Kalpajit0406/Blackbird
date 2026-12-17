# Project Blackbird

Blackbird is a physics simulation engine written in Rust, focused mainly on aerodynamics. It is not a static animation: it does the actual mathematical calculations and produces results and visuals from them.

It is built for AI agents as much as for humans. Agents can control the engine, create detailed 3D models in the built-in CAD software, run automated tests and simulations, and check and cross-verify the numbers.

Open source (`MIT OR Apache-2.0`), headless-first, and designed to run on modest hardware — integrated graphics included, no dedicated GPU required.

## Unique features

1. **Lightweight modular core.** Only the modules a job needs are loaded alongside the core, minimising memory consumption.
2. **User- and agent-made extensions.** If a feature is missing or wrong, any user can create an extension (mod) for it — or automate that creation with an agent. Extensions can add, override or wrap capabilities; core safety and honesty invariants cannot be deleted or bypassed.
3. **Remote agent control.** Agents sitting far away in a VM can connect to the engine via the CLI (and MCP) and drive modelling, simulation and verification end to end.
4. **Documented work.** User and agent work is documented so features can be fixed, fine-tuned, updated or implemented from the record.

## Projected future plans

1. A git-style working environment for version control of models, scenes and results.
2. Offloading heavy simulation math to free cloud compute (Google Colab-style) when the user's PC is low-config or the job is too big for it.
3. Making the GUI better. :-)

## Workspace Architecture

| Crate | Purpose |
|---|---|
| `blackbird-core` | Scene JSON (`0.1.0`), SHA-256 receipts, ISA + ΔISA atmosphere, NACA/UIUC/CST airfoils, VRAM governor |
| `blackbird-ext-abi` | Fixed extension ABI: manifest/capability schemas, bulk buffers, UiSpec |
| `blackbird-ext-host` | Extension discovery, registry, lazy load/unload, declarative/Rune/WASM/native/process backends |
| `blackbird-cad` | Parametric builders, STL/PLY/OBJ/3MF intake, mandatory geometry validation |
| `blackbird-solvers` | 2D panel + IBL, VLM (incl. whole-aircraft), propulsion/propwash, unsteady, RANS, LBM |
| `blackbird-gpu` | `wgpu` adapter ranking (dGPU / iGPU / CPU / lavapipe) + chunked compute kernels |
| `blackbird-structures` | Structures/FEA, materials library, aircraft equivalent-beam bridge |
| `blackbird-rigid` | Clean-room rigid-body dynamics: GJK/EPA narrowphase, XPBD evolution, joints, CCD, islands/sleep |
| `blackbird-data` | Frozen-provenance weather import (Open-Meteo, METAR) |
| `blackbird-daemon` | Persistent job queue (1 GPU job at a time) |
| `blackbird-mcp` | MCP server for agent control |
| `blackbird-script` | Sandboxed Rune driver scripting layer |
| `blackbird-cli` | Headless CLI (`blackbird`) |
| `blackbird-ui` | `eframe`/`egui-wgpu` 3D viewport with movable camera |

## Building & Running

### Windows (MSVC)
```powershell
.\scripts\cargo-msvc.ps1 test --workspace --locked
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- verify
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- polar --airfoil 0012 --alpha-start 0 --alpha-end 8 --alpha-step 2
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- run scripts/examples/polar_sweep.rn
```

### Linux (Headless & Desktop)
```bash
./scripts/build-linux.sh headless   # builds without display libraries
./scripts/build-linux.sh verify     # tests + clippy + verification gates
```

## Scenes and solvers

One scene format selects the solver. `blackbird run <scene.json>` runs
the selected solver (`panel_2d` by default; also `vlm`, `propwash`,
`unsteady`, `rans`, `lbm_poiseuille_cpu`, `gpu_lbm_bench`). Old scenes
keep working and keep their hash. Examples:
`cases/wing_vlm_re1e6/scene.json` (VLM) and
`cases/naca0012_rans_re3e6/scene.json` (RANS). The GPU LBM variant is a
benchmark, not a validated body-flow solve.

## Design studies

A study JSON varies named wing geometry parameters on a base scene,
samples them (sweep or seeded Latin hypercube), solves every sample
through the VLM, and records a deterministic report — the same
study/scene/seed gives the same `samples_hash` across the CLI, MCP, and
Rune adapters. Example:
`blackbird study run cases/design_study_trainer/study.json --out report.json`
(schema and Rune module: `docs/SCRIPTING.md`).

## License & Attribution

Project Blackbird is dual-licensed under **MIT OR Apache-2.0** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).

Anyone is free to use, modify, and distribute this software (including for commercial or academic purposes), provided you **retain the copyright and attribution notices** mentioning **Kalpajit Bepary** and **Project Blackbird** as specified in [NOTICE](NOTICE), [LICENSE-MIT](LICENSE-MIT), and [LICENSE-APACHE](LICENSE-APACHE) (Section 4(d)).

## Contributing & Community

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for build/test instructions, solver & licensing rules, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community standards.
