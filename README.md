# Project Blackbird

An open-source (`MIT OR Apache-2.0`), headless-first, dedicated-GPU aerodynamics and fluid dynamics simulator written in Rust, built for both human engineers and AI agents.

## Workspace Architecture

| Crate | Purpose |
|---|---|
| `blackbird-core` | Scene JSON (`0.1.0`), SHA-256 receipts, ISA + ΔISA atmosphere, NACA/UIUC/CST airfoils, VRAM governor |
| `blackbird-cad` | STL/PLY/OBJ/3MF intake, mandatory geometry validation (`*.validation.json`) |
| `blackbird-solvers` | 2D Panel + IBL, NeuralFoil second opinion, canonical verification (VLM/LBM/RANS in `phase1-realism`) |
| `blackbird-gpu` | `wgpu` adapter ranking (dGPU / iGPU / CPU / lavapipe) + chunked compute kernels |
| `blackbird-data` | Frozen-provenance weather import (Open-Meteo, METAR) |
| `blackbird-daemon` | Persistent job queue (library, no binary; 1 GPU job at a time) |
| `blackbird-mcp` | MCP server (`run.submit`, `script.run`, `script.check`) |
| `blackbird-script` | Sandboxed Rune `0.14.2` driver scripting layer |
| `blackbird-rigid` | Rigid-body dynamics (R1 geometry + R2 GJK/EPA narrowphase + R3 minimal XPBD evolution built; R4+ design-only): `RigidBody` / `RigidScene` types, iteration-settings contract, validation, implicit sphere/box/capsule/plane geometry (phi/support/bounding box/inertia, core+margin), narrowphase signed-distance/penetration queries (analytic plane pairs; raycast/warm-start deferred), XPBD loop (gravity/damping, contact push-out + friction cone, restitution threshold, lost-time warning; dynamic plane refused by name); valid rigid scenes solve via `run_scene` with zero headline coefficients and a labelled rigid summary |
| `blackbird-cli` | Headless CLI (`blackbird`) |
| `blackbird-ui` | Optional `eframe`/`egui-wgpu` 3D viewport (added in Step 1) |

## Building & Running

### Windows (MSVC, Dell G15 5530 / RTX 3050 6 GB)
```powershell
.\scripts\cargo-msvc.ps1 test --workspace --locked
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- verify
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- polar --airfoil 0012 --alpha-start 0 --alpha-end 8 --alpha-step 2
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- run scripts/examples/polar_sweep.rn
```

### Linux (Headless & Desktop)
```bash
./scripts/build-linux.sh headless   # builds without display libraries
./scripts/build-linux.sh verify     # tests + clippy + Phase 0 verification gates
```

## Screenshots

Viewport screenshots are stored under `docs/screenshots/` (populated in Step 1).

## Scenes and solvers

One scene format selects the solver. `blackbird run <scene.json>` runs
the selected solver (`panel_2d` by default; also `vlm`, `propwash`,
`unsteady`, `rans`, `lbm_poiseuille_cpu`, `gpu_lbm_bench`). Old scenes
keep working and keep their hash. Examples:
`cases/wing_vlm_re1e6/scene.json` (VLM) and
`cases/naca0012_rans_re3e6/scene.json` (RANS). The GPU LBM variant is a
benchmark, not a validated body-flow solve.
