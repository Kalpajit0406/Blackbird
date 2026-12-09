# Project Blackbird

An open-source (`MIT OR Apache-2.0`), headless-first, dedicated-GPU aerodynamics and fluid dynamics simulator written in Rust, built for both human engineers and AI agents.

## Workspace Architecture

| Crate | Purpose |
|---|---|
| `blackbird-core` | Scene JSON (`0.1.0`), SHA-256 receipts, ISA + ΔISA atmosphere, NACA/UIUC/CST airfoils, VRAM governor |
| `blackbird-cad` | STL intake, mandatory geometry validation (`*.validation.json`) |
| `blackbird-solvers` | 2D Panel + IBL, NeuralFoil second opinion, canonical verification (VLM/LBM/RANS in `phase1-realism`) |
| `blackbird-gpu` | `wgpu` adapter ranking (dGPU / iGPU / CPU / lavapipe) + chunked compute kernels |
| `blackbird-data` | Frozen-provenance weather & terrain connectors |
| `blackbird-daemon` | Persistent job queue, 1-GPU-job-at-a-time VRAM scheduler |
| `blackbird-mcp` | MCP server (`run.submit`, `script.run`, `script.check`) |
| `blackbird-script` | Sandboxed Rune `0.14.2` driver scripting layer |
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
