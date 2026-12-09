# Project Blackbird — Master Engineering Plan

> **Mission**: Build an ANSYS-class, open-source (`MIT OR Apache-2.0`), headless, dedicated-GPU physics simulator in Rust focused on airborne objects (aerodynamics + fluid dynamics), engineered so any AI agent can access, edit, test, and verify it.

## 0. Target Hardware & Toolchain Baseline (Dell G15 5530)

- **GPU**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6144 MiB` total VRAM, `~5,233 MB` usable after OS/driver).
- **VRAM Governor Hard Ceiling**: `5,000 MB` (`5.0 GB`). Any lattice or mesh exceeding `5.0 GB` is refused before allocation with a shortfall report and a suggested fitting resolution. Never plan to `6.0 GB` and never OOM-crash mid-run.
- **Memory Bandwidth Planning Figure**: `224 GB/s` (128-bit laptop 6 GB) vs `168 GB/s` (96-bit). Phase 2 MLUPS ceilings (`1,000–1,500 MLUPS` in FP16-storage mode) must be re-based down ~25% if the card is confirmed 96-bit (`168 GB/s`).
- **Toolchain**: Rust `1.98.1` (stable, MSVC host `x86_64-pc-windows-msvc`), VS 18 Community (toolset `14.51`).
- **Compiler Env Guard**: The Dell host has global MinGW `CC`/`CXX` env vars. **Always** build via `.\scripts\cargo-msvc.ps1` (which clears `CC`, `CXX`, `CC_x86_64-pc-windows-msvc`, `CXX_x86_64-pc-windows-msvc`, `TARGET_CC`, `TARGET_CXX`, `HOST_CC`, `HOST_CXX`) to prevent `LNK1143`.

## 1. Non-Negotiable Rules

1. **Core Licence**: `MIT OR Apache-2.0` across all workspace crates.
2. **Oracle Boundary**: GPL/LGPL projects (`SU2`, `OpenFOAM`, `OpenLB`, `waLBerla`, `XFOIL`, `AVL`, `Gmsh`, `FreeCAD`) are external validation oracles or separate CLI processes only — **never** linked, vendored, or copied.
3. **FluidX3D Prohibition**: Custom non-commercial licence. **Never** copy its code. Reimplement Esoteric-Pull / FP16-storage from Lehmann (2022), *Computation* 10(6):92 (open access) only.
4. **Do-Not-Take Crates**: `pravash` (GPL-3.0), `oxiphysics` (BUSL-1.1), `lbm-rs`, `bevy-sph`, `fvx`, `deep_causality_cfd`, `nsbu-solver`, `occt-sys`, `opencascade-rs`, `fornjot`, `voxelize-rs`, `hdf5`, `ocl`, `vulkano`, `rust-gpu` (nightly/archived), `gpgpu`, `rust-cuda`/`cust` (as primary).
5. **Crate Naming**: Publish workspace crates as `blackbird-*` (`blackbird-core`, `blackbird-solvers`, etc.). Binaries are `blackbird` and `blackbird-mcp`.
6. **Honest Status Labels**: Every item is labeled `design-only` / `draft` / `built` / `compiled` / `run-proven`. Nothing is "done" until its exit criteria are measured on the Dell.
7. **Local-First**: No GitHub repo creation, no push, no crates.io publish without explicit user approval.

## 2. Workspace Layout

```text
blackbird/
  Cargo.toml                    # workspace, resolver = "2", edition = 2021
  Plan.md                       # this master plan
  scripts/
    cargo-msvc.ps1              # clears MinGW CC/CXX env vars before cargo
    examples/                   # Rune driver examples (polar_sweep.rn, refine_and_rerun.rn, custom_wind.rn)
  crates/
    blackbird-core/             # scene JSON, SHA-256, journal, ISA, CST, VRAM governor
    blackbird-solvers/          # Ph0: 2D Panel+IBL & NeuralFoil; Ph1: VLM; Ph2: LBM; Ph3: FVM
    blackbird-gpu/              # wgpu context, adapter limits, chunked buffers, WGSL kernels
    blackbird-cad/              # STL/mesh/STEP intake, mandatory validation JSON reports
    blackbird-data/             # Open-Meteo, METAR/TAF, ERA5, terrain (frozen into scene)
    blackbird-daemon/           # apalis SQLite job queue, GPU-aware scheduler, REST (axum)
    blackbird-mcp/              # rmcp MCP server (binary: blackbird-mcp)
    blackbird-script/           # Phase 1.5 sandboxed Rune 0.14.2 scripting layer
    blackbird-cli/              # clap headless CLI (binary: blackbird)
  cases/                        # stored validation cases + reference oracle artefacts
  docs/                         # ARCHITECTURE.md, VALIDATION_GATES.md, HARDWARE_BASELINE.md
```

## 3. Multi-Phase Roadmap

### Phase 0 — Foundation (Current Target)
- **Goal**: Headless CLI that reads an airfoil, computes an attached-flow polar, cross-checks with NeuralFoil, validates geometry, runs canonical verification cases, and enforces the VRAM governor.
- **Geometry**: NACA 4-digit generator, UIUC `.dat` parser (Selig + Lednicer), STL import (`stl_io`), CST (Kulfan) canonical parameterization.
- **Atmosphere**: ISA + ΔISA (`temperature_offset_k`), distinct `geometric_altitude_m`, `pressure_altitude_m`, `density_altitude_m`.
- **Solver**: Clean-room Drela (1989) linear-vorticity panel method + coupled integral boundary layer (Thwaites laminar + `e^N` transition `Ncrit=9` + turbulent closure + Squire–Young wake drag). Stall is explicitly flagged out-of-scope (`attached_flow_only`). NeuralFoil MIT MLP weights as independent second opinion with disagreement flagging.
- **Exit Criteria**:
  - NACA 0012 and NACA 2412 polars at `Re = 1e6` within `3% Cl` / `10% Cd` of XFoil in attached flow (`-5°..10°`).
  - Poiseuille, Blasius (`Cf` within `3%`), and lid-driven cavity (Ghia 1982) verification cases pass.
  - Full polar runs in `< 5 s` on CPU.
  - VRAM governor refusal demonstrated on an oversize lattice.
  - `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings` pass cleanly.

### Phase 1 — Fast Tier (VLM + 3D Panel, Full Aircraft, AI Layer v1)
- **Goal**: Whole-aircraft polars, stability/control derivatives, neutral point, static margin in seconds (`< 0.1 GB` RAM, CPU-bound).
- **Method**: Horseshoe-vortex lattice (AVL/AeroSandbox formulation reimplemented in Rust), symmetric-solve optimization, slender-body fuselage, control-surface deflections, trim solve, strip-theory profile drag from Phase 0, Prandtl–Glauert compressibility up to `M 0.6`.
- **AI / Headless Surface**: `blackbird-daemon` (`apalis` SQLite queue) + `blackbird-mcp` (`rmcp` stdio first, Streamable HTTP second, MCP Tasks for async runs) + REST (`axum`).
- **Exit Criteria**: Rectangular wing (`AR 4–8`) `CL` within `3%` of AVL/AeroSandbox; full-aircraft polar within `5% CL` / `10% CD` in attached flow; 20-point α-sweep in `< 10 s`; all Phase 0 gates green.

### Phase 2 — GPU LBM Tier (External Unsteady Flow on RTX 3050)
- **Goal**: Separated/unsteady 3D flow on the 6 GB laptop GPU.
- **Route**: `wgpu` + WGSL compute shaders, stable Rust.
- **Method**: D3Q19 LBM, BGK then MRT/cumulant, Esoteric-Pull in-place streaming, FP32 arithmetic + FP16 storage (`55–58 B/cell`, max `~90M` cells in `5,233 MB`; max uniform domain `~400–450³`). Chunked storage buffers (`256 MiB` default limit safe or verified DX12 `1 GiB`).
- **Boundaries & Turbulence**: Octree STL voxelizer, Bouzidi interpolated bounce-back walls, velocity/pressure BC, Smagorinsky LES, momentum-exchange force integration, VTK output, checkpoint/restart.
- **Exit Criteria**: Cylinder drag within `5%` of experiment at `Re = 25,000`; NACA 0012 3D wing `CL` within `5%` / `CD` within `10%` of wind-tunnel data; `30M`-cell case completes `10,000` steps in `< 10 min`; grid convergence `< 3% CL` between two refinement levels; all Phase 0/1 gates green.

### Phase 3 — RANS Tier (Drag-Grade Numbers)
- **Goal**: `k-ω SST` RANS quotable against DPW data.
- **Method**: Cell-centred unstructured FVM (tetra/prism/hexa), second-order upwind, Spalart–Allmaras then Menter `k-ω SST`, SIMPLE coupling, implicit sparse solver (`faer` CPU first; GPU offload later). Mesh import from Gmsh (external CLI) / CGNS.
- **Hardware Reality**: `~1–2 KB/cell` means `5 GB` fits `1–3M` cells (2D airfoils + small 3D wings/drones). NASA CRM medium (`10M` nodes) is cloud/multi-GPU only.
- **Exit Criteria**: NACA 0012 `CD` within `5` drag counts of Ladson TM-4074 at `Re = 6e6`; flat-plate `Cf` within `3%` of Blasius; CRM coarse-grid within `20` counts of DPW-IV mean; all Phase 0/1/2 gates green.
