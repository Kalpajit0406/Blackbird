# Project Blackbird — Master Engineering Plan

> **Mission**: Build an ANSYS-class, open-source (`MIT OR Apache-2.0`), headless, dedicated-GPU physics simulator in Rust focused on airborne objects (aerodynamics + fluid dynamics), engineered so any AI agent can access, edit, test, and verify it.

## 0. Target Hardware & Toolchain Baseline (Dell G15 5530)

- **GPU**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6144 MiB` total VRAM, `~5,233 MB` usable after OS/driver).
- **VRAM Governor Hard Ceiling**: `5,000 MB` (`5.0 GB`). Any lattice or mesh exceeding `5.0 GB` is refused before allocation with a shortfall report and a suggested fitting resolution. Never plan to `6.0 GB` and never OOM-crash mid-run.
- **Memory Bandwidth Planning Figure**: `144 GB/s` (RTX 3050 6 GB Laptop GPU: 2,560 CUDA cores, 96-bit GDDR6, ~7–9 TFLOPS FP32, `0.14 TFLOPS` FP64). CPU: `i5-13450HX` (10 physical cores: 6 P-cores + 4 E-cores / 16 threads, DDR5-4800 `76.8 GB/s` max). Always measure Blackbird's own MLUPS on the Dell via `blackbird lbm-bench` and re-base live budgets on the measured number.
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
    blackbird-solvers/          # Ph0: 2D Panel+IBL (+ second-opinion surrogate); Ph1: VLM; Ph2: LBM; Ph3: FVM
    blackbird-gpu/              # wgpu context, adapter limits, chunked buffers, WGSL kernels
    blackbird-cad/              # STL/mesh/STEP intake, mandatory validation JSON reports
    blackbird-data/             # Open-Meteo, METAR/TAF, ERA5, terrain (frozen into scene)
    blackbird-daemon/           # in-house JSON job queue, GPU-aware scheduler, stdio/REST (no axum)
    blackbird-mcp/              # hand-written JSON-RPC MCP server, stdio + HTTP (binary: blackbird-mcp)
    blackbird-script/           # Phase 1.5 sandboxed Rune 0.14.2 scripting layer
    blackbird-cli/              # clap headless CLI (binary: blackbird)
  cases/                        # stored validation cases + reference oracle artefacts
  docs/                         # ARCHITECTURE.md, VALIDATION_GATES.md, HARDWARE_BASELINE.md
```

## 3. Multi-Phase Roadmap

### Phase 0 — Foundation (Current Target)
- **Goal**: Headless CLI that reads an airfoil, computes an attached-flow polar, cross-checks with a calibrated surrogate (second opinion only, not the MIT MLP weights; see Solver), validates geometry, runs canonical verification cases, and enforces the VRAM governor.
- **Geometry**: NACA 4-digit generator, UIUC `.dat` parser (Selig + Lednicer), STL import (`stl_io`), CST (Kulfan) canonical parameterization.
- **Atmosphere**: ISA + ΔISA (`temperature_offset_k`), distinct `geometric_altitude_m`, `pressure_altitude_m`, `density_altitude_m`.
- **Solver**: Clean-room Drela (1989) linear-vorticity panel method + coupled integral boundary layer (Thwaites laminar + `e^N` transition `Ncrit=9` + turbulent closure + Squire–Young wake drag). Stall is explicitly flagged out-of-scope (`attached_flow_only`). The "NeuralFoil" cross-check is a calibrated analytic (thin-airfoil + drag-bucket) surrogate in pure Rust, **not** the MIT MLP weights; label it a second opinion only and flag disagreement beyond `dCl > 0.12` / `dCd > 35%`.
- **Exit Criteria**:
  - NACA 0012 and NACA 2412 polars at `Re = 1e6` within `3% Cl` / `10% Cd` of XFoil in attached flow (`-5°..10°`).
  - Poiseuille, Blasius (`Cf` within `3%`), and lid-driven cavity (Ghia 1982) verification cases pass.
  - Full polar runs in `< 5 s` on CPU.
  - VRAM governor refusal demonstrated on an oversize lattice.
  - `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings` pass cleanly.

### Phase 1 — Fast Tier (VLM + 3D Panel, Full Aircraft, AI Layer v1)
- **Goal**: Whole-aircraft polars, stability/control derivatives, neutral point, static margin in seconds (`< 0.1 GB` RAM, CPU-bound).
- **Method**: Horseshoe-vortex lattice (AVL/AeroSandbox formulation reimplemented in Rust), symmetric-solve optimization, slender-body fuselage, control-surface deflections, trim solve, strip-theory profile drag from Phase 0, Prandtl–Glauert compressibility up to `M 0.6`.
- **AI / Headless Surface**: `blackbird-daemon` (in-house `PersistentJobQueue` over a JSON state file — **not** `apalis`/SQLite) + `blackbird-mcp` (hand-written stdio JSON-RPC dispatcher — **not** the `rmcp` crate; stdio by default or HTTP with `--listen`: one JSON-RPC request per `POST /mcp`, `GET /health`, bearer token via `--token-env` for non-loopback binds, plain request/response, no SSE/session id, no TLS). `blackbird-d` also serves a REST surface over its own `--listen`; `axum` is still not used.
- **Exit Criteria**: Rectangular wing (`AR 4–8`) `CL` within `3%` of AVL/AeroSandbox; full-aircraft polar within `5% CL` / `10% CD` in attached flow; 20-point α-sweep in `< 10 s`; all Phase 0 gates green.

### Phase 2 — GPU LBM Tier (External Unsteady Flow on RTX 3050)
- **Goal**: Separated/unsteady 3D flow on the 6 GB laptop GPU.
- **Route**: `wgpu` + WGSL compute shaders, stable Rust.
- **Method**: D3Q19 LBM, BGK then MRT/cumulant, Esoteric-Pull in-place streaming, FP32 arithmetic + FP16 storage (`55–58 B/cell`, max `~90M` cells in `5,233 MB`; max uniform domain `~400–450³`). Chunked storage buffers (`256 MiB` default limit safe or verified DX12 `1 GiB`).
- **Boundaries & Turbulence**: Octree STL voxelizer, Bouzidi interpolated bounce-back walls, velocity/pressure BC, Smagorinsky LES, momentum-exchange force integration, VTK output, checkpoint/restart.
  - **Built today**: everything in that list exists in `blackbird-gpu`
    (`voxelize_mesh_gpu`, `external_lbm` Bouzidi walls + Smagorinsky LES +
    time-averaged momentum-exchange forces, `job9` VTK export,
    `run_lbm_case_checkpointed`, plus the `$MeshFormat` version guard).
    What is missing is the **measured gate**: no cylinder-drag or wing-lift
    number has been validated against experiment yet, so the GPU numbers
    stay benchmark evidence (S4 open).
- **Exit Criteria**: Cylinder drag within `5%` of experiment at `Re = 25,000`; NACA 0012 3D wing `CL` within `5%` / `CD` within `10%` of wind-tunnel data; `30M`-cell case completes `10,000` steps in `< 10 min`; grid convergence `< 3% CL` between two refinement levels; all Phase 0/1 gates green.

### Phase 3 — RANS Tier (Drag-Grade Numbers)
- **Goal**: `k-ω SST` RANS quotable against DPW data.
- **Built today (honest status)**: `rans::solve_rans_3d` is a real
  cell-centred SIMPLE loop (Rhie–Chow, Jacobi-preconditioned CG, standard
  SIMPLE ordering) on the structured meshes built in code. Measured gates:
  backward-facing step at `Re = 1000` (`40x20x2`, residual `< 1e-2`,
  reattachment `5.43` heights, `cd_total = 3.14`) and a periodic channel at
  `Re = 50` within `2%` of the analytic parabola. It is **not** a
  Gmsh/CGNS import solver and its numbers are not quotable against DPW.
- **Method (target)**: Cell-centred unstructured FVM (tetra/prism/hexa), second-order upwind, Spalart–Allmaras then Menter `k-ω SST`, SIMPLE coupling, implicit sparse solver (`faer` CPU first; GPU offload later). Mesh import from Gmsh (external CLI) / CGNS.
- **Hardware Reality**: `~1–2 KB/cell` means `5 GB` fits `1–3M` cells (2D airfoils + small 3D wings/drones). NASA CRM medium (`10M` nodes) is cloud/multi-GPU only.
- **Exit Criteria**: NACA 0012 `CD` within `5` drag counts of Ladson TM-4074 at `Re = 6e6`; flat-plate `Cf` within `3%` of Blasius; CRM coarse-grid within `20` counts of DPW-IV mean; all Phase 0/1/2 gates green.

---

## 4. Structures, Particles, Optimization & CAD Extensions (`blackbird-structures` + `blackbird-cad` C1/C6)

Extends `AGENTS.md` §16 (`S1–S7` aero/CFD stays separate; `C2–C5` CAD intake/repair/parametric bodies already built). `blackbird-structures` depends on `blackbird-core` and `blackbird-cad` only (one-way coupling from aero via saved pressure/Cp files).

### Structures Phase 0 — Foundations (`blackbird-structures`, `materials/`, `struct run`)
- **Goal**: Material database (`materials/` JSONs with cited sources for Al 7075-T6, Al 6061-T6, Steel 4340, Steel 4130, Ti-6Al-4V, CFRP UD), structured hex/quad mesh generator + external Gmsh `.msh` import + validation, 3D truss/bar element, `faer` direct solve, `blackbird struct run`.
- **Gate**: 10-bar truss displacements within `1%` of analytic/reference; reactions sum to applied load within `1e-6` relative.

### Structures Phase 1 — Linear Static FEA
- **Goal**: 3D Euler–Bernoulli beam (6 DOF/node), triangular shell (membrane + bending), 8-node hex & 4-node tet solids, constraints (fixed/pinned/symmetry/prescribed), loads (point/distributed/pressure/gravity/centrifugal/mapped aero pressure), stress/strain/FoS/load-path recovery, structures preflight (`blackbird struct validate`).
- **Gates**: Cantilever beam (`1%`), simply supported beam (`1%`), plate with circular hole `Kt = 3.0` (`3%`), Lamé thick-walled cylinder hoop stress (`2%`), solid patch test (machine precision).

### Structures Phase 2 — Modal, Thermal, Thermal Stress
- **Goal**: Consistent mass matrices + `faer` dense generalized eigensolver (documented size cap), steady/transient thermal conduction with convection/radiation & heat flux, one-way thermal stress, `blackbird struct modal` & `blackbird struct thermal`.
- **Gates**: Cantilever beam modes 1 (`2%`, ~81.5 Hz) & 2–3 (`3%`); free bar thermal expansion (`0.1%`); constrained bar thermal stress (`1%`); steady 1D conduction (`1%`).

### Structures Phase 3 — Buckling, Fatigue, Fracture
- **Goal**: Eigenvalue buckling (geometric stiffness), S-N + rainflow + Goodman/Soderberg/Gerber fatigue, displacement correlation / interaction integral `K_I`, `J`-integral, Paris-law post-processing, `blackbird struct buckling|fatigue|fracture`.
- **Gates**: Euler pinned-pinned column `Pcr` (`2%`); simply supported plate buckling (`5%`); steel S-N fatigue within documented scatter band; centre-cracked plate `K_I` (`5%`).

### Structures Phase 4 — Nonlinear & Composites
- **Goal**: Updated Lagrangian Newton–Raphson geometric nonlinearity, bilinear von Mises plasticity & Neo-Hookean hyperelasticity, node-to-surface penalty contact (frictionless + Coulomb), CLT laminated shells + ply failure criteria (Tsai-Wu, Hashin, Puck, max stress/strain), limit-load estimate.
- **Gates**: Large-deflection cantilever (`3%`); elastic-perfectly-plastic bar; Neo-Hookean tension (`3%`); `[0/90]s` CLT ply stresses (`2%`) & first-ply failure (`5%`).

### Structures Phase 5 — Vibration & Dynamics
- **Goal**: Harmonic response (Rayleigh damping), PSD random vibration (Dirlik), response spectrum (SRSS/CQC), Newmark-β transient, iterative CG + iterative eigensolver above Phase 2 dense cap; rotordynamics stretch.
- **Gates**: SDOF harmonic resonance (`2%`) & transmissibility (`3%`); cantilever base excitation (`3%`); Miles equation RMS (`5%`); free damped decay (`3%`).

### Structures Phase 6 — Explicit Dynamics & Particles
- **Goal**: Central-difference explicit integration (Courant stable `Δt`, explicit mass scaling), drop test, element erosion/impact, DEM (granular flow, wall contact, wear), one-way DPM (Lagrangian tracking in aero field); SPH stretch.
- **Gates**: Elastic sphere drop test vs Hertz (`5%`); Taylor impact rod (`5%`); DEM particle-wall benchmark; DPM analytic trajectory.

### Structures Phase 7 — Optimization & VTK Export
- **Goal**: SIMP topology optimization, sizing/shape optimization, `.vtu`/`.vtk` export for ParaView, `docs/STRUCTURES.md`.
- **Gates**: MBB beam compliance reduction + volume constraint; simply supported beam sizing; valid VTK export.

### CAD Extensions — `C1` (STEP Import) & `C6` (B-rep Editing)
- **Goal**: External-process STEP AP203/AP214/AP242 import (`freecadcmd` / `gmsh` CLI, never linked GPL/LGPL) feeding `blackbird-cad::load_and_validate_mesh`, plus outside-process B-rep editing operations (`blackbird cad edit ...` via external FreeCAD/OCCT CLI scripts, keeping `AGENTS.md` §16 kernel-free boundary).
- **Gates**: Round-trip STEP → validated watertight mesh and B-rep edit operation verified by `blackbird-cad` tests.

---

## 5. Live Real-Time Simulation (`blackbird-live`, §3A Speed Layer & Phases L0–L5)

Transforms Blackbird from a batch solver + static snapshot viewer into a live, physically stepping simulation where `step(&mut self, dt)` advances true physics and the viewport renders the current solved state each frame.

### Performance Speed Layer (§3A.12 First)
1. **Warm starts**: Seed Krylov/iterative solvers (`solve_cg_jacobi`, etc.) with `x_prev` and reuse preconditioners (`>= 50%` iteration reduction cold vs warm).
2. **FP16 GPU storage + Dell MLUPS baseline**: `SHADER_F16` storage / FP32 arithmetic in `blackbird-gpu` (`>= 1.5x` speedup over FP32, error `< tol / 10`), measured on the Dell RTX 3050 6 GB.
3. **Rayon pool cap + chunked assembly**: Solver thread pool capped at `8–10` threads (`76.8 GB/s` DDR5 bandwidth saturation), `1/2/4/6/8/10` thread scaling verified.

### Live Phases (Strictly Gated)
- **Phase L0 — Live Monitors + Controls**: `crates/blackbird-live` (`LiveStepper`, `LiveHandle`, bounded `sync_channel` depth 2–3, `MonitorSample`, `ParameterUpdate`, fixed-`dt` accumulator), `step()` on CPU LBM Poiseuille, `egui_plot` live charts + `Run / Pause / Step / Speed` + permanent fidelity label (`"Live — reduced fidelity"`).
- **Phase L1 — Live GPU LBM Cylinder (`Re = 100`)**: Extend `blackbird-gpu` D3Q19 into a stepping solver (inlet/outlet/bounce-back/Bouzidi cylinder, momentum-exchange `CD`/`CL`, GPU ping-pong buffers), live vector glyphs, GPU particles/pathlines, streaklines, LIC, Q-criterion, live streamlines, online Strouhal `St` (`0.164–0.167`, `CD` `1.32–1.37`, `CL` `0.32–0.34`), live inlet-speed BC.
- **Phase L2 — Live UVLM Wing**: Time-marching unsteady VLM with `step()`, trailing-edge wake ring shedding & convection, live AoA & gust value-BCs, live `Cp` wing colors & wake rings (`CL`/`CDi` within `5%` of steady VLM / lifting-line).
- **Phase L3 — Live Structures**: Constant-`dt` Newmark-$\beta$ (`faer` factorized once, triangular solve per step) & modal superposition `step()`, live tip-load BC, shader displaced mesh + live $\sigma = DBu$ stress contours. Gates: cantilever `delta = 1.60 mm`, `sigma_max = 24.0 MPa` (`L=1 m, b=0.1 m, h=0.05 m, P=1000 N, E=200 GPa`); Hertz sphere contact `sigma_zz = 2798.3 MPa`.
- **Phase L4 — Live Interaction & Visual Quality**: Value-BCs vs explicit restart-labelled type/geometry changes, lit MSAA 4x, ground grid + axes triad, live section slice/clip plane, viridis/turbo numeric updating color bar, live probes, permanent fidelity & sim-vs-wall-time banner.
- **Phase L5 — Later**: Incremental crack growth ($da/dN$ re-solve), cycle-resolved Miner fatigue damage, and POD/ROM preview with convex-hull fallback guard.

---

## 6. Ordered Phase 1 Completion Roadmap (Jobs 08–14)

Starting from `main` at `d806941` (Step 3 tier detection + Step 4 Dryden/$M_{cr}$/$C_{l,\max}$ gates landed):

1. **Job 08 — Transition-Model Fix (`step4-transition-fix`)**:
   - **08a (Diagnose)**: Profile `H`, `Re_theta`, `N_amp`, `lambda`, and `x_tr_upper` on NACA 2412 & NACA 0012 at `alpha = 0, 2, 4, 6, 8` deg (`Re = 1e6`, `Ncrit = 9`).
   - **08b (Fix + Benchmark)**: Correct $e^N$ transition-vs-alpha slope in `panel_2d.rs` and add stored AirfoilTools `Top_Xtr` benchmark (`±0.05` chord) without growing `Cd` error or breaching the `3%` NACA 2412 `Cl` gate.
2. **Job 09 — Progress Events (`step4-progress-events`)**:
   - Add `ProgressEvent` + `run_scene_with_events` in `blackbird-solvers` (wrapping `run_scene`) and `blackbird run --progress` emitting single-line JSON events on `stderr` without altering `stdout` JSON or scene/receipt hashes.
3. **Job 10 — `blackbird demo` (`step5-demo`)**:
   - CLI `blackbird demo`: probes tier (`tier_banner`), enforces VRAM governor, runs the 6 demo-eligible CPU solvers (`panel_2d`, `vlm`, `propwash`, `unsteady`, `rans`, `lbm_poiseuille_cpu`) with deterministic seeds and Job 09 progress events (`< 60 s` on Dell).
4. **Job 11 — UI Tier & Demo Surface (`step6-ui-surface`)**:
   - Display exact CLI tier banner in `blackbird-ui`, add a demo trigger calling the shared library API, and show determinate progress from Job 09 events.
5. **Job 12 — Report & Closing Gate (`step7-report-gate`)**:
   - Add `blackbird report` JSON summary covering tier detection, 2D realism benchmarks, progress-event contract, demo run, and `verify` groups; record Dell-measured Phase 1 gates in `docs/VALIDATION_GATES.md`.
6. **Job 13 — Dell Measurements (No Code)**:
   - Measure saturating-grid MLUPS (`256^3`, `384^3`) on `blackbird lbm-bench` vs `1,000` MLUPS gate, and blocked-transpose CPU fallback timing.
7. **Job 14 — Doc & Hygiene Sweep**:
   - Align Strouhal band in `docs/VALIDATION_GATES.md`, record `Cd` provenance (`xfoil_ref.json` vs AirfoilTools), document NACA 2412 `65-pt` (`2.89%`) vs `129-pt` (`3.92%`) margin cause, and clean stale `AGENTS.md` lines.

---

## 7. Master Roadmap Toward Full ANSYS & SolidWorks Parity (Phases P4–P9)

Starting from `main` at `16f44b4` (GUI F1–F12, Phase 0–1 Aero, Structures S0–S7, Live L0–L5, CAD C1–C6, `229` workspace tests green). Every new module follows the library-first rule, deterministic seeded execution, `MIT OR Apache-2.0` licensing in core crates (external process boundary for GPL/LGPL tools unless explicitly lifted), and Dell RTX 3050 6 GB (`5,000 MB` governor) + distributed MPI/multi-GPU scaling.

### Phase P4 — CFD Parity (`S1–S7`, First Priority)
1. **Unstructured FVM RANS (`S1–S3`, `blackbird-solvers`)**:
   - Bind F11 Gmsh `.msh` + F12 Named Selections into cell-centred unstructured FVM (`SIMPLE` / `PISO` pressure-velocity coupling, 2nd-order upwind, `Spalart-Allmaras` & `k-ω SST`) with named `inlet`, `outlet`, `wall`, `symmetry`, `farfield` BCs.
   - Surface force & moment integration (`S2`: `CL`, `CDp`, `CDf`, `CM`) replacing drag-only headlines. Gate: Ladson NACA 0012 `CD` within `5` counts (`Re = 6e6`), 3-grid convergence study (`S3`).
2. **GPU External-Flow LBM (`S4`, `blackbird-gpu`)**:
   - Fix the 1D `65535` workgroup dispatch wall (Job 13 finding) with 2D/3D workgroup dispatch so `256^3`–`384^3` saturate the RTX 3050 6 GB (`>= 1,000 MLUPS` gate).
   - Add octree/GPU STL voxelizer, Bouzidi interpolated curved-wall bounce-back, Smagorinsky LES, velocity/pressure BCs, and momentum-exchange `CD`/`CL` integration. Gate: 3D cylinder drag within `5%` at `Re = 25,000`; NACA 0012 3D wing `CL` `5%` / `CD` `10%`.
3. **Compressible/Viscous VLM & Export (`S5–S7`)**:
   - Prandtl–Glauert / Kármán–Tsien compressibility + viscous strip-theory drag in VLM (`S5`); standard VTK/CGNS + residual history export (`S6`); per-receipt gate summary (`S7`).

### Phase P5 — Distributed MPI / Multi-GPU Execution (`blackbird-daemon`, `blackbird-gpu`, `blackbird-solvers`)
- **Domain Decomposition**: Graph/METIS-style mesh partitioning (RANS/FEA) and slab/brick lattice halo exchange (LBM).
- **Multi-GPU & MPI Transport**: Multi-adapter `wgpu` dispatch + optional MPI rank communicator (`blackbird-cluster` / feature-gated `mpi`) alongside single-host Dell execution, plus standard CGNS/VTK/SU2-case export for external HPC clusters.

### Phase P6 — ANSYS Multiphysics Modules
1. **2-Way Fluid-Structure Interaction (FSI) & Aeroelastic Flutter (`blackbird-live` / `blackbird-structures`)**:
   - Conservative RBF/nearest-element load & displacement transfer on named wetted-wall selections, partitioned Newmark/static-structural <-> UVLM/RANS/LBM sub-iterations, and flutter boundary (`V-g` / `p-k`) sweep.
2. **Conjugate Heat Transfer (CHT)**:
   - Coupled fluid-solid thermal conduction + convective heat-transfer coefficient interface across shared named selections.
3. **Aeroacoustics (`blackbird-acoustics` or `blackbird-solvers::acoustics`)**:
   - Ffowcs Williams–Hawkings (FWH) permeable-surface far-field noise integration from unsteady LBM/UVLM + Helmholtz FEM interior acoustics.
4. **Electromagnetics (`blackbird-emag`)**:
   - Maxwell-FEM for magnetostatics, eddy currents (quasi-static `A-V` / `T-Ω`), Lorentz force coupling to structures, and electric motor/actuator torque & loss maps.
5. **Parametric Design Exploration & Optimization (`blackbird-opt`)**:
   - Latin Hypercube / Sobol DOE, Kriging/RBF Response Surface Models (RSM), sensitivity analysis, and multi-objective NSGA-II / gradient optimization across CAD, CFD, and FEA parameters.

### Phase P7 — SolidWorks-Grade Parametric CAD (`blackbird-cad`)
1. **2D Sketcher & Constraint Solver**:
   - Entities (line, arc, circle, spline, construction geometry) + geometric/dimensional constraints (coincident, parallel, perpendicular, tangent, equal, distance, angle) solved via damped Newton–Raphson / Levenberg–Marquardt.
2. **Parametric Feature Tree**:
   - Versioned feature history (`Extrude`, `Revolve`, `Loft`, `Sweep`, `Fillet`, `Chamfer`, `Shell`, `Linear/Circular Pattern`, `Boolean Union/Cut/Intersect`) with roll-back, suppression, and topological naming, evaluated via a `BrepBackend` trait (pure-Rust + external `freecadcmd`/`Gmsh` processes, or optional `cadrum` OCCT if enabled).
3. **Assembly Mates, Sheet Metal & 2D Drawings**:
   - Rigid/kinematic assembly mates (`Coincident`, `Concentric`, `Distance`, `Angle`), interference/clearance detection, sheet-metal bend/unfold, and 2D orthographic/section/GD&T drawing projection (SVG/DXF/PDF).

### Phase P8 — Unified ANSYS Workbench + SolidWorks UI (`blackbird-ui`)
- **Pre/Post Workbench**: Unified project/feature/physics tree (CAD Feature Tree, Mesh & Named Selections, FEA Loads/BCs/Contacts, Fluid BCs, Multiphysics Couplings).
- **Advanced Post-Processing**: Von Mises / principal stress / modal animation (`eigenvector display` labelled), fluid pathlines, Q-criterion isosurfaces, section/clip probes, FWH acoustic spectra, EMAG flux lines, and DOE Pareto/tradeoff plots.
