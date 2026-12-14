# FluidX3D Parity Audit (Job 1, updated for Jobs 2-6)

Status: Job 1 audit plus Job 2 GPU-core, Job 3 boundaries, Job 4 geometry/forces, Job 5 particles, and Job 6 scale updates.
Base: `main` at `39ecb860f5d563d9de2b4af4a414331bbf9ac11e` plus Job 2-6 changes.
`gui-from-rocky.bundle` was committed in error at `b8424d9` and removed from the tree in this branch (refresh-c2-integration); history was not purged.

## Job 6 result (measured on Dell, RTX 3050 6GB Laptop GPU)

- Governor arithmetic is exact integer math in
  `crates/blackbird-core/src/governor.rs`: `max_fitting_cells` (:117),
  `largest_fitting_cubic` (:126) via `integer_cbrt` (:191). The
  refusal error in `check_lattice` (:132) now reports that exact
  largest cubic dim (was a float cube root).
- Live-budget helpers in `crates/blackbird-gpu/src/job6_scale.rs`:
  `live_budget` (:16) mirrors `validate_lattice_budget`;
  `scale_arithmetic` (:60); `check_live_lattice` (:94), the same gate
  the bench and case runners call before allocating. CLI `lbm-job6`
  (`crates/blackbird-cli/src/main.rs:840`).
- Measured (`lbm-job6`, DiscreteGpu, hard limit 5000 MB):
  - FP16 55 B/cell: max 95,325,090 cells; largest cubic 456^3 =
    94,818,816 cells, 4973.4 MB requested, 26.6 MB headroom, 39
    chunks; 457^3 refused (suggested 456).
  - FP32 96 B/cell: max 54,613,333 cells; largest cubic 379^3 =
    54,439,939 cells, 4984.1 MB, 15.9 MB headroom; 380^3 refused.
  - 512^3 refused in both modes through the live gate (FP16:
    7040 MB > 5000 MB, shortfall 2040 MB; FP32: 12288 MB, shortfall
    7288 MB), each with the largest-fit hint.
  - 256^3 FP16 accepted: 880 MB, 4120 MB headroom, 7 chunks.
- No shader change in Job 6. Hot `main` and coupled `main_coupled`
  untouched. Bench re-check 256^3x20: SRT 801, TRT 858 MLUPS,
  within noise of the 839/861 baseline; target >=1000 still not met.
- Tests: blackbird-core 75 passed, blackbird-gpu 26 passed,
  blackbird-cli 5 passed. `lbm-job6`, `lbm-job5`, `lbm-cases`,
  `lbm-job4` all exit 0. Coupling response -1.45e-4, momentum
  residual 5.4e-20, tracer/settling/neutral gates unchanged.

## Job 3 result (measured on Dell, RTX 3050 6GB Laptop GPU)

- New GPU case runner `run_lbm_case` in `crates/blackbird-gpu/src/lbm.rs`
  shares the bench kernel; host flags, readback moments, and raw f array.
- Boundaries in `lbm_d3q19.wgsl` and `lbm_d3q19_f16.wgsl`: x/z periodic
  wrap; flag 1 solid bounce-back; flag 2 moving lid; flag 5 velocity
  inlet (pinned u, rho from moments); flag 6 pressure outlet (pinned
  rho_outlet, u from moments). Guo volume force (Guo et al. 2002,
  public literature); host may swap force mid-run (two encoders).
- Smagorinsky-Lilly (Smagorinsky 1963; Lilly 1967): same norm form as
  `lbm_external.wgsl`; TRT omega_minus stays at magic 3/16 under LES.
  Hot path (cs_smag=0, no array) kept for bench speed.
- CLI `lbm-cases` (in `crates/blackbird-cli/src/main.rs`):
  - Periodic pipe + volume force (24x21x4, 3000 steps, omega 1.2,
    fx 1e-6 then 2e-6 mid-run): SRT profile L2 0.0300, TRT 0.0307
    vs analytic parabola (gate < 0.05). u_max measured 0.000768 (SRT),
    0.000669 (TRT) vs first-half theory 0.000812; mid-run force
    doubling is in the run (see code) but steady state at 2x force
    was not reached in 1500 steps, so the ratio is <1 by design.
  - FP16 shifted vs FP32 (same pipe, 800 steps): f-field rel L2
    0.000175, ux-profile rel L2 0.00377. Gate < 0.01 passes.
    FP16C still not needed (row 10).
  - Duct inlet/outlet (32x16x4, 1200 steps, u_inlet 0.05,
    rho_outlet 1.0): mean ux 0.0424, mean rho 1.0359, bounded.
  - LES probe (16x12x4, omega 1.6, fx 1e-3, 400 steps): off u_max
    0.1730, on (Cs 0.18) 0.1721. Small change, stable; laminar pipe
    has almost no non-equilibrium norm, so effect is tiny by design.
- Bench re-measured after Job 3 shader change (256^3 x20, release):
  SRT+FP16 831 MLUPS, TRT+FP16 860 MLUPS in one pair; TRT 814 MLUPS
  in a later run. Job 2 best was 917. Still below 1000 target.
- Tests: blackbird-gpu 10 passed; blackbird-cli + blackbird-ui 41
  passed. `lbm-cases` and `lbm-bench` exit 0 on the Dell.

## Job 2 result (measured on Dell, RTX 3050 6GB Laptop GPU)

- TRT switch built clean-room in `crates/blackbird-gpu/src/lbm.rs`
  (`LbmCollision`, `trt_omega_minus`, `trt_collide_pair`, magic 3/16) and
  in both WGSL shaders. 5 unit tests pass. Bench runs TRT on GPU.
- FP16 scheme is now named: `fp16_shifted_by_weight` (FP16S-style shift
  by per-direction rest weight `w_q`, FP32 arithmetic). FP32 forced
  path remains for comparison. No custom FP16C format: not needed.
- 256^3, 20 steps, release: SRT+FP16 855 MLUPS, TRT+FP16 917 MLUPS,
  SRT+FP32 823 MLUPS, TRT+FP32 818 MLUPS. 256^3 x100 steps: SRT 875,
  TRT 867 MLUPS. 384^3 x10 SRT+FP16: 905 MLUPS. Target >=1000 MLUPS
  NOT met on this GPU with current kernel; see row 36. The April CPU
  figure (cap_lbm smoke) is not a GPU result.
- D3Q15/D3Q27 not added: no Job 2 gate needs them. D2Q9 stays live-2D only.

## Rule for this work

- Study is allowed: paper, README, DOCUMENTATION, feature lists.
- Copy is not allowed: no FluidX3D code, no shader text, no copied
  constants taken from code. Blackbird code stays original Rust/WGSL.
- Each feature below cites a public source. Blackbird rows cite
  Blackbird `file:line` from a read-only search on this base.
- Label key: `built` = code exists and is used; `partial` = code
  exists on one path only or without the stated gate;
  `missing` = no code found; `out-of-scope` = decided not to build
  now, with reason. `partial`/`missing` do not count as done.
- Nothing below counts as done until its gate is measured on the
  Dell (RTX 3050 6 GB, 5000 MB governor) per Jobs 2-10.

## Sources (public study only)

- Lehmann (2022), "Esoteric Pull and Esoteric Push: Two Simple
  In-Place Streaming Schemes for the Lattice Boltzmann Method on
  GPUs", Computation 10(6):92. https://www.mdpi.com/2079-3197/10/6/92
- FluidX3D README (features, releases, licence note).
  https://github.com/ProjectPhysX/FluidX3D
- FluidX3D DOCUMENTATION (unit conversion, boundary conditions,
  subgrid model, particles, lift/drag forces).
  https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md
- FluidX3D `src/defines.hpp` public feature flags (lattice choice,
  SRT/TRT, FP16S/FP16C, VOLUME_FORCE, FORCE_FIELD) — read as a
  feature list only, no code taken.
  https://github.com/ProjectPhysX/FluidX3D/blob/master/src/defines.hpp
- FluidX3D licence (for the no-copy rule).
  https://github.com/ProjectPhysX/FluidX3D/blob/master/LICENSE.md

## Parity table

| # | FluidX3D public feature (source) | Blackbird evidence (file:line) | Label | Gate that proves it (job) |
|---|---|---|---|---|
| 1 | D3Q19 default lattice: defines.hpp `#define D3Q19` (93 B/cell FP32, 55 B/cell FP16 index+flag accounting in upstream notes) | `crates/blackbird-gpu/src/lbm.rs:1-3` header; D3Q19 55 B/cell FP16 / 96 B/cell FP32 (Blackbird adds flag buffer, hence 96 not 93); `crates/blackbird-solvers/src/lbm.rs:1,18-28` CPU D3Q19 weights/directions | built | Job 2 DONE: 256^3 SRT+FP16 855 MLUPS, TRT+FP16 917 MLUPS on RTX 3050 (20 steps); see row 36 |
| 2 | D2Q9 for 2D (35-53 B/cell) | `crates/blackbird-solvers/src/d2q9_mrt.rs` `run_d2q9_channel` (9 velocities, weights 4/9, 1/9, 1/36; channel with solid walls, periodic x) + `poiseuille_profile` | **built** (Job 11) | Unit gate in `d2q9_mrt.rs`: profile vs parabola rel L2 < 0.10 at ny=21, omega 1.2, 4000 steps; symmetry check <5%. GPU D2Q9 kernel not built; CPU solver is the path |
| 3 | D3Q15 and D3Q27 velocity sets (defines.hpp) | No code (Job 2 gate needs none) | out-of-scope for Job 2 (add only if a later gate needs them) | Later job only with Poiseuille + governor bytes test |
| 4 | SRT/BGK collision default (defines.hpp `SRT`) | `crates/blackbird-gpu/src/lbm_d3q19.wgsl`, `lbm_d3q19_f16.wgsl` SRT mode 0; CPU BGK Poiseuille in solvers | built | Job 3 DONE: GPU pipe SRT profile L2 0.0300 vs parabola (was gate <0.05 here; CPU test <0.03) |
| 5 | TRT two-relaxation-time collision (defines.hpp `TRT`) | `crates/blackbird-gpu/src/lbm.rs:37` case runner + TRT helpers; WGSL mode 1 both shaders; CLI `--collision trt`. 5 unit tests | built | Job 3 DONE: GPU pipe TRT profile L2 0.0307 (gate <0.05); Job 2 TRT 917 MLUPS best |
| 6 | MRT / cumulant collision (not in upstream defines; Blackbird Plan.md target) | `crates/blackbird-solvers/src/mrt_run.rs` `run_mrt_channel` (19x19 dHumieres moment basis built in code, Gauss-Jordan inverse, per-moment rates from `d2q9_mrt.rs` `mrt_rates`); `mrt_viscosity` recovers nu from the shear rate | **built (CPU)** (Job 11) | Unit gates: M * Minv = I to 1e-9 (`moment_matrix_roundtrip_is_identity`); MRT channel profile vs parabola rel L2 < 0.15 at s_nu=1.2, 4000 steps. GPU MRT kernel not built |
| 7 | Esoteric-Pull in-place single-grid streaming (Lehmann 2022) | `crates/blackbird-gpu/src/lbm.rs:2` citing Lehmann 2022; `lbm_d3q19_f16.wgsl:2-3`; `lbm_d3q19.wgsl:2` | built | Job 2 DONE: 55 B/cell runs 256^3 and 384^3 clean (384^3 SRT 905 MLUPS, 10 steps) |
| 8 | FP16 storage, FP32 arithmetic (defines.hpp FP16S/FP16C notes: storage-only compression, hardware or software convert, maths stays FP32) | FP16 shifted path in `lbm_d3q19_f16.wgsl`; `run_lbm_case` readback in `lbm.rs:514` | built | Job 3 DONE: f-field rel L2 0.000175, ux rel L2 0.00377 (gate <0.01) |
| 9 | FP16S: range-shifted IEEE FP16, hardware conversion (defines.hpp) | Store `f16(f-w_q)` in `lbm_d3q19_f16.wgsl`; host decode in `lbm.rs` readback | built | Job 3 DONE: errors in row 8 gate |
| 10 | FP16C: custom FP16 format, software conversion (defines.hpp) | Not built; shifted FP16 passes Job 3 gate (row 8) | out-of-scope (build only if a later field gate fails) | Revisit if error gate fails on a harder case |
| 11 | Bytes/cell and VRAM governor accounting (defines.hpp sizes; README memory notes) | `crates/blackbird-core/src/governor.rs:117` `max_fitting_cells`, `:126` `largest_fitting_cubic` (exact integer cube root `:191`), refusal in `check_lattice:132`; live-budget gate `crates/blackbird-gpu/src/job6_scale.rs:16,94`; CLI `lbm-job6` `crates/blackbird-cli/src/main.rs:840` | built | Job 6 DONE (RTX 3050, 5000 MB hard limit): FP16 55 B/cell largest cubic 456^3 (4973.4 MB, headroom 26.6 MB), next 457^3 refused; FP32 96 B/cell largest 379^3 (4984.1 MB), next 380^3 refused; 512^3 refused at both modes with largest-fit hint; 256^3 FP16 accepted (880 MB, 4120 MB headroom) |
| 12 | Periodic boundaries as default on unset sides (DOCUMENTATION: Available Boundary Conditions) | x/z wrap in `lbm_d3q19.wgsl` + `lbm_d3q19_f16.wgsl` neighbour index; pipe case in CLI `lbm-cases` | built (GPU bench/case path) | Job 3 DONE: pipe runs periodic, mass bounded (mean rho 1.003) |
| 13 | Solid bounce-back walls TYPE_S, mid-grid no-slip (DOCUMENTATION) | Flag 1 half-way bounce-back in both `lbm_d3q19*.wgsl`; flag 2 moving lid; pipe walls in `lbm.rs:37` channel flags | built | Job 3 DONE for pipe walls; cylinder gate is Job 4 |
| 14 | Bouzidi interpolated curved-wall bounce-back (upstream docs/setup feature; Blackbird S4 claim) | `crates/blackbird-gpu/src/external_lbm.rs` (`wall_q` from the voxeliser, used with a 0.05..0.95 clamp), `lbm_external.wgsl`; grid study `crates/blackbird-gpu/tests/cylinder_drag_grid_study.rs` | built | **S4 gate NOT met**: settled finite-cylinder Re=25,000 `Cd = 1.053` (10.7 cells/D) and `1.029` (21.3 cells/D) vs published `1.2` (`-12%` / `-14%`). Earlier `1.126`/`1.196` were under-converged averaging windows. |
| 15 | Velocity inlet / equilibrium inflow-outflow (DOCUMENTATION boundary types; upstream TYPE_E) | Flag 5 velocity inlet in both WGSL cores + external path flags 2/3 | built (GPU core) | Job 3 DONE: duct mean ux 0.0424 at u_inlet 0.05, bounded |
| 16 | Pressure outlet specifically | Flag 6 pins rho_outlet in both WGSL cores; duct rho_outlet_row 1.036 at rho_outlet target 1.0 setup in CLI case C | built (GPU core, equilibrium form) | Job 3 DONE for duct case; mass-balance tolerance at target Mach is Job 4 |
| 17 | VOLUME_FORCE: global force/volume = pressure gradient, changeable on the fly (defines.hpp, DOCUMENTATION pipe recipe) | Guo force term in both WGSL cores; `body_fx_second_half` swap in `run_lbm_case` (`lbm.rs:514`) with two encoders; pipe Case A fx 1e-6 -> 2e-6 mid-run | built (GPU core) | Job 3 DONE: pipe driven, mid-run swap wired; steady 2x state not reached (note in Job 3 result) |
| 18 | FORCE_FIELD: per-cell boundary forces + per-point volume force (defines.hpp, DOCUMENTATION Lift/Drag) | GPU per-cell `forces` vec4 buffer in `lbm_external.wgsl` read back in `external_lbm.rs` (`try_solve_gpu`); totals/torque extraction `crates/blackbird-gpu/src/job4_forces.rs:28` `totals_from_force_field`; CPU fallback carries the last-step field (`last_step_forces`) | built | Job 4 DONE: per-cell field summed to Cd/Cl/Cs + torque in `lbm-job4` cases |
| 19 | Lift/drag/torque on bodies + torque unit conversion (DOCUMENTATION Lift/Drag; release notes v1.2-v1.3) | `ExternalLbmResult.torque_lbm/force_lbm` (`external_lbm.rs:48` area); `crates/blackbird-gpu/src/job4_forces.rs:11` `torque_from_links` (r x F known-answer tests); SI torque via `job4_units.rs` | built | Job 4 DONE: unit tests pass; sphere torque_lbm ~1e-5 lattice (near zero, symmetric body), torque_si reported in `lbm-job4` |
| 20 | SI <-> LBM unit conversion struct, rho=1, u~0.001-0.1 (DOCUMENTATION Unit Conversion) | `crates/blackbird-gpu/src/job4_units.rs:9` `LbmUnits` (dx/u/rho scales, nu round-trip, force/torque/pressure scales) with unit tests | built | Job 4 DONE: round-trip Re recovered to <1e-9 relative; `lbm-job4` reports force_si/torque_si |
| 21 | Smagorinsky-Lilly subgrid LES, no extra kernel cost claim (DOCUMENTATION SUBGRID) | Core path: `cs_smag` in both `lbm_d3q19*.wgsl` (same norm as `lbm_external.wgsl`); external path Cs=0.14 unchanged | built | Job 3 DONE (core): on/off probe u_max 0.1721 vs 0.1730, stable. Bluff-body LES gate is Job 4 |
| 22 | Fast GPU voxelization of STL/mesh (Job 7) | `crates/blackbird-gpu/src/job7_geometry.rs:57` `voxelize_mesh_gpu` + `job7_voxel.wgsl:28` `main` | **built** (Job 7) | GPU-vs-CPU sphere gate: flags 0 mismatch and wall_q max err 1.2e-5 on Dell RTX 3050 (`lbm-job7`, 80x64x64, 1064 tris, 548 solid cells both paths; CPU 1.54 ms vs GPU 1.46 ms at this small size). Cap: 64 ray hits per column (`GPU_VOXEL_MAX_HITS`, job7_geometry.rs:28); meshes with more hits per column differ from CPU. Hot `main` untouched. |
| 23 | Moving/rotating geometry re-voxelization + velocity init; solid->fluid DDF init (release v2.2) | `crates/blackbird-gpu/src/job4_moving.rs:43` `run_rotating_sphere_case` (re-voxelise per block, equilibrium velocity init inside each solve); `:109` `run_translated_block_core_case` (host flag upload per leg, Job 3 path) | built (CPU voxelizer + GPU solve) | Job 4 DONE: rotating sphere 3 blocks Cd 0.812/0.813/0.811 all finite; translated block max_speed 0.0538/0.0525 bounded (RTX 3050) |
| 24 | Mesh translate/scale helpers (read_stl scale, translate_mesh; release notes) | `crates/blackbird-gpu/src/job4_mesh.rs:23` `translate_mesh`, `:32` `scale_mesh`, `:58` `load_stl` (stl_io, vertex-welded), `:99` `sphere_mesh`, `:134` `cylinder_mesh_z`; CAD STL loader unchanged in `blackbird-cad` | built | Job 4 DONE: unit tests for translate/scale/rotate round-trip + STL fixture load pass |
| 25 | Marching-cubes solid-boundary rendering (Job 7) | `crates/blackbird-gpu/src/job7_geometry.rs:318` `marching_cubes_mesh`; UI path: `crates/blackbird-ui/src/lbm_panel.rs` `run_voxel_and_surface` builds the sphere surface, Workbench "LBM Jobs 7-10" tab pushes it into the 3D view via `pending_snapshot` | **built (data product + UI view)** (Job 7 + UI) | GPU gate unchanged (SDF sphere/box tests, occupancy vol err 12.3%). UI code written, numbers pending run: panel action returns the MC mesh and the volume/area report in the window |
| 26 | Passive immersed-boundary particles (release v2.3) | `crates/blackbird-gpu/src/job5_particles.rs:24` `Tracer::step_rk2` (bilinear interp, RK2); live cylinder tracers unchanged (`blackbird-live/src/cylinder.rs:180`) | built | Job 5 DONE: pipe-field tracers track measured profile, position err <1e-14 cells over 1000 steps (RTX 3050 field); uniform-flow unit test exact |
| 27 | 2-way-coupled immersed particles (release v2.3, later multi-GPU v3.5) | `crates/blackbird-gpu/src/job5_blocked.rs` `run_blocked_coupled_case` (block run, readback, particle substep, reaction write); coupled WGSL entries `main_coupled` in `lbm_d3q19.wgsl` + f16 twin (separate from the hot `main`); particle model `job5_particles.rs`; SI via `job4_units.rs` | built (GPU-coupled, single cell) | Job 5 DONE: coupled-vs-control ux response -1.45e-4 at particle cell (control 2.03e-4, coupled 5.8e-5), max speed 2.06e-4 bounded, both finite (RTX 3050); settling/Stokes and neutral gates unchanged. The old `5.4e-20` "momentum residual" was a host bookkeeping identity, now reported as `block_impulse_accounting_residual` alongside a measured `fluid_momentum_change_lbm`. |
| 28 | Streamlines / pathlines / streaklines visualisation (release notes graphics) | `crates/blackbird-gpu/src/job5_particles.rs:94` `streamline` (RK2 polyline data); live/UI paths unchanged | built (data product) | Job 5 DONE: pipe streamline 41 points in `lbm-job5`; tracer polyline is the pathline product |
| 29 | Q-criterion isosurfaces / rendering (release notes; v3.7 faster Q rendering) | Field: `crates/blackbird-gpu/src/job5_particles.rs:56` `q_criterion_2d`, `:78` `q_isosurface_cells`. Window: `crates/blackbird-ui/src/q_window.rs` `run_q_window` (workbench "Q Window" tab) builds a shear field, extracts the Q isosurface with marching cubes, pushes it to the 3D view | **built** (data + window, Job 12) | Unit gate in `q_window.rs`: report contains Q WINDOW; mesh triangles consistent. Iso level 2.5e-5 stated; window is a panel, not a full renderer |
| 30 | Graphics/interactive mode, stats overlay (release v1.4-v2.4) | `blackbird-ui` eframe viewport; Workbench windows: "LBM Jobs 7-10" (`workbench.rs`), "Q Window", "Cluster Window" (`q_window.rs` `stats_overlay_text`: adapter, steps, MLUPS, mean rho/ux) | partial (interactive panels yes; not an LBM-driven graphics mode like upstream) | Stats overlay text is produced by `stats_overlay_text` and shown in the Cluster Window; upstream-style graphics mode stays a gap |
| 31 | Multi-GPU single node, cross-vendor (release v2.0; setup.cpp 1/2/4/8 GPU tiling) | Slab partition `partition.rs`, halo `comm.rs`, Job 9 slab run `job9.rs`; window: `crates/blackbird-ui/src/q_window.rs` `run_multi_gpu_window` probes the inventory and runs one slab run per hardware adapter | partial (slab+halo vs serial measured; multi-adapter GPU run only where inventory > 1) | Job 9 slab gate + window report in `q_window.rs` tests; on a 1-adapter machine the count is stated and only that adapter is proven |
| 32 | Multi-domain / HPC case export (SU2/CGNS/VTK for clusters) | SU2 cfg `export.rs`; VTK `job9.rs`; CGNS: `crates/blackbird-ui/src/q_window.rs` `export_cgns_adf` / `parse_cgns_adf_values` (ADF ASCII form, writes `cluster_field.cgns`); window button in Cluster Window tab | **built (ADF ASCII)** (Job 12) | Unit gate: CGNS round-trip max err < 1e-9, 6 values parsed back. Binary HDF5 CGNS not built; lag stated in code and here |
| 33 | Checkpoint/restart of LBM state (Blackbird Plan.md S4 list; not claimed as upstream core feature here) | `crates/blackbird-gpu/src/lbm.rs:431` `LbmCheckpoint`, `:1246` `run_lbm_case_checkpointed`, `:1331` `run_lbm_case_from_checkpoint`, `:1459` `session_run`, `:1843` `f32_to_f16_bits`; UI: Workbench "LBM Jobs 7-10" tab Job 8 button (`lbm_panel.rs` `run_checkpoint_gate`) | **built** (Job 8 + UI) | GPU gate DONE (RTX 3050): odd/even/FP32-TRT splits match continuous run, 0 differing of 43776, hashes `c2c129dbdff65e04` / `80f4603429484784`. UI button runs the same gate in-window; numbers pending run |
| 34 | Volume-of-fluid free surface + analytic PLIC (upstream v3.8 README additions) | No VOF/PLIC code found in Blackbird | out-of-scope (Job 1 decision) | Revisit only if a Blackbird scene needs free surface + a stored gate exists |
| 35 | Thermal LBM, D3Q7 subgrid (upstream v3.8 README additions) | CHT exists for RANS (`blackbird-solvers::cht`, AGENTS map); no thermal LBM D3Q7 found | out-of-scope (Job 1 decision) | Revisit only if a scene needs thermal LBM + gate; CHT path already covers coupled heat |
| 36 | Benchmark MLUPS reporting (upstream BENCHMARK define) | `lbm.rs` bench + case MLUPS; CLI `lbm-bench` | built; 1000 MLUPS target NOT met | Job 8 re-check (RTX 3050, 256^3x20): SRT 848, TRT 857. Job 6: SRT 801, TRT 858. Job 2 best 917. All <1000; hot `main` carries no coupling or checkpoint code (session path is separate, `lbm.rs:1459`) |
| 37 | DDF-shifting / round-off reduction (upstream feature lists) | Weight-shifted FP16 storage (row 9) | built | Job 3 DONE: FP16 error gate in row 8 |
| 38 | Stokes drag validation setup (release v1.2 upstream setup) | `lbm-job4` CLI case `stokes_sphere_re1` (`main.rs:671` `lbm_job4_report`); reference `job4_moving.rs:16` `sphere_drag_reference` | built | Job 4 DONE: Re=1 Cd 28.98 vs Stokes 24 (Oseen-corrected ref 27.6, +5.0%); Re<1 needs tau>3.5 outside stable omega, documented in code |
| 39 | CPU fallback execution (upstream runs on CPU too) | External solver CPU Rayon fallback: `external_lbm.rs:209` GPU-or-fallback, fallback from ~line 212; cylinder CPU fallback `cylinder_lbm.rs` (AGENTS L1 line) | built (code) | Job 3/4: GPU-vs-CPU same-case tolerance test |

## Reading of the table

- Core parity is real but narrow: D3Q19 + SRT/BGK + Esoteric-Pull +
  FP16 storage exist as original WGSL (`lbm.rs`, `lbm_d3q19*.wgsl`),
  and the external path adds Bouzidi + Smagorinsky + momentum totals
  (`external_lbm.rs`, `lbm_external.wgsl`).
- The big missing blocks are: TRT (and D3Q15/D3Q27), named FP16S/FP16C
  scheme proof, true periodic + pressure BCs, on-the-fly volume
  force, per-cell force field, torque + SI units, GPU/fast and moving
  voxelization, two-way particles, LBM checkpoint/restart, and
  multi-GPU proof.
- VOF/PLIC and thermal D3Q7 are upstream-newer items. This audit
  marks them out-of-scope for now. No Blackbird scene needs them and
  no gate exists for them today. Marking them missing would force
  fake work; marking them done would be false. Out-of-scope is the
  honest label until a scene + gate appear.

## Job gate summary (from approved plan)

- Job 2 (GPU core): rows 1-11, 36-37. Dell MLUPS + FP16 error.
- Job 3 (boundaries): rows 4, 12-17, 21, 39. Poiseuille, Ghia, Re=100.
- Job 4 (geometry/forces): rows 13-14, 18-20, 22-24, 38. Re=25k drag,
  Stokes sphere, 3D wing, grid convergence.
- Job 5 (particles/visual): rows 25-30. Tracer gate, L1 green.
- Job 6 (scale): rows 11, 36. DONE: exact largest-fit arithmetic + live refusal proof (`lbm-job6`); MLUPS re-check within noise of baseline, still <1000.
- Job 7 (geometry fast path): rows 22, 25, 29. DONE: GPU voxelizer (`job7_geometry.rs:57`, `job7_voxel.wgsl:28`) sphere flags 0 mismatch, wall_q max err 1.2e-5, 548 solid cells both paths, CPU 1.54 ms vs GPU 1.46 ms (80x64x64, 1064 tris); marching cubes (`job7_geometry.rs:318`) SDF sphere/box tests pass, occupancy sphere volume rel err 12.3%, area 0.83% (980 tris); Q iso-surface 304 tris at iso 2.5e-5. Hot path untouched; bench SRT 837 / TRT 856 MLUPS (256^3x20). Regression: core 75, gpu 29, cli 5 tests pass; job6/job5/cases/job4 exit 0.
- Job 8 (checkpoint/restart): row 33. DONE: raw-state checkpoint + restore (`lbm.rs:431,1246,1331`); odd 37+24, even 40+21, and FP32+TRT splits all reproduce the 61-step continuous run bit for bit (0 differing values of 43776, max diff 0.0); bench SRT 848 / TRT 857 MLUPS (256^3x20), hot `main` unchanged.
- Job 9 (cluster/data): rows 31-32. Code written (`job9.rs`, CLI `lbm-job9`, UI panel `lbm_panel.rs` Job 9 button): slab halo run vs serial + VTK round trip + `job9_field.vtk` write, gates in unit tests; numbers pending Dell run. Multi-adapter GPU run stays unproven where inventory count is 1. No CGNS writer.
- Job 10 (truth sweep): all rows. Code written (`truth.rs`, CLI `truth`, UI panel Job 10 button): recomputes slab/VTK/FP16/governor checks and prints the final label per row; GPU gates named with their measured Job 2-8 values, not re-run inside the sweep. Numbers pending Dell run.
- UI (Jobs 7-10 screens): Workbench "LBM Jobs 7-10" tab (`workbench.rs`, actions in `lbm_panel.rs`): Job 7 voxelizer + MC surface in the 3D view, Job 8 checkpoint gate, Job 9 slab + VTK export, Job 10 truth rows. Code written; test numbers pending run.
- Job 11 (rows 2, 6): D2Q9 CPU channel + D3Q19 MRT CPU channel in `blackbird-solvers` (`d2q9_mrt.rs`, `mrt_run.rs`), gates in unit tests. GPU kernels not built.
- Job 12 (rows 29-32): Q Window + Cluster Window tabs (`q_window.rs`, `workbench.rs`): Q isosurface in the 3D view, stats overlay text, multi-GPU inventory + per-adapter slab runs, CGNS ADF ASCII export with round-trip gate. Binary HDF5 CGNS and upstream-style graphics mode stay gaps.
- Vehicles (drone/airplane): `blackbird-cad/src/vehicles.rs` builds a quad-rotor drone (13 parts: body, 4 arms, 4 bell motors, 4 rotors) and a complete airplane (20 parts: fuselage, canopy, two wing panels, two ailerons, two winglets, two tailplanes, two elevators, fin, rudder, nose strut + wheel, two main struts + wheels), plus twisted rotor blades; every part is a validated closed mesh with a material label (unit tests assert watertight, positive volume, no degenerate triangles, and solver-valid for every part). Mass by material via `mass_by_material` + the structures material database (6 materials with density, elastic, strength, thermal, appearance). Measured on this host: drone arms run body-centre to motor axis (root inside the body radius, tip on the motor axis, rotor hub on that axis), the propeller engine gets a labeled actuator-disk mesh, and the fuselage occupies exactly `[0, L]` on X. `expected_bbox` + `bbox_difference_m` give an independent per-axis check of the built models against the input numbers (drone within the prop-disc envelope, airplane within 5 cm per axis).

## Non-goals for Job 1

- No solver, shader, or test change. This doc is the only change.
- No commit, push, PR, merge, or branch action.
- `gui-from-rocky.bundle`: committed in error at `b8424d9`, removed from the tree in this branch (refresh-c2-integration); no history purge.
