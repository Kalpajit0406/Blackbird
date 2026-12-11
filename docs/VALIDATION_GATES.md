# Blackbird Validation Gates

> **Rule**: No solver ships without an external oracle or analytic solution it must reproduce. AI agents may never mark a case "validated" — only the automated harness (`blackbird verify`), comparing against stored reference numbers and tolerances, can pass a gate.

> **Status of this file**: Phase 0 gates, Phase 1 closing gates (`blackbird report`),
> the 9 scene cases in `run_scene_verification`, the 28 structures gates, and
> the 10 live gates are measured by `blackbird verify` / `blackbird report` today.
> Phase 2–3 gates below remain targets, not measured gates yet.


## Phase 0 / Tier 0–1 Gates

### 1. Canonical Verification Cases
| Case | Oracle | Pass Criterion |
|------|--------|----------------|
| **Poiseuille Channel Flow** | Analytic parabolic `u(y)` | L2 relative error `< 1e-4` |
| **Flat-Plate Blasius** | Blasius similarity `Cf = 0.664 / sqrt(Re_x)` | `Cf` within `3%` |
| **Lid-Driven Cavity (`Re = 100`)** | Ghia, Ghia & Shin (1982) centerline `u(y)`, `v(x)` | RMS error `< 0.02` |

### 2. Airfoil Polars (`Re = 1e6, Ncrit = 9`, smooth, low speed)
Reference benchmarks (attached flow `-5°` to `+10°`):
- **NACA 0012**: `Cl,max ~ 1.39 @ 15.5°`, `Cd,min ~ 0.0054`, best `L/D ~ 75 @ 8°`.
- **NACA 2412**: `Cl,max ~ 1.55–1.60 @ 15–16°`, `Cd,min ~ 0.0055`, best `L/D ~ 101 @ 12°`.
- **Tier 1 Gate**: `Cl` within `3%` of XFoil in attached flow (`-5°..10°`); `Cd` within `10%` in the drag bucket. Stall is explicitly out of scope and flagged, never faked.
- **Cross-check**: NeuralFoil (MIT) second opinion runs on every section; disagreements beyond threshold are flagged.
- **Runtime**: Full polar sweep completes in `< 5 s` on CPU.

## Measured today: scene-path cases (in `verify`)

- Panel: NACA 0012 at 4 deg, Cl in the 0.35..0.55 band.
- VLM: induced drag vs lifting-line theory within 5%.
- AVL import (`cases/avl_rect_wing/rect_wing.avl`, rectangular AR 6 wing, alpha 5 deg, Mach 0): parses with one warning only (the flat-plate airfoil note); Blackbird VLM CL below the Helmbold elliptic estimate within 10% and CDi within 5% of CL^2/(pi*AR*0.98). No citable wing-only AVL output numbers exist (AVL-numbers comparison needs a citable reference — deferred to cycle 5); the gate is lifting-line theory + a parse/re-emit round-trip check.
- Propwash: BEMT slipstream vs actuator disk within 5%.
- Unsteady: peak Cl vs published 1.95 within 12%.
- RANS: backward-facing step at `Re = 1000` on a `40x20x2` mesh — final
  residual `< 1e-2`, separated cells `> 0`, reattachment in `2..=16`
  step heights (measured `3.30` cells = `5.43` heights), `cd_total` in
  `1.5..=6.0` (measured `3.14`), headline `cl=cm=0` and
  `attached_flow=false`.
- RANS channel (`check_rans_poiseuille`): periodic `4x24` channel at
  `Re = 50` driven by a body force, L2 error vs the analytic parabolic
  profile `< 2%` (measured `0.35%`, residual `9.97e-6`, `nu_t/nu = 0` —
  the flow is laminar, so the eddy-viscosity model must not add
  diffusion).
- CPU LBM: Poiseuille profile within 3%.
- Contracts: `missing_airfoil` and `bad_reynolds` stop a run at
  preflight; a repeat run hashes the same.

## Measured today: Reference-numbers library (in `verify` -> `reference_library`)
- `cases/reference/manifest.json` indexes every validation number Blackbird checks against (2 XFoil polars + the AVL lifting-line fallback + the Budziak AVL-output entry), each entry carrying `source` + `source_version` + `retrieved` + provenance `notes`.
- The gate checks every listed file exists and parses as JSON; XFoil tables parse via `load_xfoil_ref` and are non-empty; the lifting-line entry carries finite `cl_helmbold` + `cdi_lifting_line_at_cl_helmbold`; the Budziak AVL-output entry carries finite `aspect_ratio` + `alpha_deg` + `cl` + `cdi_ff` + `oswald_e` and passes the Trefftz identity `CL^2/(pi*A*e)` against `cdi_ff` within 1%.
- Missing `source` or `source_version == "unknown"` is not a failure but is reported per entry as `provenance_complete: false`.
- Known discrepancy recorded in the manifest, not hidden: the NACA 2412 repo table disagrees with the AirfoilTools `xf-naca2412-il-1000000` polar at some alphas (alpha 6 Cd 0.008 repo vs 0.00945 AirfoilTools; alpha 4 Cl 0.682 repo vs 0.7153 AirfoilTools). The gates pass against the repo tables today; the values are not "fixed" in this slice — that is a separate decision for the user.

## Measured today: Mesh contract (F11, in `blackbird mesh` + unit/integration tests)
- Scene `mesh` spec (`size_field` uniform `h_max`, `physical_groups`) parses and round-trips; scenes without `mesh` still parse and keep their hash (first-flight hash `b991714a…` unchanged).
- Box case, Gmsh 4.12.1 on this Linux VM (`/usr/bin/gmsh`), scene `{"size_field": {"kind": "uniform", "h_max": 0.5}, "physical_groups": [{"name": "solid", "dimension": 3}]}` → `case.geo` (`Box(1) = {0,0,0,1,1,1}`, `Physical Volume("solid") = {1}`, `Mesh.CharacteristicLengthMax = 0.5`) → `case.msh` v2.2: **341 nodes, 1140 elements, physical group `solid`** (receipt: runtime version `4.12.1` = pinned `4.12.1`, no mismatch warning).
- `blackbird mesh info` / `mesh validate` on the produced `.msh` agree (341 / 1140 / `["solid"]`, exit 0); `mesh generate` on a scene without a `mesh` field fails naming the fix; a `.msh` with the declared group stripped reports no physical groups, and the generate-path group check fails naming the missing group (unit tamper test).

## Measured today: Named selections (F12, in `blackbird selection` + `aircraft build` + `mesh generate` + MCP `selection.list` + UI panel)
- Scene with two selections (one of each target kind) + one assignment serializes and parses back identically with a stable `canonical_hash`; scenes without the fields parse and keep their hash (first-flight hash `b991714a…` unchanged).
- Preflight blockers, one test per code: `selection_empty_name`, `duplicate_selection_name`, `selection_unknown_group` (with a mesh declaring only `solid`, and with no `mesh` field at all), `selection_unknown_component` (with an aircraft carrying a different component, and with no `aircraft` field at all), `assignment_unknown_selection`, `assignment_conflict` (two selections on `main_wing` with different materials); the same material twice is not a conflict (`report.ok`).
- `blackbird selection list` on a fixture scene (group selection `solid_sel` → `solid`, component selection `ghost_sel` → `ghost_wing`, assignment `solid_sel` → `Ti-6Al-4V`): exit 0, `solid_sel` `resolved: true` with material `Ti-6Al-4V`, `ghost_sel` `resolved: false` with the `selection_unknown_component` reason naming `ghost_wing`. `scene validate` on the same fixture exits 1 with code `selection_unknown_component`.
- `selection add` / `remove` round-trip on a preflight-clean copy: add `wing_sel` → `main_wing` + `Al 7075-T6` shows 2 selections, remove shows 1 with the `solid_sel` assignment surviving; duplicate add exits 1; add with unknown group exits 1 and the file is byte-unchanged (md5 `dbd0d9c979fe7d1eca7e6b14c6819f68` before and after). Note: `add` runs full preflight on the mutated scene, so it also refuses to write a scene that already fails preflight for an unrelated dangling selection — remove the dangling selection first.
- `aircraft build` on the trainer scene (`cases/aircraft_trainer/scene.json`) with selection `wing_ti` assigning `Ti-6Al-4V` to `main_wing`: wing mass `3623.9451017366564` kg (Al 7075-T6, 2810 kg/m³, `material_source: "component"`) → `5713.194590994089` kg (Ti-6Al-4V, 4430 kg/m³, `material_source: "selection:wing_ti"`); fuselage keeps `"component"`; total `37357.38210202815` → `39446.63159128558` kg, `mass_basis: "solid-volume"`.
- `mesh generate` on the fixture scene: receipt echoes `material_assignments: [["solid_sel", "Ti-6Al-4V"]]` and the measured counts stay **341 nodes / 1140 elements** (Gmsh 4.12.1 = pinned); component-targeted assignments are not echoed.
- MCP `selection.list` on a project-relative fixture scene returns the same JSON shape (`solid_sel` resolved, `ghost_sel` unresolved); a `..` escape is rejected like the other tools. UI Named Selections panel renders two selections from a test scene with the right names/targets/resolved flags; an empty scene shows the plain `No named selections in this scene.` text.

## Measured today: Phase 1 Closing Gates (`blackbird report`, Dell 2026-12-10)
Measured on Dell G15 5530 (`i5-13450HX`, `NVIDIA GeForce RTX 3050 6GB Laptop GPU`, Windows MSVC, release):
- **Tier detection (`tier_all_green = true`)**: `discrete_gpu`, 5,000 MB governor ceiling, FP16 yes, deterministic one-line banner (`blackbird tier` / `blackbird-ui`).
- **2D Realism (`realism_2d.all_passed = true`)**:
  - `NACA 0012` $M_{cr}$: `0.7144` vs `0.73` (`±0.02`).
  - `NACA 0012` $C_{l,\max}$: `1.3287` vs `1.39` (`-4.41%`, gate `±5%`).
  - `NACA 2412` $C_{l,\max}$: `1.5557` vs `1.582` (`-1.66%`, gate `±5%`).
  - `NACA 0012` $C_l$ max err `1.66%` (`<= 3%`), $C_d$ max err `8.87%` (`<= 10%`); `NACA 2412` $C_l$ max err `2.89%` (`<= 3%`), $C_d$ max err `6.56%` (`<= 10%`).
  - $e^N$ transition (`Top_Xtr`, AirfoilTools `xf-n0012-il-1000000` & `xf-naca2412-il-1000000`, `Re=1e6, Ncrit=9`, gate `±0.05` chord): all 10 points pass (`0012`: max err `0.0479` at `alpha=6`; `2412`: max err `0.0434` at `alpha=6`).
  - Dryden gust filter: deterministic seeded spectrum matches Dryden Lorentzian.
- **Progress events (`progress_events.passed = true`)**: `run_scene_with_events` emits 4 ordered JSON events on `stderr`, preserving `scene_hash` and `results_hash`.
- **Demo suite (`demo_run.all_passed = true`)**: 6 demo-eligible CPU solvers complete deterministically in `~27 ms` total (`< 60 s` gate).

## Phase 2-3 Gates (Roadmap, targets, not yet measured)
- **Phase 2 (GPU LBM)**: Cylinder drag within `5%` at `Re = 25,000`; NACA 0012 3D wing `CL` within `5%` / `CD` within `10%` of wind-tunnel data; `30M`-cell case `10,000` steps in `< 10 min`; grid convergence `< 3% CL`.
- **Phase 3 (RANS)**: NACA 0012 `CD` within `5` drag counts of Ladson TM-4074 (`Re = 6e6`); CRM coarse-grid within `20` counts of DPW-IV mean.

## Measured today: RANS solver (`rans::solve_rans_3d`)
- Formulation: cell-centred finite-volume SIMPLE loop — Rhie-Chow
  momentum interpolation, Jacobi-preconditioned conjugate-gradient pressure
  solve, standard SIMPLE ordering (`p'` correction then `u` then `p`), no
  pseudo-transient continuation. Laminar viscosity comes from
  `nu = u_ref * mesh.height / Re`; the Spalart-Allmaras branch is retained
  but the shipped gates run the laminar/steady path. Default `k-omega SST`
  remains the turbulent option, with the SA eddy-viscosity clamp at
  `1e3 * nu + u_ref * mesh.height`.
- Limits, stated plainly: this is **not** a Gmsh/CGNS import solver and its
  numbers must not be quoted against DPW data. It solves the structured
  demo meshes built in code (`build_3d_separated_mesh`,
  `build_periodic_channel_mesh`), the headline is **drag only**
  (`cl = cm = 0`, `attached_flow = false`), and the verified Reynolds
  number is `1e3` on a `40x20x2` grid plus `Re = 50` in the periodic
  channel. `cd_total = 3.14` at `Re = 1000` on that coarse grid is a
  qualitative separation result, not a drag-count claim.
- Grid convergence: `drag_is_grid_convergent` (inline test) refines the
  step mesh and checks the drag change shrinks.
- Residuals and reattachment are reported per run; `reattachment_x` is
  measured from the wall-shear sign change, not fitted.

## Measured today: Unstructured Gmsh RANS (`unstructured_rans::solve_unstructured_rans`, S1)

- Input: ASCII Gmsh `.msh` v2 (`.msh` v4 and binary are refused), named
  boundary groups `inlet` / `outlet` / `wall` / `symmetry` / `farfield`.
  A boundary face with no group, an unmapped group name, or a physical tag
  that `$PhysicalNames` does not define is an error naming the item; there
  is no silent `"wall"` fallback.
- Discretisation: cell-centred FVM SIMPLE, Rhie–Chow face flux, Green–Gauss
  gradients, upwind convection, `faer` LU for the pressure-correction
  system. The outlet is a fixed-pressure boundary (`p' = 0` on the face,
  a Dirichlet coefficient in the correction matrix), so its cells keep their
  continuity rows. The corrected face flux is carried between iterations;
  without that the inlet and outlet fluxes drift apart.
- Measured, 16x8 quad channel (128 cells, 2.0 m x 0.5 m), `Re = 1000`,
  80 outer iterations, SST: velocity residual `6.5e-9`, continuity residual
  `1.4e-8`, inlet flux `0.5000000` and outlet flux `0.5000000` (exact to
  the linear solve), inlet-to-outlet static pressure drop `0.244` `m²/s²`,
  `cd = 0.1896` (all viscous; a straight channel wall has no axial pressure
  force). Velocity profile at the outlet column is developing
  (`0.58 / 1.03 / 1.21` from wall to centre), not parabolic — `L/H = 4` is
  far inside the entrance length at this Reynolds number.
- Grid study (`run_rans_grid_study`): 8x4, 12x6 and 16x8 meshes report
  `cell_counts = [32, 72, 128]`, the drag change between grids, and the
  observed order `log(c1/c2)/log(r)`.
- **S2 is NOT met**: the force and moment integral (pressure `-∮ p n̂ dA`,
  viscous `∮ τ_w dA`, moment about a configurable `moment_ref_m`) is built,
  but no body case has been compared with reference data.
- **S3 is NOT met**: the grid study runs on a straight channel with no body,
  so it measures numerical consistency, not a converged body drag.
- Boundary condition coverage: inlet/farfield are velocity Dirichlet with
  zero-gradient pressure; wall is no-slip; outlet is zero-gradient velocity
  with a fixed pressure; symmetry is slip. There is no pressure inlet, no
  mass-flow outlet, and no wall function yet (the near-wall layer is
  resolved by the mesh, which is why the channel is laminar).

## Measured today: Structures (`blackbird-structures`, 28 gates in `verify`)
- **Phase 0**: 10-bar planar truss (`disp_rel_err <= 1%`, `reaction_rel_err <= 1e-6`).
- **Phase 1**: Cantilever beam (`1%`), simply supported beam (`1%`), plate with circular hole `Kt = 3.0` (`3%`), Lamé thick-walled cylinder (`2%`), Hex8/Tet4 solid patch test (`1e-10`).
- **Phase 2**: Cantilever modal modes 1–3 (`2%`/`3%`), free bar thermal expansion (`0.1%`), constrained bar thermal stress (`1%`), steady 1D conduction (`1%`).
- **Phase 3**: Euler column buckling (`2%`), DKT Tri3 plate buckling (`5%`), Steel 4340 S-N life (relative error `<= 1e-9` against the material's own tabulated point), centre-cracked plate `K_I` (`5%`).
- **Phase 4**: Large-deflection cantilever (`3%` vs Mattiasson 1981), elastic-perfectly-plastic bar, Neo-Hookean tension (`3%`), `[0/90]s` CLT ply stresses (`2%`) & first-ply failure (`5%`).
- **Phase 5**: SDOF harmonic resonance (`2%`) & transmissibility (`3%`), cantilever base excitation (`3%`), Miles random PSD (`5%`), Newmark-β free damped decay (`3%`).
- **Phase 6**: Elastic sphere Hertz drop test (`5%`), Taylor impact rod (`5%`), DEM wall contact + Archard wear (`F_peak` and one wear step against closed forms, `5%`), one-way DPM Stokes trajectory (`2%`).
- **Phase 7**: SIMP MBB topology optimization (`>= 30%` compliance reduction,
  `vol_frac = 0.50 +- 0.01`, scored on the returned density field),
  cantilever sizing (+ `b_min_m` bound) + Legacy VTK export.

### Structures — honesty notes added in this cycle
- **Modal mass basis**: `hex8_mass_3d`, `tri3_shell_mass` and
  `quad4_shell_mass` build real consistent mass matrices (CST
  translational terms plus the exact plate rotational inertia; shell mass
  uses `rho * t * A` and the `t^2/12` rotary term). The earlier
  `rho * 1e-4` stand-in in `thermal.rs` is gone, so a modal frequency now
  scales as expected with shell thickness. Tests check symmetry, positive
  diagonal, total mass `= 3 * rho * V` (solids) or `3 * rho * A * t`
  (shells) and per-translational-DOF row sums.
- **Stress recovery**: `recover.rs` reports stress only for elements it
  can compute (Tet4, Hex8, Tri3 shell). `Quad4` stress recovery returns
  `AssembleError::UnsupportedElement` instead of a fabricated tensor.
- **Buckling**: an element kind the eigenvalue assembly cannot handle now
  returns a loud `BucklingError::Failed` naming that kind, rather than
  reporting "no buckling modes".
- **Mesh intake**: `parse_gmsh_msh2` rejects `$MeshFormat` versions other
  than `2.x` (including `4.x`) and rejects binary files, naming the
  format it found. It never silently parses a `msh4` file as `msh2`.
- **Fracture**: Paris law uses the cyclic range `ΔK = (1 - R) * K_I` from
  the new `stress_ratio_r` field (`R` validated to `[0, 1)`); a test pins
  `da/dN` to exactly 8x at `R = 0.5`, `m = 3`.
- **Fatigue**: a compressive mean stress is treated conservatively as
  fully reversed (documented in the module, not silent).
- **Composites**: the doc no longer claims Puck; `implemented_criteria`
  lists what actually runs, `dominant` includes max-strain and Tsai-Wu,
  and `delamination_risk` is labelled a matrix-mode proxy.

### Structures — gates that were scoring nothing (fixed this cycle)
- **`fatigue_sn_life`** compared a life against a hard-coded `1.0e5` cycles
  inside a `0.5x..2.0x` "scatter band" and only required the second fixture
  to be finite. Any factor-of-two interpolation bug passed. It now takes the
  middle tabulated point of the material's own S-N curve, builds the fully
  reversed history `[-A, +A, -A]`, and requires the returned life to match
  that tabulated cycle count with relative error `<= 1e-9` (measured
  `1.46e-16`, one counted cycle). `sn_cycles_for_stress` also documents and
  keeps the runout clamp below the lowest tabulated stress (it is *not*
  infinite life: `verify` would otherwise hide damage below the knee for a
  material with no endurance limit, such as aluminium).
- **`dem_wall_contact`** only checked `force > 0 && wear > 0`. It now checks
  three closed forms: the elastic peak force `v*sqrt(m*k_n)` (measured
  `1.10e-2` relative, which is the discrete-spring overshoot and inside the
  `5%` band), energy conservation of the bounce (`v_out` vs `v_in`,
  `1.02e-3`), and one Archard step `k_w*F_n*ds` with the trapezoidal slip
  (`2.7e-15`).
- **`cantilever_base_excitation`** passed on `srss > u_meas`, which is true
  for any non-zero second mode. It now compares the SRSS combination against
  `sqrt(sum of squares)` (`1.5e-16`).
- **`fracture.rs`** refuses net compression (`remote_stress_pa < 0`): under
  compression the crack faces overlap, LEFM does not apply, and the
  maximum-hoop-stress branch selects the wrong Erdogan–Sih root. Non-finite
  inputs, non-positive `paris_c`/`paris_m` and negative `delta_cycles` are
  refused by field name instead of returning `Some(0.0)`. The result hash now
  covers the whole result (J, angle, Paris growth) instead of `K_I` alone.
  `k_from_j_pa_sqrt_m` is documented as the combined-mode magnitude
  `sqrt(K_I^2 + K_II^2)`, not an independent `K_I` estimate.
- Gate fields are labelled: `StructGateResult` carries the primary metric and
  tolerance for humans, while `passed` is the authoritative verdict, so gates
  whose criterion is not literally `measured_value <= tolerance`
  (`simp_mbb_topology` now scores `volume_fraction_err`, `sizing_and_vtk_export`
  scores the tip-deflection constraint error) no longer publish a number that
  reads as a failure.

### Structures — contracts added after the SIMP/optimize audit- **SIMP compliance belongs to the returned design**: `run_simp_mbb_2d`
  scores one design per optimality-criteria iteration and once more after
  the last update, so `final_compliance_j` and
  `compliance_reduction_fraction` describe the densities in
  `densities` (the loop's last update used to be reported unscored).
  A non-finite solve returns `OptimizeError::SingularSystem` (the design
  has a mechanism) instead of propagating `NaN`. `penal`, `r_min` and
  `max_iter` are validated; `max_iter = 0` is refused.
  Gate unchanged: `>= 30%` compliance reduction at `vol_frac = 0.5 +- 0.01`
  (`verify --group structures` -> `simp_mbb_topology`).
- **Cantilever sizing honours the manufacturing minimum**:
  `optimize_cantilever_sizing` takes `b_min_m` and reports
  `width_limited_by_b_min`. When the minimum governs, the deflection is
  below `delta_max_m` and the mass is recomputed from the actual section
  (the doc used to promise `b >= b_min` while the code had no such bound).
  `length_m`, `e_pa`, `rho_kg_m3`, `delta_max_m`, `b_init_m` and
  `tip_load_n` are validated.
- **Preflight rigid-body check is a rank test**: `structures::preflight`
  builds the rigid-mode matrix for the constrained DOFs and requires
  `rank == 6`, so a collinear bar needs 5 constraints and duplicate BCs on
  one DOF no longer pass. Blocker codes: `bc_node_out_of_range`,
  `bc_dof_out_of_range`, `bc_value_not_finite`, `bad_symmetry_axis`,
  `conflicting_bc`, `unsupported_element`.
- **Distributed beam loads are consistent**: `assemble.rs` distributes
  `q` with the consistent nodal loads in the element frame (transverse
  `qL/2` plus `qL^2/12` end moments, both bending planes, rotated back to
  global), matching the closed form to `< 1e-6`. A load on a non-beam
  element returns `AssembleError::LoadOnWrongElement` instead of being
  skipped.
- **`explicit.rs`** reports `contact_occurred`; a rebound coefficient is
  `0.0` when no contact happened, and the Taylor rod radial return uses
  `sigma_y + H*|eps_p|`.
- **`particles.rs`** validates DEM/DPM inputs and refuses a time step
  above `0.1 * 2*pi*sqrt(m/k_n)` (`dt_s` too large is an error, not a
  clamp). `archard_wear_follows_the_law_for_one_step` pins the Archard
  form `k_w * F_n * ds` with the trapezoidal `ds`; `friction_never_reverses_the_slip`
  pins the Coulomb impulse cap `m * vt / dt`.
- **`dynamics.rs`** names the random-response peak rate honestly:
  `RandomPsdResult.peak_rate_hz` is `sqrt(m4/m2)` from the PSD, **not** a
  Dirlik rainflow range count (the serde alias `dirlik_equivalent_cycles_per_s`
  is kept for old files, and the doc says the Dirlik range PDF is not
  implemented). `combine_response_spectrum` returns `Result` with validated
  `(0, 1)` damping, and `peak_frequency_hz` is initialised from the sweep
  instead of a 0 sentinel.
- **`nonlinear.rs`** returns `NonlinearError::SingularTangent { step }`, so
  a singular tangent stops the step instead of producing garbage; penalty
  contact and `bilinear_plastic_1d` validate their inputs.

### Structures — thermal transient and radiation (measured this cycle)
- **Radiation is iterated, not linearised once**: `solve_with_radiation` and
  the transient path both run a Picard sweep
  (`RADIATION_MAX_ITER = 100`, `RADIATION_TOL_K = 1e-8`) on the radiation
  conductance, so a surface far from the initial guess is no longer solved
  with a frozen `T^4`. Non-convergence is an error naming the step.
- **Transient obeys the FE capacity**: with node 0 fixed, node 1's capacity
  is the diagonal `(1/3) rho cp A L` of the consistent
  `(rho cp A L / 6)[[2,1],[1,2]]`; the test reads it from
  `bar2_thermal_2x2` rather than re-deriving it. Backward Euler on
  `tau = C / (kA/L + hA)` reproduces the closed form, and halving `dt`
  reduces the error by ~2 (measured on `Steel 4340`, `h = 40 W/m2K`).
- **Fixed temperatures are imposed on the initial field**: a transient that
  started with a constrained node still at ambient injected a one-step heat
  impulse that then decayed with the body's own time constant and biased
  every later step. That was the cause of a persistent ~1.9 K offset.
- **Every BC is validated before assembly**: `ThermalError::NodeOutOfRange`
  / `BadValue` / `NonPositiveParameter`. A silently ignored BC used to
  produce a converged-looking answer.
- **`run_bar_thermal_stress` reports real bookkeeping**:
  `reaction_sum_n`, `applied_load_sum_n`, `min_safety_factor_yield` and
  ranked `top_element_ids` (they were zeros and `vec![0]`). Gate:
  a bar held at both ends with a 1 kN mid-span load balances to
  `rel < 1e-9`, and the peak axial stress is not below
  `E * alpha * dT`.

## Measured today: Core suspension models (`blackbird-core::suspension`)
- **Every stepper returns `Result`**: `quarter_car_step`, `half_car_step`
  and `OleoGear::step` validate the parameters, the state and `dt_s`
  (`SuspensionError` names the offending field). A `NaN` state or a zero
  `dt_s` is an error, never a silently frozen simulation.
- **The tyre is one-sided**: `max(0, k_t * (road - wheel))`, so a wheel
  above the road free-falls instead of being pulled down
  (`a_wheel_above_the_road_falls_freely_instead_of_being_pulled_down`
  pins exactly `-g * dt`).
- **Internal substep from the stiffest mode**: `dt_internal =
  0.2 * 2 / omega_max` with `omega_max` from the tyre, ride and pitch
  modes, capped at 20,000 substeps, so a caller's coarse `dt_s` is stable.
- **Theory gates** (no reference data needed):
  `quarter_car_free_period_matches_the_low_eigenfrequency` measures the free
  period and matches the low root of `det(K - omega^2 M) = 0` to `2%`;
  `half_car_pitch_period_matches_the_pitch_mode` matches
  `sqrt(k_pitch / I_pitch)` to `5%` (bounce coupling); the compliant-tyre
  body mode is below the rigid-tyre ride frequency; `half_car_static_sag_carries_the_axle_loads`
  pins the corner load from the CG position to `1e-6 N`.
- **Half car validates its geometry**: `wheelbase_m` must equal
  `cg_to_front_m + cg_to_rear_m` (`InconsistentWheelbase`) and the two
  corner `sprung_mass_kg` values must add up to `sprung_mass_kg`
  (`InconsistentSprungMass`).
- **Oleo gear has a real bump stop**: `stroke_m` plus
  `bump_stop_stiffness_n_m`; `spring_force_n` adds
  `k_stop * (compression - stroke)` beyond the stroke, so a hard drop is
  bounded (`oleo_bump_stop_absorbs_a_hard_drop`) instead of compressing
  without limit. The strut force is clamped at zero, so a fast rebound lets
  the body free-fall rather than being pulled down. `OleoState` stores
  `body_z_m` / `body_vel_m_s` and derives `compression_m`/
  `compression_vel_m_s`/`bottomed()` from them.
- `blackbird scenario airplane-taxi` uses the half car with corner springs
  sized from the CG split (`corner_sprung = mass * arm / wheelbase`), so
  the gear model no longer needs a `wheelbase = 2.4 m` (which disagreed
  with its own 1.6 + 0.8 arms) and the corner masses add up to the body
  mass.

## Measured today: Electromagnetics (`blackbird-emag`, 2D planar only)
- **Dirichlet is eliminated, not zeroed**: the constrained rows and columns
  are removed and the reduced free-node system is solved, so the boundary
  potential enters the right-hand side exactly (row zeroing used to drop
  the coupling term). Gate:
  `slab_magnetostatics_converges_to_analytic_1d_solution` measures the
  one-dimensional analytic solution on a slab with `nx = 20/40/80/160` and
  reports `L_inf` relative errors `2.27e-3 -> 9.25e-4 -> 3.24e-4 ->
  1.03e-4` (convergence rate `> 0.8`), i.e. the discretisation converges,
  not just "runs".
- **No silent clamps**: the `.max(1.0)` relative-permeability clamp and the
  `.unwrap_or(1.0)` fallbacks are gone (`BadRelativePermeability`,
  `NodeIndexOutOfRange`, `BoundaryFlagMismatch`, `NoDirichletNode`,
  `SingularSystem`, `BadEddyInput`). `eddy_current_skin_depth_and_loss`
  returns `Result` and refuses non-physical inputs.
- Scope reminder: this is **2D planar magnetostatics** (Tri3, linear
  material). No axisymmetric or 3D Maxwell solve exists.

## Measured today: UI display and render path (`blackbird-ui`)
- **Pick box is the real mesh bounds**: `DisplaySnapshot.bbox_min/max` is
  computed from the built vertices (`bbox_of`), not a hard-coded
  `[0,-0.15,-1]..[1,0.15,1]` box that rejected rays at the wing tip.
  `the_pick_box_covers_the_whole_display_mesh` checks every vertex and a
  tip pick.
- **Pick readout says what the scalar is**: `PickHit.value` plus
  `PickQuantity` (`PressureCoefficient` / `Scalar`); only a Cp pick also
  shows `|V|/V_inf`, so a stress or temperature field no longer prints a
  fake speed ratio.
- **Scalar/length mixing is refused**: `build_triangle_mesh_snapshot`
  ignores a scalar array whose length differs from the point count and says
  so in the colour-bar label, rather than colouring some vertices by a
  scalar and others by their height. Without scalars the label reads
  `(height y)`.
- **Structural display scales displacement, not position**:
  `DISPLACEMENT_EXAGGERATION = 25` multiplies `(displaced - undeformed)`
  only; the earlier `y * 25` on actual coordinates stretched a 1 m beam to
  25 m. The drawn skin radius is derived from the element length
  (`display_skin_radius`, capped at 6% of the member length), not a fixed
  0.035.
- **A single-point profile no longer indexes past its array**:
  `PoiseuilleProfile` with one sample builds two vertices and no quads
  (`a_single_point_profile_draws_without_indexing_past_the_array`).
- **Shadow projection fixed**: the sun's orthographic `z` scale was
  `+1/(far-near)` for a right-handed view looking down `-Z`, which put every
  shadow depth outside `[0, 1]` and made `shadow_pcf` return `1.0`
  (unshadowed) everywhere. The scale is now `-1/(far-near)`
  (`sun_light_matrix_maps_the_model_centre_into_clip_space` checks the
  centre lands inside the unit cube, `0 <= z <= 1`).
- **Empty buffers are skipped**: `upload_snapshot_if_needed` only creates a
  vertex/index buffer when the list is non-empty, so a snapshot without
  wires or slices cannot request a zero-length GPU buffer.
- **Ribbon width tracks model size**: `ribbon_half_width(extent)` keeps the
  wireframe and grid visible from a 20 mm part to a 20 m assembly.
- **Camera pan works at the pole**: a top-down view no longer has a
  degenerate right vector, so panning moves the target.

## Measured today: GPU external LBM (`blackbird-gpu::external_lbm`)
- The CPU fallback mirrors the WGSL kernel line for line: same D3Q19
  streaming order, `FLIP_Y` index convention, half-way bounce-back with
  the Bouzidi curved-wall fraction, and a real `flag == 3` pressure
  outlet. `cpu_fallback_matches_reference_kernel` pins the two paths
  together (measured `cpu = 1.0226` vs `gpu = 1.0340` on the same case).
- Hydrodynamic forces are accumulated every step and averaged over the
  second half of the run on both backends, so a force readback is a
  time average, not a single sample.
- `cylinder_lbm` reports `total_mass` as a real sum of lattice densities
  read back through the new `rho_out` binding (binding 5); the test
  `cylinder_total_mass_is_a_real_density_sum` checks it equals
  `mean_rho * fluid_cells`. This is still a benchmark-grade body flow:
  no validated external-flow drag gate exists yet (S4 remains open).
- **Settling diagnostic**: `ExternalLbmResult` now carries
  `cd_window_first`, `cd_window_second` and `cd_window_drift` (relative
  change of the mean across the two halves of the averaging window). A
  large drift means the run is still transient and `cd` must not be
  quoted as a steady result. This closed a real overclaim: the previously
  recorded cylinder `Cd = 1.126` came from a window that had not settled.
- **Cylinder grid study (measured, Dell RTX 3050, 2026-12-11)**:
  `cargo test -p blackbird-gpu --release --test cylinder_drag_grid_study
  -- --ignored --nocapture` runs Re = 25,000 on three grids with the
  convective time held fixed. The reference length and area are measured
  from the voxelised body (`projected_height_cells`,
  `frontal_area_cells`); this run replaced a hand-derived
  `2r / (1.2 / nx)` area that used `nx` spacings where the voxelizer
  places `nx - 1`, and that error understated `cd` by ~6%.

  | Grid | cells/D | steps | Cd | drift | vs 1.2 |
  |---|---|---|---|---|---|
  | 80x64x48 | 10.0 | 2000 | 1.3433 | 8.1% | +11.9% |
  | 120x96x72 | 16.0 | 3000 | 1.2167 | 11.9% | +1.4% |
  | 160x128x96 | 20.0 | 4000 | 1.2229 | 17.4% | +1.9% |
  | 160x128x96 | 20.0 | 8000 | 1.0954 | 7.3% | -8.7% |

  Reading: the time-averaging window is still not settled at any tested
  length (drift 7–17%, against the `< 1.5%` the earlier study reached),
  so no number in this table is a steady `cd`. The `+1.4%` / `+1.9%` rows
  are the least converged of the four and must not be quoted as agreement.
  The longest window on the finest grid gives `1.0954`, **-8.7% below the
  published 1.2**, so the S4 gate (5% at Re 25,000) is **NOT met**. That
  is recorded, not tuned away. Likely contributors, not yet separated:
  ~16% box blockage with free-slip side walls, the Smagorinsky constant,
  and a 10–20 cell/diameter boundary layer. The next step is a longer
  averaging window and a blockage study before touching the closure.

## Measured today: UI result export (`blackbird-ui::q_window`)
- `export_cgns_adf` is a **human-readable text dump**, not a conforming
  CGNS/ADF file; the header, doc comment, on-screen report and tests all
  say so (`NOT a conforming CGNS/ADF file`). The round-trip test compares
  this writer with its own parser, never with the CGNS standard. Real ADF
  is fixed-block binary and real CGNS/SIDS needs the ADF or HDF5 library;
  use an external writer for a standards-compliant file.

## Measured today: Live Real-Time (`blackbird-live`, 10 gates in `verify` -> `live_all_green`)
- **Phase L0**: `poiseuille_live_steps` (L2 <= 3% at steps 1000/1500, mass conservation), `live_monitor_determinism` (`0.0` diff across 60 steps + mid-run BC).
- **Phase L1**: `cylinder_re100_live` (GPU LBM `384x256x1` Re=100 Strouhal: code gate `0.155–0.175`, literature band `0.164–0.167`, Dell measured `0.1712`; online shedding + Q-criterion/LIC/particles/streaklines).
- **Phase L2**: `uvlm_settled_matches_vlm` (settled `CL` within 5% of steady VLM), `uvlm_aoa_step_continuous` (4->8 deg step response continuous and settles within 5%).
- **Phase L3**: `cantilever_live_newmark` (constant-`dt` single `faer` LU factorization, settled `delta = 1.60 mm` and `sigma_max = 24.0 MPa` within 1%, `<= 1.0 ms/step` release), `hertz_sphere_contact` (peak pressure equal to `3F/(2 pi a^2)` from the returned force and radius, `a = sqrt(delta R*)` to `1e-9`, and the case value `sigma_zz = 2798.3 MPa` within 1%).
- **Phase L5**: `paris_crack_growth_live` (incremental `da/dN` vs closed-form integration <= 1%), `miner_fatigue_live` (two-block Palmgren-Miner `D = 1.000` within `1e-6`), `pod_rom_convex_hull` (in-hull L2 `<= 1e-4`, out-of-hull flagged `"ROM — unverified"`).

### Live — session transport and honest field labels (fixed this cycle)
- **A failing step ends the run and is readable**: `LiveHandle` used
  `if let Ok(out) = stepper.step()`, so a diverged solver spun forever while
  the UI still said "running". The worker now records the error in
  `LiveHandle::last_error()` (shared `Mutex`, readable from any thread) and
  returns. A rejected `ParameterUpdate` is recorded the same way and the run
  continues, so one bad slider value neither kills nor silently ignores the
  session. Both paths have tests (`a_failed_step_is_reported_and_ends_the_worker`,
  `a_rejected_parameter_update_is_recorded_and_the_run_continues`).
- **`Drop` cannot hang**: it sets an `AtomicBool` stop flag before
  `try_send(Shutdown)`, because a full command ring made `try_send` fail and
  `join()` blocked forever.
- **`MonitorSample` fields mean what they are named**: `residual_or_error` was
  carrying the cylinder Strouhal estimate and the fsi lift force, and two L5
  steppers put a fracture/damage boolean there. Those moved to the new
  `aux_metric: Option<NamedMonitor>` (`strouhal_estimate`, `lift_n`,
  `fractured_flag`, `failed_flag`); `residual_or_error` is now a residual or
  `0.0` where none is tracked.
- **L5 steppers no longer pretend to be flow profiles**: they emitted
  `LiveFieldSnapshot::PoiseuilleProfile(vec![a, dK])`, so the viewport drew a
  crack length as a velocity profile. New variant
  `LiveFieldSnapshot::ScalarTrace { label, primary, secondary }` renders no
  mesh and prints both scalars in the colour-bar label.
- **UVLM**: the `a/W` clamp to `0.92` in `ParisCrackStepper` is now an explicit
  bound (`MAX_HALF_WIDTH_RATIO`) and `step()` errors past it instead of
  silently evaluating an out-of-range Feddersen correction. `UvlmWingStepper::new`
  returns `Result` and refuses zero panels / non-positive span, chord, speed or
  `dt` (they divided by zero into NaN). The air density (`1.225`), vortex-core
  area (`1e-5 m^2`) and wake-row budget (`36`) are named constants/fields
  instead of literals in the loop. The reported `cdi` is still a magnitude, but
  `last_cdi_signed` is kept and a test pins that positive lift gives positive
  induced drag, so an `abs()` can no longer hide a flipped circulation.
- **Caveat kept honest**: the live UVLM ring lattice is shifted a quarter panel
  aft of the leading edge, so the whole vortex system sits at
  `[0.25 dx, chord + 0.25 dx]` rather than `[0, chord]`. It is a uniform shift
  of a small fraction of a chord and the gates are tolerance-based against
  steady VLM, but it is a modelling offset, not an exact leading edge.

## Measured today: CAD solver and vehicle geometry (this cycle)
- **Sketch solver is Levenberg–Marquardt**: `cad/sketch.rs` adapts `lambda`
  per iteration, rejects any step that does not reduce the residual, and
  stops when the step is numerically zero instead of looping to the damping
  ceiling. Damping is `lambda * I`, not `lambda * diag(J^T J)`: an
  under-constrained sketch has a rank-deficient `J^T J`, so diagonal scaling
  amplifies a coordinate no constraint touches. Measured:
  one distance constraint between two free points, start `(0,0)-(2.4,0.3)`
  -> Marquardt diverged on the first step and stalled at `4.9e-2` residual;
  `lambda I` converges in 2 iterations to `1.4e-12`. A far, badly scaled
  start (`40,-35`) converges in 3.
- **`free_dofs` is remaining mobility**: `n_vars - rank(J)`, from a row
  echelon reduction with a relative pivot tolerance. A fully constrained
  3-4-5 triangle reports `0`; a single distance between two free points
  reports `3`. The old field returned the free coordinate count.
- **Sketch inputs are validated**: `SketchError::{BadTolerance, BadDistance,
  Stalled}`; an inconsistent constraint set returns `converged = false` with
  its residual rather than an error or a false success.
- **Vehicle geometry**: the drone arms run from the body centre to the motor
  axis (they used to be translated half a length outward, leaving a root gap
  and overshooting the tip); the fuselage occupies exactly `[0, L]` on X (the
  apexes were at `-0.06L` and `1.04L`, making a "7 m" fuselage 7.7 m);
  `expected_bbox` + `bbox_difference_m` check the built models against the
  input numbers per axis (drone within the prop-disc envelope, airplane
  within 5 cm, wing span exact to `1e-9`).
- **Actuator disk shares its housing's frame**: `build_actuator_disk` used to
  be given the assembly's absolute engine `position` while the housing mesh
  was built at the origin, so `engine_left.stl` and `engine_left.disk.stl`
  sat metres apart. The disc is now built on the housing inlet plane
  (`x = 0`, thickness 0.02 m, radius = `propeller.radius_m`) in the same local
  frame, and the declared placement is reported as
  `AircraftComponentReport.position_m` so the parts can be assembled. The
  new test `actuator_disk_sits_in_the_housing_frame` checks the disc is
  thin, straddles `x = 0`, lies inside the housing extent and reaches exactly
  the propeller radius. A propeller radius larger than the housing
  `outer_radius_m` is refused by name, as is a non-positive radius.
- **The analytic mesh generators are closed and outwardly wound**: the
  sphere had one duplicated vertex ring per pole (4·`n_lon` boundary edges)
  and inward winding (signed volume `-4.144` where `+4.188` is expected);
  both are fixed, the poles are single vertices, and the generators return
  `Result` (a non-positive radius or a too-fine/too-coarse band count is
  refused by name). New `mesh_quality` / `mesh_signed_volume` in
  `gpu/job4_mesh.rs` are the check: closed, consistently oriented, no
  degenerate triangles, and volume within 3% of `4/3 pi r^3` at 24x32 with a
  monotone improvement across 2x3 -> 12x16 -> 20x28 -> 24x32. The cylinder
  matches its inscribed `n`-gon prism to `1e-12` at 3/12/28/64 sides.
- **STL welding folds `-0.0` onto `+0.0`**: an exporter writing `-0.000000`
  on some facets used to split those corners into two vertices and make a
  closed mesh read as open. Stored coordinates are normalised too.
- **Rotating-sphere case measured its own reference wrong**: it took the
  diameter from `(6r + 0.4) / nx` while voxelising a `(10r + 0.4)` domain,
  understating the lattice diameter by ~1.6x and `cd` by ~2.7x. The case now
  takes one `RotatingSphereSpec.cells_across`, builds the domain with
  `external_lattice_for_bounds`, and measures the reference length and area
  from the voxelised body every block
  (`rotating_sphere_reference_length_matches_the_voxelised_body`: 12 cells
  across a diameter yields 11–13 rows and a frontal area within 15% of
  `pi d^2 / 4`).
- **MAC is the spanwise integral, not the mean chord**:
  `aircraft::mean_aerodynamic_chord_m(root, tip)` replaces
  `0.5 (root + tip)` for a linearly tapered wing:
  `MAC = (2/3) c_r (1 + lambda + lambda^2) / (1 + lambda)`. The trainer wing
  (`c_r = 1.5`, `c_t = 1.0`, `lambda = 2/3`) measures `1.26667` where the
  old mean chord said `1.25`; the two only agree for a rectangular wing.
  Test `mean_aerodynamic_chord_matches_the_tapered_wing_integral` checks it
  against a numeric integral of `c^2` over the semispan at four taper ratios,
  plus the rectangular (`MAC = c`) and point-tip (`2/3 c_r`) limits.
- **Checkpointed LBM timing is measured, not invented**:
  `run_lbm_case_checkpointed` and `run_lbm_case` now share one
  `run_checkpointed_inner` (they were ~70 duplicated lines, and the duplicate
  had drifted). `run_lbm_case_from_checkpoint` reports its own `elapsed_ms`
  and `mlups`; CLI `lbm-job8` asserts both are `> 0` for a restored run, so a
  zeroed timing field cannot pass again.

## Measured today: Daemon queue (`blackbird-daemon`)
- **Orphaned jobs are recovered on open**: a `queued`/`running` record left
  by a killed process has no worker. `open` marks it `Failed` with the reason
  and writes the recovery back, so `submit` can run the scene again. Leaving
  it live made dedupe return an id that never progressed.
- **No fabricated headline**: the GPU bench branch reports
  `cl = cd = cm = 0` with an `attached_flow: false` note; it used to put the
  measured MLUPS into `cl`. The throughput number stays in
  `gpu_lbm_bench.mlups`. **The same defect existed in the CLI `run` bench
  branch** (found and fixed in the next cycle): it reported
  `cl: bench.mlups`, so a 900 MLUPS bench run claimed `CL = 900`. Both
  branches now zero every headline coefficient.
- **A channel has no lift**: `scene_run` reported `cl: u_max` for
  `lbm_poiseuille_cpu`, putting a peak lattice speed in a lift coefficient.
  All headline coefficients are now `0.0`; the real measurement is
  `lbm_poiseuille_cpu.u_max`, and the demo smoke gate reads it from there
  (`demo.rs`) instead of from `Cl > 0`.
- **Progress is not invented**: the queue reports `0.0` while running and
  `1.0` when done, because it cannot see inside a solve.
  `cancel` is honoured before the solve and after it returns; there is no
  mid-solver interrupt hook, and the doc says so.

## Measured today: silent-default removals (this cycle)

Every item here was a value that looked like a physics result but was a
fallback for a missing input. The fix is always the same shape: refuse with an
error that names the field, never substitute a plausible zero.

- **MCP tool arguments** (`blackbird-mcp`): `args.get(k).and_then(|v| v.as_f64())
  .unwrap_or(d)` meant `{"alpha_deg": "4"}` solved at the default angle and
  returned a coefficient that looked real. New `num_arg` / `count_arg` refuse a
  present-but-wrong-type or non-finite key by name (`2.5` and `-3` are refused as
  counts, not truncated). 17 call sites converted across `cfd.vlm_viscous`,
  `cfd.harmonic`, `cfd.rans_unstructured`, `cfd.lbm_external`,
  `multiphysics.cht`, `multiphysics.acoustics`, `multiphysics.emag`,
  `multiphysics.fsi`, `opt.doe_nsga2`, `cad.sketch`, `cad.feature_tree`,
  `cad.mates`, `vlm.avl`, `script.run`. Gate:
  `physics_args_with_the_wrong_type_are_refused` (10 wrong-type cases plus a
  correct call that must still succeed).
- **`emag` per-element arrays**: `mu_rel.get(e).unwrap_or(1.0)` and
  `jz_a_m2.get(e).unwrap_or(0.0)` silently solved a *different* problem when the
  arrays belonged to another mesh (vacuum permeability, no current). Both must
  now be exactly one entry per element:
  `EmagError::PerElementLengthMismatch { field, elements, got }`. Short and long
  arrays are both refused. Gate: `bad_inputs_are_rejected_not_clamped`.
- **Harmonic sweep singular systems** (`structures/dynamics.rs`): an undamped
  drive at a natural frequency makes `K - w^2 M + i w C` singular, the LU solve
  returns `NaN`, and `NaN > peak_amp` is *false* — so the old code reported
  `peak_amplitude_m = 0` with `null` amplitudes in the hashed JSON for a
  structure that is in fact resonating to infinity. It now errors, naming the
  frequency and DOF and pointing at the missing damping.
- **`structures/dynamics.rs` module doc**: the header claimed "PSD + Dirlik".
  The Dirlik rainflow-range PDF is not implemented and `peak_rate_hz` is
  `sqrt(m4/m2)`; the header now says so, matching the field doc and `method`.
- **Newmark transient singular mass**: a massless DOF made `M` singular, the
  initial acceleration came out `NaN`, and every later step inherited it. Both
  `M` and `K + a0 M + a1 C` are now checked and refused naming the mass matrix
  or the rigid-body mode. Gates: `harmonic_undamped_resonance_is_an_error_not_a_zero_peak`,
  `newmark_refuses_a_singular_mass_matrix`.
- **`scene_run::build_receipt` result hash**: `serde_json::to_vec(results)
  .unwrap_or_default()` recorded the SHA-256 of **empty bytes** on a
  serialization failure, so two unrelated runs would compare equal and the
  determinism gate would pass over a real failure. It returns
  `Result<RunReceipt, SceneRunError>` now.
- **`cli aircraft build` masses**: a build report missing `volume_m3` produced
  `mass_kg = 0.0` for a component that has volume. `volume_of_component` now
  requires a finite positive `volume_m3` and names the component.
- **`structures/assemble.rs` aero mapping**: the nearest-aero-point lookup fell
  back to `0.0 Pa` on no match (the empty case is refused earlier, so it was
  unreachable — but it read like a real pressure). Now an error.
- **`core/named_selection.rs`**: a failed target serialization printed
  `"target": null`, which reads as unresolved geometry. It now prints a
  `serialization_error` object.
- **`cluster` slab/VTK/report path** (`blackbird-cluster`): `run_slab_diffusion`
  indexes `initial[(i + nx - 1) % nx]`, so a short field or `nx = 0` panics or
  reads the wrong neighbour; a `NaN` sample propagates into every later step.
  It now refuses a wrong-length field (`LengthMismatch { field: "initial" }`), a
  non-finite sample by index (`NonFiniteFieldSample(i)`), and a non-positive or
  non-finite `alpha` (`BadSu2Input { field: "alpha" }`). `export_field_vtk`
  refuses a wrong-length or non-finite field the same way; a `nan` in a VTK
  scalar block is accepted by readers and looks like data.
  `run_job9_report` used `.map_err(|_| NonFiniteFieldSample(0))` for a VTK
  **parse** failure and `.unwrap_or(false)` for the SU2 export, so a refusal
  became "the field had a NaN at index 0" / "the config is absent". Both now
  propagate: `ClusterError::VtkParse(String)` and `?` on the export. Halo
  threads no longer `expect()`: a send/recv failure, an empty halo message
  (`EmptyHalo(tag)`) and a panicked worker (`WorkerPanicked`) all come back as
  errors. Gates: `slab_diffusion_refuses_bad_input_instead_of_running_it`,
  `vtk_export_refuses_a_wrong_length_or_non_finite_field`,
  `vtk_parse_failure_is_reported_as_a_parse_error`,
  `job9_report_round_trips_the_vtk_field`.
- **Voxelizer inputs** (`blackbird-gpu`): `voxelize_mesh_to_grid` read a
  one-cell axis as two (`nx.max(2)`) while the grid stayed `nx` wide, so the
  spacing did not match the grid; a reversed domain gave a negative spacing; an
  empty triangle list gave an all-fluid grid that still looked like a solve; an
  out-of-range index panicked in the ray-parity loop. Both voxelizers now run
  `validate_voxel_inputs` and refuse by name
  (`GpuError::BadInput { field: "domain_bounds" | "nx" | "triangles" |
  "positions" }`), and `voxelize_mesh_to_grid` returns
  `Result<VoxelGrid, GpuError>`. Gate:
  `voxelizer_refuses_unusable_inputs`. The CLI sphere/cylinder reports also
  take their reference length and area from the voxelised body
  (`projected_height_cells` / `frontal_area_cells`) instead of
  `2r / (1.5 / nx)`, which used `nx` spacings where the voxelizer places
  `nx - 1`.
- **Material property blocks** (`structures/material.rs`): `require_strength`,
  `require_thermal`, `require_orthotropic_elastic`,
  `require_orthotropic_strength` and `require_sn_curve` used to hand the block
  back unchecked. A zero modulus divides by zero inside `reduced_q`, a zero
  strength divides the failure index, and an out-of-order S-N table makes the
  interpolation pick the wrong bracket. Each block is now range-checked with
  the offending field named; a negative CTE is still allowed (physical for
  some directions), conductivity and specific heat must be positive. The S-N
  `cycles` column must be strictly increasing. Gates:
  `rejects_non_physical_property_blocks`,
  `baseline_materials_pass_their_own_property_checks`. `load_material`'s
  directory scan also stops reporting a parse failure as "unknown material":
  the parse error (file and reason) is returned instead.
- **Live cylinder monitors** (`live/cylinder.rs`): `mean_cd_recent`,
  `cl_amplitude_recent` returned `0.0` with no samples and the Strouhal
  monitor reported `0.0` before two zero crossings existed, which reads as
  "steady flow, measured". Both now return `Option<f64>`, the monitor emits
  `aux_metric: None` until an estimate exists, and the `cylinder_re100_live`
  gate reports a failed gate naming the missing estimate instead of `St=0`.
  Gate: `no_history_means_no_estimate_not_zero`.
- **Suspension substep selector** (`core/suspension.rs`): `omega_max_rad_s`
  took the max of the tyre mode and the ride mode only. The unsprung mass is
  held by the tyre spring *and* by its own suspension spring, and the damper
  adds a third explicit-integration limit (`dt < 2 m / c`). For a car these are
  all below the tyre mode, so nothing showed; for a heavy airframe whose
  "corner springs" are sized for a 1.2 Hz ride on a 25 t share, `c / m_unsprung`
  is about 20x the tyre mode. The half-car taxi scenario then diverged to `inf`
  after 0.9 s of road input. The selector now takes the largest of
  `sqrt(k_tyre/m_u)`, `sqrt(k_susp/m_u)`, `sqrt(k_susp/m_s)` and
  `c/min(m_s, m_u)`. Gates:
  `a_stiff_gear_spring_on_a_light_unsprung_mass_stays_stable` (fails on the old
  selector, verified by reverting it).
- **`substep_count` silent clamp** (`core/suspension.rs`): the count was
  `.clamp(1, MAX_SUBSTEPS)`, so a step needing more than 20,000 substeps was
  integrated past its stability limit and returned a divergence that looked
  like a result. It now returns `SuspensionError::SubstepsExceeded { dt_s,
  required, limit }`, naming the step and the required count. Gate:
  `a_time_step_that_needs_more_substeps_than_the_cap_is_refused`.
- **`half_car_step` tyre loads** (`core/suspension.rs`): the stepper returned
  `Result<()>`, so every caller re-derived the gear load as
  `k_tyre * (road - unsprung).max(0.0)` — a second copy of the tyre law that
  drifts from the solver. It now returns `Result<HalfCarTyres { front_n,
  rear_n }>` computed from the state the caller keeps. Gate:
  `half_car_step_reports_the_tyre_loads_it_integrated` (sum equals the vehicle
  weight and the front share matches the CG arm at rest, both to 1e-6).
- **`blackbird scenario drone-gust`** (`blackbird-cli`): the gust load was
  `0.5 * rho * w[1].powi(2) * 0.03 * 1.2 + ...`, with `rho = 1.225` written
  inline, a guessed 0.03 m² reference area, and unlabelled coefficients. The
  square form also loses the gust direction, so wind from either side produced
  the same positive push. Now: density from `AtmosphereCondition::default()`,
  reference areas from the built drone's bounding box (`VehicleReport::bbox`),
  named `DRONE_SIDE_DRAG_CD` / `DRONE_PLAN_DRAG_CD` echoed in the JSON, and a
  signed `signed_drag_n`. The roll angle was `(w[1] * 0.012).clamp(-0.25,
  0.25)`; it is now solved from a two-pad quasi-static equilibrium
  (`pad_equilibrium`): pad datum and roll angle are bisected so the pad normals
  sum to weight minus the vertical gust load and their couple equals the applied
  roll moment. Measured: pad-normal residual `1.7e-8 N` on a `34.4 N` weight,
  roll-moment residual `8.3e-10 N·m`, peak heel `0.0086 rad`, 0 lift-off steps.
  The old `sinkage_rows_match_analytic` gate could not fail (the contact
  sinkage was prescribed from the same analytic value it was compared against);
  it is replaced by the two residuals above.
- **`blackbird scenario airplane-taxi`** (`blackbird-cli`): the gear arms were
  the literals `(1.6, 0.8)` m and the mass had a `max(100.0)` floor. The arms
  now come from the build report (`gear_nose_wheel` / `gear_main_wheel_left`
  part centres). Doing that exposed two real defects: the airplane is built
  nose-first (fuselage apex at `x = 0`, tail at `x = length`), so the old
  `x - wheelbase` sampled the rear axle in the wrong direction; and the
  solid-volume centre of mass lands `+0.441 m` **behind** the main gear, which
  is not a tricycle that can rest on its nose wheel. The scenario now taxis
  toward `-x` with the main axle trailing, and when the solid-volume CG cannot
  carry the nose gear it uses a stated balance fraction of the wheelbase while
  publishing `solid_volume_cg_can_carry_the_nose_gear: false` and the measured
  offset — so `gates_all_ok` is `false` for that build, honestly. The road
  profile is taken relative to each axle's own starting contact height (a 0.4 m
  terrain step at `t = 0` was a startup shock, not a bump), and the lateral gust
  columns are labelled as recorded, not applied by a longitudinal 2-DOF model.

## Reference Provenance Note
- Active `blackbird verify` attached-flow $C_l/C_d$ gates use `cases/naca0012_re1e6/xfoil_ref.json` and `cases/naca2412_re1e6/xfoil_ref.json` (`Re=1e6, Ncrit=9`).- AirfoilTools XFOIL 6.96 polars (`xf-n0012-il-1000000`, `xf-naca2412-il-1000000`) provide the `Top_Xtr` transition and $C_{l,\max}$ reference tables in `panel_2d.rs` and `blackbird report`.

## Measured today: Tier detection (Phase 1 Step 3, in `verify` -> `tier_all_green`)
- `blackbird tier` prints the one-line banner to stderr (`Tier: <tier> - <adapter> (<budget> MB budget, FP16 <yes|no>) - <note>`) and JSON to stdout.
- `tier_verification` checks: banner is one line, names the tier and adapter, is deterministic across two calls; demo whitelist admits `panel_2d`, `vlm`, `propwash`, `unsteady`, `rans`, `lbm_poiseuille_cpu` and excludes `gpu_lbm_bench` (benchmark-only).
