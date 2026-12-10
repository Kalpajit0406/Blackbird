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
- RANS: separated cells present, drag in 0.01..=1.5, headline cl=cm=0.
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

## Measured today: Structures (`blackbird-structures`, 28 gates in `verify`)
- **Phase 0**: 10-bar planar truss (`disp_rel_err <= 1%`, `reaction_rel_err <= 1e-6`).
- **Phase 1**: Cantilever beam (`1%`), simply supported beam (`1%`), plate with circular hole `Kt = 3.0` (`3%`), Lamé thick-walled cylinder (`2%`), Hex8/Tet4 solid patch test (`1e-10`).
- **Phase 2**: Cantilever modal modes 1–3 (`2%`/`3%`), free bar thermal expansion (`0.1%`), constrained bar thermal stress (`1%`), steady 1D conduction (`1%`).
- **Phase 3**: Euler column buckling (`2%`), DKT Tri3 plate buckling (`5%`), Steel 4340 S-N fatigue scatter band, centre-cracked plate `K_I` (`5%`).
- **Phase 4**: Large-deflection cantilever (`3%` vs Mattiasson 1981), elastic-perfectly-plastic bar, Neo-Hookean tension (`3%`), `[0/90]s` CLT ply stresses (`2%`) & first-ply failure (`5%`).
- **Phase 5**: SDOF harmonic resonance (`2%`) & transmissibility (`3%`), cantilever base excitation (`3%`), Miles random PSD (`5%`), Newmark-β free damped decay (`3%`).
- **Phase 6**: Elastic sphere Hertz drop test (`5%`), Taylor impact rod (`5%`), DEM wall contact + Archard wear, one-way DPM Stokes trajectory (`2%`).
- **Phase 7**: SIMP MBB topology optimization (`>= 30%` compliance reduction, `vol_frac = 0.50 +- 0.01`), cantilever sizing + Legacy VTK export.

## Measured today: Live Real-Time (`blackbird-live`, 10 gates in `verify` -> `live_all_green`)
- **Phase L0**: `poiseuille_live_steps` (L2 <= 3% at steps 1000/1500, mass conservation), `live_monitor_determinism` (`0.0` diff across 60 steps + mid-run BC).
- **Phase L1**: `cylinder_re100_live` (GPU LBM `384x256x1` Re=100 Strouhal: code gate `0.155–0.175`, literature band `0.164–0.167`, Dell measured `0.1712`; online shedding + Q-criterion/LIC/particles/streaklines).
- **Phase L2**: `uvlm_settled_matches_vlm` (settled `CL` within 5% of steady VLM), `uvlm_aoa_step_continuous` (4->8 deg step response continuous and settles within 5%).
- **Phase L3**: `cantilever_live_newmark` (constant-`dt` single `faer` LU factorization, settled `delta = 1.60 mm` and `sigma_max = 24.0 MPa` within 1%, `<= 1.0 ms/step` release), `hertz_sphere_contact` (`sigma_zz = 2798.3 MPa` within 1%, `a = 10.0 mm`, `F = 586.08 kN`).
- **Phase L5**: `paris_crack_growth_live` (incremental `da/dN` vs closed-form integration <= 1%), `miner_fatigue_live` (two-block Palmgren-Miner `D = 1.000` within `1e-6`), `pod_rom_convex_hull` (in-hull L2 `<= 1e-4`, out-of-hull flagged `"ROM — unverified"`).

## Reference Provenance Note
- Active `blackbird verify` attached-flow $C_l/C_d$ gates use `cases/naca0012_re1e6/xfoil_ref.json` and `cases/naca2412_re1e6/xfoil_ref.json` (`Re=1e6, Ncrit=9`).
- AirfoilTools XFOIL 6.96 polars (`xf-n0012-il-1000000`, `xf-naca2412-il-1000000`) provide the `Top_Xtr` transition and $C_{l,\max}$ reference tables in `panel_2d.rs` and `blackbird report`.

## Measured today: Tier detection (Phase 1 Step 3, in `verify` -> `tier_all_green`)
- `blackbird tier` prints the one-line banner to stderr (`Tier: <tier> - <adapter> (<budget> MB budget, FP16 <yes|no>) - <note>`) and JSON to stdout.
- `tier_verification` checks: banner is one line, names the tier and adapter, is deterministic across two calls; demo whitelist admits `panel_2d`, `vlm`, `propwash`, `unsteady`, `rans`, `lbm_poiseuille_cpu` and excludes `gpu_lbm_bench` (benchmark-only).
