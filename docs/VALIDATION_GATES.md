# Blackbird Validation Gates

> **Rule**: No solver ships without an external oracle or analytic solution it must reproduce. AI agents may never mark a case "validated" — only the automated harness (`blackbird verify`), comparing against stored reference numbers and tolerances, can pass a gate.

> **Status of this file**: Phase 0 gates and the 9 scene cases in
> `run_scene_verification` are measured by `blackbird verify` today.
> The Phase 1-3 gates below are targets, not measured gates yet.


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
- Propwash: BEMT slipstream vs actuator disk within 5%.
- Unsteady: peak Cl vs published 1.95 within 12%.
- RANS: separated cells present, drag in 0.01..=1.5, headline cl=cm=0.
- CPU LBM: Poiseuille profile within 3%.
- Contracts: `missing_airfoil` and `bad_reynolds` stop a run at
  preflight; a repeat run hashes the same.

## Phase 1-3 Gates (Roadmap, targets, not yet measured)
- **Phase 1 (VLM)**: Rectangular wing (`AR 4–8`) `CL` within `3%` of AVL/AeroSandbox; full-aircraft polar within `5% CL` / `10% CD` in attached flow; 20-point α-sweep in `< 10 s`.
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
- **Phase L1**: `cylinder_re100_live` (GPU LBM `384x256x1` Re=100 Strouhal `St = 0.20 +- 0.015`, online shedding + Q-criterion/LIC/particles/streaklines).
- **Phase L2**: `uvlm_settled_matches_vlm` (settled `CL` within 5% of steady VLM), `uvlm_aoa_step_continuous` (4->8 deg step response continuous and settles within 5%).
- **Phase L3**: `cantilever_live_newmark` (constant-`dt` single `faer` LU factorization, settled `delta = 1.60 mm` and `sigma_max = 24.0 MPa` within 1%, `<= 1.0 ms/step` release), `hertz_sphere_contact` (`sigma_zz = 2798.3 MPa` within 1%, `a = 10.0 mm`, `F = 586.08 kN`).
- **Phase L5**: `paris_crack_growth_live` (incremental `da/dN` vs closed-form integration <= 1%), `miner_fatigue_live` (two-block Palmgren-Miner `D = 1.000` within `1e-6`), `pod_rom_convex_hull` (in-hull L2 `<= 1e-4`, out-of-hull flagged `"ROM — unverified"`).

## Measured today: Tier detection (Phase 1 Step 3, in `verify` -> `tier_all_green`)
- `blackbird tier` prints the one-line banner to stderr (`Tier: <tier> - <adapter> (<budget> MB budget, FP16 <yes|no>) - <note>`) and JSON to stdout.
- `tier_verification` checks: banner is one line, names the tier and adapter, is deterministic across two calls; demo whitelist admits `panel_2d`, `vlm`, `propwash`, `unsteady`, `rans`, `lbm_poiseuille_cpu` and excludes `gpu_lbm_bench` (benchmark-only).
