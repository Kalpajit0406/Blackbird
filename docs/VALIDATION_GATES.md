# Blackbird Validation Gates

> **Rule**: No solver ships without an external oracle or analytic solution it must reproduce. AI agents may never mark a case "validated" — only the automated harness (`blackbird verify`), comparing against stored reference numbers and tolerances, can pass a gate.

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

## Phase 1–3 Gates (Roadmap)
- **Phase 1 (VLM)**: Rectangular wing (`AR 4–8`) `CL` within `3%` of AVL/AeroSandbox; full-aircraft polar within `5% CL` / `10% CD` in attached flow; 20-point α-sweep in `< 10 s`.
- **Phase 2 (GPU LBM)**: Cylinder drag within `5%` at `Re = 25,000`; NACA 0012 3D wing `CL` within `5%` / `CD` within `10%` of wind-tunnel data; `30M`-cell case `10,000` steps in `< 10 min`; grid convergence `< 3% CL`.
- **Phase 3 (RANS)**: NACA 0012 `CD` within `5` drag counts of Ladson TM-4074 (`Re = 6e6`); CRM coarse-grid within `20` counts of DPW-IV mean.
