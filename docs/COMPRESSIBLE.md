# Compressible-flow solver — numerical design note (Workstream A)

Status legend: `design-only` / `draft` / `built` / `compiled` / `run-proven`.
Nothing here is "validated" until its gate in `docs/VALIDATION_GATES.md`
passes on the measured host through a test or `blackbird verify`.

## 1. Scope of this slice

| Item | State |
|---|---|
| 1D / quasi-1D calorically perfect-gas Euler, finite volume | **built + unit-gated** (`blackbird-solvers::compressible`) |
| 2D inviscid external flow + force integration (A2 step 4) | design-only |
| Laminar viscous terms, heat flux, flat-plate skin-friction/heat-transfer gate (A2 step 5) | design-only |
| Turbulence closure (SA / SST), only after laminar compressible gates (A2 step 6) | design-only |
| Steady pseudo-time / implicit acceleration (A2 step 7) | design-only |
| GPU kernels (A2 step 8) | design-only |
| Chemistry, real-gas thermo, equilibrium air | **out of scope until separately designed** |

The solver is a **separate capability** from the incompressible
`panel_2d` / VLM / RANS solvers. It does not attach a "high Mach" label
to an incompressible answer. It is CPU-only, transient, explicit, and
1D/q-1D. The scene schema (`CaseScene.solver`) has **no** compressible
variant yet; per `v2.md` A1, the scene/config schema is added only after
a schema-compatibility review. The module is a library seam today.

## 2. Governing equations and variables

Calorically perfect gas, ratio of specific heats `gamma = 1.4`, gas
constant `R = 287.05 J/(kg K)`. One-dimensional conservation law with an
optional quasi-1D area source:

```
d/dt (A U) + d/dx (A F(U)) = S(U),      S = [0, p dA/dx, 0]^T
U = [rho, rho*u, E]^T
F(U) = [rho*u, rho*u^2 + p, (E + p)*u]^T
E = rho*(e + u^2/2),   e = p / ((gamma - 1) * rho)
p = (gamma - 1) * (E - rho*u^2/2)
```

- **Conserved variables** are density `rho`, momentum `rho*u`, and total
  energy per volume `E`. The conservative update is what makes mass,
  momentum and energy conservation exact (up to boundary and source
  fluxes).
- **Total energy / enthalpy convention**: `E` is total energy per unit
  volume, so the flux's energy row uses total enthalpy
  `H = (E + p)/rho`. No separate enthalpy variable is stored; it is
  reconstructed from the conserved state.
- **Quasi-1D source**: for the area variation the standard `p dA/dx`
  momentum source is used (Toro 2009, ch. 16). A constant area
  (`A = 1` everywhere) reproduces the plain 1D Euler equations exactly.
- **Nondimensionalization**: none in this slice — every state is SI
  (m, s, kg, Pa, K, m/s), matching the rest of the workspace.

## 3. Discretisation

Finite volume on a uniform 1D grid; cell averages of `U`.

| Choice | What is used | Primary reference |
|---|---|---|
| Numerical flux | HLLC (three-wave approximate Riemann solver) | Toro (1994) *SIAM J. Sci. Comput.* 15(2):462–480; Toro (2009) ch. 10 |
| Reconstruction | MUSCL piecewise-linear, minmod limiter; falls back to first order where the limiter switches | Toro (2009) ch. 13 |
| Time integration | SSP-RK2 (Heun), two-stage | Shu & Osher (1988) *J. Comput. Phys.* 77:439–471 |
| Boundary flux | ghost state / characteristic invariant per boundary type (§4) | Toro (2009) ch. 16 |

Details that exist in code:

- `IdealGas { gamma, r_gas }` refuses a gamma outside `(1, 2]` and a
  non-positive `R` by name (`BadGas`), and a state that is not positive
  density/pressure by name (`NonPositiveState`), never by a floor.
- The HLLC wave speeds follow Toro's pressure-based estimates; wave-speed
  denominator zero (vacuum) is `VacuumWaveSpeeds`.
- The minmod limiter is applied to conserved variables at cell faces.
- **Positivity protection**: each attempted step is checked before it
  is accepted. If any cell's density or pressure would be non-positive,
  the step is **retried with `dt/2` and first-order reconstruction**, up
  to `MAX_POSITIVITY_RETRIES = 12`; past that the step is refused by
  name (`PositivityRefused`). Density/pressure are never clamped or
  floored. This is named method, not an arbitrary floor.
- The CFL condition uses the cell wave speed `|u| + a`; `stable_dt`
  reports the admissible step for `DEFAULT_CFL = 0.4`.
- Step and time budgets (`BadStepBudget`, `BadTimeBudget`,
  `StepBudgetExceeded`) are explicit so a run cannot spin unbounded.

### Exact oracles (tests only)

`exact_riemann_star` / `exact_riemann_sample` implement the exact
Riemann solution for a calorically perfect gas (Toro 2009 ch. 4):

- star pressure from the standard pressure function with Newton
  iteration on both rarefaction and shock branches;
- star regions via the Rankine–Hugoniot shock relations and the
  isentropic rarefaction relations;
- sample at a given `x/t` with exact wave speeds;
- non-convergence is refused (`RiemannNoConvergence`), not returned as
  the last iterate.

These are oracles for the tests, **not** a solver for production.

## 4. Boundary conditions

One-dimensional boundary conditions in `Boundary1d`:

| Variant | Meaning | Note |
|---|---|---|
| `Transmissive` | zero-gradient / supersonic extrapolation | for supersonic outflow in this slice |
| `ReflectiveWall` | ghost velocity mirrored; mass flux zero | solid slip wall |
| `FixedState(Primitive)` | held ghost state | reservoir / prescribed inflow |
| `SubsonicOutlet { pressure_pa }` | static pressure held, density adjusted isentropically, velocity extrapolated | **reflects** acoustics; a fixed-pressure outlet is not a non-reflecting condition |
| `CharacteristicOutlet { back_pressure_pa }` | the incoming Riemann invariant comes from a reservoir at rest with the back pressure and the interior entropy; the outgoing invariant comes from the interior | non-reflecting subsonic outflow; supersonic outflow extrapolates |
| `Periodic` | both boundaries periodic; the wrap-face flux is shared | mass and energy conserved exactly |

Not yet built: a characteristic **subsonic inlet** (fixed pressure
ratio / mass flow driven), far-field, symmetry (a 2D concept), and
multi-block coupling. A fixed-pressure outlet and a characteristic
outlet are deliberately separate variants: an earlier attempt to make
`SubsonicOutlet` characteristic reflected like a wall in the acoustic
limit and was measured (`wall 0.807` vs `outlet 0.797` on the pulse
test), so the characteristic condition was split out and now measures
`outlet 0.000` against the same wall pulse.

## 5. Planned viscous + heat-flux formulation (design-only)

Not implemented; recorded so the next slice has a stated target and no
guesswork:

- Compressible Navier–Stokes with the Newtonian stress tensor
  `tau_ij = mu (du_i/dx_j + du_j/dx_i) - (2/3) mu (du_k/dx_k) delta_ij`.
- Heat flux `q_ij = -k dT/dx_i`, viscosity and conductivity from the
  existing ISA/atmosphere `sutherland_viscosity` (core) with a named
  Prandtl number (air `Pr ≈ 0.72`), or a stated Sutherland law; no
  invented constant.
- Flat-plate laminar gate: compressible boundary layer, skin friction
  and wall heat transfer against a documented reference (a cited
  similarity/Blasius–Crocco or reference table stored with provenance)
  within a declared tolerance. Regime: calorically perfect gas,
  laminar, no chemistry.
- Turbulence closure only after the laminar compressible gates pass,
  reusing the existing SA/SST closures only through an explicit reviewed
  interface.

## 6. Regime and limitations (stated)

- Calorically perfect gas only; `gamma` in `(1, 2]`; no chemistry,
  no real-gas/equilibrium-air effects, no ionisation.
- 1D / quasi-1D only in this slice. 2D inviscid external flow, forces,
  and viscous terms are not built.
- Uniform 1D grid only. No mesh adaptation, no unstructured grid, no
  implicit solve.
- Explicit time integration only. No steady pseudo-time, no local
  time-stepping.
- Supersonic/subsonic transitions are handled by the HLLC flux and the
  boundary types; **sonic** conditions are not a separate state.
- At a shock, MUSCL/minmod smears the jump over a few cells; the test
  records the captured post-shock values against Rankine–Hugoniot,
  not a claim of exact discontinuity resolution.
- No `scene`/`preflight`/receipt integration yet: the module is exposed
  through the library (`blackbird_solvers::compressible`) only. Adding a
  `SolverChoice` variant and preflight blockers is a later, reviewed
  slice.

## 7. Measured gates in this slice (`cargo test -p blackbird-solvers --lib compressible`)

Status: **built, unit-gated (measured)**. All seven inline tests pass:

| Gate | Measured |
|---|---|
| Exact Sod star matches Toro's published table | `p* = 0.30313`, `u* = 0.92745`, `rho*_L = 0.42632`, `rho*_R = 0.26557` (test asserts each within `1e-4`; `gamma = 1.4`, `pL=1, rhoL=1, pR=0.1, rhoR=0.125`) |
| Sod vs exact solution under refinement | density L1 error `7.72698e-3` at `n = 100` → `4.21685e-3` at `n = 200`, ratio `1.83` (gate: fine error `< 0.02`, ratio `> 1.4`); shock location within `2.5/200` of the exact jump; mass and total energy conserved to relative `1e-12`; zero positivity retries |
| Normal shock (Rankine–Hugoniot) | post-shock density exact `2.88032` vs numeric `2.87249`; pressure exact `5.21911` vs numeric `5.19985` (shock captured, `M = 3`) |
| Quasi-1D isentropic nozzle vs area–Mach | exit Mach exact `0.5739`; mass-flux spread `5.867e-5`; pressure relative L2 error `1.615e-4`; `23786` steps |
| Uniform periodic flow | uniform state preserved; mass and energy conserved |
| Characteristic outlet vs wall reflection | probe reflection ratio wall `0.807`, characteristic outlet `0.000` |
| Invalid inputs | every bad-input variant refused by name |

What is **not** gated yet: 2D, viscous, heat transfer, transonic
airfoil comparison, 3-mesh grid-convergence study, turbulence, implicit
acceleration, GPU. Those remain open workstream-A gates in `v2.md` §4
and are labelled design-only above.

## 8. References

- E. F. Toro, "Riemann Solvers and Numerical Methods for Fluid
  Dynamics", 3rd ed., Springer, 2009 — ch. 4 (exact Riemann solution),
  ch. 10 (HLLC), ch. 13 (MUSCL/limiters), ch. 16 (quasi-1D source and
  boundary conditions).
- E. F. Toro, "Restoration of the contact surface in the HLL-Riemann
  solver", *Shock Waves* 4:25–34, 1994; and "A fast Riemann solver
  with the HLLC Riemann solver", *SIAM J. Sci. Comput.*
  15(2):462–480, 1994.
- C.-W. Shu and S. Osher, "Efficient implementation of essentially
  non-oscillatory shock-capturing schemes", *J. Comput. Phys.*
  77:439–471, 1988.
- OpenFOAM documentation (`rhoCentralFoam` / `sonicFoam` families) is a
  capability-organisation reference only; no OpenFOAM code is imported,
  linked or copied (oracle boundary, `AGENTS.md` §4).
