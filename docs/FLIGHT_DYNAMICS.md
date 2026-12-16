# Aircraft flight dynamics — design note and scope (Workstream C)

Status legend: `design-only` / `draft` / `built` / `compiled` / `run-proven`.
Nothing is "validated" until its gate below is measured by a test or
`blackbird verify` on the host.

## 1. What exists in this slice

`blackbird_core::flight` is a native 6-DoF aircraft flight-dynamics model
(C1 and part of C2 of `v2.md`), separate from the generic rigid-body
collision physics in `blackbird-rigid`. State:

| Item | State |
|---|---|
| 6-DoF state, quaternion attitude, body/NED frames, RK4 fixed step | **built + unit-gated** |
| Mass/inertia with explicit fuel-burn mass change; positive-definite check | **built + unit-gated** |
| Traced linear aero derivative table with explicit validity envelope | **built + unit-gated** |
| Control surfaces with position/rate limits and first-order lag, saturation reported | **built + unit-gated** |
| Thrust/fuel-burn seam (`PropulsionModel`) with one simple engine model | **built + unit-gated** |
| Straight-and-level trim (`[alpha, elevator, throttle]`, damped Newton, residual report) | **built + unit-gated** |
| Linearisation + longitudinal/lateral eigenvalues (short period, phugoid, Dutch roll, roll modes) | **design-only** (removed from this slice; not claimed) |
| Autopilot / control-block layer | **design-only** (C2: only after open-loop + trim are stable) |
| JSBSim XML subset / state exchange adapters | **design-only** (C3) |
| Gust transport into the flight model | **design-only** (only a constant NED wind vector is accepted) |
| Scene / CLI / GUI integration | not built; library seam only |

## 2. Conventions (C1)

- **Earth frame**: local tangent NED (x north, y east, z down),
  gravity `(0, 0, +g)`.
- **Body frame**: FRD (x forward through the nose, y right, z down).
- **Wind frame**: `x_w` along the air-relative velocity, `z_w` in the
  body x–z plane pointing "down" (lift along `-z_w`), `y_w` right-handed.
  For `beta = 0`: `x_w = (cos a, 0, sin a)`, lift direction `(-sin a, 0, cos a)`.
- **Attitude**: quaternion `q = (w, x, y, z)` rotating body-frame vectors
  into NED (`R(q)` is body-to-NED). Euler angles are the 3-2-1 sequence:
  `R = Rz(psi) Ry(theta) Rx(phi)` (yaw about down, pitch about body y,
  roll about body x). `from_euler`/`to_euler` round-trip and
  `to_rotation` is orthonormal with det +1 (tested).
- **Angles**: `alpha = atan2(w, u)` (nose-up positive),
  `beta = asin(v / V)` (sideslip to the right positive), from the
  air-relative body velocity.
- **Moments**: roll `l` about +x (right wing down +), pitch `m` about +y
  (nose up +), yaw `n` about +z (nose right +).
- **Units**: strict SI.

## 3. Model, limits and refusals

- **Atmosphere** comes from the existing `blackbird_core::atmosphere` ISA
  model at the state's geometric altitude (pressure altitude set equal to
  geometric in the model), with the `temperature_offset_k` (ΔISA) carried
  through. Density and speed of sound are read from it.
- **Aero** is a linear derivative table (`AeroDerivativeTable`) — lift
  slope, drag polar `cd0 + k CL^2`, pitch/roll/yaw moment derivatives,
  rate derivatives, control effectiveness — with a **validity envelope**
  (`alpha_band_deg`, `beta_band_deg`, `mach_max`). A state outside the
  envelope is refused by name (`OutOfEnvelope` with `field`, `value`,
  `bound`); the table is **never extrapolated**. Every coefficient is a
  caller input; no aircraft-specific constants are built in.
- **Mass/inertia**: `mass = dry_mass + fuel`; inertia scales linearly
  with mass from the stated reference tensor. A non-positive mass or a
  tensor failing Sylvester's criterion is refused (`BadMass`,
  `BadInertia`). Fuel cannot go negative inside a step: the step is
  refused (`OutOfFuel`) rather than silently clamping the tank.
- **Controls**: `ControlSurface` carries position, position limit, rate
  limit (0 = unlimited, stated) and lag time constant; a command beyond a
  limit is clamped **and** reported (`position_saturated`,
  `rate_saturated`). `ControlInputs` is a validated struct; non-finite
  values are refused.
- **Propulsion**: `PropulsionModel` trait with thrust and fuel flow; the
  shipped `SimpleEngine` is throttle × density-ratio thrust and
  TSFC × thrust + idle flow, all numbers caller-supplied. A cycle model
  (Workstream D) plugs into the same seam.
- **Integrator**: fixed-step RK4 only; non-positive or non-finite `dt`
  is refused (`BadTimeStep`). A simulation can be replayed bit-identically
  for the same state, command and step schedule (tested).
- **Wind**: the model accepts a constant NED wind vector (subtracted from
  ground velocity to form the air-relative velocity). No shear, no
  discrete gust, no Dryden field in this slice.

## 4. Trim (C2)

`FlightModel::trim_level(airspeed_m_s, altitude_m, fuel_kg)` solves for
`[alpha, elevator, throttle]` with residuals:

- body x force / weight,
- body z force / weight,
- pitch moment / `(q S c)`,

using damped Newton with a finite-difference Jacobian. Steps are clamped
to the elevator limit and throttle `[0, 1]`, so a configuration that
needs more control than it has reports `converged: false` with its
residual rather than a fabricated answer. A singular Jacobian stops the
iteration and reports the residual. Convergence means residual norm
`<= 1e-9`. Measured on the synthetic test model at `V = 120 m/s`,
`h = 2000 m`, `fuel = 1500 kg`: `alpha = 3.1239 deg`,
`elevator = -2.6033 deg`, `throttle = 0.0237`, 3 iterations, converged.

## 5. Validation gates in this slice

`cargo test -p blackbird-core --lib flight` — 9 tests, measured passing:

| Gate (C4) | Result |
|---|---|
| Quaternion round-trip / rotation orthonormality | passes to `1e-12` |
| Free rigid-body motion conserves angular momentum and rotational KE | passes to relative `1e-9` over 0.5 s (synthetic inertia, moments zeroed, wide envelope) |
| Gravity-only ballistic trajectory vs analytic parabola | passes to `1e-8` in position / `1e-9` in velocity over 2 s |
| Coordinated-turn steady relation (`psi_dot = g tan(phi) / V`) | body accelerations and rate accelerations zero to `1e-8` at the turn state; integrated 2 s: heading rate within `1e-4` rad/s, altitude within 0.05 m, speed within `1e-4` m/s (axisymmetric inertia, moments zeroed) |
| Static trim residuals and bounded controls | residual `< 1e-7`, converged in 3 iterations |
| Known stability derivative signs | `CL_alpha > 0`, `Cm_alpha < 0`, `Cm_q < 0`, `Cl_p < 0`, `Cn_r < 0`, `Cl_beta < 0`, `Cn_beta > 0`; finite-difference `CL_alpha` matches to `1e-6` at `h = 1e-4` and `1e-5` |
| Invalid inputs / envelope refusals | alpha, Mach, beta envelopes; bad inertia; bad `dt`; out-of-fuel; non-finite command/wind; bad trim airspeed — all refused by name |
| Control saturation, rate limit, lag | position/rate saturation reported; first-order lag settles within `1e-6` of the command |
| Fuel burn, replay determinism, RK4 order | replay bit-identical; burn within ±10 % of the trim-altitude fuel flow over 1 s; time-step refinement ratio `16.20` for `h = 0.02 → 0.01` (`h = 0.00025` reference) |

**Not met / not attempted (stated honestly):**

- Short-period, phugoid, Dutch-roll, roll-mode comparisons against a
  published linear model — **design-only**. Linearisation was drafted in
  this slice and removed before commit because its implementation was
  not sound; it needs a clean implementation and a sourced reference
  aircraft definition before it can be a gate.
- Long-run state boundedness and gust response — not gated.
- Mass/inertia change beyond linear mass scaling (e.g. payload at a
  station) — not modelled.
- JSBSim comparison — not started (no JSBSim on this host either).

## 6. Open items for the next slices

1. Clean linearisation (central differences over the 14-state RHS,
   projected to longitudinal `[u, w, q, theta]` and lateral
   `[v, p, r, phi, psi]`, with Euler-rate kinematics derived directly
   from the 3-2-1 relation rather than from the quaternion derivative),
   then a mode comparison against a cited reference.
2. A documented aircraft schema + a minimal JSBSim XML subset mapping
   (C3), retaining unsupported properties in diagnostics.
3. Gust model input (reuse `blackbird-core::wind` Dryden field through
   the same environment seam) once a flight-dynamics scene exists.
4. Scene/CLI integration only after the model and its gates are stable.
