# structures_cantilever — Beam2 cantilever vs independent beam theory

Checked-in structural scene (`scene.json`, `StructScene` schema) for
`blackbird struct validate|run`. Run from the repo root (the CLI resolves
`materials/` relative to the working directory):

```bash
blackbird struct validate cases/structures_cantilever/scene.json
blackbird struct run      cases/structures_cantilever/scene.json
```

## Setup

- Beam along +x, `L = 1.0 m`, 10 `Beam2` elements (11 nodes, 0.1 m each),
  node 0 fixed (all 6 DOFs), tip point load `P = 1000 N` in −z at node 10.
- Rectangular section, width (y) `b = 0.05 m`, height (z) `h = 0.10 m`.
  Non-square on purpose: the in-code `cantilever_beam` verify gate uses a
  0.1×0.1 section, which cannot catch an `iy_m4`/`iz_m4` (or `cy_m`/`cz_m`)
  swap; this case fails by 4× if the axes are crossed.
- Material `Steel 4340` (`materials/steel_4340.json`): `E = 200 GPa`.

Section properties (as written in `scene.json`):

```text
A   = b·h                 = 0.05·0.10              = 5.0000e-3 m²
I_y = b·h³/12             = 0.05·0.10³/12          = 4.1667e-6 m⁴   (bending in x–z plane)
I_z = h·b³/12             = 0.10·0.05³/12          = 1.0417e-6 m⁴
c_y = b/2 = 0.025 m,  c_z = h/2 = 0.05 m
J   = a·b'³·(1/3 − 0.21·(b'/a)·(1 − b'⁴/(12a⁴))), a=0.10, b'=0.05
                          = 2.8610e-6 m⁴   (rectangular torsion constant)
```

## Independent reference (Euler–Bernoulli, computed from the formulas)

```text
δ_tip = P·L³/(3·E·I_y)
      = 1000·1.0³ / (3 · 200e9 · 4.1667e-6)
      = 1000 / 2.5000e6
      = 4.0000e-4 m            (0.400 mm, in −z)

σ_max = P·L·c_z/I_y            (root, extreme fibre)
      = 1000·1.0·0.05 / 4.1667e-6
      = 50 / 4.1667e-6
      = 1.2000e7 Pa            (12.0 MPa; check: 6PL/(b·h²) = 6000/5.0e-4 = 1.2e7 ✓)

θ_tip = P·L²/(2·E·I_y) = 1000/(2·200e9·4.1667e-6) = 6.0000e-4 rad
reaction sum = +1000 N in z (equilibrium with the applied load)
```

Acceptance band: **1%** on tip deflection and peak stress. Why that band:
`Beam2` is an Euler–Bernoulli element whose cubic shape functions are the
exact solution for a prismatic beam under a tip point load, and it carries
no shear deformation — so the solver should land on the beam-theory values
to linear-solve rounding, not merely near them. (A Timoshenko model would
add δ_shear = P·L/(k·G·A) ≈ 3.1e-6 m with k = 5/6, +0.77%; that physics
is deliberately not in this element, and the band is stated against the
model the element implements.) Measured on the Linux VM (release,
2026-12-12): tip −3.999999999996e-4 m, σ_max 1.199999999999e7 Pa —
relative error ≈ 1e-12, inside the band by nine orders of magnitude.

The pinning test is
`checked_in_cantilever_case_matches_independent_beam_theory` in
`crates/blackbird-structures/src/recover.rs`; it loads this file, so the
case and the reference cannot drift apart silently.

Note on provenance: an earlier research note quoted a cantilever pair
δ = 0.160 mm / σ = 240 MPa that does not satisfy these formulas for its
stated setup (they give 1.6 mm / 24 MPa). No number in this case is copied
from that note; every reference above is derived in place.
