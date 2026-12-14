# blackbird-rigid — design doc (R0–R9 + cycle 7)

**Status:** implicit geometry `built` (R1), narrowphase `built`
(R2: GJK + EPA on the core+margin contract, analytic plane pairs),
static BVH broadphase `built` (R4: brute force kept as the gated
reference, identical pair lists), and persistent-manifold evolution
`built` (R3+R5: gravity/damping, warm-started accumulated normal and
friction impulses with a Coulomb cone, restitution with threshold,
split-impulse positional correction, fixed-dt substepping with
lost-time warning), and XPBD joints `built` (R6 + cycle 7:
ball / hinge / fixed / distance / rope / prismatic / six_dof,
per-axis limits and compliant drives, Coulomb joint friction,
plasticity/permanent rest-state shift, compliance, force/torque
break thresholds), and constraint islands with full-island sleep
`built` (R7, opt-in, default off), and CCD + terrain/mesh
colliders `built` (R8 + cycle 7: dynamic-vs-dynamic and angular
sweeps with remainder re-sweep; contact-point friction/torque
solve against static colliders), and serialization + live tier
`built` (R9, cycle 8: versioned full-state snapshot/restore,
`LiveStepper` with snapshot ring for step-back, labelled live
summary, UI rigid display), all unit-tested against analytic
values on Linux. No Dell result is claimed; the `rigid` verify
group carries fifteen gates measured on Linux (free-fall,
resting, sliding friction, stack-of-five, pendulum period,
hanging chain, CCD thin wall static + dynamic, terrain/mesh
resting, prismatic slide, terrain friction slide,
snapshot/restore bit-identity, terrain-stack rest, box CCD
mesh wall). R10 (determinism + step-back)
is the ring half built with R9; network resim stays out of
scope forever. A valid rigid scene solves through `run_scene` and
returns the labelled rigid state summary with zero headline aero
coefficients — none are produced, and none are fabricated.

## Scope

A rigid-body dynamics solver *inside* an aero simulator, for
aircraft/ground-handling/store-separation use: bodies fall, rest, slide,
and separate under gravity, contact, and joints. It is not a
general-purpose physics engine, and it is not a game engine: no cloth,
destruction, vehicles, characters, network rollback, or render
interpolation (take-plan §3.7/§5 — all out of scope).

## The step order the solver follows (R3+R5, built)

One sub-step, single-threaded, per the take-plan §2.2 minimal evolution
(`FPBDMinEvolution` step order) plus Müller et al. XPBD:

```text
PrepareTick
  → Rewind (restore previous positions if stepping back; R10)
  → Integrate (gravity + damping into velocities, positions advanced)
  → ApplyKinematicTargets
  → DetectCollisions (broadphase → narrowphase → manifold)
  → Constraint phases, in order:
      Phase 1 pre-apply → Phase 2 position iterations
      → Phase 3 velocity / projection iterations
  → ScatterOutput
  → UnprepareTick
```

`Advance` loops this `steps` times at the fixed `dt_s`. Iteration counts
are `IterationSettings` (position / velocity / projection); `-1` means
"use the config setting", resolved before the merge, and the merge is
component-wise max (take-plan §3.1). If sub-steps run out or `dt` falls
below the minimum, simulated time is lost and the solver warns about it —
never silently (take-plan §3.1, solver-frame take).

## Data conventions

- Bodies are particles: position/rotation in actor space, velocities in
  centre-of-mass space (`P = PCoM − Q · CenterOfMass` for the actor
  origin; take-plan §3.4 particle utilities). `RigidBody::velocity_at`
  is `V + W × RelPos`.
- Bodies are stored in id order (scene order from 0) and iterated in
  that order; contact pairs prefer the lower id, dynamic first
  (take-plan §3.2 pair-ordering rule). Determinism is a requirement, not
  an optimisation: same scene + seed gives the same hash, as everywhere
  else in Blackbird.
- A static body has `inv_mass == 0.0` and is never integrated; a dynamic
  body has a positive finite mass. There is no zero-mass dynamic body and
  no floored mass.
- Shapes are core + margin (take-plan §3.4): the physical shape is the
  core swept by a ball of radius `margin_m()`. Sphere core is the centre
  point and capsule core is the Y segment, with the radius as the margin
  in both. Box core is the half extents shrunk by the margin, so faces
  stay at the half extents and edges/corners round with the margin
  radius; the requested margin is clamped to the smallest half extent
  (half the smallest full extent) so the core never inverts, and the
  default/scene-spec margin is 0 (sharp box). Plane margin is 0 — an
  infinite half-space needs no robustness margin and `offset_m` already
  states the surface exactly.
- The R1 implicit-geometry contract lives on `RigidShape`
  (`geometry.rs`): `phi_with_normal` (signed distance, positive outside,
  negative inside, unit outward normal, documented deterministic
  fallbacks at the sphere centre / capsule axis / box centre),
  `support` / `support_core` (zero direction returns the centre of
  mass; non-finite direction and unbounded plane support return
  `None`), `bounding_box` / `core_bounding_box` /
  `bounding_box_transformed` (`None` for the plane), `center_of_mass`
  (origin for the symmetric shapes; the plane's reference point, the
  surface point closest to the origin), `volume_m3`, and
  `inertia_diagonal_kg_m2(mass)` — mass input, not density (density
  callers convert via `volume_m3`); uniform-density solids, sphere
  solid 2/5 MR² or thin shell 2/3 MR², box mass/12·(HH+DD) over full
  extents (margin rounding does not change the mass model), capsule
  cylinder + hemispherical caps. The plane has no finite inertia
  (`None`).
- `RigidBody::new` wires shape + mass into `inertia_diag_kg_m2` and
  `center_of_mass_m` at construction, so a scene built from params
  carries computed inertia. A plane body keeps a zero diagonal meaning
  "undefined" and is expected static; R3 must refuse or specially
  handle a dynamic plane rather than invert a zero. Scene specs carry
  dimensions only: spec spheres are solid, spec boxes sharp, until a
  spec field says otherwise.

## What is explicitly NOT yet built

- **R1 — implicit geometry: DONE** (see Data conventions above).
  Analytic unit tests: sphere phi/inertia solid+shell, box phi
  face/edge/corner + inertia + margin clamp, capsule phi by segment
  projection + inertia vs slice integration, plane signed distance,
  bounding boxes core+margin+transformed, support/phi consistency,
  degenerate dimensions refused by name.
- **R2 — GJK + EPA: DONE** (`narrowphase.rs`). One stateless query,
  `narrowphase_query(a, b) -> NarrowphaseResult`: signed distance
  (positive gap, negative penetration), unit normal from A toward B,
  witness points, core signed distance before margin subtraction,
  iteration counts, convergence flag. GJK (32-iteration cap, Johnson
  subalgorithm by subset enumeration) runs on the cores via
  `support_core`; EPA (128-expansion cap, 512-face cap
  `EPA_MAX_FACES`, largest-origin-tetrahedron
  seeding from the GJK simplex plus 26 deterministic support
  directions; faces wound outward from the seed centroid, not
  the origin — cycle 10: at a nanometre-penetration yawed
  interface the origin sits on the difference boundary, origin
  winding fragmented the polytope to 323,142 faces by expansion
  28 and hung the 16-box alternating-yaw tower at step 505;
  centroid winding answers that query in 4 expansions, and the
  face cap answers any residual fragmentation with the
  separating-axis bound, `converged == false`) runs only when
  the cores overlap, which in practice
  means a box core is involved — sphere/capsule penetration comes out
  of the margin subtraction. Touching and lower-dimensional cores
  (concentric spheres, crossing capsule axes) fall back to core depth
  0 with a deterministic normal (centre direction, +Y when
  concentric), never NaN. Plane pairs take the analytic
  `phi_with_normal` path (deepest core point vs plane signed
  distance); plane–plane is answered only for opposite normals (a
  slab) and refused by name otherwise, since that overlap is
  unbounded. **Deferred from the take-plan R2 row:** raycast/sweep
  queries and warm-start simplex reuse are not built — the query is
  stateless and deterministic; raycast belongs with CCD (R8) and a
  warm start with the persistent manifold (R5). Analytic tests:
  sphere–sphere / sphere–box / box–box (axis-aligned, rotated,
  concentric) / capsule–capsule / capsule–ground / sphere–plane vs
  analytic phi, separated/contact/deep-contact, margin core-vs-
  physical bookkeeping, plane–plane slab + refusal, invalid inputs
  refused by name, distance vs brute-force surface sampling.
- **R3 — minimal XPBD evolution: DONE** (`evolution.rs`). The loop
  above, single-threaded: prepare (refuses uninitialized bodies and
  dynamic planes by name — a plane's inertia is undefined, so it is
  never integrated; static/kinematic planes are fine) → integrate
  (gravity + exponential damping; kinematic bodies advance on their
  stated velocity; static/sleeping never move and act with infinite
  mass, sleeping does not wake until R7) → detect (brute-force pairs,
  R2 narrowphase, contact points from the witness pair plus
  support-feature samples with 1 cm manifold slop, so a resting box
  gets its four face corners; when support sampling yields only the
  single witness for a near-parallel box-box face contact — the
  yawed-box case, whose true patch is the octagonal face
  intersection — Sutherland–Hodgman reference/incident face
  clipping supplies the patch vertices, refresh cycle 8) →
  position solve (normal push-out per contact point,
  static-friction stick inside the μ_s cone charged against the
  positional normal impulse, drift target beta-relaxed like the
  normal correction — charging the cone against the velocity
  impact impulse admitted checkerboard stick impulses that
  collapsed pitched edge impacts non-monotonically in mass
  ratio, cycle 8) →
  velocity update (`v = (x − x_prev)/dt`, ω from the rotation delta)
  → velocity/projection solve (restitution only above the speed
  threshold, dynamic friction clamped to μ_d × normal impulse).
  `IterationSettings` maps position/velocity/projection counts to
  those phases; `advance` accumulates frame time, caps substeps, and
  reports lost time in a warning instead of dropping it. Material
  parameters the scene spec does not state yet (restitution, friction,
  damping) live in `RigidSolverSettings` with documented defaults.
  Gates measured on Linux: free-fall vs discrete/continuous analytic,
  resting box+sphere 600 steps (sub-mm deviation, no jitter growth),
  sphere-drop restitution (rebound speed and apex vs analytic),
  restitution-threshold settling, sliding-box friction stopping
  distance, two-box stack rest, determinism (bit-identical rerun),
  lost-time warning. Wired into `run_scene`: results carry the
  labelled `rigid` summary, headline coefficients zero. The
  `blackbird verify` rigid group runs the free-fall and resting gates.
- **R4 — broadphase: DONE** (`broadphase.rs`). Static BVH (median
  centroid split, depth cap 12, leaf size 4) over inflated world
  AABBs; candidate rule shared with the brute-force reference (pair
  in scene-index order, at least one dynamic, touching counts,
  planes pair with everything the dynamic rule admits), results
  sorted so the BVH pair list is identical to brute force and
  swapping mode does not change the solve (bit-identical gate).
  Gated on randomized 100-body scenes and 1,000 moving steps.
  Measured on the shared Linux VM (release): BVH slower at 100
  bodies (build overhead), ~18x faster at 1,000. **Deferred:** the
  dynamic AABB tree (third take-plan step) — the BVH is rebuilt per
  substep, which is the right trade at current scene sizes.
- **R5 — persistent manifold + friction: DONE** (`manifold.rs`,
  `evolution.rs`). One-shot feature points merged into a persistent
  cache by anchor proximity (warm-start inherit scaled by dt ratio;
  scene fingerprint clears the cache on scene change), manifold
  reduction to eight points (the yawed octagonal patch; four
  before cycle 8), accumulated normal/friction impulses
  solved as per-manifold blocks (exact point-to-point mass matrix,
  small diagonal regularisation), Coulomb cone (mu_s sticking /
  mu_d sliding; sliding friction direction is the manifold-mean
  slip direction — per-point slip-cancelling directions skew
  through the anisotropic corner mass matrix and waste cone
  budget, measured), restitution above a speed threshold,
  split-impulse positional correction (Baumgarte beta 0.2, push-out
  clamp 0.2 m) that never feeds velocity. Sliding-box stopping
  distance 0.506 m vs analytic 0.510 m (-0.8%, band +-5% stated
  before the fix; R3 measured 0.585 m, +15%). Gates: incline
  stick/slide across mu_s, stack of five stable 600 steps,
  solver-reuse cache isolation, all R3 gates kept green.
  **Cycle 8 single-island coupled solve:** past the 64-point dense
  cap, an island solves its gravity-aligned
  normal subset (support subset, |cos|>0.89 since cycle 9, selected
  down to 256 points since cycle 10) as one LCP
  with a matrix-free operator (`J M^-1 J^T`, O(points+bodies)
  memory) and Jacobi-PCG active-set iteration under named
  work/iteration caps; lateral manifolds and tangential systems
  past 16 points keep the per-manifold/per-point solve. Measured:
  towers of 17/24/32/48 boxes rest 600 steps at ratios 10:1 to
  10^7:1 (the 17-box tower collapsed under the old fallback), a
  27-box pile rests iteratively, a 64-box pile rests under the
  labelled fallback past the cap; iterative residual is reported
  and labelled past 1e-6. **Cycle 10 pile support:** island size
  no longer gates the iterative solve; a support subset past 256
  points is decimated to four spread points per manifold
  (farthest-point sampling) and then load-selected, labelled with
  selected/total counts, instead of flipping the island to the
  per-manifold fallback; active-set seeding (q <= 0 active first
  outer) plus warm-started equality solves across outer iterations
  remove the quadratic-in-height work that exhausted the 500k
  point-iteration cap on a 64-box tower. Measured (300 steps):
  alternating-yaw towers rest at 33/48 boxes past the bound
  (collapsed before), a layered heavy-over-light 4x4x4 pile at
  100:1 degrades to ~0.05 m displacement instead of collapsing,
  wide layered flat piles and a 96-box tower still collapse. Extreme-ratio sphere stacks and aligned
  impacts rest to 10^7:1; sliding heavy-on-light squirts the light
  body backward metres at 10^4:1 with 0.017-0.042 m transient
  penetration at 10:1..10^4:1 (cycle 10: dense coupled friction
  solved as a cone QP by projected Gauss-Seidel instead of the
  minimum-norm equality compromise, plus speculative contact
  for pairs closing within a substep, target past the manifold
  slop only; energy decreases, both bodies rest) and is
  labelled in the mass-ratio warning; the 50:1 guard is
  unchanged.
- **R6 — joints: DONE** (`joint.rs`). The take-plan §3.3 container
  is a general 6-DOF joint; what is built is the subset Blackbird
  needs as five named kinds, each a mask over the six relative
  DOF: ball (3 linear locked), hinge (linear + 2 angular, angle
  limits, compliant drive), fixed (all 6, weld), distance
  (separation equality or range), rope (separation maximum).
  Solve math is Müller et al. XPBD joint constraints (2020) from
  the literature — the take-plan's flagged follow-up read of the
  UE joint solver was not needed and not done; clean-room held.
  Projection runs inside the position iterations after the
  contact sweeps, with per-substep accumulated λ, compliance
  α̃ = α/dt² (a stated stiffness means the same spring at any
  dt), and the XPBD velocity update Δv = Δx/dt for the joint
  correction. Break thresholds compare |λ|/dt² against a stated
  force/torque; a broken joint stops constraining from the next
  substep and is reported by name. Hinge angle and fixed relative
  orientation are captured from the construction pose (the
  scene's initial pose). Validation refuses missing/self/static-
  static/plane-anchored joints, non-finite anchors, inverted or
  out-of-range limits, a drive without positive compliance, and
  any field the kind does not use — in preflight and in the crate,
  so validate and run agree. **Cycle 7 built the R6 design-only
  remainder:** prismatic (slide axis, end-stop limits, compliant
  slide drive) and general six_dof (per-axis linear/angular
  limits and drives in the body-A frame, null axis = locked),
  Coulomb joint friction (velocity-level impulse capped at
  force/torque × dt, stick when the cap suffices), and plasticity
  (past a yield force/torque the rest state shifts permanently by
  excess × compliance; sustained load past yield creeps, stated).
  Joint-frame Jacobian terms from frame rotation within one
  projection are neglected; Gauss–Seidel position iterations
  converge the coupled case. **Still design-only:** break
  *callbacks* (break state is reported, no callback fires).
  Gates measured on Linux: pendulum period vs 2π√(L/g) (band
  ±2% stated before measuring), large-angle period lengthening
  (qualitative), five-link hanging chain 600 steps, welded stack
  of three, break at/below/above threshold, compliance stretch
  α·m·g at two dt values, hinge drive target, hinge limits,
  distance/rope separation, bit-identical determinism.
- **R7 — islands + sleep: DONE** (`island.rs`, evolution sleep
  pass). Constraint graph (bodies = nodes, contact manifolds +
  unbroken joints = edges, static/kinematic bodies are
  boundaries) with deterministic union-find islands.
  Full-island sleep is opt-in (`sleep_enabled`, default off, so
  pre-R7 scenes are bit-identical): a supported island (contact/
  joint to static/kinematic/sleeping, or zero gravity) whose
  bodies all stay under the stated speed thresholds for the
  stated delay sleeps whole, velocities zeroed; a driven hinge
  keeps its island awake. Wake is whole-island on an awake
  contact neighbour closing on the contact point past the
  1 mm/s jitter floor `SLEEP_WAKE_CONTACT_SPEED_M_S` (cycle 8:
  a slow push wakes it; exact rest, sub-floor closing,
  separating and purely tangential motion do not jitter-wake,
  and a separated approach wakes only on contact), on awake
  jointed motion past the same floor
  `SLEEP_WAKE_JOINTED_SPEED_M_S` (cycle 7 slow drag; slack rope
  does not wake), kinematic motion, or loss of support (sleeping
  contact support is re-checked by narrowphase proximity, since
  a sleeping body on a static plane generates no broadphase
  pair). Gates: resting box sleeps, bit-frozen with zero contact
  points/candidate pairs per step (~43x cheaper steps measured
  in a debug build on the shared VM, labelled), wakes on impact;
  chain island sleeps whole, never partial; ballistic island
  never sleeps; driven island never sleeps; sleep on/off
  bit-identical on pendulum and free-fall. **Design-only within
  R7:** partial sleep, greedy constraint colouring, island-group
  parallel solve — the solve stays serial and deterministic.
- **R8 — CCD + terrain + mesh collision: DONE** (`ccd.rs`,
  `terrain.rs`, `mesh.rs`, `colliders.rs`). CCD is conservative
  advancement (Mirtich) over the R2 narrowphase signed distance:
  each advancement step is bounded by the measured separation, so
  tunnelling is impossible by construction for the swept pairs.
  It is **opt-in** (`ccd_enabled` in the scene or solver settings,
  default off — pre-R8 scenes bit-identical, the R7 sleep
  precedent). **Cycle 7 extended it:** body pairs sweep their
  full rigid motion (dynamic-vs-dynamic and rotation included,
  conservative advancement over relative translation + rotation
  bounded by bounding radii), the earliest hit advances every
  moving body, responds with a contact-point impulse, and the
  remainder of the substep is re-swept (bounded at 8 hits;
  truncation is counted, reported, and warned). **Cycle 9:**
  box/capsule-vs-terrain/mesh sweep their full rigid motion over
  an exact feature-pair separation oracle; the collider contact
  points became a persistent manifold (identity body/source/
  feature, warm-started, decayed retention); manifold/collider
  coupling rounds in the velocity phase rest a terrain-only
  stack. **Cycle 10:** motion out of an existing collider
  contact is swept toward the obstacle ahead (the contact being
  left is excluded from the oracle by face-normal approach;
  measured before: sliding/separating bodies tunnelled walls
  with CCD on, bit-identical to off); sphere-vs-terrain/mesh
  sweeps use the same oracle; the oracle branch-and-bound prune
  is exact (identical hit, ~5-9x cheaper on dense grids,
  shared-VM release); coupling rounds are scoped to coupled
  groups/bodies, contacts are generated once per velocity
  phase, a point-round work budget caps rounds, and rounds/
  residual/degradation are reported (an 8-crate terrain stack
  hits the 24-round bound at residual 7.9e-3 m/s, labelled; a
  16-crate stack rests ~22 mm sunk). A body pair already
  touching at fraction 0 is still left to the manifold/contact
  solve, and a shape part rotating into a surface being left
  is caught by the clamp — labelled in the run report. Terrain is a static heightfield collider
  (bilinear height + analytic patch normal for sampling; exact
  sphere contact against the triangulated cells under the
  sphere's disc) and meshes are static triangle colliders (exact
  closest-point query, AABB-tree branch-and-bound with brute
  force kept as the gated reference). Evolution contact against
  terrain/meshes (**cycle 7**) is a **contact-point impulse
  solve** hooked around the manifold solve: probe-sphere points
  for sphere/capsule, corner points for boxes, coupled normal
  impulses then coupled Coulomb friction (cone read from the
  normal solution, alternating passes so the normal distribution
  counters friction torque), warm-started across substeps by
  body-local anchor, per-point positional correction. It is not
  a persistent manifold (cycle 9 identity, above). Cycle 10
  adds vertex-in-face contacts: collider vertices/terrain nodes
  inside a box face (deepest per face, features 8..14) or
  within a capsule radius of its core segment (deepest per
  segment third, features 3..6), bounded candidate scan
  (8192 mesh triangles / 16384 terrain nodes per body/source;
  past the cap the miss class returns, labelled), kept only
  when deeper than the sampled contacts by 0.1 mm so flat
  ground gains no fifth support point. An edge-edge crossing
  with no vertex inside and corners clear is still missed
  (measured: a bar fell through a ridge edge, full thickness),
  and rolling resistance beyond contact friction is not
  modelled. Schema is additive and hash-safe
  (`ccd_enabled`/`terrain`/`static_meshes` omitted when
  off/absent/empty), preflight mirrors construction validation
  (`rigid_bad_terrain`/`rigid_bad_mesh`/`rigid_too_many_meshes`).
  Cycle 8: a dynamic body spawned deeply overlapping terrain/
  mesh (deepest penetration past half its smallest dimension,
  the centre-inside line; shallow/resting spawn silent) is
  named `rigid_collider_spawn_deep_overlap` with body/collider/
  depth/remedy in both preflight and the run report, same
  probe/corner sampling as the clamp; the preflight mesh scan
  is budgeted and names an unchecked warning past it.
  Gates measured on Linux (bands stated before measuring): fast
  sphere (r = 0.1 m, 100 m/s, dt = 1/60) vs 0.02 m wall stops at
  the contact plane (TOI fraction 0.534000 = analytic, 1 CA
  iteration; CCD-off control tunnels); linear terrain sampled
  exactly (1e-12), quadratic bilinear error at the analytic bound
  (height 0.00625 m, slope 0.05 at spacing 0.5 m); mesh BVH vs
  brute force on a randomized 400-triangle soup bit-identical
  (max signed-distance difference 0, 1461/2000 contacts); sphere
  rests on flat terrain and on a mesh quad at y = r ± 0.01 m.
  Cycle-7 gates (bands stated before measuring): dynamic wall
  separation exactly the contact separation with common-velocity
  momentum transfer (CCD-off control tunnels), spinning box tip
  stopped at the wall segment, corner remainder re-sweep in 2
  hits, box on a stick incline creeps 0.00013 m over 600 steps,
  sliding box stop distance on terrain and mesh within the
  discrete-analytic value, incline slide acceleration exact,
  tipping cube settles flat, sphere reaches rolling without
  slipping at the analytic speed. **Design-only within R8:**
  box/capsule sweeps against terrain/meshes (contact pass still
  catches them at substep ends), convex-hull collision from
  Blackbird meshes, raycast queries.
- **R9 — serialization + live tier: DONE** (`snapshot.rs`,
  cycle 8). A snapshot is the full solver state needed to resume
  bit-identically — body poses/velocities/sleep state, joint
  runtime state (broken flags, plastic rest offsets, last
  force/torque, every accumulated λ slot), manifold cache
  (warm-start impulses, cache fingerprint, previous dt),
  collider impulse cache, sleep counters, accumulator
  remainder, step index, and solver settings (installed on
  restore) — versioned JSON (`RIGID_SNAPSHOT_VERSION = 1`,
  `deny_unknown_fields`, floats bit-exact via `float_roundtrip`),
  bound to the scene by a SHA-256 fingerprint over the scene
  definition (mass/shape/inertia, joint definitions + construction
  rest state, terrain, meshes, gravity, dt, iteration settings,
  CCD flag; not poses/sleep/`scene.steps`). Restore refuses a
  version mismatch, a scene mismatch (both fingerprints named),
  or a corrupt/non-finite field by name, validating everything
  before mutating anything. `LiveStepper` wraps `step`/`advance`
  with a bounded snapshot ring (one state per substep, via
  `advance_observed`; step-back exact, past-ring refused by
  name, fresh step truncates the redo future) and exposes the
  labelled `LiveSummary` the UI displays (body states,
  contact/joint counts, warnings; headline aero coefficients
  exactly zero with the not-computed label). The UI
  (`rigid_view` triangulation + Rigid Bodies (Live) window,
  `--rigid-live` proof path) renders bodies in the 3D viewport
  and holds no simulation logic. Gates measured on Linux (bands
  stated before measuring, exact bit identity, no tolerance):
  mid-run snapshot → JSON → fresh restore → continue equals the
  uninterrupted run across stack, hinge + plastic distance
  spring, sleep/wake, terrain+mesh colliders, CCD impact, and
  the `advance` accumulator; refusals named and atomic;
  step-back/forward exact; summary counts/warnings correct.
  **Not claimed:** a live-step dt budget on the Dell (no Dell
  result), snapshot migration across versions (refused, never
  guessed). Snapshot format is version 2 since cycle 9
  (collider entries carry persistent-manifold identity:
  source, feature, missed steps; version 1 refused by name,
  its anchor-only entries cannot be given an identity without
  guessing).
  Cycle-8 defect found via the UI demo and fixed: box corners
  (and sphere probes) below the plane extension of a distant
  open mesh signed their full Euclidean distance to the far
  triangle as penetration and launched resting bodies; collider
  contact generation now requires the corner over the surface
  (tangential tolerance 1 cm) / probe within radius + slop
  (regression test `distant_open_mesh_does_not_launch_resting_stack`).
  Measured limit, fixed in cycle 9: a 3-crate stack resting on
  terrain alone (no ground plane) sank and toppled within ~4 s
  (collider/manifold coupling, root-caused and fixed by the
  coupling rounds in the R8 entry above).
- **R10 — determinism + step-back:** fixed-dt accumulator, snapshot ring
  for live step-back (adapted, not network resim).

Also not built, ever, in this programme: cloth/deformables,
destruction, vehicles, characters, network resim, proxy/marshalling,
ISPC/SIMD solver variants (take-plan §5).

## Clean-room boundary

This crate is implemented from the take-plan plus the published
literature (Müller et al. XPBD, Bender et al. PBD course notes,
Gilbert–Johnson–Keerthi 1988, van den Bergen on GJK/EPA). No Unreal
Engine code — no functions, files, comments, or transliterations — may
enter this crate. If an implementation step needs a detail the take-plan
does not contain, the answer is a follow-up *study* note, not a peek at
the source mid-implementation. The UE zip was not downloaded for cycle 1
(coordinator decision); follow-up reads use the signed-in browser only.
