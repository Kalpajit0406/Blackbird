//! XPBD evolution with persistent manifolds (steps R3 + R5): the
//! single-threaded loop from the take-plan §3.1/§6, implemented
//! from Müller et al. (XPBD, 2016), Bender et al. (PBD course
//! notes), and Catto (sequential impulses with accumulated
//! clamping and warm starting, GDC 2005).
//!
//! One substep, in order:
//!
//! ```text
//! prepare (validate; refuse uninitialized bodies and dynamic planes)
//!   -> integrate forces (gravity + damping into velocities)
//!   -> detect collisions (broadphase candidate pairs, R2 narrowphase,
//!      one-shot contact points from the witness pair plus
//!      support-feature samples so a resting box gets its face
//!      corners, merged into the persistent manifold cache)
//!   -> warm start (re-apply last substep's accumulated normal and
//!      friction impulses on matched points; positional impulses
//!      start from zero each substep)
//!   -> velocity/projection solve (accumulated normal impulse clamped
//!      >= 0 toward the restitution target; accumulated friction
//!      impulse clamped to the Coulomb cone). At or below
//!      [`GLOBAL_CONTACT_SOLVE_MAX_POINTS`] contact points in one
//!      coupled group (manifolds connected through dynamic
//!      bodies; the coupled matrix is exactly block-diagonal
//!      over such groups) the normal impulses are solved as one
//!      coupled LCP (and friction/stick as coupled systems at or
//!      below [`GLOBAL_STICK_MAX_POINTS`] points per group),
//!      which is what holds extreme mass ratios; a single
//!      connected island past the dense cap solves its
//!      gravity-aligned normal subset iteratively (matrix-free
//!      operator, Jacobi-preconditioned conjugate gradients on
//!      the active set; lateral manifolds and tangential
//!      systems past the stick cap keep the
//!      per-manifold/per-point solve). The coupled subset is
//!      bounded at [`ITERATIVE_ALIGNED_MAX_POINTS`] points
//!      (refresh cycle 10 selection: decimation to four spread
//!      points per support manifold, then most-loaded
//!      manifolds), so island size alone does not gate the
//!      iterative solve; a subset past the bound is partially
//!      coupled and labelled with both counts in the run
//!      report, together with the iterative solve's measured
//!      residual when that residual is not negligible.
//!      See the global-solve functions for the measured failure
//!      modes each piece fixes.
//!   -> integrate positions (dynamic and kinematic bodies advance
//!      on their solved/stated velocities)
//!   -> split-impulse position solve (XPBD positional correction
//!      with gap feedback: penetration push-out and static-friction
//!      stick applied to positions only — push-out never enters
//!      the real velocity or the friction budget)
//!   -> scatter (the scene bodies now hold the new state; solved
//!      manifolds become next substep's warm start)
//! ```
//!
//! Conventions and honest limits:
//!
//! - Bodies are integrated about their centre of mass; for every
//!   bounded shape the CoM is the body origin (R1), so `position_m` is
//!   both. A **dynamic plane is refused by name**
//!   ([`RigidError::DynamicPlane`]): its inertia is undefined (R1), and
//!   inventing one would be a fabricated answer. Static and kinematic
//!   planes are fine (a kinematic plane advances on its velocity and
//!   pushes dynamic bodies through the analytic narrowphase path).
//! - Static and sleeping bodies are never integrated and act with
//!   infinite mass in contacts. Full-island sleep (R7) is opt-in
//!   (`sleep_enabled`, default off): a supported island under the
//!   speed thresholds for the stated delay sleeps whole, and wakes
//!   whole on a contact neighbour closing on it past the jitter
//!   floor (`SLEEP_WAKE_CONTACT_SPEED_M_S`, so a slow push wakes
//!   it instead of anchoring forever, while a fast separating or
//!   tangential neighbour does not), on jointed awake motion
//!   past the same floor (`SLEEP_WAKE_JOINTED_SPEED_M_S`, so a
//!   slow rope drag wakes it), on kinematic motion, or on loss
//!   of support (see `island`). With sleep off, a sleeping
//!   body in a scene is a static body with a different label.
//!   Kinematic bodies likewise act
//!   with infinite mass but advance on their stated velocity/angular
//!   velocity. An uninitialized body is refused by name.
//! - Contact detection runs through the R4 broadphase (static BVH
//!   over inflated AABBs by default; brute force kept as the gated
//!   reference, identical pair list). Points are generated one-shot
//!   per substep and merged into persistent manifolds (`manifold`):
//!   matched points keep identity and accumulated impulses
//!   (warm starting), unmatched points start cold, stale points and
//!   separated pairs drop. The cache is fingerprinted to the scene,
//!   so reusing a solver on a different scene cannot warm-start the
//!   wrong bodies; `run` also clears it.
//! - Friction cone (static/dynamic): the accumulated friction
//!   impulse is clamped to `μ·λ_n`, where `λ_n` is the accumulated
//!   normal *velocity* impulse — the impulse that actually
//!   cancelled gravity this substep. μ is `static_friction` while
//!   the point's slip speed is at most
//!   [`STATIC_FRICTION_SLIP_THRESHOLD_M_S`] (sticking: the cone is
//!   wide enough to hold the point) and `dynamic_friction` while it
//!   slides faster. A separate split-impulse stick cancels the
//!   tangential predict drift, but only when the required
//!   positional impulse fits inside the static cone — outside the cone the
//!   point slides and no positional friction is charged, so
//!   friction is never counted twice. This replaces the R3 design
//!   (friction budget from positional λ/dt, no accumulation, no
//!   warm start) whose measured sliding-stop error was +15%; the
//!   diagnosis and the before/after numbers are in the cycle-4
//!   report (`refresh-c4/rigid-r4-r5.md`).
//! - Restitution applies only when the pre-solve normal approach speed
//!   exceeds `restitution_threshold_m_s`; below it the contact is
//!   inelastic, which is what lets a dropped body settle instead of
//!   jittering. The accumulated normal impulse is clamped `>= 0`, so
//!   the solve only ever pushes the normal velocity up to the
//!   restitution target, never pulls a separating body back.
//! - Push-out clamp: split-impulse correction per substep is capped
//!   at [`MAX_PUSH_OUT_CORRECTION_M`]; deeper penetration (a fast
//!   impact at a coarse dt) is corrected over several substeps
//!   instead of popping out in one.
//! - `IterationSettings` mapping (per contact point, Gauss–Seidel):
//!   `velocity_iterations` passes of the restitution+friction
//!   velocity solve, then `projection_iterations` passes enforcing
//!   only the normal-velocity target (projection), and
//!   `position_iterations` passes of the split-impulse position
//!   solve. Counts are resolved (`-1` = default) before the step; a
//!   count of 0 is honoured literally (that phase does nothing, and
//!   its warm-start impulses are neither applied nor carried).
//! - Fixed-dt substepping: [`RigidSolver::run`] takes `scene.steps`
//!   substeps of `scene.dt_s`. [`RigidSolver::advance`] accumulates
//!   frame time and takes whole substeps up to `max_substeps`; time
//!   beyond that is **lost and reported** in the
//!   [`AdvanceReport`] warning, never silently dropped (take-plan
//!   §3.1 solver-frame take).
//! - Deterministic: bodies, pairs, and manifold points are iterated
//!   in id order, no randomness, no hash maps. Same scene and
//!   settings give bit-identical states, warm start included
//!   (tested).

use glam::{DQuat, DVec3};
use serde::Serialize;

use crate::body::{BodyState, RigidBody};
use crate::broadphase::{broadphase_pairs, BroadphaseMode};
use crate::error::RigidError;
use crate::geometry::RigidShape;
use crate::island::{constraint_islands, island_is_supported};
use crate::manifold::{scene_fingerprint, ContactManifold, ManifoldCache, ManifoldPoint};
use crate::narrowphase::{narrowphase_query, PlacedShape};
use crate::scene::RigidScene;

/// Slip speed [m/s] at or below which a contact point counts as
/// sticking and the friction cone uses `static_friction`; above it
/// the point is sliding and the cone uses `dynamic_friction`. A
/// named, bounded-below quantity: exactly zero would make the
/// static cone unreachable under any numerical slip, and the value
/// is small compared with the speeds the friction gates measure
/// (a 2 m/s slide, an incline creep of `g·sinθ·dt` per substep).
pub const STATIC_FRICTION_SLIP_THRESHOLD_M_S: f64 = 0.01;

/// Manifold slop [m]: feature points within this depth of the
/// deepest point are kept as contact points, and a point whose
/// gap is within the slop takes part in the velocity solve with
/// a zero normal-velocity target (glued), which is what holds a
/// resting stack. A point separated by more than the slop only
/// exists as a speculative contact (refresh cycle 10, see
/// [`normal_velocity_target`]).
pub const CONTACT_SLOP_M: f64 = 0.01;

/// Push-out clamp [m]: the most penetration the split-impulse
/// position solve corrects in one substep. Resting penetration is
/// `g·dt²` (sub-millimetre at the gated step sizes), so the clamp
/// only binds on deep impacts, where correcting over a few
/// substeps avoids a one-step positional pop.
pub const MAX_PUSH_OUT_CORRECTION_M: f64 = 0.2;

/// Positional correction fraction (Baumgarte β) per iteration:
/// full correction overshoots through rotational coupling between
/// face-corner points and separates stacked bodies into a bounce
/// cycle; β = 0.2 (the value used by sequential-impulse engines
/// since Catto's Box2D) corrects penetration over a few substeps.
pub const POSITION_CORRECTION_BETA: f64 = 0.2;

/// Largest contact-point count in one coupled group (manifolds
/// connected through dynamic bodies) solved as one coupled LCP
/// (normal velocity and split-impulse position) instead of
/// per-manifold Gauss-Seidel. The coupled solve is what makes
/// extreme mass ratios hold: Gauss-Seidel support propagation
/// across stack interfaces converges like `ratio / (ratio + 1)`
/// per sweep, so at 100:1 and beyond the heavy body's support
/// impulse cannot build up within a substep and the light body
/// is crushed through the ground or ejected (measured sweep,
/// refresh cycle 6: per-manifold solve holds to ~70:1, fails at
/// 100:1; the coupled solve holds an aligned stack at rest for
/// 600 steps to 10^7:1, refresh cycle 7). The cap is per group,
/// not per scene (cycle 7): the coupled matrix is exactly
/// block-diagonal over dynamic-body islands, so disconnected
/// stacks each get the coupled solve however many points the
/// scene has in total. The cap bounds the dense active-set
/// solve (a Jacobi eigendecomposition per active-set iteration
/// per pass); measured on the shared Linux VM a 16-box tower
/// at the 64-point cap already costs two orders of magnitude
/// more per step than the same tower at 32 points, so raising
/// the dense cap is not justified by timing (cycle-7 report).
/// A single island past the dense cap (a tall tower, one large
/// pile) keeps the coupled solve but switches its linear
/// algebra: the dense eigendecomposition is replaced by a
/// matrix-free operator (the coupled mass matrix is
/// `J * M^-1 * J^T`, so applying it is one impulse accumulation
/// per point plus one velocity read per point) with
/// Jacobi-preconditioned conjugate-gradient iteration on the active set
/// (refresh cycle 8; see `CoupledOperator`). The coupled
/// subset is bounded at [`ITERATIVE_ALIGNED_MAX_POINTS`]
/// selected points (cycle 10 decimation + load selection);
/// lateral and unselected manifolds keep the per-manifold
/// block solve, whose regularisation is impulse-scaled so
/// its compliance error stays bounded at any mass scale, and
/// the run report labels a partial selection by name and
/// point counts: measured, a 17-box 100:1 tower (68+ points)
/// collapses under the per-manifold solve where the 16-box
/// tower rests coupled, and rests under the iterative
/// coupled solve.
pub const GLOBAL_CONTACT_SOLVE_MAX_POINTS: usize = 64;

/// Historical island bound for the iterative coupled solver
/// (refresh cycle 8): islands past 512 points used to keep
/// the per-manifold fallback whole. Refresh cycle 10 removed
/// island size as a gate — the coupled work is bounded by
/// the selected support subset
/// ([`ITERATIVE_ALIGNED_MAX_POINTS`]) and the work cap, and
/// lateral manifolds are per-manifold in every iterative
/// island, so a wide pile whose island passes 512 points on
/// lateral contacts while its support subset fits (measured:
/// a 524-point layered 4x4x2 pile at 100:1 collapsed under
/// the island gate) now solves its subset coupled. The
/// constant is kept as a named reference point for the
/// measured boundary and for API compatibility; it no longer
/// switches any solve path.
pub const ITERATIVE_COUPLED_MAX_POINTS: usize = 512;

/// Largest support subset (contact points; |cos(normal,
/// gravity)| > [`ITERATIVE_SUPPORT_MIN_COS`] since cycle 9)
/// solved with the iterative coupled LCP in one island
/// (refresh cycle 8). Measured bound: a 64-box pile's
/// 400-point subset does not converge to a resting
/// distribution as a whole (residual 6.6e-1, pile disperses,
/// cycle 8). Past this bound the subset is selected down to
/// it (refresh cycle 10): each support manifold is decimated
/// to at most four spread points (farthest-point sampling,
/// so a yawed octagonal interface keeps four torque-spanning
/// corners), and if the decimated subset still passes the
/// bound, whole decimated manifolds are taken by carried
/// load (warm normal impulse, then height). The remainder
/// keeps the per-manifold solve, labelled in the run report
/// with selected/total counts — bounded partial degradation,
/// not the pre-cycle-10 all-or-nothing fallback flip
/// (measured cliff: alternating-yaw towers rested at 32
/// boxes / 252 subset points and collapsed at 33 / 260;
/// with selection they rest at 48 and degrade at 64).
pub const ITERATIVE_ALIGNED_MAX_POINTS: usize = 256;

/// Work cap for one iterative coupled solve, in
/// point-iterations (conjugate-gradient iterations times
/// variable count): bounds the worst-case cost of one solve
/// pass at any island size, since the coupled subset is
/// selected down to [`ITERATIVE_ALIGNED_MAX_POINTS`] points.
/// Exhaustion is not
/// silent: the returned residual is measured and the run report
/// labels it past [`COUPLED_SOLVE_RESIDUAL_WARN`]. Lowered from
/// 4,000,000 in refresh cycle 9: on a 27-box mixed-mass pile
/// the larger budget spent most of its iterations chasing the
/// position right-hand side's inconsistent component (residual
/// floor ~1e-1, labelled either way) at ~8x the step cost of
/// the 500,000 cap, with worse resting displacement (0.0091 m
/// vs 0.0028 m over 150 steps, same window). The cap only
/// became sufficient for a 64-box tower in cycle 10, when
/// active-set seeding (q <= 0 points active on the first
/// outer iteration) and warm-started equality solves across
/// outer iterations removed the quadratic-in-height work
/// that had exhausted it with the top interfaces unsolved.
pub const ITERATIVE_COUPLED_MAX_WORK: usize = 500_000;

/// Minimum |cos(normal, gravity)| for a manifold to join the
/// iterative coupled support subset (refresh cycle 9, was
/// 0.99): a support manifold's normal lies within the friction
/// angle of anti-gravity, `atan(mu_s)` ~ 26.6 degrees at the
/// default `mu_s = 0.5`, cos ~ 0.89 — inside that cone friction
/// can in principle carry the shear the tilted normal demands,
/// so the manifold belongs to the support-propagation system;
/// lateral pile contacts (cos ~ 0) and diagonal edge contacts
/// (cos ~ 0.7) stay per-manifold, whose dissipation rests
/// piles where exact whole-pile solving disperses them
/// (cycle 8). Measured cycle 9: a 10-degree pitched-interface
/// tower's interfaces (cos 0.985) and a 15-degree tilted-gravity
/// stack's vertical normals (cos 0.966) now join the subset;
/// neither scene rests thereby (the pitched tower tips about
/// its ground edge, the tilted stack shears — see the
/// mass-ratio warning), but the subset is the support system
/// and the residual label measures it.
pub const ITERATIVE_SUPPORT_MIN_COS: f64 = 0.89;

/// Largest support subset (contact points) whose tangential
/// systems (velocity friction and positional stick) are solved
/// coupled iteratively (refresh cycle 9): on the final
/// velocity/position pass of an iterative island, the aligned
/// subset's friction/stick is one matrix-free equality system
/// (two variables per point) under the shared work budget,
/// instead of per-manifold/per-point at every island size.
/// Earlier passes keep the per-manifold solve (its dissipation
/// is part of why piles rest), and past this bound the
/// tangential systems stay per-manifold/per-point — labelled
/// degradation in the run report's coupled-cap warnings, not
/// silent. The bound matches [`ITERATIVE_ALIGNED_MAX_POINTS`]:
/// the tangential system never exceeds the normal subset it
/// accompanies.
pub const ITERATIVE_TANGENTIAL_MAX_POINTS: usize = 256;

/// Diagonal regularisation fraction for the iterative coupled
/// tangential equality systems (refresh cycle 9): the operator
/// becomes `M + eps * diag(M)`, a contact compliance that
/// bounds the redundant-distribution self-stress the exact
/// equality solve amplifies (measured: unregularised coupled
/// tangential iteration on a 17-box tower cost >3 s/step
/// chasing a 1e-9 tolerance; at eps = 1e-3 with the shared
/// work budget and a 1e-7 tolerance it rests the tower at
/// displacement 1e-4 m). The normal LCP operator is not
/// regularised: support propagation there is exact.
pub const ITERATIVE_TANGENTIAL_REGULARISATION: f64 = 1e-3;

/// Iteration cap for one iterative coupled equality solve,
/// however small the island: conjugate gradients on a system
/// with `n` variables converges in at most `n` iterations in
/// exact arithmetic, so this only binds through the redundant-
/// contact null space and extreme conditioning (mass ratio
/// enters the condition number), where the measured residual
/// label is the honest bound.
pub const ITERATIVE_COUPLED_MAX_ITERATIONS: usize = 16_384;

/// Coupled-solve residual [m/s in the velocity solve, m in the
/// position solve] past which the run report labels the
/// iterative coupled solve as not fully converged. The solver
/// targets a residual of `1e-7 * (1 + |q|max)` in the LCP
/// solve; this threshold is an order above that target and far below any velocity
/// or penetration the gates measure, so it fires only when an
/// iteration/work cap actually bound the solve.
pub const COUPLED_SOLVE_RESIDUAL_WARN: f64 = 1e-6;

/// Speculative contact margin [m]: a pair whose signed distance
/// is at most this still generates a manifold. An exact coupled
/// solve rests a stack at gap exactly zero, where round-off
/// opens a micrometre gap on some substep, the pair stops
/// touching, its manifold and warm impulses are dropped, and
/// the heavy body free-falls a substep and re-impacts —
/// measured at 1000:1 as a drop/re-impact cycle every ~24
/// substeps that eventually squirts the light body out
/// sideways (refresh cycle 6). The previous per-manifold solve
/// hid this behind its compliance sink, which kept every
/// interface penetrating. With the margin, the velocity solve's
/// unilateral clamp holds a resting interface at whatever
/// sub-margin gap it has (it only ever cancels approach, never
/// pulls bodies together), and the position solve still only
/// corrects penetration, so bodies rest at most this far above
/// the surface instead of flickering.
pub const CONTACT_DETECTION_MARGIN_M: f64 = 0.0002;

/// Initial joint constraint error past which a run warns (step
/// R6): projecting a joint that starts this far from satisfied
/// injects energy the initial conditions do not contain. Well
/// above the sub-millimetre resting penetration scale, well below
/// a spawn mistake.
pub const JOINT_INITIAL_ERROR_WARN_M: f64 = 0.05;
pub const JOINT_INITIAL_ERROR_WARN_RAD: f64 = 0.05;

/// Jointed-motion wake floor (adversarial cycle 7): an awake
/// dynamic body jointed to a sleeping island member wakes the
/// island when its speed exceeds this floor, even below the sleep
/// speed threshold. The sleep threshold says "motionless enough
/// to freeze after a delay"; it is not a wake threshold -- a rope
/// dragging at 0.04 m/s against a 0.05 threshold held the awake
/// body against an infinite-mass sleeping anchor forever, which
/// is neither sleep nor dynamics. The floor is a jitter guard
/// only: exact rest and sub-floor drift (<= 1 mm/s) do not wake,
/// a slack rope does not wake (it constrains nothing yet), and
/// once awake the island may re-sleep after the stated delay if
/// its common speed stays under the sleep threshold -- a
/// persistent slow drag then creeps in wake/sleep steps rather
/// than sticking forever. That is the stated semantics.
pub const SLEEP_WAKE_JOINTED_SPEED_M_S: f64 = 1.0e-3;
/// Angular counterpart of [`SLEEP_WAKE_JOINTED_SPEED_M_S`].
pub const SLEEP_WAKE_JOINTED_ANGULAR_SPEED_RAD_S: f64 = 1.0e-3;
/// Contact-closing wake floor (refresh cycle 8): an awake
/// dynamic body in contact with a sleeping island member wakes
/// the island when the contact point's closing speed
/// (`-pre_normal_velocity_m_s`, which includes angular point
/// velocity) exceeds this floor, even below the sleep speed
/// threshold. Before this, contact-only neighbours kept the
/// fast-neighbour rule (awake speed past the sleep threshold),
/// so a body pushing slowly into a sleeping island anchored
/// against infinite mass forever -- the contact analogue of
/// the cycle-7 jointed drag -- while a fast neighbour merely
/// touching it side-on under gravity (velocity past the
/// threshold, closing speed ~0) jitter-woke it. Closing speed
/// is the principled quantity: it is what the contact impulse
/// must answer. Stated semantics: exact rest, sub-floor closing
/// (<= 1 mm/s), separating motion, and purely tangential
/// motion do not wake (zero-g tangential contact carries no
/// normal impulse, so no friction drag is lost; tangential
/// drag under gravity closes vertically at the supporting
/// contact and wakes by that closing). A body still separated
/// past the detection margin does not wake until contact. Once
/// awake the island may re-sleep after the stated delay at
/// sub-threshold common speed, so a persistent slow push
/// creeps in wake/sleep steps, as with jointed drag.
pub const SLEEP_WAKE_CONTACT_SPEED_M_S: f64 = 1.0e-3;
/// Largest substeps one `advance` call may take (adversarial
/// cycle 9). The default cap is 8; 100_000 substeps is ~28 min
/// of simulated time at 60 Hz in a single call. Past it the
/// setting refuses by name instead of letting a huge frame time
/// or hand-edited snapshot accumulator hang the caller.
pub const MAX_ADVANCE_SUBSTEPS: u32 = 100_000;
/// Solver material/integration settings. The scene spec carries
/// gravity, dt, steps, and bodies; these are the contact and damping
/// parameters the spec does not state yet, with documented defaults —
/// a caller that needs a specific restitution or friction sets it
/// here rather than the solver guessing per scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigidSolverSettings {
    /// Linear damping coefficient [1/s]: `v *= exp(-damping * dt)`.
    pub linear_damping_per_s: f64,
    /// Angular damping coefficient [1/s], same form.
    pub angular_damping_per_s: f64,
    /// Coefficient of restitution, 0 (inelastic) to 1 (elastic).
    pub restitution: f64,
    /// Approach speed [m/s] below which restitution does not apply.
    pub restitution_threshold_m_s: f64,
    /// Static friction coefficient μ_s (sticking friction cone and
    /// split-impulse stick cone).
    pub static_friction: f64,
    /// Dynamic friction coefficient μ_d (sliding friction cone).
    pub dynamic_friction: f64,
    /// Maximum substeps one `advance` call may take before time is
    /// reported lost.
    pub max_substeps: u32,
    /// Candidate-pair generator for collision detection (R4). Both
    /// modes return the identical pair list; brute force is the
    /// gated reference, the BVH is the default.
    pub broadphase: BroadphaseMode,
    /// AABB inflation [m] for broadphase candidate generation.
    /// Zero is exact (touching shapes still pair); the default
    /// 1 cm makes near-touching pairs candidates before they
    /// penetrate.
    pub broadphase_inflation_m: f64,
    /// Full-island sleep (R7), opt-in. Default off: every pre-R7
    /// scene is bit-identical. When on, a supported island whose
    /// bodies all stay under the speed thresholds for
    /// `sleep_delay_steps` consecutive substeps sleeps whole.
    pub sleep_enabled: bool,
    /// Linear speed [m/s] at or below which a body counts as
    /// motionless for sleep. (Wake is closing/jointed motion
    /// past the 1 mm/s jitter floors, not this threshold.)
    pub sleep_speed_threshold_m_s: f64,
    /// Angular speed [rad/s] likewise.
    pub sleep_angular_speed_threshold_rad_s: f64,
    /// Consecutive motionless substeps before an island sleeps.
    pub sleep_delay_steps: u32,
    /// Swept CCD (R8), opt-in. Default off: every pre-R8 scene is
    /// bit-identical. When on (here or via the scene's
    /// `ccd_enabled`), each dynamic body's substep displacement
    /// is swept against non-dynamic bodies and the static
    /// colliders (sphere translational, box/capsule full rigid
    /// motion since cycle 9); see `colliders` for exact limits.
    pub ccd_enabled: bool,
}

impl Default for RigidSolverSettings {
    fn default() -> Self {
        Self {
            linear_damping_per_s: 0.0,
            angular_damping_per_s: 0.0,
            restitution: 0.0,
            restitution_threshold_m_s: 1.0,
            static_friction: 0.5,
            dynamic_friction: 0.4,
            max_substeps: 8,
            broadphase: BroadphaseMode::Bvh,
            broadphase_inflation_m: 0.01,
            sleep_enabled: false,
            sleep_speed_threshold_m_s: 0.05,
            sleep_angular_speed_threshold_rad_s: 0.05,
            sleep_delay_steps: 60,
            ccd_enabled: false,
        }
    }
}

impl RigidSolverSettings {
    /// Refuses non-finite or out-of-range settings by field name.
    pub fn validate(&self) -> Result<(), RigidError> {
        let bad =
            |field: &'static str, detail: String| RigidError::BadSolverSettings { field, detail };
        for (field, value) in [
            ("linear_damping_per_s", self.linear_damping_per_s),
            ("angular_damping_per_s", self.angular_damping_per_s),
            ("restitution_threshold_m_s", self.restitution_threshold_m_s),
            ("static_friction", self.static_friction),
            ("dynamic_friction", self.dynamic_friction),
            ("broadphase_inflation_m", self.broadphase_inflation_m),
            ("sleep_speed_threshold_m_s", self.sleep_speed_threshold_m_s),
            (
                "sleep_angular_speed_threshold_rad_s",
                self.sleep_angular_speed_threshold_rad_s,
            ),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(bad(field, format!("{value} is not finite and >= 0")));
            }
        }
        if !self.restitution.is_finite() || !(0.0..=1.0).contains(&self.restitution) {
            return Err(bad(
                "restitution",
                format!("{} is outside [0, 1]", self.restitution),
            ));
        }
        if self.max_substeps == 0 || self.max_substeps > MAX_ADVANCE_SUBSTEPS {
            return Err(bad(
                "max_substeps",
                format!(
                    "{} is outside 1..={MAX_ADVANCE_SUBSTEPS}: 0 substeps can never \
                     advance, and an unbounded cap lets one advance call (or a \
                     hand-edited snapshot accumulator) run billions of substeps \
                     before reporting lost time",
                    self.max_substeps
                ),
            ));
        }
        // Magnitude caps (cycle 9): damping/friction/threshold at
        // 1e308 are not settings, they are silent physics changes
        // (exp(-1e308*dt) zeroes every velocity; a 1e308 friction
        // cone never slides; a 1e308 restitution threshold never
        // bounces). Generous multiples of any physical value.
        for (field, value, max) in [
            ("linear_damping_per_s", self.linear_damping_per_s, 1.0e6),
            ("angular_damping_per_s", self.angular_damping_per_s, 1.0e6),
            ("static_friction", self.static_friction, 1.0e6),
            ("dynamic_friction", self.dynamic_friction, 1.0e6),
            (
                "restitution_threshold_m_s",
                self.restitution_threshold_m_s,
                1.0e6,
            ),
        ] {
            if value > max {
                return Err(bad(
                    field,
                    format!("{value} is past the {max} this setting can mean"),
                ));
            }
        }
        if self.sleep_delay_steps == 0 {
            return Err(bad(
                "sleep_delay_steps",
                "0 delay would sleep an island on its first motionless substep;                  state at least 1"
                    .into(),
            ));
        }
        // Adversarial cycle 6: a sleep threshold at 1e308 counts a
        // body falling at any speed as "motionless", so a supported
        // island sleeps mid-impact and its velocity is silently
        // zeroed. Past 10 m/s (or rad/s) the motionless label is
        // false; refuse by name. Likewise a broadphase inflation
        // at 1e308 makes every AABB infinite.
        for (field, value, max) in [
            (
                "sleep_speed_threshold_m_s",
                self.sleep_speed_threshold_m_s,
                10.0,
            ),
            (
                "sleep_angular_speed_threshold_rad_s",
                self.sleep_angular_speed_threshold_rad_s,
                10.0,
            ),
            ("broadphase_inflation_m", self.broadphase_inflation_m, 1.0e6),
        ] {
            if value > max {
                return Err(bad(
                    field,
                    format!(
                        "{value} is past the {max} this setting can mean: a sleep \
                         threshold that large counts a fast body as motionless and \
                         silently zeroes its velocity, and an inflation that large \
                         makes every broadphase AABB infinite"
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// Per-body state summary in a [`RigidRunReport`]: what was simulated,
/// stated plainly. This is the rigid result the one run path returns —
/// never aero coefficients.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RigidBodySummary {
    pub name: String,
    pub state: String,
    pub position_m: [f64; 3],
    pub velocity_m_s: [f64; 3],
    pub angular_velocity_rad_s: [f64; 3],
    /// Orientation quaternion `[x, y, z, w]`.
    pub rotation_xyzw: [f64; 4],
}

/// Per-joint state summary in a [`RigidRunReport`] (step R6):
/// kind, break state, and the constraint force/torque measured in
/// the last substep.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RigidJointSummary {
    pub name: String,
    pub kind: String,
    pub broken: bool,
    pub force_n: f64,
    pub torque_nm: f64,
    /// Accumulated permanent (plastic) linear deformation [m]
    /// (cycle 7); omitted when zero so elastic-joint reports are
    /// unchanged.
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub plastic_offset_m: f64,
    /// Accumulated permanent hinge-zero shift [rad]; omitted when
    /// zero.
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub plastic_angle_offset_rad: f64,
}

fn is_zero_f64(value: &f64) -> bool {
    *value == 0.0
}

/// What one `run` did: steps, dt, contact extremes, energy before and
/// after, and the final body states. Labelled as a rigid-body result;
/// headline aero coefficients stay zero in the run path.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RigidRunReport {
    /// Honest status label for this result.
    pub label: String,
    pub steps: u32,
    pub dt_s: f64,
    pub simulated_time_s: f64,
    pub gravity_m_s2: [f64; 3],
    /// Largest contact-point count seen in any substep.
    pub max_contact_points: usize,
    /// Largest broadphase candidate-pair count seen in any substep.
    pub max_candidate_pairs: usize,
    /// Deepest penetration [m] detected in any substep (before the
    /// position solve pushed it out).
    pub max_penetration_m: f64,
    /// Largest coupled contact group (one dynamic-body island's
    /// manifolds) seen in any substep, in contact points; omitted
    /// when zero. Past [`GLOBAL_CONTACT_SOLVE_MAX_POINTS`] that
    /// island used the iterative coupled solve on its selected
    /// support subset (cycle 10; island size alone no longer
    /// gates it).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub largest_coupled_group_points: usize,
    /// Largest measured residual of an iterative coupled solve
    /// over the run [m/s velocity, m position]; omitted when
    /// zero (no island past the dense cap, or every iterative
    /// solve converged to the last bit). Past
    /// [`COUPLED_SOLVE_RESIDUAL_WARN`] a warning names it.
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub coupled_solve_max_residual: f64,
    /// Largest support subset past the iterative bound
    /// (cycle 8; since cycle 10 only its lowest
    /// [`coupled_partial_selected_points`](Self::coupled_partial_selected_points)
    /// points were coupled-solved and the remainder kept the
    /// per-manifold solve); 0 when every island's subset fit
    /// the bound.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub coupled_fallback_aligned_points: usize,
    /// Points of that largest over-bound support subset that
    /// were selected for the iterative coupled solve (cycle
    /// 10 bottom-up selection, at most
    /// [`ITERATIVE_ALIGNED_MAX_POINTS`]); 0 when no subset
    /// passed the bound.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub coupled_partial_selected_points: usize,
    /// Total mechanical energy [J] (kinetic + `m * (-gravity · x)`)
    /// before the first substep and after the last.
    pub initial_energy_j: f64,
    pub final_energy_j: f64,
    /// Honest-limit warnings measured during the run (e.g. a spawn
    /// overlap deeper than the smallest body, whose push-out injects
    /// energy the stated initial conditions do not contain). Empty
    /// when nothing measured crossed its named threshold.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub bodies: Vec<RigidBodySummary>,
    /// Joint summaries (step R6); empty for a jointless scene.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joints: Vec<RigidJointSummary>,
    /// Bodies sleeping at the end of the run (step R7); omitted
    /// when zero so pre-R7 reports are unchanged.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub sleeping_bodies: usize,
    /// CCD hits acted on over the run (step R8); omitted when
    /// zero so pre-R8 reports are unchanged.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub ccd_hits: usize,
    /// Static-collider (terrain/mesh) contact points acted on
    /// over the run (step R8, friction/torque points cycle 7);
    /// omitted when zero.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub static_collider_contacts: usize,
    /// Substeps where the CCD hit bound truncated the remainder
    /// re-sweep and the rest integrated unswept (cycle 7); omitted
    /// when zero.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub ccd_truncated_substeps: usize,
    /// Most manifold/collider coupling rounds run in one substep
    /// (cycle 10 instrumentation); omitted when coupling never
    /// ran past the single round.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub max_collider_coupling_rounds: usize,
    /// Largest final coupling residual [m/s] over the run
    /// (cycle 10); omitted when zero. Past
    /// `COLLIDER_COUPLING_RESIDUAL_TOLERANCE_M_S` the rounds hit
    /// their bound and a warning names it.
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub max_collider_coupling_residual_m_s: f64,
    /// Substeps where coupling rounds stopped at the round/work
    /// bound with residual above tolerance (cycle 10 labelled
    /// degradation); omitted when zero.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub collider_coupling_degraded_substeps: usize,
}

fn is_zero_usize(value: &usize) -> bool {
    *value == 0
}

/// Outcome of one substep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepReport {
    pub contact_points: usize,
    /// Largest coupled contact group (one dynamic-body island's
    /// manifolds) seen this substep, in contact points. Past
    /// [`GLOBAL_CONTACT_SOLVE_MAX_POINTS`] that group used the
    /// iterative coupled solve on its selected support subset;
    /// `run` labels a partial selection and any
    /// non-negligible iterative residual in its warnings.
    pub largest_coupled_group_points: usize,
    /// Largest measured residual of an iterative coupled solve
    /// this substep [m/s velocity, m position]; 0 when no island
    /// past the dense cap was solved.
    pub coupled_solve_max_residual: f64,
    /// Largest support subset that exceeded
    /// [`ITERATIVE_ALIGNED_MAX_POINTS`] this substep; since
    /// cycle 10 its most-loaded points up to the bound were
    /// coupled-solved (see `coupled_partial_selected_points`)
    /// and the remainder kept the per-manifold solve. 0 when
    /// every island's subset fit the bound.
    pub coupled_fallback_aligned_points: usize,
    /// Selected points of that over-bound subset this
    /// substep (cycle 10); 0 when no subset passed the bound.
    pub coupled_partial_selected_points: usize,
    /// Broadphase candidate pairs generated this substep.
    pub candidate_pairs: usize,
    pub max_penetration_m: f64,
    /// Joints that broke this substep (break threshold exceeded;
    /// they stop constraining from the next substep).
    pub joints_broken: usize,
    /// Bodies in the sleeping state after this substep (R7;
    /// always 0 unless sleep is enabled or the scene states a
    /// sleeping body).
    pub sleeping_bodies: usize,
    /// CCD hits acted on this substep (R8; 0 unless enabled).
    pub ccd_hits: usize,
    /// 1 when the CCD hit bound truncated the remainder re-sweep
    /// this substep and the rest integrated unswept (cycle 7).
    pub ccd_truncated_substeps: usize,
    /// Static-collider contact points acted on this substep (R8 + cycle 7).
    pub static_collider_contacts: usize,
    /// Manifold/collider coupling rounds run this substep
    /// (cycle 10; 1 when no coupling).
    pub collider_coupling_rounds: usize,
    /// Final coupling approaching-velocity residual [m/s]
    /// (cycle 10; 0 when no coupling).
    pub collider_coupling_residual_m_s: f64,
    /// Rounds stopped at the round/work bound with residual
    /// above tolerance (cycle 10 labelled degradation).
    pub collider_coupling_degraded: bool,
}

/// Outcome of one `advance` call, including any lost time.
#[derive(Debug, Clone, PartialEq)]
pub struct AdvanceReport {
    pub substeps: u32,
    pub simulated_dt_s: f64,
    /// Frame time that could not be simulated because `max_substeps`
    /// ran out [s]. Zero when nothing was lost.
    pub lost_dt_s: f64,
    /// Present exactly when `lost_dt_s > 0`: simulated time was lost,
    /// stated rather than silently dropped.
    pub warning: Option<String>,
}

/// The XPBD solver: settings, the `advance` time accumulator, and
/// the persistent manifold cache (warm-start state across
/// substeps). `run` clears the cache; `step`/`advance` keep it, so
/// stepping a scene manually gets the same warm starting as `run`.
#[derive(Debug, Clone)]
pub struct RigidSolver {
    pub settings: RigidSolverSettings,
    accumulator_s: f64,
    /// Substeps this solver has taken since construction or the
    /// last `run` reset (R9: part of the snapshot state, so a
    /// restored solver reports the step index it resumed at).
    /// Counting only — no physics arithmetic reads it.
    steps_taken: u64,
    manifolds: ManifoldCache,
    /// Warm-start impulses for terrain/mesh contact points
    /// (cycle 7), cleared by `run` like the manifold cache.
    collider_impulses: crate::colliders::ColliderImpulseCache,
    /// Per-body consecutive-motionless-substep counters (R7),
    /// keyed to the scene by `sleep_scene_key` so reusing a solver
    /// on another scene cannot carry counters across.
    sleep_counters: Vec<u32>,
    sleep_scene_key: Vec<(u64, String)>,
}

impl Default for RigidSolver {
    fn default() -> Self {
        Self::new(RigidSolverSettings::default())
    }
}

impl RigidSolver {
    pub fn new(settings: RigidSolverSettings) -> Self {
        Self {
            settings,
            accumulator_s: 0.0,
            steps_taken: 0,
            manifolds: ManifoldCache::new(),
            collider_impulses: crate::colliders::ColliderImpulseCache::new(),
            sleep_counters: Vec::new(),
            sleep_scene_key: Vec::new(),
        }
    }

    /// Persistent manifold points currently cached (touching pairs
    /// from the last substep). Diagnostic: a resting box on a plane
    /// holds four.
    pub fn manifold_point_count(&self) -> usize {
        self.manifolds.point_count()
    }

    /// Substeps taken since construction or the last `run` reset
    /// (R9 snapshot step index).
    pub fn steps_taken(&self) -> u64 {
        self.steps_taken
    }

    /// `advance` accumulator remainder [s] (R9 snapshot state).
    pub fn accumulator_s(&self) -> f64 {
        self.accumulator_s
    }

    // --- R9 snapshot access (crate-internal; see `snapshot`) ---
    pub(crate) fn snapshot_parts(
        &self,
    ) -> (
        &ManifoldCache,
        &crate::colliders::ColliderImpulseCache,
        &[u32],
        &[(u64, String)],
    ) {
        (
            &self.manifolds,
            &self.collider_impulses,
            &self.sleep_counters,
            &self.sleep_scene_key,
        )
    }

    pub(crate) fn restore_parts(
        &mut self,
        accumulator_s: f64,
        steps_taken: u64,
        manifolds: ManifoldCache,
        collider_impulses: crate::colliders::ColliderImpulseCache,
        sleep_counters: Vec<u32>,
        sleep_scene_key: Vec<(u64, String)>,
    ) {
        self.accumulator_s = accumulator_s;
        self.steps_taken = steps_taken;
        self.manifolds = manifolds;
        self.collider_impulses = collider_impulses;
        self.sleep_counters = sleep_counters;
        self.sleep_scene_key = sleep_scene_key;
    }

    /// Runs `scene.steps` fixed substeps of `scene.dt_s`, mutating the
    /// scene bodies to the final state, and reports what happened.
    pub fn run(&mut self, scene: &mut RigidScene) -> Result<RigidRunReport, RigidError> {
        self.settings.validate()?;
        self.steps_taken = 0;
        self.manifolds.clear();
        self.collider_impulses.clear();
        self.sleep_counters.clear();
        self.sleep_scene_key.clear();
        // Break state is runtime state: a fresh run starts with
        // every joint intact, so re-running the same scene object
        // is bit-identical to the first run.
        for joint in &mut scene.joints {
            joint.reset_runtime();
        }
        // Collider-spawn deep overlap (refresh cycle 8),
        // measured at the spawn state before any substep moves
        // a body: a dynamic body spawned inside the terrain or
        // a static mesh is ejected by the clamp along the
        // shortest exit with only the generic clamp label
        // (cycle-7 hunt). Name body/collider/depth/remedy
        // beside the result, same wording as preflight.
        let spawn_overlap_warnings: Vec<String> =
            crate::colliders::collider_spawn_overlaps(scene)
                .iter()
                .map(|overlap| overlap.warning())
                .collect();
        let initial_energy_j = total_energy_j(scene);
        let initial_joint_errors: Vec<(String, f64, f64)> = scene
            .joints
            .iter()
            .map(|joint| {
                let (linear_m, angular_rad) = joint.constraint_error(&scene.bodies);
                (joint.name.clone(), linear_m, angular_rad)
            })
            .collect();
        let mut max_contact_points = 0;
        let mut largest_coupled_group_points = 0;
        let mut coupled_solve_max_residual = 0.0_f64;
        let mut coupled_fallback_aligned_points = 0_usize;
        let mut coupled_partial_selected_points = 0_usize;
        let mut max_candidate_pairs = 0;
        let mut max_penetration_m = 0.0_f64;
        let mut total_ccd_hits = 0usize;
        let mut total_ccd_truncated = 0usize;
        let mut total_collider_contacts = 0usize;
        let mut max_coupling_rounds = 0usize;
        let mut max_coupling_residual_m_s = 0.0_f64;
        let mut coupling_degraded_substeps = 0usize;
        for step_index in 0..scene.steps {
            let step = self.step(scene)?;
            max_contact_points = max_contact_points.max(step.contact_points);
            largest_coupled_group_points =
                largest_coupled_group_points.max(step.largest_coupled_group_points);
            coupled_solve_max_residual =
                coupled_solve_max_residual.max(step.coupled_solve_max_residual);
            if step.coupled_fallback_aligned_points > coupled_fallback_aligned_points {
                coupled_fallback_aligned_points = step.coupled_fallback_aligned_points;
                coupled_partial_selected_points = step.coupled_partial_selected_points;
            }
            max_candidate_pairs = max_candidate_pairs.max(step.candidate_pairs);
            max_penetration_m = max_penetration_m.max(step.max_penetration_m);
            total_ccd_hits += step.ccd_hits;
            total_ccd_truncated += step.ccd_truncated_substeps;
            total_collider_contacts += step.static_collider_contacts;
            max_coupling_rounds = max_coupling_rounds.max(step.collider_coupling_rounds);
            max_coupling_residual_m_s =
                max_coupling_residual_m_s.max(step.collider_coupling_residual_m_s);
            if step.collider_coupling_degraded {
                coupling_degraded_substeps += 1;
            }
            // A state that overflowed f64 would serialize as JSON
            // nulls beside a success label. Refuse by name instead:
            // no finite result exists for these inputs.
            for body in &scene.bodies {
                if !body.position_m.is_finite()
                    || !body.velocity_m_s.is_finite()
                    || !body.angular_velocity_rad_s.is_finite()
                {
                    return Err(RigidError::NonFiniteState {
                        name: body.name.clone(),
                        step: step_index + 1,
                        position_m: body.position_m.to_array(),
                        velocity_m_s: body.velocity_m_s.to_array(),
                    });
                }
            }
        }
        let mut warnings = spawn_overlap_warnings;
        // Deep-overlap push-out is an energy source: a crate spawned
        // 10 m inside the ground plane was launched to 621 m at
        // 626 m/s with no label saying so (adversarial cycle 4).
        // Penetration past the smallest bounded body's smallest
        // dimension cannot be a resting contact; name it.
        let smallest_dimension_m = scene
            .bodies
            .iter()
            .filter_map(|b| match b.shape {
                RigidShape::Sphere { radius_m, .. } => Some(2.0 * radius_m),
                RigidShape::Box { half_extents_m, .. } => {
                    Some(2.0 * half_extents_m.iter().copied().fold(f64::INFINITY, f64::min))
                }
                RigidShape::Capsule { radius_m, .. } => Some(2.0 * radius_m),
                RigidShape::Plane { .. } => None,
            })
            .fold(f64::INFINITY, f64::min);
        // A joint that starts far from satisfied is projected
        // together by the position solve, which injects energy
        // the initial conditions do not contain (the joint
        // analogue of deep overlap). Name it past a small
        // tolerance; a well-posed scene starts satisfied.
        for (name, linear_m, angular_rad) in &initial_joint_errors {
            if *linear_m > JOINT_INITIAL_ERROR_WARN_M || *angular_rad > JOINT_INITIAL_ERROR_WARN_RAD
            {
                warnings.push(format!(
                    "joint '{name}' starts {linear_m:.3} m / {angular_rad:.3} rad from \
                     satisfied; the position solve projects it together and injects \
                     energy the initial conditions do not contain. Spawn jointed \
                     bodies at their anchors"
                ));
            }
        }
        if max_penetration_m > smallest_dimension_m {
            // Wording measured in cycle 5: this also fires when the
            // penetration *developed* during the solve (an extreme
            // mass-ratio stack crushes the light body through the
            // ground from a clean spawn), so it must not assert a
            // spawn overlap as the cause.
            warnings.push(format!(
                "deep overlap: max penetration {max_penetration_m:.3} m exceeds the smallest \
                 body dimension {smallest_dimension_m:.3} m; penetration that deep cannot \
                 be a resting contact, and the position solve's push-out injects energy \
                 the initial conditions do not contain, so final positions and velocities \
                 are an artefact, not dynamics. Check for bodies spawned inside each \
                 other and for extreme dynamic mass ratios"
            ));
        }
        // Extreme dynamic mass ratio (adversarial cycles 4-5,
        // contact-solve fixes cycles 6-7): the per-manifold
        // Gauss-Seidel solve crushed/ejected the light body past
        // ~70:1; the coupled solve now holds the measured
        // aligned stack at rest for 600 steps to 10^7:1 (the
        // cycle-6 several-hundred-step ejection was the
        // positional stick cancelling the position-normal
        // correction's own tangential anchor motion, fixed in
        // cycle 7). The warning stays at 50:1 inclusive: face
        // clipping and the positional stick cone/beta fix
        // (cycle 8) now hold the measured yawed (5 degrees,
        // to 1000:1) and pitched-heavy (1 degree, every ratio
        // 10:1..1000:1; 3 degrees at 10/50:1) stacks at rest
        // for 600 steps, and the iterative coupled solve
        // (cycle 8) holds single islands on a selected support
        // subset (cycle 10 decimation + load selection past
        // 256 subset points, island size no longer a gate),
        // and the coupled-friction diagonal regularisation
        // (cycle 9) holds the pitched-light and yaw+pitch
        // stacks at rest,
        // but sliding heavy-on-light geometries squirt
        // the light body out with deep transient penetration
        // (measured cycle 8; energy still decreases, so it is
        // labelled, not fixed here), a support subset past
        // the 256-point bound is only partially coupled
        // (labelled; measured cycle 10 to degrade a layered
        // heavy-over-light pile at 100:1 and collapse taller
        // towers), and other geometries/impacts at extreme
        // ratios are unmeasured. No ratio threshold separates measured-safe
        // from measured-unsafe, so the threshold is a naming
        // line, not a safety boundary below it, and the text
        // says so. Static bodies are infinite mass by design
        // and do not count.
        let dynamic: Vec<&RigidBody> = scene
            .bodies
            .iter()
            .filter(|b| b.state == BodyState::Dynamic && b.mass_kg > 0.0)
            .collect();
        if let (Some(lightest), Some(heaviest)) = (
            dynamic
                .iter()
                .min_by(|a, b| a.mass_kg.total_cmp(&b.mass_kg)),
            dynamic
                .iter()
                .max_by(|a, b| a.mass_kg.total_cmp(&b.mass_kg)),
        ) {
            let ratio = heaviest.mass_kg / lightest.mass_kg;
            if ratio >= blackbird_core::scene::RIGID_MASS_RATIO_WARNING {
                warnings.push(format!(
                    "extreme mass ratio {ratio:.3e}:1 ('{}' {} kg, '{}' {} kg), at or past \
                     the {}:1 warning threshold: the coupled contact solve is measured \
                     to hold an aligned equal-box stack at rest for 600 steps to \
                     10^7:1 and yawed/pitched-heavy equal-box stacks at rest \
                     for 600 steps (5-degree yaw to 1000:1, 1-degree pitch at \
                     every measured ratio 10:1..1000:1, pitched-light and \
                     yaw+pitch stacks at 10:1/50:1), but a support \
                     subset past the {ITERATIVE_ALIGNED_MAX_POINTS}-point \
                     iterative coupled bound is only partially coupled \
                     (decimated/load-selected, labelled with counts; \
                     measured cycle 10 to degrade a layered \
                     heavy-over-light 4x4x4 pile at 100:1 to ~0.05 m \
                     displacement and collapse a 96-box 100:1 tower), \
                     and sliding \
                     heavy-on-light contact is measured (cycle 10) to squirt the \
                     light body backward metres at 10^4:1 with 0.017-0.042 m \
                     transient penetration at 10:1..10^4:1 while energy \
                     decreases and both bodies rest, a pitched-interface \
                     tower tips about its ground edge, a tilted-gravity stack \
                     shears, and alternating-yaw towers past the 256-point \
                     support bound rest only under labelled partial selection \
                     (33/48 boxes measured, degrading at 64), so treat contact \
                     motion between them as unproven, not dynamics; the threshold \
                     is a naming line, not a safety boundary below it",
                    lightest.name,
                    lightest.mass_kg,
                    heaviest.name,
                    heaviest.mass_kg,
                    blackbird_core::scene::RIGID_MASS_RATIO_WARNING
                ));
            }
        }
        // Coupled-cap partial-selection label (refresh cycles
        // 7-8 fallback, cycle 10 selection): a support subset
        // past the iterative bound used to flip its whole
        // island to per-manifold Gauss-Seidel, measured to
        // collapse towers one box past the bound. Since cycle
        // 10 the lowest support manifolds up to the bound are
        // coupled-solved and the remainder keep the
        // per-manifold solve; name both counts beside the
        // result instead of letting it read as a fully coupled
        // island. Disconnected stacks never trip this: the
        // bound is per island, not per scene. Island size
        // alone no longer trips a label: lateral manifolds are
        // per-manifold in every iterative island, and the
        // coupled work is bounded by the selected subset.
        if coupled_fallback_aligned_points > 0 {
            warnings.push(format!(
                "coupled contact cap exceeded: a support-aligned contact subset of \
                 {coupled_fallback_aligned_points} points passes the \
                 {ITERATIVE_ALIGNED_MAX_POINTS}-point iterative coupled bound, so only \
                 its {coupled_partial_selected_points} most-loaded points were \
                 coupled-solved and the remainder kept the per-manifold \
                 Gauss-Seidel solve; support propagation through the unselected \
                 part converges slowly and a heavy body can crush a light one at \
                 extreme mass ratios there. Split the island or bring the masses \
                 closer"
            ));
        }
        // Iterative coupled residual label (refresh cycle 8): an
        // island past the dense cap is solved iteratively to a
        // stated tolerance under named iteration/work caps; if a
        // cap bound the solve, the measured residual is named
        // beside the result instead of passing as converged.
        if coupled_solve_max_residual > COUPLED_SOLVE_RESIDUAL_WARN {
            warnings.push(format!(
                "iterative coupled contact solve did not fully converge: measured \
                 residual {coupled_solve_max_residual:.3e} (m/s in the velocity \
                 solve, m in the position solve), past the \
                 {COUPLED_SOLVE_RESIDUAL_WARN:.0e} label threshold, so contact \
                 motion in the largest island ({largest_coupled_group_points} \
                 points) carries that much unresolved normal velocity or \
                 penetration per solve pass; split the island, bring the masses \
                 closer, or use a smaller dt"
            ));
        }
        // Energy growth is the measured signature of push-out
        // injection: with no kinematic body doing work, total
        // mechanical energy (kinetic + gravity potential, the
        // report's own numbers) cannot grow in a dissipative contact
        // solve. The cycle-5 mass-ratio sweep grew it 2x-9x while
        // ejecting bodies. 1% of |initial| is far above resting-
        // contact drift and far below those artefacts.
        let final_energy_j = total_energy_j(scene);
        if !initial_energy_j.is_finite() || !final_energy_j.is_finite() {
            return Err(RigidError::NonFiniteEnergy {
                initial_energy_j,
                final_energy_j,
            });
        }
        let has_kinematic = scene.bodies.iter().any(|b| b.state == BodyState::Kinematic);
        if !has_kinematic
            && final_energy_j > initial_energy_j + 0.01 * initial_energy_j.abs().max(1.0)
        {
            warnings.push(format!(
                "energy grew from {initial_energy_j:.3} J to {final_energy_j:.3} J with no \
                 kinematic body doing work: a dissipative contact solve cannot create \
                 mechanical energy, so the excess is push-out injection and the final \
                 positions/velocities are partly a solver artefact, not dynamics"
            ));
        }
        if self.settings.ccd_enabled || scene.ccd_enabled {
            warnings.push(
                "CCD enabled (R8 + cycles 7/9/10): body pairs and box/capsule/sphere-vs-terrain/mesh sweep their full rigid motion (dynamic-vs-dynamic and rotation included) with remainder re-sweep up to the stated hit bound; a body sliding/separating out of an existing collider contact is swept toward the obstacle ahead (the contact being left is excluded from the sweep), but a part of the shape rotating into that same surface later in the substep, and motion out of a touching body pair, are left to the contact solve and clamp"
                    .to_string(),
            );
            if total_ccd_truncated > 0 {
                warnings.push(format!(
                    "CCD hit bound truncated the remainder re-sweep in {total_ccd_truncated} substep(s): the rest of those substeps integrated unswept, so tunnelling there is possible; use a smaller dt"
                ));
            }
        }
        if coupling_degraded_substeps > 0 {
            warnings.push(format!(
                "manifold/collider coupling rounds hit their bound in {coupling_degraded_substeps} substep(s): support propagation from the terrain/mesh through the manifold stack stopped at {} rounds / the point-round work budget with approaching-velocity residual up to {max_coupling_residual_m_s:.3e} m/s, past the {:.0e} m/s tolerance, so the stack rests with that much unresolved sink velocity per substep (measured: a 16-crate terrain stack rests ~22 mm sunk); split the stack, add a ground plane body, or use a smaller dt",
                crate::colliders::MAX_COLLIDER_COUPLING_ROUNDS,
                crate::colliders::COLLIDER_COUPLING_RESIDUAL_TOLERANCE_M_S
            ));
        }
        if scene.terrain.is_some() || !scene.static_meshes.is_empty() {
            warnings.push(
                "static collider contact (R8 terrain/mesh, cycle 7 points, cycle 9 persistent manifold, cycle 10 vertex-in-face): contact points keyed by body/collider/feature with coupled Coulomb friction and torque, warm-started across substeps, per-point positional correction; a collider vertex/node inside a box face or within a capsule radius of its core segment is detected by a bounded candidate scan (past the scan cap on a dense collider it can be missed), while an edge-edge crossing with no vertex inside and corners clear is still missed; rolling resistance beyond contact friction is not modelled"
                    .to_string(),
            );
        }
        Ok(RigidRunReport {
            label: "rigid-body XPBD evolution (R3+R5 persistent manifolds, R6 joints): \
                    final body states after fixed-dt substeps; no aero coefficients are \
                    computed by this solver"
                .to_string(),
            steps: scene.steps,
            dt_s: scene.dt_s,
            simulated_time_s: scene.dt_s * scene.steps as f64,
            gravity_m_s2: scene.gravity_m_s2.to_array(),
            max_contact_points,
            max_candidate_pairs,
            max_penetration_m,
            largest_coupled_group_points,
            coupled_solve_max_residual,
            coupled_fallback_aligned_points,
            coupled_partial_selected_points,
            initial_energy_j,
            final_energy_j,
            warnings,
            bodies: scene.bodies.iter().map(body_summary).collect(),
            sleeping_bodies: scene
                .bodies
                .iter()
                .filter(|b| b.state == BodyState::Sleeping)
                .count(),
            ccd_hits: total_ccd_hits,
            static_collider_contacts: total_collider_contacts,
            ccd_truncated_substeps: total_ccd_truncated,
            max_collider_coupling_rounds: if max_coupling_rounds > 1 {
                max_coupling_rounds
            } else {
                0
            },
            max_collider_coupling_residual_m_s: max_coupling_residual_m_s,
            collider_coupling_degraded_substeps: coupling_degraded_substeps,
            joints: scene
                .joints
                .iter()
                .map(|joint| RigidJointSummary {
                    name: joint.name.clone(),
                    kind: joint.kind.name().to_string(),
                    broken: joint.broken,
                    force_n: joint.last_force_n,
                    torque_nm: joint.last_torque_nm,
                    plastic_offset_m: joint.plastic_offset_m(),
                    plastic_angle_offset_rad: joint.plastic_angle_offset_rad,
                })
                .collect(),
        })
    }

    /// Advances by a frame time in whole fixed substeps of
    /// `scene.dt_s`, carrying the remainder in the accumulator. If the
    /// frame needs more than `max_substeps` substeps, the excess time
    /// is reported lost in the returned warning.
    pub fn advance(
        &mut self,
        scene: &mut RigidScene,
        frame_dt_s: f64,
    ) -> Result<AdvanceReport, RigidError> {
        Ok(self.advance_observed(scene, frame_dt_s, &mut |_, _| {})?.0)
    }

    /// [`RigidSolver::advance`] with a hook called before each
    /// substep with the solver and scene in their pre-substep
    /// state (R9: the live tier's snapshot ring records one state
    /// per substep, so step-back granularity is one substep even
    /// when a frame takes several). The hook cannot mutate the
    /// solve. At the hook, `accumulator_s` is the exact pending
    /// time (frame remainder plus substeps of this frame not yet
    /// taken), so a snapshot taken there restores and continues
    /// with `advance(0.0)`; the remainder after the call is
    /// bit-identical to the pre-R9 bulk subtraction. One labelled
    /// edge: if the frame wanted more than `max_substeps`, the
    /// resumed call gets a fresh substep cap, so it may take
    /// substeps the original call would have reported lost.
    pub fn advance_observed<F: FnMut(&Self, &RigidScene)>(
        &mut self,
        scene: &mut RigidScene,
        frame_dt_s: f64,
        before_substep: &mut F,
    ) -> Result<(AdvanceReport, Option<StepReport>), RigidError> {
        self.settings.validate()?;
        if !frame_dt_s.is_finite() || frame_dt_s < 0.0 {
            return Err(RigidError::BadTimeStep { dt_s: frame_dt_s });
        }
        scene.validate()?;
        self.accumulator_s += frame_dt_s;
        let accumulated_s = self.accumulator_s;
        let wanted = (self.accumulator_s / scene.dt_s).floor() as u32;
        let substeps = wanted.min(self.settings.max_substeps);
        let mut last_step = None;
        for index in 0..substeps {
            // Pending time at this substep, recomputed from the
            // frame total (not cumulative subtraction) so the
            // final remainder below is the exact bulk result.
            self.accumulator_s = accumulated_s - index as f64 * scene.dt_s;
            before_substep(self, scene);
            last_step = Some(self.step(scene)?);
        }
        let simulated_dt_s = substeps as f64 * scene.dt_s;
        self.accumulator_s = accumulated_s - simulated_dt_s;
        let mut lost_dt_s = 0.0;
        let mut warning = None;
        if wanted > self.settings.max_substeps {
            // Everything still accumulated beyond one substep is lost;
            // keep only the sub-step remainder so the solver does not
            // spiral trying to catch up.
            lost_dt_s = (self.accumulator_s - scene.dt_s).max(0.0);
            self.accumulator_s -= lost_dt_s;
            warning = Some(format!(
                "rigid solver lost {lost_dt_s:.6} s of simulated time: frame needed \
                 {wanted} substeps of {} s but max_substeps is {}; the scene is now \
                 behind real time by that amount",
                scene.dt_s, self.settings.max_substeps
            ));
        }
        Ok((
            AdvanceReport {
                substeps,
                simulated_dt_s,
                lost_dt_s,
                warning,
            },
            last_step,
        ))
    }

    /// One fixed substep of `scene.dt_s`. See the module docs for the
    /// phase order.
    pub fn step(&mut self, scene: &mut RigidScene) -> Result<StepReport, RigidError> {
        self.settings.validate()?;
        prepare(scene)?;
        let dt = scene.dt_s;
        let iterations = scene.iteration_settings.resolve()?;
        let velocity_iterations = iterations.velocity_iterations.max(0);
        let projection_iterations = iterations.projection_iterations.max(0);
        let position_iterations = iterations.position_iterations.max(0);

        // Previous transforms, for the static-friction stick
        // displacement.
        let prev_positions: Vec<DVec3> = scene.bodies.iter().map(|b| b.position_m).collect();
        let prev_rotations: Vec<DQuat> = scene.bodies.iter().map(|b| b.rotation).collect();

        integrate_forces(scene, &self.settings, dt);
        let (fresh, candidate_pairs) = detect_contacts(scene, &self.settings, dt)?;
        let mut manifolds = self
            .manifolds
            .merge(scene_fingerprint(&scene.bodies), dt, fresh);
        // R7 wake: a sleeping island closed on by an awake
        // contact neighbour, dragged by a joint, touched by a
        // moving kinematic body, or left unsupported
        // under gravity wakes whole before the solve, so the
        // impact that woke it is solved with it awake.
        if self.settings.sleep_enabled {
            self.wake_sleeping_islands(scene, &manifolds);
        }
        let max_penetration_m = manifolds
            .iter()
            .flat_map(|m| &m.points)
            .map(|point| point.penetration_m)
            .fold(0.0_f64, f64::max);
        let contact_points: usize = manifolds.iter().map(|m| m.points.len()).sum();
        // Coupled groups (refresh cycle 7): the coupled mass
        // matrix is exactly block-diagonal over groups of
        // manifolds connected through dynamic bodies — static,
        // kinematic and sleeping bodies have zero inverse mass,
        // so manifolds sharing only such a body (two stacks on
        // one ground plane) do not couple at all. The point caps
        // therefore apply per group, not to the scene total: a
        // scene of many small stacks gets the coupled solve in
        // every stack however many points it has in total, and
        // only a single connected island past the iterative cap
        // falls back to per-manifold Gauss-Seidel. This is exact, not an
        // approximation: per-group minimum-norm solutions are
        // the blocks of the global minimum-norm solution.
        let coupled_groups = coupled_contact_groups(scene, &manifolds);
        let largest_coupled_group_points = coupled_groups
            .iter()
            .map(|group| group.points)
            .max()
            .unwrap_or(0);
        // Largest measured iterative-solve residual this substep
        // (refresh cycle 8); stays 0 when every island fits the
        // dense cap.
        let mut coupled_solve_max_residual = 0.0_f64;
        // Support subset per group (refresh cycles 8-9):
        // past the dense cap the iterative coupled solve covers
        // only manifolds whose normal lies within the friction
        // angle of gravity (|cos| > ITERATIVE_SUPPORT_MIN_COS,
        // so diagonal edge-contact normals stay lateral) — the stack support-propagation system
        // whose Gauss-Seidel failure collapses towers — while
        // lateral manifolds keep the per-manifold solve. Exact
        // coupled solving of a whole pile, lateral contacts
        // included, disperses it (measured iterative whole-pile
        // on a 27-box pile: displacement 0.12 m in 30 steps and
        // growing, where the per-manifold fallback rests it at
        // 0.0025 m in 300 steps, cycle 7): the lateral system is
        // over-constrained and its exact solution torques boxes
        // apart, while the per-manifold sweep dissipates it.
        // The subsets still couple through the bodies across the
        // velocity/projection/position passes. Dense-cap groups
        // are untouched (whole group coupled, as measured in
        // cycles 6-7). Zero gravity: everything is aligned.
        let gravity_hat = if scene.gravity_m_s2.length() > 0.0 {
            scene.gravity_m_s2.normalize()
        } else {
            DVec3::ZERO
        };
        let aligned_manifolds: Vec<Vec<usize>> = coupled_groups
            .iter()
            .map(|group| {
                if group.points <= GLOBAL_CONTACT_SOLVE_MAX_POINTS {
                    return group.manifolds.clone();
                }
                group
                    .manifolds
                    .iter()
                    .copied()
                    .filter(|&index| {
                        gravity_hat == DVec3::ZERO
                            || manifolds[index]
                                .points
                                .first()
                                .is_none_or(|point| point.normal.dot(gravity_hat).abs() > ITERATIVE_SUPPORT_MIN_COS)
                    })
                    .collect()
            })
            .collect();
        // Support-subset selection past the bound (refresh
        // cycle 10): the subset cap used to clear the whole
        // subset, flipping the island to the per-manifold
        // fallback — a cliff, measured: an alternating-yaw
        // tower rests at 32 boxes (252 subset points) and
        // collapses at 33 (260), and a 64-box aligned tower
        // whose subset fluctuated 256 -> 259 points as extra
        // manifolds appeared collapsed the same way. The
        // coupled work is bounded by the selected subset, not
        // by the island, so past the bound support manifolds
        // are selected by carried load (warm normal impulse,
        // then centroid height along -gravity, then manifold
        // index) up to
        // ITERATIVE_ALIGNED_MAX_POINTS and the remainder keep
        // the per-manifold solve with the lateral manifolds:
        // support propagation from the ground — where the
        // accumulated load and the crush risk live — stays
        // coupled, and the degradation is partial and
        // labelled with both counts in the run report, never
        // a silent all-or-nothing flip. Island size alone no
        // longer gates the iterative solve either (a wide flat
        // pile's island passes 512 points on lateral contacts
        // while its support subset fits the bound); the
        // per-manifold lateral work it already paid under the
        // fallback is unchanged, and the coupled work stays
        // bounded by the subset and work caps.
        let mut coupled_fallback_aligned_points = 0_usize;
        let mut coupled_partial_selected_points = 0_usize;
        let mut selections: Vec<SupportSelection> = Vec::with_capacity(coupled_groups.len());
        for (group, aligned) in coupled_groups.iter().zip(&aligned_manifolds) {
            let aligned_points: usize = aligned
                .iter()
                .map(|&index| manifolds[index].points.len())
                .sum();
            if group.points <= GLOBAL_CONTACT_SOLVE_MAX_POINTS
                || aligned_points <= ITERATIVE_ALIGNED_MAX_POINTS
            {
                selections.push(SupportSelection {
                    manifolds: aligned.clone(),
                    refs: global_point_refs(&manifolds, aligned),
                });
                continue;
            }
            // First decimate each support manifold to at most
            // four spread points: a yawed interface carries
            // eight points and an aligned pile interface up to
            // eight, so coverage of every interface usually
            // fits the bound where whole-manifold selection
            // would leave a per-manifold chain at the top of a
            // tower (measured: alternating-yaw h=48 still
            // collapsed under whole-manifold selection, its
            // unselected top 16 interfaces forming exactly the
            // fallback tower that collapses at h=17). Only if
            // the decimated subset still passes the bound are
            // whole (decimated) manifolds selected by load.
            let decimated: Vec<(usize, Vec<usize>)> = aligned
                .iter()
                .map(|&index| {
                    (
                        index,
                        decimate_manifold_points(scene, &manifolds[index], 4),
                    )
                })
                .collect();
            let decimated_points: usize =
                decimated.iter().map(|(_, points)| points.len()).sum();
            let chosen: Vec<(usize, Vec<usize>)> =
                if decimated_points <= ITERATIVE_ALIGNED_MAX_POINTS {
                    decimated
                } else {
                    let height = |index: usize| -> f64 {
                        let manifold = &manifolds[index];
                        if manifold.points.is_empty() || gravity_hat == DVec3::ZERO {
                            return 0.0;
                        }
                        let centroid: DVec3 = manifold
                            .points
                            .iter()
                            .map(|point| {
                                (point_a(scene, point) + point_b(scene, point)) * 0.5
                            })
                            .sum::<DVec3>()
                            / manifold.points.len() as f64;
                        centroid.dot(-gravity_hat)
                    };
                    // Rank by carried load first, height second:
                    // as a tower settles, speculative diagonal
                    // manifolds appear between near neighbours
                    // and a height-only ranking lets those
                    // unloaded manifolds displace real
                    // load-bearing interfaces from the
                    // selection, breaking the coupled chain
                    // (measured: a 65-box tower's subset grew
                    // 260 -> 307 points by step 3 and the
                    // height-selected island drifted and
                    // collapsed). The warm-started normal
                    // impulse identifies the interfaces actually
                    // carrying the stack; at spawn every impulse
                    // is zero and the height order selects the
                    // bottom interfaces, which is where the
                    // load then is.
                    let load = |index: usize| -> f64 {
                        manifolds[index]
                            .points
                            .iter()
                            .map(|point| point.normal_impulse.max(0.0))
                            .sum()
                    };
                    let mut ranked: Vec<(usize, Vec<usize>)> = decimated;
                    ranked.sort_by(|a, b| {
                        load(b.0)
                            .total_cmp(&load(a.0))
                            .then_with(|| height(a.0).total_cmp(&height(b.0)))
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    let mut selected: Vec<(usize, Vec<usize>)> = Vec::new();
                    let mut selected_points = 0_usize;
                    for (index, points) in ranked {
                        if selected_points + points.len() <= ITERATIVE_ALIGNED_MAX_POINTS {
                            selected_points += points.len();
                            selected.push((index, points));
                        }
                    }
                    selected
                };
            // Group manifold order for the variable list, like
            // the untruncated path.
            let mut chosen = chosen;
            chosen.sort_by_key(|(index, _)| *index);
            let mut refs: Vec<GlobalPointRef> = Vec::new();
            let mut selected_manifolds: Vec<usize> = Vec::new();
            for (index, points) in &chosen {
                selected_manifolds.push(*index);
                for &point in points {
                    refs.push(GlobalPointRef {
                        manifold: *index,
                        point,
                    });
                }
            }
            if aligned_points > coupled_fallback_aligned_points {
                coupled_fallback_aligned_points = aligned_points;
                coupled_partial_selected_points = refs.len();
            }
            selections.push(SupportSelection {
                manifolds: selected_manifolds,
                refs,
            });
        }
        let lateral_manifolds: Vec<Vec<usize>> = coupled_groups
            .iter()
            .zip(&selections)
            .map(|(group, selection)| {
                group
                    .manifolds
                    .iter()
                    .copied()
                    .filter(|index| !selection.manifolds.contains(index))
                    .collect()
            })
            .collect();

        // Warm start: re-apply last substep's accumulated velocity
        // impulses. A phase with zero iterations neither applies
        // nor carries its impulses (the count is honoured
        // literally). Positional impulses always start from zero
        // (see `manifold`).
        for manifold in &mut manifolds {
            for point in &mut manifold.points {
                if velocity_iterations + projection_iterations > 0 {
                    apply_warm_start_velocity(scene, point, velocity_iterations > 0);
                } else {
                    point.normal_impulse = 0.0;
                    point.tangent_impulse = DVec3::ZERO;
                }
                if velocity_iterations == 0 {
                    point.tangent_impulse = DVec3::ZERO;
                }
                if position_iterations == 0 {
                    point.positional_normal_impulse = 0.0;
                    point.positional_tangent_impulse = DVec3::ZERO;
                }
            }
        }

        // Velocity solve (restitution + friction cone), then
        // projection passes (normal target only). A coupled
        // group's normal impulses are solved as one LCP per pass
        // (dense algebra at or below the dense cap, iterative
        // matrix-free algebra past it up to the iterative cap;
        // see `CoupledSystem`): support propagation through a
        // stack is then exact in one pass at any mass ratio,
        // where Gauss-Seidel across manifolds converges like
        // `ratio / (ratio + 1)` per sweep and a heavy body
        // crushes a light one through the ground past ~100:1
        // (measured, refresh cycle 6). A group past the iterative
        // cap keeps the per-manifold block solve, labelled in
        // the run report.
        let phase = solve_velocity_phase(VelocityPhase {
                scene,
                manifolds: &mut manifolds,
                coupled_groups: &coupled_groups,
                selections: &selections,
                lateral_manifolds: &lateral_manifolds,
                settings: &self.settings,
                velocity_iterations,
                projection_iterations,
                dt,
                collider_impulses: &mut self.collider_impulses,
            });
        coupled_solve_max_residual =
            coupled_solve_max_residual.max(phase.coupled_solve_max_residual);
        let mut static_collider_contacts = phase.static_collider_contacts;

        // CCD pass (opt-in): swept segments with remainder
        // re-sweep; the pass integrates the whole substep itself
        // (fractions zero). Off: fractions are all 1 and the
        // substep is exactly the R7 substep.
        let (fractions, ccd_hits, ccd_truncated_substeps) =
            if self.settings.ccd_enabled || scene.ccd_enabled {
                crate::colliders::ccd_advance(scene, &self.settings, dt)?
            } else {
                (vec![1.0; scene.bodies.len()], 0, 0)
            };
        integrate_positions(scene, dt, &fractions);
        // Predicted pose (post-integration, pre-correction): the
        // static-friction stick cancels the tangential anchor
        // drift between the previous pose and this one — the
        // predict drift — and nothing else. Measuring the stick
        // displacement against the live pose instead makes it
        // cancel the tangential anchor motion the position-normal
        // correction itself just applied (untilting a stacked box
        // moves its corner anchors tangentially), so the two
        // projections fight: the normal pass untilts, the stick
        // pass re-tilts, the retained normal translation ratchets
        // the centres up, and tilt grows ~9% per substep at
        // 100:1 until the light body ejects (measured, refresh
        // cycle 7; with the stick disabled the same stack rests
        // to 1e-7 rad at every ratio, and with the predict-drift
        // target it rests with the stick on). The target is
        // therefore fixed before the position passes and the
        // stick solve is idempotent across passes.
        let predicted_positions: Vec<DVec3> =
            scene.bodies.iter().map(|b| b.position_m).collect();
        let predicted_rotations: Vec<DQuat> = scene.bodies.iter().map(|b| b.rotation).collect();
        let stick_poses = StickPoses {
            prev_positions: &prev_positions,
            prev_rotations: &prev_rotations,
            predicted_positions: &predicted_positions,
            predicted_rotations: &predicted_rotations,
        };
        // R8 static-collider clamp after integration (no-op with
        // no terrain/meshes), and again after the position solve
        // below so manifold push-out cannot leave a body inside
        // the terrain.
        static_collider_contacts +=
            crate::colliders::apply_static_collider_clamp(scene, &self.settings);

        // Split-impulse position solve: XPBD positional correction
        // with gap feedback, applied to positions only. Anchor
        // gaps are recomputed at the integrated pose, so the
        // correction sees the penetration the integration created.
        // Joints (R6) project in the same iterations, after the
        // contact sweeps, so the final pass ends joint-satisfied;
        // unlike contact push-out, the joint correction carries
        // the XPBD velocity update (see `joint` module docs).
        // Zero position iterations disables both, literally.
        for joint in &mut scene.joints {
            joint.begin_substep();
        }
        for pass in 0..position_iterations {
            for (group_index, group) in coupled_groups.iter().enumerate() {
                if !selections[group_index].manifolds.is_empty() {
                    let iterative = group.points > GLOBAL_CONTACT_SOLVE_MAX_POINTS;
                    // Coupled positional correction: closing the
                    // top interface of a heavy-on-light stack must
                    // move the heavy body, not squeeze the light
                    // body through the ground interface — the
                    // per-point sweep moves almost only the light
                    // body (its inverse mass dominates), so the
                    // heavy body's sink recovers over O(mass
                    // ratio) substeps. The global LCP distributes
                    // the correction by the exact coupled mass
                    // matrix instead.
                    let refs = &selections[group_index].refs;
                    coupled_solve_max_residual = coupled_solve_max_residual.max(
                        solve_global_position_normal(scene, &mut manifolds, refs, iterative),
                    );
                    for &index in &lateral_manifolds[group_index] {
                        for point in &mut manifolds[index].points {
                            solve_point_position_normal(scene, point);
                        }
                    }
                    // Decimation remainder points (cycle 10) get
                    // no positional correction of their own:
                    // per-point push-out at unselected corners
                    // fights the coupled correction at the
                    // selected corners of the same patch
                    // (measured: a 65-box aligned tower collapsed
                    // with it, rests at 0.025 m displacement
                    // without). Their penetration is bounded by
                    // the selected spread points of the patch
                    // and still reported in max_penetration_m.
                    let coupled_stick = group.points <= GLOBAL_STICK_MAX_POINTS
                        || (iterative
                            && pass + 1 == position_iterations
                            && refs.len() <= ITERATIVE_TANGENTIAL_MAX_POINTS);
                    if coupled_stick {
                        coupled_solve_max_residual = coupled_solve_max_residual.max(
                            solve_global_position_stick(
                                scene,
                                &mut manifolds,
                                refs,
                                &stick_poses,
                                &self.settings,
                                iterative,
                            ),
                        );
                    } else {
                        for &index in &group.manifolds {
                            for point in &mut manifolds[index].points {
                                solve_point_position_stick(
                                    scene,
                                    point,
                                    &stick_poses,
                                    &self.settings,
                                );
                            }
                        }
                    }
                } else {
                    for &index in &group.manifolds {
                        for point in &mut manifolds[index].points {
                            solve_point_position_normal(scene, point);
                        }
                    }
                    for &index in &group.manifolds {
                        for point in &mut manifolds[index].points {
                            solve_point_position_stick(scene, point, &stick_poses, &self.settings);
                        }
                    }
                }
            }
            let bodies = &mut scene.bodies;
            for joint in &mut scene.joints {
                joint.solve(bodies, dt);
            }
        }
        let mut joints_broken = 0;
        for joint in &mut scene.joints {
            if joint.finish_substep(&scene.bodies, dt) {
                joints_broken += 1;
            }
        }
        static_collider_contacts +=
            crate::colliders::apply_static_collider_clamp(scene, &self.settings);

        // R7 sleep: motionless supported islands sleep whole
        // after the stated delay (see `island`).
        if self.settings.sleep_enabled {
            self.sleep_motionless_islands(scene, &manifolds);
        }
        let sleeping_bodies = scene
            .bodies
            .iter()
            .filter(|b| b.state == BodyState::Sleeping)
            .count();

        self.manifolds.store(manifolds);
        self.steps_taken = self.steps_taken.saturating_add(1);
        Ok(StepReport {
            contact_points,
            largest_coupled_group_points,
            coupled_solve_max_residual,
            coupled_fallback_aligned_points,
            coupled_partial_selected_points,
            candidate_pairs,
            max_penetration_m,
            joints_broken,
            sleeping_bodies,
            ccd_hits,
            ccd_truncated_substeps,
            static_collider_contacts,
            collider_coupling_rounds: phase.coupling_rounds,
            collider_coupling_residual_m_s: phase.coupling_residual_m_s,
            collider_coupling_degraded: phase.coupling_degraded,
        })
    }
}

impl RigidSolver {
    /// R7 wake pass (see `island` module docs for the rules).
    fn wake_sleeping_islands(&mut self, scene: &mut RigidScene, manifolds: &[ContactManifold]) {
        let islands = constraint_islands(&scene.bodies, &scene.joints, manifolds);
        for island in &islands {
            if !island
                .iter()
                .any(|&i| scene.bodies[i].state == BodyState::Sleeping)
            {
                continue;
            }
            // Contact closing (refresh cycle 8): a manifold
            // directly between an awake dynamic body and a
            // sleeping member of this island whose contact
            // point closes past the jitter floor wakes the
            // island -- slow push and fast impact alike. See
            // SLEEP_WAKE_CONTACT_SPEED_M_S for why closing
            // speed, not neighbour speed, is the rule.
            let contact_closing = manifolds.iter().any(|m| {
                let (sleeping, awake) =
                    match (scene.bodies[m.a].state, scene.bodies[m.b].state) {
                        (BodyState::Sleeping, BodyState::Dynamic) => (m.a, m.b),
                        (BodyState::Dynamic, BodyState::Sleeping) => (m.b, m.a),
                        _ => return false,
                    };
                island.contains(&sleeping)
                    && island.contains(&awake)
                    && m.points
                        .iter()
                        .any(|point| point.pre_normal_velocity_m_s < -SLEEP_WAKE_CONTACT_SPEED_M_S)
            });
            let kinematic_motion = manifolds.iter().any(|m| {
                let touches = island.contains(&m.a) || island.contains(&m.b);
                let other = if island.contains(&m.a) { m.b } else { m.a };
                touches
                    && scene.bodies[other].state == BodyState::Kinematic
                    && (scene.bodies[other].velocity_m_s != DVec3::ZERO
                        || scene.bodies[other].angular_velocity_rad_s != DVec3::ZERO)
            }) || scene.joints.iter().any(|joint| {
                if joint.broken {
                    return false;
                }
                let touches = island.contains(&joint.a) || island.contains(&joint.b);
                let other = if island.contains(&joint.a) {
                    joint.b
                } else {
                    joint.a
                };
                touches
                    && scene.bodies[other].state == BodyState::Kinematic
                    && (scene.bodies[other].velocity_m_s != DVec3::ZERO
                        || scene.bodies[other].angular_velocity_rad_s != DVec3::ZERO)
            });
            // Jointed slow drag (adversarial cycle 7): an awake
            // dynamic member jointed to a sleeping member and
            // moving past the jitter floor wakes the island even
            // below the sleep speed threshold -- see
            // SLEEP_WAKE_JOINTED_SPEED_M_S. A slack rope
            // constrains nothing yet and does not wake; every
            // other kind is always active. Contact-only
            // neighbours use the closing rule above.
            let jointed_motion = scene.joints.iter().any(|joint| {
                if joint.broken {
                    return false;
                }
                let (sleeping_end, awake_end) =
                    match (scene.bodies[joint.a].state, scene.bodies[joint.b].state) {
                        (BodyState::Sleeping, BodyState::Dynamic) => (joint.a, joint.b),
                        (BodyState::Dynamic, BodyState::Sleeping) => (joint.b, joint.a),
                        _ => return false,
                    };
                if !island.contains(&sleeping_end) || !island.contains(&awake_end) {
                    return false;
                }
                if joint.kind == crate::joint::JointKind::Rope {
                    let (pa, pb) = joint.anchor_world_points(&scene.bodies);
                    if (pb - pa).length() < joint.rest_length_m {
                        return false;
                    }
                }
                let body = &scene.bodies[awake_end];
                body.velocity_m_s.length() > SLEEP_WAKE_JOINTED_SPEED_M_S
                    || body.angular_velocity_rad_s.length() > SLEEP_WAKE_JOINTED_ANGULAR_SPEED_RAD_S
            });
            // Support for a sleeping island cannot come from this
            // substep's manifolds alone: a sleeping body resting
            // on a static plane generates no candidate pair
            // (neither body is dynamic), so contact support is
            // re-checked by narrowphase proximity against
            // static/kinematic/sleeping bodies outside the island.
            let unsupported = scene.gravity_m_s2 != DVec3::ZERO
                && !island_is_supported(island, &scene.bodies, &scene.joints, manifolds)
                && !sleeping_island_has_contact_support(scene, island);
            if contact_closing || jointed_motion || kinematic_motion || unsupported {
                for &i in island {
                    if scene.bodies[i].state == BodyState::Sleeping {
                        scene.bodies[i].state = BodyState::Dynamic;
                    }
                    if i < self.sleep_counters.len() {
                        self.sleep_counters[i] = 0;
                    }
                }
            }
        }
    }

    /// R7 sleep pass: update motionless counters, then sleep
    /// every island that has been motionless for the stated
    /// delay, is supported (or gravity is zero), and carries no
    /// driven hinge.
    fn sleep_motionless_islands(&mut self, scene: &mut RigidScene, manifolds: &[ContactManifold]) {
        let key: Vec<(u64, String)> = scene
            .bodies
            .iter()
            .map(|b| (b.id, b.name.clone()))
            .collect();
        if key != self.sleep_scene_key {
            self.sleep_scene_key = key;
            self.sleep_counters = vec![0; scene.bodies.len()];
        }
        for (index, body) in scene.bodies.iter().enumerate() {
            if body.state != BodyState::Dynamic {
                continue;
            }
            if body.velocity_m_s.length() <= self.settings.sleep_speed_threshold_m_s
                && body.angular_velocity_rad_s.length()
                    <= self.settings.sleep_angular_speed_threshold_rad_s
            {
                self.sleep_counters[index] = self.sleep_counters[index].saturating_add(1);
            } else {
                self.sleep_counters[index] = 0;
            }
        }
        let islands = constraint_islands(&scene.bodies, &scene.joints, manifolds);
        for island in &islands {
            let awake: Vec<usize> = island
                .iter()
                .copied()
                .filter(|&i| scene.bodies[i].state == BodyState::Dynamic)
                .collect();
            if awake.is_empty()
                || !awake
                    .iter()
                    .all(|&i| self.sleep_counters[i] >= self.settings.sleep_delay_steps)
            {
                continue;
            }
            if scene.gravity_m_s2 != DVec3::ZERO
                && !island_is_supported(island, &scene.bodies, &scene.joints, manifolds)
            {
                continue;
            }
            // A driven hinge is an actuator: sleeping would freeze
            // it short of its target.
            let driven = scene.joints.iter().any(|joint| {
                !joint.broken
                    && joint.has_drive()
                    && (island.contains(&joint.a) || island.contains(&joint.b))
            });
            if driven {
                continue;
            }
            for &i in &awake {
                scene.bodies[i].state = BodyState::Sleeping;
                scene.bodies[i].velocity_m_s = DVec3::ZERO;
                scene.bodies[i].angular_velocity_rad_s = DVec3::ZERO;
            }
        }
    }
}

/// Narrowphase proximity support for a sleeping island (R7):
/// any member touching a static/kinematic/sleeping body outside
/// the island. Only run for sleeping islands, whose resting
/// contacts generate no broadphase pairs.
fn sleeping_island_has_contact_support(scene: &RigidScene, island: &[usize]) -> bool {
    for &i in island {
        for (j, other) in scene.bodies.iter().enumerate() {
            if island.contains(&j)
                || !matches!(
                    other.state,
                    BodyState::Static | BodyState::Kinematic | BodyState::Sleeping
                )
            {
                continue;
            }
            let placed_a = PlacedShape {
                shape: scene.bodies[i].shape,
                position_m: scene.bodies[i].position_m,
                rotation: scene.bodies[i].rotation,
            };
            let placed_b = PlacedShape {
                shape: other.shape,
                position_m: other.position_m,
                rotation: other.rotation,
            };
            if let Ok(result) = narrowphase_query(&placed_a, &placed_b) {
                if result.is_contact() {
                    return true;
                }
            }
        }
    }
    false
}

/// Total mechanical energy [J]: translational + rotational kinetic
/// energy of dynamic bodies, plus potential `m * (-gravity · x)`.
/// Static/kinematic/sleeping bodies contribute nothing (they are not
/// part of the dynamic energy budget).
pub fn total_energy_j(scene: &RigidScene) -> f64 {
    let mut energy = 0.0;
    for body in &scene.bodies {
        if body.state != BodyState::Dynamic {
            continue;
        }
        energy += 0.5 * body.mass_kg * body.velocity_m_s.length_squared();
        // Rotational KE in body axes: 1/2 Σ I_i ω_i².
        let omega_body = body.rotation.inverse() * body.angular_velocity_rad_s;
        for axis in 0..3 {
            energy += 0.5 * body.inertia_diag_kg_m2[axis] * omega_body[axis] * omega_body[axis];
        }
        energy += body.mass_kg * (-scene.gravity_m_s2).dot(body.position_m);
    }
    energy
}

pub(crate) fn body_summary(body: &RigidBody) -> RigidBodySummary {
    RigidBodySummary {
        name: body.name.clone(),
        state: format!("{:?}", body.state).to_lowercase(),
        position_m: body.position_m.to_array(),
        velocity_m_s: body.velocity_m_s.to_array(),
        angular_velocity_rad_s: body.angular_velocity_rad_s.to_array(),
        rotation_xyzw: [
            body.rotation.x,
            body.rotation.y,
            body.rotation.z,
            body.rotation.w,
        ],
    }
}

/// Validates the scene and every body's right to be solved: no
/// uninitialized bodies, no dynamic plane (inertia undefined), no
/// dynamic body with a zero inertia axis or an off-origin centre of
/// mass (only the plane has one, and it is refused above — this is
/// the belt to that brace).
fn prepare(scene: &RigidScene) -> Result<(), RigidError> {
    scene.validate()?;
    for body in &scene.bodies {
        body.shape.validate(&body.name)?;
        if !body.position_m.is_finite()
            || !body.velocity_m_s.is_finite()
            || !body.angular_velocity_rad_s.is_finite()
            || !body.rotation.is_finite()
            || body.rotation.length_squared() <= 0.0
        {
            return Err(RigidError::BadPosition {
                name: body.name.clone(),
            });
        }
        match body.state {
            BodyState::Uninitialized => {
                return Err(RigidError::UninitializedBody {
                    name: body.name.clone(),
                });
            }
            BodyState::Dynamic => {
                if matches!(body.shape, RigidShape::Plane { .. }) {
                    return Err(RigidError::DynamicPlane {
                        name: body.name.clone(),
                    });
                }
                if body
                    .inertia_diag_kg_m2
                    .iter()
                    .any(|i| !i.is_finite() || *i <= 0.0)
                    || body.center_of_mass_m != [0.0, 0.0, 0.0]
                {
                    return Err(RigidError::BadInertia {
                        name: body.name.clone(),
                    });
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Gravity + damping into dynamic velocities. Positions are
/// integrated after the velocity solve (see `integrate_positions`),
/// so a resting contact's support impulse cancels gravity before
/// the body sinks, and friction acts before the slide displacement
/// is taken — the standard sequential-impulse order. (Predicting
/// positions first, as R3 did, makes every interface penetrate by
/// `g·dt²` before detection and the positional correction then
/// separates stacked bodies into a bounce cycle.)
fn integrate_forces(scene: &mut RigidScene, settings: &RigidSolverSettings, dt: f64) {
    let linear_damping = (-settings.linear_damping_per_s * dt).exp();
    let angular_damping = (-settings.angular_damping_per_s * dt).exp();
    for body in &mut scene.bodies {
        if body.state == BodyState::Dynamic {
            body.velocity_m_s = (body.velocity_m_s + scene.gravity_m_s2 * dt) * linear_damping;
            body.angular_velocity_rad_s *= angular_damping;
        }
    }
}

/// Advances dynamic and kinematic bodies on their (solved)
/// velocities. Static and sleeping bodies do not move.
fn integrate_positions(scene: &mut RigidScene, dt: f64, fractions: &[f64]) {
    for (index, body) in scene.bodies.iter_mut().enumerate() {
        if matches!(body.state, BodyState::Dynamic | BodyState::Kinematic) {
            // CCD on: the sweep pass already integrated the whole
            // substep (fraction 0, rotation included). CCD off:
            // fraction 1, and dt * 1.0 == dt exactly, so the
            // pre-CCD substep is bit-identical.
            body.position_m += body.velocity_m_s * dt * fractions[index];
            body.rotation = integrate_rotation(
                body.rotation,
                body.angular_velocity_rad_s,
                dt * fractions[index],
            );
        }
    }
}

fn integrate_rotation(rotation: DQuat, angular_velocity: DVec3, dt: f64) -> DQuat {
    let angle = angular_velocity.length() * dt;
    if angle <= 0.0 {
        return rotation.normalize();
    }
    let delta = DQuat::from_axis_angle(angular_velocity.normalize(), angle);
    (delta * rotation).normalize()
}

/// World anchor point on body A / B for a manifold point.
fn point_a(scene: &RigidScene, point: &ManifoldPoint) -> DVec3 {
    let body = &scene.bodies[point.a];
    body.position_m + body.rotation * point.local_a
}

fn point_b(scene: &RigidScene, point: &ManifoldPoint) -> DVec3 {
    let body = &scene.bodies[point.b];
    body.position_m + body.rotation * point.local_b
}

/// Signed gap of the anchors along the normal: negative is
/// penetration of that depth.
fn point_gap_m(scene: &RigidScene, point: &ManifoldPoint) -> f64 {
    (point_b(scene, point) - point_a(scene, point)).dot(point.normal)
}

/// Anchor offsets from each centre of mass.
/// Velocity phase of one substep: manifold velocity + projection
/// passes, joint friction, and the static-collider velocity
/// pass, alternating manifold and collider solves when both are
/// present (cycle 9 coupling rounds — see `colliders` module
/// docs for the terrain-stack root cause). Round 0 runs the
/// stated iteration counts exactly as the pre-cycle-9 phase did;
/// later rounds run one velocity and one projection pass each
/// (the accumulated impulses carry over, so each round is a
/// residual re-solve, not a restart) and stop when the
/// approaching velocity at manifold points is negligible or the
/// round bound is reached. Without colliders, or without
/// manifold contacts, exactly one round runs and the phase is
/// the pre-cycle-9 phase bit for bit. Returns
/// a `VelocityPhaseOutcome`; collider contacts are counted
/// once, from round 0 (later rounds re-solve the same points).
/// Cycle 10: rounds past the first are scoped to the coupled
/// groups and their bodies (unrelated islands and collider
/// bodies keep their round-0 solve instead of re-solving up to
/// 24 times), collider contacts are generated once for the
/// phase (poses are fixed), a point-round work budget caps the
/// rounds, and hitting the round/budget bound with residual
/// above tolerance is reported as degraded, never silent.
struct VelocityPhase<'a> {
    scene: &'a mut RigidScene,
    manifolds: &'a mut [ContactManifold],
    coupled_groups: &'a [CoupledGroup],
    selections: &'a [SupportSelection],
    lateral_manifolds: &'a [Vec<usize>],
    settings: &'a RigidSolverSettings,
    velocity_iterations: i32,
    projection_iterations: i32,
    dt: f64,
    collider_impulses: &'a mut crate::colliders::ColliderImpulseCache,
}

struct VelocityPhaseOutcome {
    coupled_solve_max_residual: f64,
    static_collider_contacts: usize,
    /// Coupling rounds run this substep (1 = no coupling).
    coupling_rounds: usize,
    /// Final approaching-velocity residual at coupled manifold
    /// points [m/s]; 0 when no coupling ran.
    coupling_residual_m_s: f64,
    /// True when rounds stopped at the round/work bound with
    /// residual above tolerance (labelled degradation).
    coupling_degraded: bool,
}

fn solve_velocity_phase(phase: VelocityPhase<'_>) -> VelocityPhaseOutcome {
    let VelocityPhase {
        scene,
        manifolds,
        coupled_groups,
        selections,
        lateral_manifolds,
        settings,
        velocity_iterations,
        projection_iterations,
        dt,
        collider_impulses,
    } = phase;
    // Coupling rounds are scoped to manifold groups touching a
    // body with a collider contact: only those groups can be
    // missing collider support. Unrelated islands keep the
    // single-round phase exactly (repeating their friction
    // solves injected rolling jitter into a resting sphere in
    // the cycle-8 combination scene, measured cycle 9).
    let collider_contacts = crate::colliders::collider_contacts_for_scene(scene);
    let collider_bodies = crate::colliders::collider_contact_bodies(&collider_contacts);
    let coupled_group_mask: Vec<bool> = coupled_groups
        .iter()
        .map(|group| {
            group.manifolds.iter().any(|&index| {
                manifolds[index].points.iter().any(|point| {
                    collider_bodies[point.a] || collider_bodies[point.b]
                })
            })
        })
        .collect();
    let coupled_manifolds: Vec<usize> = coupled_groups
        .iter()
        .zip(&coupled_group_mask)
        .filter(|(_, coupled)| **coupled)
        .flat_map(|(group, _)| group.manifolds.iter().copied())
        .collect();
    let coupled_points: usize = coupled_manifolds
        .iter()
        .map(|&index| manifolds[index].points.len())
        .sum();
    // Bodies in coupled groups: the collider-pass scope for
    // rounds past the first.
    let mut coupled_body_mask = vec![false; scene.bodies.len()];
    for &index in &coupled_manifolds {
        for point in &manifolds[index].points {
            coupled_body_mask[point.a] = true;
            coupled_body_mask[point.b] = true;
        }
    }
    let coupling = !coupled_manifolds.is_empty()
        && velocity_iterations + projection_iterations > 0;
    let max_rounds = if coupling {
        crate::colliders::MAX_COLLIDER_COUPLING_ROUNDS
    } else {
        1
    };
    let mut coupled_solve_max_residual = 0.0_f64;
    let mut static_collider_contacts = 0usize;
    let mut coupling_rounds = 0usize;
    let mut coupling_residual_m_s = 0.0_f64;
    let mut coupling_degraded = false;
    for round in 0..max_rounds {
        let round_velocity_iterations = if round == 0 {
            velocity_iterations
        } else {
            velocity_iterations.min(1)
        };
        let round_projection_iterations = if round == 0 {
            projection_iterations
        } else {
            projection_iterations.min(1)
        };
        let contacts_before = static_collider_contacts;
        coupling_rounds = round + 1;
        for pass in 0..round_velocity_iterations {
            for (group_index, group) in coupled_groups.iter().enumerate() {
                if round > 0 && !coupled_group_mask[group_index] {
                    continue;
                }
                if !selections[group_index].manifolds.is_empty() {
                    let iterative = group.points > GLOBAL_CONTACT_SOLVE_MAX_POINTS;
                    let refs = &selections[group_index].refs;
                    coupled_solve_max_residual = coupled_solve_max_residual.max(
                        solve_global_normal_velocity(
                            scene,
                            manifolds,
                            refs,
                            settings,
                            iterative,
                            dt,
                        ),
                    );
                    // Coupled friction only when there is coupling
                    // to solve: with a single manifold the block
                    // solve's cone clamping is the measured-correct
                    // sliding semantics (stopping distance gate),
                    // while the coupled minimum-norm distribution
                    // leaves sliding points inside their cones and
                    // stops a sliding box ~12% long. Past the
                    // stick cap, refresh cycle 9 solves the
                    // support subset's friction coupled
                    // iteratively on the final velocity pass
                    // only (regularised, shared work budget —
                    // see ITERATIVE_TANGENTIAL_MAX_POINTS);
                    // earlier passes keep per-manifold friction,
                    // whose dissipation rests piles. With collider
                    // coupling rounds (also cycle 9) the coupled
                    // tangential solve runs on the final pass of
                    // round 0 — the stated iteration counts —
                    // only; later support-propagation rounds
                    // keep per-manifold friction, so neither
                    // worker's measured cost bound is multiplied
                    // by the other's rounds/passes.
                    // Lateral manifolds keep the baseline
                    // per-manifold normal-then-friction order;
                    // separating all normals from all friction
                    // measurably destabilises a large pile.
                    for &index in &lateral_manifolds[group_index] {
                        solve_manifold_normal_velocity(
                            scene,
                            &mut manifolds[index],
                            settings,
                            dt,
                        );
                        solve_manifold_friction_velocity(
                            scene,
                            &mut manifolds[index],
                            settings,
                        );
                    }
                    let coupled_friction = group.manifolds.len() > 1
                        && (group.points <= GLOBAL_STICK_MAX_POINTS
                            || (iterative
                                && round == 0
                                && pass + 1 == round_velocity_iterations
                                && refs.len() <= ITERATIVE_TANGENTIAL_MAX_POINTS));
                    if coupled_friction {
                        coupled_solve_max_residual = coupled_solve_max_residual.max(
                            solve_global_friction_velocity(
                                scene,
                                manifolds,
                                refs,
                                settings,
                                iterative,
                            ),
                        );
                    } else {
                        for &index in &selections[group_index].manifolds {
                            solve_manifold_friction_velocity(
                                scene,
                                &mut manifolds[index],
                                settings,
                            );
                        }
                    }
                } else {
                    for &index in &group.manifolds {
                        solve_manifold_normal_velocity(
                            scene,
                            &mut manifolds[index],
                            settings,
                            dt,
                        );
                        solve_manifold_friction_velocity(
                            scene,
                            &mut manifolds[index],
                            settings,
                        );
                    }
                }
            }
        }
        for _pass in 0..round_projection_iterations {
            for (group_index, group) in coupled_groups.iter().enumerate() {
                if round > 0 && !coupled_group_mask[group_index] {
                    continue;
                }
                if !selections[group_index].manifolds.is_empty() {
                    let iterative = group.points > GLOBAL_CONTACT_SOLVE_MAX_POINTS;
                    let refs = &selections[group_index].refs;
                    coupled_solve_max_residual = coupled_solve_max_residual.max(
                        solve_global_normal_velocity(
                            scene,
                            manifolds,
                            refs,
                            settings,
                            iterative,
                            dt,
                        ),
                    );
                    for &index in &lateral_manifolds[group_index] {
                        solve_manifold_normal_velocity(
                            scene,
                            &mut manifolds[index],
                            settings,
                            dt,
                        );
                    }
                } else {
                    for &index in &group.manifolds {
                        solve_manifold_normal_velocity(
                            scene,
                            &mut manifolds[index],
                            settings,
                            dt,
                        );
                    }
                }
            }
        }

        // Joint friction (cycle 7): Coulomb caps at velocity level,
        // before positions integrate, so a sticking slide/hinge
        // does not creep by the gravity velocity of this substep.
        // No-op for joints without a stated friction cap. First
        // coupling round only: the cap is per substep, and repeating
        // it per round would multiply the stated cap.
        if round == 0 {
            let bodies = &mut scene.bodies;
            for joint in &scene.joints {
                joint.apply_friction(bodies, dt);
            }
        }

        // Static-collider velocity pass (cycle 7; persistent
        // manifold + coupling rounds cycle 9): terrain/mesh contact
        // points within slop take normal + friction impulses before
        // integration, like the manifold velocity solve. No-op with
        // no colliders.
        static_collider_contacts += crate::colliders::apply_static_collider_velocity(
            scene,
            settings,
            collider_impulses,
            round > 0,
            &collider_contacts,
            if round > 0 {
                Some(&coupled_body_mask)
            } else {
                None
            },
        );

        if round > 0 {
            // Later rounds re-solve the same collider points;
            // count them once (round 0), as before cycle 9.
            static_collider_contacts = contacts_before;
        }
        if !coupling {
            break;
        }
        // Coupling residual: fastest approach still present at a
        // manifold point after both solves. The collider pass
        // can only remove the supported body's share; whatever
        // approach remains is what the next round contracts.
        let mut approaching = 0.0_f64;
        for &index in &coupled_manifolds {
            for point in &manifolds[index].points {
                let (r_a, r_b) = point_offsets(scene, point);
                let relative = scene.bodies[point.b].velocity_at(r_b)
                    - scene.bodies[point.a].velocity_at(r_a);
                approaching = approaching.max(-relative.dot(point.normal));
            }
        }
        coupling_residual_m_s = approaching;
        if approaching <= crate::colliders::COLLIDER_COUPLING_RESIDUAL_TOLERANCE_M_S {
            break;
        }
        // Round bound and point-round work budget (cycle 10):
        // stopping here with residual above tolerance is
        // labelled degradation, reported by the caller.
        if round + 1 >= max_rounds
            || (round + 2).saturating_mul(coupled_points)
                > crate::colliders::MAX_COLLIDER_COUPLING_WORK_POINT_ROUNDS
        {
            coupling_degraded = true;
            break;
        }
    }
    VelocityPhaseOutcome {
        coupled_solve_max_residual,
        static_collider_contacts,
        coupling_rounds,
        coupling_residual_m_s,
        coupling_degraded,
    }
}

fn point_offsets(scene: &RigidScene, point: &ManifoldPoint) -> (DVec3, DVec3) {
    (
        point_a(scene, point) - scene.bodies[point.a].position_m,
        point_b(scene, point) - scene.bodies[point.b].position_m,
    )
}

/// Pair detection through the broadphase (R4): candidate pairs from
/// the selected mode (BVH by default, brute force the gated
/// reference; identical lists), in `(a, b)` id order, through the
/// R2 narrowphase. A touching/penetrating pair contributes a fresh
/// manifold (witness pair plus support-feature samples, see
/// `contact_points`) with zero accumulated impulses; the manifold
/// cache merges it with last substep's points for warm starting.
/// Returns the fresh manifolds and the candidate-pair count.
fn detect_contacts(
    scene: &RigidScene,
    settings: &RigidSolverSettings,
    dt: f64,
) -> Result<(Vec<ContactManifold>, usize), RigidError> {
    let pairs = broadphase_pairs(
        &scene.bodies,
        settings.broadphase,
        settings.broadphase_inflation_m,
    );
    let candidate_pairs = pairs.len();
    let mut manifolds = Vec::new();
    for (a, b) in pairs {
        let (body_a, body_b) = (&scene.bodies[a], &scene.bodies[b]);
        let placed_a = PlacedShape {
            shape: body_a.shape,
            position_m: body_a.position_m,
            rotation: body_a.rotation,
        };
        let placed_b = PlacedShape {
            shape: body_b.shape,
            position_m: body_b.position_m,
            rotation: body_b.rotation,
        };
        let result = narrowphase_query(&placed_a, &placed_b)?;
        if result.signed_distance_m > CONTACT_DETECTION_MARGIN_M {
            // Speculative contact (refresh cycle 10): a pair
            // closing fast enough to penetrate within this
            // substep is detected now, with a speculative
            // normal-velocity target (see
            // normal_velocity_target), instead of jumping from
            // separated to deeply penetrating in one step — a
            // heavy box tipping off a light one falls ~0.05 m
            // per substep at dt = 1/60 and landed with
            // 0.03-0.07 m penetration.
            let r_a = result.witness_a_m - body_a.position_m;
            let r_b = result.witness_b_m - body_b.position_m;
            let approach = -(body_b.velocity_at(r_b) - body_a.velocity_at(r_a))
                .dot(result.normal);
            // CCD, when enabled, is the precise swept path and
            // owns fast approach; speculative detection would
            // pre-empt its hits (measured: spinning-tip CCD
            // gate). Speculative contact is the default-path
            // improvement only.
            // Plane pairs only: the measured failure is a body
            // landing on the ground plane after tip-off, and
            // dynamic-dynamic speculative detection pre-empts
            // CCD and changes fast-approach dynamics the CCD
            // gates pin (measured: spinning-tip control stopped
            // by speculative contact with CCD off).
            let plane_pair = matches!(body_a.shape, RigidShape::Plane { .. })
                || matches!(body_b.shape, RigidShape::Plane { .. });
            if !plane_pair
                || settings.ccd_enabled
                || scene.ccd_enabled
                || approach <= 0.0
                || result.signed_distance_m > approach * dt
            {
                continue;
            }
        }
        let mut points = Vec::new();
        for (witness_a, witness_b, point_penetration_m) in
            contact_points(&placed_a, &placed_b, &result)
        {
            let r_a = witness_a - body_a.position_m;
            let r_b = witness_b - body_b.position_m;
            let relative_velocity = body_b.velocity_at(r_b) - body_a.velocity_at(r_a);
            points.push(ManifoldPoint::new(
                a,
                b,
                result.normal,
                body_a.rotation.inverse() * r_a,
                body_b.rotation.inverse() * r_b,
                point_penetration_m,
                relative_velocity.dot(result.normal),
            ));
        }
        manifolds.push(ContactManifold { a, b, points });
    }
    Ok((manifolds, candidate_pairs))
}

/// Contact points for one touching pair: the narrowphase witness pair,
/// plus support points of each shape in slightly tilted normal
/// directions, kept when their depth against the other shape is
/// within tolerance of the deepest point. This is what gives a
/// resting box its four bottom corners (one corner alone would torque
/// the box every substep) and a box edge its two ends, while a sphere
/// keeps essentially its single bottom point cluster. These are the
/// one-shot points the persistent manifold (R5) matches against
/// last substep's points.
fn contact_points(
    placed_a: &PlacedShape,
    placed_b: &PlacedShape,
    result: &crate::narrowphase::NarrowphaseResult,
) -> Vec<(DVec3, DVec3, f64)> {
    let normal = result.normal;
    // Signed depth: negative for a pair inside the speculative
    // detection margin, so the anchors encode the true gap and
    // the position solve leaves it alone.
    let penetration = -result.signed_distance_m;
    // Manifold slop: feature points within this depth of the deepest
    // point are kept as contact points. Without it, a resting box
    // tilted by a milliradian loses its higher corners (their depth
    // differs by tilt x width), the single remaining corner torques
    // the box further, and the rocking grows. Points kept by slop
    // alone have zero penetration: the position solve ignores them
    // until their gap closes, and the velocity solve skips them, so
    // they cannot make a body hover.
    let mut points: Vec<(DVec3, DVec3, f64)> =
        vec![(result.witness_a_m, result.witness_b_m, penetration)];

    // Tangent basis for the tilt directions. Eight tilts (axis and
    // diagonal) so support ties resolve to every face corner: with
    // only axis tilts, a box face yields three corners, not four.
    let helper = if normal.x.abs() < 0.9 {
        DVec3::X
    } else {
        DVec3::Y
    };
    let tangent_1 = normal.cross(helper).normalize();
    let tangent_2 = normal.cross(tangent_1).normalize();
    const TILT: f64 = 0.01;
    let mut tilts = Vec::new();
    for s1 in [-1.0, 0.0, 1.0] {
        for s2 in [-1.0, 0.0, 1.0] {
            if s1 != 0.0 || s2 != 0.0 {
                tilts.push((tangent_1 * s1 + tangent_2 * s2) * TILT);
            }
        }
    }

    // Deduplicate by tangential midpoint within the slop
    // distance: the two sides' support samples of one face corner
    // (upper box's bottom corner, lower box's top corner) are the
    // same contact feature, and keeping both doubles the point
    // with two different anchors that then fight in matching and
    // in the solve. Tangential (not full) distance, because the
    // duplicates' midpoints differ along the normal by the
    // penetration depth, which grows exactly when the manifold
    // matters. Distinct features on the gated shapes are far
    // apart tangentially compared with the slop.
    let push_unique = |points: &mut Vec<(DVec3, DVec3, f64)>, pair: (DVec3, DVec3, f64)| {
        let midpoint = (pair.0 + pair.1) * 0.5;
        let tangential = |p: DVec3| p - normal * p.dot(normal);
        if points.iter().all(|p| {
            (tangential((p.0 + p.1) * 0.5) - tangential(midpoint)).length() > CONTACT_SLOP_M
        }) {
            points.push(pair);
        }
    };

    for tilt in tilts {
        // Candidate points on B: support toward A, tilted. The
        // point's depth along the normal is the pair penetration
        // adjusted by its height relative to the witness point,
        // and its A anchor is the projection along the normal by
        // that depth onto A's contact face. (Anchoring at the closest surface
        // point instead degenerates for a box corner inside
        // another box: the corner lies on the side-face extension,
        // phi is 0, the anchor pair collapses to one point, and
        // the corner silently drops out of the solve — the R5
        // stack-collapse bug. The normal projection keeps the
        // anchor on the contact face with the true gap.)
        if let Some(point_b) = support_physical_world(placed_b, -(normal + tilt)) {
            if let Some((phi, _outward_a)) = phi_world(placed_a, point_b) {
                // Depth cap: no feature point can be deeper
                // than the witness penetration plus slop; excess
                // is normal/witness inconsistency at a near-touch
                // (a diagonal EPA normal at nanometre depth gave
                // a fake 0.80 m point depth and teleported the
                // light body, refresh cycle 6).
                let depth = (penetration + (result.witness_b_m - point_b).dot(normal))
                    .min(penetration + CONTACT_SLOP_M);
                if phi <= CONTACT_SLOP_M && depth >= -CONTACT_SLOP_M {
                    push_unique(&mut points, (point_b + normal * depth, point_b, depth));
                }
            }
        }
        // Candidate points on A: support toward B, tilted, same
        // depth/anchor construction mirrored.
        if let Some(point_a) = support_physical_world(placed_a, normal + tilt) {
            if let Some((phi, _outward_b)) = phi_world(placed_b, point_a) {
                let depth = (penetration + (point_a - result.witness_a_m).dot(normal))
                    .min(penetration + CONTACT_SLOP_M);
                if phi <= CONTACT_SLOP_M && depth >= -CONTACT_SLOP_M {
                    push_unique(&mut points, (point_a, point_a - normal * depth, depth));
                }
            }
        }
    }
    // Box-box face patch by polygon clipping (refresh cycle 8):
    // support sampling alone misses the contact patch of two
    // yawed boxes — each box's corners lie outside the other's
    // footprint (corner phi ~0.042 m at 5 degrees yaw, past the
    // slop), so only the single narrowphase witness survives and
    // its unbalanced torque tips the upper box through the lower
    // one (measured collapse at 10:1..1000:1, penetration
    // 0.78-0.93 m, also frictionless). Clipping the incident face
    // rectangle against the reference face's side planes
    // (Sutherland-Hodgman) yields the true face-intersection
    // polygon (an octagon for yawed equal boxes) as patch
    // witnesses. Points already found by support sampling
    // deduplicate against the patch vertices. Only when support
    // sampling failed to span the patch (the single-witness
    // yawed case): when it already yields a full
    // face/edge set, adding patch vertices doubles witnesses at
    // near-duplicate anchors and the redundant set measurably
    // destabilises the stick/friction solves (refresh cycle 8:
    // light-pitched stack went 8 -> 12 points and collapsed;
    // replacing the samples with the patch outright also
    // measured worse, pitched stack at 10:1). The yawed patch
    // is exactly the missing-witness case: one support point.
    if points.len() <= 1 {
        for pair in
            clipped_box_patch_points(placed_a, placed_b, result, penetration, CONTACT_SLOP_M)
        {
            push_unique(&mut points, pair);
        }
    }
    // Manifold reduction to at most eight points by deterministic
    // farthest-point sampling (deepest first): four coplanar
    // points already span the contact wrench space, but a
    // clipped yaw patch is an octagon whose vertices are the
    // support polygon — reducing it to four farthest points
    // keeps a subset whose hull can exclude the patch centre
    // the load acts through. Eight keeps the whole octagon;
    // extra near-duplicate points beyond that only add
    // null-space oscillation to the accumulated-impulse solve.
    const MAX_MANIFOLD_POINTS: usize = 8;
    if points.len() > MAX_MANIFOLD_POINTS {
        let mut chosen: Vec<usize> = Vec::new();
        let deepest = points
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.2.total_cmp(&b.2))
            .map(|(index, _)| index)
            .unwrap_or(0);
        chosen.push(deepest);
        while chosen.len() < MAX_MANIFOLD_POINTS {
            let mut best: Option<(usize, f64)> = None;
            for (index, point) in points.iter().enumerate() {
                if chosen.contains(&index) {
                    continue;
                }
                let midpoint = (point.0 + point.1) * 0.5;
                let min_distance = chosen
                    .iter()
                    .map(|&c| {
                        let other = (points[c].0 + points[c].1) * 0.5;
                        (midpoint - other).length()
                    })
                    .fold(f64::INFINITY, f64::min);
                if best.is_none_or(|(_, best_distance)| min_distance > best_distance) {
                    best = Some((index, min_distance));
                }
            }
            match best {
                Some((index, _)) => chosen.push(index),
                None => break,
            }
        }
        chosen.sort_unstable();
        points = chosen.into_iter().map(|index| points[index]).collect();
    }
    points
}

/// Face-intersection patch witnesses for a box-box pair, by
/// Sutherland-Hodgman clipping (1974) of the incident face
/// rectangle against the reference face's four side planes.
/// The reference face is the box face whose outward normal is
/// most aligned with the contact normal (from A toward B); the
/// incident face is the other box's face most opposed to it.
/// Only near-parallel face contacts clip: both alignments must
/// exceed 0.99999 (faces within ~0.25 degrees of the normal, the
/// yawed/coplanar case support sampling misses). Edge-face
/// contacts (a pitched box landing on its edge, faces ~1 degree
/// apart) keep the support-sampling points: adding patch
/// vertices there measurably destabilised the stick/friction
/// solves (refresh cycle 8), and support sampling already
/// spans that patch.
/// Vertices whose depth along the normal is within slop of
/// touching are kept, with the same depth/anchor construction
/// as the support samples. Returns an empty list for non-box
/// pairs. Deterministic: fixed corner and plane order.
fn clipped_box_patch_points(
    placed_a: &PlacedShape,
    placed_b: &PlacedShape,
    result: &crate::narrowphase::NarrowphaseResult,
    penetration: f64,
    slop_m: f64,
) -> Vec<(DVec3, DVec3, f64)> {
    let normal = result.normal;
    let (
        RigidShape::Box {
            half_extents_m: half_a,
            ..
        },
        RigidShape::Box {
            half_extents_m: half_b,
            ..
        },
    ) = (placed_a.shape, placed_b.shape)
    else {
        return Vec::new();
    };
    // Best face of each box toward the other: (alignment, axis,
    // sign) with the face outward normal `sign * axis`.
    let best_face = |placed: &PlacedShape, toward: DVec3| -> (f64, usize, f64) {
        let mut best = (f64::NEG_INFINITY, 0usize, 1.0f64);
        for axis in 0..3 {
            let mut unit = DVec3::ZERO;
            unit[axis] = 1.0;
            let world_axis = placed.rotation * unit;
            for sign in [1.0, -1.0] {
                let alignment = sign * world_axis.dot(toward);
                if alignment > best.0 {
                    best = (alignment, axis, sign);
                }
            }
        }
        best
    };
    let face_a = best_face(placed_a, normal);
    let face_b = best_face(placed_b, -normal);
    // Reference = more aligned face; incident = the other box.
    let (reference, incident, incident_is_b) = if face_a.0 >= face_b.0 {
        ((placed_a, half_a, face_a), (placed_b, half_b, face_b), true)
    } else {
        (
            (placed_b, half_b, face_b),
            (placed_a, half_a, face_a),
            false,
        )
    };
    let (ref_placed, ref_half, (_, ref_axis, _)) = reference;
    let (inc_placed, inc_half, (inc_alignment, inc_axis, inc_sign)) = incident;
    if reference.2 .0 <= 0.99999 || inc_alignment <= 0.99999 {
        return Vec::new();
    }
    // Incident face rectangle corners in world space: face plane
    // at the physical half extent, tangential extent at the core
    // half extents (the flat of the core+margin box).
    let inc_core = inc_placed.shape.core_half_extents_m().unwrap_or(inc_half);
    let tangential: Vec<usize> = (0..3).filter(|&axis| axis != inc_axis).collect();
    let mut polygon: Vec<DVec3> = Vec::new();
    for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let mut local = DVec3::ZERO;
        local[inc_axis] = inc_sign * inc_half[inc_axis];
        local[tangential[0]] = su * inc_core[tangential[0]];
        local[tangential[1]] = sv * inc_core[tangential[1]];
        polygon.push(inc_placed.position_m + inc_placed.rotation * local);
    }
    // Clip against the reference face's side planes, tested in
    // reference-local coordinates.
    let ref_inverse = ref_placed.rotation.inverse();
    for axis in (0..3).filter(|&axis| axis != ref_axis) {
        for bound_sign in [1.0, -1.0] {
            let bound = bound_sign * ref_half[axis];
            let inside = |point: DVec3| {
                let local = ref_inverse * (point - ref_placed.position_m);
                bound_sign * local[axis] <= bound_sign * bound
            };
            let mut clipped: Vec<DVec3> = Vec::new();
            for index in 0..polygon.len() {
                let current = polygon[index];
                let previous = polygon[(index + polygon.len() - 1) % polygon.len()];
                let (current_in, previous_in) = (inside(current), inside(previous));
                if current_in != previous_in {
                    let local_prev = ref_inverse * (previous - ref_placed.position_m);
                    let local_curr = ref_inverse * (current - ref_placed.position_m);
                    let span = local_curr[axis] - local_prev[axis];
                    let fraction = if span != 0.0 {
                        (bound - local_prev[axis]) / span
                    } else {
                        0.0
                    };
                    clipped.push(previous + (current - previous) * fraction);
                }
                if current_in {
                    clipped.push(current);
                }
            }
            polygon = clipped;
            if polygon.is_empty() {
                return Vec::new();
            }
        }
    }
    polygon
        .into_iter()
        .filter_map(|point| {
            let depth = if incident_is_b {
                (penetration + (result.witness_b_m - point).dot(normal)).min(penetration + slop_m)
            } else {
                (penetration + (point - result.witness_a_m).dot(normal)).min(penetration + slop_m)
            };
            if depth < -slop_m {
                return None;
            }
            Some(if incident_is_b {
                (point + normal * depth, point, depth)
            } else {
                (point, point - normal * depth, depth)
            })
        })
        .collect()
}

/// Physical (core+margin) support point in world space; `None` for
/// the plane.
fn support_physical_world(placed: &PlacedShape, direction: DVec3) -> Option<DVec3> {
    let local_dir = placed.rotation.inverse() * direction;
    let local = placed.shape.support(local_dir)?;
    Some(placed.position_m + placed.rotation * local)
}

/// Signed distance and outward normal of a world point against a
/// placed shape, via the R1 body-space `phi_with_normal`.
fn phi_world(placed: &PlacedShape, point_m: DVec3) -> Option<(f64, DVec3)> {
    if !point_m.is_finite() {
        return None;
    }
    let local = placed.rotation.inverse() * (point_m - placed.position_m);
    let (phi, normal_local) = placed.shape.phi_with_normal(local);
    Some((phi, placed.rotation * normal_local))
}

/// Effective inverse mass: only dynamic bodies move in contacts.
fn inv_mass(body: &RigidBody) -> f64 {
    if body.state == BodyState::Dynamic {
        body.inv_mass
    } else {
        0.0
    }
}

/// World-space inverse inertia applied to a vector (dynamic only).
fn inv_inertia_world(body: &RigidBody, vector: DVec3) -> DVec3 {
    if body.state != BodyState::Dynamic {
        return DVec3::ZERO;
    }
    let local = body.rotation.inverse() * vector;
    let scaled = DVec3::new(
        local.x / body.inertia_diag_kg_m2[0],
        local.y / body.inertia_diag_kg_m2[1],
        local.z / body.inertia_diag_kg_m2[2],
    );
    body.rotation * scaled
}

/// Generalised inverse mass along `direction` at offset `r` from the
/// centre of mass: `w = inv_m + d · ((I⁻¹(r × d)) × r)`.
fn generalized_inv_mass(body: &RigidBody, r: DVec3, direction: DVec3) -> f64 {
    inv_mass(body) + direction.dot(inv_inertia_world(body, r.cross(direction)).cross(r))
}

/// Applies a velocity impulse `impulse` [kg·m/s] at offset `r`.
fn apply_velocity_impulse(body: &mut RigidBody, r: DVec3, impulse: DVec3) {
    if body.state != BodyState::Dynamic {
        return;
    }
    body.velocity_m_s += impulse * body.inv_mass;
    body.angular_velocity_rad_s += inv_inertia_world(body, r.cross(impulse));
}

/// Re-applies a matched point's accumulated velocity impulses
/// (warm start). Slop-only points (no penetration this substep)
/// are not warm-started: an impulse on a point that is not
/// touching would hover. Their accumulated state stays cached and
/// resumes when the point penetrates again.
fn apply_warm_start_velocity(scene: &mut RigidScene, point: &ManifoldPoint, with_friction: bool) {
    // All manifold points warm-start, including exactly-touching
    // (penetration 0) and slop points: a stack interface starts
    // exactly touching, and skipping those points starves the
    // support impulse propagation until penetration and tilt have
    // already built up (measured stack collapse).
    let _ = point.penetration_m;
    let (r_a, r_b) = point_offsets(scene, point);
    let mut impulse_b = point.normal * point.normal_impulse;
    if with_friction {
        impulse_b += point.tangent_impulse;
    }
    apply_velocity_impulse(&mut scene.bodies[point.a], r_a, -impulse_b);
    apply_velocity_impulse(&mut scene.bodies[point.b], r_b, impulse_b);
}

/// Tangent basis and 2x2 effective mass matrix at a manifold
/// point: `M[i][j]` is the relative tangential velocity change
/// along `t_i` from a unit impulse along `t_j` applied to B (and
/// negated on A). Solving friction with the full matrix matters:
/// the tangent mass at a box corner is anisotropic (eigenvalues
/// differ by more than 2x), and a scalar `|v_t| / w` approximation
/// overshoots the stiff eigendirection and injects energy —
/// measured as a resting stack slowly toppling. With at least one
/// dynamic body the matrix is symmetric positive definite.
fn tangent_mass_matrix(
    scene: &RigidScene,
    point: &ManifoldPoint,
    r_a: DVec3,
    r_b: DVec3,
) -> (DVec3, DVec3, [[f64; 2]; 2]) {
    let helper = if point.normal.x.abs() < 0.9 {
        DVec3::X
    } else {
        DVec3::Y
    };
    let t1 = point.normal.cross(helper).normalize();
    let t2 = point.normal.cross(t1).normalize();
    let tangents = [t1, t2];
    let mut matrix = [[0.0; 2]; 2];
    for (j, tangent) in tangents.iter().enumerate() {
        let delta_relative = (inv_mass(&scene.bodies[point.a]) + inv_mass(&scene.bodies[point.b]))
            * *tangent
            + inv_inertia_world(&scene.bodies[point.b], r_b.cross(*tangent)).cross(r_b)
            + inv_inertia_world(&scene.bodies[point.a], r_a.cross(*tangent)).cross(r_a);
        for (i, row_tangent) in tangents.iter().enumerate() {
            matrix[i][j] = row_tangent.dot(delta_relative);
        }
    }
    (t1, t2, matrix)
}

/// Solves `M x = rhs` for the 2x2 tangent mass matrix; `None` when
/// the matrix is singular (no dynamic body at the point).
fn solve_tangent_mass(matrix: [[f64; 2]; 2], rhs: [f64; 2]) -> Option<[f64; 2]> {
    let determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0];
    if determinant <= 0.0 {
        return None;
    }
    Some([
        (rhs[0] * matrix[1][1] - rhs[1] * matrix[0][1]) / determinant,
        (matrix[0][0] * rhs[1] - matrix[1][0] * rhs[0]) / determinant,
    ])
}

/// Block solve of one manifold's accumulated normal impulses:
/// projected Gauss-Seidel on the exact point-to-point mass matrix
/// with a small diagonal regularisation (contact compliance).
/// Solving the face-corner points as a block, rather than one at a
/// time interleaved with friction, keeps the impulse distribution
/// near the symmetric minimum-norm solution; the regularisation
/// decays the checkerboard null component that sweep order
/// otherwise injects and warm starting preserves (measured: λ
/// corners skewed 8:1, yaw slip wasting the friction cone,
/// sliding stop +5% long). Outer passes still couple manifolds
/// Normal-velocity target for one contact point: restitution
/// rebound above the threshold speed; for a speculative point
/// (gap past the manifold slop, detected because it closes
/// within this substep) approach at up to `gap / dt`, so the
/// point reaches touching at the end of the substep instead of
/// penetrating; zero (glued) otherwise, which holds resting
/// stacks. The speculative target applies only past the slop:
/// applying it to slop points delays stack support and
/// collapses pitched/yawed stacks (measured refresh cycle 9).
fn normal_velocity_target(
    point: &ManifoldPoint,
    settings: &RigidSolverSettings,
    dt: f64,
) -> f64 {
    if point.pre_normal_velocity_m_s < -settings.restitution_threshold_m_s {
        -settings.restitution * point.pre_normal_velocity_m_s
    } else if point.penetration_m < -CONTACT_SLOP_M && dt > 0.0 {
        point.penetration_m / dt
    } else {
        0.0
    }
}

/// (stacks) in Gauss-Seidel order.
fn solve_manifold_normal_velocity(
    scene: &mut RigidScene,
    manifold: &mut ContactManifold,
    settings: &RigidSolverSettings,
    dt: f64,
) {
    let n = manifold.points.len();
    if n == 0 {
        return;
    }
    // Diagonal regularisation [1/kg]: decays the impulse
    // distribution's null component over substeps. It is capped
    // per point so the compliance residual `reg * lambda` stays
    // under 1e-3 m/s: a fixed absolute regularisation is a fixed
    // compliance (a 50 kg body in series at 0.02), so at heavy
    // mass scales the residual sink velocity `0.02 * lambda`
    // grows with the mass scale and crushes stacks that rest
    // perfectly at light scales — measured scale-invariance
    // failure at 10:1, 1000/10000 kg vs 0.001/0.01 kg (refresh
    // cycle 6). The cap keeps gate-scale behaviour identical
    // (lambda ~0.02-0.4 there, cap inactive) and bounds the
    // sink at any scale; this per-manifold path is the fallback
    // for islands past the coupled solve's per-group point cap.
    const NORMAL_REGULARISATION: f64 = 0.02;
    let regs: Vec<f64> = manifold
        .points
        .iter()
        .map(|pt| {
            if pt.normal_impulse > 0.0 {
                NORMAL_REGULARISATION.min(1e-3 / pt.normal_impulse)
            } else {
                NORMAL_REGULARISATION
            }
        })
        .collect();
    let offsets: Vec<(DVec3, DVec3)> = manifold
        .points
        .iter()
        .map(|point| point_offsets(scene, point))
        .collect();
    // Mass matrix M[i][j]: relative normal velocity change at
    // point i from a unit normal impulse at point j (on B, negated
    // on A; all points share the same body pair).
    let mut matrix = vec![vec![0.0; n]; n];
    for (j, point_j) in manifold.points.iter().enumerate() {
        let (r_aj, r_bj) = offsets[j];
        let impulse = point_j.normal;
        let delta_omega_b = inv_inertia_world(&scene.bodies[point_j.b], r_bj.cross(impulse));
        let delta_omega_a = inv_inertia_world(&scene.bodies[point_j.a], r_aj.cross(impulse));
        let inv_mass_sum = inv_mass(&scene.bodies[point_j.a]) + inv_mass(&scene.bodies[point_j.b]);
        for (i, point_i) in manifold.points.iter().enumerate() {
            let (r_ai, r_bi) = offsets[i];
            let delta_relative =
                impulse * inv_mass_sum + delta_omega_b.cross(r_bi) + delta_omega_a.cross(r_ai);
            matrix[i][j] = point_i.normal.dot(delta_relative);
        }
    }
    let mut lambda: Vec<f64> = manifold
        .points
        .iter()
        .map(|point| point.normal_impulse)
        .collect();
    let mut residual: Vec<f64> = manifold
        .points
        .iter()
        .enumerate()
        .map(|(i, point)| {
            let (r_a, r_b) = offsets[i];
            let relative_velocity =
                scene.bodies[point.b].velocity_at(r_b) - scene.bodies[point.a].velocity_at(r_a);
            let target = normal_velocity_target(point, settings, dt);
            relative_velocity.dot(point.normal) - target + regs[i] * lambda[i]
        })
        .collect();
    for _ in 0..32 {
        let mut max_change = 0.0_f64;
        for i in 0..n {
            let diagonal = matrix[i][i] + regs[i];
            if diagonal <= 0.0 {
                continue;
            }
            let new_lambda = (lambda[i] - residual[i] / diagonal).max(0.0);
            let change = new_lambda - lambda[i];
            if change == 0.0 {
                continue;
            }
            lambda[i] = new_lambda;
            max_change = max_change.max(change.abs());
            for (j, residual_j) in residual.iter_mut().enumerate() {
                *residual_j += matrix[j][i] * change;
            }
            residual[i] += regs[i] * change;
        }
        if max_change <= 1e-12 {
            break;
        }
    }
    for (i, point) in manifold.points.iter_mut().enumerate() {
        let applied = lambda[i] - point.normal_impulse;
        point.normal_impulse = lambda[i];
        if applied != 0.0 {
            let (r_a, r_b) = offsets[i];
            let impulse = point.normal * applied;
            apply_velocity_impulse(&mut scene.bodies[point.a], r_a, -impulse);
            apply_velocity_impulse(&mut scene.bodies[point.b], r_b, impulse);
        }
    }
}

/// Block solve of one manifold's accumulated friction impulses:
/// projected Gauss-Seidel on the exact point-to-point tangent
/// mass matrix, each point's accumulated tangent impulse clamped
/// to its Coulomb cone `μ·λ_n` (μ_s sticking, μ_d sliding, by the
/// point's slip speed at the start of the solve). Solving the
/// corner points as a block keeps the friction distribution
/// near-symmetric on a symmetric contact; per-point sweeps skew
/// it, the skew torques the body into yaw, and the yaw slip then
/// wastes cone budget (measured sliding stop +5% long).
fn solve_manifold_friction_velocity(
    scene: &mut RigidScene,
    manifold: &mut ContactManifold,
    settings: &RigidSolverSettings,
) {
    let n = manifold.points.len();
    if n == 0 || (settings.static_friction <= 0.0 && settings.dynamic_friction <= 0.0) {
        return;
    }
    let offsets: Vec<(DVec3, DVec3)> = manifold
        .points
        .iter()
        .map(|point| point_offsets(scene, point))
        .collect();
    // Sliding friction direction is the manifold-mean slip
    // direction, common to all points: Coulomb friction opposes
    // the slip direction with magnitude μ_d·λ_n per point.
    // Solving each point's friction as the impulse that would
    // cancel its local slip velocity skews the direction through
    // the anisotropic tangent mass matrix (off-diagonal coupling
    // at a box corner), and the cone clamp then wastes ~6% of
    // the budget on lateral components (measured sliding stop
    // +5-6% long). Sticking friction (mean slip at most the
    // threshold) keeps the full matrix block solve below.
    let mean_slip: DVec3 = manifold
        .points
        .iter()
        .enumerate()
        .map(|(i, point)| {
            let (r_a, r_b) = offsets[i];
            let relative_velocity =
                scene.bodies[point.b].velocity_at(r_b) - scene.bodies[point.a].velocity_at(r_a);
            relative_velocity - point.normal * relative_velocity.dot(point.normal)
        })
        .sum::<DVec3>()
        / n as f64;
    if mean_slip.length() > STATIC_FRICTION_SLIP_THRESHOLD_M_S && settings.dynamic_friction > 0.0 {
        solve_manifold_sliding_friction(scene, manifold, settings, &offsets, mean_slip);
        return;
    }
    // Common tangent basis (all points share the pair normal).
    let normal = manifold.points[0].normal;
    let helper = if normal.x.abs() < 0.9 {
        DVec3::X
    } else {
        DVec3::Y
    };
    let t1 = normal.cross(helper).normalize();
    let t2 = normal.cross(t1).normalize();
    let tangents = [t1, t2];
    // Mass blocks M[i][j]: relative tangential velocity change at
    // point i (components) from unit tangent impulses at point j.
    let mut matrix = vec![vec![[[0.0; 2]; 2]; n]; n];
    for (j, point_j) in manifold.points.iter().enumerate() {
        let (r_aj, r_bj) = offsets[j];
        let inv_mass_sum = inv_mass(&scene.bodies[point_j.a]) + inv_mass(&scene.bodies[point_j.b]);
        for (col, tangent) in tangents.iter().enumerate() {
            let delta_omega_b = inv_inertia_world(&scene.bodies[point_j.b], r_bj.cross(*tangent));
            let delta_omega_a = inv_inertia_world(&scene.bodies[point_j.a], r_aj.cross(*tangent));
            for (i, _) in manifold.points.iter().enumerate() {
                let (r_ai, r_bi) = offsets[i];
                let delta_relative =
                    *tangent * inv_mass_sum + delta_omega_b.cross(r_bi) + delta_omega_a.cross(r_ai);
                for (row, row_tangent) in tangents.iter().enumerate() {
                    matrix[i][j][row][col] = row_tangent.dot(delta_relative);
                }
            }
        }
    }
    // Slip velocity residual per point and cone per point.
    let mut residual: Vec<[f64; 2]> = Vec::with_capacity(n);
    let mut cones: Vec<f64> = Vec::with_capacity(n);
    for (i, point) in manifold.points.iter().enumerate() {
        let (r_a, r_b) = offsets[i];
        let relative_velocity =
            scene.bodies[point.b].velocity_at(r_b) - scene.bodies[point.a].velocity_at(r_a);
        let tangential = relative_velocity - point.normal * relative_velocity.dot(point.normal);
        residual.push([tangential.dot(t1), tangential.dot(t2)]);
        let mu = if tangential.length() > STATIC_FRICTION_SLIP_THRESHOLD_M_S {
            settings.dynamic_friction
        } else {
            settings.static_friction
        };
        cones.push(mu * point.normal_impulse);
    }
    let mut lambda: Vec<[f64; 2]> = manifold
        .points
        .iter()
        .map(|point| [point.tangent_impulse.dot(t1), point.tangent_impulse.dot(t2)])
        .collect();
    // Diagonal regularisation, as in the normal block solve:
    // decays the friction distribution's null component, capped
    // so `reg * cone` stays under 1e-3 m/s of slip residual at
    // any mass scale (see the normal solve).
    const FRICTION_REGULARISATION: f64 = 0.02;
    let friction_reg = {
        let scale = cones.iter().copied().fold(0.0_f64, f64::max);
        if scale > 0.0 {
            FRICTION_REGULARISATION.min(1e-3 / scale)
        } else {
            FRICTION_REGULARISATION
        }
    };
    for (i, residual_i) in residual.iter_mut().enumerate() {
        residual_i[0] += friction_reg * lambda[i][0];
        residual_i[1] += friction_reg * lambda[i][1];
    }
    for _ in 0..32 {
        let mut max_change = 0.0_f64;
        for i in 0..n {
            let mut diagonal = matrix[i][i];
            diagonal[0][0] += friction_reg;
            diagonal[1][1] += friction_reg;
            let Some(delta) = solve_tangent_mass(diagonal, [-residual[i][0], -residual[i][1]])
            else {
                continue;
            };
            let mut new_lambda = [lambda[i][0] + delta[0], lambda[i][1] + delta[1]];
            let magnitude = (new_lambda[0] * new_lambda[0] + new_lambda[1] * new_lambda[1]).sqrt();
            if magnitude > cones[i] {
                if cones[i] <= 0.0 {
                    new_lambda = [0.0, 0.0];
                } else {
                    new_lambda = [
                        new_lambda[0] * cones[i] / magnitude,
                        new_lambda[1] * cones[i] / magnitude,
                    ];
                }
            }
            let change = [new_lambda[0] - lambda[i][0], new_lambda[1] - lambda[i][1]];
            if change == [0.0, 0.0] {
                continue;
            }
            lambda[i] = new_lambda;
            max_change = max_change.max(change[0].abs()).max(change[1].abs());
            for j in 0..n {
                for row in 0..2 {
                    residual[j][row] +=
                        matrix[j][i][row][0] * change[0] + matrix[j][i][row][1] * change[1];
                }
            }
            residual[i][0] += friction_reg * change[0];
            residual[i][1] += friction_reg * change[1];
        }
        if max_change <= 1e-12 {
            break;
        }
    }
    for (i, point) in manifold.points.iter_mut().enumerate() {
        let new_tangent = t1 * lambda[i][0] + t2 * lambda[i][1];
        let applied = new_tangent - point.tangent_impulse;
        point.tangent_impulse = new_tangent;
        if applied != DVec3::ZERO {
            let (r_a, r_b) = offsets[i];
            apply_velocity_impulse(&mut scene.bodies[point.a], r_a, -applied);
            apply_velocity_impulse(&mut scene.bodies[point.b], r_b, applied);
        }
    }
}

/// Sliding friction for one manifold: scalar accumulated impulse
/// per point along the common slip direction `mean_slip`,
/// projected Gauss-Seidel on the exact point-to-point coupling
/// along that direction, each point clamped to `μ_d·λ_n`.
fn solve_manifold_sliding_friction(
    scene: &mut RigidScene,
    manifold: &mut ContactManifold,
    settings: &RigidSolverSettings,
    offsets: &[(DVec3, DVec3)],
    mean_slip: DVec3,
) {
    let n = manifold.points.len();
    let direction = mean_slip.normalize();
    // Coupling matrix along the slip direction.
    let mut matrix = vec![vec![0.0; n]; n];
    for (j, point_j) in manifold.points.iter().enumerate() {
        let (r_aj, r_bj) = offsets[j];
        let inv_mass_sum = inv_mass(&scene.bodies[point_j.a]) + inv_mass(&scene.bodies[point_j.b]);
        let delta_omega_b = inv_inertia_world(&scene.bodies[point_j.b], r_bj.cross(direction));
        let delta_omega_a = inv_inertia_world(&scene.bodies[point_j.a], r_aj.cross(direction));
        for (i, _) in manifold.points.iter().enumerate() {
            let (r_ai, r_bi) = offsets[i];
            let delta_relative =
                direction * inv_mass_sum + delta_omega_b.cross(r_bi) + delta_omega_a.cross(r_ai);
            matrix[i][j] = direction.dot(delta_relative);
        }
    }
    let mut residual: Vec<f64> = manifold
        .points
        .iter()
        .enumerate()
        .map(|(i, point)| {
            let (r_a, r_b) = offsets[i];
            let relative_velocity =
                scene.bodies[point.b].velocity_at(r_b) - scene.bodies[point.a].velocity_at(r_a);
            relative_velocity.dot(direction)
        })
        .collect();
    let mut lambda: Vec<f64> = manifold
        .points
        .iter()
        .map(|point| point.tangent_impulse.dot(direction))
        .collect();
    let cones: Vec<f64> = manifold
        .points
        .iter()
        .map(|point| settings.dynamic_friction * point.normal_impulse)
        .collect();
    for _ in 0..32 {
        let mut max_change = 0.0_f64;
        for i in 0..n {
            if matrix[i][i] <= 0.0 {
                continue;
            }
            let new_lambda = (lambda[i] - residual[i] / matrix[i][i]).clamp(-cones[i], cones[i]);
            let change = new_lambda - lambda[i];
            if change == 0.0 {
                continue;
            }
            lambda[i] = new_lambda;
            max_change = max_change.max(change.abs());
            for (j, residual_j) in residual.iter_mut().enumerate() {
                *residual_j += matrix[j][i] * change;
            }
        }
        if max_change <= 1e-12 {
            break;
        }
    }
    for (i, point) in manifold.points.iter_mut().enumerate() {
        let new_tangent = direction * lambda[i];
        let applied = new_tangent - point.tangent_impulse;
        point.tangent_impulse = new_tangent;
        if applied != DVec3::ZERO {
            let (r_a, r_b) = offsets[i];
            apply_velocity_impulse(&mut scene.bodies[point.a], r_a, -applied);
            apply_velocity_impulse(&mut scene.bodies[point.b], r_b, applied);
        }
    }
}

/// One contact point addressed inside the manifold list, for the
/// global coupled solve.
#[derive(Clone, Copy)]
struct GlobalPointRef {
    manifold: usize,
    point: usize,
}

/// One coupled group's support selection for a substep
/// (refresh cycle 10): the manifolds with at least one point
/// in the coupled subset, the selected points themselves
/// (the coupled solve's variables, in group manifold order),
/// and the unselected points of those manifolds (decimation
/// remainder: warm-started and friction-solved per manifold,
/// but not coupled variables and not position-corrected —
/// see the position phase for the measured reason).
/// Manifolds with no selected point are lateral and keep the
/// per-manifold solve whole.
struct SupportSelection {
    manifolds: Vec<usize>,
    refs: Vec<GlobalPointRef>,
}

/// Deterministic farthest-point decimation of one manifold's
/// points to at most `keep` (refresh cycle 10): start from
/// the point farthest from the anchor centroid, then greedily
/// add the point farthest from those already kept (ties by
/// lowest index), so a yawed octagonal patch keeps four
/// spread corners that still span the patch's torque arms.
/// Returns point indices in manifold order.
fn decimate_manifold_points(
    scene: &RigidScene,
    manifold: &ContactManifold,
    keep: usize,
) -> Vec<usize> {
    let n = manifold.points.len();
    if n <= keep {
        return (0..n).collect();
    }
    let anchors: Vec<DVec3> = manifold
        .points
        .iter()
        .map(|point| (point_a(scene, point) + point_b(scene, point)) * 0.5)
        .collect();
    let centroid: DVec3 = anchors.iter().copied().sum::<DVec3>() / n as f64;
    let mut kept: Vec<usize> = Vec::with_capacity(keep);
    let mut first = 0usize;
    let mut first_dist = -1.0_f64;
    for (index, anchor) in anchors.iter().enumerate() {
        let dist = (*anchor - centroid).length_squared();
        if dist > first_dist {
            first_dist = dist;
            first = index;
        }
    }
    kept.push(first);
    while kept.len() < keep {
        let mut best = usize::MAX;
        let mut best_dist = -1.0_f64;
        for (index, anchor) in anchors.iter().enumerate() {
            if kept.contains(&index) {
                continue;
            }
            let dist = kept
                .iter()
                .map(|&other| (*anchor - anchors[other]).length_squared())
                .fold(f64::INFINITY, f64::min);
            if dist > best_dist {
                best_dist = dist;
                best = index;
            }
        }
        kept.push(best);
    }
    kept.sort_unstable();
    kept
}

fn global_point_refs(manifolds: &[ContactManifold], indices: &[usize]) -> Vec<GlobalPointRef> {
    let mut refs = Vec::new();
    for &manifold in indices {
        for point in 0..manifolds[manifold].points.len() {
            refs.push(GlobalPointRef { manifold, point });
        }
    }
    refs
}

/// One coupled contact group: manifolds connected through
/// dynamic bodies (see the grouping note in `step`). Manifolds
/// between two non-dynamic bodies form singleton groups; they
/// move nothing and take the per-manifold path in effect.
struct CoupledGroup {
    manifolds: Vec<usize>,
    points: usize,
}

fn coupled_contact_groups(scene: &RigidScene, manifolds: &[ContactManifold]) -> Vec<CoupledGroup> {
    let dynamic = |index: usize| scene.bodies[index].state == BodyState::Dynamic;
    let n = scene.bodies.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for manifold in manifolds {
        if dynamic(manifold.a) && dynamic(manifold.b) {
            let (ra, rb) = (find(&mut parent, manifold.a), find(&mut parent, manifold.b));
            if ra != rb {
                let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                parent[hi] = lo;
            }
        }
    }
    // Groups in first-manifold order, manifolds in original
    // order within a group: deterministic for a given contact
    // set, like the rest of the solve.
    let mut keyed: Vec<(Option<usize>, CoupledGroup)> = Vec::new();
    for (index, manifold) in manifolds.iter().enumerate() {
        let key = if dynamic(manifold.a) {
            Some(find(&mut parent, manifold.a))
        } else if dynamic(manifold.b) {
            Some(find(&mut parent, manifold.b))
        } else {
            None
        };
        match keyed
            .iter_mut()
            .find(|(existing, _)| key.is_some() && *existing == key)
        {
            Some((_, group)) => {
                group.manifolds.push(index);
                group.points += manifold.points.len();
            }
            None => keyed.push((
                key,
                CoupledGroup {
                    manifolds: vec![index],
                    points: manifold.points.len(),
                },
            )),
        }
    }
    keyed.into_iter().map(|(_, group)| group).collect()
}

/// Velocity change at offset `r_point` on `body` from a velocity
/// impulse applied at offset `r_impulse` on the same body.
/// Non-dynamic bodies do not move.
fn velocity_change_at(body: &RigidBody, r_point: DVec3, r_impulse: DVec3, impulse: DVec3) -> DVec3 {
    impulse * inv_mass(body) + inv_inertia_world(body, r_impulse.cross(impulse)).cross(r_point)
}

/// Coupled impulse matrix for arbitrary per-variable impulse
/// directions: `M[i][j]` is the relative velocity (or, for
/// positional impulses, anchor displacement) change at variable
/// `i`'s point along `directions[i]`, from a unit impulse along
/// `directions[j]` at variable `j`'s point (on B, negated on A),
/// through whichever bodies the two points share. Variables may
/// repeat a point (the stick solve uses two tangent variables
/// per point). Also returns each variable's anchor offsets.
fn global_impulse_matrix(
    scene: &RigidScene,
    manifolds: &[ContactManifold],
    refs: &[GlobalPointRef],
    directions: &[DVec3],
) -> (Vec<Vec<f64>>, Vec<(DVec3, DVec3)>) {
    let offsets: Vec<(DVec3, DVec3)> = refs
        .iter()
        .map(|r| point_offsets(scene, &manifolds[r.manifold].points[r.point]))
        .collect();
    let n = refs.len();
    let mut matrix = vec![vec![0.0; n]; n];
    for (j, ref_j) in refs.iter().enumerate() {
        let point_j = &manifolds[ref_j.manifold].points[ref_j.point];
        for (i, ref_i) in refs.iter().enumerate() {
            let point_i = &manifolds[ref_i.manifold].points[ref_i.point];
            let mut delta_relative = DVec3::ZERO;
            // Impulse +direction on body B_j, -direction on A_j.
            for (body_index, sign) in [(point_j.b, 1.0), (point_j.a, -1.0)] {
                let r_impulse = if body_index == point_j.b {
                    offsets[j].1
                } else {
                    offsets[j].0
                };
                let impulse = directions[j] * sign;
                let body = &scene.bodies[body_index];
                if point_i.b == body_index {
                    delta_relative += velocity_change_at(body, offsets[i].1, r_impulse, impulse);
                }
                if point_i.a == body_index {
                    delta_relative -= velocity_change_at(body, offsets[i].0, r_impulse, impulse);
                }
            }
            matrix[i][j] = directions[i].dot(delta_relative);
        }
    }
    (matrix, offsets)
}

/// Minimum-norm solution of `M x = rhs` on the free variable
/// subset, by eigendecomposition with null eigenvalues
/// truncated (see `solve_contact_lcp` for why). Fixed variables
/// contribute through `rhs` as adjusted by the caller.
fn min_norm_solve(matrix: &[Vec<f64>], rhs: &[f64], free: &[bool]) -> Vec<f64> {
    let n = rhs.len();
    let free_index: Vec<usize> = (0..n).filter(|&i| free[i]).collect();
    let mut x = vec![0.0; n];
    if free_index.is_empty() {
        return x;
    }
    let subsystem: Vec<Vec<f64>> = free_index
        .iter()
        .map(|&i| free_index.iter().map(|&j| matrix[i][j]).collect())
        .collect();
    let (eigenvalues, eigenvectors) = symmetric_eigendecomposition(&subsystem);
    let max_eigenvalue = eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    let m = free_index.len();
    let mut free_x = vec![0.0; m];
    for mode in 0..m {
        if eigenvalues[mode] <= 1e-10 * max_eigenvalue {
            continue;
        }
        let coefficient = (0..m)
            .map(|row| eigenvectors[row][mode] * rhs[free_index[row]])
            .sum::<f64>()
            / eigenvalues[mode];
        for row in 0..m {
            free_x[row] += coefficient * eigenvectors[row][mode];
        }
    }
    for (col, &i) in free_index.iter().enumerate() {
        x[i] = free_x[col];
    }
    x
}

/// Eigendecomposition of a symmetric matrix by cyclic Jacobi
/// rotations (Golub & Van Loan, *Matrix Computations*): returns
/// `(eigenvalues, eigenvectors)` with eigenvector `i` as column
/// `i` of the second matrix. Deterministic sweep order; the
/// contact mass matrix is symmetric positive semidefinite, and
/// its near-zero eigenvalues are exactly the redundant-contact
/// null space (checkerboard distributions over coplanar points)
/// that the LCP solve must not amplify.
fn symmetric_eigendecomposition(matrix: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = matrix.len();
    let mut a = matrix.to_vec();
    let mut v = vec![vec![0.0; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let scale = (0..n).map(|i| a[i][i].abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return (vec![0.0; n], v);
    }
    for _sweep in 0..100 {
        let off_diagonal = (0..n)
            .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum::<f64>()
            .sqrt();
        if off_diagonal <= 1e-14 * scale {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                if a[p][q].abs() <= 1e-300 {
                    continue;
                }
                // Rotation that annihilates a[p][q] (stable
                // tangent formula, Numerical Recipes form).
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in a.iter_mut() {
                    let (akp, akq) = (row[p], row[q]);
                    row[p] = c * akp - s * akq;
                    row[q] = s * akp + c * akq;
                }
                let (rows_before_q, rows_from_q) = a.split_at_mut(q);
                for (apk, aqk) in rows_before_q[p].iter_mut().zip(rows_from_q[0].iter_mut()) {
                    let (old_p, old_q) = (*apk, *aqk);
                    *apk = c * old_p - s * old_q;
                    *aqk = s * old_p + c * old_q;
                }
                for row in v.iter_mut() {
                    let (vkp, vkq) = (row[p], row[q]);
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i][i]).collect(), v)
}

/// Solves the contact LCP `w = q + M·λ`, `w >= 0`, `λ >= 0`,
/// `w·λ = 0` by a deterministic active-set method: guess the
/// active set (points with a warm impulse or a negative `q`),
/// solve the equality system on it directly, drop the most
/// negative impulse or add the most violated constraint, repeat.
/// Direct equality solves are what make the result independent
/// of mass ratio: the coupled matrix's condition number grows
/// with the ratio, but f64 carries that to at least 10^7:1
/// (measured), while iterative sweeps need O(ratio) iterations.
///
/// The equality system is singular by design (four coplanar
/// face-corner points span only force + two torques; the
/// checkerboard distribution is a null vector), so it is solved
/// in the minimum-norm sense by eigendecomposition with the
/// null eigenvalues truncated (see the solve site): no
/// checkerboard skew for the friction cone to waste, and no
/// compliance sink at any mass scale or ratio, unlike a fixed
/// absolute regularisation. Iteration is capped; on exhaustion
/// the last clamped iterate is returned (still a valid impulse
/// set, just not fully converged), never a panic or a NaN.
fn solve_contact_lcp(matrix: &[Vec<f64>], q: &[f64], initial: &[f64]) -> Vec<f64> {
    let n = q.len();
    let mut lambda = vec![0.0; n];
    if n == 0 {
        return lambda;
    }
    let q_scale = q.iter().copied().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let w_tolerance = 1e-10 * (1.0 + q_scale);
    let mut active: Vec<bool> = (0..n)
        .map(|i| matrix[i][i] > 0.0 && (initial[i] > 0.0 || q[i] < 0.0))
        .collect();
    for _ in 0..(8 * n + 32) {
        let active_index: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
        lambda = vec![0.0; n];
        if !active_index.is_empty() {
            // Minimum-norm equality solve on the active set (see
            // `min_norm_solve`): the truncated directions are
            // the redundant-contact null space (checkerboard
            // distributions), whose component of `q` is
            // inconsistent round-off/tilt noise that a plain
            // inverse amplifies into huge alternating impulses,
            // after which the active set drops corners and the
            // surviving vertex solution torques the stack over
            // (measured, refresh cycle 6). The heavy-stack mode
            // eigenvalue is `diag / mass_ratio`, so truncation at
            // 1e-10 relative keeps it exact to a 10^10:1 ratio.
            let rhs: Vec<f64> = q.iter().map(|value| -value).collect();
            lambda = min_norm_solve(matrix, &rhs, &active);
        }
        // Drop the most negative active impulse, if any is
        // negative past a scale-relative tolerance.
        let lambda_scale = lambda
            .iter()
            .copied()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let most_negative = (0..n)
            .filter(|&i| active[i] && lambda[i] < -1e-9 * lambda_scale.max(1e-300))
            .min_by(|&a, &b| lambda[a].total_cmp(&lambda[b]));
        if let Some(i) = most_negative {
            active[i] = false;
            continue;
        }
        for value in lambda.iter_mut() {
            *value = value.max(0.0);
        }
        // Add the most violated inactive constraint, if any.
        let mut worst: Option<(usize, f64)> = None;
        for i in 0..n {
            if active[i] || matrix[i][i] <= 0.0 {
                continue;
            }
            let w = q[i] + (0..n).map(|j| matrix[i][j] * lambda[j]).sum::<f64>();
            if w < -w_tolerance && worst.is_none_or(|(_, best)| w < best) {
                worst = Some((i, w));
            }
        }
        match worst {
            Some((i, _)) => active[i] = true,
            None => break,
        }
    }
    for value in lambda.iter_mut() {
        *value = value.max(0.0);
    }
    lambda
}


/// Matrix-free coupled impulse operator for one island past the
/// dense cap (refresh cycle 8): the coupled mass matrix is
/// `M = J * M_body^-1 * J^T`, where each variable is an impulse
/// along a stated direction at a contact point (on B, negated on
/// A), so `M * x` is one net-impulse/net-torque accumulation per
/// body followed by one relative-velocity read per variable —
/// O(variables + bodies) time and memory, no variables-squared
/// matrix. Variable order is the caller's deterministic ref
/// order (manifolds in group order, points in manifold order),
/// like the dense solve. The diagonal (Jacobi preconditioner) is
/// the exact generalized inverse mass per variable.
struct CoupledOperator {
    /// Diagonal regularisation added to `M` (friction solve
    /// only; 0 elsewhere).
    regularisation: f64,
    /// Per variable: body slots of A and B, anchor offsets, and
    /// impulse direction.
    a_slot: Vec<usize>,
    b_slot: Vec<usize>,
    r_a: Vec<DVec3>,
    r_b: Vec<DVec3>,
    directions: Vec<DVec3>,
    diagonal: Vec<f64>,
    /// Per touched body slot: inverse mass (0 when not dynamic)
    /// and world-space inverse inertia as columns.
    inv_mass: Vec<f64>,
    inv_inertia_columns: Vec<[DVec3; 3]>,
    /// Apply scratch, reused across iterations.
    net_impulse: Vec<DVec3>,
    net_torque: Vec<DVec3>,
    delta_velocity: Vec<DVec3>,
    delta_angular_velocity: Vec<DVec3>,
    /// Diagonal regularisation fraction (0 for the normal LCP;
    /// `ITERATIVE_TANGENTIAL_REGULARISATION` for the tangential
    /// equality systems, refresh cycle 9).
    reg_eps: f64,
}

impl CoupledOperator {
    fn new(
        scene: &RigidScene,
        manifolds: &[ContactManifold],
        refs: &[GlobalPointRef],
        directions: &[DVec3],
        reg_eps: f64,
    ) -> (Self, Vec<(DVec3, DVec3)>) {
        let offsets: Vec<(DVec3, DVec3)> = refs
            .iter()
            .map(|r| point_offsets(scene, &manifolds[r.manifold].points[r.point]))
            .collect();
        let mut slot_of_body: Vec<Option<usize>> = vec![None; scene.bodies.len()];
        let mut inv_masses: Vec<f64> = Vec::new();
        let mut inv_inertia_columns: Vec<[DVec3; 3]> = Vec::new();
        let slot = |body_index: usize,
                        slot_of_body: &mut Vec<Option<usize>>,
                        inv_masses: &mut Vec<f64>,
                        inv_inertia_columns: &mut Vec<[DVec3; 3]>|
         -> usize {
            if let Some(slot) = slot_of_body[body_index] {
                return slot;
            }
            let body = &scene.bodies[body_index];
            let slot = inv_masses.len();
            slot_of_body[body_index] = Some(slot);
            inv_masses.push(inv_mass(body));
            inv_inertia_columns.push([
                inv_inertia_world(body, DVec3::X),
                inv_inertia_world(body, DVec3::Y),
                inv_inertia_world(body, DVec3::Z),
            ]);
            slot
        };
        let mut a_slot = Vec::with_capacity(refs.len());
        let mut b_slot = Vec::with_capacity(refs.len());
        let mut diagonal = Vec::with_capacity(refs.len());
        for (index, r) in refs.iter().enumerate() {
            let point = &manifolds[r.manifold].points[r.point];
            a_slot.push(slot(
                point.a,
                &mut slot_of_body,
                &mut inv_masses,
                &mut inv_inertia_columns,
            ));
            b_slot.push(slot(
                point.b,
                &mut slot_of_body,
                &mut inv_masses,
                &mut inv_inertia_columns,
            ));
            diagonal.push(
                generalized_inv_mass(&scene.bodies[point.a], offsets[index].0, directions[index])
                    + generalized_inv_mass(
                        &scene.bodies[point.b],
                        offsets[index].1,
                        directions[index],
                    ),
            );
        }
        let r_a: Vec<DVec3> = offsets.iter().map(|o| o.0).collect();
        let r_b: Vec<DVec3> = offsets.iter().map(|o| o.1).collect();
        let bodies = inv_masses.len();
        (
            Self {
                regularisation: 0.0,
                a_slot,
                b_slot,
                r_a,
                r_b,
                directions: directions.to_vec(),
                diagonal,
                inv_mass: inv_masses,
                inv_inertia_columns,
                net_impulse: vec![DVec3::ZERO; bodies],
                net_torque: vec![DVec3::ZERO; bodies],
                delta_velocity: vec![DVec3::ZERO; bodies],
                delta_angular_velocity: vec![DVec3::ZERO; bodies],
                reg_eps,
            },
            offsets,
        )
    }

    /// `out = M * x` (see the struct docs for the factorization).
    fn apply(&mut self, x: &[f64], out: &mut [f64]) {
        for value in self.net_impulse.iter_mut() {
            *value = DVec3::ZERO;
        }
        for value in self.net_torque.iter_mut() {
            *value = DVec3::ZERO;
        }
        for (index, &value) in x.iter().enumerate() {
            if value == 0.0 {
                continue;
            }
            let impulse = self.directions[index] * value;
            let (a, b) = (self.a_slot[index], self.b_slot[index]);
            self.net_impulse[b] += impulse;
            self.net_torque[b] += self.r_b[index].cross(impulse);
            self.net_impulse[a] -= impulse;
            self.net_torque[a] -= self.r_a[index].cross(impulse);
        }
        for slot in 0..self.inv_mass.len() {
            self.delta_velocity[slot] = self.net_impulse[slot] * self.inv_mass[slot];
            let torque = self.net_torque[slot];
            let columns = self.inv_inertia_columns[slot];
            self.delta_angular_velocity[slot] =
                columns[0] * torque.x + columns[1] * torque.y + columns[2] * torque.z;
        }
        for (index, out_value) in out.iter_mut().enumerate() {
            let (a, b) = (self.a_slot[index], self.b_slot[index]);
            let relative = (self.delta_velocity[b]
                + self.delta_angular_velocity[b].cross(self.r_b[index]))
                - (self.delta_velocity[a]
                    + self.delta_angular_velocity[a].cross(self.r_a[index]));
            *out_value = self.directions[index].dot(relative)
                + self.regularisation * x[index];
        }
        if self.reg_eps > 0.0 {
            for (index, out_value) in out.iter_mut().enumerate() {
                *out_value += self.reg_eps * self.diagonal[index] * x[index];
            }
        }
    }
}

/// Outcome of one iterative coupled solve: the impulses, the
/// measured residual in right-hand-side units (m/s or m), and
/// the conjugate-gradient iteration count, so cost and
/// convergence are both stated, never assumed.
struct IterativeOutcome {
    lambda: Vec<f64>,
    residual: f64,
    iterations: usize,
}

/// Solves the equality system `M * lambda = rhs` on the free
/// variables by Jacobi-preconditioned conjugate gradients on the
/// matrix-free operator (refresh cycle 8). `M` is symmetric
/// positive semidefinite with the redundant-contact null space
/// (checkerboard distributions over coplanar points). The
/// initial guess must carry no redundant-contact null
/// component: the iteration cannot move a null-space
/// component that is already present (the operator annihilates
/// it and the residual never sees it), so a warm-started
/// checkerboard skew persists and grows by each substep's
/// round-off until the active set drops corners and the island
/// explodes — measured on a 24-box 10^4:1 tower resting 490
/// steps, then residual 1.4e2 and ejection inside two steps.
/// Callers therefore start from zero, and the
/// iterate's null component stays bounded by the right-hand
/// side's own inconsistency (the dense solve truncates those
/// eigenvalues for the same reason). The position system's
/// right-hand side (anchor gaps) has a real inconsistent
/// component on a pile, where conjugate gradients eventually
/// chases the null space and diverges (measured residual 1e15
/// on a 459-point pile at the iteration cap); the iteration
/// therefore tracks its best iterate by measured residual and
/// stops on stagnation/divergence, returning that iterate with
/// its residual — the same least-squares floor the dense
/// truncation leaves. The small-eigenvalue
/// heavy-stack mode (`diag / mass_ratio`) is still resolved —
/// at a cost growing like the square root of the condition
/// number, which the named iteration/work caps bound and the
/// returned residual measures. Non-free variables return 0 (the
/// caller substitutes fixed values), matching `min_norm_solve`.
fn solve_equality_iterative(
    operator: &mut CoupledOperator,
    rhs: &[f64],
    free: &[bool],
    initial: &[f64],
    tolerance: f64,
    max_iterations: usize,
) -> IterativeOutcome {
    let n = rhs.len();
    let usable: Vec<bool> = (0..n)
        .map(|i| free[i] && operator.diagonal[i] > 0.0)
        .collect();
    let mut lambda: Vec<f64> = (0..n)
        .map(|i| if usable[i] { initial[i] } else { 0.0 })
        .collect();
    let mut applied = vec![0.0; n];
    operator.apply(&lambda, &mut applied);
    let mut residual: Vec<f64> = (0..n)
        .map(|i| if usable[i] { rhs[i] - applied[i] } else { 0.0 })
        .collect();
    let residual_inf = |values: &[f64]| {
        values
            .iter()
            .copied()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()))
    };
    let initial_lambda = lambda.clone();
    let initial_residual = residual_inf(&residual);
    let mut best_lambda = lambda.clone();
    let mut best_residual = initial_residual;
    let mut iterations = 0;
    if initial_residual > tolerance {
        let mut preconditioned: Vec<f64> = (0..n)
            .map(|i| {
                if usable[i] {
                    residual[i] / operator.diagonal[i]
                } else {
                    0.0
                }
            })
            .collect();
        let mut direction = preconditioned.clone();
        let mut rz: f64 = residual
            .iter()
            .zip(&preconditioned)
            .map(|(r, z)| r * z)
            .sum();
        let max_iterations = max_iterations.min(ITERATIVE_COUPLED_MAX_ITERATIONS);
        let mut direction_applied = vec![0.0; n];
        let mut since_improvement = 0usize;
        while iterations < max_iterations {
            operator.apply(&direction, &mut direction_applied);
            let curvature: f64 = direction
                .iter()
                .zip(&direction_applied)
                .map(|(d, md)| d * md)
                .sum();
            // Null-space guard: when the search direction is
            // (near-)annihilated by the operator relative to its
            // Jacobi scale, the remaining residual is the
            // right-hand side's inconsistent component (the part
            // the dense solve's eigenvalue truncation leaves).
            // Stepping anyway divides by ~0 and explodes the
            // iterate — measured on a 459-point pile position
            // system, residual 1e15 at the iteration cap.
            let jacobi_scale: f64 = direction
                .iter()
                .zip(&operator.diagonal)
                .map(|(d, diag)| diag * d * d)
                .sum();
            if curvature <= 1e-12 * jacobi_scale || curvature.is_nan()
                || !curvature.is_finite()
                || rz <= 0.0 || rz.is_nan()
            {
                break;
            }
            let alpha = rz / curvature;
            for i in 0..n {
                lambda[i] += alpha * direction[i];
                if usable[i] {
                    residual[i] -= alpha * direction_applied[i];
                }
            }
            iterations += 1;
            let current_residual = residual_inf(&residual);
            if current_residual < best_residual {
                best_residual = current_residual;
                best_lambda = lambda.clone();
                since_improvement = 0;
            } else {
                since_improvement += 1;
            }
            if current_residual <= tolerance {
                break;
            }
            // Inconsistent-system floor: on a pile the position
            // right-hand side (anchor gaps) has a real component
            // outside the operator's range, so the residual
            // cannot reach the tolerance and conjugate gradients
            // eventually chases the null space and diverges.
            // The best iterate seen is the least-squares-quality
            // answer (the dense truncation leaves the same
            // floor); stop once it has clearly stagnated or the
            // iteration is diverging away from it.
            if since_improvement >= 64 || current_residual > 100.0 * best_residual {
                break;
            }
            for i in 0..n {
                preconditioned[i] = if usable[i] {
                    residual[i] / operator.diagonal[i]
                } else {
                    0.0
                };
            }
            let rz_new: f64 = residual
                .iter()
                .zip(&preconditioned)
                .map(|(r, z)| r * z)
                .sum();
            if rz_new <= 0.0 || !rz_new.is_finite() {
                break;
            }
            let beta = rz_new / rz;
            for i in 0..n {
                direction[i] = preconditioned[i] + beta * direction[i];
                if !usable[i] {
                    direction[i] = 0.0;
                }
            }
            rz = rz_new;
        }
    }
    // Score the best iterate by its true residual (the recursive
    // residual can drift near the null space) and never return
    // worse than the initial guess.
    operator.apply(&best_lambda, &mut applied);
    let true_residual = (0..n)
        .filter(|&i| usable[i])
        .map(|i| (rhs[i] - applied[i]).abs())
        .fold(0.0_f64, f64::max);
    let (lambda, residual) = if true_residual.is_finite() && true_residual <= initial_residual {
        (best_lambda, true_residual)
    } else {
        (initial_lambda, initial_residual)
    };
    IterativeOutcome {
        lambda,
        residual,
        iterations,
    }
}

/// Complementarity residual of an LCP iterate in `w` units:
/// active variables must sit on `w = 0`, inactive variables must
/// not violate `w >= 0`.
fn lcp_residual(lambda: &[f64], w: &[f64]) -> f64 {
    lambda
        .iter()
        .zip(w)
        .map(|(&l, &wi)| if l > 0.0 { wi.abs() } else { (-wi).max(0.0) })
        .fold(0.0_f64, f64::max)
}

/// Solves the contact LCP `w = q + M*lambda`, `w >= 0`,
/// `lambda >= 0`, `w*lambda = 0` on the matrix-free operator by
/// a primal-dual active-set method (refresh cycle 8): the
/// active set is `{i : lambda_i - w_i / M_ii > 0}` (the
/// projected Gauss-Seidel update of each variable, taken as a
/// set), the equality system on it is solved by preconditioned
/// conjugate gradients from a zero guess (see
/// `solve_equality_iterative` for why the warm impulse is not
/// the guess),
/// and the set is re-read until the measured complementarity
/// residual meets the tolerance. Batch set updates are what
/// make this converge where per-manifold Gauss-Seidel does not:
/// support propagation across stack interfaces is inside the
/// equality solve, not across sweeps. The outer iteration is
/// capped; on exhaustion the best clamped iterate seen (by
/// measured residual) is returned with its residual, so a
/// bounded degradation is labelled by the caller, never silent.
fn solve_lcp_iterative(
    operator: &mut CoupledOperator,
    q: &[f64],
    initial: &[f64],
    tolerance_factor: f64,
) -> IterativeOutcome {
    let n = q.len();
    let q_scale = q.iter().copied().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    // 1e-7, not the dense solve's 1e-10: on a pile the
    // active set churns for dozens of outer iterations over
    // points whose impulse is at round-off scale, chasing a
    // complementarity residual far below any measured velocity
    // or penetration (measured 35 outer iterations per position
    // pass on a 459-point pile). The residual is still measured
    // and labelled past COUPLED_SOLVE_RESIDUAL_WARN.
    let tolerance = tolerance_factor * (1.0 + q_scale);
    let mut lambda: Vec<f64> = (0..n)
        .map(|i| {
            if operator.diagonal[i] > 0.0 {
                initial[i].max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    let mut applied = vec![0.0; n];
    let mut best_lambda = lambda.clone();
    let mut best_residual = f64::INFINITY;
    let mut iterations = 0;
    // Total work budget across outer iterations, so a cycling
    // active set cannot multiply the per-solve cap by the outer
    // cap.
    let mut budget = (ITERATIVE_COUPLED_MAX_WORK / n.max(1)).max(256);
    let mut previous_active: Vec<bool> = vec![false; n];
    // Outer cap n + 1, not a fixed 64 (refresh cycle 10): the
    // primal-dual active set grows support one interface per
    // outer iteration in a resting tower (only the ground
    // interface has q < 0 at spawn; each equality solve makes
    // the next interface approach), so a 64-interface subset
    // needs 65 outers and the old cap stopped it one interface
    // short with the top interface unsolved. The shared work
    // budget below is the real bound; each outer iteration
    // also charges its two operator applies against it.
    for outer in 0..=n {
        operator.apply(&lambda, &mut applied);
        let w: Vec<f64> = q.iter().zip(&applied).map(|(qi, mi)| qi + mi).collect();
        // Score the clamped iterate with its own w: scoring it
        // against the unclamped w understates the residual
        // whenever the equality solution has negative entries
        // (measured in the operator/LCP unit test).
        let clamped: Vec<f64> = lambda.iter().map(|v| v.max(0.0)).collect();
        operator.apply(&clamped, &mut applied);
        let clamped_w: Vec<f64> = q.iter().zip(&applied).map(|(qi, mi)| qi + mi).collect();
        let residual = lcp_residual(&clamped, &clamped_w);
        if residual < best_residual {
            best_residual = residual;
            best_lambda = clamped;
        }
        if residual <= tolerance {
            break;
        }
        let active: Vec<bool> = (0..n)
            .map(|i| {
                operator.diagonal[i] > 0.0
                    && (lambda[i] - w[i] / operator.diagonal[i] > 0.0
                        // Seed the first outer iteration with every
                        // non-separating point (refresh cycle 10):
                        // in a resting tower only the ground
                        // interface has q < 0 (internal interfaces
                        // share the gravity velocity, q = 0), so
                        // the primal-dual read alone grows the
                        // active set one interface per outer
                        // iteration and re-solves a growing
                        // equality system each time — quadratic
                        // work that exhausted the budget at 64
                        // interfaces with the top unsolved. A
                        // q <= 0 point is touching or approaching;
                        // if the equality solution wants it open
                        // (lambda < 0) the next outer read drops
                        // it in batch, and the clamped-iterate
                        // scoring above keeps the returned
                        // residual honest either way.
                        || (outer == 0 && q[i] <= 0.0))
            })
            .collect();
        if outer > 0 && active == previous_active {
            // Active set stable but residual above tolerance:
            // the equality solve hit its cap or the null space.
            // The best iterate and its residual are the answer.
            break;
        }
        previous_active = active.clone();
        let rhs: Vec<f64> = q.iter().map(|value| -value).collect();
        if budget == 0 {
            break;
        }
        // Zero start on the first outer iteration (the warm
        // impulse's redundant-contact null component must not
        // enter the equality solve — see
        // `solve_equality_iterative`); later outer iterations
        // warm-start from the previous outer iterate, which a
        // zero-start solve produced inside this same LCP solve,
        // so no null component accumulates across substeps.
        // Re-solving from zero every outer iteration made the
        // work quadratic in stack height: a 64-box tower's
        // active set grows one 4-point interface per outer and
        // the equality cost grows with it, exhausting the
        // 500,000 point-iteration budget at outer ~60 with the
        // top interfaces unsolved (residual 0.164 m/s, the
        // gravity velocity; the tower then fell back past the
        // subset cap as extra manifolds appeared and
        // collapsed — refresh cycle 10, measured). The
        // tangential cone solve already warm-starts this way
        // (cycle 9).
        let initial_guess: Vec<f64> = if outer == 0 {
            vec![0.0; n]
        } else {
            lambda.clone()
        };
        let outcome = solve_equality_iterative(
            operator,
            &rhs,
            &active,
            &initial_guess,
            tolerance,
            budget,
        );
        iterations += outcome.iterations;
        // Charge the two scoring applies at the top of the
        // loop as iteration-equivalents, so the outer cap
        // cannot multiply uncounted O(n) work past the budget.
        budget = budget.saturating_sub(outcome.iterations + 2);
        lambda = outcome.lambda;
    }
    // Final read of the last iterate, which the loop may not
    // have scored (outer-cap exhaustion right after a solve).
    let clamped: Vec<f64> = lambda.iter().map(|v| v.max(0.0)).collect();
    operator.apply(&clamped, &mut applied);
    let w: Vec<f64> = q.iter().zip(&applied).map(|(qi, mi)| qi + mi).collect();
    let residual = lcp_residual(&clamped, &w);
    if residual < best_residual {
        best_residual = residual;
        best_lambda = clamped;
    }
    IterativeOutcome {
        lambda: best_lambda,
        residual: best_residual,
        iterations,
    }
}

/// The coupled system of one island in one of its two linear
/// algebras: the dense matrix (at or below
/// [`GLOBAL_CONTACT_SOLVE_MAX_POINTS`] points, bit-identical to
/// the cycle-6/7 solve) or the matrix-free operator (past the
/// dense cap, refresh cycle 8). Both solve the same LCP and
/// equality systems; only the algebra differs.
enum CoupledSystem {
    Dense(Vec<Vec<f64>>),
    Iterative(Box<CoupledOperator>),
}

impl CoupledSystem {
    fn new(
        scene: &RigidScene,
        manifolds: &[ContactManifold],
        refs: &[GlobalPointRef],
        directions: &[DVec3],
        iterative: bool,
    ) -> (Self, Vec<(DVec3, DVec3)>) {
        Self::new_reg(scene, manifolds, refs, directions, iterative, 0.0)
    }

    fn new_reg(
        scene: &RigidScene,
        manifolds: &[ContactManifold],
        refs: &[GlobalPointRef],
        directions: &[DVec3],
        iterative: bool,
        reg_eps: f64,
    ) -> (Self, Vec<(DVec3, DVec3)>) {
        if iterative {
            let (operator, offsets) =
                CoupledOperator::new(scene, manifolds, refs, directions, reg_eps);
            (Self::Iterative(Box::new(operator)), offsets)
        } else {
            let (matrix, offsets) = global_impulse_matrix(scene, manifolds, refs, directions);
            (Self::Dense(matrix), offsets)
        }
    }

    /// Add diagonal regularisation to the system matrix
    /// (coupled friction solve; see the call site).
    fn add_diagonal(&mut self, regularisation: f64) {
        match self {
            Self::Dense(matrix) => {
                for (i, row) in matrix.iter_mut().enumerate() {
                    row[i] += regularisation;
                }
            }
            Self::Iterative(operator) => {
                operator.regularisation += regularisation;
                for diagonal in operator.diagonal.iter_mut() {
                    *diagonal += regularisation;
                }
            }
        }
    }

    fn is_iterative(&self) -> bool {
        matches!(self, Self::Iterative(_))
    }

    /// `M * x`. The dense summation order matches the original
    /// inline sums, so the dense path stays bit-identical.
    fn apply(&mut self, x: &[f64]) -> Vec<f64> {
        match self {
            Self::Dense(matrix) => (0..x.len())
                .map(|i| (0..x.len()).map(|j| matrix[i][j] * x[j]).sum())
                .collect(),
            Self::Iterative(operator) => {
                let mut out = vec![0.0; x.len()];
                operator.apply(x, &mut out);
                out
            }
        }
    }

    /// `rhs - M * fixed` on the free rows, 0 on fixed rows (the
    /// friction cone active set's adjusted right-hand side). The
    /// dense summation order matches the original inline loop,
    /// so the dense path stays bit-identical.
    fn adjusted_rhs(&mut self, rhs: &[f64], free: &[bool], fixed: &[f64]) -> Vec<f64> {
        match self {
            Self::Dense(matrix) => {
                let n = rhs.len();
                let mut adjusted = rhs.to_vec();
                for i in 0..n {
                    if !free[i] {
                        adjusted[i] = 0.0;
                        continue;
                    }
                    for j in 0..n {
                        if !free[j] {
                            adjusted[i] -= matrix[i][j] * fixed[j];
                        }
                    }
                }
                adjusted
            }
            Self::Iterative(operator) => {
                let mut fixed_applied = vec![0.0; rhs.len()];
                operator.apply(fixed, &mut fixed_applied);
                (0..rhs.len())
                    .map(|i| {
                        if free[i] {
                            rhs[i] - fixed_applied[i]
                        } else {
                            0.0
                        }
                    })
                    .collect()
            }
        }
    }

    /// LCP solve; returns the impulses and the measured residual
    /// (0 on the dense path, whose active set is exact to its
    /// stated tolerance and was never residual-labelled).
    fn solve_lcp(
        &mut self,
        q: &[f64],
        initial: &[f64],
        tolerance_factor: f64,
    ) -> (Vec<f64>, f64) {
        match self {
            Self::Dense(matrix) => (solve_contact_lcp(matrix, q, initial), 0.0),
            Self::Iterative(operator) => {
                let outcome = solve_lcp_iterative(operator, q, initial, tolerance_factor);
                (outcome.lambda, outcome.residual)
            }
        }
    }

    /// Equality solve on the free variables; non-free variables
    /// return 0. The dense path ignores `initial` (minimum-norm
    /// solve, bit-identical); the iterative path warm-starts
    /// from it, so callers must not hand it a cross-substep warm
    /// impulse with a redundant-contact null component (see
    /// `solve_equality_iterative`).
    fn solve_equality(
        &mut self,
        rhs: &[f64],
        free: &[bool],
        initial: &[f64],
        budget: &mut usize,
    ) -> (Vec<f64>, f64) {
        match self {
            Self::Dense(matrix) => (min_norm_solve(matrix, rhs, free), 0.0),
            Self::Iterative(operator) => {
                let scale = rhs
                    .iter()
                    .copied()
                    .fold(0.0_f64, |acc, v| acc.max(v.abs()));
                // The budget is shared across the caller's cone
                // outer iterations (refresh cycle 9): a fresh
                // budget per outer iteration made coupled
                // tangential iteration on a 17-box tower cost
                // >3 s/step. The tolerance is 1e-7, matching the
                // LCP target: 1e-9 chased the redundant-contact
                // null space far below any measured velocity.
                let max_iterations = (*budget).max(1);
                let outcome = solve_equality_iterative(
                    operator,
                    rhs,
                    free,
                    initial,
                    1e-7 * (1.0 + scale),
                    max_iterations,
                );
                *budget = budget.saturating_sub(outcome.iterations);
                (outcome.lambda, outcome.residual)
            }
        }
    }
}

/// Global coupled normal-velocity solve: every manifold's
/// accumulated normal impulses as one LCP (see
/// `solve_contact_lcp`), toward the same restitution targets the
/// per-manifold solve uses. Current velocities already include
/// the warm-started impulses, so `q` is the residual with the
/// warm impulse backed out.
fn solve_global_normal_velocity(
    scene: &mut RigidScene,
    manifolds: &mut [ContactManifold],
    refs: &[GlobalPointRef],
    settings: &RigidSolverSettings,
    iterative: bool,
    dt: f64,
) -> f64 {
    let directions: Vec<DVec3> = refs
        .iter()
        .map(|r| manifolds[r.manifold].points[r.point].normal)
        .collect();
    let (mut system, offsets) = CoupledSystem::new(scene, manifolds, refs, &directions, iterative);
    let initial: Vec<f64> = refs
        .iter()
        .map(|r| manifolds[r.manifold].points[r.point].normal_impulse)
        .collect();
    let backed_out = system.apply(&initial);
    let mut q = vec![0.0; refs.len()];
    for (i, r) in refs.iter().enumerate() {
        let point = &manifolds[r.manifold].points[r.point];
        let (r_a, r_b) = offsets[i];
        let relative_velocity =
            scene.bodies[point.b].velocity_at(r_b) - scene.bodies[point.a].velocity_at(r_a);
        let target = normal_velocity_target(point, settings, dt);
        q[i] = relative_velocity.dot(point.normal) - target - backed_out[i];
    }
    let (lambda, residual) = system.solve_lcp(&q, &initial, 1e-7);
    for (i, r) in refs.iter().enumerate() {
        let point = &mut manifolds[r.manifold].points[r.point];
        let applied = lambda[i] - point.normal_impulse;
        point.normal_impulse = lambda[i];
        if applied != 0.0 {
            let (r_a, r_b) = offsets[i];
            let impulse = point.normal * applied;
            let (a, b) = (point.a, point.b);
            apply_velocity_impulse(&mut scene.bodies[a], r_a, -impulse);
            apply_velocity_impulse(&mut scene.bodies[b], r_b, impulse);
        }
    }
    residual
}

/// Global coupled split-impulse position solve: one LCP closing
/// `POSITION_CORRECTION_BETA` of each penetrating point's gap
/// (push-out clamp applied to the gap, as in the per-point
/// solve), while keeping non-penetrating points out of
/// penetration. The per-pass impulse accumulates into
/// `positional_normal_impulse`, which is what the static-friction
/// stick cone is charged against.
fn solve_global_position_normal(
    scene: &mut RigidScene,
    manifolds: &mut [ContactManifold],
    refs: &[GlobalPointRef],
    iterative: bool,
) -> f64 {
    let directions: Vec<DVec3> = refs
        .iter()
        .map(|r| manifolds[r.manifold].points[r.point].normal)
        .collect();
    let (mut system, offsets) = CoupledSystem::new(scene, manifolds, refs, &directions, iterative);
    let mut q = vec![0.0; refs.len()];
    for (i, r) in refs.iter().enumerate() {
        let point = &manifolds[r.manifold].points[r.point];
        let gap = point_gap_m(scene, point);
        let target_gap = if gap < 0.0 {
            (1.0 - POSITION_CORRECTION_BETA) * gap.max(-MAX_PUSH_OUT_CORRECTION_M)
        } else {
            0.0
        };
        q[i] = gap - target_gap;
    }
    // Position tolerance is looser (1e-5 m): the anchor-gap
    // right-hand side on a pile is inconsistent at that scale
    // and the active set churns chasing it (see
    // `solve_lcp_iterative`).
    let (lambda, residual) = system.solve_lcp(&q, &vec![0.0; refs.len()], 1e-5);
    // Apply the correction aggregated per body (one translation
    // and one rotation), not point by point: at extreme mass
    // ratios the individual positional impulses are at the heavy
    // body's scale, so each one alone would rotate the light
    // body by a large finite angle, and sequential finite
    // rotations do not cancel the way the linearised mass matrix
    // says the opposing impulses should — measured as tilt
    // growing ~10x inside one substep's position passes at
    // 10^4:1, then lateral ejection (refresh cycle 6). The
    // aggregated net impulse is the small quantity the LCP
    // actually solved for.
    let mut net_impulse = vec![DVec3::ZERO; scene.bodies.len()];
    let mut net_torque_impulse = vec![DVec3::ZERO; scene.bodies.len()];
    for (i, r) in refs.iter().enumerate() {
        if lambda[i] == 0.0 {
            continue;
        }
        let point = &mut manifolds[r.manifold].points[r.point];
        point.positional_normal_impulse += lambda[i];
        let (r_a, r_b) = offsets[i];
        let impulse = point.normal * lambda[i];
        let (a, b) = (point.a, point.b);
        net_impulse[a] -= impulse;
        net_torque_impulse[a] -= r_a.cross(impulse);
        net_impulse[b] += impulse;
        net_torque_impulse[b] += r_b.cross(impulse);
    }
    apply_aggregated_position_impulse(scene, &net_impulse, &net_torque_impulse);
    residual
}

/// Applies a positional impulse `impulse` [kg·m] at offset `r`:
/// translation by `inv_m * impulse`, rotation by `I⁻¹(r × impulse)`.
/// Dynamic bodies only.
fn apply_position_impulse(body: &mut RigidBody, r: DVec3, impulse: DVec3) {
    if body.state != BodyState::Dynamic {
        return;
    }
    body.position_m += impulse * body.inv_mass;
    let delta_theta = inv_inertia_world(body, r.cross(impulse));
    let angle = delta_theta.length();
    if angle > 0.0 {
        let delta = DQuat::from_axis_angle(delta_theta / angle, angle);
        body.rotation = (delta * body.rotation).normalize();
    }
}

/// Split-impulse normal position correction for one manifold
/// point: accumulated positional impulse (clamped `>= 0`) drives
/// the anchor gap to zero, with the gap recomputed from current
/// positions on every call — the feedback that keeps the
/// correction from overshooting past closure through the
/// rotational coupling between face-corner points. Penetration
/// deeper than [`MAX_PUSH_OUT_CORRECTION_M`] is corrected over
/// several substeps (push-out clamp). Slop-only points (gap
/// already positive, no penetration at detection) are skipped
/// until they penetrate, so they cannot make a body hover.
fn solve_point_position_normal(scene: &mut RigidScene, point: &mut ManifoldPoint) {
    // Gated on the current (post-integration) gap, not the
    // detection depth: an exactly-touching interface has depth 0
    // at detection and only penetrates when positions integrate.
    let gap = point_gap_m(scene, point).max(-MAX_PUSH_OUT_CORRECTION_M);
    let (r_a, r_b) = point_offsets(scene, point);
    let w_n = generalized_inv_mass(&scene.bodies[point.a], r_a, point.normal)
        + generalized_inv_mass(&scene.bodies[point.b], r_b, point.normal);
    if w_n <= 0.0 {
        return;
    }
    let delta_lambda = -POSITION_CORRECTION_BETA * gap / w_n;
    let new_lambda = (point.positional_normal_impulse + delta_lambda).max(0.0);
    let applied = new_lambda - point.positional_normal_impulse;
    point.positional_normal_impulse = new_lambda;
    if applied != 0.0 {
        let impulse = point.normal * applied;
        apply_position_impulse(&mut scene.bodies[point.a], r_a, -impulse);
        apply_position_impulse(&mut scene.bodies[point.b], r_b, impulse);
    }
}

/// Dense coupled-friction QP by projected Gauss-Seidel
/// (refresh cycle 10): minimise
/// `1/2 lambda^T (M + reg I) lambda - rhs^T lambda` subject to
/// the per-point Coulomb cones, where `rhs = M lambda_current -
/// v_t` so the gradient is the post-solve slip residual. The
/// KKT conditions are Coulomb friction given the normal
/// impulses: inside the cone the slip residual is zero, on the
/// cone boundary it opposes the friction impulse.
///
/// This replaces the equality-plus-clip active set on the dense
/// path, whose minimum-norm equality compromise is the wrong
/// metric when slip cannot be cancelled at every interface at
/// once: a heavy body sliding on a light one needs only a small
/// friction impulse to accelerate the light body to half the
/// heavy body's speed (slip at both interfaces, friction far
/// inside its cone), and the equality solve selects exactly
/// that, dragging the light body until it squirts out. The QP
/// objective weights the slip residual by the coupled mass
/// matrix instead, so friction builds toward the cone boundary
/// at the sliding interface and the normal distribution can
/// shift across alternation rounds (see
/// [`SLIDING_COUPLED_ALTERNATION_ROUNDS`]). The capped diagonal
/// regularisation is already in `matrix` (cycle-9 form, decays
/// the checkerboard null component). Warm-started from the
/// current accumulated impulse projected onto the cones;
/// sweeps are bounded and stop on a scaled change tolerance.
fn solve_friction_qp_dense(
    matrix: &[Vec<f64>],
    rhs: &[f64],
    cones: &[f64],
    current: &[f64],
) -> Vec<f64> {
    let n = rhs.len();
    let mut lambda = current.to_vec();
    for (slot, cone) in cones.iter().enumerate() {
        let magnitude = (lambda[2 * slot].powi(2) + lambda[2 * slot + 1].powi(2)).sqrt();
        if magnitude > *cone {
            let scale = if magnitude > 0.0 {
                cone / magnitude
            } else {
                0.0
            };
            lambda[2 * slot] *= scale;
            lambda[2 * slot + 1] *= scale;
        }
    }
    let mut grad: Vec<f64> = (0..n)
        .map(|i| (0..n).map(|j| matrix[i][j] * lambda[j]).sum::<f64>() - rhs[i])
        .collect();
    let cone_scale = cones.iter().copied().fold(0.0_f64, f64::max);
    let tol = 1e-9 * (1.0 + cone_scale);
    for _sweep in 0..256 {
        let mut max_change = 0.0_f64;
        for (slot, cone) in cones.iter().enumerate() {
            let i = 2 * slot;
            let block = [
                [matrix[i][i], matrix[i][i + 1]],
                [matrix[i + 1][i], matrix[i + 1][i + 1]],
            ];
            let Some(delta) = solve_tangent_mass(block, [-grad[i], -grad[i + 1]]) else {
                continue;
            };
            let mut new = [lambda[i] + delta[0], lambda[i + 1] + delta[1]];
            let magnitude = (new[0].powi(2) + new[1].powi(2)).sqrt();
            if magnitude > *cone {
                let scale = if magnitude > 0.0 {
                    cone / magnitude
                } else {
                    0.0
                };
                new = [new[0] * scale, new[1] * scale];
            }
            let change = [new[0] - lambda[i], new[1] - lambda[i + 1]];
            if change == [0.0, 0.0] {
                continue;
            }
            lambda[i] = new[0];
            lambda[i + 1] = new[1];
            max_change = max_change.max(change[0].abs()).max(change[1].abs());
            for row in 0..n {
                grad[row] += matrix[row][i] * change[0] + matrix[row][i + 1] * change[1];
            }
        }
        if max_change <= tol {
            break;
        }
    }
    lambda
}

/// Global coupled friction velocity solve: every point's
/// accumulated tangent impulse as one minimum-norm system
/// cancelling the tangential slip velocity, each point clamped
/// to its Coulomb cone `μ·λ_n` (μ_s sticking, μ_d sliding, by
/// slip speed at the start of the solve — the per-manifold
/// semantics). A point whose required impulse exceeds its cone
/// is fixed at the cone boundary in the required direction
/// (sliding friction) and the remaining points resolve around
/// it. The system matrix carries the same capped diagonal
/// regularisation as the per-manifold friction block solve
/// (refresh cycle 9): without it the tangent distribution's
/// checkerboard null component from an edge impact (tangent
/// impulses ~0.43 kg·m/s inside impact-scale cones, against
/// gravity-scale cones afterwards) is preserved at cone scale
/// by the boundary fixing every substep and its torque walks/
/// spins the stack apart with growing energy (1-degree pitched
/// light box translated ~2.53 m at 10:1, yaw+pitch heavy box
/// collapsed at 10:1, both exact-rest before the walk); the
/// regularisation decays that null component while leaving
/// coherent sliding friction intact. The per-manifold
/// Gauss-Seidel friction has the same
/// cross-interface convergence failure as the normal solve at
/// extreme mass ratios (tangential support propagation through
/// the light body), measured as yaw/lateral growth past
/// 10^5:1 even with the normal and stick solves coupled
/// (refresh cycle 6). Dense-capped at [`GLOBAL_STICK_MAX_POINTS`]
/// points per coupled group (two variables each); an island past
/// the dense normal cap solves the same system iteratively
/// (refresh cycle 8, cone violators fixed in batch per outer
/// iteration instead of worst-first), and groups
/// between the stick cap and the dense normal cap keep the
/// per-manifold friction block solve exactly as before.
fn solve_global_friction_velocity(
    scene: &mut RigidScene,
    manifolds: &mut [ContactManifold],
    point_refs: &[GlobalPointRef],
    settings: &RigidSolverSettings,
    iterative: bool,
) -> f64 {
    if settings.static_friction <= 0.0 && settings.dynamic_friction <= 0.0 {
        return 0.0;
    }
    let mut refs: Vec<GlobalPointRef> = Vec::new();
    let mut directions: Vec<DVec3> = Vec::new();
    for r in point_refs {
        let point = &manifolds[r.manifold].points[r.point];
        let helper = if point.normal.x.abs() < 0.9 {
            DVec3::X
        } else {
            DVec3::Y
        };
        let t1 = point.normal.cross(helper).normalize();
        let t2 = point.normal.cross(t1).normalize();
        refs.push(*r);
        refs.push(*r);
        directions.push(t1);
        directions.push(t2);
    }
    let (mut system, offsets) = CoupledSystem::new_reg(
        scene,
        manifolds,
        &refs,
        &directions,
        iterative,
        if iterative {
            ITERATIVE_TANGENTIAL_REGULARISATION
        } else {
            0.0
        },
    );
    let n = refs.len();
    // Total tangent impulse must cancel the slip velocity:
    // `v_t + M·(λ - λ_current) = 0`, i.e. `M·λ = M·λ_current - v_t`.
    let mut current = vec![0.0; n];
    let mut rhs = vec![0.0; n];
    let mut cones = vec![0.0; point_refs.len()];
    for (slot, r) in point_refs.iter().enumerate() {
        let point = &manifolds[r.manifold].points[r.point];
        let (r_a, r_b) = offsets[2 * slot];
        let relative_velocity =
            scene.bodies[point.b].velocity_at(r_b) - scene.bodies[point.a].velocity_at(r_a);
        let tangential = relative_velocity - point.normal * relative_velocity.dot(point.normal);
        current[2 * slot] = point.tangent_impulse.dot(directions[2 * slot]);
        current[2 * slot + 1] = point.tangent_impulse.dot(directions[2 * slot + 1]);
        rhs[2 * slot] = -tangential.dot(directions[2 * slot]);
        rhs[2 * slot + 1] = -tangential.dot(directions[2 * slot + 1]);
        let mu = if tangential.length() > STATIC_FRICTION_SLIP_THRESHOLD_M_S {
            settings.dynamic_friction
        } else {
            settings.static_friction
        };
        cones[slot] = mu * point.normal_impulse;
    }
    let backed_out = system.apply(&current);
    for i in 0..n {
        rhs[i] += backed_out[i];
    }
    // Diagonal regularisation, as in the per-manifold friction
    // block solve: decays the tangent distribution's
    // checkerboard null component, capped so `reg * cone`
    // stays under 1e-3 m/s of slip residual at any mass scale.
    const FRICTION_REGULARISATION: f64 = 0.02;
    let cone_scale = cones.iter().copied().fold(0.0_f64, f64::max);
    let friction_reg = if cone_scale > 0.0 {
        FRICTION_REGULARISATION.min(1e-3 / cone_scale)
    } else {
        FRICTION_REGULARISATION
    };
    system.add_diagonal(friction_reg);
    // Dense path: friction QP (cycle 10, see
    // solve_friction_qp_dense). The iterative path keeps the
    // equality-plus-clip active set below.
    if let CoupledSystem::Dense(matrix) = &system {
        let lambda = solve_friction_qp_dense(matrix, &rhs, &cones, &current);
        for (slot, r) in point_refs.iter().enumerate() {
            let point = &mut manifolds[r.manifold].points[r.point];
            let new_tangent = directions[2 * slot] * lambda[2 * slot]
                + directions[2 * slot + 1] * lambda[2 * slot + 1];
            let applied = new_tangent - point.tangent_impulse;
            point.tangent_impulse = new_tangent;
            if applied != DVec3::ZERO {
                let (r_a, r_b) = offsets[2 * slot];
                let (a, b) = (point.a, point.b);
                apply_velocity_impulse(&mut scene.bodies[a], r_a, -applied);
                apply_velocity_impulse(&mut scene.bodies[b], r_b, applied);
            }
        }
        return 0.0;
    }
    // Active set: fix cone violators at their cone boundary
    // and resolve the rest around them — worst-first on the
    // dense path, in batch on the iterative path, where
    // worst-first would need one equality solve per sliding
    // point of a large island.
    let mut free = vec![true; n];
    let mut fixed = vec![0.0; n];
    // Zero start on the first outer iteration (the manifold's
    // warm tangent impulse may carry a redundant-distribution
    // component across substeps); later outer iterations warm
    // from this solve's own previous iterate.
    let mut lambda = vec![0.0; n];
    let mut residual = 0.0_f64;
    let mut budget = (ITERATIVE_COUPLED_MAX_WORK / n.max(1)).max(256);
    for _ in 0..=point_refs.len() {
        let adjusted = system.adjusted_rhs(&rhs, &free, &fixed);
        let (solved, solve_residual) =
            system.solve_equality(&adjusted, &free, &lambda, &mut budget);
        residual = residual.max(solve_residual);
        lambda = solved;
        for i in 0..n {
            if !free[i] {
                lambda[i] = fixed[i];
            }
        }
        let violators: Vec<(usize, f64)> = (0..point_refs.len())
            .filter(|&slot| free[2 * slot])
            .map(|slot| {
                let magnitude = (lambda[2 * slot].powi(2) + lambda[2 * slot + 1].powi(2)).sqrt();
                (slot, magnitude)
            })
            .filter(|&(slot, magnitude)| magnitude > cones[slot])
            .collect();
        if violators.is_empty() {
            break;
        }
        let to_fix: &[(usize, f64)] = if system.is_iterative() {
            &violators
        } else {
            // Dense path: worst violator only, as before.
            let worst = violators
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.1.total_cmp(&b.1.1))
                .map(|(index, _)| index)
                .unwrap_or(0);
            &violators[worst..=worst]
        };
        for &(slot, magnitude) in to_fix {
            let scale = if magnitude > 0.0 {
                cones[slot] / magnitude
            } else {
                0.0
            };
            fixed[2 * slot] = lambda[2 * slot] * scale;
            fixed[2 * slot + 1] = lambda[2 * slot + 1] * scale;
            free[2 * slot] = false;
            free[2 * slot + 1] = false;
        }
    }
    for (slot, r) in point_refs.iter().enumerate() {
        let point = &mut manifolds[r.manifold].points[r.point];
        let new_tangent = directions[2 * slot] * lambda[2 * slot]
            + directions[2 * slot + 1] * lambda[2 * slot + 1];
        let applied = new_tangent - point.tangent_impulse;
        point.tangent_impulse = new_tangent;
        if applied != DVec3::ZERO {
            let (r_a, r_b) = offsets[2 * slot];
            let (a, b) = (point.a, point.b);
            apply_velocity_impulse(&mut scene.bodies[a], r_a, -applied);
            apply_velocity_impulse(&mut scene.bodies[b], r_b, applied);
        }
    }
    residual
}

/// Previous and predicted poses for the static-friction
/// stick: the stick cancels the tangential anchor drift from
/// the previous pose to the predicted pose (see the
/// predicted-pose note in `step`).
struct StickPoses<'a> {
    prev_positions: &'a [DVec3],
    prev_rotations: &'a [DQuat],
    predicted_positions: &'a [DVec3],
    predicted_rotations: &'a [DQuat],
}

/// Global coupled static-friction stick: every penetrating
/// point's accumulated tangent positional impulse as one
/// minimum-norm system cancelling a
/// `POSITION_CORRECTION_BETA` fraction of the tangential anchor
/// predict drift of this substep (previous pose to predicted
/// pose, fixed before the position passes — measuring against
/// the live pose makes the stick cancel the position-normal
/// correction's own tangential anchor motion and the two
/// projections amplify tilt until ejection, measured refresh
/// cycle 7; see the predicted-pose note in `step`), with the
/// per-point semantics
/// preserved — a point whose required impulse exceeds its
/// static cone `μ_s · λ_positional_n` (charged against this
/// position solve's own normal impulse, not the velocity
/// impact impulse — cycle 8, see the cone site) is sliding
/// and gets no positional friction at all (dropped from the
/// system and resolved without it), so friction is never
/// charged twice. The per-point sequential stick is unstable
/// at extreme mass ratios: ground-interface and top-interface
/// stick impulses on the light body are each at the heavy
/// body's cone scale, applied corner by corner they torque the
/// light body through finite rotations that do not cancel, and
/// tilt grows until the light body squirts out (measured at
/// 10^4:1, refresh cycle 6; disabling stick alone held the
/// stack). The coupled solve distributes the stick impulse by
/// the exact tangent mass matrix and applies it aggregated per
/// body, like the global position-normal solve. Dense-capped at
/// [`GLOBAL_STICK_MAX_POINTS`] points per coupled group (two
/// variables each); an island past the dense normal cap solves
/// the same system iteratively (refresh cycle 8, cone violators
/// dropped in batch per outer iteration), and groups between
/// the stick cap and the dense normal cap keep the per-point
/// stick, which the predict-drift target also fixed for the
/// aligned stack (an 8-box 100:1 tower, 32 points, rests 600
/// steps with coupled normal and per-point stick, cycle 7).
pub const GLOBAL_STICK_MAX_POINTS: usize = 16;

fn solve_global_position_stick(
    scene: &mut RigidScene,
    manifolds: &mut [ContactManifold],
    point_refs: &[GlobalPointRef],
    poses: &StickPoses<'_>,
    settings: &RigidSolverSettings,
    iterative: bool,
) -> f64 {
    if settings.static_friction <= 0.0 {
        return 0.0;
    }
    // Two tangent variables per eligible point.
    let mut refs: Vec<GlobalPointRef> = Vec::new();
    let mut directions: Vec<DVec3> = Vec::new();
    let mut cones: Vec<f64> = Vec::new();
    let mut eligible: Vec<usize> = Vec::new();
    for (index, r) in point_refs.iter().enumerate() {
        let point = &manifolds[r.manifold].points[r.point];
        if point.penetration_m <= 0.0 {
            continue;
        }
        let helper = if point.normal.x.abs() < 0.9 {
            DVec3::X
        } else {
            DVec3::Y
        };
        let t1 = point.normal.cross(helper).normalize();
        let t2 = point.normal.cross(t1).normalize();
        eligible.push(index);
        refs.push(*r);
        refs.push(*r);
        directions.push(t1);
        directions.push(t2);
        // Cone charged against the positional normal impulse of
        // this same position solve (the XPBD static-friction
        // form), not the velocity normal impulse: charging it
        // against `lambda_n * dt` makes the cone impact-scale
        // during an edge impact, and the stick then applies
        // checkerboard tangential impulses (measured lambda
        // ~0.012 kg·m against a 3e-4 m drift target at 50:1,
        // self-equilibrating across the two interfaces of the
        // light body) whose active-set flips between position
        // passes torque the stack apart (refresh cycle 8;
        // pitched heavy box collapsed non-monotonically in
        // ratio, and disabling the stick alone rested it).
        cones.push(settings.static_friction * point.positional_normal_impulse);
    }
    if eligible.is_empty() {
        return 0.0;
    }
    let (mut system, offsets) = CoupledSystem::new_reg(
        scene,
        manifolds,
        &refs,
        &directions,
        iterative,
        if iterative {
            ITERATIVE_TANGENTIAL_REGULARISATION
        } else {
            0.0
        },
    );
    let n = refs.len();
    // The total stick impulse λ cancels a
    // `POSITION_CORRECTION_BETA` fraction of the tangential
    // predict drift (A relative to B, previous pose to predicted
    // pose): applying λ changes the relative anchor displacement
    // (B vs A) by `M·λ`, so `M·λ = beta * drift`. The relaxation
    // matches the position-normal correction's beta: cancelling
    // the full tangential drift in one substep while the normal
    // correction only closes beta of the penetration per pass
    // overshoots through the rotational coupling at an edge
    // contact (measured, refresh cycle 8). The drift target is
    // fixed for the substep, so repeat passes re-solve the same
    // system and apply only the change from the accumulated
    // impulse — the stick cannot fight the position-normal
    // correction applied between passes.
    let mut rhs = vec![0.0; n];
    for (slot, &index) in eligible.iter().enumerate() {
        let r = point_refs[index];
        let point = &manifolds[r.manifold].points[r.point];
        let prev_point_a =
            poses.prev_positions[point.a] + poses.prev_rotations[point.a] * point.local_a;
        let prev_point_b =
            poses.prev_positions[point.b] + poses.prev_rotations[point.b] * point.local_b;
        let predicted_point_a =
            poses.predicted_positions[point.a] + poses.predicted_rotations[point.a] * point.local_a;
        let predicted_point_b =
            poses.predicted_positions[point.b] + poses.predicted_rotations[point.b] * point.local_b;
        let drift = (predicted_point_a - prev_point_a) - (predicted_point_b - prev_point_b);
        let tangential = drift - point.normal * drift.dot(point.normal);
        rhs[2 * slot] = POSITION_CORRECTION_BETA * tangential.dot(directions[2 * slot]);
        rhs[2 * slot + 1] = POSITION_CORRECTION_BETA * tangential.dot(directions[2 * slot + 1]);
    }
    // Active set: drop cone violators (sliding points, no
    // positional friction) and resolve, per the per-point
    // semantics — worst-first on the dense path (bit-identical
    // to cycle 6/7), in batch on the iterative path.
    // Zero start: the accumulated stick from the previous
    // position pass may carry a redundant-distribution
    // component; later cone outer iterations warm from this
    // solve's own previous iterate.
    let mut free = vec![true; n];
    let mut lambda = vec![0.0; n];
    let mut residual = 0.0_f64;
    let mut budget = (ITERATIVE_COUPLED_MAX_WORK / n.max(1)).max(256);
    for _ in 0..=eligible.len() {
        let (solved, solve_residual) =
            system.solve_equality(&rhs, &free, &lambda, &mut budget);
        residual = residual.max(solve_residual);
        lambda = solved;
        let violators: Vec<usize> = (0..eligible.len())
            .filter(|&slot| free[2 * slot])
            .filter(|&slot| {
                let magnitude = (lambda[2 * slot].powi(2) + lambda[2 * slot + 1].powi(2)).sqrt();
                magnitude > cones[slot]
            })
            .collect();
        if violators.is_empty() {
            break;
        }
        let to_drop: Vec<usize> = if system.is_iterative() {
            violators
        } else {
            // Dense path: worst violator only, as before.
            let worst = violators
                .into_iter()
                .max_by(|&a, &b| {
                    let ma = (lambda[2 * a].powi(2) + lambda[2 * a + 1].powi(2)).sqrt();
                    let mb = (lambda[2 * b].powi(2) + lambda[2 * b + 1].powi(2)).sqrt();
                    ma.total_cmp(&mb)
                })
                .unwrap_or(0);
            vec![worst]
        };
        for slot in to_drop {
            free[2 * slot] = false;
            free[2 * slot + 1] = false;
            lambda[2 * slot] = 0.0;
            lambda[2 * slot + 1] = 0.0;
        }
    }
    // Apply the change aggregated per body (see the global
    // position-normal solve for why sequential application is
    // unstable at extreme mass ratios).
    let mut net_impulse = vec![DVec3::ZERO; scene.bodies.len()];
    let mut net_torque_impulse = vec![DVec3::ZERO; scene.bodies.len()];
    for (slot, &index) in eligible.iter().enumerate() {
        let r = point_refs[index];
        let point = &mut manifolds[r.manifold].points[r.point];
        let new_tangent = directions[2 * slot] * lambda[2 * slot]
            + directions[2 * slot + 1] * lambda[2 * slot + 1];
        let applied = new_tangent - point.positional_tangent_impulse;
        point.positional_tangent_impulse = new_tangent;
        if applied == DVec3::ZERO {
            continue;
        }
        let (r_a, r_b) = offsets[2 * slot];
        let (a, b) = (point.a, point.b);
        net_impulse[a] -= applied;
        net_torque_impulse[a] -= r_a.cross(applied);
        net_impulse[b] += applied;
        net_torque_impulse[b] += r_b.cross(applied);
    }
    apply_aggregated_position_impulse(scene, &net_impulse, &net_torque_impulse);
    residual
}

/// Applies aggregated per-body positional impulses: one
/// translation and one rotation per dynamic body.
fn apply_aggregated_position_impulse(
    scene: &mut RigidScene,
    net_impulse: &[DVec3],
    net_torque_impulse: &[DVec3],
) {
    for (index, body) in scene.bodies.iter_mut().enumerate() {
        if body.state != BodyState::Dynamic
            || (net_impulse[index] == DVec3::ZERO && net_torque_impulse[index] == DVec3::ZERO)
        {
            continue;
        }
        body.position_m += net_impulse[index] * body.inv_mass;
        let delta_theta = inv_inertia_world(body, net_torque_impulse[index]);
        let angle = delta_theta.length();
        if angle > 0.0 {
            let delta = DQuat::from_axis_angle(delta_theta / angle, angle);
            body.rotation = (delta * body.rotation).normalize();
        }
    }
}

/// Static-friction stick (positional): accumulated tangent
/// positional impulse cancels the tangential anchor displacement
/// of this substep, but only when the required accumulated
/// impulse fits inside the static cone
/// `μ_s·λ_positional_n`. Outside the cone the point is sliding:
/// no positional friction is charged (dynamic friction in the
/// velocity solve is the whole charge) and any stick correction
/// already applied this substep is removed.
fn solve_point_position_stick(
    scene: &mut RigidScene,
    point: &mut ManifoldPoint,
    poses: &StickPoses<'_>,
    settings: &RigidSolverSettings,
) {
    if point.penetration_m <= 0.0 || settings.static_friction <= 0.0 {
        return;
    }
    let prev_point_a =
        poses.prev_positions[point.a] + poses.prev_rotations[point.a] * point.local_a;
    let prev_point_b =
        poses.prev_positions[point.b] + poses.prev_rotations[point.b] * point.local_b;
    let predicted_point_a =
        poses.predicted_positions[point.a] + poses.predicted_rotations[point.a] * point.local_a;
    let predicted_point_b =
        poses.predicted_positions[point.b] + poses.predicted_rotations[point.b] * point.local_b;
    // Tangential predict drift of A relative to B (previous pose
    // to predicted pose, fixed for the substep — see the
    // predicted-pose note in `step` for why the live pose must
    // not be measured); the total stick impulse on B must move
    // B's anchor by this amount relative to A's to cancel it.
    let drift = (predicted_point_a - prev_point_a) - (predicted_point_b - prev_point_b);
    let tangential_drift = drift - point.normal * drift.dot(point.normal);
    let (r_a, r_b) = point_offsets(scene, point);
    let (t1, t2, matrix) = tangent_mass_matrix(scene, point, r_a, r_b);
    // Beta-relaxed drift target and positional cone, matching
    // the coupled stick (see `solve_global_position_stick`).
    let rhs = [
        POSITION_CORRECTION_BETA * tangential_drift.dot(t1),
        POSITION_CORRECTION_BETA * tangential_drift.dot(t2),
    ];
    let Some(total) = solve_tangent_mass(matrix, rhs) else {
        return;
    };
    let desired = t1 * total[0] + t2 * total[1];
    let cone = settings.static_friction * point.positional_normal_impulse;
    let new_tangent = if desired.length() > cone {
        DVec3::ZERO
    } else {
        desired
    };
    let applied = new_tangent - point.positional_tangent_impulse;
    point.positional_tangent_impulse = new_tangent;
    if applied != DVec3::ZERO {
        apply_position_impulse(&mut scene.bodies[point.a], r_a, -applied);
        apply_position_impulse(&mut scene.bodies[point.b], r_b, applied);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{IterationSettings, DEFAULT_GRAVITY_M_S2};

    fn body(
        id: u64,
        name: &str,
        state: BodyState,
        mass_kg: f64,
        position_m: [f64; 3],
        velocity_m_s: [f64; 3],
        shape: RigidShape,
    ) -> RigidBody {
        RigidBody::new(
            id,
            name,
            state,
            mass_kg,
            DVec3::from_array(position_m),
            DVec3::from_array(velocity_m_s),
            shape,
        )
        .unwrap()
    }

    fn ground(id: u64) -> RigidBody {
        body(
            id,
            "ground",
            BodyState::Static,
            0.0,
            [0.0, 0.0, 0.0],
            [0.0; 3],
            RigidShape::Plane {
                normal: [0.0, 1.0, 0.0],
                offset_m: 0.0,
            },
        )
    }

    fn make_scene(bodies: Vec<RigidBody>, dt_s: f64, steps: u32) -> RigidScene {
        RigidScene {
            bodies,
            joints: Vec::new(),
            terrain: None,
            static_meshes: Vec::new(),
            ccd_enabled: false,
            gravity_m_s2: DVec3::from_array(DEFAULT_GRAVITY_M_S2),
            dt_s,
            steps,
            iteration_settings: IterationSettings::default(),
        }
    }

    fn sphere_body(id: u64, name: &str, pos: [f64; 3], vel: [f64; 3]) -> RigidBody {
        body(
            id,
            name,
            BodyState::Dynamic,
            1.0,
            pos,
            vel,
            RigidShape::Sphere {
                radius_m: 0.5,
                shell: false,
            },
        )
    }

    fn box_body(id: u64, name: &str, pos: [f64; 3], vel: [f64; 3]) -> RigidBody {
        body(
            id,
            name,
            BodyState::Dynamic,
            2.0,
            pos,
            vel,
            RigidShape::Box {
                half_extents_m: [0.5, 0.5, 0.5],
                margin_m: 0.0,
            },
        )
    }

    #[test]
    fn free_fall_matches_discrete_and_continuous_analytic() {
        // No ground: pure gravity integration, dt = 1/240, 1 s.
        // Semi-implicit Euler is exact against its own discrete
        // analytic form y = y0 - g dt² n(n+1)/2, v = -g t; against
        // the continuous y0 - ½gt² it is ahead by ½ g t dt (the known
        // first-order term), which the test states rather than hides.
        let dt = 1.0 / 240.0;
        let n = 240;
        let mut scene = make_scene(
            vec![sphere_body(0, "ball", [0.0, 10.0, 0.0], [0.0; 3])],
            dt,
            n,
        );
        let mut solver = RigidSolver::default();
        let report = solver.run(&mut scene).unwrap();
        let ball = &scene.bodies[0];
        let g = 9.81;
        let discrete_y = 10.0 - g * dt * dt * (n as f64) * (n as f64 + 1.0) / 2.0;
        assert!(
            (ball.position_m.y - discrete_y).abs() < 1e-9,
            "y {} vs discrete analytic {discrete_y}",
            ball.position_m.y
        );
        assert!((ball.velocity_m_s.y + g).abs() < 1e-9);
        let continuous_y = 10.0 - 0.5 * g;
        let ahead = continuous_y - ball.position_m.y;
        assert!(
            (ahead - 0.5 * g * dt).abs() < 1e-9,
            "first-order term {ahead} vs ½g·dt {}",
            0.5 * g * dt
        );
        assert_eq!(report.max_contact_points, 0);
        // Energy: KE gain vs PE loss differ by the same first-order
        // term (m g * ½ g t dt); report both numbers.
        let energy_drift = report.final_energy_j - report.initial_energy_j;
        assert!(
            energy_drift.abs() < 0.25,
            "energy drift {energy_drift} J over 1 s free fall"
        );
    }

    #[test]
    fn resting_box_and_sphere_stay_put_600_steps() {
        // Take-plan R3 gate: resting box, no jitter growth over 600
        // steps. Box face exactly on the plane, sphere likewise.
        let mut scene = make_scene(
            vec![
                ground(0),
                box_body(1, "crate", [0.0, 0.5, 0.0], [0.0; 3]),
                sphere_body(2, "ball", [3.0, 0.5, 0.0], [0.0; 3]),
            ],
            1.0 / 60.0,
            600,
        );
        let mut solver = RigidSolver::default();
        let mut max_deviation = 0.0_f64;
        for step in 0..600 {
            solver.step(&mut scene).unwrap();
            for body in &scene.bodies[1..] {
                max_deviation = max_deviation.max((body.position_m.y - 0.5).abs());
                assert!(
                    body.velocity_m_s.length() < 0.05,
                    "step {step}: {} velocity {}",
                    body.name,
                    body.velocity_m_s
                );
            }
        }
        assert!(
            max_deviation < 0.005,
            "resting deviation {max_deviation} m over 600 steps"
        );
        let crate_body = &scene.bodies[1];
        assert!((crate_body.position_m.x).abs() < 0.005);
        assert!((crate_body.position_m.z).abs() < 0.005);
        // No rocking: orientation stays within a milliradian of identity.
        assert!(
            crate_body.rotation.angle_between(DQuat::IDENTITY) < 0.001,
            "crate rotation drifted: {}",
            crate_body.rotation
        );
    }

    #[test]
    fn sphere_drop_bounce_restitution_measured() {
        // Drop from centre y = 2 (gap 1.5 m), e = 0.5: impact speed
        // sqrt(2 g 1.5) ≈ 5.42 m/s, rebound ≈ 2.71 m/s, apex centre
        // height 0.5 + (e² * 1.5) = 0.875 m.
        let settings = RigidSolverSettings {
            restitution: 0.5,
            restitution_threshold_m_s: 0.5,
            ..Default::default()
        };
        let mut scene = make_scene(
            vec![ground(0), sphere_body(1, "ball", [0.0, 2.0, 0.0], [0.0; 3])],
            1.0 / 240.0,
            1,
        );
        let mut solver = RigidSolver::new(settings);
        let mut contacted = false;
        let mut rebound_speed = 0.0_f64;
        let mut apex_after_bounce = 0.0_f64;
        for _ in 0..480 {
            let report = solver.step(&mut scene).unwrap();
            let ball = &scene.bodies[1];
            if report.contact_points > 0 && !contacted {
                contacted = true;
                rebound_speed = ball.velocity_m_s.y;
            }
            if contacted {
                apex_after_bounce = apex_after_bounce.max(ball.position_m.y);
            }
        }
        assert!(contacted);
        let impact = (2.0 * 9.81 * 1.5_f64).sqrt();
        assert!(
            (rebound_speed - 0.5 * impact).abs() < 0.15,
            "rebound {rebound_speed} vs e*impact {}",
            0.5 * impact
        );
        assert!(
            (apex_after_bounce - 0.875).abs() < 0.05,
            "apex {apex_after_bounce} vs analytic 0.875"
        );
    }

    #[test]
    fn restitution_threshold_lets_body_settle() {
        // e = 0.9 but impact speed below the 1 m/s threshold (drop
        // gap 0.01 m -> impact ≈ 0.44 m/s): no bounce, settles.
        let settings = RigidSolverSettings {
            restitution: 0.9,
            restitution_threshold_m_s: 1.0,
            ..Default::default()
        };
        let mut scene = make_scene(
            vec![
                ground(0),
                sphere_body(1, "ball", [0.0, 0.51, 0.0], [0.0; 3]),
            ],
            1.0 / 60.0,
            300,
        );
        let mut solver = RigidSolver::new(settings);
        let mut max_upward = 0.0_f64;
        for _ in 0..300 {
            solver.step(&mut scene).unwrap();
            max_upward = max_upward.max(scene.bodies[1].velocity_m_s.y);
        }
        assert!(max_upward < 0.1, "bounced at {max_upward} m/s");
        assert!((scene.bodies[1].position_m.y - 0.5).abs() < 0.005);
    }

    #[test]
    fn sliding_box_friction_deceleration() {
        // Box sliding at 2 m/s, μ_d = 0.4: deceleration μ_d g,
        // stopping distance v²/(2 μ_d g) ≈ 0.51 m, then static
        // friction holds it.
        let settings = RigidSolverSettings {
            static_friction: 0.5,
            dynamic_friction: 0.4,
            ..Default::default()
        };
        let mut scene = make_scene(
            vec![
                ground(0),
                box_body(1, "crate", [0.0, 0.5, 0.0], [2.0, 0.0, 0.0]),
            ],
            1.0 / 240.0,
            480,
        );
        let mut solver = RigidSolver::new(settings);
        solver.run(&mut scene).unwrap();
        let crate_body = &scene.bodies[1];
        let expected_distance = 4.0 / (2.0 * 0.4 * 9.81);
        // R5 gate band, stated before the fix was measured: ±5% of
        // the analytic 0.510 m. The R3 solve stopped at 0.585 m
        // (+15%); the accumulated-impulse cone must land inside
        // [0.485, 0.536] m without tuning μ.
        assert!(
            (crate_body.position_m.x - expected_distance).abs() < 0.05 * expected_distance,
            "stopped at x {} vs analytic {expected_distance}",
            crate_body.position_m.x
        );
        assert!(
            crate_body.velocity_m_s.length() < 0.05,
            "still moving: {}",
            crate_body.velocity_m_s
        );
        assert!((crate_body.position_m.y - 0.5).abs() < 0.005);
    }

    #[test]
    fn dynamic_plane_and_uninitialized_are_refused_by_name() {
        let dynamic_plane = body(
            0,
            "floor",
            BodyState::Dynamic,
            1.0,
            [0.0; 3],
            [0.0; 3],
            RigidShape::Plane {
                normal: [0.0, 1.0, 0.0],
                offset_m: 0.0,
            },
        );
        let mut scene = make_scene(vec![dynamic_plane], 1.0 / 60.0, 1);
        let err = RigidSolver::default().step(&mut scene).unwrap_err();
        assert!(matches!(err, RigidError::DynamicPlane { .. }));
        assert!(err.to_string().contains("floor"));

        let mut uninitialized = sphere_body(0, "ball", [0.0, 1.0, 0.0], [0.0; 3]);
        uninitialized.state = BodyState::Uninitialized;
        let mut scene = make_scene(vec![uninitialized], 1.0 / 60.0, 1);
        let err = RigidSolver::default().step(&mut scene).unwrap_err();
        assert!(matches!(err, RigidError::UninitializedBody { .. }));

        // Kinematic plane is allowed and pushes a resting sphere up.
        let kinematic_floor = body(
            0,
            "lift",
            BodyState::Kinematic,
            0.0,
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            RigidShape::Plane {
                normal: [0.0, 1.0, 0.0],
                offset_m: 0.0,
            },
        );
        let mut scene = make_scene(
            vec![
                kinematic_floor,
                sphere_body(1, "ball", [0.0, 0.5, 0.0], [0.0; 3]),
            ],
            1.0 / 60.0,
            60,
        );
        RigidSolver::default().run(&mut scene).unwrap();
        // Floor rose 0.5 m in 1 s; the sphere rides on it.
        assert!(
            (scene.bodies[1].position_m.y - 1.0).abs() < 0.05,
            "sphere y {}",
            scene.bodies[1].position_m.y
        );
    }

    #[test]
    fn static_kinematic_sleeping_states_behave() {
        // Static box in mid-air does not fall; sleeping sphere does
        // not fall; kinematic sphere advances on its velocity through
        // gravity; dynamic sphere falls.
        let mut sleeping = sphere_body(2, "sleeper", [4.0, 5.0, 0.0], [0.0; 3]);
        sleeping.state = BodyState::Sleeping;
        let mut kinematic = sphere_body(3, "mover", [6.0, 5.0, 0.0], [1.0, 0.0, 0.0]);
        kinematic.state = BodyState::Kinematic;
        let mut static_box = box_body(1, "fixed", [2.0, 5.0, 0.0], [0.0; 3]);
        static_box.state = BodyState::Static;
        static_box.inv_mass = 0.0;
        let mut scene = make_scene(
            vec![
                sphere_body(0, "faller", [0.0, 5.0, 0.0], [0.0; 3]),
                static_box,
                sleeping,
                kinematic,
            ],
            1.0 / 60.0,
            60,
        );
        RigidSolver::default().run(&mut scene).unwrap();
        assert!(scene.bodies[0].position_m.y < 4.0, "dynamic falls");
        assert_eq!(scene.bodies[1].position_m.y, 5.0, "static stays");
        assert_eq!(
            scene.bodies[2].position_m.y, 5.0,
            "sleeping stays (R7 wakes)"
        );
        assert!((scene.bodies[3].position_m.x - 7.0).abs() < 1e-9);
        assert_eq!(
            scene.bodies[3].position_m.y, 5.0,
            "kinematic ignores gravity"
        );
    }

    #[test]
    fn determinism_same_scene_same_bits() {
        let build = || {
            make_scene(
                vec![
                    ground(0),
                    box_body(1, "crate", [0.0, 1.5, 0.0], [0.3, 0.0, 0.1]),
                    sphere_body(2, "ball", [1.2, 2.0, 0.0], [-0.5, 0.0, 0.0]),
                ],
                1.0 / 60.0,
                240,
            )
        };
        let mut first = build();
        let mut second = build();
        let report_first = RigidSolver::default().run(&mut first).unwrap();
        let report_second = RigidSolver::default().run(&mut second).unwrap();
        assert_eq!(report_first, report_second);
        for (a, b) in first.bodies.iter().zip(&second.bodies) {
            assert_eq!(a.position_m.to_array(), b.position_m.to_array());
            assert_eq!(a.velocity_m_s.to_array(), b.velocity_m_s.to_array());
        }
    }

    #[test]
    fn advance_reports_lost_time() {
        let mut scene = make_scene(
            vec![sphere_body(0, "ball", [0.0, 10.0, 0.0], [0.0; 3])],
            1.0 / 60.0,
            1,
        );
        let mut solver = RigidSolver::new(RigidSolverSettings {
            max_substeps: 4,
            ..Default::default()
        });
        // Half a substep: nothing runs, nothing lost.
        let report = solver.advance(&mut scene, 0.5 / 60.0).unwrap();
        assert_eq!(report.substeps, 0);
        assert_eq!(report.lost_dt_s, 0.0);
        assert!(report.warning.is_none());
        // A 1 s frame needs 60 substeps; cap is 4. Time is lost and
        // the warning says so with the amount.
        let report = solver.advance(&mut scene, 1.0).unwrap();
        assert_eq!(report.substeps, 4);
        assert!(report.lost_dt_s > 0.9, "lost {}", report.lost_dt_s);
        let warning = report.warning.expect("lost time must warn");
        assert!(warning.contains("lost"), "{warning}");
        // Bad frame time refused.
        assert!(matches!(
            solver.advance(&mut scene, -1.0),
            Err(RigidError::BadTimeStep { .. })
        ));
    }

    #[test]
    fn stacked_boxes_rest() {
        // Two boxes stacked on the plane: the minimal manifold must
        // hold the stack for 600 steps without sinking or toppling.
        let mut scene = make_scene(
            vec![
                ground(0),
                box_body(1, "lower", [0.0, 0.5, 0.0], [0.0; 3]),
                box_body(2, "upper", [0.0, 1.5, 0.0], [0.0; 3]),
            ],
            1.0 / 60.0,
            600,
        );
        RigidSolver::default().run(&mut scene).unwrap();
        assert!(
            (scene.bodies[1].position_m.y - 0.5).abs() < 0.01,
            "lower y {}",
            scene.bodies[1].position_m.y
        );
        assert!(
            (scene.bodies[2].position_m.y - 1.5).abs() < 0.02,
            "upper y {}",
            scene.bodies[2].position_m.y
        );
        assert!(scene.bodies[2].velocity_m_s.length() < 0.05);
    }

    #[test]
    fn bvh_and_brute_force_solves_are_bit_identical() {
        // R4 wiring gate: the broadphase mode changes only the cost
        // of candidate generation, never the pair list or the solve.
        let build = || {
            make_scene(
                vec![
                    ground(0),
                    box_body(1, "crate", [0.0, 1.5, 0.0], [0.3, 0.0, 0.1]),
                    sphere_body(2, "ball", [1.2, 2.0, 0.0], [-0.5, 0.0, 0.0]),
                    box_body(3, "far", [20.0, 5.0, 0.0], [0.0; 3]),
                ],
                1.0 / 60.0,
                240,
            )
        };
        let mut bvh_scene = build();
        let mut brute_scene = build();
        let bvh_report = RigidSolver::new(RigidSolverSettings {
            broadphase: BroadphaseMode::Bvh,
            ..Default::default()
        })
        .run(&mut bvh_scene)
        .unwrap();
        let brute_report = RigidSolver::new(RigidSolverSettings {
            broadphase: BroadphaseMode::BruteForce,
            ..Default::default()
        })
        .run(&mut brute_scene)
        .unwrap();
        assert_eq!(bvh_report, brute_report);
        assert!(bvh_report.max_candidate_pairs > 0);
        for (a, b) in bvh_scene.bodies.iter().zip(&brute_scene.bodies) {
            assert_eq!(a.position_m.to_array(), b.position_m.to_array());
            assert_eq!(a.velocity_m_s.to_array(), b.velocity_m_s.to_array());
        }
    }

    #[test]
    fn incline_sticks_below_mu_s_and_slides_above() {
        // R5 friction-cone gate: tan(theta) < mu_s sticks,
        // tan(theta) > mu_s slides. mu_s = 0.5, mu_d = 0.4.
        let build = |tan_theta: f64, steps: u32| {
            let theta = tan_theta.atan();
            let normal = DVec3::new(-theta.sin(), theta.cos(), 0.0);
            let plane = body(
                0,
                "incline",
                BodyState::Static,
                0.0,
                [0.0; 3],
                [0.0; 3],
                RigidShape::Plane {
                    normal: normal.to_array(),
                    offset_m: 0.0,
                },
            );
            let centre = normal * 0.5;
            let mut crate_body = box_body(1, "crate", centre.to_array(), [0.0; 3]);
            crate_body.rotation = DQuat::from_axis_angle(DVec3::Z, theta);
            make_scene(vec![plane, crate_body], 1.0 / 240.0, steps)
        };
        // Sticking: displacement and speed stay tiny over 600 steps.
        let mut scene = build(0.45, 600);
        let start = scene.bodies[1].position_m;
        RigidSolver::default().run(&mut scene).unwrap();
        let displacement = (scene.bodies[1].position_m - start).length();
        assert!(displacement < 0.01, "sticking box moved {displacement} m");
        assert!(
            scene.bodies[1].velocity_m_s.length() < 0.05,
            "sticking box speed {}",
            scene.bodies[1].velocity_m_s.length()
        );
        // Sliding: downslope displacement over 1 s. Analytic
        // acceleration g(sin - mu_d cos) ~ 1.68 m/s^2 gives ~0.84 m;
        // gate is > 0.2 m downslope (direction, not just motion).
        let theta = 0.6_f64.atan();
        let downslope = DVec3::new(-theta.cos(), -theta.sin(), 0.0);
        let mut scene = build(0.6, 240);
        let start = scene.bodies[1].position_m;
        RigidSolver::default().run(&mut scene).unwrap();
        let along = (scene.bodies[1].position_m - start).dot(downslope);
        assert!(along > 0.2, "sliding box moved {along} m downslope");
    }

    #[test]
    fn stack_of_five_boxes_stable_600_steps() {
        // R5 gate: five 1 m boxes on the plane, dt = 1/60, 600
        // steps. Stable = each centre within 0.02 m of nominal
        // height and the top box slower than 0.1 m/s at the end.
        let mut bodies = vec![ground(0)];
        for i in 0..5 {
            bodies.push(box_body(
                i + 1,
                &format!("box{i}"),
                [0.0, 0.5 + i as f64, 0.0],
                [0.0; 3],
            ));
        }
        let mut scene = make_scene(bodies, 1.0 / 60.0, 600);
        RigidSolver::default().run(&mut scene).unwrap();
        for i in 0..5 {
            let nominal = 0.5 + i as f64;
            assert!(
                (scene.bodies[i + 1].position_m.y - nominal).abs() < 0.02,
                "box{i} y {} vs nominal {nominal}",
                scene.bodies[i + 1].position_m.y
            );
        }
        assert!(
            scene.bodies[5].velocity_m_s.length() < 0.1,
            "top box speed {}",
            scene.bodies[5].velocity_m_s.length()
        );
    }

    #[test]
    fn solver_reuse_across_scenes_matches_fresh_solver() {
        // Manifold cache must not leak across scenes: running scene
        // A then scene B on one solver gives bit-identical results
        // for B as a fresh solver (scene fingerprint + run clear).
        let build_a = || {
            make_scene(
                vec![
                    ground(0),
                    box_body(1, "crate", [0.0, 0.5, 0.0], [2.0, 0.0, 0.0]),
                ],
                1.0 / 240.0,
                240,
            )
        };
        let build_b = || {
            make_scene(
                vec![
                    ground(0),
                    box_body(1, "crate", [0.0, 0.5, 0.0], [0.0; 3]),
                    box_body(2, "upper", [0.0, 1.5, 0.0], [0.0; 3]),
                ],
                1.0 / 60.0,
                240,
            )
        };
        let mut solver = RigidSolver::default();
        let mut scene_a = build_a();
        solver.run(&mut scene_a).unwrap();
        assert!(solver.manifold_point_count() > 0);
        let mut reused_b = build_b();
        let reused_report = solver.run(&mut reused_b).unwrap();
        let mut fresh_b = build_b();
        let fresh_report = RigidSolver::default().run(&mut fresh_b).unwrap();
        assert_eq!(reused_report, fresh_report);
        for (a, b) in reused_b.bodies.iter().zip(&fresh_b.bodies) {
            assert_eq!(a.position_m.to_array(), b.position_m.to_array());
            assert_eq!(a.velocity_m_s.to_array(), b.velocity_m_s.to_array());
        }
    }

    #[test]
    fn bad_settings_refused_by_field() {
        let mut scene = make_scene(
            vec![sphere_body(0, "ball", [0.0, 1.0, 0.0], [0.0; 3])],
            1.0 / 60.0,
            1,
        );
        let settings = RigidSolverSettings {
            restitution: 1.5,
            ..Default::default()
        };
        let err = RigidSolver::new(settings).step(&mut scene).unwrap_err();
        assert!(matches!(
            err,
            RigidError::BadSolverSettings {
                field: "restitution",
                ..
            }
        ));
        // Adversarial cycle 6: sleep thresholds / inflation whose
        // stated meaning is false at extreme magnitude.
        for (settings, field) in [
            (
                RigidSolverSettings {
                    sleep_enabled: true,
                    sleep_speed_threshold_m_s: 1e308,
                    ..Default::default()
                },
                "sleep_speed_threshold_m_s",
            ),
            (
                RigidSolverSettings {
                    sleep_enabled: true,
                    sleep_angular_speed_threshold_rad_s: 1e308,
                    ..Default::default()
                },
                "sleep_angular_speed_threshold_rad_s",
            ),
            (
                RigidSolverSettings {
                    broadphase_inflation_m: 1e308,
                    ..Default::default()
                },
                "broadphase_inflation_m",
            ),
        ] {
            let err = RigidSolver::new(settings).step(&mut scene).unwrap_err();
            assert!(
                matches!(err, RigidError::BadSolverSettings { field: f, .. } if f == field),
                "{field}: {err}"
            );
        }
    }

    /// Adversarial cycle 4: a crate spawned 10 m inside the ground
    /// plane was launched to 621 m / 626 m/s with no label; a static
    /// ground stating 100 m/s dragged a resting crate to 3.5 m/s;
    /// an overflowing state would serialize as JSON nulls.
    #[test]
    fn deep_overlap_warns_and_static_velocity_and_overflow_refuse() {
        // Deep overlap: run completes but carries the warning.
        let mut scene = make_scene(
            vec![ground(0), box_body(1, "crate", [0.0, -10.0, 0.0], [0.0; 3])],
            1.0 / 60.0,
            60,
        );
        let report = RigidSolver::default().run(&mut scene).unwrap();
        assert!(
            report.warnings.iter().any(|w| w.contains("deep overlap")),
            "{:?}",
            report.warnings
        );
        // The launch also grew total energy from a negative initial
        // potential; cycle 5 names that too.
        assert!(
            report.warnings.iter().any(|w| w.contains("energy grew")),
            "{:?}",
            report.warnings
        );
        // Normal drop: no warning.
        let mut scene = make_scene(
            vec![ground(0), box_body(1, "crate", [0.0, 1.0, 0.0], [0.0; 3])],
            1.0 / 60.0,
            60,
        );
        let report = RigidSolver::default().run(&mut scene).unwrap();
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        // Static velocity and empty name refuse at construction.
        assert!(matches!(
            RigidBody::new(
                0,
                "ground",
                BodyState::Static,
                0.0,
                DVec3::ZERO,
                DVec3::new(100.0, 0.0, 0.0),
                RigidShape::Plane {
                    normal: [0.0, 1.0, 0.0],
                    offset_m: 0.0
                },
            ),
            Err(RigidError::StaticVelocity { .. })
        ));
        assert!(matches!(
            RigidBody::new(
                0,
                "  ",
                BodyState::Dynamic,
                1.0,
                DVec3::ZERO,
                DVec3::ZERO,
                RigidShape::Sphere {
                    radius_m: 0.5,
                    shell: false
                },
            ),
            Err(RigidError::EmptyBodyName)
        ));
        // Overflow: velocity near f64::MAX refuses at construction
        // since cycle 6 (velocity cap); a hand-mutated body that
        // bypasses construction still refuses at run with no
        // finite state.
        assert!(matches!(
            RigidBody::new(
                0,
                "crate",
                BodyState::Dynamic,
                1.0,
                DVec3::new(0.0, 1.0, 0.0),
                DVec3::new(1e308, 0.0, 0.0),
                RigidShape::Box {
                    half_extents_m: [0.5, 0.5, 0.5],
                    margin_m: 0.0,
                },
            ),
            Err(RigidError::BadPosition { .. })
        ));
        let mut scene = make_scene(
            vec![box_body(0, "crate", [0.0, 1.0, 0.0], [0.0; 3])],
            1.0,
            3,
        );
        scene.bodies[0].velocity_m_s = DVec3::new(1e308, 0.0, 0.0);
        let err = RigidSolver::default().run(&mut scene).unwrap_err();
        assert!(matches!(err, RigidError::NonFiniteState { .. }), "{err}");
    }
    // ---- R6 joint gates. Bands are stated in each test before the
    // measured value is asserted; a miss is a solver finding, not
    // a reason to widen the band. ----

    use crate::joint::{HingeDrive, JointKind, RigidJoint};

    fn pivot(id: u64, position_m: [f64; 3]) -> RigidBody {
        body(
            id,
            "pivot",
            BodyState::Static,
            0.0,
            position_m,
            [0.0; 3],
            RigidShape::Box {
                half_extents_m: [0.05, 0.05, 0.05],
                margin_m: 0.0,
            },
        )
    }

    /// Pendulum: static pivot at (0, 2, 0), sphere bob (r = 0.1 m,
    /// m = 1 kg) on a ball joint, anchor 1 m above the bob centre,
    /// released from rest at `angle_rad`. Returns the scene.
    fn pendulum_scene(angle_rad: f64, dt_s: f64, steps: u32) -> RigidScene {
        let length = 1.0;
        let bob_pos = [
            length * angle_rad.sin(),
            2.0 - length * angle_rad.cos(),
            0.0,
        ];
        let mut bob = body(
            1,
            "bob",
            BodyState::Dynamic,
            1.0,
            bob_pos,
            [0.0; 3],
            RigidShape::Sphere {
                radius_m: 0.1,
                shell: false,
            },
        );
        bob.rotation = DQuat::from_axis_angle(DVec3::Z, angle_rad);
        let bodies = vec![pivot(0, [0.0, 2.0, 0.0]), bob];
        let joint = RigidJoint::new(
            crate::joint::JointParams {
                name: "pendulum",
                kind: JointKind::Ball,
                a: 0,
                b: 1,
                anchor_a_m: DVec3::ZERO,
                anchor_b_m: DVec3::new(0.0, length, 0.0),
                axis_a: None,
                axis_b: None,
            },
            &bodies,
        )
        .unwrap();
        let mut scene = make_scene(bodies, dt_s, steps);
        scene.joints.push(joint);
        scene
    }

    /// Mean period from same-direction zero crossings of the bob's
    /// x offset, linearly interpolated between substeps.
    fn measured_pendulum_period(angle_rad: f64, seconds: f64) -> (f64, usize, f64) {
        let dt = 1.0 / 240.0;
        let steps = (seconds / dt) as u32;
        let mut scene = pendulum_scene(angle_rad, dt, steps);
        let mut solver = RigidSolver::default();
        let mut crossings: Vec<f64> = Vec::new();
        let mut prev_x = scene.bodies[1].position_m.x;
        let mut max_anchor_error = 0.0_f64;
        for step in 0..steps {
            solver.step(&mut scene).unwrap();
            let x = scene.bodies[1].position_m.x;
            if prev_x < 0.0 && x >= 0.0 {
                let fraction = -prev_x / (x - prev_x);
                crossings.push((step as f64 + fraction) * dt);
            }
            prev_x = x;
            let (pa, pb) = scene.joints[0].anchor_world_points(&scene.bodies);
            max_anchor_error = max_anchor_error.max((pb - pa).length());
        }
        assert!(crossings.len() >= 4, "crossings: {crossings:?}");
        let periods: Vec<f64> = crossings.windows(2).map(|w| w[1] - w[0]).collect();
        let mean = periods.iter().sum::<f64>() / periods.len() as f64;
        (mean, periods.len(), max_anchor_error)
    }

    #[test]
    fn pendulum_period_within_two_percent_of_analytic() {
        // Band stated before measuring (take-plan R6 gate): mean
        // period over >= 4 periods within 2% of the small-angle
        // analytic T = 2π√(L/g), L = 1 m, g = 9.81, released at
        // 5°. The bob's own inertia (solid sphere r = 0.1) lengthens
        // the physical period by ~0.2%, inside the band. Anchor
        // coincidence error must stay under 1 mm throughout.
        let analytic = 2.0 * std::f64::consts::PI * (1.0_f64 / 9.81).sqrt();
        let (period, count, anchor_error) = measured_pendulum_period(5.0_f64.to_radians(), 12.0);
        println!(
            "pendulum: period {period:.6} s vs analytic {analytic:.6} s \
             ({:+.3}%), {count} periods, max anchor error {anchor_error:.6} m",
            100.0 * (period / analytic - 1.0)
        );
        assert!(count >= 4);
        assert!(
            (period / analytic - 1.0).abs() <= 0.02,
            "period {period} vs analytic {analytic}"
        );
        assert!(anchor_error <= 0.001, "anchor error {anchor_error}");
    }

    #[test]
    fn pendulum_large_angle_period_lengthens() {
        // Qualitative check, labelled as such: at 60° release the
        // period must be measurably longer than the small-angle
        // analytic value (series estimate +8%). Band: at least
        // +3% and at most +15% — a sign/magnitude sanity check,
        // not an analytic gate.
        let analytic = 2.0 * std::f64::consts::PI * (1.0_f64 / 9.81).sqrt();
        let (period, count, _) = measured_pendulum_period(60.0_f64.to_radians(), 12.0);
        println!(
            "pendulum 60deg: period {period:.6} s vs small-angle {analytic:.6} s \
             ({:+.3}%), {count} periods",
            100.0 * (period / analytic - 1.0)
        );
        let ratio = period / analytic;
        assert!((1.03..=1.15).contains(&ratio), "ratio {ratio}");
    }

    #[test]
    fn hanging_chain_of_five_links_stable_600_steps() {
        // Band stated before measuring: five 0.2 m box links
        // (m = 1 kg each) ball-jointed in a vertical chain from a
        // static pivot, dt = 1/120, 600 steps from rest. Every
        // joint's anchor error stays under 5 mm, the bottom link
        // ends within 0.1 m of its start, and its final speed is
        // under 0.5 m/s (settling, not jittering apart).
        let mut bodies = vec![pivot(0, [0.0, 2.3, 0.0])];
        for i in 0..5 {
            bodies.push(body(
                (i + 1) as u64,
                &format!("link{i}"),
                BodyState::Dynamic,
                1.0,
                [0.0, 1.9 - 0.2 * i as f64, 0.0],
                [0.0; 3],
                RigidShape::Box {
                    half_extents_m: [0.1, 0.1, 0.1],
                    margin_m: 0.0,
                },
            ));
        }
        let mut joints = Vec::new();
        // Pivot to first link top, then link bottom to next top.
        joints.push(
            RigidJoint::new(
                crate::joint::JointParams {
                    name: "chain0",
                    kind: JointKind::Ball,
                    a: 0,
                    b: 1,
                    anchor_a_m: DVec3::new(0.0, -0.3, 0.0),
                    anchor_b_m: DVec3::new(0.0, 0.1, 0.0),
                    axis_a: None,
                    axis_b: None,
                },
                &bodies,
            )
            .unwrap(),
        );
        for i in 0..4 {
            joints.push(
                RigidJoint::new(
                    crate::joint::JointParams {
                        name: &format!("chain{}", i + 1),
                        kind: JointKind::Ball,
                        a: i + 1,
                        b: i + 2,
                        anchor_a_m: DVec3::new(0.0, -0.1, 0.0),
                        anchor_b_m: DVec3::new(0.0, 0.1, 0.0),
                        axis_a: None,
                        axis_b: None,
                    },
                    &bodies,
                )
                .unwrap(),
            );
        }
        let mut scene = make_scene(bodies, 1.0 / 120.0, 600);
        scene.joints = joints;
        let bottom_start = scene.bodies[5].position_m;
        let mut solver = RigidSolver::default();
        let mut max_anchor_error = 0.0_f64;
        for _ in 0..600 {
            solver.step(&mut scene).unwrap();
            for joint in &scene.joints {
                let (pa, pb) = joint.anchor_world_points(&scene.bodies);
                max_anchor_error = max_anchor_error.max((pb - pa).length());
            }
        }
        let bottom = &scene.bodies[5];
        let drift = (bottom.position_m - bottom_start).length();
        let speed = bottom.velocity_m_s.length();
        println!(
            "chain: max anchor error {max_anchor_error:.6} m, bottom drift \
             {drift:.6} m, bottom speed {speed:.6} m/s"
        );
        assert!(max_anchor_error <= 0.005, "anchor error {max_anchor_error}");
        assert!(drift <= 0.1, "bottom drift {drift}");
        assert!(speed <= 0.5, "bottom speed {speed}");
    }

    #[test]
    fn welded_stack_of_three_stable_600_steps() {
        // Fixed joints + contact interplay. Band stated before
        // measuring: three 1 m boxes welded at their interfaces on
        // the ground plane, dt = 1/60, 600 steps; centres within
        // 0.02 m of nominal (the R5 stack band), top speed under
        // 0.1 m/s.
        let mut bodies = vec![ground(0)];
        for i in 0..3 {
            bodies.push(box_body(
                (i + 1) as u64,
                &format!("box{i}"),
                [0.0, 0.5 + i as f64, 0.0],
                [0.0; 3],
            ));
        }
        let mut joints = Vec::new();
        for i in 0..2 {
            joints.push(
                RigidJoint::new(
                    crate::joint::JointParams {
                        name: &format!("weld{i}"),
                        kind: JointKind::Fixed,
                        a: i + 1,
                        b: i + 2,
                        anchor_a_m: DVec3::new(0.0, 0.5, 0.0),
                        anchor_b_m: DVec3::new(0.0, -0.5, 0.0),
                        axis_a: None,
                        axis_b: None,
                    },
                    &bodies,
                )
                .unwrap(),
            );
        }
        let mut scene = make_scene(bodies, 1.0 / 60.0, 600);
        scene.joints = joints;
        RigidSolver::default().run(&mut scene).unwrap();
        let mut max_deviation = 0.0_f64;
        for i in 0..3 {
            let nominal = 0.5 + i as f64;
            max_deviation = max_deviation.max((scene.bodies[i + 1].position_m.y - nominal).abs());
        }
        let top_speed = scene.bodies[3].velocity_m_s.length();
        println!(
            "welded stack: max centre deviation {max_deviation:.6} m, \
             top speed {top_speed:.6} m/s"
        );
        assert!(max_deviation <= 0.02, "deviation {max_deviation}");
        assert!(top_speed <= 0.1, "top speed {top_speed}");
    }

    /// Mass hanging from its centre on a ball joint to a static
    /// pivot at the same point: constraint force = m·g.
    fn hanging_mass_scene(break_force_n: Option<f64>, compliance: f64) -> RigidScene {
        // Pivot box sits above the mass sphere (no contact overlap:
        // the gate measures the joint force, not contact push-out).
        let bodies = vec![
            pivot(0, [0.0, 2.3, 0.0]),
            body(
                1,
                "mass",
                BodyState::Dynamic,
                10.0,
                [0.0, 2.0, 0.0],
                [0.0; 3],
                RigidShape::Sphere {
                    radius_m: 0.2,
                    shell: false,
                },
            ),
        ];
        let mut joint = RigidJoint::new(
            crate::joint::JointParams {
                name: "hanger",
                kind: JointKind::Ball,
                a: 0,
                b: 1,
                anchor_a_m: DVec3::new(0.0, -0.3, 0.0),
                anchor_b_m: DVec3::ZERO,
                axis_a: None,
                axis_b: None,
            },
            &bodies,
        )
        .unwrap();
        joint.break_force_n = break_force_n;
        joint.compliance_m_per_n = compliance;
        let mut scene = make_scene(bodies, 1.0 / 240.0, 480);
        scene.joints.push(joint);
        scene
    }

    #[test]
    fn joint_breaks_at_configured_force_threshold() {
        // Bands stated before measuring: m = 10 kg hanging, weight
        // 98.1 N. A 50 N threshold must break (mass then falls
        // > 0.5 m); a 200 N threshold must hold for 480 steps with
        // the measured constraint force within ±25% of m·g and the
        // mass within 0.01 m of its start.
        let mut weak = hanging_mass_scene(Some(50.0), 0.0);
        let report = RigidSolver::default().run(&mut weak).unwrap();
        println!(
            "break weak: broken {}, mass y {:.4}, reported force {:.2} N",
            weak.joints[0].broken, weak.bodies[1].position_m.y, report.joints[0].force_n
        );
        assert!(weak.joints[0].broken);
        assert!(report.joints[0].broken);
        assert!(weak.bodies[1].position_m.y < 1.5);

        let mut strong = hanging_mass_scene(Some(200.0), 0.0);
        RigidSolver::default().run(&mut strong).unwrap();
        let force = strong.joints[0].last_force_n;
        println!(
            "break strong: broken {}, force {force:.2} N vs weight 98.10 N, \
             mass y {:.6}",
            strong.joints[0].broken, strong.bodies[1].position_m.y
        );
        assert!(!strong.joints[0].broken);
        assert!((force / 98.1 - 1.0).abs() <= 0.25, "force {force}");
        assert!((strong.bodies[1].position_m.y - 2.0).abs() <= 0.01);
    }

    #[test]
    fn compliant_joint_stretches_by_compliance_times_weight() {
        // Band stated before measuring: compliance α = 0.001 m/N
        // (k = 1000 N/m) under m·g = 98.1 N stretches α·m·g =
        // 0.0981 m at equilibrium. The undamped spring oscillates
        // about equilibrium, so the gate is the mean stretch over
        // the final second of a 3 s run, within ±20% of α·m·g.
        // This is the XPBD compliance claim: the same α at a
        // different dt must give the same stretch, checked at
        // dt = 1/60 as well.
        for dt in [1.0 / 240.0, 1.0 / 60.0] {
            let mut scene = hanging_mass_scene(None, 0.001);
            scene.dt_s = dt;
            let steps = (3.0 / dt) as u32;
            let mut solver = RigidSolver::default();
            let mut stretch_sum = 0.0;
            let mut stretch_count = 0_u32;
            for step in 0..steps {
                solver.step(&mut scene).unwrap();
                if step >= steps - (1.0 / dt) as u32 {
                    stretch_sum += 2.0 - scene.bodies[1].position_m.y;
                    stretch_count += 1;
                }
            }
            let stretch = stretch_sum / stretch_count as f64;
            println!("compliance dt={dt:.5}: mean stretch {stretch:.6} m vs analytic 0.098100 m");
            assert!(
                (stretch / 0.0981 - 1.0).abs() <= 0.20,
                "dt {dt}: mean stretch {stretch}"
            );
        }
    }

    /// Hinge arm: static pivot at origin, 1 m arm along +X hinged
    /// about Z at its end, zero gravity.
    fn hinge_arm_scene() -> RigidScene {
        // Pivot box below the hinge point so the arm's sweep
        // (including drive overshoot past vertical) never contacts
        // it; contact friction would otherwise hold the arm.
        let bodies = vec![
            pivot(0, [0.0, -0.3, 0.0]),
            body(
                1,
                "arm",
                BodyState::Dynamic,
                1.0,
                [0.5, 0.0, 0.0],
                [0.0; 3],
                RigidShape::Box {
                    half_extents_m: [0.5, 0.05, 0.05],
                    margin_m: 0.0,
                },
            ),
        ];
        let joint = RigidJoint::new(
            crate::joint::JointParams {
                name: "hinge",
                kind: JointKind::Hinge,
                a: 0,
                b: 1,
                anchor_a_m: DVec3::new(0.0, 0.3, 0.0),
                anchor_b_m: DVec3::new(-0.5, 0.0, 0.0),
                axis_a: Some(DVec3::Z),
                axis_b: None,
            },
            &bodies,
        )
        .unwrap();
        let mut scene = make_scene(bodies, 1.0 / 240.0, 720);
        scene.gravity_m_s2 = DVec3::ZERO;
        scene.joints.push(joint);
        scene
    }

    #[test]
    fn hinge_drive_reaches_target_within_tolerance() {
        // Band stated before measuring: drive target π/2 rad,
        // compliance 0.02 rad/(N·m) (k = 50 N·m/rad), solver
        // angular damping 6 /s, zero gravity, dt = 1/240. After
        // 3 s the hinge angle is within 0.05 rad of the target.
        let mut scene = hinge_arm_scene();
        scene.joints[0].drive = Some(HingeDrive {
            target_angle_rad: std::f64::consts::FRAC_PI_2,
            compliance_rad_per_nm: 0.02,
        });
        let mut solver = RigidSolver::new(RigidSolverSettings {
            angular_damping_per_s: 6.0,
            ..RigidSolverSettings::default()
        });
        solver.run(&mut scene).unwrap();
        let angle = scene.joints[0].hinge_angle_rad(&scene.bodies).unwrap();
        println!(
            "hinge drive: angle {angle:.6} rad vs target {:.6}",
            std::f64::consts::FRAC_PI_2
        );
        assert!(
            (angle - std::f64::consts::FRAC_PI_2).abs() <= 0.05,
            "angle {angle}"
        );
    }

    #[test]
    fn hinge_angle_limits_stop_the_arm() {
        // Band stated before measuring: limits ±0.3 rad, arm spun
        // at 2 rad/s in zero gravity. The angle must travel past
        // 0.25 rad (it really moved) and never exceed the limit by
        // more than 0.02 rad over 600 steps at dt = 1/240.
        let mut scene = hinge_arm_scene();
        scene.joints[0].angle_limits_rad = Some((-0.3, 0.3));
        scene.bodies[1].angular_velocity_rad_s = DVec3::new(0.0, 0.0, 2.0);
        scene.bodies[1].velocity_m_s = DVec3::new(0.0, 1.0, 0.0);
        let mut solver = RigidSolver::default();
        let mut max_angle = 0.0_f64;
        for _ in 0..600 {
            solver.step(&mut scene).unwrap();
            let angle = scene.joints[0].hinge_angle_rad(&scene.bodies).unwrap();
            max_angle = max_angle.max(angle);
        }
        println!("hinge limits: max angle {max_angle:.6} rad vs limit 0.3");
        assert!(max_angle > 0.25, "max angle {max_angle}");
        assert!(max_angle <= 0.32, "max angle {max_angle}");
    }

    #[test]
    fn distance_and_rope_constraints_hold_separation() {
        // Bands stated before measuring, zero gravity, dt = 1/240,
        // 480 steps: a distance joint (rest 2 m) between two free
        // spheres, one given tangential velocity, keeps the
        // separation within 0.01 m of 2 m; a rope (max 2 m) lets
        // the spheres separate freely from 1 m and then caps the
        // separation at 2 m + 0.01 m.
        let make = |kind: JointKind, separation: f64, velocity: [f64; 3]| {
            let bodies = vec![
                sphere_body(0, "a", [0.0, 0.0, 0.0], [0.0; 3]),
                sphere_body(1, "b", [separation, 0.0, 0.0], velocity),
            ];
            let mut joint = RigidJoint::new(
                crate::joint::JointParams {
                    name: "link",
                    kind,
                    a: 0,
                    b: 1,
                    anchor_a_m: DVec3::ZERO,
                    anchor_b_m: DVec3::ZERO,
                    axis_a: None,
                    axis_b: None,
                },
                &bodies,
            )
            .unwrap();
            joint.rest_length_m = 2.0;
            let mut scene = make_scene(bodies, 1.0 / 240.0, 480);
            scene.gravity_m_s2 = DVec3::ZERO;
            scene.joints.push(joint);
            scene
        };
        let mut rod = make(JointKind::Distance, 2.0, [0.0, 1.0, 0.0]);
        let mut solver = RigidSolver::default();
        let mut max_error = 0.0_f64;
        for _ in 0..480 {
            solver.step(&mut rod).unwrap();
            let separation = (rod.bodies[1].position_m - rod.bodies[0].position_m).length();
            max_error = max_error.max((separation - 2.0).abs());
        }
        println!("distance rod: max separation error {max_error:.6} m");
        assert!(max_error <= 0.01, "separation error {max_error}");

        let mut rope = make(JointKind::Rope, 1.0, [1.0, 0.0, 0.0]);
        let mut solver = RigidSolver::default();
        let mut max_separation = 0.0_f64;
        for _ in 0..480 {
            solver.step(&mut rope).unwrap();
            let separation = (rope.bodies[1].position_m - rope.bodies[0].position_m).length();
            max_separation = max_separation.max(separation);
        }
        println!("rope: max separation {max_separation:.6} m vs cap 2.0");
        assert!(
            max_separation > 1.9,
            "rope never went taut: {max_separation}"
        );
        assert!(max_separation <= 2.01, "max separation {max_separation}");
    }

    #[test]
    fn jointed_scene_determinism_bit_identical() {
        // Same jointed scene run twice (fresh scenes, and the same
        // scene object re-run after a break) gives bit-identical
        // body states and joint summaries.
        let run_once = || {
            let mut scene = pendulum_scene(0.5, 1.0 / 240.0, 480);
            let report = RigidSolver::default().run(&mut scene).unwrap();
            (scene, report)
        };
        let (scene_a, report_a) = run_once();
        let (scene_b, report_b) = run_once();
        for (a, b) in scene_a.bodies.iter().zip(&scene_b.bodies) {
            assert_eq!(a.position_m.to_array(), b.position_m.to_array());
            assert_eq!(a.velocity_m_s.to_array(), b.velocity_m_s.to_array());
            assert_eq!(
                [a.rotation.x, a.rotation.y, a.rotation.z, a.rotation.w],
                [b.rotation.x, b.rotation.y, b.rotation.z, b.rotation.w]
            );
        }
        assert_eq!(report_a.joints, report_b.joints);

        // Re-running a scene whose joint broke resets the break.
        let mut scene = hanging_mass_scene(Some(50.0), 0.0);
        RigidSolver::default().run(&mut scene).unwrap();
        assert!(scene.joints[0].broken);
        scene.bodies[1].position_m = DVec3::new(0.0, 2.0, 0.0);
        scene.bodies[1].velocity_m_s = DVec3::ZERO;
        RigidSolver::default().run(&mut scene).unwrap();
        assert!(scene.joints[0].broken, "breaks again on the re-run");
    }
    // ---- R7 island sleep gates. Sleep is opt-in; bands stated
    // before measuring in each test. ----

    fn sleep_settings() -> RigidSolverSettings {
        RigidSolverSettings {
            sleep_enabled: true,
            sleep_delay_steps: 30,
            ..RigidSolverSettings::default()
        }
    }

    #[test]
    fn resting_box_sleeps_freezes_and_wakes_on_impact() {
        // Bands stated before measuring: box resting on the plane,
        // dt = 1/60, sleep delay 30 steps. It must sleep within
        // 300 steps; while asleep its position is bit-frozen, the
        // step reports zero contact points and zero candidate
        // pairs (the sleeping island costs no detection/solve
        // work), and a ball dropped on it wakes it (state back to
        // dynamic and the box moves).
        let mut scene = make_scene(
            vec![ground(0), box_body(1, "crate", [0.0, 0.5, 0.0], [0.0; 3])],
            1.0 / 60.0,
            1,
        );
        let mut solver = RigidSolver::new(sleep_settings());
        let mut slept_at = None;
        for step in 0..300 {
            let report = solver.step(&mut scene).unwrap();
            if report.sleeping_bodies == 1 {
                slept_at = Some(step);
                break;
            }
        }
        let slept_at = slept_at.expect("resting box must sleep within 300 steps");
        let frozen = scene.bodies[1].position_m;
        for _ in 0..120 {
            let report = solver.step(&mut scene).unwrap();
            assert_eq!(report.sleeping_bodies, 1);
            assert_eq!(report.contact_points, 0, "sleeping island contact work");
            assert_eq!(report.candidate_pairs, 0, "sleeping island pair work");
            assert_eq!(scene.bodies[1].position_m.to_array(), frozen.to_array());
        }
        println!("sleep: resting box slept at step {slept_at}, frozen at {frozen:?}");
        // Cost measurement (labelled, shared VM): 600 asleep steps
        // vs 600 awake resting steps. The asserted gate is the
        // zero contact/pair work above; timing is reported, not
        // asserted, because the VM is shared.
        let start = std::time::Instant::now();
        for _ in 0..600 {
            solver.step(&mut scene).unwrap();
        }
        let asleep_time = start.elapsed();
        let mut awake_scene = make_scene(
            vec![ground(0), box_body(1, "crate", [0.0, 0.5, 0.0], [0.0; 3])],
            1.0 / 60.0,
            1,
        );
        let mut awake_solver = RigidSolver::default();
        let start = std::time::Instant::now();
        for _ in 0..600 {
            awake_solver.step(&mut awake_scene).unwrap();
        }
        let awake_time = start.elapsed();
        println!("sleep cost: 600 asleep steps {asleep_time:?} vs 600 awake steps {awake_time:?}");
        // Drop a ball on the sleeping box: impact must wake it.
        scene
            .bodies
            .push(sphere_body(2, "ball", [0.0, 3.0, 0.0], [0.0; 3]));
        let mut woke = false;
        for _ in 0..240 {
            solver.step(&mut scene).unwrap();
            if scene.bodies[1].state == BodyState::Dynamic {
                woke = true;
                break;
            }
        }
        assert!(woke, "impact must wake the sleeping box");
        println!("sleep: impact woke the box");
    }

    #[test]
    fn sleep_on_off_bit_identical_when_nothing_sleeps() {
        // Gate: pendulum and free-fall scenes never sleep (speeds
        // stay over threshold / island unsupported), so sleep on
        // vs off is bit-identical over the run.
        for make in [
            || pendulum_scene(0.5, 1.0 / 240.0, 480),
            || {
                make_scene(
                    vec![sphere_body(0, "ball", [0.0, 10.0, 0.0], [0.0; 3])],
                    1.0 / 240.0,
                    240,
                )
            },
        ] {
            let mut off = make();
            RigidSolver::default().run(&mut off).unwrap();
            let mut on = make();
            let report = RigidSolver::new(sleep_settings()).run(&mut on).unwrap();
            assert_eq!(report.sleeping_bodies, 0);
            for (a, b) in off.bodies.iter().zip(&on.bodies) {
                assert_eq!(a.position_m.to_array(), b.position_m.to_array());
                assert_eq!(a.velocity_m_s.to_array(), b.velocity_m_s.to_array());
            }
        }
    }

    #[test]
    fn unsupported_slow_island_never_sleeps() {
        // Band stated before measuring: a ball tossed straight up
        // passes through near-zero speed at its apex; with a short
        // 2-step delay it would sleep mid-air if the support rule
        // were missing. It must never sleep during the toss.
        let mut scene = make_scene(
            vec![sphere_body(0, "ball", [0.0, 1.0, 0.0], [0.0, 3.0, 0.0])],
            1.0 / 240.0,
            1,
        );
        let mut solver = RigidSolver::new(RigidSolverSettings {
            sleep_enabled: true,
            sleep_delay_steps: 2,
            ..RigidSolverSettings::default()
        });
        for _ in 0..240 {
            let report = solver.step(&mut scene).unwrap();
            assert_eq!(report.sleeping_bodies, 0, "ballistic island slept");
        }
    }

    #[test]
    fn hanging_chain_sleeps_as_one_island() {
        // Band stated before measuring: the five-link chain island
        // sleeps whole (all five links in the same substep, never
        // a partial island) within 1200 steps at dt = 1/120.
        let mut bodies = vec![pivot(0, [0.0, 2.3, 0.0])];
        for i in 0..5 {
            bodies.push(body(
                (i + 1) as u64,
                &format!("link{i}"),
                BodyState::Dynamic,
                1.0,
                [0.0, 1.9 - 0.2 * i as f64, 0.0],
                [0.0; 3],
                RigidShape::Box {
                    half_extents_m: [0.1, 0.1, 0.1],
                    margin_m: 0.0,
                },
            ));
        }
        let mut joints = vec![RigidJoint::new(
            crate::joint::JointParams {
                name: "chain0",
                kind: JointKind::Ball,
                a: 0,
                b: 1,
                anchor_a_m: DVec3::new(0.0, -0.3, 0.0),
                anchor_b_m: DVec3::new(0.0, 0.1, 0.0),
                axis_a: None,
                axis_b: None,
            },
            &bodies,
        )
        .unwrap()];
        for i in 0..4 {
            joints.push(
                RigidJoint::new(
                    crate::joint::JointParams {
                        name: &format!("chain{}", i + 1),
                        kind: JointKind::Ball,
                        a: i + 1,
                        b: i + 2,
                        anchor_a_m: DVec3::new(0.0, -0.1, 0.0),
                        anchor_b_m: DVec3::new(0.0, 0.1, 0.0),
                        axis_a: None,
                        axis_b: None,
                    },
                    &bodies,
                )
                .unwrap(),
            );
        }
        let mut scene = make_scene(bodies, 1.0 / 120.0, 1);
        scene.joints = joints;
        let mut solver = RigidSolver::new(sleep_settings());
        let mut slept_at = None;
        for step in 0..1200 {
            let report = solver.step(&mut scene).unwrap();
            assert!(
                report.sleeping_bodies == 0 || report.sleeping_bodies == 5,
                "partial island sleep: {} bodies",
                report.sleeping_bodies
            );
            if report.sleeping_bodies == 5 {
                slept_at = Some(step);
                break;
            }
        }
        let slept_at = slept_at.expect("chain island must sleep within 1200 steps");
        println!("sleep: chain island slept whole at step {slept_at}");
    }

    #[test]
    fn driven_hinge_island_does_not_sleep() {
        // Band stated before measuring: a driven hinge at its
        // target under damping is motionless and supported, but
        // the drive keeps its island awake (sleeping would freeze
        // the actuator). Zero sleeping bodies over 720 steps.
        let mut scene = hinge_arm_scene();
        scene.joints[0].drive = Some(HingeDrive {
            target_angle_rad: std::f64::consts::FRAC_PI_2,
            compliance_rad_per_nm: 0.02,
        });
        let mut solver = RigidSolver::new(RigidSolverSettings {
            angular_damping_per_s: 6.0,
            ..sleep_settings()
        });
        for _ in 0..720 {
            let report = solver.step(&mut scene).unwrap();
            assert_eq!(report.sleeping_bodies, 0, "driven island slept");
        }
    }

    #[test]
    fn slow_jointed_drag_wakes_sleeping_island_without_jitter_wake() {
        // Adversarial cycle 7 semantics, bands stated before
        // measuring: zero gravity (so gravity's per-substep velocity
        // increment cannot mask the slow-drag case), a sleeping
        // crate rope-jointed taut to an awake ball. A ball moving
        // away at 0.04 m/s -- below the 0.05 sleep threshold, so
        // the old fast-neighbour rule never fired -- must wake the
        // crate within 10 substeps and the crate must actually be
        // dragged (position moves > 1 cm over 240 substeps), not
        // act as an infinite-mass anchor forever. The jitter
        // control: the same scene with the ball at 5e-4 m/s (below
        // the jointed-motion wake floor) and at rest must stay
        // asleep for all 240 substeps.
        let make = |ball_speed: f64| {
            let mut crate_body = box_body(0, "crate", [0.0, 0.5, 0.0], [0.0; 3]);
            crate_body.state = BodyState::Sleeping;
            let ball = sphere_body(1, "ball", [2.0, 0.5, 0.0], [ball_speed, 0.0, 0.0]);
            let bodies = vec![crate_body, ball];
            let mut rope = RigidJoint::new(
                crate::joint::JointParams {
                    name: "tow",
                    kind: JointKind::Rope,
                    a: 0,
                    b: 1,
                    anchor_a_m: DVec3::ZERO,
                    anchor_b_m: DVec3::ZERO,
                    axis_a: None,
                    axis_b: None,
                },
                &bodies,
            )
            .unwrap();
            rope.rest_length_m = 2.0;
            let mut scene = make_scene(bodies, 1.0 / 60.0, 1);
            scene.gravity_m_s2 = DVec3::ZERO;
            scene.joints = vec![rope];
            scene
        };
        // Drag case.
        let mut scene = make(0.04);
        // Long delay so the woken island does not re-sleep during
        // the drag measurement (re-sleep after the stated delay at
        // sub-threshold common speed is the stated semantics).
        let mut solver = RigidSolver::new(RigidSolverSettings {
            sleep_delay_steps: 600,
            ..sleep_settings()
        });
        let mut woke_at = None;
        for step in 0..240 {
            solver.step(&mut scene).unwrap();
            if woke_at.is_none() && scene.bodies[0].state == BodyState::Dynamic {
                woke_at = Some(step);
            }
        }
        let woke_at = woke_at.expect("slow jointed drag must wake the sleeping crate");
        assert!(woke_at < 10, "woke late at step {woke_at}");
        assert!(
            scene.bodies[0].position_m.x > 0.01,
            "crate was not dragged: x={}",
            scene.bodies[0].position_m.x
        );
        println!(
            "sleep drag: woke at {woke_at}, crate x={:.4}",
            scene.bodies[0].position_m.x
        );
        // Jitter controls: sub-floor motion and exact rest.
        for speed in [0.0, 5.0e-4] {
            let mut scene = make(speed);
            let mut solver = RigidSolver::new(sleep_settings());
            for _ in 0..240 {
                solver.step(&mut scene).unwrap();
                assert_eq!(
                    scene.bodies[0].state,
                    BodyState::Sleeping,
                    "jitter speed {speed} woke the crate"
                );
            }
        }
        // Slack rope: a slowly moving ball the rope does not yet
        // constrain must not wake the crate either.
        let mut scene = make(0.04);
        scene.joints[0].rest_length_m = 10.0;
        let mut solver = RigidSolver::new(sleep_settings());
        for _ in 0..60 {
            solver.step(&mut scene).unwrap();
            assert_eq!(
                scene.bodies[0].state,
                BodyState::Sleeping,
                "slack rope woke"
            );
        }
    }

    #[test]
    fn slow_contact_push_wakes_sleeping_island_without_jitter_wake() {
        // Refresh cycle 8 semantics, bands stated before
        // measuring: zero gravity, sleeping crate (box half 0.5
        // at x=0), awake ball (r=0.5) touching its +x face
        // (centre x=1.0). Closing at 0.04 and 0.01 m/s -- below
        // the 0.05 sleep threshold, so the old fast-neighbour
        // rule never fired and the ball anchored against
        // infinite mass -- must wake the crate within 10
        // substeps and actually push it (x < -0.01 over 240
        // substeps). Controls that must NOT wake in 240
        // substeps: exact rest, sub-floor closing 5e-4 m/s,
        // separating at 0.04, tangential at 0.04, and fast
        // tangential at 2.0 m/s (past the sleep threshold: the
        // old rule jitter-woke on speed alone). A ball separated
        // by a 1 cm gap closing at 0.04 wakes only on contact
        // (after ~15 substeps, not at step 0).
        let make = |ball_pos: [f64; 3], ball_vel: [f64; 3]| {
            let mut crate_body = box_body(0, "crate", [0.0, 0.5, 0.0], [0.0; 3]);
            crate_body.state = BodyState::Sleeping;
            let ball = sphere_body(1, "ball", ball_pos, ball_vel);
            let mut scene = make_scene(vec![crate_body, ball], 1.0 / 60.0, 1);
            scene.gravity_m_s2 = DVec3::ZERO;
            scene
        };
        for speed in [0.04, 0.01] {
            let mut scene = make([1.0, 0.5, 0.0], [-speed, 0.0, 0.0]);
            let mut solver = RigidSolver::new(RigidSolverSettings {
                sleep_delay_steps: 600,
                ..sleep_settings()
            });
            let mut woke_at = None;
            for step in 0..240 {
                solver.step(&mut scene).unwrap();
                if woke_at.is_none() && scene.bodies[0].state == BodyState::Dynamic {
                    woke_at = Some(step);
                }
            }
            let woke_at = woke_at.expect("slow contact push must wake the sleeping crate");
            assert!(woke_at < 10, "speed {speed} woke late at step {woke_at}");
            assert!(
                scene.bodies[0].position_m.x < -0.01,
                "speed {speed}: crate was not pushed: x={}",
                scene.bodies[0].position_m.x
            );
            println!(
                "sleep contact push {speed}: woke at {woke_at}, crate x={:.4}",
                scene.bodies[0].position_m.x
            );
        }
        for (label, vel) in [
            ("rest", [0.0, 0.0, 0.0]),
            ("sub-floor closing", [-5.0e-4, 0.0, 0.0]),
            ("separating", [0.04, 0.0, 0.0]),
            ("tangential", [0.0, 0.0, 0.04]),
            ("fast tangential", [0.0, 0.0, 2.0]),
            ("fast separating", [2.0, 0.0, 0.0]),
        ] {
            let mut scene = make([1.0, 0.5, 0.0], vel);
            let mut solver = RigidSolver::new(sleep_settings());
            for _ in 0..240 {
                solver.step(&mut scene).unwrap();
                assert_eq!(
                    scene.bodies[0].state,
                    BodyState::Sleeping,
                    "{label} woke the crate"
                );
            }
            assert_eq!(scene.bodies[0].position_m.x, 0.0, "{label} moved the crate");
        }
        // Separated slow approach: no wake until contact.
        let mut scene = make([1.01, 0.5, 0.0], [-0.04, 0.0, 0.0]);
        let mut solver = RigidSolver::new(RigidSolverSettings {
            sleep_delay_steps: 600,
            ..sleep_settings()
        });
        let mut woke_at = None;
        for step in 0..240 {
            solver.step(&mut scene).unwrap();
            if woke_at.is_none() && scene.bodies[0].state == BodyState::Dynamic {
                woke_at = Some(step);
            }
        }
        let woke_at = woke_at.expect("separated slow approach must wake on contact");
        assert!(
            (5..60).contains(&woke_at),
            "woke at {woke_at}, expected on contact after the 1 cm gap closes"
        );
        println!("sleep contact separated approach: woke at {woke_at}");
        // Gravity load transfer (stated semantics): an awake
        // crate resting on a sleeping crate under gravity
        // closes at g*dt each substep and wakes it -- a new
        // load is not jitter. The island then re-sleeps whole
        // after the delay.
        let mut lower = box_body(1, "lower", [0.0, 0.5, 0.0], [0.0; 3]);
        lower.state = BodyState::Sleeping;
        let upper = box_body(2, "upper", [0.0, 1.5, 0.0], [0.0; 3]);
        let mut scene = make_scene(vec![ground(0), lower, upper], 1.0 / 60.0, 1);
        let mut solver = RigidSolver::new(sleep_settings());
        solver.step(&mut scene).unwrap();
        assert_eq!(
            scene.bodies[1].state,
            BodyState::Dynamic,
            "gravity load from the awake crate must wake the sleeping crate"
        );
        let mut reslept = false;
        for _ in 0..600 {
            let report = solver.step(&mut scene).unwrap();
            if report.sleeping_bodies == 2 {
                reslept = true;
                break;
            }
        }
        assert!(reslept, "stack island must re-sleep whole after the delay");
    }

    /// Mass-ratio stack (adversarial cycles 4-5, contact-solve
    /// fix cycle 6). Bands stated before the fix was measured:
    /// equal 1 m boxes, light resting on the ground, heavy
    /// dropped 1 cm onto it, 60 Hz — at every ratio 10:1..10^7:1
    /// the light centre rests at 0.5 ± 0.02 m and the heavy at
    /// 1.5 ± 0.02 m after 120 steps, lateral drift under
    /// 0.05 m, speeds under 0.1 m/s, max penetration under
    /// 0.02 m, and total energy does not grow. The old
    /// per-manifold solve sank 65 mm at 50:1, crushed through
    /// the ground at 70:1 and ejected the light body metres at
    /// 10^4:1 with energy growing 2.3x. The ratio warning still
    /// fires at or past 50:1 (point-capped coupled solve, other
    /// geometries unproven); the energy-growth warning must not.
    /// Scale invariance is part of the band: the same ratio at
    /// different absolute masses rests the same, which the old
    /// fixed absolute regularisation broke (10:1 at
    /// 1000/10000 kg crushed through the ground).
    #[test]
    fn extreme_mass_ratio_stack_rests_and_warns_in_report() {
        let stack = |light_kg: f64, heavy_kg: f64, steps: u32| {
            make_scene(
                vec![
                    ground(0),
                    body(
                        1,
                        "light",
                        BodyState::Dynamic,
                        light_kg,
                        [0.0, 0.5, 0.0],
                        [0.0; 3],
                        RigidShape::Box {
                            half_extents_m: [0.5, 0.5, 0.5],
                            margin_m: 0.0,
                        },
                    ),
                    body(
                        2,
                        "heavy",
                        BodyState::Dynamic,
                        heavy_kg,
                        [0.0, 1.51, 0.0],
                        [0.0; 3],
                        RigidShape::Box {
                            half_extents_m: [0.5, 0.5, 0.5],
                            margin_m: 0.0,
                        },
                    ),
                ],
                1.0 / 60.0,
                steps,
            )
        };
        let assert_rests = |light_kg: f64, heavy_kg: f64, steps: u32| {
            let mut scene = stack(light_kg, heavy_kg, steps);
            let report = RigidSolver::default().run(&mut scene).unwrap();
            let light = &report.bodies[1];
            let heavy = &report.bodies[2];
            assert!(
                (light.position_m[1] - 0.5).abs() < 0.02,
                "{light_kg}/{heavy_kg} light y {}",
                light.position_m[1]
            );
            assert!(
                (heavy.position_m[1] - 1.5).abs() < 0.02,
                "{light_kg}/{heavy_kg} heavy y {}",
                heavy.position_m[1]
            );
            for (name, summary) in [("light", light), ("heavy", heavy)] {
                let lateral =
                    (summary.position_m[0].powi(2) + summary.position_m[2].powi(2)).sqrt();
                let speed = summary
                    .velocity_m_s
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    lateral < 0.05,
                    "{light_kg}/{heavy_kg} {name} lateral {lateral}"
                );
                assert!(speed < 0.1, "{light_kg}/{heavy_kg} {name} speed {speed}");
            }
            assert!(
                report.max_penetration_m < 0.02,
                "{light_kg}/{heavy_kg} max penetration {}",
                report.max_penetration_m
            );
            assert!(
                report.final_energy_j <= report.initial_energy_j * 1.01,
                "{light_kg}/{heavy_kg} energy {} -> {}",
                report.initial_energy_j,
                report.final_energy_j
            );
            assert!(
                !report.warnings.iter().any(|w| w.contains("energy grew")),
                "{light_kg}/{heavy_kg} {:?}",
                report.warnings
            );
            report
        };
        // Ratio sweep at light = 1 kg, plus the cycle-4 exact
        // case and scale-invariance pairs.
        for (light_kg, heavy_kg) in [
            (1.0, 10.0),
            (1.0, 100.0),
            (1.0, 10_000.0),
            (1.0, 10_000_000.0),
            (0.001, 10_000.0),
            (0.01, 1.0),
            (100.0, 10_000.0),
            (0.001, 0.01),
            (1000.0, 10_000.0),
        ] {
            assert_rests(light_kg, heavy_kg, 120);
        }
        // Long horizon (refresh cycle 7): the several-hundred-
        // step ejection measured in cycle 6 (30:1..10^5:1 by 600
        // steps, 10:1 by 380) was the positional stick cancelling
        // the position-normal correction's own tangential anchor
        // motion; with the stick target fixed to the predict
        // drift, the aligned stack rests at 600 steps at every
        // measured ratio 10:1..10^7:1 (tilt <= 1e-4 rad, speeds
        // <= 4.3e-5 m/s) and at 1800 steps at 100:1/1000:1.
        // Encode the gate ratios at 600 steps in the same bands.
        for (light_kg, heavy_kg) in [(1.0, 100.0), (1.0, 1000.0)] {
            assert_rests(light_kg, heavy_kg, 600);
        }
        // The ratio warning still names the extreme case; 10:1
        // rests with no warning at all.
        let report = assert_rests(0.001, 10_000.0, 120);
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("extreme mass ratio 1.000e7:1")),
            "{:?}",
            report.warnings
        );
        let report = assert_rests(1.0, 10.0, 120);
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        // Exactly 50:1 warns (refresh cycle 7, kept cycle 8):
        // the threshold is inclusive, a naming line.
        let report = assert_rests(1.0, 50.0, 120);
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("extreme mass ratio 5.000e1:1")),
            "{:?}",
            report.warnings
        );
    }

    /// Yawed/pitched heavy box on a light box (refresh cycle
    /// 8). Bands stated before measuring: equal 1 m boxes,
    /// light resting on the ground, heavy dropped 1 cm onto
    /// it, 60 Hz, 600 steps — light centre 0.5 ± 0.02 m,
    /// heavy 1.5 ± 0.02 m, lateral drift under 0.05 m, speeds
    /// under 0.1 m/s, max penetration under 0.02 m, energy
    /// does not grow. On the cycle-7 base the yawed stack
    /// collapsed at every ratio (support sampling yielded a
    /// single witness for the octagonal face patch) and the
    /// 1-degree pitched stack collapsed non-monotonically in
    /// ratio (10/20/40/50:1 fell, 15/25/30:1 rested) through
    /// checkerboard positional-stick impulses admitted by an
    /// impact-scale stick cone. Face clipping supplies the
    /// patch witnesses; the stick cone is charged against the
    /// positional normal impulse and its drift target is
    /// beta-relaxed like the normal correction.
    #[test]
    fn yawed_and_pitched_heavy_stack_rests_600_steps() {
        let run = |heavy_kg: f64, axis: DVec3, degrees: f64| {
            let cube = |id: u64, name: &str, mass_kg: f64, y: f64| {
                body(
                    id,
                    name,
                    BodyState::Dynamic,
                    mass_kg,
                    [0.0, y, 0.0],
                    [0.0; 3],
                    RigidShape::Box {
                        half_extents_m: [0.5, 0.5, 0.5],
                        margin_m: 0.0,
                    },
                )
            };
            let mut scene = make_scene(
                vec![
                    ground(0),
                    cube(1, "light", 1.0, 0.5),
                    cube(2, "heavy", heavy_kg, 1.51),
                ],
                1.0 / 60.0,
                600,
            );
            scene.bodies[2].rotation = DQuat::from_axis_angle(axis, degrees.to_radians());
            let report = RigidSolver::default().run(&mut scene).unwrap();
            (scene, report)
        };
        for (heavy_kg, axis, degrees) in [
            (10.0, DVec3::Y, 5.0),
            (50.0, DVec3::Y, 5.0),
            (1000.0, DVec3::Y, 5.0),
            (10.0, DVec3::Z, 1.0),
            (20.0, DVec3::Z, 1.0),
            (50.0, DVec3::Z, 1.0),
            (50.0, DVec3::Z, 3.0),
        ] {
            let (scene, report) = run(heavy_kg, axis, degrees);
            let light = &report.bodies[1];
            let heavy = &report.bodies[2];
            assert!(
                (light.position_m[1] - 0.5).abs() < 0.02,
                "{heavy_kg} axis {axis:?} {degrees}deg light y {}",
                light.position_m[1]
            );
            assert!(
                (heavy.position_m[1] - 1.5).abs() < 0.02,
                "{heavy_kg} axis {axis:?} {degrees}deg heavy y {}",
                heavy.position_m[1]
            );
            for (name, summary) in [("light", light), ("heavy", heavy)] {
                let lateral =
                    (summary.position_m[0].powi(2) + summary.position_m[2].powi(2)).sqrt();
                let speed = summary
                    .velocity_m_s
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    lateral < 0.05,
                    "{heavy_kg} axis {axis:?} {degrees}deg {name} lateral {lateral}"
                );
                assert!(
                    speed < 0.1,
                    "{heavy_kg} axis {axis:?} {degrees}deg {name} speed {speed}"
                );
            }
            // Tilt excludes yaw: angle of body +Y against world +Y.
            for (index, name) in [(1, "light"), (2, "heavy")] {
                let tilt = (scene.bodies[index].rotation * DVec3::Y).angle_between(DVec3::Y);
                assert!(
                    tilt < 0.01,
                    "{heavy_kg} axis {axis:?} {degrees}deg {name} tilt {tilt}"
                );
            }
            assert!(
                report.max_penetration_m < 0.02,
                "{heavy_kg} axis {axis:?} {degrees}deg max penetration {}",
                report.max_penetration_m
            );
            assert!(
                report.final_energy_j <= report.initial_energy_j,
                "{heavy_kg} axis {axis:?} {degrees}deg energy {} -> {}",
                report.initial_energy_j,
                report.final_energy_j
            );
        }
    }

    /// Light-pitched and yaw+pitch stacks (refresh cycle 9).
    /// Bands stated before measuring: equal 1 m boxes, light
    /// resting on the ground, heavy dropped 1 cm, 60 Hz, 600
    /// steps — centres within 0.02 m of rest, lateral drift
    /// under 0.05 m, tilt under 0.01 rad, speeds under
    /// 0.1 m/s, max penetration under 0.02 m, energy does not
    /// grow. On the cycle-8 base the 1-degree pitched light
    /// box translated ~2.53 m at 10:1 (0.17 m at 50:1) and
    /// the yaw5+pitch1 heavy box collapsed at 10:1: gap
    /// (slop) points were glued at zero normal velocity and
    /// carried checkerboard friction impulses inside
    /// impact-scale cones that later gravity-scale cones
    /// could not remove, so the stack walked/spun with
    /// growing energy. The coupled-friction diagonal
    /// regularisation (same capped form as the per-manifold
    /// friction solve) decays that checkerboard null
    /// component and rests these stacks.
    #[test]
    fn light_pitched_and_yaw_pitch_stack_rests_600_steps() {
        let run =
            |heavy_kg: f64, light_yaw: f64, light_pitch: f64, heavy_yaw: f64, heavy_pitch: f64| {
                let cube = |id: u64, name: &str, mass_kg: f64, y: f64| {
                    body(
                        id,
                        name,
                        BodyState::Dynamic,
                        mass_kg,
                        [0.0, y, 0.0],
                        [0.0; 3],
                        RigidShape::Box {
                            half_extents_m: [0.5, 0.5, 0.5],
                            margin_m: 0.0,
                        },
                    )
                };
                let mut scene = make_scene(
                    vec![
                        ground(0),
                        cube(1, "light", 1.0, 0.5),
                        cube(2, "heavy", heavy_kg, 1.51),
                    ],
                    1.0 / 60.0,
                    600,
                );
                let rot = |yaw: f64, pitch: f64| {
                    DQuat::from_axis_angle(DVec3::Y, yaw.to_radians())
                        * DQuat::from_axis_angle(DVec3::Z, pitch.to_radians())
                };
                scene.bodies[1].rotation = rot(light_yaw, light_pitch);
                scene.bodies[2].rotation = rot(heavy_yaw, heavy_pitch);
                let report = RigidSolver::default().run(&mut scene).unwrap();
                (scene, report)
            };
        // (heavy kg, light yaw, light pitch, heavy yaw, heavy pitch)
        for (heavy_kg, ly, lp, hy, hp) in [
            (10.0, 0.0, 1.0, 0.0, 0.0),
            (50.0, 0.0, 1.0, 0.0, 0.0),
            (10.0, 0.0, 0.0, 5.0, 1.0),
            (50.0, 0.0, 0.0, 5.0, 1.0),
        ] {
            let (scene, report) = run(heavy_kg, ly, lp, hy, hp);
            let light = &report.bodies[1];
            let heavy = &report.bodies[2];
            assert!(
                (light.position_m[1] - 0.5).abs() < 0.02,
                "{heavy_kg} ly{ly} lp{lp} hy{hy} hp{hp} light y {}",
                light.position_m[1]
            );
            assert!(
                (heavy.position_m[1] - 1.5).abs() < 0.02,
                "{heavy_kg} ly{ly} lp{lp} hy{hy} hp{hp} heavy y {}",
                heavy.position_m[1]
            );
            for (name, summary) in [("light", light), ("heavy", heavy)] {
                let lateral =
                    (summary.position_m[0].powi(2) + summary.position_m[2].powi(2)).sqrt();
                let speed = summary
                    .velocity_m_s
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    lateral < 0.05,
                    "{heavy_kg} ly{ly} lp{lp} hy{hy} hp{hp} {name} lateral {lateral}"
                );
                assert!(
                    speed < 0.1,
                    "{heavy_kg} ly{ly} lp{lp} hy{hy} hp{hp} {name} speed {speed}"
                );
            }
            for (index, name) in [(1, "light"), (2, "heavy")] {
                let tilt = (scene.bodies[index].rotation * DVec3::Y).angle_between(DVec3::Y);
                assert!(
                    tilt < 0.01,
                    "{heavy_kg} ly{ly} lp{lp} hy{hy} hp{hp} {name} tilt {tilt}"
                );
            }
            assert!(
                report.max_penetration_m < 0.02,
                "{heavy_kg} ly{ly} lp{lp} hy{hy} hp{hp} max penetration {}",
                report.max_penetration_m
            );
            assert!(
                report.final_energy_j <= report.initial_energy_j,
                "{heavy_kg} ly{ly} lp{lp} hy{hy} hp{hp} energy {} -> {}",
                report.initial_energy_j,
                report.final_energy_j
            );
        }
    }

    /// Coupled caps are per island, not per scene (refresh
    /// cycle 7): ten separate aligned 100:1 stacks have 80
    /// contact points in total — past the old global 64-point
    /// cap, under which every stack fell back to per-manifold
    /// Gauss-Seidel — but 8 points per island, so each stack
    /// gets the coupled solve and rests 600 steps in the
    /// mass-ratio bands, with no fallback label. A single
    /// 17-box tower (68 points, one island) past the dense cap
    /// rests under the iterative coupled solve (cycle 8) with
    /// no fallback label.
    /// Refresh cycle 8: the matrix-free coupled operator must
    /// reproduce the dense coupled mass matrix exactly (to
    /// round-off) on a system with mixed contact normals, and
    /// the iterative LCP must reproduce the dense LCP's `w`
    /// (the lambda distribution may differ in the
    /// redundant-contact null space; `w` may not).
    #[test]
    fn iterative_coupled_operator_and_lcp_match_dense() {
        // Ground + 2x2 pile of boxes (masses spread), manifolds
        // on every touching interface with face-corner points:
        // vertical normals between layers/ground, horizontal
        // normals between side neighbours.
        let mut bodies = vec![ground(0)];
        let mut id = 1u64;
        for layer in 0..2 {
            for x in 0..2 {
                for z in 0..2 {
                    bodies.push(body(
                        id,
                        &format!("pile{id}"),
                        BodyState::Dynamic,
                        1.0 + (id * 37 % 100) as f64,
                        [x as f64, 0.5 + layer as f64, z as f64],
                        [0.0; 3],
                        RigidShape::Box {
                            half_extents_m: [0.5; 3],
                            margin_m: 0.0,
                        },
                    ));
                    id += 1;
                }
            }
        }
        let scene = make_scene(bodies, 1.0 / 60.0, 1);
        let mut manifolds: Vec<ContactManifold> = Vec::new();
        let mut add_manifold = |a: usize, b: usize, normal: DVec3, centre: DVec3| {
            let helper = if normal.x.abs() < 0.9 {
                DVec3::X
            } else {
                DVec3::Y
            };
            let t1 = normal.cross(helper).normalize();
            let t2 = normal.cross(t1).normalize();
            let mut points = Vec::new();
            for s1 in [-0.5, 0.5] {
                for s2 in [-0.5, 0.5] {
                    let world = centre + t1 * s1 + t2 * s2;
                    points.push(ManifoldPoint::new(
                        a,
                        b,
                        normal,
                        world - scene.bodies[a].position_m,
                        world - scene.bodies[b].position_m,
                        0.0,
                        0.0,
                    ));
                }
            }
            manifolds.push(ContactManifold { a, b, points });
        };
        // Body index: 1 + layer*4 + x*2 + z.
        for x in 0..2 {
            for z in 0..2 {
                let bottom = 1 + x * 2 + z;
                add_manifold(
                    0,
                    bottom,
                    DVec3::Y,
                    DVec3::new(x as f64, 0.0, z as f64),
                );
                add_manifold(
                    bottom,
                    bottom + 4,
                    DVec3::Y,
                    DVec3::new(x as f64, 1.0, z as f64),
                );
            }
        }
        for layer in 0..2 {
            for z in 0..2 {
                let a = 1 + layer * 4 + z;
                add_manifold(
                    a,
                    a + 2,
                    DVec3::X,
                    DVec3::new(0.5, 0.5 + layer as f64, z as f64),
                );
            }
            for x in 0..2 {
                let a = 1 + layer * 4 + x * 2;
                add_manifold(
                    a,
                    a + 1,
                    DVec3::Z,
                    DVec3::new(x as f64, 0.5 + layer as f64, 0.5),
                );
            }
        }
        let indices: Vec<usize> = (0..manifolds.len()).collect();
        let refs = global_point_refs(&manifolds, &indices);
        let directions: Vec<DVec3> = refs
            .iter()
            .map(|r| manifolds[r.manifold].points[r.point].normal)
            .collect();
        let (matrix, _) = global_impulse_matrix(&scene, &manifolds, &refs, &directions);
        let (mut operator, _) = CoupledOperator::new(&scene, &manifolds, &refs, &directions, 0.0);
        let n = refs.len();
        // Operator apply vs dense matrix on a deterministic
        // non-symmetric vector.
        let x: Vec<f64> = (0..n)
            .map(|i| ((i * 2654435761usize) % 1000) as f64 / 250.0 - 2.0)
            .collect();
        let mut applied = vec![0.0; n];
        operator.apply(&x, &mut applied);
        for i in 0..n {
            let dense: f64 = (0..n).map(|j| matrix[i][j] * x[j]).sum();
            assert!(
                (applied[i] - dense).abs() <= 1e-12 * (1.0 + dense.abs()),
                "operator[{i}] {} vs dense {dense}",
                applied[i]
            );
        }
        // LCP with a known active pattern: q from a stated
        // lambda/w pair, w = 0 on vertical points, w > 0 on
        // horizontal points (lambda = 0 there).
        let lambda_true: Vec<f64> = (0..n)
            .map(|i| {
                if directions[i] == DVec3::Y {
                    1.0 + (i % 5) as f64
                } else {
                    0.0
                }
            })
            .collect();
        let w_true: Vec<f64> = (0..n)
            .map(|i| if directions[i] == DVec3::Y { 0.0 } else { 0.01 })
            .collect();
        let mut q = vec![0.0; n];
        operator.apply(&lambda_true, &mut q);
        for i in 0..n {
            q[i] = w_true[i] - q[i];
        }
        let lambda_dense = solve_contact_lcp(&matrix, &q, &vec![0.0; n]);
        let outcome = solve_lcp_iterative(&mut operator, &q, &vec![0.0; n], 1e-7);
        let mut w_of = |lambda: &[f64]| {
            let mut applied = vec![0.0; n];
            operator.apply(lambda, &mut applied);
            (0..n).map(|i| q[i] + applied[i]).collect::<Vec<f64>>()
        };
        let w_dense = w_of(&lambda_dense);
        let w_iter = w_of(&outcome.lambda);
        let q_scale = q.iter().copied().fold(0.0_f64, |a, v| a.max(v.abs()));
        assert!(
            outcome.residual <= 1e-6 * (1.0 + q_scale),
            "iterative LCP residual {} iterations {}",
            outcome.residual, outcome.iterations
        );
        // The redundant-contact LCP has multiple solutions
        // (measured: iterative leaves point 0 inactive with
        // w = 0.0136 where dense keeps it active at w = 0, both
        // complementary), so correctness is gated on the LCP
        // conditions themselves, not pointwise w equality.
        for i in 0..n {
            assert!(outcome.lambda[i] >= 0.0);
            assert!(
                w_iter[i] >= -1e-6 * (1.0 + q_scale),
                "w[{i}] iterative {} (dense {})",
                w_iter[i],
                w_dense[i]
            );
            assert!(
                (outcome.lambda[i] * w_iter[i]).abs() <= 1e-5 * (1.0 + q_scale),
                "complementarity[{i}] lambda {} w {}",
                outcome.lambda[i],
                w_iter[i]
            );
        }
        assert!(
            outcome.residual <= 1e-6 * (1.0 + q_scale),
            "iterative LCP residual {}",
            outcome.residual
        );
    }

    #[test]
    fn coupled_cap_is_per_island_and_fallback_is_labelled() {
        let cube = |id: u64, name: String, mass_kg: f64, pos: [f64; 3]| {
            body(
                id,
                &name,
                BodyState::Dynamic,
                mass_kg,
                pos,
                [0.0; 3],
                RigidShape::Box {
                    half_extents_m: [0.5, 0.5, 0.5],
                    margin_m: 0.0,
                },
            )
        };
        let mut bodies = vec![ground(0)];
        for stack in 0..10u64 {
            let x = stack as f64 * 3.0;
            bodies.push(cube(
                2 * stack + 1,
                format!("light{stack}"),
                1.0,
                [x, 0.5, 0.0],
            ));
            bodies.push(cube(
                2 * stack + 2,
                format!("heavy{stack}"),
                100.0,
                [x, 1.51, 0.0],
            ));
        }
        let mut scene = make_scene(bodies, 1.0 / 60.0, 600);
        let report = RigidSolver::default().run(&mut scene).unwrap();
        assert!(
            report.max_contact_points > GLOBAL_CONTACT_SOLVE_MAX_POINTS,
            "scene total {} points must pass the old global cap",
            report.max_contact_points
        );
        assert!(
            !report
                .warnings
                .iter()
                .any(|w| w.contains("coupled contact cap exceeded")),
            "{:?}",
            report.warnings
        );
        for (index, summary) in report.bodies.iter().enumerate().skip(1) {
            let rest_y = if index % 2 == 1 { 0.5 } else { 1.5 };
            assert!(
                (summary.position_m[1] - rest_y).abs() < 0.02,
                "body {index} y {} vs rest {rest_y}",
                summary.position_m[1]
            );
            let speed = summary
                .velocity_m_s
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt();
            assert!(speed < 0.1, "body {index} speed {speed}");
        }
        assert!(report.max_penetration_m < 0.02);
        assert!(report.final_energy_j <= report.initial_energy_j);

        // One island past the dense cap (refresh cycle 8): the
        // iterative coupled solve rests the 17-box tower that
        // collapsed under the per-manifold fallback, with no
        // fallback label and a measured residual under the label
        // threshold. Bottom box 1 kg, the rest 100 kg.
        let mut bodies = vec![ground(0)];
        for level in 0..17u64 {
            bodies.push(cube(
                level + 1,
                format!("tower{level}"),
                if level == 0 { 1.0 } else { 100.0 },
                [0.0, 0.5 + level as f64, 0.0],
            ));
        }
        let mut scene = make_scene(bodies, 1.0 / 60.0, 300);
        let report = RigidSolver::default().run(&mut scene).unwrap();
        assert!(
            report.largest_coupled_group_points > GLOBAL_CONTACT_SOLVE_MAX_POINTS,
            "island {} points must pass the dense cap",
            report.largest_coupled_group_points
        );
        assert!(
            !report
                .warnings
                .iter()
                .any(|w| w.contains("coupled contact cap exceeded")),
            "{:?}",
            report.warnings
        );
        assert!(
            report.coupled_solve_max_residual <= COUPLED_SOLVE_RESIDUAL_WARN,
            "iterative residual {}",
            report.coupled_solve_max_residual
        );
        for (index, summary) in report.bodies.iter().enumerate().skip(1) {
            let rest_y = index as f64 - 0.5;
            assert!(
                (summary.position_m[1] - rest_y).abs() < 0.02
                    && summary.position_m[0].abs() < 0.05
                    && summary.position_m[2].abs() < 0.05,
                "body {index} at {:?} vs rest y {rest_y}",
                summary.position_m
            );
        }
        assert!(report.max_penetration_m < 0.02);
        assert!(report.final_energy_j <= report.initial_energy_j * 1.001);
    }

    /// Refresh cycle 10 bounds, measured with the release probe
    /// (shared VM): sliding heavy-on-light is improved, not
    /// fixed — dense coupled friction as a cone QP plus
    /// speculative contact bring transient penetration to
    /// 0.017 m at 100:1 and 0.037 m at 10^4:1 (was 0.053/0.050
    /// on the cycle-9 integration base) and the 10^4:1 backward
    /// squirt to ~2.66 m (was ~3.92 m); both end at rest on the
    /// ground with energy decreased, and the run report names
    /// the squirt. An alternating-yaw 17-box tower (132-point
    /// island, support subset past the dense cap, tangential
    /// systems coupled iteratively on the final pass) rests.
    #[test]
    fn cycle9_sliding_bound_and_yawed_tower_rest() {
        let cube = |id: u64, name: &str, mass_kg: f64, pos: [f64; 3], vel: [f64; 3]| {
            body(
                id,
                name,
                BodyState::Dynamic,
                mass_kg,
                pos,
                vel,
                RigidShape::Box {
                    half_extents_m: [0.5, 0.5, 0.5],
                    margin_m: 0.0,
                },
            )
        };
        for (ratio, pen_bound, disp_bound) in [(100.0, 0.04, 1.2), (10_000.0, 0.04, 3.2)] {
            let bodies = vec![
                ground(0),
                cube(1, "light", 1.0, [0.0, 0.5, 0.0], [0.0; 3]),
                cube(2, "heavy", ratio, [0.0, 1.5, 0.0], [2.0, 0.0, 0.0]),
            ];
            let mut scene = make_scene(bodies, 1.0 / 60.0, 600);
            let report = RigidSolver::default().run(&mut scene).unwrap();
            assert!(
                report.max_penetration_m < pen_bound,
                "ratio {ratio} penetration {}",
                report.max_penetration_m
            );
            assert!(report.final_energy_j < report.initial_energy_j);
            assert!(
                report.warnings.iter().any(|w| w.contains("squirt")),
                "{:?}",
                report.warnings
            );
            for summary in report.bodies.iter().skip(1) {
                let speed = summary
                    .velocity_m_s
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt();
                assert!(speed < 0.1, "ratio {ratio} end speed {speed}");
                assert!(
                    (summary.position_m[1] - 0.5).abs() < 0.02,
                    "ratio {ratio} rest y {}",
                    summary.position_m[1]
                );
            }
            let light = &report.bodies[1].position_m;
            let disp = (light[0].powi(2) + light[2].powi(2)).sqrt();
            assert!(disp < disp_bound, "ratio {ratio} light displacement {disp}");
        }
        // Alternating-yaw tower: every box yawed +-10 degrees
        // about Y, centres aligned, touching faces.
        let mut bodies = vec![ground(0)];
        for level in 0..17u64 {
            let mut b = cube(
                level + 1,
                &format!("yaw{level}"),
                if level == 0 { 1.0 } else { 10.0 },
                [0.0, 0.5 + level as f64, 0.0],
                [0.0; 3],
            );
            let yaw = if level % 2 == 0 { 10.0_f64 } else { -10.0_f64 };
            b.rotation = DQuat::from_axis_angle(DVec3::Y, yaw.to_radians());
            bodies.push(b);
        }
        let mut scene = make_scene(bodies, 1.0 / 60.0, 300);
        let report = RigidSolver::default().run(&mut scene).unwrap();
        assert!(
            report.largest_coupled_group_points > GLOBAL_CONTACT_SOLVE_MAX_POINTS,
            "island {} points",
            report.largest_coupled_group_points
        );
        assert!(report.max_penetration_m < 0.02);
        assert!(report.final_energy_j <= report.initial_energy_j * 1.001);
        for (index, summary) in report.bodies.iter().enumerate().skip(1) {
            let rest_y = index as f64 - 0.5;
            assert!(
                (summary.position_m[1] - rest_y).abs() < 0.02
                    && summary.position_m[0].abs() < 0.05
                    && summary.position_m[2].abs() < 0.05,
                "yaw body {index} at {:?}",
                summary.position_m
            );
        }
    }

    /// Refresh cycle 10 gate H16 (bands stated before measuring
    /// in the cycle-10 report): the 16-box equal-mass
    /// alternating-yaw (+5/-5 deg) tower that hung in
    /// narrowphase at step 505 on the cycle-9 base trajectory
    /// (EPA face explosion at a nanometre-penetration interface,
    /// see narrowphase module docs) rests for the full 600
    /// steps: displacement < 0.02 m, lateral < 0.05 m, end
    /// speed < 0.1 m/s, penetration < 0.02 m, energy not grown.
    /// Measured after the fix (release probe, shared VM):
    /// displacement ~2e-7 m on the integrated trajectory and
    /// ~1e-6 m on the cycle-9 base trajectory, 124-point
    /// island, max penetration 1.5e-5 m.
    #[test]
    fn alternating_yaw_tower_16_rests_600_steps() {
        let mut bodies = vec![ground(0)];
        for level in 0..16u64 {
            let mut b = body(
                level + 1,
                &format!("yaw{level}"),
                BodyState::Dynamic,
                10.0,
                [0.0, 0.5 + level as f64, 0.0],
                [0.0; 3],
                RigidShape::Box {
                    half_extents_m: [0.5, 0.5, 0.5],
                    margin_m: 0.0,
                },
            );
            let yaw = if level % 2 == 0 { 5.0_f64 } else { -5.0_f64 };
            b.rotation = DQuat::from_axis_angle(DVec3::Y, yaw.to_radians());
            bodies.push(b);
        }
        let mut scene = make_scene(bodies, 1.0 / 60.0, 600);
        let report = RigidSolver::default().run(&mut scene).unwrap();
        assert_eq!(report.largest_coupled_group_points, 124);
        assert!(
            report.max_penetration_m < 0.02,
            "penetration {}",
            report.max_penetration_m
        );
        assert!(report.final_energy_j <= report.initial_energy_j * 1.001);
        for (index, summary) in report.bodies.iter().enumerate().skip(1) {
            let rest_y = index as f64 - 0.5;
            let disp = ((summary.position_m[0]).powi(2)
                + (summary.position_m[1] - rest_y).powi(2)
                + (summary.position_m[2]).powi(2))
            .sqrt();
            let lateral = (summary.position_m[0].powi(2) + summary.position_m[2].powi(2)).sqrt();
            let speed = summary
                .velocity_m_s
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt();
            assert!(disp < 0.02, "body {index} displacement {disp}");
            assert!(lateral < 0.05, "body {index} lateral {lateral}");
            assert!(speed < 0.1, "body {index} speed {speed}");
        }
    }

    /// Adversarial cycle 5, remaining-broken 4: plane position and
    /// offset semantics, pinned by resting height. The plane is
    /// body-space: surface world height = position_y + offset/|n|
    /// for a [0,1,0] normal, so (pos 2, off 0) and (pos 0, off 2)
    /// rest a 1 m crate at y=2.5, and (pos 2, off 1) at y=3.5.
    /// Refresh cycle 10 pile support: active-set seeding and
    /// warm-started equality solves make the 500,000
    /// point-iteration work cap sufficient for a 64-box
    /// aligned tower (256 subset points, bottom 1 kg, rest
    /// 100 kg), which collapsed before as the active set grew
    /// one interface per outer iteration and exhausted the
    /// budget with the top interfaces unsolved; and support
    /// subsets past the 256-point bound are decimated /
    /// load-selected instead of flipping the island to the
    /// per-manifold fallback, so alternating-yaw towers rest
    /// at 33 boxes (132 of 260 points coupled) and 48 boxes
    /// (192 of 380) where they collapsed before, with the
    /// partial selection labelled by counts. Cost is pinned
    /// as counts (selected subset and work cap), not
    /// wall-clock.
    #[test]
    fn cycle10_pile_support_selection_and_tower_rest() {
        let cube = |id: u64, mass_kg: f64, pos: [f64; 3], yaw_deg: f64| {
            let mut b = body(
                id,
                &format!("b{id}"),
                BodyState::Dynamic,
                mass_kg,
                pos,
                [0.0; 3],
                RigidShape::Box {
                    half_extents_m: [0.5, 0.5, 0.5],
                    margin_m: 0.0,
                },
            );
            if yaw_deg != 0.0 {
                b.rotation = DQuat::from_axis_angle(DVec3::Y, yaw_deg.to_radians());
            }
            b
        };
        let tower = |h: u64, bottom: f64, rest: f64, alt_yaw: bool| {
            let mut bodies = vec![ground(0)];
            for level in 0..h {
                let yaw = if alt_yaw {
                    if level % 2 == 0 {
                        5.0
                    } else {
                        -5.0
                    }
                } else {
                    0.0
                };
                bodies.push(cube(
                    level + 1,
                    if level == 0 { bottom } else { rest },
                    [0.0, 0.5 + level as f64, 0.0],
                    yaw,
                ));
            }
            bodies
        };
        let assert_rest = |report: &RigidRunReport, disp_band: f64| {
            assert!(
                report.max_penetration_m < 0.02,
                "penetration {}",
                report.max_penetration_m
            );
            assert!(
                report.final_energy_j <= report.initial_energy_j * 1.001,
                "energy {} -> {}",
                report.initial_energy_j,
                report.final_energy_j
            );
            for (index, summary) in report.bodies.iter().enumerate().skip(1) {
                let rest_y = index as f64 - 0.5;
                let disp = ((summary.position_m[0]).powi(2)
                    + (summary.position_m[1] - rest_y).powi(2)
                    + (summary.position_m[2]).powi(2))
                .sqrt();
                assert!(
                    disp < disp_band,
                    "body {index} displacement {disp} at {:?}",
                    summary.position_m
                );
                let speed = summary
                    .velocity_m_s
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt();
                assert!(speed < 0.1, "body {index} speed {speed}");
            }
        };

        // 64-box aligned tower at the subset bound: exact
        // rest, converged residual, no cap label.
        let mut scene = make_scene(tower(64, 1.0, 100.0, false), 1.0 / 60.0, 300);
        let report = RigidSolver::default().run(&mut scene).unwrap();
        assert_eq!(report.largest_coupled_group_points, 256);
        assert_eq!(report.coupled_fallback_aligned_points, 0);
        assert!(
            report.coupled_solve_max_residual <= COUPLED_SOLVE_RESIDUAL_WARN,
            "residual {}",
            report.coupled_solve_max_residual
        );
        assert!(
            !report
                .warnings
                .iter()
                .any(|w| w.contains("coupled contact cap exceeded")),
            "{:?}",
            report.warnings
        );
        assert_rest(&report, 0.02);

        // Alternating-yaw towers past the bound: decimated
        // selection rests them, labelled with both counts,
        // selected subset within the bound by count.
        for (h, subset, selected) in [(33u64, 260usize, 132usize), (48, 380, 192)] {
            let mut scene = make_scene(tower(h, 10.0, 10.0, true), 1.0 / 60.0, 300);
            let report = RigidSolver::default().run(&mut scene).unwrap();
            assert_eq!(
                report.coupled_fallback_aligned_points, subset,
                "h={h} subset"
            );
            assert_eq!(
                report.coupled_partial_selected_points, selected,
                "h={h} selected"
            );
            assert!(
                report.coupled_partial_selected_points <= ITERATIVE_ALIGNED_MAX_POINTS,
                "selected {} past bound",
                report.coupled_partial_selected_points
            );
            assert!(
                report.warnings.iter().any(|w| {
                    w.contains("coupled contact cap exceeded")
                        && w.contains(&subset.to_string())
                        && w.contains(&selected.to_string())
                }),
                "h={h} warnings {:?}",
                report.warnings
            );
            assert_rest(&report, 0.05);
        }
        // Work bound by count, unchanged from cycle 9.
        assert_eq!(ITERATIVE_COUPLED_MAX_WORK, 500_000);
    }

    #[test]
    fn plane_position_and_offset_add_along_the_normal() {
        let rest_y = |position_y: f64, offset_m: f64| {
            let plane = body(
                0,
                "ground",
                BodyState::Static,
                0.0,
                [0.0, position_y, 0.0],
                [0.0; 3],
                RigidShape::Plane {
                    normal: [0.0, 1.0, 0.0],
                    offset_m,
                },
            );
            let crate_y = position_y + offset_m + 1.0;
            let mut scene = make_scene(
                vec![plane, box_body(1, "crate", [0.0, crate_y, 0.0], [0.0; 3])],
                1.0 / 60.0,
                120,
            );
            let report = RigidSolver::default().run(&mut scene).unwrap();
            assert!(report.warnings.is_empty(), "{:?}", report.warnings);
            report.bodies[1].position_m[1]
        };
        assert!((rest_y(0.0, 0.0) - 0.5).abs() < 0.01);
        assert!((rest_y(2.0, 0.0) - 2.5).abs() < 0.01);
        assert!((rest_y(0.0, 2.0) - 2.5).abs() < 0.01);
        assert!((rest_y(2.0, 1.0) - 3.5).abs() < 0.01);
    }

    /// Adversarial cycle 5 loop: a 1e308 kg crate sank through the
    /// ground and reported initial/final energy as JSON nulls beside
    /// a success label. Non-finite energy refuses by name.
    #[test]
    fn non_finite_energy_refuses_by_name() {
        let mut scene = make_scene(
            vec![
                ground(0),
                body(
                    1,
                    "crate",
                    BodyState::Dynamic,
                    1e12,
                    [0.0, 1.0, 0.0],
                    [0.0; 3],
                    RigidShape::Box {
                        half_extents_m: [0.5, 0.5, 0.5],
                        margin_m: 0.0,
                    },
                ),
            ],
            1.0 / 60.0,
            60,
        );
        // Within every input cap (mass 1e12, position/velocity/
        // gravity capped) energy cannot overflow; the guard is
        // defence in depth for direct field mutation past the
        // constructors (the old y=1e308 constructor input is now
        // refused by the cycle-7 world-coordinate cap instead).
        scene.bodies[1].position_m.y = 1e308;
        assert!(matches!(
            RigidSolver::default().run(&mut scene),
            Err(RigidError::NonFiniteEnergy { .. })
        ));
    }

    /// Adversarial cycle 8, complex combination at crate level (the
    /// scene JSON cannot express sleep — settings-only, user
    /// decision): six-DOF joint with limits/drives/friction/
    /// compliance/plasticity + prismatic slide + CCD fast sphere vs
    /// static mesh wall + terrain + mesh-block resting box (collider
    /// friction/torque) + sleep enabled, all in one island graph.
    /// Bands stated before measuring: finite state throughout, fast
    /// sphere stops before the wall (x < 2.99), six-DOF mass stays
    /// within its linear limits band around the mount, plastic
    /// offsets are recorded (not silently zeroed), and at least the
    /// resting mesh box island sleeps within 600 steps.
    #[test]
    fn complex_combination_six_dof_plasticity_ccd_terrain_mesh_sleep() {
        let scene_json = r#"{
          "schema_version":"0.1.0","case_name":"c8-crate-combo",
          "operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},
          "solver":{"kind":"rigid","rigid":{
            "gravity_m_s2":[0,-9.81,0],"dt_s":0.016666666666666666,"steps":600,
            "ccd_enabled":true,
            "terrain":{"origin_xz_m":[-8,-4],"spacing_xz_m":[1,1],"rows":3,"cols":3,
                       "heights_m":[0,0,0,0,0.1,0,0,0,0]},
            "static_meshes":[
              {"name":"wall","vertices_m":[[2.99,0,-1],[3.01,0,-1],[3.01,2,-1],[2.99,2,-1],[2.99,0,1],[3.01,0,1],[3.01,2,1],[2.99,2,1]],
               "triangles":[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5]]},
              {"name":"block","vertices_m":[[5,0,-0.5],[6,0,-0.5],[6,0.5,-0.5],[5,0.5,-0.5],[5,0,0.5],[6,0,0.5],[6,0.5,0.5],[5,0.5,0.5]],
               "triangles":[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5]]}],
            "bodies":[
              {"name":"ground","mass_kg":0,"position_m":[0,0,0],"is_static":true,
               "shape":{"kind":"plane","normal":[0,1,0],"offset_m":-0.6}},
              {"name":"fast","mass_kg":1,"position_m":[0,1,0],"velocity_m_s":[100,0,0],
               "shape":{"kind":"sphere","radius_m":0.1}},
              {"name":"mesh_box","mass_kg":1,"position_m":[5.5,0.75,0],
               "shape":{"kind":"box","half_extents_m":[0.25,0.25,0.25]}},
              {"name":"slider","mass_kg":3,"position_m":[-4,2.0,3],"velocity_m_s":[0.5,0,0],
               "shape":{"kind":"box","half_extents_m":[0.2,0.2,0.2]}},
              {"name":"rail","mass_kg":0,"position_m":[-4,2.0,3],"is_static":true,
               "shape":{"kind":"box","half_extents_m":[0.05,0.05,0.05]}},
              {"name":"sixdof_mass","mass_kg":5,"position_m":[-6,3.0,-3],
               "shape":{"kind":"box","half_extents_m":[0.3,0.3,0.3]}},
              {"name":"mount","mass_kg":0,"position_m":[-6,3.6,-3],"is_static":true,
               "shape":{"kind":"box","half_extents_m":[0.05,0.05,0.05]}}],
            "joints":[
              {"name":"rail_slide","kind":"prismatic","body_a":"rail","body_b":"slider",
               "anchor_a_m":[0,0,0],"anchor_b_m":[0,0,0],"axis_a":[1,0,0],
               "slide_limits_m":[-1.0,1.0],"slide_drive_target_m":0.5,
               "slide_drive_compliance_m_per_n":0.01,"friction_force_n":2.0,
               "compliance_m_per_n":0.0005,"plastic_yield_force_n":200.0},
              {"name":"mount6","kind":"six_dof","body_a":"mount","body_b":"sixdof_mass",
               "anchor_a_m":[0,0,0],"anchor_b_m":[0,0.6,0],
               "linear_limits_m":[[-0.2,0.2],[-0.3,0.1],null],
               "angular_limits_rad":[[-0.3,0.3],null,[-0.3,0.3]],
               "linear_drive_target_m":[0.0,-0.1,0.0],
               "linear_drive_compliance_m_per_n":0.005,
               "angular_drive_target_rad":[0.1,0.0,0.0],
               "angular_drive_compliance_rad_per_nm":0.01,
               "friction_force_n":1.0,"friction_torque_nm":0.2,
               "compliance_m_per_n":0.001,"angular_compliance_rad_per_nm":0.001,
               "plastic_yield_force_n":100.0,"plastic_yield_torque_nm":20.0}]}}}"#;
        let case = blackbird_core::CaseScene::from_json_str(scene_json).unwrap();
        let blackbird_core::scene::SolverChoice::Rigid { rigid } = &case.solver else {
            panic!("rigid solver expected");
        };
        let mut scene = RigidScene::from_params(rigid).unwrap();
        let mut solver = RigidSolver::new(RigidSolverSettings {
            sleep_enabled: true,
            sleep_delay_steps: 30,
            ccd_enabled: true,
            ..RigidSolverSettings::default()
        });
        let mut max_sleeping = 0usize;
        let mut report = None;
        for _ in 0..600 {
            let step = solver.step(&mut scene).unwrap();
            max_sleeping = max_sleeping.max(step.sleeping_bodies);
            for body in &scene.bodies {
                assert!(
                    body.position_m.is_finite() && body.velocity_m_s.is_finite(),
                    "non-finite state for {}: {:?} {:?}",
                    body.name,
                    body.position_m,
                    body.velocity_m_s
                );
            }
            report = Some(step);
        }
        let report = report.unwrap();
        let pos = |name: &str| {
            scene
                .bodies
                .iter()
                .find(|b| b.name == name)
                .unwrap()
                .position_m
        };
        assert!(
            pos("fast").x < 2.99,
            "CCD fast sphere must stop before the wall, x={}",
            pos("fast").x
        );
        assert!(
            (pos("mesh_box").y - 0.75).abs() < 0.05,
            "mesh box rests on the block, y={}",
            pos("mesh_box").y
        );
        assert!(
            (pos("sixdof_mass").x + 6.0).abs() <= 0.35,
            "six-DOF mass within linear x limit band, x={}",
            pos("sixdof_mass").x
        );
        assert!(
            max_sleeping >= 1,
            "at least one island sleeps in the combination"
        );
        assert!(
            scene.joints.iter().all(|j| !j.broken),
            "no joint breaks in the combination"
        );
        let _ = report;
        println!(
            "c8 combo: fast={:?} mesh_box={:?} sixdof={:?} slider={:?} max_sleeping={max_sleeping}",
            pos("fast"),
            pos("mesh_box"),
            pos("sixdof_mass"),
            pos("slider")
        );
    }
}
