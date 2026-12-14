//! Rigid-body dynamics for Project Blackbird (steps R0–R8 + cycle 7:
//! scaffolding, implicit geometry, GJK/EPA narrowphase, BVH
//! broadphase, persistent contact manifolds with an
//! accumulated-impulse solve, XPBD joints incl. prismatic/six_dof,
//! islands and full-island sleep, CCD, terrain/mesh colliders).
//!
//! This crate will become the XPBD rigid-body solver taken from the UE Chaos
//! study (`~/workspace/aero_sim/UE_CHAOS_STUDY_TAKE_PLAN.md`): a minimal
//! evolution loop, implicit-geometry collision shapes, GJK/EPA narrowphase,
//! manifold contacts, joints, islands and sleep. That work is steps
//! R1–R10; R1–R9 are built; R10's step-back ring landed with R9, network resim stays out of scope.
//!
//! What exists is the type scaffolding the scene dispatch path needs
//! (R0: body and scene types, the iteration-settings contract, validation
//! that refuses bad inputs instead of guessing) plus the implicit
//! collision geometry (R1: sphere/box/capsule/plane with signed distance
//! and normal, support, bounding box, analytic inertia and centre of mass,
//! core+margin semantics — see `geometry`) and the narrowphase query
//! (R2: GJK distance/intersection plus EPA penetration on the cores,
//! analytic plane pairs — see `narrowphase`), the static BVH
//! broadphase with brute force kept as the gated reference (R4 — see
//! `broadphase`), and the evolution with persistent warm-started
//! contact manifolds (R3+R5: gravity/damping, accumulated normal and
//! friction impulses with a Coulomb cone, restitution with a
//! threshold, split-impulse positional correction, fixed-dt
//! substepping with a lost-time warning — see `evolution` and
//! `manifold`) and the joints (R6 + cycle 7:
//! ball/hinge/fixed/distance/rope/prismatic/six_dof XPBD
//! constraints with per-axis limits, compliant drives, Coulomb
//! joint friction, plasticity, compliance, and force/torque break
//! thresholds — see `joint`) and the constraint islands with
//! opt-in full-island sleep (R7 — see `island`) and CCD +
//! terrain/mesh colliders (R8 + cycle 7: dynamic/angular sweeps
//! with remainder re-sweep, contact-point friction/torque solve —
//! see `ccd` and `colliders`) and serialization + the live tier
//! (R9, cycle 8: versioned full-state snapshot/restore with
//! scene-fingerprint refusal, `LiveStepper` snapshot ring for
//! step-back, labelled live summary — see `snapshot`).
//! [`RigidScene::from_params`]
//! validates and builds a scene (bodies carry computed inertia), and
//! the `run_scene` dispatch arm solves a valid rigid scene and returns
//! the labelled rigid state summary with zero headline aero
//! coefficients — none are produced, and none are fabricated. The
//! evolution step order is written down in `DESIGN.md` next to this
//! crate.
//!
//! Clean-room rule (take-plan §0, hard): this crate is implemented from the
//! take-plan plus the published literature (Müller et al. XPBD, Bender et
//! al. PBD course notes, Gilbert–Johnson–Keerthi 1988, van den Bergen).
//! No Unreal Engine code — no functions, files, or transliterations — may
//! enter this crate, its tests, its comments, or its commits.

pub mod body;
pub mod broadphase;
pub mod ccd;
pub mod colliders;
pub mod error;
pub mod evolution;
pub mod geometry;
pub mod island;
pub mod joint;
pub mod manifold;
pub mod mesh;
pub mod narrowphase;
pub mod scene;
pub mod snapshot;
pub mod terrain;

pub use body::{BodyState, RigidBody};
pub use broadphase::{broadphase_pairs, brute_force_pairs, bvh_pairs, BroadphaseMode, StaticBvh};
pub use ccd::{
    bounding_radius_m, sweep_shape, sweep_shape_mesh, sweep_shape_motion, sweep_shape_terrain,
    sweep_sphere_mesh, sweep_sphere_terrain, ShapeMotion, SweepHit,
    CCD_SEPARATING_CONTACT_BAND_M, CCD_SEPARATING_CONTACT_MAX_APPROACH_M_S,
    CCD_TERRAIN_WINDOW_MAX_CELLS,
};
pub use colliders::{
    collider_spawn_overlaps, ColliderImpulseCache, ColliderSpawnOverlap,
    COLLIDER_COUPLING_RESIDUAL_TOLERANCE_M_S, COLLIDER_MANIFOLD_NORMAL_DOT_MIN,
    COLLIDER_VELOCITY_SLOP_M, COLLIDER_VERTEX_FEATURE_BASE, MAX_CCD_HITS_PER_SUBSTEP,
    MAX_COLLIDER_COUPLING_ROUNDS, MAX_COLLIDER_COUPLING_WORK_POINT_ROUNDS, MAX_COLLIDER_FEATURES_PER_SOURCE,
    MAX_COLLIDER_MANIFOLD_MISSED_STEPS, MAX_COLLIDER_VERTEX_SCAN_NODES,
    MAX_COLLIDER_VERTEX_SCAN_TRIANGLES,
};
pub use error::RigidError;
pub use evolution::{
    total_energy_j, AdvanceReport, RigidBodySummary, RigidJointSummary, RigidRunReport,
    RigidSolver, RigidSolverSettings, StepReport,
};
pub use evolution::{
    CONTACT_DETECTION_MARGIN_M, CONTACT_SLOP_M, COUPLED_SOLVE_RESIDUAL_WARN, GLOBAL_CONTACT_SOLVE_MAX_POINTS,
    GLOBAL_STICK_MAX_POINTS, ITERATIVE_COUPLED_MAX_ITERATIONS, ITERATIVE_ALIGNED_MAX_POINTS, ITERATIVE_COUPLED_MAX_POINTS,
    ITERATIVE_COUPLED_MAX_WORK,
    JOINT_INITIAL_ERROR_WARN_M, JOINT_INITIAL_ERROR_WARN_RAD, MAX_PUSH_OUT_CORRECTION_M,
    SLEEP_WAKE_CONTACT_SPEED_M_S, SLEEP_WAKE_JOINTED_ANGULAR_SPEED_RAD_S,
    MAX_ADVANCE_SUBSTEPS, SLEEP_WAKE_JOINTED_SPEED_M_S,
    STATIC_FRICTION_SLIP_THRESHOLD_M_S,
};
pub use geometry::{Aabb, RigidShape};
pub use island::{constraint_islands, island_is_supported};
pub use joint::{AxisDrive, HingeDrive, JointKind, JointParams, RigidJoint, SlideDrive};
pub use manifold::{ContactManifold, ManifoldCache, ManifoldPoint};
pub use mesh::{MeshClosest, MeshContact, TriangleMesh};
pub use narrowphase::{narrowphase_query, NarrowphaseResult, PlacedShape};
pub use scene::{IterationSettings, RigidScene};
pub use snapshot::{
    rigid_scene_fingerprint, LiveStepper, LiveSummary, RigidSnapshot, SnapshotBody,
    MAX_SNAPSHOT_ANGULAR_VELOCITY_RAD_S, MAX_SNAPSHOT_COLLIDER_FEATURES_PER_SOURCE,
    MAX_SNAPSHOT_IMPULSE, MAX_SNAPSHOT_IMPULSE_PER_MASS, MAX_SNAPSHOT_MANIFOLD_POINTS, MAX_SNAPSHOT_POSITION_M,
    MAX_SNAPSHOT_RING_CAPACITY, MAX_SNAPSHOT_VELOCITY_M_S,
    SnapshotColliderImpulse, SnapshotJoint, SnapshotManifold, SnapshotManifoldPoint,
    SnapshotManifolds, SnapshotSettings, SnapshotSleep, DEFAULT_SNAPSHOT_RING_CAPACITY,
    RIGID_SNAPSHOT_VERSION,
};
pub use terrain::Heightfield;
