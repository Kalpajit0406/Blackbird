//! Errors for the rigid-body crate.
//!
//! Every variant names the field and the value it refused, per the project
//! rule that a bad input stops the run with a structured diagnostic instead
//! of being silently guessed or floored.

use thiserror::Error;

/// A rigid-body input or scene the crate refuses to build or solve.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum RigidError {
    #[error("rigid scene has no bodies: add at least one body to solver.rigid.bodies")]
    NoBodies,
    #[error("rigid body name '{name}' is declared more than once: rename one of the bodies so every name is unique")]
    DuplicateBodyName { name: String },
    #[error("rigid body '{name}' has mass_kg {mass_kg}: a dynamic body needs a finite mass between 1e-9 and 1e12 kg (past that inverse mass or total energy overflows f64); a static body needs a finite mass of zero or more")]
    BadMass { name: String, mass_kg: f64 },
    #[error("rigid body '{name}' has a position component that is non-finite or past 1e6 m, or a velocity component that is non-finite or past 1e6 m/s: set position_m to scene-scale coordinates (past 1e6 m contact offsets drown in f64 rounding) and velocity_m_s to scene-scale speeds")]
    BadPosition { name: String },
    #[error("rigid body '{name}' has an invalid shape ({detail}): set every shape dimension to a finite number between 1e-9 and 1e6 m, and a plane normal to a non-zero finite vector")]
    BadShape { name: String, detail: String },
    #[error("rigid time step dt_s {dt_s} is not a finite substep between 1e-9 s and 1 s: set solver.rigid.dt_s to e.g. 1/60 s (below 1 ns dt² underflows and the joint arithmetic overflows to infinity)")]
    BadTimeStep { dt_s: f64 },
    #[error("rigid scene work is {work_steps} body+joint substeps, over the {max} budget: each body and joint is solved every substep and the run cannot be cancelled mid-solve, so reduce steps, bodies, or joints")]
    WorkBudget { work_steps: u64, max: u64 },
    #[error("rigid step count {steps} is outside 1..=1000000: set solver.rigid.steps inside that budget")]
    BadSteps { steps: u32 },
    #[error(
        "rigid gravity has a non-finite component or one past 1e6 m/s²: set solver.rigid.gravity_m_s2 to finite scene-scale numbers, e.g. [0.0, -9.81, 0.0]"
    )]
    BadGravity,
    #[error("rigid iteration count {field} = {count} is outside -1..=10000: set it to -1 (use the config setting) or a count in that range (past it the per-substep solve hangs)")]
    BadIterationCount { field: &'static str, count: i32 },
    #[error("rigid placed shape has an invalid transform ({detail}): set position_m to finite numbers and rotation to a non-zero finite quaternion")]
    BadTransform { detail: String },
    #[error("rigid plane-plane pair overlaps in an unbounded region that no translation separates: only opposite-normal planes (a slab) have a finite signed distance; make one of the planes a bounded shape or give the planes opposite normals")]
    PlanePlaneUnbounded,
    #[error("rigid body '{name}' is a dynamic plane: a plane has no finite inertia, so it cannot be integrated; make it static or kinematic, or give the body a bounded shape")]
    DynamicPlane { name: String },
    #[error("rigid body '{name}' is uninitialized: set its state to static, kinematic, sleeping, or dynamic before solving")]
    UninitializedBody { name: String },
    #[error("rigid body '{name}' has no usable inertia (a zero/non-finite inertia axis or an off-origin centre of mass): dynamic bodies need a bounded shape with positive mass")]
    BadInertia { name: String },
    #[error("rigid solver setting {field} is invalid ({detail}): set it to a finite value in its documented range")]
    BadSolverSettings { field: &'static str, detail: String },
    #[error("rigid body has an empty name: bodies are reported and addressed by name, so give every body a non-empty unique name")]
    EmptyBodyName,
    #[error("rigid body '{name}' is static but states velocity_m_s {velocity_m_s:?}: a static body never moves, so the velocity would only drag contacting bodies like a conveyor; set it to [0, 0, 0] or make the body dynamic/kinematic")]
    StaticVelocity {
        name: String,
        velocity_m_s: [f64; 3],
    },
    #[error("rigid joint name '{name}' is declared more than once: rename one of the joints so every name is unique")]
    DuplicateJointName { name: String },
    #[error("rigid joint has an empty name: joints are reported by name (including break state), so give every joint a non-empty unique name")]
    EmptyJointName,
    #[error("rigid joint '{name}' names body '{body}', which is not in the scene: joint body_a/body_b must be declared body names")]
    JointMissingBody { name: String, body: String },
    #[error("rigid joint '{name}' joins body '{body}' to itself: a joint constrains two different bodies")]
    JointSelf { name: String, body: String },
    #[error("rigid joint '{name}' joins two non-dynamic bodies: neither can move, so the constraint can never act; make at least one body dynamic")]
    JointNoDynamicBody { name: String },
    #[error("rigid joint '{name}' is anchored on plane body '{body}': a plane has no finite anchor frame or inertia; anchor the joint on a bounded body (a static box/sphere makes a fixed pivot)")]
    JointPlaneBody { name: String, body: String },
    #[error("rigid joint '{name}' has an invalid {field} ({detail}): set it to the finite value its kind documents, or remove the field if the kind does not use it")]
    BadJointField {
        name: String,
        field: &'static str,
        detail: String,
    },
    #[error("rigid scene has {count} joints, over the {max} joint budget: each joint is solved every position iteration of every substep, so reduce the joint count")]
    TooManyJoints { count: usize, max: usize },
    #[error("rigid body '{name}' reached a non-finite state at substep {step} (position {position_m:?}, velocity {velocity_m_s:?}): the stated dt/velocity/gravity overflowed f64, so no finite result exists; reduce dt_s, the initial velocity, or gravity")]
    NonFiniteState {
        name: String,
        step: u32,
        position_m: [f64; 3],
        velocity_m_s: [f64; 3],
    },
    #[error("rigid total mechanical energy is non-finite (initial {initial_energy_j} J, final {final_energy_j} J): the stated masses/positions overflowed f64, so the report would serialize energy as JSON nulls beside a success label; bring masses and positions back to physical scales")]
    NonFiniteEnergy {
        initial_energy_j: f64,
        final_energy_j: f64,
    },
    #[error("rigid terrain heightfield is invalid ({detail}): set solver.rigid.terrain to a grid of at least 2x2 finite heights with positive finite spacing")]
    BadTerrain { detail: String },
    #[error("rigid static mesh '{name}' is invalid ({detail}): fix the mesh export or the solver.rigid.static_meshes entry")]
    BadMesh { name: String, detail: String },
    #[error("rigid scene has {count} static meshes, over the {max} mesh budget: merge meshes or reduce the count")]
    TooManyMeshes { count: usize, max: usize },
    #[error("rigid swept CCD query is invalid ({detail}): set the displacement and sphere to finite values with a positive radius")]
    BadSweep { detail: String },
    #[error("rigid snapshot version {found} is not supported by this build (it reads version {supported}): re-take the snapshot with a matching build; snapshots are never migrated by guessing")]
    SnapshotVersion { found: u32, supported: u32 },
    #[error("rigid snapshot belongs to a different scene (snapshot fingerprint {snapshot}, this scene {scene}): restore it into the scene it was taken from — bodies, joints, colliders, gravity, dt, iteration settings and CCD flag must all match")]
    SnapshotSceneMismatch { snapshot: String, scene: String },
    #[error("rigid snapshot is corrupt ({detail}): the snapshot was not restored and the scene/solver are untouched; re-take it from a live solver")]
    SnapshotCorrupt { detail: String },
    #[error("rigid live step-back of {requested} substep(s) is past the snapshot ring, which holds {available} earlier state(s): step back at most {available}, or raise the ring capacity when constructing the LiveStepper")]
    StepBackPastRing { requested: usize, available: usize },
}
