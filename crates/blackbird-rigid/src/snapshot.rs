//! Serialization + live tier (step R9, built cycle 8).
//!
//! A [`RigidSnapshot`] is the full solver state needed to resume
//! bit-identically: body poses/velocities/sleep state, joint
//! runtime state (broken flags, plastic rest offsets, last
//! measured force/torque, every accumulated λ slot), the
//! persistent manifold cache (warm-start impulses, scene
//! fingerprint, previous dt), the terrain/mesh collider impulse
//! cache, the sleep counters, the `advance` accumulator
//! remainder, the step index, and the solver settings. It is
//! versioned JSON (`deny_unknown_fields` throughout; floats
//! round-trip bit-exactly through the workspace `serde_json`
//! `float_roundtrip` pin), and it carries a SHA-256 scene
//! fingerprint over everything that defines the scene but does
//! not change while it runs (bodies' mass/shape/inertia, joint
//! definitions and construction rest state, terrain, meshes,
//! gravity, dt, iteration settings, CCD flag — not poses, not
//! sleep state, not `scene.steps`, which is the caller's run
//! length, not dynamics). [`RigidSolver::restore`] refuses a
//! version mismatch, a scene mismatch, or a corrupt/non-finite
//! payload by name, and validates everything before mutating
//! anything, so a refused restore leaves scene and solver
//! untouched. Settings travel with the snapshot and are installed
//! on restore: resuming with different friction/sleep/CCD
//! settings would not be resuming the same run.
//!
//! [`LiveStepper`] wraps `step`/`advance` with a snapshot ring
//! (one state per substep, bounded capacity) for step-back
//! (the R10-ready half of the take-plan) and exposes the labelled
//! [`LiveSummary`] the UI displays: body states, contact/joint
//! counts, warnings, and headline aero coefficients of exactly
//! 0.0 with the not-computed label — this solver produces no aero
//! coefficients and none are fabricated. The UI holds no
//! simulation logic; it calls the stepper and renders the summary
//! plus body poses.
//!
//! Determinism note: snapshot/restore is exact state copying, no
//! re-derivation, so a restored run continues bit-identically
//! (gated in this module's tests across stacks, joints/plasticity,
//! sleep/wake, terrain/mesh colliders, CCD, and the accumulator).

use std::collections::{HashSet, VecDeque};

use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::body::BodyState;
use crate::broadphase::BroadphaseMode;
use crate::colliders::{ColliderImpulseCache, ColliderImpulseEntry, ColliderSource};
use crate::error::RigidError;
use crate::evolution::{
    body_summary, AdvanceReport, RigidBodySummary, RigidJointSummary, RigidSolver,
    RigidSolverSettings, StepReport, GLOBAL_CONTACT_SOLVE_MAX_POINTS,
};
use crate::geometry::RigidShape;
use crate::joint::JointRuntimeState;
use crate::manifold::{ContactManifold, ManifoldCache, ManifoldPoint};
use crate::scene::RigidScene;

/// Largest snapshot ring a [`LiveStepper`] will keep (adversarial
/// cycle 9). Each entry is a full snapshot, so an unbounded
/// capacity is an unbounded memory commitment as the run steps;
/// 100_000 states is ~28 min of step-back at 60 Hz, far past the
/// 600-state default. Past it, construction refuses by name.
pub const MAX_SNAPSHOT_RING_CAPACITY: usize = 100_000;

/// Magnitude budgets for restored snapshot state (adversarial
/// cycle 9). A snapshot is hand-editable JSON: before this, a
/// body could be restored at position/velocity 1e308 (the scene
/// constructors cap both at 1e6), a static plane could carry
/// angular velocity 100 rad/s and launch every contact body like
/// a conveyor (measured: 56 km/s), and a dynamic crate could be
/// flipped static/kinematic/sleeping-with-velocity — states the
/// solver itself never produces. The caps are generous multiples
/// of the constructor caps (a body may legitimately travel past
/// the 1e6 m input cap during a run) while keeping energy and
/// warm-start arithmetic finite: position 1e12 m (f64 resolution
/// there is ~1e-4 m), velocity/angular velocity 1e9, joint rest
/// geometry at the core joint-length cap, and cached impulses at
/// the largest physical momentum the scene caps admit
/// (mass 1e12 kg x velocity 1e6 m/s).
pub const MAX_SNAPSHOT_POSITION_M: f64 = 1.0e12;
pub const MAX_SNAPSHOT_VELOCITY_M_S: f64 = 1.0e9;
pub const MAX_SNAPSHOT_ANGULAR_VELOCITY_RAD_S: f64 = 1.0e9;
pub const MAX_SNAPSHOT_IMPULSE: f64 = 1.0e18;
/// Per-body cached-impulse budget (adversarial cycle 10): a
/// warm-start impulse is momentum, so it is bounded by the mass
/// it acts on, not only by the global cap above. The global cap
/// alone let a hand-edited collider entry carry lambda_n = 1e18
/// on a 3 kg slider: the seed is applied before the residual
/// re-solve, and the regularisation residual of that seed
/// launched the slider billions of metres (measured). Likewise
/// a manifold tangent impulse outside its Coulomb cone
/// (friction with zero normal impulse) launched a resting stack
/// at 58 km/s, because the warm start is applied as accumulated
/// state and the friction re-solve only caps the fresh part.
/// 1e7 m/s of momentum per unit mass is ten times the scene
/// constructor velocity cap and covers support impulses at the
/// gravity/dt caps (1e6 x 1 s); the global cap still binds for
/// the heaviest bodies. Cone agreement (tangent within
/// mu x normal, tangent perpendicular to the normal) is checked
/// against the snapshot's own friction settings beside this.
pub const MAX_SNAPSHOT_IMPULSE_PER_MASS: f64 = 1.0e7;
/// Manifold points per pair in a snapshot: the solver's own
/// manifold cap (`MAX_MANIFOLD_POINTS` in evolution). A cache
/// claiming 4096 points per pair is not a cache this solver wrote.
pub const MAX_SNAPSHOT_MANIFOLD_POINTS: usize = 8;
/// Collider impulse features per body per collider source: box
/// corners 0..8 plus face-vertex contacts 8..14 (cycle 10;
/// capsule probes/vertex 0..6, sphere probe 0), so the
/// persistent-manifold identity space (cycle 9, snapshot v2)
/// bounds a genuine cache at this many entries per body per
/// source (terrain + each static mesh), retained missed entries
/// included. The cycle-9 adversarial budget of 12 entries per
/// body was written against the v1 cache (one substep's solved
/// points); under v2 a body resting across terrain+mesh with
/// decayed missed entries genuinely exceeds it, so integration
/// bounds by identity space instead — still a hard cap:
/// 100_000 duplicate entries were accepted before this and made
/// every contact lookup scan them all.
pub const MAX_SNAPSHOT_COLLIDER_FEATURES_PER_SOURCE: usize =
    crate::colliders::MAX_COLLIDER_FEATURES_PER_SOURCE;

/// Snapshot format version this build writes and reads. A
/// snapshot of any other version is refused by name, never
/// migrated by guessing. Version 2 (cycle 9): collider
/// warm-start entries carry their persistent-manifold identity
/// (collider source, feature index, missed-step count);
/// version-1 snapshots are refused by the version check, since
/// their anchor-only entries cannot be given an identity
/// without guessing.
pub const RIGID_SNAPSHOT_VERSION: u32 = 2;

/// Default LiveStepper ring capacity: 600 substeps (10 s at the
/// default 60 Hz substep). Each entry is a full snapshot, so the
/// memory cost scales with scene size; the capacity is stated at
/// construction and the oldest state drops past it.
pub const DEFAULT_SNAPSHOT_RING_CAPACITY: usize = 600;

/// Solver settings as stored in a snapshot (the live
/// [`RigidSolverSettings`] with the broadphase mode by name).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotSettings {
    pub linear_damping_per_s: f64,
    pub angular_damping_per_s: f64,
    pub restitution: f64,
    pub restitution_threshold_m_s: f64,
    pub static_friction: f64,
    pub dynamic_friction: f64,
    pub max_substeps: u32,
    /// `"bvh"` or `"brute_force"`.
    pub broadphase: String,
    pub broadphase_inflation_m: f64,
    pub sleep_enabled: bool,
    pub sleep_speed_threshold_m_s: f64,
    pub sleep_angular_speed_threshold_rad_s: f64,
    pub sleep_delay_steps: u32,
    pub ccd_enabled: bool,
}

impl From<&RigidSolverSettings> for SnapshotSettings {
    fn from(settings: &RigidSolverSettings) -> Self {
        Self {
            linear_damping_per_s: settings.linear_damping_per_s,
            angular_damping_per_s: settings.angular_damping_per_s,
            restitution: settings.restitution,
            restitution_threshold_m_s: settings.restitution_threshold_m_s,
            static_friction: settings.static_friction,
            dynamic_friction: settings.dynamic_friction,
            max_substeps: settings.max_substeps,
            broadphase: match settings.broadphase {
                BroadphaseMode::Bvh => "bvh".to_string(),
                BroadphaseMode::BruteForce => "brute_force".to_string(),
            },
            broadphase_inflation_m: settings.broadphase_inflation_m,
            sleep_enabled: settings.sleep_enabled,
            sleep_speed_threshold_m_s: settings.sleep_speed_threshold_m_s,
            sleep_angular_speed_threshold_rad_s: settings.sleep_angular_speed_threshold_rad_s,
            sleep_delay_steps: settings.sleep_delay_steps,
            ccd_enabled: settings.ccd_enabled,
        }
    }
}

impl SnapshotSettings {
    fn to_settings(&self) -> Result<RigidSolverSettings, RigidError> {
        let broadphase = match self.broadphase.as_str() {
            "bvh" => BroadphaseMode::Bvh,
            "brute_force" => BroadphaseMode::BruteForce,
            other => {
                return Err(corrupt(format!(
                    "settings.broadphase '{other}' is not \"bvh\" or \"brute_force\""
                )))
            }
        };
        let settings = RigidSolverSettings {
            linear_damping_per_s: self.linear_damping_per_s,
            angular_damping_per_s: self.angular_damping_per_s,
            restitution: self.restitution,
            restitution_threshold_m_s: self.restitution_threshold_m_s,
            static_friction: self.static_friction,
            dynamic_friction: self.dynamic_friction,
            max_substeps: self.max_substeps,
            broadphase,
            broadphase_inflation_m: self.broadphase_inflation_m,
            sleep_enabled: self.sleep_enabled,
            sleep_speed_threshold_m_s: self.sleep_speed_threshold_m_s,
            sleep_angular_speed_threshold_rad_s: self.sleep_angular_speed_threshold_rad_s,
            sleep_delay_steps: self.sleep_delay_steps,
            ccd_enabled: self.ccd_enabled,
        };
        settings
            .validate()
            .map_err(|e| corrupt(format!("settings: {e}")))?;
        Ok(settings)
    }
}

/// One body's mutable state in a snapshot. Identity (mass, shape,
/// inertia) is covered by the scene fingerprint, not repeated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotBody {
    pub name: String,
    pub state: BodyState,
    pub position_m: [f64; 3],
    /// Orientation quaternion `[x, y, z, w]`, stored exactly as
    /// the solver holds it (never renormalized on restore — that
    /// would change bits).
    pub rotation_xyzw: [f64; 4],
    pub velocity_m_s: [f64; 3],
    pub angular_velocity_rad_s: [f64; 3],
}

/// One joint's mutable runtime state in a snapshot (definition
/// covered by the scene fingerprint).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotJoint {
    pub name: String,
    pub broken: bool,
    pub last_force_n: f64,
    pub last_torque_nm: f64,
    /// Plastically shifted rest state (equals the construction
    /// rest state until yield).
    pub rest_offset_a_m: [f64; 3],
    pub rest_length_m: f64,
    pub rest_relative_rotation_xyzw: [f64; 4],
    pub plastic_angle_offset_rad: f64,
    /// Accumulated XPBD λ slots (reset each substep; carried so
    /// the restored joint is bit-identical, reported force
    /// included).
    pub lambda_linear: [f64; 3],
    pub lambda_angular: [f64; 3],
    pub lambda_scalar: f64,
    pub lambda_limit: f64,
    pub lambda_drive: f64,
    pub lambda_perp: [f64; 2],
    pub lambda_slide: f64,
    pub lambda_slide_drive: f64,
    pub lambda_linear_axes: [f64; 3],
    pub lambda_linear_drive_axes: [f64; 3],
    pub lambda_angular_axes: [f64; 3],
    pub lambda_angular_drive_axes: [f64; 3],
}

/// One persistent manifold point (warm-start state).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotManifoldPoint {
    pub a: usize,
    pub b: usize,
    pub normal: [f64; 3],
    pub local_a: [f64; 3],
    pub local_b: [f64; 3],
    pub penetration_m: f64,
    pub pre_normal_velocity_m_s: f64,
    pub normal_impulse: f64,
    pub tangent_impulse: [f64; 3],
    pub positional_normal_impulse: f64,
    pub positional_tangent_impulse: [f64; 3],
}

/// One body pair's persistent manifold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotManifold {
    pub a: usize,
    pub b: usize,
    pub points: Vec<SnapshotManifoldPoint>,
}

/// The persistent manifold cache as stored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotManifolds {
    /// Manifold-cache scene fingerprint (body ids/names/states/
    /// shape kinds at cache time). Empty when the cache is cold.
    /// Note this is the cache's own guard value, distinct from
    /// the snapshot's scene fingerprint: body *states* enter it,
    /// so it is restored verbatim, not recomputed.
    pub fingerprint: Vec<u64>,
    pub prev_dt_s: Option<f64>,
    pub manifolds: Vec<SnapshotManifold>,
}

/// One terrain/mesh collider warm-start entry, with its
/// persistent-manifold identity (cycle 9, snapshot version 2):
/// `mesh_index` is `None` for the terrain heightfield, else the
/// static-mesh index; `feature` is the box corner (0..8), box
/// face-vertex (8..14, cycle 10), or probe/vertex (0..6) index;
/// `missed_steps` is the decay age of an
/// entry whose feature has not reappeared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotColliderImpulse {
    pub body_id: u64,
    pub mesh_index: Option<usize>,
    pub feature: u32,
    pub local_anchor_m: [f64; 3],
    pub normal: [f64; 3],
    pub lambda_n: f64,
    pub friction_world: [f64; 3],
    pub missed_steps: u32,
}

/// Sleep runtime state: per-body motionless counters and the
/// scene key they belong to. Both empty when sleep has never run
/// on this solver/scene pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotSleep {
    pub counters: Vec<u32>,
    pub scene_key: Vec<(u64, String)>,
}

/// A versioned snapshot of the full rigid solver state (R9).
/// See the module docs for what is and is not in it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RigidSnapshot {
    pub version: u32,
    /// SHA-256 hex of the scene definition (see
    /// [`rigid_scene_fingerprint`]).
    pub scene_fingerprint: String,
    /// Substeps taken when the snapshot was taken.
    pub step_index: u64,
    /// `advance` accumulator remainder [s]. Between `advance`
    /// calls this is at most one substep; a ring snapshot taken
    /// mid-`advance` holds the exact pending frame time, which
    /// may exceed one substep (restore, then `advance(0.0)`
    /// continues it).
    pub accumulator_s: f64,
    pub settings: SnapshotSettings,
    pub bodies: Vec<SnapshotBody>,
    pub joints: Vec<SnapshotJoint>,
    pub manifolds: SnapshotManifolds,
    pub collider_impulses: Vec<SnapshotColliderImpulse>,
    pub sleep: SnapshotSleep,
}

fn corrupt(detail: String) -> RigidError {
    RigidError::SnapshotCorrupt { detail }
}

impl RigidSnapshot {
    /// Canonical JSON. Floats round-trip bit-exactly
    /// (`float_roundtrip`); a hand-tampered non-finite float
    /// serializes as `null` and then refuses to parse back, by
    /// name, instead of restoring as a guessed number.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("snapshot of finite state serializes")
    }

    /// Parses snapshot JSON. Truncated input, unknown fields, and
    /// non-finite floats (`1e999`, `null` where a number belongs)
    /// refuse as [`RigidError::SnapshotCorrupt`] naming the parse
    /// problem; version/scene checks happen in
    /// [`RigidSolver::restore`].
    pub fn from_json(json: &str) -> Result<Self, RigidError> {
        serde_json::from_str(json)
            .map_err(|e| corrupt(format!("snapshot JSON does not parse: {e}")))
    }

    /// SHA-256 hex over the snapshot's exact field bits (float
    /// bit patterns, so `-0.0` and `0.0` differ). Two snapshots
    /// with equal hashes hold identical state; the step-back and
    /// bit-identity gates compare hashes plus raw body bits.
    pub fn state_hash(&self) -> String {
        let mut h = CanonHasher::new("blackbird-rigid-snapshot-state-v1");
        h.u32(self.version);
        h.str(&self.scene_fingerprint);
        h.u64(self.step_index);
        h.f64(self.accumulator_s);
        let s = &self.settings;
        for v in [
            s.linear_damping_per_s,
            s.angular_damping_per_s,
            s.restitution,
            s.restitution_threshold_m_s,
            s.static_friction,
            s.dynamic_friction,
            s.broadphase_inflation_m,
            s.sleep_speed_threshold_m_s,
            s.sleep_angular_speed_threshold_rad_s,
        ] {
            h.f64(v);
        }
        h.u32(s.max_substeps);
        h.str(&s.broadphase);
        h.bool(s.sleep_enabled);
        h.u32(s.sleep_delay_steps);
        h.bool(s.ccd_enabled);
        h.usize(self.bodies.len());
        for body in &self.bodies {
            h.str(&body.name);
            h.u32(body.state as u32);
            h.vec3(body.position_m);
            h.vec4(body.rotation_xyzw);
            h.vec3(body.velocity_m_s);
            h.vec3(body.angular_velocity_rad_s);
        }
        h.usize(self.joints.len());
        for joint in &self.joints {
            h.str(&joint.name);
            h.bool(joint.broken);
            h.f64(joint.last_force_n);
            h.f64(joint.last_torque_nm);
            h.vec3(joint.rest_offset_a_m);
            h.f64(joint.rest_length_m);
            h.vec4(joint.rest_relative_rotation_xyzw);
            h.f64(joint.plastic_angle_offset_rad);
            h.vec3(joint.lambda_linear);
            h.vec3(joint.lambda_angular);
            for v in [
                joint.lambda_scalar,
                joint.lambda_limit,
                joint.lambda_drive,
                joint.lambda_slide,
                joint.lambda_slide_drive,
            ] {
                h.f64(v);
            }
            for v in joint.lambda_perp {
                h.f64(v);
            }
            for arr in [
                joint.lambda_linear_axes,
                joint.lambda_linear_drive_axes,
                joint.lambda_angular_axes,
                joint.lambda_angular_drive_axes,
            ] {
                h.vec3(arr);
            }
        }
        h.usize(self.manifolds.fingerprint.len());
        for v in &self.manifolds.fingerprint {
            h.u64(*v);
        }
        h.opt_f64(self.manifolds.prev_dt_s);
        h.usize(self.manifolds.manifolds.len());
        for manifold in &self.manifolds.manifolds {
            h.usize(manifold.a);
            h.usize(manifold.b);
            h.usize(manifold.points.len());
            for point in &manifold.points {
                h.usize(point.a);
                h.usize(point.b);
                h.vec3(point.normal);
                h.vec3(point.local_a);
                h.vec3(point.local_b);
                h.f64(point.penetration_m);
                h.f64(point.pre_normal_velocity_m_s);
                h.f64(point.normal_impulse);
                h.vec3(point.tangent_impulse);
                h.f64(point.positional_normal_impulse);
                h.vec3(point.positional_tangent_impulse);
            }
        }
        h.usize(self.collider_impulses.len());
        for entry in &self.collider_impulses {
            h.u64(entry.body_id);
            match entry.mesh_index {
                None => h.u32(0),
                Some(index) => {
                    h.u32(1);
                    h.usize(index);
                }
            }
            h.u32(entry.feature);
            h.vec3(entry.local_anchor_m);
            h.vec3(entry.normal);
            h.f64(entry.lambda_n);
            h.vec3(entry.friction_world);
            h.u32(entry.missed_steps);
        }
        h.usize(self.sleep.counters.len());
        for counter in &self.sleep.counters {
            h.u32(*counter);
        }
        h.usize(self.sleep.scene_key.len());
        for (id, name) in &self.sleep.scene_key {
            h.u64(*id);
            h.str(name);
        }
        h.hex()
    }
}

/// Canonical field hasher: length-prefixed strings, float bit
/// patterns, fixed-width integers. Deterministic across runs and
/// platforms (little-endian by construction).
struct CanonHasher {
    inner: Sha256,
}

impl CanonHasher {
    fn new(domain: &str) -> Self {
        let mut inner = Sha256::new();
        inner.update(domain.as_bytes());
        inner.update([0u8]);
        Self { inner }
    }
    fn bytes(&mut self, bytes: &[u8]) {
        self.inner.update((bytes.len() as u64).to_le_bytes());
        self.inner.update(bytes);
    }
    fn str(&mut self, value: &str) {
        self.bytes(value.as_bytes());
    }
    fn bool(&mut self, value: bool) {
        self.inner.update([u8::from(value)]);
    }
    fn u32(&mut self, value: u32) {
        self.inner.update(value.to_le_bytes());
    }
    fn u64(&mut self, value: u64) {
        self.inner.update(value.to_le_bytes());
    }
    fn usize(&mut self, value: usize) {
        self.u64(value as u64);
    }
    fn f64(&mut self, value: f64) {
        self.u64(value.to_bits());
    }
    fn opt_f64(&mut self, value: Option<f64>) {
        self.bool(value.is_some());
        if let Some(value) = value {
            self.f64(value);
        }
    }
    fn vec3(&mut self, value: [f64; 3]) {
        for v in value {
            self.f64(v);
        }
    }
    fn vec4(&mut self, value: [f64; 4]) {
        for v in value {
            self.f64(v);
        }
    }
    fn opt_pair(&mut self, value: Option<(f64, f64)>) {
        self.bool(value.is_some());
        if let Some((a, b)) = value {
            self.f64(a);
            self.f64(b);
        }
    }
    fn hex(self) -> String {
        self.inner
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

/// SHA-256 hex fingerprint of a rigid scene's definition:
/// everything that must match for a snapshot restore to be the
/// same run. Covers gravity, dt, iteration settings, CCD flag,
/// each body's id/name/mass/inverse mass/inertia/centre of mass/
/// shape, each joint's definition and construction rest state,
/// the terrain grid, and each static mesh's name/vertices/
/// triangles. Excludes poses, velocities, sleep state, joint
/// runtime state (all snapshot state), and `scene.steps` (caller
/// run length, not dynamics).
pub fn rigid_scene_fingerprint(scene: &RigidScene) -> String {
    let mut h = CanonHasher::new("blackbird-rigid-scene-v1");
    h.vec3(scene.gravity_m_s2.to_array());
    h.f64(scene.dt_s);
    h.u32(scene.iteration_settings.position_iterations as u32);
    h.u32(scene.iteration_settings.velocity_iterations as u32);
    h.u32(scene.iteration_settings.projection_iterations as u32);
    h.bool(scene.ccd_enabled);
    h.usize(scene.bodies.len());
    for body in &scene.bodies {
        h.u64(body.id);
        h.str(&body.name);
        h.f64(body.mass_kg);
        h.f64(body.inv_mass);
        h.vec3(body.inertia_diag_kg_m2);
        h.vec3(body.center_of_mass_m);
        match body.shape {
            RigidShape::Sphere { radius_m, shell } => {
                h.str("sphere");
                h.f64(radius_m);
                h.bool(shell);
            }
            RigidShape::Box {
                half_extents_m,
                margin_m,
            } => {
                h.str("box");
                h.vec3(half_extents_m);
                h.f64(margin_m);
            }
            RigidShape::Capsule {
                radius_m,
                half_height_m,
            } => {
                h.str("capsule");
                h.f64(radius_m);
                h.f64(half_height_m);
            }
            RigidShape::Plane { normal, offset_m } => {
                h.str("plane");
                h.vec3(normal);
                h.f64(offset_m);
            }
        }
    }
    h.usize(scene.joints.len());
    for joint in &scene.joints {
        h.str(&joint.name);
        h.str(joint.kind.name());
        h.usize(joint.a);
        h.usize(joint.b);
        h.vec3(joint.anchor_a_m.to_array());
        h.vec3(joint.anchor_b_m.to_array());
        h.vec3(joint.axis_a.to_array());
        h.vec3(joint.axis_b.to_array());
        h.vec3(joint.ref_a.to_array());
        h.vec3(joint.ref_b.to_array());
        let (initial_offset, initial_length, initial_rotation) = joint.initial_rest_state();
        h.vec3(initial_offset.to_array());
        h.f64(initial_length);
        h.vec4([
            initial_rotation.x,
            initial_rotation.y,
            initial_rotation.z,
            initial_rotation.w,
        ]);
        h.opt_pair(joint.angle_limits_rad);
        h.bool(joint.drive.is_some());
        if let Some(drive) = joint.drive {
            h.f64(drive.target_angle_rad);
            h.f64(drive.compliance_rad_per_nm);
        }
        h.opt_pair(joint.length_limits_m);
        h.f64(joint.compliance_m_per_n);
        h.f64(joint.angular_compliance_rad_per_nm);
        h.opt_f64(joint.break_force_n);
        h.opt_f64(joint.break_torque_nm);
        h.opt_pair(joint.slide_limits_m);
        h.bool(joint.slide_drive.is_some());
        if let Some(drive) = joint.slide_drive {
            h.f64(drive.target_m);
            h.f64(drive.compliance_m_per_n);
        }
        for limits in joint.linear_limits_m {
            h.opt_pair(limits);
        }
        for limits in joint.angular_limits_rad {
            h.opt_pair(limits);
        }
        for drive in [joint.linear_drive, joint.angular_drive] {
            h.bool(drive.is_some());
            if let Some(drive) = drive {
                h.vec3(drive.target);
                h.f64(drive.compliance);
            }
        }
        h.opt_f64(joint.friction_force_n);
        h.opt_f64(joint.friction_torque_nm);
        h.opt_f64(joint.plastic_yield_force_n);
        h.opt_f64(joint.plastic_yield_torque_nm);
    }
    h.bool(scene.terrain.is_some());
    if let Some(terrain) = &scene.terrain {
        for v in terrain.origin_xz_m {
            h.f64(v);
        }
        for v in terrain.spacing_xz_m {
            h.f64(v);
        }
        h.usize(terrain.rows);
        h.usize(terrain.cols);
        h.usize(terrain.heights_m.len());
        for height in &terrain.heights_m {
            h.f64(*height);
        }
    }
    h.usize(scene.static_meshes.len());
    for mesh in &scene.static_meshes {
        h.str(&mesh.name);
        let vertices = mesh.vertices_m();
        h.usize(vertices.len());
        for vertex in vertices {
            h.vec3(vertex);
        }
        h.usize(mesh.triangles().len());
        for triangle in mesh.triangles() {
            for index in triangle {
                h.u32(*index);
            }
        }
    }
    h.hex()
}

impl RigidSolver {
    /// Takes a versioned snapshot of the full solver + scene
    /// state (R9). Infallible: it copies state exactly as held.
    /// The scene should be the one this solver has been stepping;
    /// the fingerprint binds the snapshot to it.
    pub fn snapshot(&self, scene: &RigidScene) -> RigidSnapshot {
        let (manifolds, collider_impulses, sleep_counters, sleep_scene_key) = self.snapshot_parts();
        let (cached_manifolds, cache_fingerprint, prev_dt_s) = manifolds.snapshot_parts();
        RigidSnapshot {
            version: RIGID_SNAPSHOT_VERSION,
            scene_fingerprint: rigid_scene_fingerprint(scene),
            step_index: self.steps_taken(),
            accumulator_s: self.accumulator_s(),
            settings: SnapshotSettings::from(&self.settings),
            bodies: scene
                .bodies
                .iter()
                .map(|body| SnapshotBody {
                    name: body.name.clone(),
                    state: body.state,
                    position_m: body.position_m.to_array(),
                    rotation_xyzw: [
                        body.rotation.x,
                        body.rotation.y,
                        body.rotation.z,
                        body.rotation.w,
                    ],
                    velocity_m_s: body.velocity_m_s.to_array(),
                    angular_velocity_rad_s: body.angular_velocity_rad_s.to_array(),
                })
                .collect(),
            joints: scene
                .joints
                .iter()
                .map(|joint| {
                    let state = joint.runtime_state();
                    SnapshotJoint {
                        name: joint.name.clone(),
                        broken: state.broken,
                        last_force_n: state.last_force_n,
                        last_torque_nm: state.last_torque_nm,
                        rest_offset_a_m: state.rest_offset_a_m.to_array(),
                        rest_length_m: state.rest_length_m,
                        rest_relative_rotation_xyzw: [
                            state.rest_relative_rotation.x,
                            state.rest_relative_rotation.y,
                            state.rest_relative_rotation.z,
                            state.rest_relative_rotation.w,
                        ],
                        plastic_angle_offset_rad: state.plastic_angle_offset_rad,
                        lambda_linear: state.lambda_linear.to_array(),
                        lambda_angular: state.lambda_angular.to_array(),
                        lambda_scalar: state.lambda_scalar,
                        lambda_limit: state.lambda_limit,
                        lambda_drive: state.lambda_drive,
                        lambda_perp: state.lambda_perp,
                        lambda_slide: state.lambda_slide,
                        lambda_slide_drive: state.lambda_slide_drive,
                        lambda_linear_axes: state.lambda_linear_axes,
                        lambda_linear_drive_axes: state.lambda_linear_drive_axes,
                        lambda_angular_axes: state.lambda_angular_axes,
                        lambda_angular_drive_axes: state.lambda_angular_drive_axes,
                    }
                })
                .collect(),
            manifolds: SnapshotManifolds {
                fingerprint: cache_fingerprint.to_vec(),
                prev_dt_s,
                manifolds: cached_manifolds
                    .iter()
                    .map(|manifold| SnapshotManifold {
                        a: manifold.a,
                        b: manifold.b,
                        points: manifold
                            .points
                            .iter()
                            .map(|point| SnapshotManifoldPoint {
                                a: point.a,
                                b: point.b,
                                normal: point.normal.to_array(),
                                local_a: point.local_a.to_array(),
                                local_b: point.local_b.to_array(),
                                penetration_m: point.penetration_m,
                                pre_normal_velocity_m_s: point.pre_normal_velocity_m_s,
                                normal_impulse: point.normal_impulse,
                                tangent_impulse: point.tangent_impulse.to_array(),
                                positional_normal_impulse: point.positional_normal_impulse,
                                positional_tangent_impulse: point
                                    .positional_tangent_impulse
                                    .to_array(),
                            })
                            .collect(),
                    })
                    .collect(),
            },
            collider_impulses: collider_impulses
                .snapshot_entries()
                .iter()
                .map(|entry| SnapshotColliderImpulse {
                    body_id: entry.body_id,
                    mesh_index: match entry.source {
                        ColliderSource::Terrain => None,
                        ColliderSource::Mesh(index) => Some(index),
                    },
                    feature: entry.feature,
                    local_anchor_m: entry.local_anchor_m.to_array(),
                    normal: entry.normal.to_array(),
                    lambda_n: entry.lambda_n,
                    friction_world: entry.friction_world.to_array(),
                    missed_steps: entry.missed_steps,
                })
                .collect(),
            sleep: SnapshotSleep {
                counters: sleep_counters.to_vec(),
                scene_key: sleep_scene_key.to_vec(),
            },
        }
    }

    /// Restores a snapshot into this solver + scene, installing
    /// the snapshot's settings. Refuses by name — version
    /// mismatch, scene mismatch (fingerprints named), or a
    /// corrupt/non-finite field — and validates everything before
    /// mutating anything, so a refused restore leaves both
    /// untouched. On success the next `step`/`advance` continues
    /// bit-identically to the run the snapshot was taken from.
    pub fn restore(
        &mut self,
        scene: &mut RigidScene,
        snapshot: &RigidSnapshot,
    ) -> Result<(), RigidError> {
        if snapshot.version != RIGID_SNAPSHOT_VERSION {
            return Err(RigidError::SnapshotVersion {
                found: snapshot.version,
                supported: RIGID_SNAPSHOT_VERSION,
            });
        }
        if snapshot.scene_fingerprint.len() != 64
            || !snapshot
                .scene_fingerprint
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
        {
            return Err(corrupt(format!(
                "scene_fingerprint '{}' is not a SHA-256 hex digest",
                snapshot.scene_fingerprint
            )));
        }
        let scene_fingerprint = rigid_scene_fingerprint(scene);
        if snapshot.scene_fingerprint != scene_fingerprint {
            return Err(RigidError::SnapshotSceneMismatch {
                snapshot: snapshot.scene_fingerprint.clone(),
                scene: scene_fingerprint,
            });
        }
        scene.validate()?;
        let settings = snapshot.settings.to_settings()?;
        validate_snapshot_state(scene, snapshot)?;

        // Everything validated; apply exactly as stored (no
        // renormalization, no recomputation — bits preserved).
        self.settings = settings;
        for (body, saved) in scene.bodies.iter_mut().zip(&snapshot.bodies) {
            body.state = saved.state;
            body.position_m = DVec3::from_array(saved.position_m);
            body.rotation = DQuat::from_array(saved.rotation_xyzw);
            body.velocity_m_s = DVec3::from_array(saved.velocity_m_s);
            body.angular_velocity_rad_s = DVec3::from_array(saved.angular_velocity_rad_s);
        }
        for (joint, saved) in scene.joints.iter_mut().zip(&snapshot.joints) {
            joint.restore_runtime_state(JointRuntimeState {
                broken: saved.broken,
                last_force_n: saved.last_force_n,
                last_torque_nm: saved.last_torque_nm,
                rest_offset_a_m: DVec3::from_array(saved.rest_offset_a_m),
                rest_length_m: saved.rest_length_m,
                rest_relative_rotation: DQuat::from_array(saved.rest_relative_rotation_xyzw),
                plastic_angle_offset_rad: saved.plastic_angle_offset_rad,
                lambda_linear: DVec3::from_array(saved.lambda_linear),
                lambda_angular: DVec3::from_array(saved.lambda_angular),
                lambda_scalar: saved.lambda_scalar,
                lambda_limit: saved.lambda_limit,
                lambda_drive: saved.lambda_drive,
                lambda_perp: saved.lambda_perp,
                lambda_slide: saved.lambda_slide,
                lambda_slide_drive: saved.lambda_slide_drive,
                lambda_linear_axes: saved.lambda_linear_axes,
                lambda_linear_drive_axes: saved.lambda_linear_drive_axes,
                lambda_angular_axes: saved.lambda_angular_axes,
                lambda_angular_drive_axes: saved.lambda_angular_drive_axes,
            });
        }
        let manifolds = ManifoldCache::from_snapshot_parts(
            snapshot
                .manifolds
                .manifolds
                .iter()
                .map(|manifold| ContactManifold {
                    a: manifold.a,
                    b: manifold.b,
                    points: manifold
                        .points
                        .iter()
                        .map(|point| ManifoldPoint {
                            a: point.a,
                            b: point.b,
                            normal: DVec3::from_array(point.normal),
                            local_a: DVec3::from_array(point.local_a),
                            local_b: DVec3::from_array(point.local_b),
                            penetration_m: point.penetration_m,
                            pre_normal_velocity_m_s: point.pre_normal_velocity_m_s,
                            normal_impulse: point.normal_impulse,
                            tangent_impulse: DVec3::from_array(point.tangent_impulse),
                            positional_normal_impulse: point.positional_normal_impulse,
                            positional_tangent_impulse: DVec3::from_array(
                                point.positional_tangent_impulse,
                            ),
                        })
                        .collect(),
                })
                .collect(),
            snapshot.manifolds.fingerprint.clone(),
            snapshot.manifolds.prev_dt_s,
        );
        let collider_impulses = ColliderImpulseCache::from_snapshot_entries(
            snapshot
                .collider_impulses
                .iter()
                .map(|entry| ColliderImpulseEntry {
                    body_id: entry.body_id,
                    source: match entry.mesh_index {
                        None => ColliderSource::Terrain,
                        Some(index) => ColliderSource::Mesh(index),
                    },
                    feature: entry.feature,
                    local_anchor_m: DVec3::from_array(entry.local_anchor_m),
                    normal: DVec3::from_array(entry.normal),
                    lambda_n: entry.lambda_n,
                    friction_world: DVec3::from_array(entry.friction_world),
                    missed_steps: entry.missed_steps,
                })
                .collect(),
        );
        self.restore_parts(
            snapshot.accumulator_s,
            snapshot.step_index,
            manifolds,
            collider_impulses,
            snapshot.sleep.counters.clone(),
            snapshot.sleep.scene_key.clone(),
        );
        Ok(())
    }
}

fn finite(field: &str, value: f64) -> Result<(), RigidError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(corrupt(format!("{field} is {value}, not finite")))
    }
}

fn finite3(field: &str, value: [f64; 3]) -> Result<(), RigidError> {
    for (axis, component) in value.iter().enumerate() {
        finite(&format!("{field}[{axis}]"), *component)?;
    }
    Ok(())
}

fn unit_quat(field: &str, value: [f64; 4]) -> Result<(), RigidError> {
    for (axis, component) in value.iter().enumerate() {
        finite(&format!("{field}[{axis}]"), *component)?;
    }
    let norm = DQuat::from_array(value).length();
    if (norm - 1.0).abs() > 1e-3 {
        return Err(corrupt(format!(
            "{field} has norm {norm}, not a unit quaternion"
        )));
    }
    Ok(())
}

fn unit_normal(field: &str, value: [f64; 3]) -> Result<(), RigidError> {
    finite3(field, value)?;
    let norm = DVec3::from_array(value).length();
    if (norm - 1.0).abs() > 1e-3 {
        return Err(corrupt(format!(
            "{field} has norm {norm}, not a unit normal"
        )));
    }
    Ok(())
}

/// Validates every snapshot field against the (fingerprint-
/// matched) scene. Pure: mutates nothing.
fn validate_snapshot_state(scene: &RigidScene, snapshot: &RigidSnapshot) -> Result<(), RigidError> {
    if snapshot.step_index == u64::MAX {
        return Err(corrupt(
            "step_index is u64::MAX, so the next substep would overflow the step counter"
                .to_string(),
        ));
    }
    finite("accumulator_s", snapshot.accumulator_s)?;
    if snapshot.accumulator_s < 0.0 {
        return Err(corrupt(format!(
            "accumulator_s is {}, negative pending time",
            snapshot.accumulator_s
        )));
    }
    if snapshot.bodies.len() != scene.bodies.len() {
        return Err(corrupt(format!(
            "bodies holds {} entries, the scene has {} bodies",
            snapshot.bodies.len(),
            scene.bodies.len()
        )));
    }
    for (index, (body, saved)) in scene.bodies.iter().zip(&snapshot.bodies).enumerate() {
        if saved.name != body.name {
            return Err(corrupt(format!(
                "bodies[{index}].name is '{}', the scene body is '{}'",
                saved.name, body.name
            )));
        }
        if saved.state == BodyState::Uninitialized {
            return Err(corrupt(format!(
                "bodies[{index}] ('{}') state is uninitialized",
                saved.name
            )));
        }
        // Reachable-state check (cycle 9): the only state changes
        // the solver itself makes are Dynamic <-> Sleeping (sleep
        // and wake). A snapshot flipping a static ground dynamic
        // (restore accepted, next step refused — after mutation),
        // a dynamic crate static/kinematic, or a sleeping body
        // carrying velocity (sleep zeroes both velocities) is not
        // a state this run ever held.
        let reachable = matches!(
            (body.state, saved.state),
            (BodyState::Static, BodyState::Static)
                | (BodyState::Kinematic, BodyState::Kinematic)
                | (BodyState::Dynamic, BodyState::Dynamic | BodyState::Sleeping)
                | (BodyState::Sleeping, BodyState::Sleeping | BodyState::Dynamic)
        );
        if !reachable {
            return Err(corrupt(format!(
                "bodies[{index}] ('{}') state is {:?} but the scene body is {:?}; \
                 the solver only ever moves a body between dynamic and sleeping",
                saved.name, saved.state, body.state
            )));
        }
        // A static body never moves, so its snapshot pose is its
        // scene pose (cycle 10). The scene fingerprint excludes
        // poses, so without this a snapshot could silently move
        // the ground/pivot on restore (measured: ground lifted
        // 5 m, joint force 23.9 -> 10,398 N) or restore across
        // two scenes differing only in static placement.
        if saved.state == BodyState::Static
            && (saved.position_m != body.position_m.to_array()
                || saved.rotation_xyzw
                    != [
                        body.rotation.x,
                        body.rotation.y,
                        body.rotation.z,
                        body.rotation.w,
                    ])
        {
            return Err(corrupt(format!(
                "bodies[{index}] ('{}') is static but its snapshot pose \
                 ({:?}, {:?}) differs from the scene pose ({:?}); static bodies \
                 never move — restore into the scene as constructed, or \
                 re-snapshot after moving it",
                saved.name,
                saved.position_m,
                saved.rotation_xyzw,
                body.position_m.to_array()
            )));
        }
        finite3(&format!("bodies[{index}].position_m"), saved.position_m)?;
        for (field, value, cap) in [
            ("position_m", saved.position_m, MAX_SNAPSHOT_POSITION_M),
            ("velocity_m_s", saved.velocity_m_s, MAX_SNAPSHOT_VELOCITY_M_S),
            (
                "angular_velocity_rad_s",
                saved.angular_velocity_rad_s,
                MAX_SNAPSHOT_ANGULAR_VELOCITY_RAD_S,
            ),
        ] {
            if value.iter().any(|c| c.abs() > cap) {
                return Err(corrupt(format!(
                    "bodies[{index}].{field} is {value:?}, past the {cap} magnitude \
                     budget for restored state"
                )));
            }
        }
        unit_quat(
            &format!("bodies[{index}].rotation_xyzw"),
            saved.rotation_xyzw,
        )?;
        finite3(&format!("bodies[{index}].velocity_m_s"), saved.velocity_m_s)?;
        finite3(
            &format!("bodies[{index}].angular_velocity_rad_s"),
            saved.angular_velocity_rad_s,
        )?;
        // Static and sleeping bodies carry no velocity of either
        // kind: sleep zeroes both, and a static body's angular
        // velocity is a conveyor — contact point velocity includes
        // it, so a hand-edited static plane at 100 rad/s launched
        // resting bodies at 56 km/s (measured, cycle 9). The
        // constructor already refuses static linear velocity; the
        // snapshot path checked neither angular nor sleeping.
        if matches!(saved.state, BodyState::Static | BodyState::Sleeping)
            && (saved.velocity_m_s != [0.0; 3] || saved.angular_velocity_rad_s != [0.0; 3])
        {
            return Err(corrupt(format!(
                "bodies[{index}] ('{}') is {:?} but states velocity {:?} / \
                 angular velocity {:?}; static and sleeping bodies carry neither",
                saved.name, saved.state, saved.velocity_m_s, saved.angular_velocity_rad_s
            )));
        }
    }
    if snapshot.joints.len() != scene.joints.len() {
        return Err(corrupt(format!(
            "joints holds {} entries, the scene has {} joints",
            snapshot.joints.len(),
            scene.joints.len()
        )));
    }
    for (index, (joint, saved)) in scene.joints.iter().zip(&snapshot.joints).enumerate() {
        if saved.name != joint.name {
            return Err(corrupt(format!(
                "joints[{index}].name is '{}', the scene joint is '{}'",
                saved.name, joint.name
            )));
        }
        for (field, value) in [
            ("last_force_n", saved.last_force_n),
            ("last_torque_nm", saved.last_torque_nm),
            ("rest_length_m", saved.rest_length_m),
            ("plastic_angle_offset_rad", saved.plastic_angle_offset_rad),
            ("lambda_scalar", saved.lambda_scalar),
            ("lambda_limit", saved.lambda_limit),
            ("lambda_drive", saved.lambda_drive),
            ("lambda_slide", saved.lambda_slide),
            ("lambda_slide_drive", saved.lambda_slide_drive),
        ] {
            finite(&format!("joints[{index}].{field}"), value)?;
        }
        if saved.last_force_n < 0.0 || saved.last_torque_nm < 0.0 {
            return Err(corrupt(format!(
                "joints[{index}] last force/torque ({}, {}) is negative; measured magnitudes are not",
                saved.last_force_n, saved.last_torque_nm
            )));
        }
        if saved.rest_length_m < 0.0
            || saved.rest_length_m > blackbird_core::scene::MAX_RIGID_JOINT_LENGTH_M
        {
            return Err(corrupt(format!(
                "joints[{index}].rest_length_m is {}, outside 0..={}",
                saved.rest_length_m,
                blackbird_core::scene::MAX_RIGID_JOINT_LENGTH_M
            )));
        }
        if saved.plastic_angle_offset_rad.abs()
            > blackbird_core::scene::MAX_RIGID_JOINT_LENGTH_M
        {
            return Err(corrupt(format!(
                "joints[{index}].plastic_angle_offset_rad is {}, past the {} rad budget",
                saved.plastic_angle_offset_rad,
                blackbird_core::scene::MAX_RIGID_JOINT_LENGTH_M
            )));
        }
        finite3(
            &format!("joints[{index}].rest_offset_a_m"),
            saved.rest_offset_a_m,
        )?;
        if saved
            .rest_offset_a_m
            .iter()
            .any(|c| c.abs() > blackbird_core::scene::MAX_RIGID_JOINT_LENGTH_M)
        {
            return Err(corrupt(format!(
                "joints[{index}].rest_offset_a_m is {:?}, past the {} m joint-length cap",
                saved.rest_offset_a_m,
                blackbird_core::scene::MAX_RIGID_JOINT_LENGTH_M
            )));
        }
        unit_quat(
            &format!("joints[{index}].rest_relative_rotation_xyzw"),
            saved.rest_relative_rotation_xyzw,
        )?;
        for (field, value) in [
            ("lambda_linear", saved.lambda_linear),
            ("lambda_angular", saved.lambda_angular),
            ("lambda_linear_axes", saved.lambda_linear_axes),
            ("lambda_linear_drive_axes", saved.lambda_linear_drive_axes),
            ("lambda_angular_axes", saved.lambda_angular_axes),
            ("lambda_angular_drive_axes", saved.lambda_angular_drive_axes),
        ] {
            finite3(&format!("joints[{index}].{field}"), value)?;
        }
        for (axis, value) in saved.lambda_perp.iter().enumerate() {
            finite(&format!("joints[{index}].lambda_perp[{axis}]"), *value)?;
        }
    }
    // Manifold cache: cold (empty fingerprint, no manifolds, no
    // prev dt) or warm with the cache fingerprint of this scene's
    // bodies as they were when cached. The stored fingerprint
    // mixes body states, which may since have changed (sleep),
    // so it cannot be recomputed for comparison; what can be
    // checked is shape: one entry per body, and manifolds only
    // when warm.
    let cache = &snapshot.manifolds;
    if cache.fingerprint.is_empty() {
        if !cache.manifolds.is_empty() || cache.prev_dt_s.is_some() {
            return Err(corrupt(
                "manifolds.fingerprint is empty (cold cache) but manifolds/prev_dt_s are present"
                    .to_string(),
            ));
        }
    } else if cache.fingerprint.len() != scene.bodies.len() {
        return Err(corrupt(format!(
            "manifolds.fingerprint holds {} entries, the scene has {} bodies",
            cache.fingerprint.len(),
            scene.bodies.len()
        )));
    }
    if let Some(prev_dt_s) = cache.prev_dt_s {
        finite("manifolds.prev_dt_s", prev_dt_s)?;
        // The scene steps at one fixed dt (bound by the
        // fingerprint), so a genuine cache's prev_dt is that dt.
        // Anything else scales every warm-start impulse by
        // dt/prev_dt: prev_dt 1e-308 is a 1e306x impulse
        // multiplier (cycle 9).
        if prev_dt_s != scene.dt_s {
            return Err(corrupt(format!(
                "manifolds.prev_dt_s is {prev_dt_s}, not this scene's fixed substep {}; \
                 a different prev_dt would rescale every warm-start impulse",
                scene.dt_s
            )));
        }
    }
    // Friction cones in the snapshot's own settings (cycle 10),
    // with a factor-2 slack: the friction phase reads its cone
    // from the normal impulse of its pass, and later coupling
    // rounds can redistribute the normal impulse smaller, so a
    // genuine cache measured tangent at 1.11x mu x normal. The
    // slack still refuses friction at zero normal impulse and
    // any ratio a launch needs. An absolute slack of 1 m/s of
    // momentum per unit mass rides along: when a contact
    // unloads, the normal impulse can collapse toward zero
    // while a genuine tangent residual (measured 2.3x cone at
    // 1e-3 magnitude) remains; that residual cannot launch
    // anything, and the per-mass budget bounds the rest.
    // a cached tangent impulse is warm-started as accumulated
    // state, so one outside mu x normal_impulse is a launch the
    // friction re-solve does not take back (measured 58 km/s
    // from tangent 1e6 at zero normal impulse on a resting
    // stack). The positional stick cone is mu_s x positional
    // normal, as solved.
    let mu_max = snapshot
        .settings
        .static_friction
        .max(snapshot.settings.dynamic_friction);
    let mu_static = snapshot.settings.static_friction;
    let mut seen_pairs: HashSet<(usize, usize)> = HashSet::new();
    for (index, manifold) in cache.manifolds.iter().enumerate() {
        if manifold.a >= manifold.b || manifold.b >= scene.bodies.len() {
            return Err(corrupt(format!(
                "manifolds.manifolds[{index}] pair ({}, {}) is not an ordered pair inside the scene's {} bodies",
                manifold.a,
                manifold.b,
                scene.bodies.len()
            )));
        }
        if !seen_pairs.insert((manifold.a, manifold.b)) {
            return Err(corrupt(format!(
                "manifolds.manifolds[{index}] duplicates pair ({}, {})",
                manifold.a, manifold.b
            )));
        }
        // A manifold needs a body the solver can move: detection
        // never caches a static/kinematic-only pair (cycle 10).
        if !matches!(
            snapshot.bodies[manifold.a].state,
            BodyState::Dynamic | BodyState::Sleeping
        ) && !matches!(
            snapshot.bodies[manifold.b].state,
            BodyState::Dynamic | BodyState::Sleeping
        ) {
            return Err(corrupt(format!(
                "manifolds.manifolds[{index}] pair ({}, {}) has no dynamic or \
                 sleeping body; the solver never caches such a pair",
                manifold.a, manifold.b
            )));
        }
        if manifold.points.is_empty() || manifold.points.len() > MAX_SNAPSHOT_MANIFOLD_POINTS {
            return Err(corrupt(format!(
                "manifolds.manifolds[{index}] holds {} points, outside 1..={} \
                 (the solver's own manifold cap)",
                manifold.points.len(),
                MAX_SNAPSHOT_MANIFOLD_POINTS
            )));
        }
        for (point_index, point) in manifold.points.iter().enumerate() {
            let at = format!("manifolds.manifolds[{index}].points[{point_index}]");
            if point.a != manifold.a || point.b != manifold.b {
                return Err(corrupt(format!(
                    "{at} pair ({}, {}) does not match its manifold pair ({}, {})",
                    point.a, point.b, manifold.a, manifold.b
                )));
            }
            unit_normal(&format!("{at}.normal"), point.normal)?;
            finite3(&format!("{at}.local_a"), point.local_a)?;
            finite3(&format!("{at}.local_b"), point.local_b)?;
            finite(&format!("{at}.penetration_m"), point.penetration_m)?;
            finite(
                &format!("{at}.pre_normal_velocity_m_s"),
                point.pre_normal_velocity_m_s,
            )?;
            finite(&format!("{at}.normal_impulse"), point.normal_impulse)?;
            if point.normal_impulse < 0.0 {
                return Err(corrupt(format!(
                    "{at}.normal_impulse is {}, negative accumulated impulse",
                    point.normal_impulse
                )));
            }
            finite3(&format!("{at}.tangent_impulse"), point.tangent_impulse)?;
            // Cached-geometry/impulse magnitudes (cycle 9): local
            // anchors are body-local (dimension cap 1e6 m),
            // penetration is a contact depth, and a warm-start
            // impulse past the largest physical momentum the scene
            // caps admit is fabricated energy.
            for (field, value, cap) in [
                ("local_a", point.local_a, MAX_SNAPSHOT_POSITION_M),
                ("local_b", point.local_b, MAX_SNAPSHOT_POSITION_M),
                ("tangent_impulse", point.tangent_impulse, MAX_SNAPSHOT_IMPULSE),
                (
                    "positional_tangent_impulse",
                    point.positional_tangent_impulse,
                    MAX_SNAPSHOT_IMPULSE,
                ),
            ] {
                if value.iter().any(|c| c.abs() > cap) {
                    return Err(corrupt(format!(
                        "{at}.{field} is {value:?}, past the {cap} magnitude budget"
                    )));
                }
            }
            if point.penetration_m.abs() > MAX_SNAPSHOT_POSITION_M
                || point.normal_impulse > MAX_SNAPSHOT_IMPULSE
                || point.positional_normal_impulse > MAX_SNAPSHOT_IMPULSE
            {
                return Err(corrupt(format!(
                    "{at} penetration/impulse ({}, {}, {}) is past the magnitude budget",
                    point.penetration_m, point.normal_impulse, point.positional_normal_impulse
                )));
            }
            finite(
                &format!("{at}.positional_normal_impulse"),
                point.positional_normal_impulse,
            )?;
            if point.positional_normal_impulse < 0.0 {
                return Err(corrupt(format!(
                    "{at}.positional_normal_impulse is {}, negative",
                    point.positional_normal_impulse
                )));
            }
            finite3(
                &format!("{at}.positional_tangent_impulse"),
                point.positional_tangent_impulse,
            )?;
            // Cone + per-mass momentum budgets (cycle 10, see
            // MAX_SNAPSHOT_IMPULSE_PER_MASS). Slack is relative
            // 1e-6 for solve rounding, nothing more.
            let pair_mass =
                scene.bodies[manifold.a].mass_kg + scene.bodies[manifold.b].mass_kg;
            let impulse_budget = MAX_SNAPSHOT_IMPULSE
                .min(pair_mass * MAX_SNAPSHOT_IMPULSE_PER_MASS);
            let tangent = DVec3::from_array(point.tangent_impulse);
            let positional_tangent =
                DVec3::from_array(point.positional_tangent_impulse);
            let normal = DVec3::from_array(point.normal);
            for (field, value, cone) in [
                ("normal_impulse", point.normal_impulse, None),
                (
                    "positional_normal_impulse",
                    point.positional_normal_impulse,
                    None,
                ),
                (
                    "tangent_impulse",
                    tangent.length(),
                    Some(2.0 * mu_max * point.normal_impulse),
                ),
                (
                    "positional_tangent_impulse",
                    positional_tangent.length(),
                    Some(2.0 * mu_static * point.positional_normal_impulse),
                ),
            ] {
                if value > impulse_budget {
                    return Err(corrupt(format!(
                        "{at}.{field} magnitude {value} is past the {impulse_budget} \
                         momentum budget for this pair's {pair_mass} kg \
                         ({MAX_SNAPSHOT_IMPULSE_PER_MASS} per unit mass, global \
                         cap {MAX_SNAPSHOT_IMPULSE})"
                    )));
                }
                if let Some(cone) = cone {
                    if value > cone * (1.0 + 1e-6) + pair_mass {
                        return Err(corrupt(format!(
                            "{at}.{field} magnitude {value} is outside its Coulomb \
                             cone {cone} (2 x mu x normal impulse in the snapshot \
                             settings); a warm-started friction impulse outside \
                             the cone is a launch, not a cache this solver wrote"
                        )));
                    }
                }
            }
            for (field, value) in [
                ("tangent_impulse", tangent),
                ("positional_tangent_impulse", positional_tangent),
            ] {
                let along_normal = value.dot(normal).abs();
                if along_normal > value.length() * 1e-6 + 1e-12 {
                    return Err(corrupt(format!(
                        "{at}.{field} has {along_normal} along the contact \
                         normal; a friction impulse is tangential by construction"
                    )));
                }
            }
            if point.pre_normal_velocity_m_s.abs() > MAX_SNAPSHOT_POSITION_M {
                return Err(corrupt(format!(
                    "{at}.pre_normal_velocity_m_s is {}, past the {} magnitude \
                     budget for restored state",
                    point.pre_normal_velocity_m_s, MAX_SNAPSHOT_POSITION_M
                )));
            }
        }
    }
    let collider_sources =
        usize::from(scene.terrain.is_some()) + scene.static_meshes.len();
    let collider_cap = scene.bodies.len()
        * collider_sources
        * MAX_SNAPSHOT_COLLIDER_FEATURES_PER_SOURCE;
    if snapshot.collider_impulses.len() > collider_cap {
        return Err(corrupt(format!(
            "collider_impulses holds {} entries, past the {collider_cap} a genuine \
             cache holds ({} features x {collider_sources} collider sources x {} bodies)",
            snapshot.collider_impulses.len(),
            MAX_SNAPSHOT_COLLIDER_FEATURES_PER_SOURCE,
            scene.bodies.len()
        )));
    }
    let mut seen_collider: HashSet<(u64, [u64; 3], [u64; 3])> = HashSet::new();
    let mut seen_collider_identity: HashSet<(u64, Option<usize>, u32)> = HashSet::new();
    for (index, entry) in snapshot.collider_impulses.iter().enumerate() {
        let Some(body_index) = scene.bodies.iter().position(|body| body.id == entry.body_id)
        else {
            return Err(corrupt(format!(
                "collider_impulses[{index}].body_id {} is not a body in the scene",
                entry.body_id
            )));
        };
        let body = &scene.bodies[body_index];
        // Identity a genuine cache can hold (cycle 10): entries
        // are written for dynamic bodies (which may since have
        // slept) with the feature indices their shape generates
        // — sphere probe 0, capsule probes 0..3 plus vertex
        // thirds 3..6, box corners 0..8 plus face-vertex
        // 8..14, plane none. A static/kinematic/plane entry or a
        // sphere feature 7 is poison planted for a later wake,
        // not a cache this solver wrote.
        if !matches!(
            snapshot.bodies[body_index].state,
            BodyState::Dynamic | BodyState::Sleeping
        ) {
            return Err(corrupt(format!(
                "collider_impulses[{index}] belongs to body {} ('{}'), which is \
                 {:?} in the snapshot; collider entries are only written for \
                 dynamic bodies (which may since have slept)",
                entry.body_id, body.name, snapshot.bodies[body_index].state
            )));
        }
        let feature_cap = match body.shape {
            RigidShape::Sphere { .. } => 1,
            RigidShape::Capsule { .. } => 6,
            RigidShape::Box { .. } => 14,
            RigidShape::Plane { .. } => 0,
        };
        if entry.feature >= feature_cap {
            return Err(corrupt(format!(
                "collider_impulses[{index}].feature {} is outside 0..{feature_cap} \
                 for body '{}' (sphere probe 0, capsule probes/vertex \
                 0..6, box corners/face-vertex 0..14, plane none)",
                entry.feature, body.name
            )));
        }
        finite3(
            &format!("collider_impulses[{index}].local_anchor_m"),
            entry.local_anchor_m,
        )?;
        unit_normal(&format!("collider_impulses[{index}].normal"), entry.normal)?;
        finite(
            &format!("collider_impulses[{index}].lambda_n"),
            entry.lambda_n,
        )?;
        if entry.lambda_n < 0.0 {
            return Err(corrupt(format!(
                "collider_impulses[{index}].lambda_n is {}, negative",
                entry.lambda_n
            )));
        }
        finite3(
            &format!("collider_impulses[{index}].friction_world"),
            entry.friction_world,
        )?;
        match entry.mesh_index {
            None => {
                if scene.terrain.is_none() {
                    return Err(corrupt(format!(
                        "collider_impulses[{index}].mesh_index is null (terrain) but the \
                         scene has no terrain"
                    )));
                }
            }
            Some(mesh_index) if mesh_index >= scene.static_meshes.len() => {
                return Err(corrupt(format!(
                    "collider_impulses[{index}].mesh_index {mesh_index} is not a static \
                     mesh in the scene ({} meshes)",
                    scene.static_meshes.len()
                )));
            }
            Some(_) => {}
        }
        if entry.feature >= MAX_SNAPSHOT_COLLIDER_FEATURES_PER_SOURCE as u32 {
            return Err(corrupt(format!(
                "collider_impulses[{index}].feature {} is outside 0..{} (box corners \
                 0..8, box face-vertex 8..14, probes/vertex 0..6)",
                entry.feature, MAX_SNAPSHOT_COLLIDER_FEATURES_PER_SOURCE
            )));
        }
        if entry.missed_steps > crate::colliders::MAX_COLLIDER_MANIFOLD_MISSED_STEPS {
            return Err(corrupt(format!(
                "collider_impulses[{index}].missed_steps {} exceeds the retained \
                 bound {}",
                entry.missed_steps,
                crate::colliders::MAX_COLLIDER_MANIFOLD_MISSED_STEPS
            )));
        }
        if entry.lambda_n > MAX_SNAPSHOT_IMPULSE
            || entry.friction_world.iter().any(|c| c.abs() > MAX_SNAPSHOT_IMPULSE)
            || entry
                .local_anchor_m
                .iter()
                .any(|c| c.abs() > MAX_SNAPSHOT_POSITION_M)
        {
            return Err(corrupt(format!(
                "collider_impulses[{index}] anchor/impulse is past the magnitude budget"
            )));
        }
        // Cone + per-mass momentum budget (cycle 10): the seed
        // is applied before the residual re-solve, so friction
        // outside mu x lambda_n launched a resting slider at
        // ~11 km/s and lambda_n = 1e18 on 3 kg left a
        // regularisation residual of billions of metres
        // (measured). Decayed missed entries halve both sides,
        // so the cone survives retention.
        let impulse_budget =
            MAX_SNAPSHOT_IMPULSE.min(body.mass_kg * MAX_SNAPSHOT_IMPULSE_PER_MASS);
        let friction = DVec3::from_array(entry.friction_world);
        if entry.lambda_n > impulse_budget || friction.length() > impulse_budget {
            return Err(corrupt(format!(
                "collider_impulses[{index}] lambda_n/friction ({}, {}) is past \
                 the {impulse_budget} momentum budget for body '{}' at {} kg \
                 ({MAX_SNAPSHOT_IMPULSE_PER_MASS} per unit mass, global cap \
                 {MAX_SNAPSHOT_IMPULSE})",
                entry.lambda_n,
                friction.length(),
                body.name,
                body.mass_kg
            )));
        }
        let cone = 2.0 * mu_max * entry.lambda_n;
        if friction.length() > cone * (1.0 + 1e-6) + body.mass_kg {
            return Err(corrupt(format!(
                "collider_impulses[{index}].friction_world magnitude {} is \
                 outside its Coulomb cone {cone} (2 x mu x lambda_n in the \
                 snapshot settings); a warm-started friction seed outside \
                 the cone is a launch, not a cache this solver wrote",
                friction.length()
            )));
        }
        let along_normal = friction.dot(DVec3::from_array(entry.normal)).abs();
        if along_normal > friction.length() * 1e-6 + 1e-12 {
            return Err(corrupt(format!(
                "collider_impulses[{index}].friction_world has {along_normal} \
                 along the entry normal; a friction impulse is tangential \
                 by construction"
            )));
        }
        if !seen_collider_identity.insert((entry.body_id, entry.mesh_index, entry.feature)) {
            return Err(corrupt(format!(
                "collider_impulses[{index}] duplicates an earlier entry for body {} \
                 with the same persistent-manifold identity (mesh_index {:?}, feature {})",
                entry.body_id, entry.mesh_index, entry.feature
            )));
        }
        let key = (
            entry.body_id,
            entry.local_anchor_m.map(f64::to_bits),
            entry.normal.map(f64::to_bits),
        );
        if !seen_collider.insert(key) {
            return Err(corrupt(format!(
                "collider_impulses[{index}] duplicates an earlier entry for body {} \
                 at the same anchor/normal",
                entry.body_id
            )));
        }
    }
    // Sleep state: both halves empty (never ran) or a full key
    // matching this scene with one counter per body.
    let sleep = &snapshot.sleep;
    if sleep.counters.is_empty() && sleep.scene_key.is_empty() {
        // Cold: fine.
    } else {
        let expected_key: Vec<(u64, String)> = scene
            .bodies
            .iter()
            .map(|body| (body.id, body.name.clone()))
            .collect();
        if sleep.scene_key != expected_key {
            return Err(corrupt(
                "sleep.scene_key does not match this scene's body ids/names".to_string(),
            ));
        }
        if sleep.counters.len() != scene.bodies.len() {
            return Err(corrupt(format!(
                "sleep.counters holds {} entries, the scene has {} bodies",
                sleep.counters.len(),
                scene.bodies.len()
            )));
        }
    }
    Ok(())
}

/// Labelled live summary (R9): what the UI displays. Body and
/// joint states are the solver's current state; counts come from
/// the last substep; headline aero coefficients are exactly 0.0
/// because this solver computes none.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LiveSummary {
    pub label: String,
    pub step_index: u64,
    pub dt_s: f64,
    /// `step_index * dt_s` [s].
    pub simulated_time_s: f64,
    pub bodies: Vec<RigidBodySummary>,
    pub joints: Vec<RigidJointSummary>,
    /// Contact points in the last substep (0 before the first).
    pub contact_points: usize,
    pub candidate_pairs: usize,
    pub max_penetration_m: f64,
    pub sleeping_bodies: usize,
    pub broken_joints: usize,
    /// CCD hits in the last substep (0 unless CCD is on).
    pub ccd_hits: usize,
    pub static_collider_contacts: usize,
    /// Snapshot states available for step-back.
    pub step_back_available: usize,
    /// Honest-limit warnings whose condition currently holds
    /// (broken joints by name, CCD/collider limits when active,
    /// lost time from the last `advance`, coupled-cap fallback).
    pub warnings: Vec<String>,
    /// Always exactly 0.0: no aero coefficients are computed.
    pub headline_cl: f64,
    pub headline_cd: f64,
    pub headline_cm: f64,
    pub headline_note: String,
}

/// Live rigid tier (R9): owns a scene + solver, steps/advances
/// it, keeps a bounded snapshot ring for step-back, and reports
/// the labelled [`LiveSummary`]. All simulation logic stays in
/// [`RigidSolver`]; this type is state keeping only.
#[derive(Debug, Clone)]
pub struct LiveStepper {
    scene: RigidScene,
    solver: RigidSolver,
    ring: VecDeque<RigidSnapshot>,
    ring_capacity: usize,
    initial: RigidSnapshot,
    last_step: Option<StepReport>,
    last_advance_warning: Option<String>,
}

impl LiveStepper {
    /// Builds a live stepper over a validated scene. The ring
    /// holds at most `ring_capacity` pre-substep states (oldest
    /// dropped); 0 is refused by name, since step-back would
    /// silently never work.
    pub fn new(
        scene: RigidScene,
        settings: RigidSolverSettings,
        ring_capacity: usize,
    ) -> Result<Self, RigidError> {
        settings.validate()?;
        scene.validate()?;
        if ring_capacity == 0 || ring_capacity > MAX_SNAPSHOT_RING_CAPACITY {
            return Err(RigidError::BadSolverSettings {
                field: "snapshot_ring_capacity",
                detail: format!(
                    "{ring_capacity} states is outside 1..={MAX_SNAPSHOT_RING_CAPACITY}: \
                     0 can never step back, and each ring entry is a full snapshot, \
                     so an unbounded capacity is an unbounded memory commitment"
                ),
            });
        }
        let solver = RigidSolver::new(settings);
        let initial = solver.snapshot(&scene);
        Ok(Self {
            scene,
            solver,
            ring: VecDeque::new(),
            ring_capacity,
            initial,
            last_step: None,
            last_advance_warning: None,
        })
    }

    /// [`LiveStepper::new`] with [`DEFAULT_SNAPSHOT_RING_CAPACITY`].
    pub fn with_default_ring(
        scene: RigidScene,
        settings: RigidSolverSettings,
    ) -> Result<Self, RigidError> {
        Self::new(scene, settings, DEFAULT_SNAPSHOT_RING_CAPACITY)
    }

    pub fn scene(&self) -> &RigidScene {
        &self.scene
    }

    pub fn solver(&self) -> &RigidSolver {
        &self.solver
    }

    pub fn step_index(&self) -> u64 {
        self.solver.steps_taken()
    }

    /// States currently available for step-back.
    pub fn step_back_available(&self) -> usize {
        self.ring.len()
    }

    fn push_ring(&mut self, snapshot: RigidSnapshot) {
        self.ring.push_back(snapshot);
        while self.ring.len() > self.ring_capacity {
            self.ring.pop_front();
        }
    }

    /// One fixed substep. The pre-substep state enters the ring,
    /// so `step_back(1)` afterwards returns exactly here. A fresh
    /// step after a step-back truncates the redo future (the ring
    /// only ever holds this timeline's past).
    pub fn step(&mut self) -> Result<LiveSummary, RigidError> {
        let before = self.solver.snapshot(&self.scene);
        let report = self.solver.step(&mut self.scene)?;
        self.push_ring(before);
        self.last_step = Some(report);
        self.last_advance_warning = None;
        Ok(self.summary())
    }

    /// Advances by a frame time in whole substeps (the solver's
    /// accumulator/lost-time semantics, unchanged), recording one
    /// ring state per substep.
    pub fn advance(&mut self, frame_dt_s: f64) -> Result<(AdvanceReport, LiveSummary), RigidError> {
        let Self {
            scene,
            solver,
            ring,
            ring_capacity,
            last_step,
            last_advance_warning,
            ..
        } = self;
        let (report, last) = solver.advance_observed(scene, frame_dt_s, &mut |solver, scene| {
            ring.push_back(solver.snapshot(scene));
            while ring.len() > *ring_capacity {
                ring.pop_front();
            }
        })?;
        if last.is_some() {
            *last_step = last;
        }
        *last_advance_warning = report.warning.clone();
        Ok((report, self.summary()))
    }

    /// Steps back `substeps` states in the ring, restoring the
    /// exact earlier state. `step_back(0)` is a no-op. Past the
    /// ring: refused by name, state untouched.
    pub fn step_back(&mut self, substeps: usize) -> Result<LiveSummary, RigidError> {
        if substeps == 0 {
            return Ok(self.summary());
        }
        if substeps > self.ring.len() {
            return Err(RigidError::StepBackPastRing {
                requested: substeps,
                available: self.ring.len(),
            });
        }
        let target_index = self.ring.len() - substeps;
        let target = self.ring[target_index].clone();
        self.solver.restore(&mut self.scene, &target)?;
        self.ring.truncate(target_index);
        self.last_step = None;
        self.last_advance_warning = None;
        Ok(self.summary())
    }

    /// Current full-state snapshot (same as
    /// `solver().snapshot(scene())`).
    pub fn snapshot(&self) -> RigidSnapshot {
        self.solver.snapshot(&self.scene)
    }

    /// Restores an external snapshot. The ring is cleared: its
    /// states belong to the previous timeline.
    pub fn restore(&mut self, snapshot: &RigidSnapshot) -> Result<LiveSummary, RigidError> {
        self.solver.restore(&mut self.scene, snapshot)?;
        self.ring.clear();
        self.last_step = None;
        self.last_advance_warning = None;
        Ok(self.summary())
    }

    /// Returns to the construction state (ring cleared).
    pub fn reset(&mut self) -> Result<LiveSummary, RigidError> {
        let initial = self.initial.clone();
        self.restore(&initial)
    }

    /// The labelled summary the UI displays.
    pub fn summary(&self) -> LiveSummary {
        let mut warnings = Vec::new();
        for joint in &self.scene.joints {
            if joint.broken {
                warnings.push(format!(
                    "joint '{}' is broken (break threshold exceeded); it no longer constrains",
                    joint.name
                ));
            }
        }
        if self.solver.settings.ccd_enabled || self.scene.ccd_enabled {
            warnings.push(
                "CCD enabled: body pairs and box/capsule/sphere-vs-terrain/mesh \
                 sweep their full rigid motion with remainder re-sweep; motion \
                 out of an existing collider contact is swept toward the \
                 obstacle ahead, a touching body pair is left to the manifold \
                 solve"
                    .to_string(),
            );
        }
        if self.scene.terrain.is_some() || !self.scene.static_meshes.is_empty() {
            warnings.push(
                "static collider contact: persistent-manifold contact points with \
                 coupled Coulomb friction and torque, warm-started by feature \
                 identity; vertex-in-face contacts are detected by a bounded \
                 scan, edge-edge crossings with no vertex inside are missed"
                    .to_string(),
            );
        }
        if let Some(report) = &self.last_step {
            if report.largest_coupled_group_points > GLOBAL_CONTACT_SOLVE_MAX_POINTS {
                warnings.push(format!(
                    "coupled contact cap exceeded: largest contact island {} points, \
                     past the {GLOBAL_CONTACT_SOLVE_MAX_POINTS}-point coupled cap; that \
                     island used the per-manifold Gauss-Seidel fallback",
                    report.largest_coupled_group_points
                ));
            }
            if report.ccd_truncated_substeps > 0 {
                warnings.push(
                    "CCD hit bound truncated the remainder re-sweep in the last substep; \
                     the rest integrated unswept"
                        .to_string(),
                );
            }
        }
        if let Some(warning) = &self.last_advance_warning {
            warnings.push(warning.clone());
        }
        let last = self.last_step;
        LiveSummary {
            label: "rigid-body live tier (R9): XPBD evolution state after fixed-dt \
                    substeps; no aero coefficients are computed by this solver"
                .to_string(),
            step_index: self.solver.steps_taken(),
            dt_s: self.scene.dt_s,
            simulated_time_s: self.solver.steps_taken() as f64 * self.scene.dt_s,
            bodies: self.scene.bodies.iter().map(body_summary).collect(),
            joints: self
                .scene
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
            contact_points: last.map(|r| r.contact_points).unwrap_or(0),
            candidate_pairs: last.map(|r| r.candidate_pairs).unwrap_or(0),
            max_penetration_m: last.map(|r| r.max_penetration_m).unwrap_or(0.0),
            sleeping_bodies: self
                .scene
                .bodies
                .iter()
                .filter(|body| body.state == BodyState::Sleeping)
                .count(),
            broken_joints: self.scene.joints.iter().filter(|j| j.broken).count(),
            ccd_hits: last.map(|r| r.ccd_hits).unwrap_or(0),
            static_collider_contacts: last.map(|r| r.static_collider_contacts).unwrap_or(0),
            step_back_available: self.ring.len(),
            warnings,
            headline_cl: 0.0,
            headline_cd: 0.0,
            headline_cm: 0.0,
            headline_note: "headline cl/cd/cm are 0.0 because this solver produces no \
                            aero coefficients, not because the bodies are force-free"
                .to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::RigidBody;
    use crate::joint::{JointKind, JointParams, RigidJoint};
    use crate::mesh::TriangleMesh;
    use crate::scene::IterationSettings;
    use crate::terrain::Heightfield;

    fn body(
        id: u64,
        name: &str,
        state: BodyState,
        mass: f64,
        pos: [f64; 3],
        vel: [f64; 3],
        shape: RigidShape,
    ) -> RigidBody {
        RigidBody::new(
            id,
            name,
            state,
            mass,
            DVec3::from_array(pos),
            DVec3::from_array(vel),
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
            [0.0; 3],
            [0.0; 3],
            RigidShape::Plane {
                normal: [0.0, 1.0, 0.0],
                offset_m: 0.0,
            },
        )
    }

    fn crate_body(id: u64, name: &str, pos: [f64; 3], vel: [f64; 3]) -> RigidBody {
        body(
            id,
            name,
            BodyState::Dynamic,
            2.0,
            pos,
            vel,
            RigidShape::Box {
                half_extents_m: [0.5; 3],
                margin_m: 0.0,
            },
        )
    }

    fn scene(bodies: Vec<RigidBody>, joints: Vec<RigidJoint>, dt_s: f64) -> RigidScene {
        RigidScene {
            bodies,
            joints,
            terrain: None,
            static_meshes: Vec::new(),
            ccd_enabled: false,
            gravity_m_s2: DVec3::new(0.0, -9.81, 0.0),
            dt_s,
            steps: 600,
            iteration_settings: IterationSettings::default(),
        }
    }

    fn stack_scene() -> RigidScene {
        scene(
            vec![
                ground(0),
                crate_body(1, "crate_a", [0.0, 0.5, 0.0], [0.0; 3]),
                crate_body(2, "crate_b", [0.05, 1.5, 0.0], [0.0; 3]),
                crate_body(3, "crate_c", [-0.04, 2.5, 0.03], [0.1, 0.0, 0.0]),
            ],
            Vec::new(),
            1.0 / 60.0,
        )
    }

    fn joint_scene() -> RigidScene {
        let bodies = vec![
            body(
                0,
                "pivot",
                BodyState::Static,
                0.0,
                [0.0, 3.0, 0.0],
                [0.0; 3],
                RigidShape::Sphere {
                    radius_m: 0.05,
                    shell: false,
                },
            ),
            crate_body(1, "bob", [1.0, 2.0, 0.0], [0.0; 3]),
            body(
                2,
                "anchor",
                BodyState::Static,
                0.0,
                [3.0, 3.0, 0.0],
                [0.0; 3],
                RigidShape::Sphere {
                    radius_m: 0.05,
                    shell: false,
                },
            ),
            body(
                3,
                "weight",
                BodyState::Dynamic,
                20.0,
                [3.0, 1.5, 0.0],
                [0.0; 3],
                RigidShape::Box {
                    half_extents_m: [0.25; 3],
                    margin_m: 0.0,
                },
            ),
        ];
        let hinge = RigidJoint::new(
            JointParams {
                name: "pendulum",
                kind: JointKind::Hinge,
                a: 0,
                b: 1,
                anchor_a_m: DVec3::ZERO,
                anchor_b_m: DVec3::new(-1.0, 1.0, 0.0),
                axis_a: Some(DVec3::Z),
                axis_b: None,
            },
            &bodies,
        )
        .unwrap();
        let mut spring = RigidJoint::new(
            JointParams {
                name: "plastic_spring",
                kind: JointKind::Distance,
                a: 2,
                b: 3,
                anchor_a_m: DVec3::ZERO,
                anchor_b_m: DVec3::ZERO,
                axis_a: None,
                axis_b: None,
            },
            &bodies,
        )
        .unwrap();
        spring.rest_length_m = 1.0;
        spring.compliance_m_per_n = 0.001;
        spring.plastic_yield_force_n = Some(100.0);
        scene(bodies, vec![hinge, spring], 1.0 / 60.0)
    }

    fn sleep_scene() -> RigidScene {
        scene(
            vec![
                ground(0),
                crate_body(1, "crate", [0.0, 0.5, 0.0], [0.0; 3]),
                body(
                    2,
                    "ball",
                    BodyState::Dynamic,
                    1.0,
                    [0.0, 8.0, 0.0],
                    [0.0; 3],
                    RigidShape::Sphere {
                        radius_m: 0.5,
                        shell: false,
                    },
                ),
            ],
            Vec::new(),
            1.0 / 60.0,
        )
    }

    fn collider_scene() -> RigidScene {
        let mut scene = scene(
            vec![
                crate_body(0, "slider", [-2.0, 0.5, 0.0], [2.0, 0.0, 0.0]),
                body(
                    1,
                    "roller",
                    BodyState::Dynamic,
                    1.0,
                    [4.0, 0.5, 0.0],
                    [0.5, 0.0, 0.0],
                    RigidShape::Sphere {
                        radius_m: 0.5,
                        shell: false,
                    },
                ),
            ],
            Vec::new(),
            1.0 / 60.0,
        );
        scene.terrain =
            Some(Heightfield::new([-5.0, -5.0], [1.0, 1.0], 11, 11, vec![0.0; 121]).unwrap());
        scene.static_meshes = vec![TriangleMesh::new(
            "deck",
            vec![
                [3.0, 0.0, -1.0],
                [5.0, 0.0, -1.0],
                [5.0, 0.0, 1.0],
                [3.0, 0.0, 1.0],
            ],
            vec![[0, 2, 1], [0, 3, 2]],
        )
        .unwrap()];
        scene
    }

    fn ccd_scene() -> RigidScene {
        let mut scene = scene(
            vec![
                body(
                    0,
                    "wall",
                    BodyState::Static,
                    0.0,
                    [0.0; 3],
                    [0.0; 3],
                    RigidShape::Box {
                        half_extents_m: [0.01, 1.0, 1.0],
                        margin_m: 0.0,
                    },
                ),
                body(
                    1,
                    "shot",
                    BodyState::Dynamic,
                    1.0,
                    [-3.0, 0.0, 0.0],
                    [100.0, 0.0, 0.0],
                    RigidShape::Sphere {
                        radius_m: 0.1,
                        shell: false,
                    },
                ),
            ],
            Vec::new(),
            1.0 / 60.0,
        );
        scene.gravity_m_s2 = DVec3::ZERO;
        scene.ccd_enabled = true;
        scene
    }

    fn body_bits(scene: &RigidScene) -> Vec<(u64, u64, u64)> {
        // (position, rotation, velocity) bit folds per body; the
        // full equality check is the snapshot hash, this names
        // the body when it differs.
        scene
            .bodies
            .iter()
            .map(|body| {
                let fold = |values: &[f64]| {
                    values
                        .iter()
                        .fold(0u64, |acc, v| acc.rotate_left(7) ^ v.to_bits())
                };
                (
                    fold(&body.position_m.to_array()),
                    fold(&[
                        body.rotation.x,
                        body.rotation.y,
                        body.rotation.z,
                        body.rotation.w,
                    ]),
                    fold(&body.velocity_m_s.to_array())
                        ^ fold(&body.angular_velocity_rad_s.to_array()),
                )
            })
            .collect()
    }

    /// Gate helper: uninterrupted run vs snapshot (JSON
    /// round-tripped) restored into a fresh scene + a solver with
    /// deliberately different settings, then continued. Final
    /// snapshot hashes and body bits must be identical.
    fn assert_snapshot_continuation_bit_identical(
        make_scene: fn() -> RigidScene,
        settings: RigidSolverSettings,
        pre_steps: usize,
        post_steps: usize,
    ) -> RigidSnapshot {
        let mut scene = make_scene();
        let mut solver = RigidSolver::new(settings);
        for _ in 0..pre_steps {
            solver.step(&mut scene).unwrap();
        }
        let snapshot = solver.snapshot(&scene);
        assert_eq!(snapshot.step_index, pre_steps as u64);
        let snapshot = RigidSnapshot::from_json(&snapshot.to_json()).unwrap();
        for _ in 0..post_steps {
            solver.step(&mut scene).unwrap();
        }
        let expected_hash = solver.snapshot(&scene).state_hash();
        let expected_bits = body_bits(&scene);

        for attempt in 0..2 {
            let mut restored_scene = make_scene();
            // Different settings on purpose: the snapshot's
            // settings must be installed, or friction/sleep/CCD
            // differences would change the continuation.
            let mut restored_solver = RigidSolver::new(RigidSolverSettings {
                static_friction: 0.01,
                dynamic_friction: 0.01,
                sleep_enabled: false,
                ccd_enabled: false,
                ..Default::default()
            });
            restored_solver
                .restore(&mut restored_scene, &snapshot)
                .unwrap_or_else(|e| panic!("attempt {attempt}: restore refused: {e}"));
            assert_eq!(restored_solver.settings, settings);
            assert_eq!(restored_solver.steps_taken(), pre_steps as u64);
            for _ in 0..post_steps {
                restored_solver.step(&mut restored_scene).unwrap();
            }
            assert_eq!(
                restored_solver.snapshot(&restored_scene).state_hash(),
                expected_hash,
                "attempt {attempt}: restored continuation diverged"
            );
            assert_eq!(body_bits(&restored_scene), expected_bits);
        }
        snapshot
    }

    #[test]
    fn snapshot_restore_stack_bit_identical() {
        let snapshot = assert_snapshot_continuation_bit_identical(
            stack_scene,
            RigidSolverSettings::default(),
            90,
            180,
        );
        // Warm start was live at snapshot time.
        assert!(!snapshot.manifolds.manifolds.is_empty());
        assert!(snapshot
            .manifolds
            .manifolds
            .iter()
            .flat_map(|m| &m.points)
            .any(|p| p.normal_impulse > 0.0));
    }

    #[test]
    fn snapshot_restore_joints_plasticity_bit_identical() {
        let snapshot = assert_snapshot_continuation_bit_identical(
            joint_scene,
            RigidSolverSettings::default(),
            120,
            240,
        );
        // Plastic rest state had shifted by snapshot time and the
        // hinge carried measured force.
        let spring = &snapshot.joints[1];
        assert!(
            spring.rest_length_m > 1.0,
            "plastic rest length {} did not shift past 1.0",
            spring.rest_length_m
        );
        assert!(snapshot.joints[0].last_force_n > 0.0);
    }

    #[test]
    fn snapshot_restore_sleep_wake_bit_identical() {
        let settings = RigidSolverSettings {
            sleep_enabled: true,
            sleep_delay_steps: 30,
            ..Default::default()
        };
        let snapshot = assert_snapshot_continuation_bit_identical(sleep_scene, settings, 50, 150);
        // The crate was asleep at snapshot time, counters live.
        assert_eq!(snapshot.bodies[1].state, BodyState::Sleeping);
        assert!(!snapshot.sleep.counters.is_empty());
    }

    #[test]
    fn snapshot_restore_colliders_bit_identical() {
        let snapshot = assert_snapshot_continuation_bit_identical(
            collider_scene,
            RigidSolverSettings::default(),
            30,
            120,
        );
        // Collider warm-start cache was live at snapshot time.
        assert!(
            !snapshot.collider_impulses.is_empty(),
            "collider impulse cache empty at snapshot"
        );
        // Cycle 9: entries carry persistent-manifold identity
        // (snapshot version 2), and the JSON round trip inside
        // the helper already proved it survives bit-identically.
        assert_eq!(snapshot.version, 2);
        assert!(snapshot
            .collider_impulses
            .iter()
            .all(|entry| entry.feature < 8
                && entry.missed_steps <= crate::colliders::MAX_COLLIDER_MANIFOLD_MISSED_STEPS));
    }

    #[test]
    fn snapshot_restore_ccd_bit_identical() {
        let settings = RigidSolverSettings {
            ccd_enabled: true,
            ..Default::default()
        };
        assert_snapshot_continuation_bit_identical(ccd_scene, settings, 1, 10);
    }

    #[test]
    fn snapshot_restore_accumulator_bit_identical() {
        let frames = [
            0.5 / 60.0,
            0.5 / 60.0,
            2.5 / 60.0,
            0.25 / 60.0,
            1.0 / 60.0,
            3.0 / 60.0,
        ];
        let mut scene = stack_scene();
        let mut solver = RigidSolver::default();
        let mut counts = Vec::new();
        for frame in &frames[..3] {
            counts.push(solver.advance(&mut scene, *frame).unwrap().substeps);
        }
        let snapshot = RigidSnapshot::from_json(&solver.snapshot(&scene).to_json()).unwrap();
        assert!(snapshot.accumulator_s > 0.0, "no remainder to carry");
        let mut expected_counts = Vec::new();
        for frame in &frames[3..] {
            expected_counts.push(solver.advance(&mut scene, *frame).unwrap().substeps);
        }
        let expected_hash = solver.snapshot(&scene).state_hash();
        let expected_accumulator = solver.accumulator_s().to_bits();

        let mut restored_scene = stack_scene();
        let mut restored = RigidSolver::default();
        restored.restore(&mut restored_scene, &snapshot).unwrap();
        let mut restored_counts = Vec::new();
        for frame in &frames[3..] {
            restored_counts.push(
                restored
                    .advance(&mut restored_scene, *frame)
                    .unwrap()
                    .substeps,
            );
        }
        assert_eq!(restored_counts, expected_counts);
        assert_eq!(
            restored.snapshot(&restored_scene).state_hash(),
            expected_hash
        );
        assert_eq!(restored.accumulator_s().to_bits(), expected_accumulator);
        assert_eq!(counts, vec![0, 1, 2]);
    }

    #[test]
    fn restore_refusals_are_named_and_atomic() {
        let mut scene = stack_scene();
        let mut solver = RigidSolver::default();
        for _ in 0..30 {
            solver.step(&mut scene).unwrap();
        }
        let snapshot = solver.snapshot(&scene);

        // Each refusal: target scene+solver hash/settings
        // unchanged afterwards.
        let check_refused =
            |target_scene: &mut RigidScene, tampered: &RigidSnapshot, needle: &str| {
                let mut target_solver = RigidSolver::default();
                let before = target_solver.snapshot(target_scene).state_hash();
                let err = target_solver
                    .restore(target_scene, tampered)
                    .expect_err("restore must refuse");
                assert!(
                    err.to_string().contains(needle),
                    "error '{err}' does not name '{needle}'"
                );
                assert_eq!(target_solver.snapshot(target_scene).state_hash(), before);
                assert_eq!(target_solver.settings, RigidSolverSettings::default());
                err
            };

        // Version: future and version 1 (cycle 9: anchor-only
        // collider entries cannot be given a persistent-manifold
        // identity without guessing, so v1 is refused by name).
        let mut tampered = snapshot.clone();
        tampered.version = RIGID_SNAPSHOT_VERSION + 1;
        let err = check_refused(&mut stack_scene(), &tampered, "version");
        assert!(matches!(err, RigidError::SnapshotVersion { .. }));
        let mut tampered = snapshot.clone();
        tampered.version = 1;
        let err = check_refused(&mut stack_scene(), &tampered, "version 1");
        assert!(matches!(
            err,
            RigidError::SnapshotVersion {
                found: 1,
                supported: 2
            }
        ));

        // Scene mismatches: renamed body, mass, gravity, dt.
        let mut renamed = stack_scene();
        renamed.bodies[1].name = "crate_z".to_string();
        let err = check_refused(&mut renamed, &snapshot, "different scene");
        assert!(matches!(err, RigidError::SnapshotSceneMismatch { .. }));
        let mut heavier = stack_scene();
        heavier.bodies[1].mass_kg = 3.0;
        check_refused(&mut heavier, &snapshot, "different scene");
        let mut gravity = stack_scene();
        gravity.gravity_m_s2 = DVec3::new(0.0, -3.71, 0.0);
        check_refused(&mut gravity, &snapshot, "different scene");
        let mut dt = stack_scene();
        dt.dt_s = 1.0 / 120.0;
        check_refused(&mut dt, &snapshot, "different scene");

        // Corrupt payloads.
        let mut tampered = snapshot.clone();
        tampered.bodies.pop();
        check_refused(&mut stack_scene(), &tampered, "bodies holds");
        let mut tampered = snapshot.clone();
        tampered.bodies[1].name = "nope".to_string();
        check_refused(&mut stack_scene(), &tampered, "bodies[1].name");
        let mut tampered = snapshot.clone();
        tampered.bodies[1].rotation_xyzw = [0.0, 0.0, 0.0, 2.0];
        check_refused(&mut stack_scene(), &tampered, "rotation_xyzw");
        let mut tampered = snapshot.clone();
        tampered.bodies[1].position_m[1] = f64::NAN;
        check_refused(&mut stack_scene(), &tampered, "position_m[1]");
        let mut tampered = snapshot.clone();
        tampered.accumulator_s = -0.1;
        check_refused(&mut stack_scene(), &tampered, "accumulator_s");
        let mut tampered = snapshot.clone();
        tampered.settings.broadphase = "magic".to_string();
        check_refused(&mut stack_scene(), &tampered, "settings.broadphase");
        let mut tampered = snapshot.clone();
        assert!(!tampered.manifolds.manifolds.is_empty());
        tampered.manifolds.manifolds[0].b = 99;
        check_refused(&mut stack_scene(), &tampered, "manifolds.manifolds[0]");
        let mut tampered = snapshot.clone();
        tampered.manifolds.manifolds[0].points[0].normal_impulse = -1.0;
        check_refused(&mut stack_scene(), &tampered, "normal_impulse");
        let mut tampered = snapshot.clone();
        tampered.sleep.counters = vec![1, 2];
        tampered.sleep.scene_key = vec![(0, "ground".to_string())];
        check_refused(&mut stack_scene(), &tampered, "sleep.scene_key");
        let mut tampered = snapshot.clone();
        tampered.scene_fingerprint = "not-a-hash".to_string();
        check_refused(&mut stack_scene(), &tampered, "scene_fingerprint");

        // JSON-level corruption: truncated, unknown field,
        // non-finite float literal.
        let json = snapshot.to_json();
        assert!(RigidSnapshot::from_json(&json[..json.len() / 2]).is_err());
        let unknown = json.replacen('{', "{\"surprise\":1,", 1);
        let err = RigidSnapshot::from_json(&unknown).expect_err("unknown field");
        assert!(err.to_string().contains("surprise"), "{err}");
        let non_finite = json.replacen(
            &format!("\"accumulator_s\":{}", snapshot.accumulator_s),
            "\"accumulator_s\":1e999",
            1,
        );
        assert_ne!(non_finite, json);
        assert!(RigidSnapshot::from_json(&non_finite).is_err());
    }

    /// Adversarial cycle 9: hand-edited snapshot state the solver
    /// itself never produces must refuse by name, atomically.
    /// Measured pre-fix on a complex scene: position/velocity
    /// 1e308 accepted, a static plane with angular velocity
    /// 100 rad/s launched contact bodies at 56 km/s, state flips
    /// (static->dynamic, dynamic->static/kinematic,
    /// sleeping-with-velocity) accepted, step_index u64::MAX
    /// panicked the next step on counter overflow, manifold
    /// prev_dt 1e-308 (a 1e306x warm-start multiplier) and
    /// 4096-point manifolds and 100_000 duplicate collider
    /// entries accepted, and accumulator 1e308 with
    /// max_substeps u32::MAX hung advance() past 20 s.
    #[test]
    fn tampered_snapshot_state_refuses_by_name() {
        let mut scene = stack_scene();
        let mut solver = RigidSolver::new(RigidSolverSettings {
            sleep_enabled: true,
            ..Default::default()
        });
        for _ in 0..120 {
            solver.step(&mut scene).unwrap();
        }
        let snapshot = solver.snapshot(&scene);
        let refused = |tampered: &RigidSnapshot, needle: &str| {
            let mut target = stack_scene();
            let mut target_solver = RigidSolver::default();
            let before = target_solver.snapshot(&target).state_hash();
            let err = target_solver
                .restore(&mut target, tampered)
                .expect_err("tampered snapshot must refuse");
            assert!(
                err.to_string().contains(needle),
                "error '{err}' does not name '{needle}'"
            );
            assert_eq!(target_solver.snapshot(&target).state_hash(), before);
        };
        let mut t = snapshot.clone();
        t.bodies[1].position_m = [1e308, 0.5, 0.0];
        refused(&t, "position_m");
        let mut t = snapshot.clone();
        t.bodies[1].velocity_m_s = [1e308, 0.0, 0.0];
        refused(&t, "velocity_m_s");
        let mut t = snapshot.clone();
        t.bodies[1].angular_velocity_rad_s = [0.0, 0.0, 1e308];
        refused(&t, "angular_velocity_rad_s");
        // Static conveyor + state flips + sleeping with velocity.
        let mut t = snapshot.clone();
        t.bodies[0].angular_velocity_rad_s = [0.0, 0.0, 100.0];
        refused(&t, "static and sleeping bodies carry neither");
        let mut t = snapshot.clone();
        t.bodies[0].state = BodyState::Dynamic;
        refused(&t, "only ever moves a body between dynamic and sleeping");
        let mut t = snapshot.clone();
        t.bodies[1].state = BodyState::Static;
        refused(&t, "only ever moves a body between dynamic and sleeping");
        let mut t = snapshot.clone();
        t.bodies[1].state = BodyState::Kinematic;
        t.bodies[1].velocity_m_s = [5.0, 0.0, 0.0];
        refused(&t, "only ever moves a body between dynamic and sleeping");
        let mut t = snapshot.clone();
        t.bodies[1].state = BodyState::Sleeping;
        t.bodies[1].velocity_m_s = [10.0, 0.0, 0.0];
        refused(&t, "static and sleeping bodies carry neither");
        // Counter overflow + advance hang combination.
        let mut t = snapshot.clone();
        t.step_index = u64::MAX;
        refused(&t, "step_index is u64::MAX");
        let mut t = snapshot.clone();
        t.accumulator_s = 1e308;
        t.settings.max_substeps = u32::MAX;
        refused(&t, "max_substeps");
        let mut t = snapshot.clone();
        t.settings.static_friction = 1e308;
        refused(&t, "static_friction");
        let mut t = snapshot.clone();
        t.settings.linear_damping_per_s = 1e308;
        refused(&t, "linear_damping_per_s");
        // Cache shape/magnitude fabrication.
        assert!(!snapshot.manifolds.manifolds.is_empty());
        let mut t = snapshot.clone();
        t.manifolds.prev_dt_s = Some(1e-308);
        refused(&t, "prev_dt_s");
        let mut t = snapshot.clone();
        let point = t.manifolds.manifolds[0].points[0].clone();
        t.manifolds.manifolds[0].points = vec![point; MAX_SNAPSHOT_MANIFOLD_POINTS + 1];
        refused(&t, "manifold cap");
        let mut t = snapshot.clone();
        t.manifolds.manifolds[0].points[0].normal_impulse = 1e308;
        refused(&t, "magnitude budget");
        let mut t = snapshot.clone();
        let entry = SnapshotColliderImpulse {
            body_id: 1,
            mesh_index: None,
            feature: 0,
            missed_steps: 0,
            local_anchor_m: [0.0, -0.5, 0.0],
            normal: [0.0, 1.0, 0.0],
            lambda_n: 1.0,
            friction_world: [0.0; 3],
        };
        t.collider_impulses = vec![entry.clone(); 100_000];
        refused(&t, "collider_impulses holds");
        // Duplicate persistent-manifold identity (v2) refuses even
        // with a different anchor, on a scene with collider
        // sources; and a genuine identity-space cache past the
        // old v1 12-per-body budget (16 distinct identities for
        // one body across terrain+mesh, retained entries
        // included) restores.
        let mut collider = collider_scene();
        let mut collider_solver = RigidSolver::default();
        for _ in 0..30 {
            collider_solver.step(&mut collider).unwrap();
        }
        let collider_snapshot = collider_solver.snapshot(&collider);
        let mut t = collider_snapshot.clone();
        let mut dup = entry.clone();
        dup.body_id = 0;
        let mut dup2 = dup.clone();
        dup2.local_anchor_m = [0.25, -0.5, 0.0];
        t.collider_impulses = vec![dup, dup2];
        let mut target = collider_scene();
        let err = RigidSolver::default()
            .restore(&mut target, &t)
            .expect_err("duplicate identity must refuse");
        assert!(
            err.to_string().contains("same persistent-manifold identity"),
            "{err}"
        );
        // Adversarial cycle 10: cone/per-mass cache poisoning and
        // static-pose moves. Measured pre-fix on a resting stack
        // + terrain slider: tangent impulse 1e6 at zero normal
        // impulse launched crates at 58 km/s, collider friction
        // 1e6 at zero lambda_n launched the slider at ~11 km/s,
        // collider lambda_n 1e18 on 3 kg left a residual of
        // billions of metres, and lifting the static ground 5 m
        // in the snapshot moved it on restore.
        let mut t = snapshot.clone();
        t.bodies[0].position_m = [0.0, 5.0, 0.0];
        refused(&t, "static bodies never move");
        let mut t = snapshot.clone();
        t.manifolds.manifolds[0].points[0].normal_impulse = 0.0;
        t.manifolds.manifolds[0].points[0].tangent_impulse = [1e6, 0.0, 0.0];
        refused(&t, "outside its Coulomb cone");
        let mut t = snapshot.clone();
        let n = t.manifolds.manifolds[0].points[0].normal;
        t.manifolds.manifolds[0].points[0].tangent_impulse =
            [n[0] * 1e6, n[1] * 1e6, n[2] * 1e6];
        refused(&t, "Coulomb cone");
        let mut t = snapshot.clone();
        t.manifolds.manifolds[0].points[0].normal_impulse = 1e18;
        refused(&t, "momentum budget");
        let collider_refused = |tampered: &RigidSnapshot, needle: &str| {
            let mut target = collider_scene();
            let err = RigidSolver::default()
                .restore(&mut target, tampered)
                .expect_err("tampered collider cache must refuse");
            assert!(
                err.to_string().contains(needle),
                "error '{err}' does not name '{needle}'"
            );
        };
        let mut t = collider_snapshot.clone();
        t.collider_impulses = vec![SnapshotColliderImpulse {
            lambda_n: 0.0,
            friction_world: [1e6, 0.0, 0.0],
            ..entry.clone()
        }];
        // entry body_id 1 is the roller (sphere, feature 0) on
        // terrain in collider_scene.
        collider_refused(&t, "outside its Coulomb cone");
        let mut t = collider_snapshot.clone();
        t.collider_impulses = vec![SnapshotColliderImpulse {
            lambda_n: 1e18,
            ..entry.clone()
        }];
        collider_refused(&t, "momentum budget");
        let mut t = collider_snapshot.clone();
        t.collider_impulses = vec![SnapshotColliderImpulse {
            feature: 7,
            ..entry.clone()
        }];
        collider_refused(&t, "outside 0..1");
        let mut t = collider_snapshot.clone();
        t.collider_impulses = (0..16)
            .map(|i| SnapshotColliderImpulse {
                body_id: 0,
                mesh_index: if i < 8 { None } else { Some(0) },
                feature: (i % 8) as u32,
                missed_steps: (i % 9) as u32,
                local_anchor_m: [i as f64 * 0.01, -0.5, 0.0],
                normal: [0.0, 1.0, 0.0],
                lambda_n: 0.5,
                friction_world: [0.0; 3],
            })
            .collect();
        let mut target = collider_scene();
        RigidSolver::default()
            .restore(&mut target, &t)
            .expect("identity-space cache past 12/body must restore");
        // Cycle 10: face-vertex features 8..14 are inside the
        // identity space and restore; feature 14 is outside it
        // and refuses by name. Pre-cycle-10 v2 snapshots (features
        // 0..8 only) are the subset case above.
        let mut t = collider_snapshot.clone();
        t.collider_impulses = vec![SnapshotColliderImpulse {
            body_id: 0,
            mesh_index: None,
            feature: 13,
            missed_steps: 0,
            local_anchor_m: [0.0, -0.5, 0.0],
            normal: [0.0, 1.0, 0.0],
            lambda_n: 0.5,
            friction_world: [0.0; 3],
        }];
        let mut target = collider_scene();
        RigidSolver::default()
            .restore(&mut target, &t)
            .expect("face-vertex feature must restore");
        t.collider_impulses[0].feature = 14;
        let mut target = collider_scene();
        let err = RigidSolver::default()
            .restore(&mut target, &t)
            .expect_err("feature past identity space must refuse");
        assert!(err.to_string().contains("outside 0..14"), "{err}");
        // Ring capacity bound.
        assert!(LiveStepper::new(
            stack_scene(),
            RigidSolverSettings::default(),
            MAX_SNAPSHOT_RING_CAPACITY + 1
        )
        .is_err());
        assert!(LiveStepper::new(
            stack_scene(),
            RigidSolverSettings::default(),
            MAX_SNAPSHOT_RING_CAPACITY
        )
        .is_ok());
        // The genuine snapshot still restores and steps.
        let mut target = stack_scene();
        let mut target_solver = RigidSolver::default();
        target_solver.restore(&mut target, &snapshot).unwrap();
        target_solver.step(&mut target).unwrap();
    }

    #[test]
    fn fingerprint_ignores_pose_and_steps_but_not_definition() {
        let mut a = stack_scene();
        let base = rigid_scene_fingerprint(&a);
        a.bodies[1].position_m = DVec3::new(9.0, 9.0, 9.0);
        a.bodies[1].state = BodyState::Sleeping;
        a.steps = 5;
        assert_eq!(rigid_scene_fingerprint(&a), base);
        a.ccd_enabled = true;
        assert_ne!(rigid_scene_fingerprint(&a), base);
    }

    #[test]
    fn live_stepper_matches_bare_solver() {
        let mut live =
            LiveStepper::with_default_ring(stack_scene(), RigidSolverSettings::default()).unwrap();
        let mut scene = stack_scene();
        let mut solver = RigidSolver::default();
        for _ in 0..60 {
            live.step().unwrap();
            solver.step(&mut scene).unwrap();
        }
        let (report, summary) = live.advance(2.5 / 60.0).unwrap();
        let bare = solver.advance(&mut scene, 2.5 / 60.0).unwrap();
        assert_eq!(report, bare);
        assert_eq!(summary.step_index, 62);
        assert_eq!(
            live.snapshot().state_hash(),
            solver.snapshot(&scene).state_hash()
        );
    }

    #[test]
    fn live_step_back_restores_exact_prior_state() {
        let mut live = LiveStepper::new(stack_scene(), RigidSolverSettings::default(), 10).unwrap();
        let mut hashes = vec![live.snapshot().state_hash()];
        for _ in 0..8 {
            live.step().unwrap();
            hashes.push(live.snapshot().state_hash());
        }
        let summary = live.step_back(3).unwrap();
        assert_eq!(summary.step_index, 5);
        assert_eq!(live.snapshot().state_hash(), hashes[5]);
        // Forward again reproduces the original timeline exactly.
        for _ in 0..3 {
            live.step().unwrap();
        }
        assert_eq!(live.snapshot().state_hash(), hashes[8]);
        // Step back, then a different action truncates the redo
        // future: ring holds only this timeline's past.
        live.step_back(2).unwrap();
        assert_eq!(live.step_back_available(), 6);
        live.step().unwrap();
        assert_eq!(live.step_back_available(), 7);
        assert_eq!(live.snapshot().state_hash(), hashes[7]);
        // Past the ring: refused by name, state untouched.
        let before = live.snapshot().state_hash();
        let err = live.step_back(99).expect_err("past ring");
        assert!(matches!(
            err,
            RigidError::StepBackPastRing {
                requested: 99,
                available: 7
            }
        ));
        assert_eq!(live.snapshot().state_hash(), before);
        // Ring capacity bound: oldest dropped.
        let mut small = LiveStepper::new(stack_scene(), RigidSolverSettings::default(), 3).unwrap();
        for _ in 0..10 {
            small.step().unwrap();
        }
        assert_eq!(small.step_back_available(), 3);
        small.step_back(3).unwrap();
        assert_eq!(small.step_index(), 7);
        // Reset returns to construction state.
        let summary = small.reset().unwrap();
        assert_eq!(summary.step_index, 0);
        assert_eq!(small.step_back_available(), 0);
        // Zero capacity refused by name.
        assert!(matches!(
            LiveStepper::new(stack_scene(), RigidSolverSettings::default(), 0),
            Err(RigidError::BadSolverSettings {
                field: "snapshot_ring_capacity",
                ..
            })
        ));
    }

    #[test]
    fn live_summary_counts_warnings_and_zero_headline() {
        // Broken joint + CCD + terrain labels.
        let bodies = vec![
            body(
                0,
                "anchor",
                BodyState::Static,
                0.0,
                [0.0, 3.0, 0.0],
                [0.0; 3],
                RigidShape::Sphere {
                    radius_m: 0.05,
                    shell: false,
                },
            ),
            crate_body(1, "weight", [0.0, 2.0, 0.0], [0.0; 3]),
        ];
        let mut joint = RigidJoint::new(
            JointParams {
                name: "weak_link",
                kind: JointKind::Distance,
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
        joint.break_force_n = Some(1.0);
        let mut scene = scene(bodies, vec![joint], 1.0 / 60.0);
        scene.ccd_enabled = true;
        let mut live =
            LiveStepper::with_default_ring(scene, RigidSolverSettings::default()).unwrap();
        let mut summary = live.summary();
        assert_eq!(summary.contact_points, 0);
        assert_eq!(summary.broken_joints, 0);
        assert!(summary.warnings.iter().any(|w| w.contains("CCD enabled")));
        for _ in 0..10 {
            summary = live.step().unwrap();
        }
        assert_eq!(summary.broken_joints, 1);
        assert!(summary.joints[0].broken);
        assert!(
            summary
                .warnings
                .iter()
                .any(|w| w.contains("weak_link") && w.contains("broken")),
            "warnings: {:?}",
            summary.warnings
        );
        assert_eq!(summary.headline_cl, 0.0);
        assert_eq!(summary.headline_cd, 0.0);
        assert_eq!(summary.headline_cm, 0.0);
        assert!(summary.headline_note.contains("no aero coefficients"));
        assert_eq!(summary.bodies.len(), 2);
        assert_eq!(summary.step_index, 10);

        // Contact counts match the bare solver's StepReport.
        let mut live =
            LiveStepper::with_default_ring(stack_scene(), RigidSolverSettings::default()).unwrap();
        let mut scene = stack_scene();
        let mut solver = RigidSolver::default();
        let mut report = solver.step(&mut scene).unwrap();
        let mut summary = live.step().unwrap();
        for _ in 0..30 {
            report = solver.step(&mut scene).unwrap();
            summary = live.step().unwrap();
        }
        assert_eq!(summary.contact_points, report.contact_points);
        assert_eq!(summary.candidate_pairs, report.candidate_pairs);
        assert!(summary.contact_points > 0);
        // Lost time warning surfaces in the summary.
        let (advance, summary) = live.advance(1.0).unwrap();
        assert!(advance.lost_dt_s > 0.0);
        assert!(
            summary.warnings.iter().any(|w| w.contains("lost")),
            "warnings: {:?}",
            summary.warnings
        );
    }
}
