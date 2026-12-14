//! The rigid scene: the bodies and the step the solver will run.
//!
//! Build and validate a scene from the scene-file spec
//! (`blackbird_core::scene::RigidParams`); bodies are built with R1
//! inertia/centre-of-mass from their shapes. The R3 minimal XPBD loop
//! (`evolution`) steps it; its order is written down in `DESIGN.md`.
//! What this module owns is the iteration-settings
//! contract from the take-plan §3.1, because the scene carries the counts
//! the solver will merge.

use glam::DVec3;
use serde::{Deserialize, Serialize};

use blackbird_core::scene::{
    RigidBodySpec, RigidParams, RigidShapeSpec, MAX_RIGID_BODIES, MAX_RIGID_DT_S, MAX_RIGID_JOINTS,
    MAX_RIGID_GRAVITY_M_S2, MAX_RIGID_STEPS, MAX_RIGID_WORK_STEPS, MIN_RIGID_DT_S,
};

use crate::body::{BodyState, RigidBody};
use crate::error::RigidError;
use crate::geometry::RigidShape;
use crate::joint::RigidJoint;
use crate::mesh::{TriangleMesh, MAX_STATIC_MESHES};
use crate::terrain::Heightfield;

/// Default substep [s]: 60 Hz, the same fixed step the live tier steps at.
pub const DEFAULT_DT_S: f64 = 1.0 / 60.0;

/// Default gravity [m/s²]: Earth gravity along -Y.
pub const DEFAULT_GRAVITY_M_S2: [f64; 3] = [0.0, -9.81, 0.0];

/// Default constraint-solver iteration counts (take-plan §3.1).
///
/// These are the counts a scene uses when it does not state its own; the
/// solver's per-step `resolve` replaces any `-1` with the matching default
/// before the merge. The R5 accumulated-impulse solve needs more
/// velocity passes than the R3 position-first solve did: support
/// impulse must propagate through a stack of interfaces within the
/// substep, and at 1 velocity + 1 projection pass a five-box stack
/// sinks and topples (measured, Linux); 4 + 2 holds it for the
/// 600-step R5 gate. These are not Dell-validated numbers.
/// Largest iteration count a caller may state (adversarial cycle
/// 6): past this the per-substep solve is a hang, not a simulation.
pub const MAX_ITERATION_COUNT: i32 = 10_000;
pub const DEFAULT_POSITION_ITERATIONS: i32 = 4;
pub const DEFAULT_VELOCITY_ITERATIONS: i32 = 4;
pub const DEFAULT_PROJECTION_ITERATIONS: i32 = 2;

/// Iteration counts for the constraint phases (take-plan §3.1).
///
/// A count of `-1` means "use the config setting" — resolved by
/// [`IterationSettings::resolve`] against the defaults above. Counts are
/// signed because the merge rule needs a sentinel; a count below `-1` is
/// refused by [`IterationSettings::validate`]. The merge rule is
/// component-wise max, so a scene that asks for more iterations than the
/// config gets more, never fewer.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct IterationSettings {
    pub position_iterations: i32,
    pub velocity_iterations: i32,
    pub projection_iterations: i32,
}

impl Default for IterationSettings {
    fn default() -> Self {
        Self {
            position_iterations: DEFAULT_POSITION_ITERATIONS,
            velocity_iterations: DEFAULT_VELOCITY_ITERATIONS,
            projection_iterations: DEFAULT_PROJECTION_ITERATIONS,
        }
    }
}

impl IterationSettings {
    /// Merges two settings component-wise by max (take-plan §3.1). A `-1`
    /// on either side means "use the config setting" and is resolved before
    /// the merge, so `resolve` both sides first — `merge` itself treats `-1`
    /// as a value, which would lose to any non-negative count.
    pub fn merge(self, other: Self) -> Self {
        Self {
            position_iterations: self.position_iterations.max(other.position_iterations),
            velocity_iterations: self.velocity_iterations.max(other.velocity_iterations),
            projection_iterations: self.projection_iterations.max(other.projection_iterations),
        }
    }

    /// Replaces every `-1` with the matching default count. A count below
    /// `-1` is refused: there is no iteration count below "use the default".
    /// A count past [`MAX_ITERATION_COUNT`] is refused too
    /// (adversarial cycle 6): `i32::MAX` iterations per substep is a
    /// hang with no cancellation, and measured solver behaviour
    /// stops changing orders of magnitude earlier (cycle 5 probed
    /// 200).
    pub fn resolve(self) -> Result<Self, RigidError> {
        let resolve_one = |field: &'static str, v: i32, default: i32| -> Result<i32, RigidError> {
            if v == -1 {
                Ok(default)
            } else if !(-1..=MAX_ITERATION_COUNT).contains(&v) {
                Err(RigidError::BadIterationCount { field, count: v })
            } else {
                Ok(v)
            }
        };
        Ok(Self {
            position_iterations: resolve_one(
                "position_iterations",
                self.position_iterations,
                DEFAULT_POSITION_ITERATIONS,
            )?,
            velocity_iterations: resolve_one(
                "velocity_iterations",
                self.velocity_iterations,
                DEFAULT_VELOCITY_ITERATIONS,
            )?,
            projection_iterations: resolve_one(
                "projection_iterations",
                self.projection_iterations,
                DEFAULT_PROJECTION_ITERATIONS,
            )?,
        })
    }

    /// Refuses a count below `-1` or past [`MAX_ITERATION_COUNT`].
    /// Counts of `-1` are valid until resolved.
    pub fn validate(&self) -> Result<(), RigidError> {
        for (field, v) in [
            ("position_iterations", self.position_iterations),
            ("velocity_iterations", self.velocity_iterations),
            ("projection_iterations", self.projection_iterations),
        ] {
            if !(-1..=MAX_ITERATION_COUNT).contains(&v) {
                return Err(RigidError::BadIterationCount { field, count: v });
            }
        }
        Ok(())
    }
}

/// A validated rigid scene, ready for the R3 solver (`evolution`).
///
/// Bodies are stored in id order (scene order, starting at 0) and the
/// solver iterates them in that order, which is what keeps a run
/// deterministic. Gravity is a world-space vector; `dt_s` is the fixed
/// substep the evolution advances by; `steps` is how many substeps a scene
/// run takes.
#[derive(Debug, Clone)]
pub struct RigidScene {
    pub bodies: Vec<RigidBody>,
    /// Joints between bodies (step R6), in declaration order; the
    /// solver projects them in that order each position iteration.
    pub joints: Vec<RigidJoint>,
    /// Static heightfield terrain collider (step R8); `None` is
    /// the pre-R8 scene. Contact is the `colliders` contact-point solve.
    pub terrain: Option<Heightfield>,
    /// Static triangle-mesh colliders (step R8), in scene order.
    pub static_meshes: Vec<TriangleMesh>,
    /// Swept CCD (step R8), opt-in: default off keeps every
    /// pre-R8 scene bit-identical. The solver setting of the same
    /// name also enables it (either source turns it on).
    pub ccd_enabled: bool,
    pub gravity_m_s2: DVec3,
    pub dt_s: f64,
    pub steps: u32,
    pub iteration_settings: IterationSettings,
}

impl RigidScene {
    /// Builds a scene from the scene-file spec, refusing every bad input
    /// with the field that failed. A scene with no bodies, a duplicate
    /// body name, a non-positive or non-finite time step, zero steps, or
    /// a non-finite gravity component is refused here as well as in
    /// preflight, so a direct caller gets the same diagnostic `run_scene`
    /// would give.
    pub fn from_params(params: &RigidParams) -> Result<Self, RigidError> {
        if params.bodies.is_empty() || params.bodies.len() > MAX_RIGID_BODIES {
            return Err(RigidError::NoBodies);
        }
        if !params.dt_s.is_finite()
            || params.dt_s < MIN_RIGID_DT_S
            || params.dt_s > MAX_RIGID_DT_S
        {
            return Err(RigidError::BadTimeStep { dt_s: params.dt_s });
        }
        if params.steps == 0 || params.steps > MAX_RIGID_STEPS {
            return Err(RigidError::BadSteps {
                steps: params.steps,
            });
        }
        // Work budget, mirrored from preflight (adversarial cycle
        // 6): per-field caps alone admit billions of solves.
        let work_steps = (params.bodies.len() as u64 + params.joints.len() as u64)
            .saturating_mul(params.steps as u64);
        if work_steps > MAX_RIGID_WORK_STEPS {
            return Err(RigidError::WorkBudget {
                work_steps,
                max: MAX_RIGID_WORK_STEPS,
            });
        }
        let gravity_m_s2 = DVec3::from_array(params.gravity_m_s2);
        if !gravity_m_s2.is_finite() || gravity_m_s2.abs().max_element() > MAX_RIGID_GRAVITY_M_S2 {
            return Err(RigidError::BadGravity);
        }
        let mut seen: Vec<&str> = Vec::new();
        let mut bodies = Vec::with_capacity(params.bodies.len());
        for (id, spec) in params.bodies.iter().enumerate() {
            if seen.contains(&spec.name.as_str()) {
                return Err(RigidError::DuplicateBodyName {
                    name: spec.name.clone(),
                });
            }
            seen.push(spec.name.as_str());
            bodies.push(rigid_body_from_spec(id as u64, spec)?);
        }
        if params.joints.len() > MAX_RIGID_JOINTS {
            return Err(RigidError::TooManyJoints {
                count: params.joints.len(),
                max: MAX_RIGID_JOINTS,
            });
        }
        let mut joints = Vec::with_capacity(params.joints.len());
        let mut seen_joints: Vec<&str> = Vec::new();
        for spec in &params.joints {
            if seen_joints.contains(&spec.name.as_str()) {
                return Err(RigidError::DuplicateJointName {
                    name: spec.name.clone(),
                });
            }
            seen_joints.push(spec.name.as_str());
            joints.push(RigidJoint::from_spec(spec, &bodies)?);
        }
        let terrain = match &params.terrain {
            Some(spec) => Some(Heightfield::new(
                spec.origin_xz_m,
                spec.spacing_xz_m,
                spec.rows,
                spec.cols,
                spec.heights_m.clone(),
            )?),
            None => None,
        };
        if params.static_meshes.len() > MAX_STATIC_MESHES {
            return Err(RigidError::TooManyMeshes {
                count: params.static_meshes.len(),
                max: MAX_STATIC_MESHES,
            });
        }
        let mut static_meshes = Vec::with_capacity(params.static_meshes.len());
        let mut seen_meshes: Vec<&str> = Vec::new();
        for spec in &params.static_meshes {
            if seen_meshes.contains(&spec.name.as_str()) || seen.contains(&spec.name.as_str()) {
                return Err(RigidError::BadMesh {
                    name: spec.name.clone(),
                    detail: "mesh name is declared more than once (body and mesh names                              share one namespace in reports)"
                        .into(),
                });
            }
            seen_meshes.push(spec.name.as_str());
            static_meshes.push(TriangleMesh::new(
                &spec.name,
                spec.vertices_m.clone(),
                spec.triangles.clone(),
            )?);
        }
        Ok(Self {
            bodies,
            joints,
            terrain,
            static_meshes,
            ccd_enabled: params.ccd_enabled,
            gravity_m_s2,
            dt_s: params.dt_s,
            steps: params.steps,
            iteration_settings: IterationSettings::default(),
        })
    }

    /// Re-validates a built scene. Used by callers that construct a scene
    /// by hand rather than from a spec.
    pub fn validate(&self) -> Result<(), RigidError> {
        if self.bodies.is_empty() || self.bodies.len() > MAX_RIGID_BODIES {
            return Err(RigidError::NoBodies);
        }
        if !self.dt_s.is_finite() || self.dt_s < MIN_RIGID_DT_S || self.dt_s > MAX_RIGID_DT_S {
            return Err(RigidError::BadTimeStep { dt_s: self.dt_s });
        }
        if self.steps == 0 || self.steps > MAX_RIGID_STEPS {
            return Err(RigidError::BadSteps { steps: self.steps });
        }
        let work_steps = (self.bodies.len() as u64 + self.joints.len() as u64)
            .saturating_mul(self.steps as u64);
        if work_steps > MAX_RIGID_WORK_STEPS {
            return Err(RigidError::WorkBudget {
                work_steps,
                max: MAX_RIGID_WORK_STEPS,
            });
        }
        if !self.gravity_m_s2.is_finite()
            || self.gravity_m_s2.abs().max_element() > MAX_RIGID_GRAVITY_M_S2
        {
            return Err(RigidError::BadGravity);
        }
        self.iteration_settings.validate()?;
        let mut seen: Vec<&str> = Vec::new();
        for body in &self.bodies {
            if seen.contains(&body.name.as_str()) {
                return Err(RigidError::DuplicateBodyName {
                    name: body.name.clone(),
                });
            }
            seen.push(body.name.as_str());
        }
        if self.joints.len() > MAX_RIGID_JOINTS {
            return Err(RigidError::TooManyJoints {
                count: self.joints.len(),
                max: MAX_RIGID_JOINTS,
            });
        }
        if self.static_meshes.len() > MAX_STATIC_MESHES {
            return Err(RigidError::TooManyMeshes {
                count: self.static_meshes.len(),
                max: MAX_STATIC_MESHES,
            });
        }
        let mut seen_joints: Vec<&str> = Vec::new();
        for joint in &self.joints {
            if seen_joints.contains(&joint.name.as_str()) {
                return Err(RigidError::DuplicateJointName {
                    name: joint.name.clone(),
                });
            }
            seen_joints.push(joint.name.as_str());
            joint.validate(&self.bodies)?;
        }
        Ok(())
    }

    /// Number of bodies in the scene.
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Looks a body up by name, for callers that address bodies the way a
    /// scene file does.
    pub fn body_named(&self, name: &str) -> Option<&RigidBody> {
        self.bodies.iter().find(|b| b.name == name)
    }

    /// Looks a joint up by name (break state is reported by name).
    pub fn joint_named(&self, name: &str) -> Option<&RigidJoint> {
        self.joints.iter().find(|j| j.name == name)
    }
}

fn rigid_body_from_spec(id: u64, spec: &RigidBodySpec) -> Result<RigidBody, RigidError> {
    let state = if spec.is_static {
        BodyState::Static
    } else {
        BodyState::Dynamic
    };
    let shape = match spec.shape {
        // Scene specs carry dimensions only: a solid sphere and a
        // sharp box (margin 0) until a spec field says otherwise.
        RigidShapeSpec::Sphere { radius_m } => RigidShape::Sphere {
            radius_m,
            shell: false,
        },
        RigidShapeSpec::Box { half_extents_m } => RigidShape::Box {
            half_extents_m,
            margin_m: 0.0,
        },
        RigidShapeSpec::Capsule {
            radius_m,
            half_height_m,
        } => RigidShape::Capsule {
            radius_m,
            half_height_m,
        },
        RigidShapeSpec::Plane { normal, offset_m } => RigidShape::Plane { normal, offset_m },
    };
    RigidBody::new(
        id,
        &spec.name,
        state,
        spec.mass_kg,
        DVec3::from_array(spec.position_m),
        DVec3::from_array(spec.velocity_m_s),
        shape,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use blackbird_core::scene::{RigidBodySpec, RigidParams, RigidShapeSpec};

    fn params(bodies: Vec<RigidBodySpec>) -> RigidParams {
        RigidParams {
            gravity_m_s2: DEFAULT_GRAVITY_M_S2,
            dt_s: DEFAULT_DT_S,
            steps: 60,
            bodies,
            joints: Vec::new(),
            ccd_enabled: false,
            terrain: None,
            static_meshes: Vec::new(),
        }
    }

    fn box_body(name: &str, mass_kg: f64) -> RigidBodySpec {
        RigidBodySpec {
            name: name.to_string(),
            mass_kg,
            position_m: [0.0, 1.0, 0.0],
            velocity_m_s: [0.0; 3],
            is_static: false,
            shape: RigidShapeSpec::Box {
                half_extents_m: [0.5, 0.5, 0.5],
            },
        }
    }

    #[test]
    fn empty_scene_is_refused() {
        assert!(matches!(
            RigidScene::from_params(&params(vec![])),
            Err(RigidError::NoBodies)
        ));
    }

    #[test]
    fn duplicate_body_names_are_refused() {
        let err = RigidScene::from_params(&params(vec![
            box_body("crate", 1.0),
            box_body("crate", 2.0),
        ]))
        .expect_err("duplicate names must be refused");
        assert!(matches!(err, RigidError::DuplicateBodyName { .. }));
        assert!(err.to_string().contains("crate"));
    }

    #[test]
    fn bad_time_step_and_zero_steps_are_refused() {
        let mut p = params(vec![box_body("crate", 1.0)]);
        p.dt_s = 0.0;
        assert!(matches!(
            RigidScene::from_params(&p),
            Err(RigidError::BadTimeStep { .. })
        ));
        let mut p = params(vec![box_body("crate", 1.0)]);
        p.dt_s = f64::NAN;
        assert!(matches!(
            RigidScene::from_params(&p),
            Err(RigidError::BadTimeStep { .. })
        ));
        let mut p = params(vec![box_body("crate", 1.0)]);
        p.steps = 0;
        assert!(matches!(
            RigidScene::from_params(&p),
            Err(RigidError::BadSteps { .. })
        ));
    }

    #[test]
    fn non_finite_gravity_is_refused() {
        let mut p = params(vec![box_body("crate", 1.0)]);
        p.gravity_m_s2 = [0.0, f64::INFINITY, 0.0];
        assert!(matches!(
            RigidScene::from_params(&p),
            Err(RigidError::BadGravity)
        ));
    }

    #[test]
    fn a_valid_scene_builds_in_order_and_is_looked_up_by_name() {
        let scene = RigidScene::from_params(&params(vec![
            box_body("crate_a", 1.0),
            box_body("crate_b", 2.0),
        ]))
        .expect("valid scene");
        assert_eq!(scene.body_count(), 2);
        assert_eq!(scene.bodies[0].id, 0);
        assert_eq!(scene.bodies[1].id, 1);
        assert_eq!(scene.body_named("crate_b").unwrap().mass_kg, 2.0);
        assert!(scene.validate().is_ok());
    }

    #[test]
    fn static_body_builds() {
        let mut ground = box_body("ground", 0.0);
        ground.is_static = true;
        ground.shape = RigidShapeSpec::Plane {
            normal: [0.0, 1.0, 0.0],
            offset_m: 0.0,
        };
        let scene = RigidScene::from_params(&params(vec![ground, box_body("crate", 2.0)]))
            .expect("valid scene with a static plane");
        assert_eq!(scene.body_named("ground").unwrap().state, BodyState::Static);
        assert_eq!(scene.body_named("ground").unwrap().inv_mass, 0.0);
    }

    #[test]
    fn iteration_settings_merge_takes_the_max_and_resolves_minus_one() {
        let config = IterationSettings {
            position_iterations: 4,
            velocity_iterations: 1,
            projection_iterations: 1,
        };
        let scene = IterationSettings {
            position_iterations: -1,
            velocity_iterations: 8,
            projection_iterations: -1,
        };
        let merged = scene.resolve().unwrap().merge(config);
        assert_eq!(merged.position_iterations, 4);
        assert_eq!(merged.velocity_iterations, 8);
        // -1 resolves to the default (2 since R5), which beats the
        // config's 1 under the component-wise max merge.
        assert_eq!(merged.projection_iterations, DEFAULT_PROJECTION_ITERATIONS);
    }

    #[test]
    fn iteration_count_below_minus_one_is_refused_by_name() {
        let settings = IterationSettings {
            position_iterations: -2,
            velocity_iterations: 1,
            projection_iterations: 1,
        };
        let err = settings.validate().expect_err("count below -1");
        assert!(matches!(
            err,
            RigidError::BadIterationCount {
                field: "position_iterations",
                count: -2
            }
        ));
        assert!(err.to_string().contains("position_iterations"));
        assert!(matches!(
            settings.resolve(),
            Err(RigidError::BadIterationCount { .. })
        ));
        let settings = IterationSettings {
            position_iterations: 1,
            velocity_iterations: 1,
            projection_iterations: -3,
        };
        assert!(matches!(
            settings.resolve(),
            Err(RigidError::BadIterationCount {
                field: "projection_iterations",
                count: -3
            })
        ));
        // Adversarial cycle 6: i32::MAX iterations is a hang.
        let settings = IterationSettings {
            position_iterations: i32::MAX,
            velocity_iterations: 1,
            projection_iterations: 1,
        };
        assert!(matches!(
            settings.validate(),
            Err(RigidError::BadIterationCount {
                field: "position_iterations",
                count: i32::MAX
            })
        ));
        assert!(matches!(
            settings.resolve(),
            Err(RigidError::BadIterationCount { .. })
        ));
    }
}
