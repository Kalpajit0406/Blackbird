//! Rigid-body types: the particle the XPBD solver will integrate.
//!
//! Conventions follow the take-plan §3.4 (particle utilities): positions and
//! rotations live in actor space, velocities in centre-of-mass space, and
//! the centre of mass is a body-frame offset (`center_of_mass_m`) that the
//! solver applies as `P = PCoM - Q * CenterOfMass` when it needs the actor
//! origin. R1 fills the inertia diagonal and centre of mass from the
//! shape's analytic formulas; the R3 evolution (`evolution`) integrates it.

use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use blackbird_core::scene::{
    MAX_RIGID_BODY_MASS_KG, MAX_RIGID_POSITION_M, MAX_RIGID_VELOCITY_M_S, MIN_RIGID_BODY_MASS_KG,
};

use crate::error::RigidError;
use crate::geometry::RigidShape;

/// Object state, per the take-plan §3.4 object-state take.
///
/// `Uninitialized` is the state a body is born in before the scene admits
/// it; `RigidScene::from_params` never leaves a body in it.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum BodyState {
    #[default]
    Uninitialized,
    Sleeping,
    Kinematic,
    Static,
    Dynamic,
}

/// One rigid body: a particle with mass, inertia, and a collision shape.
///
/// Mass and inertia are stored in centre-of-mass space. A static body has
/// `inv_mass == 0.0` and is never integrated; a dynamic body has a positive
/// finite mass and `inv_mass == 1.0 / mass_kg`. The inertia tensor is stored
/// as its body-frame diagonal (`inertia_diag_kg_m2`), computed at
/// construction from the shape and mass by the analytic formulas in
/// `geometry` (sphere 2/5 MR² solid, 2/3 MR² shell; box mass/12·(HH+DD)
/// over full extents; capsule cylinder + caps). The one shape with no
/// finite inertia is the infinite plane: a plane body keeps a zero
/// diagonal, meaning "undefined", and is expected to be static — nothing
/// divides by it: the R3 evolution refuses a dynamic plane by name
/// (`RigidError::DynamicPlane`) rather than invert a zero.
#[derive(Debug, Clone)]
pub struct RigidBody {
    /// Stable per-scene id, assigned in scene order starting at 0. The
    /// solver iterates bodies in id order, which is what keeps a run
    /// deterministic (take-plan §3.2 pair-ordering rule, same idea).
    pub id: u64,
    pub name: String,
    pub state: BodyState,
    /// Mass [kg]. Zero for a static body.
    pub mass_kg: f64,
    /// Inverse mass [1/kg]. Zero for a static body, so a solver can
    /// multiply by it instead of branching on the state.
    pub inv_mass: f64,
    /// Body-frame inertia diagonal [kg·m²] (Ixx, Iyy, Izz) about the
    /// centre of mass, computed from shape + mass at construction.
    /// Zero for a massless body and for a plane (undefined); see the
    /// struct docs.
    pub inertia_diag_kg_m2: [f64; 3],
    /// Centre of mass in body space [m], from the shape: the origin
    /// for the symmetric shapes, the plane's reference point (surface
    /// point closest to the origin) for a plane.
    pub center_of_mass_m: [f64; 3],
    /// Position of the body origin in world space [m].
    pub position_m: DVec3,
    /// Orientation of the body in world space.
    pub rotation: DQuat,
    /// Linear velocity of the centre of mass [m/s].
    pub velocity_m_s: DVec3,
    /// Angular velocity in world space [rad/s].
    pub angular_velocity_rad_s: DVec3,
    /// Collision shape, with the R1 implicit-geometry contract
    /// (`phi_with_normal`, `support`, `bounding_box`, inertia, centre
    /// of mass) in `geometry`.
    pub shape: RigidShape,
}

impl RigidBody {
    /// Builds a body from validated inputs. A dynamic body needs a positive
    /// finite mass; a static body needs a finite mass of zero or more and is
    /// stored with `inv_mass == 0.0`. A non-finite position or velocity is
    /// refused rather than carried into a solve.
    pub fn new(
        id: u64,
        name: &str,
        state: BodyState,
        mass_kg: f64,
        position_m: DVec3,
        velocity_m_s: DVec3,
        shape: RigidShape,
    ) -> Result<Self, RigidError> {
        if name.trim().is_empty() {
            return Err(RigidError::EmptyBodyName);
        }
        if state == BodyState::Static && velocity_m_s != DVec3::ZERO {
            return Err(RigidError::StaticVelocity {
                name: name.to_string(),
                velocity_m_s: velocity_m_s.to_array(),
            });
        }
        if !mass_kg.is_finite()
            || mass_kg < 0.0
            || (state == BodyState::Dynamic
                && !(MIN_RIGID_BODY_MASS_KG..=MAX_RIGID_BODY_MASS_KG).contains(&mass_kg))
        {
            return Err(RigidError::BadMass {
                name: name.to_string(),
                mass_kg,
            });
        }
        if !position_m.is_finite()
            || position_m.abs().max_element() > MAX_RIGID_POSITION_M
            || !velocity_m_s.is_finite()
            || velocity_m_s.abs().max_element() > MAX_RIGID_VELOCITY_M_S
        {
            return Err(RigidError::BadPosition {
                name: name.to_string(),
            });
        }
        shape.validate(name)?;
        let inv_mass = if state == BodyState::Static || mass_kg == 0.0 {
            0.0
        } else {
            1.0 / mass_kg
        };
        // Inertia and centre of mass come from the shape (R1). The
        // plane has no finite inertia: zero diagonal, documented on
        // the struct; every other shape computes from shape + mass,
        // including a heavy static body (its inertia is stated even
        // though `inv_mass` keeps it out of the integration).
        let inertia_diag_kg_m2 = shape.inertia_diagonal_kg_m2(mass_kg).unwrap_or([0.0; 3]);
        let center_of_mass_m = shape.center_of_mass().to_array();
        Ok(Self {
            id,
            name: name.to_string(),
            state,
            mass_kg,
            inv_mass,
            inertia_diag_kg_m2,
            center_of_mass_m,
            position_m,
            rotation: DQuat::IDENTITY,
            velocity_m_s,
            angular_velocity_rad_s: DVec3::ZERO,
            shape,
        })
    }

    /// Velocity of a point at `relative_position_m` from the centre of mass:
    /// `V + W x RelPos` (take-plan §3.4 particle utilities).
    pub fn velocity_at(&self, relative_position_m: DVec3) -> DVec3 {
        self.velocity_m_s + self.angular_velocity_rad_s.cross(relative_position_m)
    }

    /// Whether the solver integrates this body. Static, kinematic, and
    /// sleeping bodies are not integrated by the dynamic step.
    pub fn is_integrated(&self) -> bool {
        self.state == BodyState::Dynamic
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::RigidShape;

    fn sphere_body(mass: f64, state: BodyState) -> Result<RigidBody, RigidError> {
        RigidBody::new(
            0,
            "ball",
            state,
            mass,
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::ZERO,
            RigidShape::Sphere {
                radius_m: 0.5,
                shell: false,
            },
        )
    }

    #[test]
    fn dynamic_body_needs_positive_finite_mass() {
        assert!(sphere_body(2.0, BodyState::Dynamic).is_ok());
        assert!(matches!(
            sphere_body(0.0, BodyState::Dynamic),
            Err(RigidError::BadMass { .. })
        ));
        assert!(matches!(
            sphere_body(-1.0, BodyState::Dynamic),
            Err(RigidError::BadMass { .. })
        ));
        assert!(matches!(
            sphere_body(f64::NAN, BodyState::Dynamic),
            Err(RigidError::BadMass { .. })
        ));
    }

    #[test]
    fn static_body_has_zero_inverse_mass_and_may_be_massless() {
        let body = sphere_body(0.0, BodyState::Static).expect("massless static body");
        assert_eq!(body.inv_mass, 0.0);
        assert!(!body.is_integrated());
        let heavy = sphere_body(5.0, BodyState::Static).expect("heavy static body");
        assert_eq!(heavy.inv_mass, 0.0);
    }

    #[test]
    fn inverse_mass_is_one_over_mass_for_a_dynamic_body() {
        let body = sphere_body(4.0, BodyState::Dynamic).expect("dynamic body");
        assert_eq!(body.inv_mass, 0.25);
        assert!(body.is_integrated());
    }

    #[test]
    fn non_finite_position_or_velocity_is_refused() {
        let bad_pos = RigidBody::new(
            0,
            "ball",
            BodyState::Dynamic,
            1.0,
            DVec3::new(f64::NAN, 0.0, 0.0),
            DVec3::ZERO,
            RigidShape::Sphere {
                radius_m: 0.5,
                shell: false,
            },
        );
        assert!(matches!(bad_pos, Err(RigidError::BadPosition { .. })));
        let bad_vel = RigidBody::new(
            0,
            "ball",
            BodyState::Dynamic,
            1.0,
            DVec3::ZERO,
            DVec3::new(0.0, f64::INFINITY, 0.0),
            RigidShape::Sphere {
                radius_m: 0.5,
                shell: false,
            },
        );
        assert!(matches!(bad_vel, Err(RigidError::BadPosition { .. })));
        // Adversarial cycle 7: finite but absurd position.
        let far_pos = RigidBody::new(
            0,
            "ball",
            BodyState::Dynamic,
            1.0,
            DVec3::new(1e308, 0.0, 0.0),
            DVec3::ZERO,
            RigidShape::Sphere {
                radius_m: 0.5,
                shell: false,
            },
        );
        assert!(matches!(far_pos, Err(RigidError::BadPosition { .. })));
    }

    #[test]
    fn inertia_and_center_of_mass_come_from_the_shape() {
        // Solid sphere R = 0.5, M = 2: I = 2/5 * 2 * 0.25 = 0.2.
        let body = sphere_body(2.0, BodyState::Dynamic).expect("dynamic sphere");
        assert_eq!(body.inertia_diag_kg_m2, [0.2, 0.2, 0.2]);
        assert_eq!(body.center_of_mass_m, [0.0, 0.0, 0.0]);
        // Box half extents (0.5, 0.5, 0.5), M = 2: I = 2/3 * 0.5 each.
        let body = RigidBody::new(
            1,
            "crate",
            BodyState::Dynamic,
            2.0,
            DVec3::ZERO,
            DVec3::ZERO,
            RigidShape::Box {
                half_extents_m: [0.5, 0.5, 0.5],
                margin_m: 0.0,
            },
        )
        .expect("dynamic box");
        for v in body.inertia_diag_kg_m2 {
            assert!((v - 1.0 / 3.0).abs() < 1e-15, "{v}");
        }
        // A heavy static body still states its inertia; a massless
        // static body has a zero diagonal.
        let heavy = sphere_body(5.0, BodyState::Static).expect("heavy static");
        assert_eq!(heavy.inertia_diag_kg_m2, [0.5, 0.5, 0.5]);
        let massless = sphere_body(0.0, BodyState::Static).expect("massless static");
        assert_eq!(massless.inertia_diag_kg_m2, [0.0, 0.0, 0.0]);
        // Plane: inertia undefined (zero diagonal), centre of mass is
        // the reference point (foot of the origin on y = 0.25).
        let ground = RigidBody::new(
            2,
            "ground",
            BodyState::Static,
            0.0,
            DVec3::ZERO,
            DVec3::ZERO,
            RigidShape::Plane {
                normal: [0.0, 1.0, 0.0],
                offset_m: 0.25,
            },
        )
        .expect("static plane");
        assert_eq!(ground.inertia_diag_kg_m2, [0.0, 0.0, 0.0]);
        assert_eq!(ground.center_of_mass_m, [0.0, 0.25, 0.0]);
    }

    #[test]
    fn velocity_at_a_point_adds_the_angular_term() {
        let mut body = sphere_body(1.0, BodyState::Dynamic).expect("dynamic body");
        body.velocity_m_s = DVec3::new(1.0, 0.0, 0.0);
        body.angular_velocity_rad_s = DVec3::new(0.0, 0.0, 2.0);
        // W x r for W=(0,0,2), r=(1,0,0) is (0,2,0).
        assert_eq!(
            body.velocity_at(DVec3::new(1.0, 0.0, 0.0)),
            DVec3::new(1.0, 2.0, 0.0)
        );
    }
}
