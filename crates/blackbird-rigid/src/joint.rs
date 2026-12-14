//! Joints (step R6): XPBD joint constraints between two bodies.
//!
//! Design (take-plan §3.3, adapted): the take-plan's joint container
//! is a general 6-DOF joint with per-axis linear/angular limits,
//! drives, and break thresholds. This module implements the subset
//! Blackbird's use cases need — landing-gear pivots, control-surface
//! hinges, welds, store-separation tethers — as five named kinds,
//! each a mask over the six relative degrees of freedom:
//!
//! | Kind        | Linear DOF locked        | Angular DOF locked        |
//! |-------------|--------------------------|---------------------------|
//! | `Ball`      | all 3 (anchors coincide) | none                      |
//! | `Hinge`     | all 3                    | 2 (perpendicular to axis) |
//! | `Fixed`     | all 3                    | all 3 (weld)              |
//! | `Distance`  | anchor separation        | none                      |
//! | `Rope`      | separation capped (max)  | none                      |
//! | `Prismatic` | 2 (perpendicular to axis)| all 3                     |
//! | `SixDof`    | per-axis limits/locked   | per-axis limits/locked    |
//!
//! `Prismatic` (slider) and the general per-axis `SixDof` joint
//! landed in refresh cycle 7, with Coulomb joint friction and
//! plasticity (below). A field a kind does not use is refused,
//! never ignored. Hinge angle limits and a compliant hinge drive,
//! prismatic slide limits/drive, six-DOF per-axis limits/drives,
//! distance length limits, XPBD compliance, and force/torque break
//! thresholds are settings on the kinds they apply to.
//!
//! `SixDof` axes are body A's local axes. The relative anchor
//! offset and the relative rotation vector are measured in that
//! frame from the construction pose; an axis with no stated limit
//! range is locked at zero offset, an axis with `[min, max]` is
//! free inside the range and constrained at its ends. The scalar
//! per-axis projections treat the joint frame as fixed within one
//! projection (the frame-rotation term of the exact Jacobian is
//! neglected, as with the hinge axis); Gauss–Seidel iteration over
//! the position passes is what converges the coupled case, and the
//! gated scenes state that limit rather than hiding it.
//!
//! Solve math is Müller et al., "Detailed Rigid Body Simulation
//! with Extended Position Based Dynamics" (2020), on top of XPBD
//! (Müller et al. 2016): each constraint is projected at position
//! level inside the evolution's position iterations, interleaved
//! with the contact split-impulse sweeps, with a per-substep
//! accumulated Lagrange multiplier λ:
//!
//! ```text
//! Δλ = -K⁻¹ (C + α̃ λ),   α̃ = α / dt²
//! Δx = M⁻¹ ∇Cᵀ Δλ        (positions and orientations)
//! Δv = Δx / dt           (the XPBD velocity update, joint part)
//! ```
//!
//! `α` is the joint's compliance (1/stiffness): `compliance_m_per_n`
//! for the linear constraint, `angular_compliance_rad_per_nm` for
//! the angular constraint, zero = rigid. Because α̃ carries the
//! `1/dt²`, a stated stiffness means the same physical spring at
//! any substep size — that is the point of XPBD over plain PBD.
//! The constraint force estimate is `|λ| / dt²` (Müller et al.),
//! which is what `break_force_n` / `break_torque_nm` compare
//! against; a joint that breaks stops constraining from the next
//! substep and is reported broken by name. A drive is a compliant
//! spring toward its target, never a rigid snap, so its compliance
//! must be stated positive.
//!
//! Joint friction (cycle 7) is a Coulomb cap applied at velocity
//! level once per substep, before positions integrate: the impulse
//! that would stop the relative sliding/rotating motion on each
//! free axis (hinge axis, ball relative rotation, prismatic slide,
//! six-DOF free axes), clamped to `friction_force_n * dt` /
//! `friction_torque_nm * dt`. A motion slower than the cap stops
//! exactly (stick); a faster one decays at the analytic Coulomb
//! rate. There is no viscous joint damping term (design-only).
//!
//! Plasticity (cycle 7) is elastic-perfectly plastic rest-state
//! shift: when the measured constraint force (torque) exceeds the
//! stated yield, the joint's rest offset (rest length, rest
//! orientation, hinge zero) permanently shifts by the excess times
//! the elastic compliance — the deformation past yield does not
//! spring back. It requires the matching compliance stated
//! positive, because that compliance is the scale of the excess
//! deformation. The accumulated shift is reported in the run
//! summary; `RigidSolver::run` resets it, so re-running a scene
//! object is deterministic. Under a sustained load past yield the
//! joint creeps (that is what yielding under constant load means);
//! the gated case is displacement-controlled.
//!
//! Conventions: anchors and joint axes are body-local. The hinge
//! angle, prismatic slide coordinate, and six-DOF offsets are zero
//! in the pose the joint is constructed in (the scene's initial
//! pose for scene-built joints), and limits/drive targets are
//! measured from there. A fixed joint likewise locks the relative
//! orientation it is constructed with. For ball/hinge/fixed the
//! anchors are constrained to coincide (a plastic shift moves that
//! rest offset); prismatic/six-DOF capture the construction anchor
//! offset as their rest offset. Only dynamic
//! bodies move under a joint; static/kinematic/sleeping bodies act
//! with infinite mass, exactly as in contacts, so a kinematic pivot
//! drags a dynamic body. A joint with no dynamic body, a self-joint,
//! or a joint anchored on a plane (no finite anchor frame) is
//! refused by name. `position_iterations = 0` disables the joint
//! solve along with the contact position solve (the count is
//! honoured literally, as everywhere in the evolution).

use glam::{DMat3, DQuat, DVec3};

use blackbird_core::scene::{
    RigidJointKindSpec, RigidJointSpec, MAX_RIGID_JOINT_COMPLIANCE, MAX_RIGID_JOINT_LENGTH_M,
};

use crate::body::{BodyState, RigidBody};
use crate::error::RigidError;
use crate::geometry::RigidShape;

/// Which relative degrees of freedom a joint locks. See the module
/// docs for the mask table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JointKind {
    Ball,
    Hinge,
    Fixed,
    Distance,
    Rope,
    Prismatic,
    SixDof,
}

impl JointKind {
    pub fn name(&self) -> &'static str {
        match self {
            JointKind::Ball => "ball",
            JointKind::Hinge => "hinge",
            JointKind::Fixed => "fixed",
            JointKind::Distance => "distance",
            JointKind::Rope => "rope",
            JointKind::Prismatic => "prismatic",
            JointKind::SixDof => "six_dof",
        }
    }

    fn from_spec(kind: RigidJointKindSpec) -> Self {
        match kind {
            RigidJointKindSpec::Ball => JointKind::Ball,
            RigidJointKindSpec::Hinge => JointKind::Hinge,
            RigidJointKindSpec::Fixed => JointKind::Fixed,
            RigidJointKindSpec::Distance => JointKind::Distance,
            RigidJointKindSpec::Rope => JointKind::Rope,
            RigidJointKindSpec::Prismatic => JointKind::Prismatic,
            RigidJointKindSpec::SixDof => JointKind::SixDof,
        }
    }

    /// Whether the kind carries an angular constraint (and so
    /// angular compliance / break torque settings).
    fn has_angular(&self) -> bool {
        matches!(
            self,
            JointKind::Hinge | JointKind::Fixed | JointKind::Prismatic | JointKind::SixDof
        )
    }

    /// Whether the kind states a joint axis (hinge rotation /
    /// prismatic slide).
    fn has_axis(&self) -> bool {
        matches!(self, JointKind::Hinge | JointKind::Prismatic)
    }
}

/// A compliant hinge drive: a torsional spring of stiffness
/// `1 / compliance_rad_per_nm` pulling the hinge angle toward
/// `target_angle_rad` (from the construction pose).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HingeDrive {
    pub target_angle_rad: f64,
    pub compliance_rad_per_nm: f64,
}

/// A compliant prismatic slide drive: a spring of stiffness
/// `1 / compliance_m_per_n` pulling the slide coordinate toward
/// `target_m` (from the construction pose).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlideDrive {
    pub target_m: f64,
    pub compliance_m_per_n: f64,
}

/// A compliant per-axis drive for a six-DOF joint: target offset
/// per axis (metres for the linear drive, radians for the angular
/// drive, both in body A's frame) with one compliance for the
/// driven axes. A component on a locked axis must be zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxisDrive {
    pub target: [f64; 3],
    pub compliance: f64,
}

/// One joint between bodies `a` and `b` (scene indices, in scene
/// order — the solver iterates joints in declaration order, which
/// is what keeps the solve deterministic).
#[derive(Debug, Clone)]
pub struct RigidJoint {
    pub name: String,
    pub kind: JointKind,
    pub a: usize,
    pub b: usize,
    /// Anchor points in each body's local frame [m].
    pub anchor_a_m: DVec3,
    pub anchor_b_m: DVec3,
    /// Hinge axis in each body's local frame, unit length. Zero
    /// for non-hinge kinds.
    pub axis_a: DVec3,
    pub axis_b: DVec3,
    /// Hinge zero-angle reference directions (unit, perpendicular
    /// to the axis) in each body's local frame, captured at
    /// construction. Zero for non-hinge kinds.
    pub ref_a: DVec3,
    pub ref_b: DVec3,
    /// Relative orientation `q_b * q_a⁻¹` captured at construction;
    /// the fixed joint locks it, the hinge locks its component
    /// perpendicular to the axis.
    pub rest_relative_rotation: DQuat,
    /// Rest separation [m] for `Distance` (equality) and `Rope`
    /// (maximum). Captured from the construction pose unless the
    /// spec states it.
    pub rest_length_m: f64,
    /// Hinge angle limits `(min, max)` [rad] from the construction
    /// pose.
    pub angle_limits_rad: Option<(f64, f64)>,
    pub drive: Option<HingeDrive>,
    /// Separation range `(min, max)` [m] for `Distance` instead of
    /// the equality rest length.
    pub length_limits_m: Option<(f64, f64)>,
    /// Linear XPBD compliance [m/N]; 0 = rigid.
    pub compliance_m_per_n: f64,
    /// Angular XPBD compliance [rad/(N·m)]; 0 = rigid.
    pub angular_compliance_rad_per_nm: f64,
    /// Break thresholds on the constraint force [N] / torque
    /// [N·m] (`|λ| / dt²`). `None` = unbreakable.
    pub break_force_n: Option<f64>,
    pub break_torque_nm: Option<f64>,
    /// Slide-coordinate limits `(min, max)` [m] from the
    /// construction pose. Prismatic only.
    pub slide_limits_m: Option<(f64, f64)>,
    pub slide_drive: Option<SlideDrive>,
    /// Per-axis linear limits in body A's frame; `None` per axis =
    /// locked at zero offset. SixDof only.
    pub linear_limits_m: [Option<(f64, f64)>; 3],
    /// Per-axis angular limits [rad] in body A's frame; `None`
    /// per axis = locked. SixDof only.
    pub angular_limits_rad: [Option<(f64, f64)>; 3],
    pub linear_drive: Option<AxisDrive>,
    pub angular_drive: Option<AxisDrive>,
    /// Coulomb friction caps [N] / [N·m] on the free sliding /
    /// rotating motion (see the module docs). `None` = frictionless.
    pub friction_force_n: Option<f64>,
    pub friction_torque_nm: Option<f64>,
    /// Plastic yield force [N] / torque [N·m]: past it the rest
    /// state permanently shifts (see the module docs).
    pub plastic_yield_force_n: Option<f64>,
    pub plastic_yield_torque_nm: Option<f64>,
    /// Rest anchor offset `p_b - p_a` in body A's local frame.
    /// Zero for ball/hinge/fixed (anchors coincide) until a plastic
    /// shift moves it; captured from the construction pose for
    /// prismatic/six-DOF.
    pub rest_offset_a_m: DVec3,
    /// Accumulated plastic hinge-zero shift [rad] (hinge only).
    pub plastic_angle_offset_rad: f64,
    /// Runtime state: once true the joint no longer constrains.
    /// `RigidSolver::run` resets it, so re-running a scene object
    /// is deterministic.
    pub broken: bool,
    /// Constraint force/torque measured in the last substep
    /// [N] / [N·m]; reported in the run summary.
    pub last_force_n: f64,
    pub last_torque_nm: f64,
    // Construction rest state, restored by `reset_runtime` so a
    // re-run after plastic deformation is deterministic.
    initial_rest_offset_a_m: DVec3,
    initial_rest_length_m: f64,
    initial_rest_relative_rotation: DQuat,
    // Per-substep accumulated Lagrange multipliers (XPBD λ),
    // reset by `begin_substep`. `lambda_linear` / `lambda_angular`
    // are the vector sums the force/torque measurement reads; the
    // scalar slots are the per-constraint accumulators the XPBD
    // update needs (prismatic perp/slide, six-DOF per axis).
    lambda_linear: DVec3,
    lambda_angular: DVec3,
    lambda_scalar: f64,
    lambda_limit: f64,
    lambda_drive: f64,
    lambda_perp: [f64; 2],
    lambda_slide: f64,
    lambda_slide_drive: f64,
    lambda_linear_axes: [f64; 3],
    lambda_linear_drive_axes: [f64; 3],
    lambda_angular_axes: [f64; 3],
    lambda_angular_drive_axes: [f64; 3],
}

/// Full mutable joint runtime state (R9 snapshot): break flag,
/// last measured force/torque, plastically shifted rest state,
/// and every per-substep accumulated Lagrange multiplier slot.
/// The λ slots reset each substep, but a snapshot taken between
/// substeps still carries them so the restored joint is
/// bit-identical, reported force included.
#[derive(Debug, Clone, Copy)]
pub(crate) struct JointRuntimeState {
    pub(crate) broken: bool,
    pub(crate) last_force_n: f64,
    pub(crate) last_torque_nm: f64,
    pub(crate) rest_offset_a_m: DVec3,
    pub(crate) rest_length_m: f64,
    pub(crate) rest_relative_rotation: DQuat,
    pub(crate) plastic_angle_offset_rad: f64,
    pub(crate) lambda_linear: DVec3,
    pub(crate) lambda_angular: DVec3,
    pub(crate) lambda_scalar: f64,
    pub(crate) lambda_limit: f64,
    pub(crate) lambda_drive: f64,
    pub(crate) lambda_perp: [f64; 2],
    pub(crate) lambda_slide: f64,
    pub(crate) lambda_slide_drive: f64,
    pub(crate) lambda_linear_axes: [f64; 3],
    pub(crate) lambda_linear_drive_axes: [f64; 3],
    pub(crate) lambda_angular_axes: [f64; 3],
    pub(crate) lambda_angular_drive_axes: [f64; 3],
}

/// Construction parameters for [`RigidJoint::new`]: which bodies,
/// where the anchors sit in each body's local frame, and the
/// joint axis (`axis_a` required for hinge/prismatic, `axis_b`
/// defaults to it; both refused for other kinds).
#[derive(Debug, Clone, Copy)]
pub struct JointParams<'a> {
    pub name: &'a str,
    pub kind: JointKind,
    pub a: usize,
    pub b: usize,
    pub anchor_a_m: DVec3,
    pub anchor_b_m: DVec3,
    pub axis_a: Option<DVec3>,
    pub axis_b: Option<DVec3>,
}

impl RigidJoint {
    /// Builds a joint between bodies `a` and `b`, capturing the
    /// rest state (hinge zero angle, fixed relative orientation,
    /// distance rest length) from the bodies' current pose.
    /// Settings (limits, drive, compliance, break thresholds) are
    /// set on the returned joint's fields, then checked by
    /// [`RigidJoint::validate`].
    pub fn new(params: JointParams<'_>, bodies: &[RigidBody]) -> Result<Self, RigidError> {
        let JointParams {
            name,
            kind,
            a,
            b,
            anchor_a_m,
            anchor_b_m,
            axis_a,
            axis_b,
        } = params;
        if name.trim().is_empty() {
            return Err(RigidError::EmptyJointName);
        }
        if a >= bodies.len() || b >= bodies.len() {
            let missing = if a >= bodies.len() { a } else { b };
            return Err(RigidError::BadJointField {
                name: name.to_string(),
                field: "body_a/body_b",
                detail: format!("body index {missing} is outside the scene's bodies"),
            });
        }
        if a == b {
            return Err(RigidError::JointSelf {
                name: name.to_string(),
                body: bodies[a].name.clone(),
            });
        }
        if !anchor_a_m.is_finite() || !anchor_b_m.is_finite() {
            return Err(RigidError::BadJointField {
                name: name.to_string(),
                field: "anchor_a_m/anchor_b_m",
                detail: "non-finite anchor component".to_string(),
            });
        }
        let (axis_a, axis_b) = match kind {
            JointKind::Hinge | JointKind::Prismatic => {
                let axis_a = axis_a.ok_or_else(|| RigidError::BadJointField {
                    name: name.to_string(),
                    field: "axis_a",
                    detail: format!(
                        "a {} joint needs its axis in body A's local frame",
                        kind.name()
                    ),
                })?;
                let axis_b = axis_b.unwrap_or(axis_a);
                (
                    unit_direction(name, "axis_a", axis_a)?,
                    unit_direction(name, "axis_b", axis_b)?,
                )
            }
            _ => {
                if axis_a.is_some() || axis_b.is_some() {
                    return Err(RigidError::BadJointField {
                        name: name.to_string(),
                        field: "axis_a/axis_b",
                        detail: format!("a {} joint has no joint axis", kind.name()),
                    });
                }
                (DVec3::ZERO, DVec3::ZERO)
            }
        };
        let (body_a, body_b) = (&bodies[a], &bodies[b]);
        let rest_length_m =
            (anchor_world(body_b, anchor_b_m) - anchor_world(body_a, anchor_a_m)).length();
        let (ref_a, ref_b) = if kind == JointKind::Hinge {
            capture_hinge_refs(body_a, body_b, axis_a, axis_b)
        } else {
            (DVec3::ZERO, DVec3::ZERO)
        };
        // Prismatic/six-DOF capture the construction anchor offset
        // as their rest offset (slide/axis coordinates are zero
        // there); ball/hinge/fixed constrain the anchors to
        // coincide, so their rest offset is zero.
        let rest_offset_a_m = if matches!(kind, JointKind::Prismatic | JointKind::SixDof) {
            body_a.rotation.inverse()
                * (anchor_world(body_b, anchor_b_m) - anchor_world(body_a, anchor_a_m))
        } else {
            DVec3::ZERO
        };
        let rest_relative_rotation = body_b.rotation * body_a.rotation.inverse();
        let joint = Self {
            name: name.to_string(),
            kind,
            a,
            b,
            anchor_a_m,
            anchor_b_m,
            axis_a,
            axis_b,
            ref_a,
            ref_b,
            rest_relative_rotation,
            rest_length_m,
            angle_limits_rad: None,
            drive: None,
            length_limits_m: None,
            compliance_m_per_n: 0.0,
            angular_compliance_rad_per_nm: 0.0,
            break_force_n: None,
            break_torque_nm: None,
            slide_limits_m: None,
            slide_drive: None,
            linear_limits_m: [None; 3],
            angular_limits_rad: [None; 3],
            linear_drive: None,
            angular_drive: None,
            friction_force_n: None,
            friction_torque_nm: None,
            plastic_yield_force_n: None,
            plastic_yield_torque_nm: None,
            rest_offset_a_m,
            plastic_angle_offset_rad: 0.0,
            broken: false,
            last_force_n: 0.0,
            last_torque_nm: 0.0,
            initial_rest_offset_a_m: rest_offset_a_m,
            initial_rest_length_m: rest_length_m,
            initial_rest_relative_rotation: rest_relative_rotation,
            lambda_linear: DVec3::ZERO,
            lambda_angular: DVec3::ZERO,
            lambda_scalar: 0.0,
            lambda_limit: 0.0,
            lambda_drive: 0.0,
            lambda_perp: [0.0; 2],
            lambda_slide: 0.0,
            lambda_slide_drive: 0.0,
            lambda_linear_axes: [0.0; 3],
            lambda_linear_drive_axes: [0.0; 3],
            lambda_angular_axes: [0.0; 3],
            lambda_angular_drive_axes: [0.0; 3],
        };
        joint.validate(bodies)?;
        Ok(joint)
    }

    /// Builds a joint from its scene-file spec, resolving body
    /// names against the scene bodies. Mirrors the preflight joint
    /// checks so a direct caller gets the same refusals.
    pub fn from_spec(spec: &RigidJointSpec, bodies: &[RigidBody]) -> Result<Self, RigidError> {
        let kind = JointKind::from_spec(spec.kind);
        let index_of = |body: &str| -> Result<usize, RigidError> {
            bodies
                .iter()
                .position(|b| b.name == body)
                .ok_or_else(|| RigidError::JointMissingBody {
                    name: spec.name.clone(),
                    body: body.to_string(),
                })
        };
        let a = index_of(&spec.body_a)?;
        let b = index_of(&spec.body_b)?;
        // Fields the kind does not use are refused, not ignored.
        let inapplicable: &[(&str, bool)] = &[
            (
                "angle_limits_rad",
                kind != JointKind::Hinge && spec.angle_limits_rad.is_some(),
            ),
            (
                "drive_target_angle_rad",
                kind != JointKind::Hinge && spec.drive_target_angle_rad.is_some(),
            ),
            (
                "drive_compliance_rad_per_nm",
                kind != JointKind::Hinge && spec.drive_compliance_rad_per_nm.is_some(),
            ),
            (
                "rest_length_m",
                !matches!(kind, JointKind::Distance | JointKind::Rope)
                    && spec.rest_length_m.is_some(),
            ),
            (
                "length_limits_m",
                kind != JointKind::Distance && spec.length_limits_m.is_some(),
            ),
            (
                "break_torque_nm",
                !kind.has_angular() && spec.break_torque_nm.is_some(),
            ),
            (
                "angular_compliance_rad_per_nm",
                !kind.has_angular() && spec.angular_compliance_rad_per_nm != 0.0,
            ),
            (
                "slide_limits_m",
                kind != JointKind::Prismatic && spec.slide_limits_m.is_some(),
            ),
            (
                "slide_drive_target_m",
                kind != JointKind::Prismatic && spec.slide_drive_target_m.is_some(),
            ),
            (
                "slide_drive_compliance_m_per_n",
                kind != JointKind::Prismatic && spec.slide_drive_compliance_m_per_n.is_some(),
            ),
            (
                "linear_limits_m",
                kind != JointKind::SixDof && spec.linear_limits_m.is_some(),
            ),
            (
                "angular_limits_rad",
                kind != JointKind::SixDof && spec.angular_limits_rad.is_some(),
            ),
            (
                "linear_drive_target_m",
                kind != JointKind::SixDof && spec.linear_drive_target_m.is_some(),
            ),
            (
                "linear_drive_compliance_m_per_n",
                kind != JointKind::SixDof && spec.linear_drive_compliance_m_per_n.is_some(),
            ),
            (
                "angular_drive_target_rad",
                kind != JointKind::SixDof && spec.angular_drive_target_rad.is_some(),
            ),
            (
                "angular_drive_compliance_rad_per_nm",
                kind != JointKind::SixDof && spec.angular_drive_compliance_rad_per_nm.is_some(),
            ),
            (
                "friction_force_n",
                !matches!(kind, JointKind::Prismatic | JointKind::SixDof)
                    && spec.friction_force_n.is_some(),
            ),
            (
                "friction_torque_nm",
                !matches!(kind, JointKind::Ball | JointKind::Hinge | JointKind::SixDof)
                    && spec.friction_torque_nm.is_some(),
            ),
            (
                "plastic_yield_torque_nm",
                !kind.has_angular() && spec.plastic_yield_torque_nm.is_some(),
            ),
        ];
        for (field, present) in inapplicable {
            if *present {
                return Err(RigidError::BadJointField {
                    name: spec.name.clone(),
                    field,
                    detail: format!(
                        "a {} joint does not use this field; remove it or change the kind",
                        kind.name()
                    ),
                });
            }
        }
        let mut joint = Self::new(
            JointParams {
                name: &spec.name,
                kind,
                a,
                b,
                anchor_a_m: DVec3::from_array(spec.anchor_a_m),
                anchor_b_m: DVec3::from_array(spec.anchor_b_m),
                axis_a: spec.axis_a.map(DVec3::from_array),
                axis_b: spec.axis_b.map(DVec3::from_array),
            },
            bodies,
        )?;
        if let Some([min, max]) = spec.angle_limits_rad {
            joint.angle_limits_rad = Some((min, max));
        }
        match (
            spec.drive_target_angle_rad,
            spec.drive_compliance_rad_per_nm,
        ) {
            (Some(target_angle_rad), Some(compliance_rad_per_nm)) => {
                joint.drive = Some(HingeDrive {
                    target_angle_rad,
                    compliance_rad_per_nm,
                });
            }
            (Some(_), None) => {
                return Err(RigidError::BadJointField {
                    name: spec.name.clone(),
                    field: "drive_compliance_rad_per_nm",
                    detail: "a drive target needs its compliance (stiffness = 1/compliance)"
                        .to_string(),
                });
            }
            (None, Some(_)) => {
                return Err(RigidError::BadJointField {
                    name: spec.name.clone(),
                    field: "drive_target_angle_rad",
                    detail: "drive compliance stated without a drive target".to_string(),
                });
            }
            (None, None) => {}
        }
        if let Some(rest_length_m) = spec.rest_length_m {
            if spec.length_limits_m.is_some() {
                return Err(RigidError::BadJointField {
                    name: spec.name.clone(),
                    field: "rest_length_m/length_limits_m",
                    detail: "state an equality rest length or a range, not both".to_string(),
                });
            }
            joint.rest_length_m = rest_length_m;
        }
        if let Some([min, max]) = spec.length_limits_m {
            joint.length_limits_m = Some((min, max));
        }
        if let Some([min, max]) = spec.slide_limits_m {
            joint.slide_limits_m = Some((min, max));
        }
        match (
            spec.slide_drive_target_m,
            spec.slide_drive_compliance_m_per_n,
        ) {
            (Some(target_m), Some(compliance_m_per_n)) => {
                joint.slide_drive = Some(SlideDrive {
                    target_m,
                    compliance_m_per_n,
                });
            }
            (Some(_), None) => {
                return Err(RigidError::BadJointField {
                    name: spec.name.clone(),
                    field: "slide_drive_compliance_m_per_n",
                    detail: "a slide drive target needs its compliance                              (stiffness = 1/compliance)"
                        .to_string(),
                });
            }
            (None, Some(_)) => {
                return Err(RigidError::BadJointField {
                    name: spec.name.clone(),
                    field: "slide_drive_target_m",
                    detail: "slide drive compliance stated without a drive target".to_string(),
                });
            }
            (None, None) => {}
        }
        if let Some(limits) = spec.linear_limits_m {
            joint.linear_limits_m = limits.map(|limit| limit.map(|[min, max]| (min, max)));
        }
        if let Some(limits) = spec.angular_limits_rad {
            joint.angular_limits_rad = limits.map(|limit| limit.map(|[min, max]| (min, max)));
        }
        match (
            spec.linear_drive_target_m,
            spec.linear_drive_compliance_m_per_n,
        ) {
            (Some(target), Some(compliance)) => {
                joint.linear_drive = Some(AxisDrive { target, compliance });
            }
            (Some(_), None) => {
                return Err(RigidError::BadJointField {
                    name: spec.name.clone(),
                    field: "linear_drive_compliance_m_per_n",
                    detail: "a linear drive target needs its compliance                              (stiffness = 1/compliance)"
                        .to_string(),
                });
            }
            (None, Some(_)) => {
                return Err(RigidError::BadJointField {
                    name: spec.name.clone(),
                    field: "linear_drive_target_m",
                    detail: "linear drive compliance stated without a drive target".to_string(),
                });
            }
            (None, None) => {}
        }
        match (
            spec.angular_drive_target_rad,
            spec.angular_drive_compliance_rad_per_nm,
        ) {
            (Some(target), Some(compliance)) => {
                joint.angular_drive = Some(AxisDrive { target, compliance });
            }
            (Some(_), None) => {
                return Err(RigidError::BadJointField {
                    name: spec.name.clone(),
                    field: "angular_drive_compliance_rad_per_nm",
                    detail: "an angular drive target needs its compliance                              (stiffness = 1/compliance)"
                        .to_string(),
                });
            }
            (None, Some(_)) => {
                return Err(RigidError::BadJointField {
                    name: spec.name.clone(),
                    field: "angular_drive_target_rad",
                    detail: "angular drive compliance stated without a drive target".to_string(),
                });
            }
            (None, None) => {}
        }
        joint.friction_force_n = spec.friction_force_n;
        joint.friction_torque_nm = spec.friction_torque_nm;
        joint.plastic_yield_force_n = spec.plastic_yield_force_n;
        joint.plastic_yield_torque_nm = spec.plastic_yield_torque_nm;
        joint.compliance_m_per_n = spec.compliance_m_per_n;
        joint.angular_compliance_rad_per_nm = spec.angular_compliance_rad_per_nm;
        joint.break_force_n = spec.break_force_n;
        joint.break_torque_nm = spec.break_torque_nm;
        // A stated rest length replaces the captured one; keep the
        // reset state in step so a re-run restores the stated rest.
        joint.initial_rest_length_m = joint.rest_length_m;
        joint.validate(bodies)?;
        Ok(joint)
    }

    /// Refuses every joint input that cannot act or cannot mean
    /// what it states. Called at construction, from
    /// `RigidScene::validate`, and so before every substep.
    pub fn validate(&self, bodies: &[RigidBody]) -> Result<(), RigidError> {
        let bad = |field: &'static str, detail: String| RigidError::BadJointField {
            name: self.name.clone(),
            field,
            detail,
        };
        if self.name.trim().is_empty() {
            return Err(RigidError::EmptyJointName);
        }
        if self.a >= bodies.len() || self.b >= bodies.len() {
            return Err(bad(
                "body_a/body_b",
                "body index is outside the scene's bodies".to_string(),
            ));
        }
        if self.a == self.b {
            return Err(RigidError::JointSelf {
                name: self.name.clone(),
                body: bodies[self.a].name.clone(),
            });
        }
        let (body_a, body_b) = (&bodies[self.a], &bodies[self.b]);
        for body in [body_a, body_b] {
            if matches!(body.shape, RigidShape::Plane { .. }) {
                return Err(RigidError::JointPlaneBody {
                    name: self.name.clone(),
                    body: body.name.clone(),
                });
            }
        }
        // A sleeping body counts: it is a dynamic body at rest that
        // can wake (R7), so a jointed island that sleeps whole must
        // not become invalid on the next substep (adversarial cycle
        // 7: step() refused JointNoDynamicBody after a jointed
        // island slept). Only a joint with no body that can ever
        // move under it -- static/kinematic on both ends -- is
        // refused.
        let can_move = |state: BodyState| matches!(state, BodyState::Dynamic | BodyState::Sleeping);
        if !can_move(body_a.state) && !can_move(body_b.state) {
            return Err(RigidError::JointNoDynamicBody {
                name: self.name.clone(),
            });
        }
        if !self.anchor_a_m.is_finite()
            || !self.anchor_b_m.is_finite()
            || self.anchor_a_m.abs().max_element() > MAX_RIGID_JOINT_LENGTH_M
            || self.anchor_b_m.abs().max_element() > MAX_RIGID_JOINT_LENGTH_M
        {
            return Err(bad(
                "anchor_a_m/anchor_b_m",
                format!(
                    "anchor component is non-finite or past {MAX_RIGID_JOINT_LENGTH_M} m: \
                     anchors are body-local points, and at extreme magnitudes the anchor \
                     arithmetic overflows and the joint silently does nothing"
                ),
            ));
        }
        if self.kind.has_axis() {
            for (field, axis, reference) in [
                ("axis_a", self.axis_a, self.ref_a),
                ("axis_b", self.axis_b, self.ref_b),
            ] {
                if !axis.is_finite() || (axis.length() - 1.0).abs() > 1e-9 {
                    return Err(bad(
                        field,
                        format!(
                            "{} axis {axis:?} is not a finite unit direction",
                            self.kind.name()
                        ),
                    ));
                }
                if self.kind == JointKind::Hinge
                    && (!reference.is_finite()
                        || (reference.length() - 1.0).abs() > 1e-9
                        || axis.dot(reference).abs() > 1e-9)
                {
                    return Err(bad(
                        field,
                        "hinge zero-angle reference is not a finite unit direction \
                         perpendicular to the axis"
                            .to_string(),
                    ));
                }
            }
        }
        if !self.rest_relative_rotation.is_finite()
            || self.rest_relative_rotation.length_squared() <= 0.0
        {
            return Err(bad(
                "rest_relative_rotation",
                "captured relative orientation is not a finite quaternion".to_string(),
            ));
        }
        if let Some((min, max)) = self.angle_limits_rad {
            if self.kind != JointKind::Hinge {
                return Err(bad(
                    "angle_limits_rad",
                    format!("a {} joint has no hinge angle", self.kind.name()),
                ));
            }
            if !min.is_finite()
                || !max.is_finite()
                || min > max
                || min < -std::f64::consts::PI
                || max > std::f64::consts::PI
            {
                return Err(bad(
                    "angle_limits_rad",
                    format!(
                        "limits [{min}, {max}] must satisfy -π <= min <= max <= π \
                         (the hinge angle wraps at ±π)"
                    ),
                ));
            }
        }
        if let Some(drive) = self.drive {
            if self.kind != JointKind::Hinge {
                return Err(bad(
                    "drive_target_angle_rad",
                    format!("a {} joint has no hinge drive", self.kind.name()),
                ));
            }
            if !drive.target_angle_rad.is_finite()
                || drive.target_angle_rad.abs() > std::f64::consts::PI
            {
                return Err(bad(
                    "drive_target_angle_rad",
                    format!(
                        "target {} must be finite and within [-π, π]",
                        drive.target_angle_rad
                    ),
                ));
            }
            if !drive.compliance_rad_per_nm.is_finite()
                || drive.compliance_rad_per_nm <= 0.0
                || drive.compliance_rad_per_nm > MAX_RIGID_JOINT_COMPLIANCE
            {
                return Err(bad(
                    "drive_compliance_rad_per_nm",
                    format!(
                        "compliance {} must be positive, finite, and at most \
                         {MAX_RIGID_JOINT_COMPLIANCE} (a drive is a torsional spring, \
                         never a rigid snap; past the cap α/dt² overflows and the drive \
                         silently does nothing)",
                        drive.compliance_rad_per_nm
                    ),
                ));
            }
            if let Some((min, max)) = self.angle_limits_rad {
                if drive.target_angle_rad < min || drive.target_angle_rad > max {
                    return Err(bad(
                        "drive_target_angle_rad",
                        format!(
                            "drive target {} is outside the angle limits [{min}, {max}]: \
                             the drive and the limit would fight forever",
                            drive.target_angle_rad
                        ),
                    ));
                }
            }
        }
        if matches!(self.kind, JointKind::Distance | JointKind::Rope)
            && self.length_limits_m.is_none()
            && (!self.rest_length_m.is_finite()
                || self.rest_length_m <= 0.0
                || self.rest_length_m > MAX_RIGID_JOINT_LENGTH_M)
        {
            return Err(bad(
                "rest_length_m",
                format!(
                    "rest length {} must be positive, finite, and at most \
                     {MAX_RIGID_JOINT_LENGTH_M} m (state rest_length_m if the anchors \
                     start coincident; past the cap the correction arithmetic overflows)",
                    self.rest_length_m
                ),
            ));
        }
        if let Some((min, max)) = self.length_limits_m {
            if self.kind != JointKind::Distance {
                return Err(bad(
                    "length_limits_m",
                    format!("a {} joint has no length range", self.kind.name()),
                ));
            }
            if !min.is_finite()
                || !max.is_finite()
                || min < 0.0
                || min > max
                || max <= 0.0
                || max > MAX_RIGID_JOINT_LENGTH_M
            {
                return Err(bad(
                    "length_limits_m",
                    format!(
                        "limits [{min}, {max}] must satisfy 0 <= min <= max <= \
                         {MAX_RIGID_JOINT_LENGTH_M} m, max > 0"
                    ),
                ));
            }
        }
        for (field, value) in [
            ("compliance_m_per_n", self.compliance_m_per_n),
            (
                "angular_compliance_rad_per_nm",
                self.angular_compliance_rad_per_nm,
            ),
        ] {
            if !value.is_finite() || value < 0.0 || value > MAX_RIGID_JOINT_COMPLIANCE {
                return Err(bad(
                    field,
                    format!(
                        "compliance {value} must be finite, >= 0, and at most \
                         {MAX_RIGID_JOINT_COMPLIANCE} (0 = rigid; past the cap α/dt² \
                         overflows and the joint silently does nothing)"
                    ),
                ));
            }
        }
        if !self.kind.has_angular() && self.angular_compliance_rad_per_nm != 0.0 {
            return Err(bad(
                "angular_compliance_rad_per_nm",
                format!("a {} joint has no angular constraint", self.kind.name()),
            ));
        }
        for (field, value) in [
            ("break_force_n", self.break_force_n),
            ("break_torque_nm", self.break_torque_nm),
        ] {
            if let Some(value) = value {
                if !value.is_finite() || value <= 0.0 {
                    return Err(bad(
                        field,
                        format!("break threshold {value} must be positive and finite"),
                    ));
                }
            }
        }
        if !self.kind.has_angular() && self.break_torque_nm.is_some() {
            return Err(bad(
                "break_torque_nm",
                format!("a {} joint has no angular constraint", self.kind.name()),
            ));
        }
        // Cycle 7 settings, mirroring preflight: a field the kind
        // does not use, inverted/past-cap limits, a drive fighting
        // its limit or a locked axis, friction with no free motion
        // to oppose, and plasticity without the compliance that
        // scales the permanent shift are all refused by name.
        if self.kind != JointKind::Prismatic
            && (self.slide_limits_m.is_some() || self.slide_drive.is_some())
        {
            return Err(bad(
                "slide_limits_m/slide_drive_target_m",
                format!("a {} joint has no slide coordinate", self.kind.name()),
            ));
        }
        if self.kind != JointKind::SixDof
            && (self.linear_limits_m.iter().any(Option::is_some)
                || self.angular_limits_rad.iter().any(Option::is_some)
                || self.linear_drive.is_some()
                || self.angular_drive.is_some())
        {
            return Err(bad(
                "linear_limits_m/angular_limits_rad",
                format!(
                    "a {} joint has no per-axis six-DOF settings",
                    self.kind.name()
                ),
            ));
        }
        if let Some((min, max)) = self.slide_limits_m {
            if !min.is_finite()
                || !max.is_finite()
                || min > max
                || min.abs() > MAX_RIGID_JOINT_LENGTH_M
                || max.abs() > MAX_RIGID_JOINT_LENGTH_M
            {
                return Err(bad(
                    "slide_limits_m",
                    format!(
                        "limits [{min}, {max}] must satisfy min <= max, each within \
                         ±{MAX_RIGID_JOINT_LENGTH_M} m of the construction slide position"
                    ),
                ));
            }
        }
        if let Some(drive) = self.slide_drive {
            if !drive.target_m.is_finite() || drive.target_m.abs() > MAX_RIGID_JOINT_LENGTH_M {
                return Err(bad(
                    "slide_drive_target_m",
                    format!(
                        "target {} must be finite and within \
                         ±{MAX_RIGID_JOINT_LENGTH_M} m",
                        drive.target_m
                    ),
                ));
            }
            if !drive.compliance_m_per_n.is_finite()
                || drive.compliance_m_per_n <= 0.0
                || drive.compliance_m_per_n > MAX_RIGID_JOINT_COMPLIANCE
            {
                return Err(bad(
                    "slide_drive_compliance_m_per_n",
                    format!(
                        "compliance {} must be positive, finite, and at most \
                         {MAX_RIGID_JOINT_COMPLIANCE} (a drive is a spring, never a \
                         rigid snap)",
                        drive.compliance_m_per_n
                    ),
                ));
            }
            if let Some((min, max)) = self.slide_limits_m {
                if drive.target_m < min || drive.target_m > max {
                    return Err(bad(
                        "slide_drive_target_m",
                        format!(
                            "drive target {} is outside the slide limits [{min}, {max}]: \
                             the drive and the end stop would fight forever",
                            drive.target_m
                        ),
                    ));
                }
            }
        }
        for (axis, limit) in self.linear_limits_m.iter().enumerate() {
            if let Some((min, max)) = limit {
                if !min.is_finite()
                    || !max.is_finite()
                    || min > max
                    || min.abs() > MAX_RIGID_JOINT_LENGTH_M
                    || max.abs() > MAX_RIGID_JOINT_LENGTH_M
                {
                    return Err(bad(
                        "linear_limits_m",
                        format!(
                            "axis {axis} limits [{min}, {max}] must satisfy min <= max, \
                             each within ±{MAX_RIGID_JOINT_LENGTH_M} m"
                        ),
                    ));
                }
            }
        }
        for (axis, limit) in self.angular_limits_rad.iter().enumerate() {
            if let Some((min, max)) = limit {
                if !min.is_finite()
                    || !max.is_finite()
                    || min > max
                    || *min < -std::f64::consts::PI
                    || *max > std::f64::consts::PI
                {
                    return Err(bad(
                        "angular_limits_rad",
                        format!(
                            "axis {axis} limits [{min}, {max}] must satisfy \
                             -π <= min <= max <= π"
                        ),
                    ));
                }
            }
        }
        // Per-axis drives: target inside its axis limits, zero on a
        // locked axis, positive compliance.
        for (field, drive, linear) in [
            ("linear_drive_target_m", self.linear_drive, true),
            ("angular_drive_target_rad", self.angular_drive, false),
        ] {
            let Some(drive) = drive else { continue };
            let compliance_field = if linear {
                "linear_drive_compliance_m_per_n"
            } else {
                "angular_drive_compliance_rad_per_nm"
            };
            if !drive.compliance.is_finite()
                || drive.compliance <= 0.0
                || drive.compliance > MAX_RIGID_JOINT_COMPLIANCE
            {
                return Err(bad(
                    compliance_field,
                    format!(
                        "compliance {} must be positive, finite, and at most \
                         {MAX_RIGID_JOINT_COMPLIANCE} (a drive is a spring, never a \
                         rigid snap)",
                        drive.compliance
                    ),
                ));
            }
            for axis in 0..3 {
                let component = drive.target[axis];
                let cap = if linear {
                    MAX_RIGID_JOINT_LENGTH_M
                } else {
                    std::f64::consts::PI
                };
                if !component.is_finite() || component.abs() > cap {
                    return Err(bad(
                        field,
                        format!("axis {axis} target {component} must be finite and within ±{cap}"),
                    ));
                }
                let limit = if linear {
                    self.linear_limits_m[axis]
                } else {
                    self.angular_limits_rad[axis]
                };
                match limit {
                    None if component != 0.0 => {
                        return Err(bad(
                            field,
                            format!(
                                "axis {axis} is locked (no limit range) but the drive \
                                 target is {component}: the drive and the lock would \
                                 fight forever; state a limit range or set the \
                                 component to 0"
                            ),
                        ));
                    }
                    Some((min, max)) if component < min || component > max => {
                        return Err(bad(
                            field,
                            format!(
                                "axis {axis} drive target {component} is outside its \
                                 limits [{min}, {max}]: the drive and the limit would \
                                 fight forever"
                            ),
                        ));
                    }
                    _ => {}
                }
            }
        }
        if !matches!(self.kind, JointKind::Prismatic | JointKind::SixDof)
            && self.friction_force_n.is_some()
        {
            return Err(bad(
                "friction_force_n",
                format!(
                    "a {} joint has no free sliding motion for friction to oppose",
                    self.kind.name()
                ),
            ));
        }
        if !matches!(
            self.kind,
            JointKind::Ball | JointKind::Hinge | JointKind::SixDof
        ) && self.friction_torque_nm.is_some()
        {
            return Err(bad(
                "friction_torque_nm",
                format!(
                    "a {} joint has no free rotating motion for friction to oppose",
                    self.kind.name()
                ),
            ));
        }
        if self.kind == JointKind::SixDof {
            if self.friction_force_n.is_some() && self.linear_limits_m.iter().all(Option::is_none) {
                return Err(bad(
                    "friction_force_n",
                    "every linear axis is locked: friction needs a free sliding axis".to_string(),
                ));
            }
            if self.friction_torque_nm.is_some()
                && self.angular_limits_rad.iter().all(Option::is_none)
            {
                return Err(bad(
                    "friction_torque_nm",
                    "every angular axis is locked: friction needs a free rotating axis".to_string(),
                ));
            }
        }
        for (field, value) in [
            ("friction_force_n", self.friction_force_n),
            ("friction_torque_nm", self.friction_torque_nm),
        ] {
            if let Some(value) = value {
                if !value.is_finite() || value < 0.0 {
                    return Err(bad(
                        field,
                        format!("friction cap {value} must be finite and >= 0"),
                    ));
                }
            }
        }
        if let Some(yield_force) = self.plastic_yield_force_n {
            if !yield_force.is_finite() || yield_force <= 0.0 {
                return Err(bad(
                    "plastic_yield_force_n",
                    format!("yield force {yield_force} must be positive and finite"),
                ));
            }
            if self.compliance_m_per_n <= 0.0 {
                return Err(bad(
                    "plastic_yield_force_n",
                    "plasticity needs a positive compliance_m_per_n: the permanent \
                     shift is the excess force times the elastic compliance"
                        .to_string(),
                ));
            }
        }
        if let Some(yield_torque) = self.plastic_yield_torque_nm {
            if !self.kind.has_angular() {
                return Err(bad(
                    "plastic_yield_torque_nm",
                    format!("a {} joint has no angular constraint", self.kind.name()),
                ));
            }
            if !yield_torque.is_finite() || yield_torque <= 0.0 {
                return Err(bad(
                    "plastic_yield_torque_nm",
                    format!("yield torque {yield_torque} must be positive and finite"),
                ));
            }
            if self.angular_compliance_rad_per_nm <= 0.0 {
                return Err(bad(
                    "plastic_yield_torque_nm",
                    "plasticity needs a positive angular_compliance_rad_per_nm: the \
                     permanent shift is the excess torque times the elastic angular \
                     compliance"
                        .to_string(),
                ));
            }
        }
        if !self.rest_offset_a_m.is_finite()
            || self.rest_offset_a_m.abs().max_element() > MAX_RIGID_JOINT_LENGTH_M
            || !self.plastic_angle_offset_rad.is_finite()
        {
            return Err(bad(
                "rest_offset_a_m",
                "rest offset / plastic angle offset is non-finite or past the joint \
                 length cap"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// World anchor points `(on A, on B)` at the bodies' current pose.
    pub fn anchor_world_points(&self, bodies: &[RigidBody]) -> (DVec3, DVec3) {
        (
            anchor_world(&bodies[self.a], self.anchor_a_m),
            anchor_world(&bodies[self.b], self.anchor_b_m),
        )
    }

    /// Current hinge angle [rad] from the construction pose, in
    /// (-π, π]. `None` for non-hinge kinds.
    pub fn hinge_angle_rad(&self, bodies: &[RigidBody]) -> Option<f64> {
        if self.kind != JointKind::Hinge {
            return None;
        }
        let (body_a, body_b) = (&bodies[self.a], &bodies[self.b]);
        let axis_w = body_a.rotation * self.axis_a;
        let u = body_a.rotation * self.ref_a;
        let v = body_b.rotation * self.ref_b;
        // Measured from the (possibly plastically shifted) zero.
        Some(u.cross(v).dot(axis_w).atan2(u.dot(v)) - self.plastic_angle_offset_rad)
    }

    /// Constraint error at the current pose, `(linear_m,
    /// angular_rad)`: how far the joint is from satisfied before
    /// any solve. The run path warns when a scene starts with a
    /// large error, because projecting it out injects energy the
    /// initial conditions do not contain (the joint analogue of
    /// the deep-overlap contact warning).
    pub fn constraint_error(&self, bodies: &[RigidBody]) -> (f64, f64) {
        let (pa, pb) = self.anchor_world_points(bodies);
        let separation = (pb - pa).length();
        let linear = match self.kind {
            JointKind::Ball | JointKind::Hinge | JointKind::Fixed => {
                (pb - pa - bodies[self.a].rotation * self.rest_offset_a_m).length()
            }
            JointKind::Distance => match self.length_limits_m {
                Some((min, max)) => (min - separation).max(separation - max).max(0.0),
                None => (separation - self.rest_length_m).abs(),
            },
            JointKind::Rope => (separation - self.rest_length_m).max(0.0),
            JointKind::Prismatic => {
                let axis_w = bodies[self.a].rotation * self.axis_a;
                let d = pb - pa - bodies[self.a].rotation * self.rest_offset_a_m;
                let slide = d.dot(axis_w);
                let perp = (d - axis_w * slide).length();
                let slide_excess = match self.slide_limits_m {
                    Some((min, max)) => (min - slide).max(slide - max).max(0.0),
                    None => 0.0,
                };
                perp.max(slide_excess)
            }
            JointKind::SixDof => {
                let d_local = bodies[self.a].rotation.inverse()
                    * (pb - pa - bodies[self.a].rotation * self.rest_offset_a_m);
                (0..3)
                    .map(|axis| match self.linear_limits_m[axis] {
                        Some((min, max)) => (min - d_local[axis]).max(d_local[axis] - max).max(0.0),
                        None => d_local[axis].abs(),
                    })
                    .fold(0.0_f64, f64::max)
            }
        };
        let angular = match self.kind {
            JointKind::SixDof => {
                let c_local = bodies[self.a].rotation.inverse() * self.angular_error(bodies);
                (0..3)
                    .map(|axis| match self.angular_limits_rad[axis] {
                        Some((min, max)) => (min - c_local[axis]).max(c_local[axis] - max).max(0.0),
                        None => c_local[axis].abs(),
                    })
                    .fold(0.0_f64, f64::max)
            }
            kind if kind.has_angular() => self.angular_error(bodies).length(),
            _ => 0.0,
        };
        (linear, angular)
    }

    /// Current prismatic slide coordinate [m] from the construction
    /// pose. `None` for non-prismatic kinds.
    pub fn slide_coordinate_m(&self, bodies: &[RigidBody]) -> Option<f64> {
        if self.kind != JointKind::Prismatic {
            return None;
        }
        let (pa, pb) = self.anchor_world_points(bodies);
        let axis_w = bodies[self.a].rotation * self.axis_a;
        Some((pb - pa - bodies[self.a].rotation * self.rest_offset_a_m).dot(axis_w))
    }

    /// Whether any drive (hinge/slide/per-axis) is stated. A driven
    /// joint is an actuator: its island must not sleep.
    pub fn has_drive(&self) -> bool {
        self.drive.is_some()
            || self.slide_drive.is_some()
            || self.linear_drive.is_some()
            || self.angular_drive.is_some()
    }

    /// Accumulated permanent (plastic) linear deformation [m]:
    /// rest-offset shift plus rest-length shift magnitudes.
    pub fn plastic_offset_m(&self) -> f64 {
        (self.rest_offset_a_m - self.initial_rest_offset_a_m).length()
            + (self.rest_length_m - self.initial_rest_length_m).abs()
    }

    /// Restores the construction rest state and clears break /
    /// plastic runtime state, so re-running a scene object is
    /// deterministic. Called by `RigidSolver::run`.
    pub fn reset_runtime(&mut self) {
        self.broken = false;
        self.last_force_n = 0.0;
        self.last_torque_nm = 0.0;
        self.rest_offset_a_m = self.initial_rest_offset_a_m;
        self.rest_length_m = self.initial_rest_length_m;
        self.rest_relative_rotation = self.initial_rest_relative_rotation;
        self.plastic_angle_offset_rad = 0.0;
    }

    // --- R9 snapshot access (crate-internal; see `snapshot`) ---
    /// Construction rest state (scene identity for the snapshot
    /// fingerprint; the live rest state may have shifted
    /// plastically, the initial state never does).
    pub(crate) fn initial_rest_state(&self) -> (DVec3, f64, DQuat) {
        (
            self.initial_rest_offset_a_m,
            self.initial_rest_length_m,
            self.initial_rest_relative_rotation,
        )
    }

    pub(crate) fn runtime_state(&self) -> JointRuntimeState {
        JointRuntimeState {
            broken: self.broken,
            last_force_n: self.last_force_n,
            last_torque_nm: self.last_torque_nm,
            rest_offset_a_m: self.rest_offset_a_m,
            rest_length_m: self.rest_length_m,
            rest_relative_rotation: self.rest_relative_rotation,
            plastic_angle_offset_rad: self.plastic_angle_offset_rad,
            lambda_linear: self.lambda_linear,
            lambda_angular: self.lambda_angular,
            lambda_scalar: self.lambda_scalar,
            lambda_limit: self.lambda_limit,
            lambda_drive: self.lambda_drive,
            lambda_perp: self.lambda_perp,
            lambda_slide: self.lambda_slide,
            lambda_slide_drive: self.lambda_slide_drive,
            lambda_linear_axes: self.lambda_linear_axes,
            lambda_linear_drive_axes: self.lambda_linear_drive_axes,
            lambda_angular_axes: self.lambda_angular_axes,
            lambda_angular_drive_axes: self.lambda_angular_drive_axes,
        }
    }

    pub(crate) fn restore_runtime_state(&mut self, state: JointRuntimeState) {
        self.broken = state.broken;
        self.last_force_n = state.last_force_n;
        self.last_torque_nm = state.last_torque_nm;
        self.rest_offset_a_m = state.rest_offset_a_m;
        self.rest_length_m = state.rest_length_m;
        self.rest_relative_rotation = state.rest_relative_rotation;
        self.plastic_angle_offset_rad = state.plastic_angle_offset_rad;
        self.lambda_linear = state.lambda_linear;
        self.lambda_angular = state.lambda_angular;
        self.lambda_scalar = state.lambda_scalar;
        self.lambda_limit = state.lambda_limit;
        self.lambda_drive = state.lambda_drive;
        self.lambda_perp = state.lambda_perp;
        self.lambda_slide = state.lambda_slide;
        self.lambda_slide_drive = state.lambda_slide_drive;
        self.lambda_linear_axes = state.lambda_linear_axes;
        self.lambda_linear_drive_axes = state.lambda_linear_drive_axes;
        self.lambda_angular_axes = state.lambda_angular_axes;
        self.lambda_angular_drive_axes = state.lambda_angular_drive_axes;
    }

    /// Resets the per-substep XPBD multipliers. Called once per
    /// substep before the position iterations.
    pub fn begin_substep(&mut self) {
        self.lambda_linear = DVec3::ZERO;
        self.lambda_angular = DVec3::ZERO;
        self.lambda_scalar = 0.0;
        self.lambda_limit = 0.0;
        self.lambda_drive = 0.0;
        self.lambda_perp = [0.0; 2];
        self.lambda_slide = 0.0;
        self.lambda_slide_drive = 0.0;
        self.lambda_linear_axes = [0.0; 3];
        self.lambda_linear_drive_axes = [0.0; 3];
        self.lambda_angular_axes = [0.0; 3];
        self.lambda_angular_drive_axes = [0.0; 3];
    }

    /// One Gauss–Seidel projection pass of this joint (called once
    /// per position iteration). A broken joint does nothing.
    pub fn solve(&mut self, bodies: &mut [RigidBody], dt_s: f64) {
        if self.broken {
            return;
        }
        match self.kind {
            JointKind::Ball => self.solve_anchor(bodies, dt_s),
            JointKind::Hinge => {
                self.solve_anchor(bodies, dt_s);
                self.solve_angular(bodies, dt_s, true);
                self.solve_hinge_limit(bodies, dt_s);
                self.solve_hinge_drive(bodies, dt_s);
            }
            JointKind::Fixed => {
                self.solve_anchor(bodies, dt_s);
                self.solve_angular(bodies, dt_s, false);
            }
            JointKind::Distance | JointKind::Rope => self.solve_length(bodies, dt_s),
            JointKind::Prismatic => self.solve_prismatic(bodies, dt_s),
            JointKind::SixDof => self.solve_six_dof(bodies, dt_s),
        }
    }

    /// Measures the substep's constraint force/torque
    /// (`|λ| / dt²`) and breaks the joint if a stated threshold is
    /// exceeded. Returns true exactly on the substep it breaks.
    /// The break takes effect from the next substep; the current
    /// substep was already solved with the joint intact.
    pub fn finish_substep(&mut self, bodies: &[RigidBody], dt_s: f64) -> bool {
        if self.broken {
            self.last_force_n = 0.0;
            self.last_torque_nm = 0.0;
            return false;
        }
        let inv_dt2 = 1.0 / (dt_s * dt_s);
        self.last_force_n = match self.kind {
            JointKind::Distance | JointKind::Rope => self.lambda_scalar.abs() * inv_dt2,
            _ => self.lambda_linear.length() * inv_dt2,
        };
        let mut torque_lambda = self.lambda_angular;
        if self.kind == JointKind::Hinge {
            let axis_w = bodies[self.a].rotation * self.axis_a;
            torque_lambda += axis_w * (self.lambda_limit + self.lambda_drive);
        }
        self.last_torque_nm = torque_lambda.length() * inv_dt2;
        self.apply_plasticity(bodies, inv_dt2);
        let force_broke = self
            .break_force_n
            .is_some_and(|threshold| self.last_force_n > threshold);
        let torque_broke = self
            .break_torque_nm
            .is_some_and(|threshold| self.last_torque_nm > threshold);
        if force_broke || torque_broke {
            self.broken = true;
            return true;
        }
        false
    }

    /// Anchor-coincidence constraint `C = p_b - p_a` (ball, hinge,
    /// fixed), the 3-vector XPBD projection of Müller et al.
    fn solve_anchor(&mut self, bodies: &mut [RigidBody], dt_s: f64) {
        let (pa, pb) = self.anchor_world_points(bodies);
        // Zero rest offset for an un-yielded ball/hinge/fixed, so
        // pre-cycle-7 scenes solve bit-identically.
        let c = pb - pa - bodies[self.a].rotation * self.rest_offset_a_m;
        let ra = pa - bodies[self.a].position_m;
        let rb = pb - bodies[self.b].position_m;
        let alpha_tilde = self.compliance_m_per_n / (dt_s * dt_s);
        let k = anchor_mass_matrix(&bodies[self.a], ra)
            + anchor_mass_matrix(&bodies[self.b], rb)
            + DMat3::from_diagonal(DVec3::splat(alpha_tilde));
        let rhs = -(c + self.lambda_linear * alpha_tilde);
        let delta_lambda = k.inverse() * rhs;
        if !delta_lambda.is_finite() {
            return;
        }
        self.lambda_linear += delta_lambda;
        let dpos_a = -delta_lambda * inv_mass(&bodies[self.a]);
        let dtheta_a = -inv_inertia_world(&bodies[self.a], ra.cross(delta_lambda));
        let dpos_b = delta_lambda * inv_mass(&bodies[self.b]);
        let dtheta_b = inv_inertia_world(&bodies[self.b], rb.cross(delta_lambda));
        apply_correction(&mut bodies[self.a], dpos_a, dtheta_a, dt_s);
        apply_correction(&mut bodies[self.b], dpos_b, dtheta_b, dt_s);
    }

    /// Orientation constraint: the rotation-vector error against
    /// the captured relative orientation, full for `Fixed` and
    /// with the hinge-axis component removed for `Hinge` (rotation
    /// about the axis stays free).
    fn solve_angular(&mut self, bodies: &mut [RigidBody], dt_s: f64, hinge: bool) {
        let mut c = self.angular_error(bodies);
        let axis_w = bodies[self.a].rotation * self.axis_a;
        if hinge {
            c -= axis_w * c.dot(axis_w);
        }
        let alpha_tilde = self.angular_compliance_rad_per_nm / (dt_s * dt_s);
        let k = inv_inertia_matrix(&bodies[self.a])
            + inv_inertia_matrix(&bodies[self.b])
            + DMat3::from_diagonal(DVec3::splat(alpha_tilde));
        let rhs = -(c + self.lambda_angular * alpha_tilde);
        let mut delta_lambda = k.inverse() * rhs;
        if hinge {
            // The correction must not fight free hinge rotation:
            // keep only the component perpendicular to the axis.
            delta_lambda -= axis_w * delta_lambda.dot(axis_w);
        }
        if !delta_lambda.is_finite() {
            return;
        }
        self.lambda_angular += delta_lambda;
        let dtheta_a = -inv_inertia_world(&bodies[self.a], delta_lambda);
        let dtheta_b = inv_inertia_world(&bodies[self.b], delta_lambda);
        apply_correction(&mut bodies[self.a], DVec3::ZERO, dtheta_a, dt_s);
        apply_correction(&mut bodies[self.b], DVec3::ZERO, dtheta_b, dt_s);
    }

    /// Rotation-vector error `rotvec(q_rel * q_rest⁻¹)`: rotating
    /// B by `-C` (and A by `+C`, split by inverse inertia) restores
    /// the captured relative orientation.
    fn angular_error(&self, bodies: &[RigidBody]) -> DVec3 {
        let q_rel = bodies[self.b].rotation * bodies[self.a].rotation.inverse();
        rotation_vector(q_rel * self.rest_relative_rotation.inverse())
    }

    fn solve_hinge_limit(&mut self, bodies: &mut [RigidBody], dt_s: f64) {
        let Some((min, max)) = self.angle_limits_rad else {
            return;
        };
        let Some(angle) = self.hinge_angle_rad(bodies) else {
            return;
        };
        let c = if angle < min {
            angle - min
        } else if angle > max {
            angle - max
        } else {
            self.lambda_limit = 0.0;
            return;
        };
        let alpha_tilde = self.angular_compliance_rad_per_nm / (dt_s * dt_s);
        self.solve_hinge_scalar(bodies, dt_s, c, alpha_tilde, ScalarLambda::Limit);
    }

    fn solve_hinge_drive(&mut self, bodies: &mut [RigidBody], dt_s: f64) {
        let Some(drive) = self.drive else {
            return;
        };
        let Some(angle) = self.hinge_angle_rad(bodies) else {
            return;
        };
        // Shortest wrapped error to the target.
        let error = angle - drive.target_angle_rad;
        let c = error.sin().atan2(error.cos());
        let alpha_tilde = drive.compliance_rad_per_nm / (dt_s * dt_s);
        self.solve_hinge_scalar(bodies, dt_s, c, alpha_tilde, ScalarLambda::Drive);
    }

    /// Scalar angular constraint about the hinge axis:
    /// `Δλ = -(C + α̃λ) / (axisᵀ(I_a⁻¹ + I_b⁻¹)axis + α̃)`.
    fn solve_hinge_scalar(
        &mut self,
        bodies: &mut [RigidBody],
        dt_s: f64,
        c: f64,
        alpha_tilde: f64,
        which: ScalarLambda,
    ) {
        let axis_w = bodies[self.a].rotation * self.axis_a;
        let w = axis_w.dot(
            inv_inertia_world(&bodies[self.a], axis_w) + inv_inertia_world(&bodies[self.b], axis_w),
        );
        let lambda = match which {
            ScalarLambda::Limit => &mut self.lambda_limit,
            ScalarLambda::Drive => &mut self.lambda_drive,
        };
        let delta_lambda = -(c + alpha_tilde * *lambda) / (w + alpha_tilde);
        if !delta_lambda.is_finite() {
            return;
        }
        *lambda += delta_lambda;
        let torque_lambda = axis_w * delta_lambda;
        let dtheta_a = -inv_inertia_world(&bodies[self.a], torque_lambda);
        let dtheta_b = inv_inertia_world(&bodies[self.b], torque_lambda);
        apply_correction(&mut bodies[self.a], DVec3::ZERO, dtheta_a, dt_s);
        apply_correction(&mut bodies[self.b], DVec3::ZERO, dtheta_b, dt_s);
    }

    /// Plastic rest-state shift (cycle 7): past the stated yield
    /// force/torque, the rest state permanently moves by the excess
    /// times the elastic compliance, so the elastic deflection caps
    /// at yield and the excess deformation does not spring back.
    /// Hinge angular plasticity reads the hinge-axis torque (limit
    /// + drive), not the perpendicular alignment torque.
    fn apply_plasticity(&mut self, bodies: &[RigidBody], inv_dt2: f64) {
        if let Some(yield_force) = self.plastic_yield_force_n {
            if self.last_force_n > yield_force {
                let excess_m = (self.last_force_n - yield_force) * self.compliance_m_per_n;
                match self.kind {
                    JointKind::Distance | JointKind::Rope => {
                        // λ is anti-parallel to the stretch: a stretched
                        // joint (λ < 0) permanently lengthens.
                        self.rest_length_m += -self.lambda_scalar.signum() * excess_m;
                    }
                    _ => {
                        let lambda_len = self.lambda_linear.length();
                        if lambda_len > 0.0 {
                            // Rest offset moves toward the current anchor
                            // offset: -λ̂ is the constraint-error direction.
                            let shift_world = -self.lambda_linear / lambda_len * excess_m;
                            self.rest_offset_a_m += bodies[self.a].rotation.inverse() * shift_world;
                        }
                    }
                }
            }
        }
        if let Some(yield_torque) = self.plastic_yield_torque_nm {
            if self.kind == JointKind::Hinge {
                let axis_lambda = self.lambda_limit + self.lambda_drive;
                let axis_torque = axis_lambda.abs() * inv_dt2;
                if axis_torque > yield_torque {
                    let excess_rad =
                        (axis_torque - yield_torque) * self.angular_compliance_rad_per_nm;
                    self.plastic_angle_offset_rad += -axis_lambda.signum() * excess_rad;
                }
            } else if self.last_torque_nm > yield_torque {
                let excess_rad =
                    (self.last_torque_nm - yield_torque) * self.angular_compliance_rad_per_nm;
                let lambda_len = self.lambda_angular.length();
                if lambda_len > 0.0 {
                    let shift = -self.lambda_angular / lambda_len * excess_rad;
                    let angle = shift.length();
                    if angle > 0.0 {
                        let delta = DQuat::from_axis_angle(shift / angle, angle);
                        self.rest_relative_rotation =
                            (delta * self.rest_relative_rotation).normalize();
                    }
                }
            }
        }
    }

    /// Coulomb joint friction (cycle 7), applied at velocity level
    /// once per substep before positions integrate (the evolution
    /// calls it after the manifold velocity solve). On each free
    /// axis the impulse that would stop the relative motion is
    /// clamped to the stated cap times dt: stick when the cap can
    /// stop it, analytic Coulomb decay when it cannot. A broken
    /// joint has no friction.
    pub fn apply_friction(&self, bodies: &mut [RigidBody], dt_s: f64) {
        if self.broken {
            return;
        }
        let (pa, pb) = self.anchor_world_points(bodies);
        let ra = pa - bodies[self.a].position_m;
        let rb = pb - bodies[self.b].position_m;
        if let Some(cap_n) = self.friction_force_n {
            let axes: Vec<DVec3> = match self.kind {
                JointKind::Prismatic => vec![bodies[self.a].rotation * self.axis_a],
                JointKind::SixDof => (0..3)
                    .filter(|&axis| self.linear_limits_m[axis].is_some())
                    .map(|axis| bodies[self.a].rotation * axis_vector(axis))
                    .collect(),
                _ => Vec::new(),
            };
            for axis_w in axes {
                let va = bodies[self.a].velocity_at(ra);
                let vb = bodies[self.b].velocity_at(rb);
                let v_rel = (vb - va).dot(axis_w);
                let w = generalized_inv_mass(&bodies[self.a], ra, axis_w)
                    + generalized_inv_mass(&bodies[self.b], rb, axis_w);
                if w <= 0.0 || !w.is_finite() {
                    continue;
                }
                let impulse = (-v_rel / w).clamp(-cap_n * dt_s, cap_n * dt_s);
                if impulse.is_finite() && impulse != 0.0 {
                    apply_impulse(&mut bodies[self.a], -axis_w * impulse, ra);
                    apply_impulse(&mut bodies[self.b], axis_w * impulse, rb);
                }
            }
        }
        if let Some(cap_nm) = self.friction_torque_nm {
            match self.kind {
                JointKind::Hinge => {
                    let axis_w = bodies[self.a].rotation * self.axis_a;
                    self.friction_torque_axis(bodies, axis_w, cap_nm, dt_s);
                }
                JointKind::SixDof => {
                    for axis in 0..3 {
                        if self.angular_limits_rad[axis].is_some() {
                            let axis_w = bodies[self.a].rotation * axis_vector(axis);
                            self.friction_torque_axis(bodies, axis_w, cap_nm, dt_s);
                        }
                    }
                }
                JointKind::Ball => {
                    // Vector Coulomb friction on the relative spin:
                    // the stopping torque impulse through the summed
                    // inverse inertia, magnitude-capped.
                    let omega_rel = bodies[self.b].angular_velocity_rad_s
                        - bodies[self.a].angular_velocity_rad_s;
                    let m =
                        inv_inertia_matrix(&bodies[self.a]) + inv_inertia_matrix(&bodies[self.b]);
                    let mut delta_lambda = -(m.inverse() * omega_rel);
                    if !delta_lambda.is_finite() {
                        return;
                    }
                    let cap = cap_nm * dt_s;
                    let len = delta_lambda.length();
                    if len > cap && len > 0.0 {
                        delta_lambda *= cap / len;
                    }
                    apply_torque_impulse(&mut bodies[self.a], -delta_lambda);
                    apply_torque_impulse(&mut bodies[self.b], delta_lambda);
                }
                _ => {}
            }
        }
    }

    fn friction_torque_axis(
        &self,
        bodies: &mut [RigidBody],
        axis_w: DVec3,
        cap_nm: f64,
        dt_s: f64,
    ) {
        let omega_rel = (bodies[self.b].angular_velocity_rad_s
            - bodies[self.a].angular_velocity_rad_s)
            .dot(axis_w);
        let w = axis_w.dot(
            inv_inertia_world(&bodies[self.a], axis_w) + inv_inertia_world(&bodies[self.b], axis_w),
        );
        if w <= 0.0 || !w.is_finite() {
            return;
        }
        let impulse = (-omega_rel / w).clamp(-cap_nm * dt_s, cap_nm * dt_s);
        if impulse.is_finite() && impulse != 0.0 {
            apply_torque_impulse(&mut bodies[self.a], -axis_w * impulse);
            apply_torque_impulse(&mut bodies[self.b], axis_w * impulse);
        }
    }

    /// Scalar anchor constraint along `direction`: `C` is the
    /// signed offset error along it. Returns Δλ so callers can
    /// accumulate the vector λ the force measurement reads.
    fn solve_anchor_scalar(
        &self,
        bodies: &mut [RigidBody],
        dt_s: f64,
        direction: DVec3,
        c: f64,
        alpha_tilde: f64,
        lambda: &mut f64,
    ) -> f64 {
        let (pa, pb) = self.anchor_world_points(bodies);
        let ra = pa - bodies[self.a].position_m;
        let rb = pb - bodies[self.b].position_m;
        let w = generalized_inv_mass(&bodies[self.a], ra, direction)
            + generalized_inv_mass(&bodies[self.b], rb, direction);
        let delta_lambda = -(c + alpha_tilde * *lambda) / (w + alpha_tilde);
        if !delta_lambda.is_finite() {
            return 0.0;
        }
        *lambda += delta_lambda;
        let impulse = direction * delta_lambda;
        let dpos_a = -impulse * inv_mass(&bodies[self.a]);
        let dtheta_a = -inv_inertia_world(&bodies[self.a], ra.cross(impulse));
        let dpos_b = impulse * inv_mass(&bodies[self.b]);
        let dtheta_b = inv_inertia_world(&bodies[self.b], rb.cross(impulse));
        apply_correction(&mut bodies[self.a], dpos_a, dtheta_a, dt_s);
        apply_correction(&mut bodies[self.b], dpos_b, dtheta_b, dt_s);
        delta_lambda
    }

    /// Scalar angular constraint about `axis_w` with signed error
    /// `c`. Returns Δλ (see `solve_anchor_scalar`).
    fn solve_angular_scalar(
        &self,
        bodies: &mut [RigidBody],
        dt_s: f64,
        axis_w: DVec3,
        c: f64,
        alpha_tilde: f64,
        lambda: &mut f64,
    ) -> f64 {
        let w = axis_w.dot(
            inv_inertia_world(&bodies[self.a], axis_w) + inv_inertia_world(&bodies[self.b], axis_w),
        );
        let delta_lambda = -(c + alpha_tilde * *lambda) / (w + alpha_tilde);
        if !delta_lambda.is_finite() {
            return 0.0;
        }
        *lambda += delta_lambda;
        let torque_lambda = axis_w * delta_lambda;
        let dtheta_a = -inv_inertia_world(&bodies[self.a], torque_lambda);
        let dtheta_b = inv_inertia_world(&bodies[self.b], torque_lambda);
        apply_correction(&mut bodies[self.a], DVec3::ZERO, dtheta_a, dt_s);
        apply_correction(&mut bodies[self.b], DVec3::ZERO, dtheta_b, dt_s);
        delta_lambda
    }

    /// Relative anchor offset from rest, in body A's frame.
    fn offset_local(&self, bodies: &[RigidBody]) -> DVec3 {
        let (pa, pb) = self.anchor_world_points(bodies);
        bodies[self.a].rotation.inverse()
            * (pb - pa - bodies[self.a].rotation * self.rest_offset_a_m)
    }

    /// Prismatic (slider) projection: perpendicular anchor offset
    /// locked (two scalar constraints), orientation locked, slide
    /// coordinate free inside its limits with an optional drive.
    fn solve_prismatic(&mut self, bodies: &mut [RigidBody], dt_s: f64) {
        let alpha_tilde = self.compliance_m_per_n / (dt_s * dt_s);
        // Deterministic perpendicular basis in body A's frame.
        let perp_a = perpendicular(self.axis_a);
        let perp_b = self.axis_a.cross(perp_a);
        for (slot, local) in [(0usize, perp_a), (1usize, perp_b)] {
            let direction = bodies[self.a].rotation * local;
            let c = self.offset_local(bodies).dot(local);
            let mut lambda = self.lambda_perp[slot];
            let delta =
                self.solve_anchor_scalar(bodies, dt_s, direction, c, alpha_tilde, &mut lambda);
            self.lambda_perp[slot] = lambda;
            self.lambda_linear += direction * delta;
        }
        self.solve_angular(bodies, dt_s, false);
        let axis_w = bodies[self.a].rotation * self.axis_a;
        if let Some((min, max)) = self.slide_limits_m {
            let slide = self.offset_local(bodies).dot(self.axis_a);
            if slide < min || slide > max {
                let c = slide - slide.clamp(min, max);
                let mut lambda = self.lambda_slide;
                let delta =
                    self.solve_anchor_scalar(bodies, dt_s, axis_w, c, alpha_tilde, &mut lambda);
                self.lambda_slide = lambda;
                self.lambda_linear += axis_w * delta;
            } else {
                self.lambda_slide = 0.0;
            }
        }
        if let Some(drive) = self.slide_drive {
            let slide = self.offset_local(bodies).dot(self.axis_a);
            let c = slide - drive.target_m;
            let drive_alpha_tilde = drive.compliance_m_per_n / (dt_s * dt_s);
            let mut lambda = self.lambda_slide_drive;
            let delta =
                self.solve_anchor_scalar(bodies, dt_s, axis_w, c, drive_alpha_tilde, &mut lambda);
            self.lambda_slide_drive = lambda;
            self.lambda_linear += axis_w * delta;
        }
    }

    /// General per-axis 6-DOF projection: each linear/angular axis
    /// of body A's frame is locked (no limit range) or constrained
    /// at its range ends, with optional per-axis drives on the free
    /// axes. See the module docs for the frame convention and the
    /// neglected frame-rotation Jacobian term.
    fn solve_six_dof(&mut self, bodies: &mut [RigidBody], dt_s: f64) {
        let alpha_tilde = self.compliance_m_per_n / (dt_s * dt_s);
        for axis in 0..3 {
            let direction = bodies[self.a].rotation * axis_vector(axis);
            let offset = self.offset_local(bodies)[axis];
            let c = match self.linear_limits_m[axis] {
                Some((min, max)) => {
                    if offset < min || offset > max {
                        offset - offset.clamp(min, max)
                    } else {
                        self.lambda_linear_axes[axis] = 0.0;
                        continue;
                    }
                }
                None => offset,
            };
            let mut lambda = self.lambda_linear_axes[axis];
            let delta =
                self.solve_anchor_scalar(bodies, dt_s, direction, c, alpha_tilde, &mut lambda);
            self.lambda_linear_axes[axis] = lambda;
            self.lambda_linear += direction * delta;
        }
        if let Some(drive) = self.linear_drive {
            let drive_alpha_tilde = drive.compliance / (dt_s * dt_s);
            for axis in 0..3 {
                if self.linear_limits_m[axis].is_none() {
                    continue;
                }
                let direction = bodies[self.a].rotation * axis_vector(axis);
                let c = self.offset_local(bodies)[axis] - drive.target[axis];
                let mut lambda = self.lambda_linear_drive_axes[axis];
                let delta = self.solve_anchor_scalar(
                    bodies,
                    dt_s,
                    direction,
                    c,
                    drive_alpha_tilde,
                    &mut lambda,
                );
                self.lambda_linear_drive_axes[axis] = lambda;
                self.lambda_linear += direction * delta;
            }
        }
        let angular_alpha_tilde = self.angular_compliance_rad_per_nm / (dt_s * dt_s);
        for axis in 0..3 {
            let direction = bodies[self.a].rotation * axis_vector(axis);
            let error = (bodies[self.a].rotation.inverse() * self.angular_error(bodies))[axis];
            let c = match self.angular_limits_rad[axis] {
                Some((min, max)) => {
                    if error < min || error > max {
                        error - error.clamp(min, max)
                    } else {
                        self.lambda_angular_axes[axis] = 0.0;
                        continue;
                    }
                }
                None => error,
            };
            let mut lambda = self.lambda_angular_axes[axis];
            let delta = self.solve_angular_scalar(
                bodies,
                dt_s,
                direction,
                c,
                angular_alpha_tilde,
                &mut lambda,
            );
            self.lambda_angular_axes[axis] = lambda;
            self.lambda_angular += direction * delta;
        }
        if let Some(drive) = self.angular_drive {
            let drive_alpha_tilde = drive.compliance / (dt_s * dt_s);
            for axis in 0..3 {
                if self.angular_limits_rad[axis].is_none() {
                    continue;
                }
                let direction = bodies[self.a].rotation * axis_vector(axis);
                let error = (bodies[self.a].rotation.inverse() * self.angular_error(bodies))[axis];
                let c = error - drive.target[axis];
                let mut lambda = self.lambda_angular_drive_axes[axis];
                let delta = self.solve_angular_scalar(
                    bodies,
                    dt_s,
                    direction,
                    c,
                    drive_alpha_tilde,
                    &mut lambda,
                );
                self.lambda_angular_drive_axes[axis] = lambda;
                self.lambda_angular += direction * delta;
            }
        }
    }

    /// Scalar separation constraint for `Distance` (equality or
    /// range) and `Rope` (maximum only, slack below).
    fn solve_length(&mut self, bodies: &mut [RigidBody], dt_s: f64) {
        let (pa, pb) = self.anchor_world_points(bodies);
        let delta = pb - pa;
        let separation = delta.length();
        let c = match self.kind {
            JointKind::Rope => {
                if separation <= self.rest_length_m {
                    self.lambda_scalar = 0.0;
                    return;
                }
                separation - self.rest_length_m
            }
            _ => match self.length_limits_m {
                Some((min, max)) => {
                    if separation > max {
                        separation - max
                    } else if separation < min {
                        separation - min
                    } else {
                        self.lambda_scalar = 0.0;
                        return;
                    }
                }
                None => separation - self.rest_length_m,
            },
        };
        // Direction from A's anchor to B's; coincident anchors have
        // no separation direction, so fall back to the centre line,
        // then +Y — deterministic, never NaN.
        let n = if separation > 1e-12 {
            delta / separation
        } else {
            let centre = bodies[self.b].position_m - bodies[self.a].position_m;
            if centre.length() > 1e-12 {
                centre.normalize()
            } else {
                DVec3::Y
            }
        };
        let ra = pa - bodies[self.a].position_m;
        let rb = pb - bodies[self.b].position_m;
        let w = generalized_inv_mass(&bodies[self.a], ra, n)
            + generalized_inv_mass(&bodies[self.b], rb, n);
        let alpha_tilde = self.compliance_m_per_n / (dt_s * dt_s);
        let delta_lambda = -(c + alpha_tilde * self.lambda_scalar) / (w + alpha_tilde);
        if !delta_lambda.is_finite() {
            return;
        }
        self.lambda_scalar += delta_lambda;
        let impulse = n * delta_lambda;
        let dpos_a = -impulse * inv_mass(&bodies[self.a]);
        let dtheta_a = -inv_inertia_world(&bodies[self.a], ra.cross(impulse));
        let dpos_b = impulse * inv_mass(&bodies[self.b]);
        let dtheta_b = inv_inertia_world(&bodies[self.b], rb.cross(impulse));
        apply_correction(&mut bodies[self.a], dpos_a, dtheta_a, dt_s);
        apply_correction(&mut bodies[self.b], dpos_b, dtheta_b, dt_s);
    }
}

enum ScalarLambda {
    Limit,
    Drive,
}

fn anchor_world(body: &RigidBody, anchor_local_m: DVec3) -> DVec3 {
    body.position_m + body.rotation * anchor_local_m
}

/// Scale-free unit direction: `[0, 0, 1e300]` is a fine axis whose
/// squared length overflows f64, so normalize by the largest
/// component first (the plane-normal check's lesson).
fn unit_direction(name: &str, field: &'static str, value: DVec3) -> Result<DVec3, RigidError> {
    let max_abs = value.x.abs().max(value.y.abs()).max(value.z.abs());
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return Err(RigidError::BadJointField {
            name: name.to_string(),
            field,
            detail: format!("direction {value:?} is not a non-zero finite vector"),
        });
    }
    Ok((value / max_abs).normalize())
}

/// Deterministic unit vector perpendicular to `axis`: cross with
/// the least-aligned coordinate axis.
fn perpendicular(axis: DVec3) -> DVec3 {
    let helper = if axis.x.abs() <= axis.y.abs() && axis.x.abs() <= axis.z.abs() {
        DVec3::X
    } else if axis.y.abs() <= axis.z.abs() {
        DVec3::Y
    } else {
        DVec3::Z
    };
    axis.cross(helper).normalize()
}

/// Zero-angle references: `ref_a` is a deterministic perpendicular
/// to `axis_a`; `ref_b` is chosen so the hinge angle reads zero in
/// the construction pose when the axes are aligned there (the
/// normal case). If the axes start misaligned the angular
/// constraint aligns them first and the angle origin is wherever
/// that leaves it — stated in the module docs.
fn capture_hinge_refs(
    body_a: &RigidBody,
    body_b: &RigidBody,
    axis_a: DVec3,
    axis_b: DVec3,
) -> (DVec3, DVec3) {
    let ref_a = perpendicular(axis_a);
    let ref_a_world = body_a.rotation * ref_a;
    let axis_b_world = body_b.rotation * axis_b;
    let projected = ref_a_world - axis_b_world * ref_a_world.dot(axis_b_world);
    let ref_b_world = if projected.length() > 1e-9 {
        projected.normalize()
    } else {
        perpendicular(axis_b_world)
    };
    (ref_a, body_b.rotation.inverse() * ref_b_world)
}

/// Rotation vector (axis × angle, angle in [0, π]) of a quaternion.
fn rotation_vector(q: DQuat) -> DVec3 {
    let q = q.normalize();
    let q = if q.w < 0.0 { -q } else { q };
    let vec = DVec3::new(q.x, q.y, q.z);
    let s = vec.length();
    if s < 1e-12 {
        // Small angle: rotvec ≈ 2 * vec part.
        return vec * 2.0;
    }
    vec / s * (2.0 * q.w.clamp(-1.0, 1.0).acos())
}

/// Effective inverse mass: only dynamic bodies move under joints,
/// exactly as in contacts.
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

/// World-space inverse inertia as a matrix `R diag(1/I) Rᵀ`
/// (zero for non-dynamic bodies).
fn inv_inertia_matrix(body: &RigidBody) -> DMat3 {
    if body.state != BodyState::Dynamic {
        return DMat3::ZERO;
    }
    let r = DMat3::from_quat(body.rotation);
    let diag = DMat3::from_diagonal(DVec3::new(
        1.0 / body.inertia_diag_kg_m2[0],
        1.0 / body.inertia_diag_kg_m2[1],
        1.0 / body.inertia_diag_kg_m2[2],
    ));
    r * diag * r.transpose()
}

fn skew(v: DVec3) -> DMat3 {
    DMat3::from_cols(
        DVec3::new(0.0, v.z, -v.y),
        DVec3::new(-v.z, 0.0, v.x),
        DVec3::new(v.y, -v.x, 0.0),
    )
}

/// Anchor-point inverse-mass matrix `inv_m·I − [r]× I⁻¹ [r]×`:
/// the anchor displacement per unit constraint impulse at offset
/// `r` from the centre of mass.
fn anchor_mass_matrix(body: &RigidBody, r: DVec3) -> DMat3 {
    let s = skew(r);
    DMat3::from_diagonal(DVec3::splat(inv_mass(body))) - s * inv_inertia_matrix(body) * s
}

/// Generalised inverse mass along `direction` at offset `r`.
fn generalized_inv_mass(body: &RigidBody, r: DVec3, direction: DVec3) -> f64 {
    inv_mass(body) + direction.dot(inv_inertia_world(body, r.cross(direction)).cross(r))
}

fn axis_vector(axis: usize) -> DVec3 {
    match axis {
        0 => DVec3::X,
        1 => DVec3::Y,
        _ => DVec3::Z,
    }
}

/// Velocity-level impulse at offset `r` from the centre of mass
/// (joint friction). Non-dynamic bodies never move.
fn apply_impulse(body: &mut RigidBody, impulse: DVec3, r: DVec3) {
    if body.state != BodyState::Dynamic {
        return;
    }
    body.velocity_m_s += impulse * body.inv_mass;
    body.angular_velocity_rad_s += inv_inertia_world(body, r.cross(impulse));
}

/// Velocity-level torque impulse (joint friction).
fn apply_torque_impulse(body: &mut RigidBody, torque_impulse: DVec3) {
    if body.state != BodyState::Dynamic {
        return;
    }
    body.angular_velocity_rad_s += inv_inertia_world(body, torque_impulse);
}

/// Applies one XPBD positional correction and its velocity update
/// `Δv = Δx / dt`, `Δω = Δθ / dt`. Non-dynamic bodies never move.
fn apply_correction(body: &mut RigidBody, delta_pos: DVec3, delta_theta: DVec3, dt_s: f64) {
    if body.state != BodyState::Dynamic {
        return;
    }
    body.position_m += delta_pos;
    let angle = delta_theta.length();
    if angle > 0.0 {
        let delta = DQuat::from_axis_angle(delta_theta / angle, angle);
        body.rotation = (delta * body.rotation).normalize();
    }
    body.velocity_m_s += delta_pos / dt_s;
    body.angular_velocity_rad_s += delta_theta / dt_s;
}

#[cfg(test)]
mod tests {
    use super::*;
    use blackbird_core::scene::RigidJointKindSpec;

    fn bodies() -> Vec<RigidBody> {
        vec![
            RigidBody::new(
                0,
                "pivot",
                BodyState::Static,
                0.0,
                DVec3::new(0.0, 2.0, 0.0),
                DVec3::ZERO,
                RigidShape::Box {
                    half_extents_m: [0.05; 3],
                    margin_m: 0.0,
                },
            )
            .unwrap(),
            RigidBody::new(
                1,
                "bob",
                BodyState::Dynamic,
                1.0,
                DVec3::new(0.0, 1.0, 0.0),
                DVec3::ZERO,
                RigidShape::Sphere {
                    radius_m: 0.1,
                    shell: false,
                },
            )
            .unwrap(),
        ]
    }

    fn spec(kind: RigidJointKindSpec) -> RigidJointSpec {
        RigidJointSpec {
            name: "joint".to_string(),
            kind,
            body_a: "pivot".to_string(),
            body_b: "bob".to_string(),
            anchor_a_m: [0.0; 3],
            anchor_b_m: [0.0, 1.0, 0.0],
            axis_a: None,
            axis_b: None,
            angle_limits_rad: None,
            drive_target_angle_rad: None,
            drive_compliance_rad_per_nm: None,
            rest_length_m: None,
            length_limits_m: None,
            compliance_m_per_n: 0.0,
            angular_compliance_rad_per_nm: 0.0,
            break_force_n: None,
            break_torque_nm: None,
            slide_limits_m: None,
            slide_drive_target_m: None,
            slide_drive_compliance_m_per_n: None,
            linear_limits_m: None,
            angular_limits_rad: None,
            linear_drive_target_m: None,
            linear_drive_compliance_m_per_n: None,
            angular_drive_target_rad: None,
            angular_drive_compliance_rad_per_nm: None,
            friction_force_n: None,
            friction_torque_nm: None,
            plastic_yield_force_n: None,
            plastic_yield_torque_nm: None,
        }
    }

    #[test]
    fn valid_ball_and_hinge_specs_build() {
        let bodies = bodies();
        let ball = RigidJoint::from_spec(&spec(RigidJointKindSpec::Ball), &bodies).unwrap();
        assert_eq!(ball.kind, JointKind::Ball);
        let mut hinge_spec = spec(RigidJointKindSpec::Hinge);
        hinge_spec.axis_a = Some([0.0, 0.0, 2.0]);
        hinge_spec.angle_limits_rad = Some([-0.5, 0.5]);
        let hinge = RigidJoint::from_spec(&hinge_spec, &bodies).unwrap();
        assert_eq!(hinge.axis_a, DVec3::Z);
        assert_eq!(hinge.axis_b, DVec3::Z, "axis_b defaults to axis_a");
        assert_eq!(hinge.hinge_angle_rad(&bodies), Some(0.0));
    }

    #[test]
    fn missing_self_static_and_plane_bodies_are_refused() {
        let bodies = bodies();
        let mut s = spec(RigidJointKindSpec::Ball);
        s.body_b = "ghost".to_string();
        assert!(matches!(
            RigidJoint::from_spec(&s, &bodies),
            Err(RigidError::JointMissingBody { .. })
        ));
        let mut s = spec(RigidJointKindSpec::Ball);
        s.body_b = "pivot".to_string();
        assert!(matches!(
            RigidJoint::from_spec(&s, &bodies),
            Err(RigidError::JointSelf { .. })
        ));
        // Two static bodies: the constraint can never act.
        let mut statics = bodies.clone();
        statics[1].state = BodyState::Static;
        assert!(matches!(
            RigidJoint::from_spec(&spec(RigidJointKindSpec::Ball), &statics),
            Err(RigidError::JointNoDynamicBody { .. })
        ));
        // Plane anchor body.
        let mut with_plane = bodies.clone();
        with_plane[0] = RigidBody::new(
            0,
            "pivot",
            BodyState::Static,
            0.0,
            DVec3::ZERO,
            DVec3::ZERO,
            RigidShape::Plane {
                normal: [0.0, 1.0, 0.0],
                offset_m: 0.0,
            },
        )
        .unwrap();
        assert!(matches!(
            RigidJoint::from_spec(&spec(RigidJointKindSpec::Ball), &with_plane),
            Err(RigidError::JointPlaneBody { .. })
        ));
        // Empty name.
        let mut s = spec(RigidJointKindSpec::Ball);
        s.name = "  ".to_string();
        assert!(matches!(
            RigidJoint::from_spec(&s, &bodies),
            Err(RigidError::EmptyJointName)
        ));
    }

    #[test]
    fn bad_fields_are_refused_by_name() {
        let bodies = bodies();
        let refused = |s: &RigidJointSpec| {
            matches!(
                RigidJoint::from_spec(s, &bodies),
                Err(RigidError::BadJointField { .. })
            )
        };
        // Non-finite anchor.
        let mut s = spec(RigidJointKindSpec::Ball);
        s.anchor_b_m = [f64::NAN, 0.0, 0.0];
        assert!(refused(&s));
        // Inapplicable fields per kind.
        let mut s = spec(RigidJointKindSpec::Ball);
        s.angle_limits_rad = Some([-0.5, 0.5]);
        assert!(refused(&s), "angle limits on a ball joint");
        let mut s = spec(RigidJointKindSpec::Ball);
        s.break_torque_nm = Some(10.0);
        assert!(refused(&s), "break torque on a ball joint");
        let mut s = spec(RigidJointKindSpec::Fixed);
        s.rest_length_m = Some(1.0);
        assert!(refused(&s), "rest length on a fixed joint");
        let mut s = spec(RigidJointKindSpec::Rope);
        s.length_limits_m = Some([0.5, 2.0]);
        assert!(refused(&s), "length limits on a rope");
        let mut s = spec(RigidJointKindSpec::Ball);
        s.axis_a = Some([0.0, 0.0, 1.0]);
        assert!(refused(&s), "axis on a ball joint");
        // Hinge without axis, zero axis, inverted limits, limits
        // past ±π.
        assert!(refused(&spec(RigidJointKindSpec::Hinge)), "hinge, no axis");
        let mut s = spec(RigidJointKindSpec::Hinge);
        s.axis_a = Some([0.0, 0.0, 0.0]);
        assert!(refused(&s), "zero axis");
        let mut s = spec(RigidJointKindSpec::Hinge);
        s.axis_a = Some([0.0, 0.0, 1.0]);
        s.angle_limits_rad = Some([0.5, -0.5]);
        assert!(refused(&s), "inverted limits");
        let mut s = spec(RigidJointKindSpec::Hinge);
        s.axis_a = Some([0.0, 0.0, 1.0]);
        s.angle_limits_rad = Some([-4.0, 4.0]);
        assert!(refused(&s), "limits past pi");
        // Drive without compliance, compliance without target,
        // non-positive compliance, target outside limits.
        let mut s = spec(RigidJointKindSpec::Hinge);
        s.axis_a = Some([0.0, 0.0, 1.0]);
        s.drive_target_angle_rad = Some(0.5);
        assert!(refused(&s), "drive without compliance");
        let mut s = spec(RigidJointKindSpec::Hinge);
        s.axis_a = Some([0.0, 0.0, 1.0]);
        s.drive_compliance_rad_per_nm = Some(0.02);
        assert!(refused(&s), "compliance without target");
        let mut s = spec(RigidJointKindSpec::Hinge);
        s.axis_a = Some([0.0, 0.0, 1.0]);
        s.drive_target_angle_rad = Some(0.5);
        s.drive_compliance_rad_per_nm = Some(0.0);
        assert!(refused(&s), "rigid drive");
        let mut s = spec(RigidJointKindSpec::Hinge);
        s.axis_a = Some([0.0, 0.0, 1.0]);
        s.angle_limits_rad = Some([-0.3, 0.3]);
        s.drive_target_angle_rad = Some(1.0);
        s.drive_compliance_rad_per_nm = Some(0.02);
        assert!(refused(&s), "drive target outside limits");
        // Length nonsense.
        let mut s = spec(RigidJointKindSpec::Distance);
        s.rest_length_m = Some(-1.0);
        assert!(refused(&s), "negative rest length");
        let mut s = spec(RigidJointKindSpec::Distance);
        s.rest_length_m = Some(1.0);
        s.length_limits_m = Some([0.5, 2.0]);
        assert!(refused(&s), "rest length and range together");
        let mut s = spec(RigidJointKindSpec::Distance);
        s.length_limits_m = Some([2.0, 0.5]);
        assert!(refused(&s), "inverted length limits");
        // Compliance / break threshold nonsense.
        let mut s = spec(RigidJointKindSpec::Ball);
        s.compliance_m_per_n = -0.001;
        assert!(refused(&s), "negative compliance");
        let mut s = spec(RigidJointKindSpec::Ball);
        s.break_force_n = Some(0.0);
        assert!(refused(&s), "zero break force");
        let mut s = spec(RigidJointKindSpec::Ball);
        s.break_force_n = Some(f64::INFINITY);
        assert!(refused(&s), "infinite break force");
        // Adversarial cycle 6: finite magnitudes whose XPBD
        // arithmetic overflows (α/dt² infinite, anchor mass matrix
        // NaN) made the joint silently inert reporting force 0.
        let mut s = spec(RigidJointKindSpec::Ball);
        s.anchor_a_m = [1e308, 0.0, 0.0];
        assert!(refused(&s), "anchor at 1e308 m");
        let mut s = spec(RigidJointKindSpec::Ball);
        s.compliance_m_per_n = 1e308;
        assert!(refused(&s), "compliance 1e308");
        let mut s = spec(RigidJointKindSpec::Hinge);
        s.axis_a = Some([0.0, 0.0, 1.0]);
        s.drive_target_angle_rad = Some(0.5);
        s.drive_compliance_rad_per_nm = Some(1e308);
        assert!(refused(&s), "drive compliance 1e308");
        let mut s = spec(RigidJointKindSpec::Distance);
        s.rest_length_m = Some(1e308);
        assert!(refused(&s), "rest length 1e308");
        let mut s = spec(RigidJointKindSpec::Distance);
        s.length_limits_m = Some([0.0, 1e308]);
        assert!(refused(&s), "length limit 1e308");
    }

    #[test]
    fn distance_rest_length_captured_from_initial_pose() {
        let bodies = bodies();
        // Anchors: pivot origin (0,2,0), bob anchor (0,1,0)+bob
        // position (0,1,0) = (0,2,0): coincident, so a distance
        // joint with no stated rest length captures 0 and is
        // refused until rest_length_m is stated.
        assert!(matches!(
            RigidJoint::from_spec(&spec(RigidJointKindSpec::Distance), &bodies),
            Err(RigidError::BadJointField {
                field: "rest_length_m",
                ..
            })
        ));
        let mut s = spec(RigidJointKindSpec::Distance);
        s.anchor_b_m = [0.0; 3];
        let joint = RigidJoint::from_spec(&s, &bodies).unwrap();
        assert_eq!(joint.rest_length_m, 1.0);
    }

    // ---- Cycle 7 gates. Bands stated in the worker report before
    // measuring; each test doc repeats its band. ----

    fn gate_scene(
        bodies: Vec<RigidBody>,
        joint: RigidJoint,
        gravity: DVec3,
        dt_s: f64,
        steps: u32,
    ) -> crate::scene::RigidScene {
        crate::scene::RigidScene {
            bodies,
            joints: vec![joint],
            terrain: None,
            static_meshes: Vec::new(),
            ccd_enabled: false,
            gravity_m_s2: gravity,
            dt_s,
            steps,
            iteration_settings: crate::scene::IterationSettings::default(),
        }
    }

    fn gate_body(
        id: u64,
        name: &str,
        state: BodyState,
        mass: f64,
        position: DVec3,
        velocity: DVec3,
        shape: RigidShape,
    ) -> RigidBody {
        RigidBody::new(id, name, state, mass, position, velocity, shape).unwrap()
    }

    /// Prismatic gate (band pre-stated): slider 2 kg, axis tilted
    /// 30° below horizontal so g·axis = 4.905 m/s², dt = 1/240,
    /// 1 s: slide within ±2% of ½·4.905 = 2.4525 m, perpendicular
    /// drift < 1 mm, rotation drift < 0.001 rad.
    #[test]
    fn prismatic_slide_under_gravity_component_matches_analytic() {
        let axis = DVec3::new(3.0_f64.sqrt() / 2.0, -0.5, 0.0);
        let bodies = vec![
            gate_body(
                0,
                "rail",
                BodyState::Static,
                0.0,
                DVec3::new(0.0, 3.0, 0.0),
                DVec3::ZERO,
                RigidShape::Sphere {
                    radius_m: 0.05,
                    shell: false,
                },
            ),
            gate_body(
                1,
                "slider",
                BodyState::Dynamic,
                2.0,
                DVec3::new(0.0, 2.0, 0.0),
                DVec3::ZERO,
                RigidShape::Box {
                    half_extents_m: [0.1; 3],
                    margin_m: 0.0,
                },
            ),
        ];
        let joint = RigidJoint::new(
            JointParams {
                name: "slide",
                kind: JointKind::Prismatic,
                a: 0,
                b: 1,
                anchor_a_m: DVec3::new(0.0, -1.0, 0.0),
                anchor_b_m: DVec3::ZERO,
                axis_a: Some(axis),
                axis_b: None,
            },
            &bodies,
        )
        .unwrap();
        let mut scene = gate_scene(bodies, joint, DVec3::new(0.0, -9.81, 0.0), 1.0 / 240.0, 240);
        crate::evolution::RigidSolver::default()
            .run(&mut scene)
            .unwrap();
        let slide = scene.joints[0].slide_coordinate_m(&scene.bodies).unwrap();
        let analytic = 0.5 * 4.905;
        assert!(
            (slide - analytic).abs() <= 0.02 * analytic,
            "slide {slide} vs analytic {analytic} (±2%)"
        );
        let (linear_err, angular_err) = scene.joints[0].constraint_error(&scene.bodies);
        assert!(linear_err < 0.001, "perpendicular drift {linear_err} m");
        assert!(angular_err < 0.001, "rotation drift {angular_err} rad");
        let v_axis = scene.bodies[1].velocity_m_s.dot(axis);
        assert!(
            (v_axis - 4.905).abs() <= 0.02 * 4.905,
            "slide speed {v_axis} vs analytic 4.905"
        );
    }

    /// Prismatic end-stop + drive gates (bands pre-stated): slide
    /// at 2 m/s into a 0.5 m end stop never exceeds 0.51 m and
    /// reaches > 0.45 m; a compliant slide drive (target 0.3 m,
    /// k = 100 N/m, damped) settles within 0.02 m of target.
    #[test]
    fn prismatic_end_stop_and_drive() {
        let make = |velocity: DVec3| {
            let bodies = vec![
                gate_body(
                    0,
                    "rail",
                    BodyState::Static,
                    0.0,
                    DVec3::new(0.0, 3.0, 0.0),
                    DVec3::ZERO,
                    RigidShape::Sphere {
                        radius_m: 0.05,
                        shell: false,
                    },
                ),
                gate_body(
                    1,
                    "slider",
                    BodyState::Dynamic,
                    2.0,
                    DVec3::new(0.0, 2.0, 0.0),
                    velocity,
                    RigidShape::Box {
                        half_extents_m: [0.1; 3],
                        margin_m: 0.0,
                    },
                ),
            ];
            let joint = RigidJoint::new(
                JointParams {
                    name: "slide",
                    kind: JointKind::Prismatic,
                    a: 0,
                    b: 1,
                    anchor_a_m: DVec3::new(0.0, -1.0, 0.0),
                    anchor_b_m: DVec3::ZERO,
                    axis_a: Some(DVec3::X),
                    axis_b: None,
                },
                &bodies,
            )
            .unwrap();
            (bodies, joint)
        };
        let (bodies, mut joint) = make(DVec3::new(2.0, 0.0, 0.0));
        joint.slide_limits_m = Some((-1.0, 0.5));
        let mut scene = gate_scene(bodies, joint, DVec3::new(0.0, -9.81, 0.0), 1.0 / 240.0, 480);
        let mut solver = crate::evolution::RigidSolver::default();
        let mut max_slide = 0.0_f64;
        for _ in 0..480 {
            solver.step(&mut scene).unwrap();
            max_slide = max_slide.max(scene.joints[0].slide_coordinate_m(&scene.bodies).unwrap());
        }
        assert!(max_slide <= 0.51, "slide overshot end stop: {max_slide}");
        assert!(max_slide > 0.45, "end stop never reached: {max_slide}");

        let (bodies, mut joint) = make(DVec3::ZERO);
        joint.slide_drive = Some(SlideDrive {
            target_m: 0.3,
            compliance_m_per_n: 0.01,
        });
        let mut scene = gate_scene(bodies, joint, DVec3::new(0.0, -9.81, 0.0), 1.0 / 240.0, 720);
        let settings = crate::evolution::RigidSolverSettings {
            linear_damping_per_s: 4.0,
            ..Default::default()
        };
        crate::evolution::RigidSolver::new(settings)
            .run(&mut scene)
            .unwrap();
        let slide = scene.joints[0].slide_coordinate_m(&scene.bodies).unwrap();
        assert!((slide - 0.3).abs() <= 0.02, "drive settled at {slide}");
    }

    /// Hinge friction gate (band pre-stated): arm through its COM,
    /// I_z = 2/12·(1² + 0.1²) = 0.16833 kg·m², ω0 = 4 rad/s,
    /// friction cap τ = I·ω0/2 (analytic stop at 2 s): ω(1 s)
    /// within ±5% of 2 rad/s, stopped by 2.5 s, never reverses.
    #[test]
    fn hinge_friction_spin_down_matches_coulomb_analytic() {
        let inertia_z = 2.0 / 12.0 * (1.0 + 0.01);
        let tau = inertia_z * 4.0 / 2.0;
        let mut bodies = vec![
            gate_body(
                0,
                "pivot",
                BodyState::Static,
                0.0,
                DVec3::new(0.0, 0.0, 0.5),
                DVec3::ZERO,
                RigidShape::Box {
                    half_extents_m: [0.05; 3],
                    margin_m: 0.0,
                },
            ),
            gate_body(
                1,
                "arm",
                BodyState::Dynamic,
                2.0,
                DVec3::ZERO,
                DVec3::ZERO,
                RigidShape::Box {
                    half_extents_m: [0.5, 0.05, 0.05],
                    margin_m: 0.0,
                },
            ),
        ];
        bodies[1].angular_velocity_rad_s = DVec3::new(0.0, 0.0, 4.0);
        let mut joint = RigidJoint::new(
            JointParams {
                name: "hinge",
                kind: JointKind::Hinge,
                a: 0,
                b: 1,
                anchor_a_m: DVec3::new(0.0, 0.0, -0.5),
                anchor_b_m: DVec3::ZERO,
                axis_a: Some(DVec3::Z),
                axis_b: None,
            },
            &bodies,
        )
        .unwrap();
        joint.friction_torque_nm = Some(tau);
        let mut scene = gate_scene(bodies, joint, DVec3::ZERO, 1.0 / 240.0, 600);
        let mut solver = crate::evolution::RigidSolver::default();
        let mut min_omega = f64::INFINITY;
        for step in 0..600 {
            solver.step(&mut scene).unwrap();
            let omega = scene.bodies[1].angular_velocity_rad_s.z;
            min_omega = min_omega.min(omega);
            if step == 239 {
                assert!(
                    (omega - 2.0).abs() <= 0.05 * 2.0,
                    "omega at 1 s {omega} vs analytic 2.0 (±5%)"
                );
            }
        }
        let omega = scene.bodies[1].angular_velocity_rad_s.z;
        assert!(omega.abs() < 0.01, "not stopped at 2.5 s: {omega}");
        assert!(
            min_omega >= -0.01,
            "friction reversed the spin: {min_omega}"
        );
    }

    /// Prismatic friction gate (band pre-stated): slider 2 kg at
    /// 2 m/s, friction cap 4 N (a = 2 m/s²): stop distance within
    /// ±5% of v²/(2a) = 1.0 m, final speed < 0.01 m/s.
    #[test]
    fn prismatic_friction_stop_distance_matches_analytic() {
        let bodies = vec![
            gate_body(
                0,
                "rail",
                BodyState::Static,
                0.0,
                DVec3::new(0.0, 3.0, 0.0),
                DVec3::ZERO,
                RigidShape::Sphere {
                    radius_m: 0.05,
                    shell: false,
                },
            ),
            gate_body(
                1,
                "slider",
                BodyState::Dynamic,
                2.0,
                DVec3::new(0.0, 2.0, 0.0),
                DVec3::new(2.0, 0.0, 0.0),
                RigidShape::Box {
                    half_extents_m: [0.1; 3],
                    margin_m: 0.0,
                },
            ),
        ];
        let mut joint = RigidJoint::new(
            JointParams {
                name: "slide",
                kind: JointKind::Prismatic,
                a: 0,
                b: 1,
                anchor_a_m: DVec3::new(0.0, -1.0, 0.0),
                anchor_b_m: DVec3::ZERO,
                axis_a: Some(DVec3::X),
                axis_b: None,
            },
            &bodies,
        )
        .unwrap();
        joint.friction_force_n = Some(4.0);
        let mut scene = gate_scene(bodies, joint, DVec3::new(0.0, -9.81, 0.0), 1.0 / 240.0, 480);
        crate::evolution::RigidSolver::default()
            .run(&mut scene)
            .unwrap();
        let slide = scene.joints[0].slide_coordinate_m(&scene.bodies).unwrap();
        assert!(
            (slide - 1.0).abs() <= 0.05,
            "stop distance {slide} vs analytic 1.0 (±5%)"
        );
        assert!(
            scene.bodies[1].velocity_m_s.x.abs() < 0.01,
            "final vx {}",
            scene.bodies[1].velocity_m_s.x
        );
    }

    /// Plasticity gate (bands pre-stated): distance spring
    /// α = 0.001 m/N, rest 1.0 m, yield 100 N, gravity 0, damped.
    /// Below yield (stretch 0.05 m, 50 N): permanent offset exactly
    /// 0, settled separation rest ±0.01 m. Above yield (stretch
    /// 0.2 m, 200 N): offset in (0.05, 0.11] m (analytic cap
    /// (200−100)·α = 0.1 m), settled at rest + offset ±0.01 m.
    #[test]
    fn plasticity_threshold_below_and_above_yield() {
        let run_case = |separation: f64| {
            let bodies = vec![
                gate_body(
                    0,
                    "pivot",
                    BodyState::Static,
                    0.0,
                    DVec3::ZERO,
                    DVec3::ZERO,
                    RigidShape::Sphere {
                        radius_m: 0.05,
                        shell: false,
                    },
                ),
                gate_body(
                    1,
                    "bob",
                    BodyState::Dynamic,
                    1.0,
                    DVec3::new(separation, 0.0, 0.0),
                    DVec3::ZERO,
                    RigidShape::Sphere {
                        radius_m: 0.1,
                        shell: false,
                    },
                ),
            ];
            let mut joint = RigidJoint::new(
                JointParams {
                    name: "spring",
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
            joint.rest_length_m = 1.0;
            joint.initial_rest_length_m = 1.0;
            joint.compliance_m_per_n = 0.001;
            joint.plastic_yield_force_n = Some(100.0);
            let mut scene = gate_scene(bodies, joint, DVec3::ZERO, 1.0 / 240.0, 720);
            let settings = crate::evolution::RigidSolverSettings {
                linear_damping_per_s: 3.0,
                ..Default::default()
            };
            let report = crate::evolution::RigidSolver::new(settings)
                .run(&mut scene)
                .unwrap();
            (scene, report)
        };
        let (scene, report) = run_case(1.05);
        assert_eq!(
            scene.joints[0].plastic_offset_m(),
            0.0,
            "below yield: no permanent offset"
        );
        assert_eq!(report.joints[0].plastic_offset_m, 0.0);
        let separation = scene.bodies[1].position_m.x;
        assert!(
            (separation - 1.0).abs() <= 0.01,
            "below yield settled separation {separation} vs rest 1.0"
        );

        let (scene, report) = run_case(1.2);
        let offset = scene.joints[0].plastic_offset_m();
        assert!(
            offset > 0.05 && offset <= 0.11,
            "above yield permanent offset {offset} outside (0.05, 0.11]"
        );
        assert!((report.joints[0].plastic_offset_m - offset).abs() < 1e-12);
        let separation = scene.bodies[1].position_m.x;
        assert!(
            (separation - (1.0 + offset)).abs() <= 0.01,
            "above yield settled separation {separation} vs rest+offset {}",
            1.0 + offset
        );
    }

    /// Six-DOF gates (bands pre-stated): x free in [−0.2, 0.2] m,
    /// y/z + all angular locked, pushed at 1 m/s under gravity:
    /// x stops in [0.19, 0.21] m, |y| < 0.005 m, rotation drift
    /// < 0.005 rad. Twist free in [−0.3, 0.3] rad spun at 2 rad/s:
    /// reaches > 0.25 rad, never exceeds 0.32 rad.
    #[test]
    fn six_dof_per_axis_limits_linear_and_angular() {
        let make = |velocity: DVec3| {
            let bodies = vec![
                gate_body(
                    0,
                    "mount",
                    BodyState::Static,
                    0.0,
                    DVec3::new(0.0, 0.0, 0.5),
                    DVec3::ZERO,
                    RigidShape::Box {
                        half_extents_m: [0.05; 3],
                        margin_m: 0.0,
                    },
                ),
                gate_body(
                    1,
                    "body",
                    BodyState::Dynamic,
                    1.0,
                    DVec3::ZERO,
                    velocity,
                    RigidShape::Box {
                        half_extents_m: [0.1; 3],
                        margin_m: 0.0,
                    },
                ),
            ];
            let joint = RigidJoint::new(
                JointParams {
                    name: "gimbal",
                    kind: JointKind::SixDof,
                    a: 0,
                    b: 1,
                    anchor_a_m: DVec3::new(0.0, 0.0, -0.5),
                    anchor_b_m: DVec3::ZERO,
                    axis_a: None,
                    axis_b: None,
                },
                &bodies,
            )
            .unwrap();
            (bodies, joint)
        };
        let (bodies, mut joint) = make(DVec3::new(1.0, 0.0, 0.0));
        joint.linear_limits_m = [Some((-0.2, 0.2)), None, None];
        let mut scene = gate_scene(bodies, joint, DVec3::new(0.0, -9.81, 0.0), 1.0 / 240.0, 240);
        crate::evolution::RigidSolver::default()
            .run(&mut scene)
            .unwrap();
        let pos = scene.bodies[1].position_m;
        assert!(
            (0.19..=0.21).contains(&pos.x),
            "x offset {} not at the 0.2 m limit",
            pos.x
        );
        assert!(pos.y.abs() < 0.005, "locked y drifted: {}", pos.y);
        let (_, angular_err) = scene.joints[0].constraint_error(&scene.bodies);
        assert!(angular_err < 0.005, "locked rotation drifted {angular_err}");

        let (mut bodies, mut joint) = make(DVec3::ZERO);
        bodies[1].angular_velocity_rad_s = DVec3::new(0.0, 0.0, 2.0);
        joint.angular_limits_rad = [None, None, Some((-0.3, 0.3))];
        let mut scene = gate_scene(bodies, joint, DVec3::ZERO, 1.0 / 240.0, 240);
        let mut solver = crate::evolution::RigidSolver::default();
        let mut max_angle = 0.0_f64;
        for _ in 0..240 {
            solver.step(&mut scene).unwrap();
            let q = scene.bodies[1].rotation;
            let angle = 2.0 * q.z.atan2(q.w);
            max_angle = max_angle.max(angle);
        }
        assert!(max_angle > 0.25, "twist limit never reached: {max_angle}");
        assert!(max_angle <= 0.32, "twist overshot limit: {max_angle}");
    }

    #[test]
    fn cycle7_bad_fields_are_refused_by_name() {
        let bodies = bodies();
        let refused = |s: &RigidJointSpec| {
            matches!(
                RigidJoint::from_spec(s, &bodies),
                Err(RigidError::BadJointField { .. })
            )
        };
        // Prismatic without axis, inverted slide limits, drive
        // without compliance, drive outside limits.
        assert!(refused(&spec(RigidJointKindSpec::Prismatic)));
        let mut s = spec(RigidJointKindSpec::Prismatic);
        s.axis_a = Some([1.0, 0.0, 0.0]);
        s.slide_limits_m = Some([0.5, -0.5]);
        assert!(refused(&s), "inverted slide limits");
        let mut s = spec(RigidJointKindSpec::Prismatic);
        s.axis_a = Some([1.0, 0.0, 0.0]);
        s.slide_drive_target_m = Some(0.1);
        assert!(refused(&s), "slide drive without compliance");
        let mut s = spec(RigidJointKindSpec::Prismatic);
        s.axis_a = Some([1.0, 0.0, 0.0]);
        s.slide_limits_m = Some([-0.5, 0.5]);
        s.slide_drive_target_m = Some(1.0);
        s.slide_drive_compliance_m_per_n = Some(0.01);
        assert!(refused(&s), "slide drive outside limits");
        // Six-DOF inverted limits, drive on locked axis, friction
        // with no free axis.
        let mut s = spec(RigidJointKindSpec::SixDof);
        s.linear_limits_m = Some([Some([0.2, -0.2]), None, None]);
        assert!(refused(&s), "inverted linear limits");
        let mut s = spec(RigidJointKindSpec::SixDof);
        s.angular_limits_rad = Some([None, None, Some([-4.0, 4.0])]);
        assert!(refused(&s), "angular limits past pi");
        let mut s = spec(RigidJointKindSpec::SixDof);
        s.linear_drive_target_m = Some([0.1, 0.0, 0.0]);
        s.linear_drive_compliance_m_per_n = Some(0.01);
        assert!(refused(&s), "drive on locked axis");
        let mut s = spec(RigidJointKindSpec::SixDof);
        s.friction_force_n = Some(4.0);
        assert!(refused(&s), "friction with every axis locked");
        // Inapplicable friction/plasticity, plasticity without
        // compliance, negative friction.
        let mut s = spec(RigidJointKindSpec::Fixed);
        s.friction_torque_nm = Some(1.0);
        assert!(refused(&s), "friction torque on a weld");
        let mut s = spec(RigidJointKindSpec::Ball);
        s.friction_force_n = Some(1.0);
        assert!(refused(&s), "friction force on a ball joint");
        let mut s = spec(RigidJointKindSpec::Distance);
        s.plastic_yield_force_n = Some(100.0);
        assert!(refused(&s), "plasticity without compliance");
        let mut s = spec(RigidJointKindSpec::Hinge);
        s.axis_a = Some([0.0, 0.0, 1.0]);
        s.friction_torque_nm = Some(-1.0);
        assert!(refused(&s), "negative friction cap");
        // Valid prismatic / six-DOF specs build.
        let mut s = spec(RigidJointKindSpec::Prismatic);
        s.axis_a = Some([1.0, 0.0, 0.0]);
        s.slide_limits_m = Some([-0.5, 0.5]);
        s.friction_force_n = Some(4.0);
        assert!(RigidJoint::from_spec(&s, &bodies).is_ok());
        let mut s = spec(RigidJointKindSpec::SixDof);
        s.linear_limits_m = Some([Some([-0.2, 0.2]), None, None]);
        s.angular_limits_rad = Some([None, None, Some([-0.3, 0.3])]);
        s.friction_torque_nm = Some(1.0);
        assert!(RigidJoint::from_spec(&s, &bodies).is_ok());
    }
}
