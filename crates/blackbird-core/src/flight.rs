//! Workstream C of `v2.md`: a native aircraft flight-dynamics model
//! (C1/C2), separate from the generic rigid-body collision physics in
//! `blackbird-rigid`.
//!
//! # Conventions (C1)
//!
//! - **Earth frame**: local tangent NED (x north, y east, z down). Gravity
//!   is `(0, 0, +g)`.
//! - **Body frame**: FRD (x forward through the nose, y right, z down).
//! - **Wind frame**: `x_w` along the air-relative velocity, `z_w` in the
//!   body x-z plane pointing "down" (so lift is along `-z_w`), `y_w`
//!   completing a right-handed frame. For `beta = 0` the wind x axis is
//!   `(cos a, 0, sin a)` and lift is `(-sin a, 0, cos a) * L`.
//! - **Attitude**: quaternion `q = (w, x, y, z)` that rotates a body-frame
//!   vector into the NED frame (`R(q)` is body-to-NED). Euler angles below
//!   use the 3-2-1 sequence: yaw `psi` (about down), pitch `theta` (about
//!   body y), roll `phi` (about body x).
//! - **Angles**: `alpha = atan2(w, u)` (nose-up positive) and
//!   `beta = asin(v / V)` (sideslip to the right positive), both from the
//!   air-relative body velocity.
//! - **Moments**: roll `l` about +x (right wing down positive), pitch `m`
//!   about +y (nose up positive), yaw `n` about +z (nose right positive).
//! - **Units**: strict SI (m, m/s, rad, rad/s, s, N, N m, kg, kg m^2, Pa).
//!
//! # Model scope, stated on purpose
//!
//! - Calorically perfect air only, through the existing ISA model
//!   (`crate::atmosphere`); density and speed of sound come from it.
//! - Aerodynamics is a source-traced linear derivative table with an
//!   explicit validity envelope (angle of attack, sideslip, Mach): a state
//!   outside it is **refused by name**, never extrapolated.
//! - Mass and inertia change with fuel burn through the explicit
//!   `mass_ratio` scaling of the reference tensor; a non-positive mass or a
//!   tensor that is not positive definite is refused.
//! - Thrust comes through the [`PropulsionModel`] trait: the simple
//!   throttle/fuel-burn model here is one implementation; a cycle model
//!   plugs into the same seam.
//! - Fixed-step RK4 only in this slice. Determinism is pinned by a replay
//!   test.
//!
//! **Not built here** (design-only, named so nobody assumes otherwise):
//! linearisation and mode analysis (short-period / phugoid / Dutch roll),
//! a control allocator or autopilot, wind shear/gust transport into the
//! model beyond a constant NED wind vector, and any handling-qualities
//! assessment. Those need their own measured gates before they are claimed.

use nalgebra::{DMatrix, Matrix3, Vector3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::atmosphere::{AtmosphereCondition, AtmosphereError, ISA_G0_M_S2};

/// A flight-model input or state the model will not accept.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum FlightError {
    #[error("mass must be finite and positive, got {0} kg")]
    BadMass(f64),
    #[error(
        "inertia tensor is not positive definite: ixx={ixx}, iyy={iyy}, izz={izz}, ixz={ixz}"
    )]
    BadInertia {
        ixx: f64,
        iyy: f64,
        izz: f64,
        ixz: f64,
    },
    #[error("state field {field} is not finite ({value})")]
    NonFiniteState { field: &'static str, value: f64 },
    #[error("fuel is {0} kg; the model does not integrate past an empty tank")]
    OutOfFuel(f64),
    #[error("time step must be finite and positive, got {0} s")]
    BadTimeStep(f64),
    #[error("aero coefficient {field}={value} is not finite")]
    BadAeroCoefficient { field: &'static str, value: f64 },
    #[error("the validity envelope is empty: alpha in [{alpha_min_deg}, {alpha_max_deg}] deg")]
    BadEnvelope {
        alpha_min_deg: f64,
        alpha_max_deg: f64,
    },
    #[error(
        "state is outside the aero validity envelope: {field}={value} (allowed {bound}); \
         the table is not extrapolated"
    )]
    OutOfEnvelope {
        field: &'static str,
        value: String,
        bound: String,
    },
    #[error("surface {name} limit/rate/lag must be finite and non-negative, and the limit positive")]
    BadControlSurface { name: &'static str },
    #[error("propulsion parameters are invalid: {0}")]
    BadPropulsion(String),
    #[error("atmosphere failed: {0}")]
    Atmosphere(String),
    #[error("trim failed to converge in {iterations} iterations; residual {residual}")]
    TrimNoConvergence { iterations: usize, residual: f64 },
    #[error("trim needs a positive airspeed, got {0} m/s")]
    BadTrimAirspeed(f64),
}

impl From<AtmosphereError> for FlightError {
    fn from(e: AtmosphereError) -> Self {
        FlightError::Atmosphere(e.to_string())
    }
}

// ---------------------------------------------------------------------------
// Quaternion and frames
// ---------------------------------------------------------------------------

/// Body-to-NED attitude quaternion `q = w + x i + y j + z k`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Attitude {
    /// Scalar part.
    pub w: f64,
    /// x part.
    pub x: f64,
    /// y part.
    pub y: f64,
    /// z part.
    pub z: f64,
}

impl Default for Attitude {
    fn default() -> Self {
        Self::identity()
    }
}

impl Attitude {
    /// Zero rotation.
    pub const fn identity() -> Self {
        Self {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }

    /// Normalises; refuses a zero or non-finite quaternion.
    pub fn normalized(self) -> Result<Self, FlightError> {
        for (field, value) in [
            ("attitude.w", self.w),
            ("attitude.x", self.x),
            ("attitude.y", self.y),
            ("attitude.z", self.z),
        ] {
            if !value.is_finite() {
                return Err(FlightError::NonFiniteState { field, value });
            }
        }
        let n = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if n <= 0.0 || !n.is_finite() {
            return Err(FlightError::NonFiniteState {
                field: "attitude",
                value: n,
            });
        }
        Ok(Self {
            w: self.w / n,
            x: self.x / n,
            y: self.y / n,
            z: self.z / n,
        })
    }

    /// Quaternion product `self * rhs` (rotations: first `rhs`, then `self`).
    pub fn times(self, rhs: Self) -> Self {
        Self {
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        }
    }

    /// 3-2-1 Euler angles `(roll phi, pitch theta, yaw psi)` [rad] to a
    /// body-to-NED quaternion: `q_z(psi) * q_y(theta) * q_x(phi)`.
    pub fn from_euler(roll_rad: f64, pitch_rad: f64, yaw_rad: f64) -> Self {
        let (sr, cr) = (0.5 * roll_rad).sin_cos();
        let (sp, cp) = (0.5 * pitch_rad).sin_cos();
        let (sy, cy) = (0.5 * yaw_rad).sin_cos();
        Self {
            w: cr * cp * cy + sr * sp * sy,
            x: sr * cp * cy - cr * sp * sy,
            y: cr * sp * cy + sr * cp * sy,
            z: cr * cp * sy - sr * sp * cy,
        }
    }

    /// 3-2-1 Euler angles `(roll, pitch, yaw)` [rad] back out.
    ///
    /// Reads the body-to-NED matrix `R = Rz(psi) Ry(theta) Rx(phi)` at the
    /// entries that isolate each angle: `R[2][0] = -sin(theta)`,
    /// `R[2][1] = cos(theta) sin(phi)`, `R[2][2] = cos(theta) cos(phi)`,
    /// `R[1][0] = cos(theta) sin(psi)`, `R[0][0] = cos(theta) cos(psi)`.
    pub fn to_euler(self) -> Result<(f64, f64, f64), FlightError> {
        let q = self.normalized()?;
        let r20 = 2.0 * (q.x * q.z - q.w * q.y);
        let r21 = 2.0 * (q.y * q.z + q.w * q.x);
        let r22 = 1.0 - 2.0 * (q.x * q.x + q.y * q.y);
        let r10 = 2.0 * (q.x * q.y + q.w * q.z);
        let r00 = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
        let pitch = (-r20).clamp(-1.0, 1.0).asin();
        let roll = r21.atan2(r22);
        let yaw = r10.atan2(r00);
        Ok((roll, pitch, yaw))
    }

    /// Body-to-NED rotation matrix.
    pub fn to_rotation(self) -> Result<Matrix3<f64>, FlightError> {
        let q = self.normalized()?;
        let (w, x, y, z) = (q.w, q.x, q.y, q.z);
        // `from_row_slice` (not `Matrix3::new`, which fills columns).
        Ok(Matrix3::from_row_slice(&[
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ]))
    }

    /// Time derivative for body rate `omega` [rad/s]: `0.5 * q * (0, omega)`.
    pub fn derivative(self, omega: [f64; 3]) -> Self {
        let half = Self {
            w: 0.0,
            x: omega[0],
            y: omega[1],
            z: omega[2],
        };
        let p = self.times(half);
        Self {
            w: 0.5 * p.w,
            x: 0.5 * p.x,
            y: 0.5 * p.y,
            z: 0.5 * p.z,
        }
    }
}

// ---------------------------------------------------------------------------
// Mass and inertia
// ---------------------------------------------------------------------------

/// Body-axis mass properties at a stated reference mass.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MassProperties {
    /// Reference mass at which the tensor below is stated [kg].
    pub reference_mass_kg: f64,
    /// `I_xx` [kg m^2].
    pub ixx: f64,
    /// `I_yy` [kg m^2].
    pub iyy: f64,
    /// `I_zz` [kg m^2].
    pub izz: f64,
    /// Product of inertia `I_xz` [kg m^2] (body x-z coupling; y symmetry
    /// makes `I_xy` and `I_yz` zero).
    pub ixz: f64,
}

impl MassProperties {
    /// Validates the reference mass and positive definiteness of the tensor
    /// (Sylvester's criterion on the symmetric 3x3 matrix).
    pub fn validate(&self) -> Result<(), FlightError> {
        if !self.reference_mass_kg.is_finite() || self.reference_mass_kg <= 0.0 {
            return Err(FlightError::BadMass(self.reference_mass_kg));
        }
        let minor2 = self.ixx * self.izz - self.ixz * self.ixz;
        let det = self.iyy * minor2;
        let finite = [self.ixx, self.iyy, self.izz, self.ixz]
            .iter()
            .all(|v| v.is_finite());
        if !finite || self.ixx <= 0.0 || self.iyy <= 0.0 || minor2 <= 0.0 || det <= 0.0 {
            return Err(FlightError::BadInertia {
                ixx: self.ixx,
                iyy: self.iyy,
                izz: self.izz,
                ixz: self.ixz,
            });
        }
        Ok(())
    }

    /// The inertia matrix at the reference mass.
    pub fn tensor(&self) -> Matrix3<f64> {
        Matrix3::new(
            self.ixx,
            0.0,
            -self.ixz,
            0.0,
            self.iyy,
            0.0,
            -self.ixz,
            0.0,
            self.izz,
        )
    }

    /// Inertia matrix scaled linearly with mass (`I(m) = I_ref * m / m_ref`).
    pub fn tensor_at_mass(&self, mass_kg: f64) -> Result<Matrix3<f64>, FlightError> {
        self.validate()?;
        if !mass_kg.is_finite() || mass_kg <= 0.0 {
            return Err(FlightError::BadMass(mass_kg));
        }
        Ok(self.tensor() * (mass_kg / self.reference_mass_kg))
    }
}

// ---------------------------------------------------------------------------
// Aerodynamics: traced linear derivative table with an explicit envelope
// ---------------------------------------------------------------------------

/// A drag polar `C_D = cd0 + k * C_L^2` plus linear stability derivatives.
///
/// Every number is a model input, not a built-in aircraft constant. The
/// body axes follow the module conventions. Non-dimensional rates are
/// `p_hat = p b / (2 V)`, `q_hat = q c / (2 V)` and `r_hat = r b / (2 V)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AeroDerivativeTable {
    /// Reference wing area [m^2].
    pub reference_area_m2: f64,
    /// Reference span [m].
    pub reference_span_m: f64,
    /// Mean aerodynamic chord [m].
    pub mean_chord_m: f64,
    /// Zero-alpha lift coefficient.
    pub cl0: f64,
    /// Lift-curve slope [1/rad].
    pub cl_alpha: f64,
    /// Zero-lift angle of attack [rad].
    pub alpha0_rad: f64,
    /// Zero-lift drag coefficient.
    pub cd0: f64,
    /// Induced drag factor, `C_D = cd0 + cd_k * C_L^2`.
    pub cd_k: f64,
    /// Pitching-moment coefficient at zero alpha.
    pub cm0: f64,
    /// Pitching-moment slope [1/rad].
    pub cm_alpha: f64,
    /// Pitch-rate damping derivative.
    pub cm_q: f64,
    /// Elevator pitch effectiveness [1/rad].
    pub cm_de: f64,
    /// Side-force coefficient at zero beta.
    pub cy0: f64,
    /// Side-force sideslip derivative [1/rad].
    pub cy_beta: f64,
    /// Aileron side-force effectiveness [1/rad].
    pub cy_da: f64,
    /// Rudder side-force effectiveness [1/rad].
    pub cy_dr: f64,
    /// Roll-moment coefficient at zero beta.
    pub cl_moment0: f64,
    /// Roll moment due to sideslip (dihedral effect) [1/rad].
    pub cl_beta: f64,
    /// Roll damping [1/rad].
    pub cl_p: f64,
    /// Roll due to yaw rate [1/rad].
    pub cl_r: f64,
    /// Aileron roll effectiveness [1/rad].
    pub cl_da: f64,
    /// Rudder roll effectiveness [1/rad].
    pub cl_dr: f64,
    /// Yaw-moment coefficient at zero beta.
    pub cn0: f64,
    /// Weathercock stability [1/rad] (positive for a stable aircraft).
    pub cn_beta: f64,
    /// Yaw due to roll rate [1/rad].
    pub cn_p: f64,
    /// Yaw damping [1/rad].
    pub cn_r: f64,
    /// Aileron adverse yaw [1/rad].
    pub cn_da: f64,
    /// Rudder yaw effectiveness [1/rad].
    pub cn_dr: f64,
    /// Admissible angle-of-attack band [deg].
    pub alpha_band_deg: (f64, f64),
    /// Admissible sideslip band [deg], symmetric `(-b, +b)`.
    pub beta_band_deg: f64,
    /// Admissible Mach ceiling.
    pub mach_max: f64,
}

impl AeroDerivativeTable {
    /// Every coefficient must be finite and the geometry/envelope sane.
    pub fn validate(&self) -> Result<(), FlightError> {
        let coefficients: [(&'static str, f64); 27] = [
            ("reference_area_m2", self.reference_area_m2),
            ("reference_span_m", self.reference_span_m),
            ("mean_chord_m", self.mean_chord_m),
            ("cl0", self.cl0),
            ("cl_alpha", self.cl_alpha),
            ("alpha0_rad", self.alpha0_rad),
            ("cd0", self.cd0),
            ("cd_k", self.cd_k),
            ("cm0", self.cm0),
            ("cm_alpha", self.cm_alpha),
            ("cm_q", self.cm_q),
            ("cm_de", self.cm_de),
            ("cy0", self.cy0),
            ("cy_beta", self.cy_beta),
            ("cy_da", self.cy_da),
            ("cy_dr", self.cy_dr),
            ("cl_moment0", self.cl_moment0),
            ("cl_beta", self.cl_beta),
            ("cl_p", self.cl_p),
            ("cl_r", self.cl_r),
            ("cl_da", self.cl_da),
            ("cl_dr", self.cl_dr),
            ("cn0", self.cn0),
            ("cn_beta", self.cn_beta),
            ("cn_p", self.cn_p),
            ("cn_r", self.cn_r),
            ("cn_da", self.cn_da),
        ];
        for (field, value) in coefficients {
            if !value.is_finite() {
                return Err(FlightError::BadAeroCoefficient { field, value });
            }
        }
        for (field, value) in [
            ("cn_dr", self.cn_dr),
            ("alpha_min_deg", self.alpha_band_deg.0),
            ("alpha_max_deg", self.alpha_band_deg.1),
            ("beta_band_deg", self.beta_band_deg),
            ("mach_max", self.mach_max),
        ] {
            if !value.is_finite() {
                return Err(FlightError::BadAeroCoefficient { field, value });
            }
        }
        if self.reference_area_m2 <= 0.0
            || self.reference_span_m <= 0.0
            || self.mean_chord_m <= 0.0
        {
            return Err(FlightError::BadAeroCoefficient {
                field: "reference geometry",
                value: self.reference_area_m2,
            });
        }
        if self.alpha_band_deg.0 >= self.alpha_band_deg.1
            || self.beta_band_deg <= 0.0
            || self.mach_max <= 0.0
        {
            return Err(FlightError::BadEnvelope {
                alpha_min_deg: self.alpha_band_deg.0,
                alpha_max_deg: self.alpha_band_deg.1,
            });
        }
        Ok(())
    }
}

/// Aerodynamic force and moment in the body frame for one state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct AeroForces {
    /// Body-axis force [N].
    pub force_body_n: [f64; 3],
    /// Body-axis moment [N m].
    pub moment_body_nm: [f64; 3],
    /// Angle of attack [rad].
    pub alpha_rad: f64,
    /// Sideslip [rad].
    pub beta_rad: f64,
    /// Mach number.
    pub mach: f64,
}

/// Evaluates the derivative table on an air-relative body velocity.
///
/// The envelope check is on the air-relative angle of attack, sideslip and
/// Mach; a state outside it is refused naming the field and the bound.
pub fn evaluate_aero(
    table: &AeroDerivativeTable,
    velocity_body_m_s: [f64; 3],
    omega_body_rad_s: [f64; 3],
    controls: &ControlInputs,
    density_kg_m3: f64,
    speed_of_sound_m_s: f64,
) -> Result<AeroForces, FlightError> {
    table.validate()?;
    if !density_kg_m3.is_finite() || density_kg_m3 <= 0.0 {
        return Err(FlightError::NonFiniteState {
            field: "density_kg_m3",
            value: density_kg_m3,
        });
    }
    if !speed_of_sound_m_s.is_finite() || speed_of_sound_m_s <= 0.0 {
        return Err(FlightError::NonFiniteState {
            field: "speed_of_sound_m_s",
            value: speed_of_sound_m_s,
        });
    }
    let [u, v, w] = velocity_body_m_s;
    for (field, value) in [
        ("velocity_body.u", u),
        ("velocity_body.v", v),
        ("velocity_body.w", w),
    ] {
        if !value.is_finite() {
            return Err(FlightError::NonFiniteState { field, value });
        }
    }
    let speed = (u * u + v * v + w * w).sqrt();
    if speed <= 0.0 || !speed.is_finite() {
        return Err(FlightError::OutOfEnvelope {
            field: "airspeed",
            value: format!("{speed} m/s"),
            bound: "aero forces need a positive airspeed".to_string(),
        });
    }
    let alpha = w.atan2(u);
    let beta = (v / speed).clamp(-1.0, 1.0).asin();
    let mach = speed / speed_of_sound_m_s;
    let alpha_deg = alpha.to_degrees();
    if alpha_deg < table.alpha_band_deg.0 || alpha_deg > table.alpha_band_deg.1 {
        return Err(FlightError::OutOfEnvelope {
            field: "alpha_deg",
            value: format!("{alpha_deg:.3}"),
            bound: format!(
                "[{}, {}] deg",
                table.alpha_band_deg.0, table.alpha_band_deg.1
            ),
        });
    }
    if beta.to_degrees().abs() > table.beta_band_deg {
        return Err(FlightError::OutOfEnvelope {
            field: "beta_deg",
            value: format!("{:.3}", beta.to_degrees()),
            bound: format!("+-{} deg", table.beta_band_deg),
        });
    }
    if mach > table.mach_max {
        return Err(FlightError::OutOfEnvelope {
            field: "mach",
            value: format!("{mach:.3}"),
            bound: format!("<= {}", table.mach_max),
        });
    }

    let [p, q, r] = omega_body_rad_s;
    for (field, value) in [
        ("omega_body.p", p),
        ("omega_body.q", q),
        ("omega_body.r", r),
    ] {
        if !value.is_finite() {
            return Err(FlightError::NonFiniteState { field, value });
        }
    }

    let q_dyn = 0.5 * density_kg_m3 * speed * speed;
    let q_bar = q_dyn * table.reference_area_m2;
    let qc = q_bar * table.mean_chord_m;
    let qb = q_bar * table.reference_span_m;
    let p_hat = p * table.reference_span_m / (2.0 * speed);
    let q_hat = q * table.mean_chord_m / (2.0 * speed);
    let r_hat = r * table.reference_span_m / (2.0 * speed);
    let de = controls.elevator_rad();
    let da = controls.aileron_rad();
    let dr = controls.rudder_rad();

    let cl = table.cl0 + table.cl_alpha * (alpha - table.alpha0_rad);
    let cd = table.cd0 + table.cd_k * cl * cl;
    let cy = table.cy0 + table.cy_beta * beta + table.cy_da * da + table.cy_dr * dr;

    let lift_n = q_bar * cl;
    let drag_n = q_bar * cd;
    let side_n = q_bar * cy;

    // Wind axes in body coordinates (see module docs).
    let (sa, ca) = alpha.sin_cos();
    let (sb, cb) = beta.sin_cos();
    let x_w = Vector3::new(ca * cb, sb, sa * cb);
    let z_w = Vector3::new(-sa, 0.0, ca);
    let y_w = Vector3::new(-ca * sb, cb, -sa * sb);
    let force = -drag_n * x_w + side_n * y_w - lift_n * z_w;

    let roll_moment = table.cl_moment0
        + table.cl_beta * beta
        + table.cl_p * p_hat
        + table.cl_r * r_hat
        + table.cl_da * da
        + table.cl_dr * dr;
    let pitch_moment = table.cm0
        + table.cm_alpha * (alpha - table.alpha0_rad)
        + table.cm_q * q_hat
        + table.cm_de * de;
    let yaw_moment = table.cn0
        + table.cn_beta * beta
        + table.cn_p * p_hat
        + table.cn_r * r_hat
        + table.cn_da * da
        + table.cn_dr * dr;

    Ok(AeroForces {
        force_body_n: [force.x, force.y, force.z],
        moment_body_nm: [qb * roll_moment, qc * pitch_moment, qb * yaw_moment],
        alpha_rad: alpha,
        beta_rad: beta,
        mach,
    })
}

// ---------------------------------------------------------------------------
// Controls and actuators
// ---------------------------------------------------------------------------

/// One reversible control surface with limits, rate limit and first-order lag.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ControlSurface {
    /// Current position [rad].
    pub position_rad: f64,
    /// Position limit `+-limit_rad` [rad].
    pub limit_rad: f64,
    /// Rate limit [rad/s] (zero means unlimited, stated).
    pub rate_limit_rad_s: f64,
    /// Lag time constant [s] (zero means the surface follows immediately).
    pub time_constant_s: f64,
}

/// Result of driving one surface to a command for one step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ControlStep {
    /// Position after the step [rad].
    pub position_rad: f64,
    /// Rate actually applied [rad/s].
    pub rate_rad_s: f64,
    /// True when the command was beyond the position limit (reported, not
    /// hidden).
    pub position_saturated: bool,
    /// True when the rate limit clipped the motion.
    pub rate_saturated: bool,
}

impl ControlSurface {
    /// Validates the surface numbers.
    pub fn validate(&self, name: &'static str) -> Result<(), FlightError> {
        let ok = [self.limit_rad, self.rate_limit_rad_s, self.time_constant_s]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            && self.limit_rad > 0.0
            && self.position_rad.is_finite()
            && self.position_rad.abs() <= self.limit_rad;
        if ok {
            Ok(())
        } else {
            Err(FlightError::BadControlSurface { name })
        }
    }

    /// Advances the surface toward `command_rad` over `dt_s`, reporting
    /// both limit saturations.
    pub fn step(&self, command_rad: f64, dt_s: f64) -> Result<ControlStep, FlightError> {
        if !command_rad.is_finite() {
            return Err(FlightError::NonFiniteState {
                field: "control command",
                value: command_rad,
            });
        }
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(FlightError::BadTimeStep(dt_s));
        }
        let position_saturated = command_rad.abs() > self.limit_rad;
        let target = command_rad.clamp(-self.limit_rad, self.limit_rad);
        let mut desired_rate = if self.time_constant_s > 0.0 {
            (target - self.position_rad) / self.time_constant_s
        } else {
            (target - self.position_rad) / dt_s
        };
        let mut rate_saturated = false;
        if self.rate_limit_rad_s > 0.0 && desired_rate.abs() > self.rate_limit_rad_s {
            desired_rate = desired_rate.signum() * self.rate_limit_rad_s;
            rate_saturated = true;
        }
        let mut next = self.position_rad + desired_rate * dt_s;
        // First-order lag exact solution when the rate limit did not bite.
        if self.time_constant_s > 0.0 && !rate_saturated {
            let decay = (-dt_s / self.time_constant_s).exp();
            next = target + (self.position_rad - target) * decay;
        }
        let applied_rate = (next - self.position_rad) / dt_s;
        let next = next.clamp(-self.limit_rad, self.limit_rad);
        Ok(ControlStep {
            position_rad: next,
            rate_rad_s: applied_rate,
            position_saturated,
            rate_saturated,
        })
    }
}

/// Commanded control positions. Angles are radians; throttle is `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct ControlInputs {
    /// Elevator stick command [rad] (positive trailing-edge down, nose up).
    pub elevator_rad: f64,
    /// Aileron stick command [rad] (positive right roll).
    pub aileron_rad: f64,
    /// Rudder pedal command [rad] (positive nose right).
    pub rudder_rad: f64,
    /// Throttle lever `[0, 1]`.
    pub throttle: f64,
}

impl ControlInputs {
    fn validate(&self) -> Result<(), FlightError> {
        for (field, value) in [
            ("elevator_rad", self.elevator_rad),
            ("aileron_rad", self.aileron_rad),
            ("rudder_rad", self.rudder_rad),
            ("throttle", self.throttle),
        ] {
            if !value.is_finite() {
                return Err(FlightError::NonFiniteState { field, value });
            }
        }
        Ok(())
    }

    fn elevator_rad(&self) -> f64 {
        self.elevator_rad
    }

    fn aileron_rad(&self) -> f64 {
        self.aileron_rad
    }

    fn rudder_rad(&self) -> f64 {
        self.rudder_rad
    }
}

/// Throttle/engine model seam (C2, and the plug point for a cycle model).
pub trait PropulsionModel {
    /// Thrust along body +x at the current throttle and atmosphere [N].
    fn thrust_n(&self, throttle: f64, density_kg_m3: f64) -> f64;
    /// Fuel flow [kg/s] at the current thrust and throttle.
    fn fuel_flow_kg_s(&self, thrust_n: f64, throttle: f64) -> f64;
}

/// Simple turbofan-like thrust/fuel model: thrust proportional to throttle
/// and density ratio, fuel flow proportional to thrust plus a linear throttle
/// term. Numbers are supplied by the caller, nothing is built in.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimpleEngine {
    /// Sea-level maximum static thrust [N].
    pub max_thrust_n: f64,
    /// Density at which `max_thrust_n` is rated [kg/m^3].
    pub rated_density_kg_m3: f64,
    /// Thrust-specific fuel consumption [kg/(N s)].
    pub tsfc_kg_per_n_s: f64,
    /// Idle fuel flow while the engine is running [kg/s].
    pub idle_fuel_flow_kg_s: f64,
}

impl PropulsionModel for SimpleEngine {
    fn thrust_n(&self, throttle: f64, density_kg_m3: f64) -> f64 {
        self.max_thrust_n * throttle.clamp(0.0, 1.0) * density_kg_m3 / self.rated_density_kg_m3
    }

    fn fuel_flow_kg_s(&self, thrust_n: f64, throttle: f64) -> f64 {
        self.tsfc_kg_per_n_s * thrust_n.abs() + self.idle_fuel_flow_kg_s * throttle.clamp(0.0, 1.0)
    }
}

impl SimpleEngine {
    /// Validates the engine numbers.
    pub fn validate(&self) -> Result<(), FlightError> {
        let ok = self.max_thrust_n.is_finite()
            && self.max_thrust_n > 0.0
            && self.rated_density_kg_m3.is_finite()
            && self.rated_density_kg_m3 > 0.0
            && self.tsfc_kg_per_n_s.is_finite()
            && self.tsfc_kg_per_n_s >= 0.0
            && self.idle_fuel_flow_kg_s.is_finite()
            && self.idle_fuel_flow_kg_s >= 0.0;
        if ok {
            Ok(())
        } else {
            Err(FlightError::BadPropulsion(
                "engine numbers must be finite, with positive max thrust and rated density"
                    .to_string(),
            ))
        }
    }
}

// ---------------------------------------------------------------------------
// State and model
// ---------------------------------------------------------------------------

/// Full 6-DoF aircraft state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlightState {
    /// NED position [m].
    pub position_ned_m: [f64; 3],
    /// Body-axis velocity relative to the NED frame [m/s].
    pub velocity_body_m_s: [f64; 3],
    /// Body-to-NED attitude.
    pub attitude: Attitude,
    /// Body angular rates `(p, q, r)` [rad/s].
    pub omega_body_rad_s: [f64; 3],
    /// Fuel mass [kg].
    pub fuel_kg: f64,
    /// Simulation time [s].
    pub time_s: f64,
}

impl FlightState {
    fn validate(&self) -> Result<(), FlightError> {
        for (i, v) in self.position_ned_m.iter().enumerate() {
            if !v.is_finite() {
                return Err(FlightError::NonFiniteState {
                    field: "position_ned_m[i]",
                    value: self.position_ned_m[i],
                });
            }
            let _ = i;
        }
        for v in self.velocity_body_m_s.iter() {
            if !v.is_finite() {
                return Err(FlightError::NonFiniteState {
                    field: "velocity_body_m_s[i]",
                    value: *v,
                });
            }
        }
        for (field, value) in [
            ("omega_body.p", self.omega_body_rad_s[0]),
            ("omega_body.q", self.omega_body_rad_s[1]),
            ("omega_body.r", self.omega_body_rad_s[2]),
        ] {
            if !value.is_finite() {
                return Err(FlightError::NonFiniteState { field, value });
            }
        }
        for (field, value) in [("fuel_kg", self.fuel_kg), ("time_s", self.time_s)] {
            if !value.is_finite() || value < 0.0 {
                return Err(FlightError::NonFiniteState { field, value });
            }
        }
        self.attitude.normalized()?;
        Ok(())
    }

    /// NED air-relative velocity given a NED wind vector [m/s].
    pub fn air_relative_ned(&self, wind_ned_m_s: [f64; 3]) -> Result<[f64; 3], FlightError> {
        let r = self.attitude.to_rotation()?;
        let v_body = Vector3::from_row_slice(&self.velocity_body_m_s);
        let v_ned = r * v_body;
        Ok([
            v_ned.x - wind_ned_m_s[0],
            v_ned.y - wind_ned_m_s[1],
            v_ned.z - wind_ned_m_s[2],
        ])
    }

    /// NED ground velocity [m/s].
    pub fn ground_velocity_ned(&self) -> Result<[f64; 3], FlightError> {
        let r = self.attitude.to_rotation()?;
        let v = r * Vector3::from_row_slice(&self.velocity_body_m_s);
        Ok([v.x, v.y, v.z])
    }
}

/// Environment: wind in NED [m/s].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FlightEnvironment {
    /// Wind velocity in NED [m/s].
    pub wind_ned_m_s: [f64; 3],
}

impl FlightEnvironment {
    fn validate(&self) -> Result<(), FlightError> {
        for v in self.wind_ned_m_s.iter() {
            if !v.is_finite() {
                return Err(FlightError::NonFiniteState {
                    field: "wind_ned_m_s[i]",
                    value: *v,
                });
            }
        }
        Ok(())
    }
}

/// Right-hand side of the 14-state system:
/// `[pos_ned(3), vel_body(3), quat(4), omega_body(3), fuel(1)]`.
pub type FlightDerivative = [f64; 14];

/// The aircraft model: mass properties, aero table, surfaces and engine.
#[derive(Debug, Clone)]
pub struct FlightModel {
    /// Dry mass (with no fuel) [kg].
    pub dry_mass_kg: f64,
    /// Body inertia at the reference mass; scaled with total mass.
    pub mass_properties: MassProperties,
    /// Aerodynamic derivative table.
    pub aero: AeroDerivativeTable,
    /// Elevator surface.
    pub elevator: ControlSurface,
    /// Aileron surface.
    pub aileron: ControlSurface,
    /// Rudder surface.
    pub rudder: ControlSurface,
    /// Engine model.
    pub engine: SimpleEngine,
    /// ISA delta-temperature used with the state's own geometric altitude
    /// (pressure altitude is set equal to geometric for the model).
    pub atmosphere: AtmosphereCondition,
    /// Gravity [m/s^2].
    pub gravity_m_s2: f64,
}

impl FlightModel {
    /// Validates every model input.
    pub fn validate(&self) -> Result<(), FlightError> {
        if !self.dry_mass_kg.is_finite() || self.dry_mass_kg <= 0.0 {
            return Err(FlightError::BadMass(self.dry_mass_kg));
        }
        self.mass_properties.validate()?;
        self.aero.validate()?;
        self.elevator.validate("elevator")?;
        self.aileron.validate("aileron")?;
        self.rudder.validate("rudder")?;
        self.engine.validate()?;
        if !self.gravity_m_s2.is_finite() || self.gravity_m_s2 <= 0.0 {
            return Err(FlightError::BadMass(self.gravity_m_s2));
        }
        Ok(())
    }

    /// Total current mass [kg].
    pub fn total_mass_kg(&self, state: &FlightState) -> Result<f64, FlightError> {
        let mass = self.dry_mass_kg + state.fuel_kg;
        if !mass.is_finite() || mass <= 0.0 {
            return Err(FlightError::BadMass(mass));
        }
        Ok(mass)
    }

    /// Density [kg/m^3] and speed of sound [m/s] at the state's geometric
    /// altitude, from the shared ISA model.
    pub fn ambient(&self, state: &FlightState) -> Result<(f64, f64), FlightError> {
        let geometric_altitude_m = -state.position_ned_m[2];
        let condition = AtmosphereCondition {
            geometric_altitude_m,
            pressure_altitude_m: geometric_altitude_m,
            temperature_offset_k: self.atmosphere.temperature_offset_k,
        };
        let atmo = condition.evaluate()?;
        Ok((atmo.density_kg_m3, atmo.speed_of_sound_m_s))
    }

    /// The 14-state derivative at a given state and command.
    pub fn derivatives(
        &self,
        state: &FlightState,
        controls: &ControlInputs,
        env: &FlightEnvironment,
    ) -> Result<FlightDerivative, FlightError> {
        self.validate()?;
        state.validate()?;
        controls.validate()?;
        env.validate()?;
        if state.fuel_kg <= 0.0 && controls.throttle > 0.0 {
            return Err(FlightError::OutOfFuel(state.fuel_kg));
        }
        let mass = self.total_mass_kg(state)?;
        let inertia = self.mass_properties.tensor_at_mass(mass)?;
        let inv_inertia = inertia.try_inverse().ok_or(FlightError::BadInertia {
            ixx: self.mass_properties.ixx,
            iyy: self.mass_properties.iyy,
            izz: self.mass_properties.izz,
            ixz: self.mass_properties.ixz,
        })?;

        let (density, sound_speed) = self.ambient(state)?;
        let rotation = state.attitude.to_rotation()?;
        let air_ned = state.air_relative_ned(env.wind_ned_m_s)?;
        let air_body = rotation.transpose() * Vector3::from_row_slice(&air_ned);

        let aero = evaluate_aero(
            &self.aero,
            [air_body.x, air_body.y, air_body.z],
            state.omega_body_rad_s,
            controls,
            density,
            sound_speed,
        )?;

        let thrust = self.engine.thrust_n(controls.throttle, density);
        let fuel_flow = self.engine.fuel_flow_kg_s(thrust, controls.throttle);

        let force_body = Vector3::new(
            aero.force_body_n[0] + thrust,
            aero.force_body_n[1],
            aero.force_body_n[2],
        );
        let moment_body = Vector3::from_row_slice(&aero.moment_body_nm);
        let v_body = Vector3::from_row_slice(&state.velocity_body_m_s);
        let omega = Vector3::from_row_slice(&state.omega_body_rad_s);
        let gravity_body = rotation.transpose() * Vector3::new(0.0, 0.0, self.gravity_m_s2);

        let accel_body = force_body / mass + gravity_body - omega.cross(&v_body);
        let omega_dot = inv_inertia * (moment_body - omega.cross(&(inertia * omega)));

        let ground_ned = rotation * v_body;
        let q_dot = state.attitude.normalized()?.derivative(state.omega_body_rad_s);

        let mut d = [0.0_f64; 14];
        d[0..3].copy_from_slice(&[ground_ned.x, ground_ned.y, ground_ned.z]);
        d[3..6].copy_from_slice(&[accel_body.x, accel_body.y, accel_body.z]);
        d[6..10].copy_from_slice(&[q_dot.w, q_dot.x, q_dot.y, q_dot.z]);
        d[10..13].copy_from_slice(&[omega_dot.x, omega_dot.y, omega_dot.z]);
        d[13] = -fuel_flow;
        Ok(d)
    }

    fn pack(state: &FlightState) -> [f64; 14] {
        let mut y = [0.0_f64; 14];
        y[0..3].copy_from_slice(&state.position_ned_m);
        y[3..6].copy_from_slice(&state.velocity_body_m_s);
        y[6] = state.attitude.w;
        y[7] = state.attitude.x;
        y[8] = state.attitude.y;
        y[9] = state.attitude.z;
        y[10..13].copy_from_slice(&state.omega_body_rad_s);
        y[13] = state.fuel_kg;
        y
    }

    fn unpack(y: &[f64; 14], time_s: f64) -> Result<FlightState, FlightError> {
        Ok(FlightState {
            position_ned_m: [y[0], y[1], y[2]],
            velocity_body_m_s: [y[3], y[4], y[5]],
            attitude: Attitude {
                w: y[6],
                x: y[7],
                y: y[8],
                z: y[9],
            }
            .normalized()?,
            omega_body_rad_s: [y[10], y[11], y[12]],
            fuel_kg: y[13],
            time_s,
        })
    }

    /// One fixed-step RK4 step of length `dt_s`.
    pub fn step(
        &self,
        state: &FlightState,
        controls: &ControlInputs,
        env: &FlightEnvironment,
        dt_s: f64,
    ) -> Result<FlightState, FlightError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(FlightError::BadTimeStep(dt_s));
        }
        let y = Self::pack(state);
        let add = |base: &[f64; 14], k: &FlightDerivative, h: f64| -> [f64; 14] {
            let mut out = [0.0; 14];
            for i in 0..14 {
                out[i] = base[i] + h * k[i];
            }
            out
        };
        let eval = |yy: &[f64; 14], t: f64| -> Result<FlightDerivative, FlightError> {
            let s = Self::unpack(yy, t)?;
            self.derivatives(&s, controls, env)
        };
        let k1 = eval(&y, state.time_s)?;
        let y2 = add(&y, &k1, 0.5 * dt_s);
        let k2 = eval(&y2, state.time_s + 0.5 * dt_s)?;
        let y3 = add(&y, &k2, 0.5 * dt_s);
        let k3 = eval(&y3, state.time_s + 0.5 * dt_s)?;
        let y4 = add(&y, &k3, dt_s);
        let k4 = eval(&y4, state.time_s + dt_s)?;
        let mut yn = [0.0; 14];
        for i in 0..14 {
            yn[i] = y[i] + dt_s / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        // Fuel cannot go negative inside one step: refuse by name rather
        // than silently truncating the tank.
        if yn[13] < 0.0 {
            return Err(FlightError::OutOfFuel(yn[13]));
        }
        Self::unpack(&yn, state.time_s + dt_s)
    }

    /// Integrates for `duration_s` at a fixed step; returns every sample
    /// including the initial state.
    pub fn simulate(
        &self,
        initial: &FlightState,
        controls: &ControlInputs,
        env: &FlightEnvironment,
        dt_s: f64,
        duration_s: f64,
    ) -> Result<Vec<FlightState>, FlightError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(FlightError::BadTimeStep(dt_s));
        }
        if !duration_s.is_finite() || duration_s < 0.0 {
            return Err(FlightError::BadTimeStep(duration_s));
        }
        let steps = (duration_s / dt_s).round() as usize;
        let mut out = Vec::with_capacity(steps + 1);
        let mut s = *initial;
        out.push(s);
        for _ in 0..steps {
            s = self.step(&s, controls, env, dt_s)?;
            out.push(s);
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Trim (C2)
// ---------------------------------------------------------------------------

/// A converged (or honestly unconverged) straight-and-level trim point.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TrimResult {
    /// Angle of attack [rad].
    pub alpha_rad: f64,
    /// Elevator deflection [rad].
    pub elevator_rad: f64,
    /// Throttle `[0, 1]`.
    pub throttle: f64,
    /// Body-axis force residuals `[x, y, z]` divided by weight.
    pub force_residual: [f64; 3],
    /// Pitch moment residual divided by `q S c`.
    pub moment_residual: f64,
    /// Iterations taken.
    pub iterations: usize,
    /// True when the residual norm is below `1e-9`.
    pub converged: bool,
    /// The trimmed state at the given airspeed and altitude.
    pub state: FlightState,
}

impl FlightModel {
    /// Straight-and-level trim at airspeed `airspeed_m_s`, altitude
    /// `altitude_m` (geometric), heading north, zero wind.
    ///
    /// Unknowns are `[alpha, elevator, throttle]`; residuals are body x and
    /// z force over weight and pitch moment over `q S c`. Damped Newton with
    /// a finite-difference Jacobian. Saturation of elevator or throttle is
    /// respected (the step is clamped), so a configuration that needs more
    /// control than it has reports `converged: false` with its residual
    /// rather than a fabricated answer.
    pub fn trim_level(
        &self,
        airspeed_m_s: f64,
        altitude_m: f64,
        fuel_kg: f64,
    ) -> Result<TrimResult, FlightError> {
        self.validate()?;
        if !airspeed_m_s.is_finite() || airspeed_m_s <= 0.0 {
            return Err(FlightError::BadTrimAirspeed(airspeed_m_s));
        }
        if !altitude_m.is_finite() {
            return Err(FlightError::NonFiniteState {
                field: "altitude_m",
                value: altitude_m,
            });
        }
        if fuel_kg < 0.0 || !fuel_kg.is_finite() {
            return Err(FlightError::NonFiniteState {
                field: "fuel_kg",
                value: fuel_kg,
            });
        }
        let base = FlightState {
            position_ned_m: [0.0, 0.0, -altitude_m],
            velocity_body_m_s: [airspeed_m_s, 0.0, 0.0],
            attitude: Attitude::identity(),
            omega_body_rad_s: [0.0, 0.0, 0.0],
            fuel_kg,
            time_s: 0.0,
        };
        let mass = self.total_mass_kg(&base)?;
        let (density, sound_speed) = self.ambient(&base)?;
        let q_bar = 0.5 * density * airspeed_m_s * airspeed_m_s * self.aero.reference_area_m2;

        let residuals = |x: [f64; 3]| -> Result<[f64; 3], FlightError> {
            let mut s = base;
            let (sa, ca) = x[0].sin_cos();
            s.velocity_body_m_s = [airspeed_m_s * ca, 0.0, airspeed_m_s * sa];
            let controls = ControlInputs {
                elevator_rad: x[1],
                aileron_rad: 0.0,
                rudder_rad: 0.0,
                throttle: x[2],
            };
            let aero = evaluate_aero(
                &self.aero,
                s.velocity_body_m_s,
                s.omega_body_rad_s,
                &controls,
                density,
                sound_speed,
            )?;
            let thrust = self.engine.thrust_n(controls.throttle, density);
            // Attitude is identity, so gravity in body is (0, 0, +g).
            let weight = mass * self.gravity_m_s2;
            let fx = aero.force_body_n[0] + thrust;
            let fz = aero.force_body_n[2] + weight;
            Ok([fx / weight, fz / weight, aero.moment_body_nm[1] / q_bar / self.aero.mean_chord_m])
        };

        let norm = |r: &[f64; 3]| (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        let mut x = [0.0_f64, 0.0, 0.4];
        let mut iterations = 0usize;
        let mut f = residuals(x)?;
        let mut stalled = false;
        while norm(&f) > 1e-9 && iterations < 50 {
            iterations += 1;
            let h = 1e-7;
            let mut jac = DMatrix::<f64>::zeros(3, 3);
            for col in 0..3 {
                let mut xp = x;
                xp[col] += h;
                let fp = residuals(xp)?;
                for row in 0..3 {
                    jac[(row, col)] = (fp[row] - f[row]) / h;
                }
            }
            let rhs = -nalgebra::DVector::from_row_slice(&f);
            let step = match jac.lu().solve(&rhs) {
                Some(s) if s.iter().all(|v| v.is_finite()) => s,
                _ => {
                    stalled = true;
                    break;
                }
            };
            // Damped Newton: halve the step until the residual falls.
            let mut lambda = 1.0;
            let mut accepted = false;
            for _ in 0..14 {
                let trial = [
                    x[0] + lambda * step[0],
                    (x[1] + lambda * step[1])
                        .clamp(-self.elevator.limit_rad, self.elevator.limit_rad),
                    (x[2] + lambda * step[2]).clamp(0.0, 1.0),
                ];
                if let Ok(ft) = residuals(trial) {
                    if norm(&ft) < norm(&f) {
                        x = trial;
                        f = ft;
                        accepted = true;
                        break;
                    }
                }
                lambda *= 0.5;
            }
            if !accepted {
                stalled = true;
                break;
            }
        }
        let _ = stalled;
        let mut state = base;
        let (sa, ca) = x[0].sin_cos();
        state.velocity_body_m_s = [airspeed_m_s * ca, 0.0, airspeed_m_s * sa];
        Ok(TrimResult {
            alpha_rad: x[0],
            elevator_rad: x[1],
            throttle: x[2],
            force_residual: [f[0], 0.0, f[1]],
            moment_residual: f[2],
            iterations,
            converged: norm(&f) <= 1e-9,
            state,
        })
    }
}

/// Standard gravity, re-exported so a caller need not import the ISA module.
pub const FLIGHT_GRAVITY_M_S2: f64 = ISA_G0_M_S2;

#[cfg(test)]
mod tests {
    use super::*;

    fn test_table() -> AeroDerivativeTable {
        // Synthetic transport-like derivative set for model-level tests
        // only; not a validated aircraft. Signs follow the usual
        // conventions: CL_alpha > 0, Cm_alpha < 0, Cn_beta > 0, Cl_p < 0,
        // Cl_beta < 0, Cn_r < 0.
        AeroDerivativeTable {
            reference_area_m2: 30.0,
            reference_span_m: 16.0,
            mean_chord_m: 2.0,
            cl0: 0.2,
            cl_alpha: 5.0,
            alpha0_rad: 0.0,
            cd0: 0.02,
            cd_k: 0.05,
            cm0: 0.0,
            cm_alpha: -1.0,
            cm_q: -12.0,
            cm_de: -1.2,
            cy0: 0.0,
            cy_beta: -0.8,
            cy_da: 0.0,
            cy_dr: 0.2,
            cl_moment0: 0.0,
            cl_beta: -0.08,
            cl_p: -0.45,
            cl_r: 0.1,
            cl_da: 0.12,
            cl_dr: 0.01,
            cn0: 0.0,
            cn_beta: 0.15,
            cn_p: -0.02,
            cn_r: -0.12,
            cn_da: -0.01,
            cn_dr: -0.07,
            alpha_band_deg: (-5.0, 15.0),
            beta_band_deg: 15.0,
            mach_max: 0.7,
        }
    }

    fn test_model() -> FlightModel {
        FlightModel {
            dry_mass_kg: 9000.0,
            mass_properties: MassProperties {
                reference_mass_kg: 9000.0,
                ixx: 12_000.0,
                iyy: 40_000.0,
                izz: 45_000.0,
                ixz: 500.0,
            },
            aero: test_table(),
            elevator: ControlSurface {
                position_rad: 0.0,
                limit_rad: 0.35,
                rate_limit_rad_s: 0.6,
                time_constant_s: 0.05,
            },
            aileron: ControlSurface {
                position_rad: 0.0,
                limit_rad: 0.35,
                rate_limit_rad_s: 1.5,
                time_constant_s: 0.05,
            },
            rudder: ControlSurface {
                position_rad: 0.0,
                limit_rad: 0.4,
                rate_limit_rad_s: 1.0,
                time_constant_s: 0.05,
            },
            engine: SimpleEngine {
                max_thrust_n: 60_000.0,
                rated_density_kg_m3: 1.225,
                tsfc_kg_per_n_s: 1.8e-5,
                idle_fuel_flow_kg_s: 0.05,
            },
            atmosphere: AtmosphereCondition::default(),
            gravity_m_s2: ISA_G0_M_S2,
        }
    }

    fn zero_moments(model: &mut FlightModel) {
        let a = &mut model.aero;
        a.cm0 = 0.0;
        a.cm_alpha = 0.0;
        a.cm_q = 0.0;
        a.cm_de = 0.0;
        a.cl_moment0 = 0.0;
        a.cl_beta = 0.0;
        a.cl_p = 0.0;
        a.cl_r = 0.0;
        a.cl_da = 0.0;
        a.cl_dr = 0.0;
        a.cn0 = 0.0;
        a.cn_beta = 0.0;
        a.cn_p = 0.0;
        a.cn_r = 0.0;
        a.cn_da = 0.0;
        a.cn_dr = 0.0;
    }

    fn steady_state(model: &FlightModel, airspeed: f64, altitude: f64, fuel: f64) -> FlightState {
        model.trim_level(airspeed, altitude, fuel).unwrap().state
    }

    #[test]
    fn quaternion_round_trips_euler_and_rotates_consistently() {
        let q = Attitude::from_euler(0.3, -0.2, 1.1);
        let (r, p, y) = q.to_euler().unwrap();
        assert!((r - 0.3).abs() < 1e-12);
        assert!((p + 0.2).abs() < 1e-12);
        assert!((y - 1.1).abs() < 1e-12);
        // Orthonormal with det +1.
        let m = q.to_rotation().unwrap();
        let prod = m.transpose() * m;
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((prod[(i, j)] - want).abs() < 1e-12);
            }
        }
        assert!((m.determinant() - 1.0).abs() < 1e-12);
        // Rotating a vector then rotating back is identity.
        let v = Vector3::new(1.0, 2.0, -3.0);
        let back = m.transpose() * (m * v);
        assert!((back - v).norm() < 1e-12);
    }

    #[test]
    fn torque_free_rigid_body_conserves_angular_momentum_and_kinetic_energy() {
        let mut model = test_model();
        zero_moments(&mut model);
        // Tumbling carries the body through large angles of attack; widen the
        // table's envelope for this test only (the check is rotational).
        model.aero.alpha_band_deg = (-180.0, 180.0);
        model.aero.beta_band_deg = 90.0;
        model.aero.mach_max = 10.0;
        // No gravity contribution: the check is rotational only.
        model.gravity_m_s2 = 1e-12;
        let initial = FlightState {
            position_ned_m: [0.0, 0.0, 0.0],
            velocity_body_m_s: [100.0, 0.0, 0.0],
            attitude: Attitude::identity(),
            omega_body_rad_s: [0.05, -1.2, 0.4],
            fuel_kg: 0.0,
            time_s: 0.0,
        };
        let inertia = model
            .mass_properties
            .tensor_at_mass(model.dry_mass_kg)
            .unwrap();
        let omega0 = Vector3::new(0.05, -1.2, 0.4);
        let l0 = inertia * omega0;
        let ke0 = 0.5 * omega0.dot(&l0);
        let states = model
            .simulate(
                &initial,
                &ControlInputs::default(),
                &FlightEnvironment::default(),
                0.001,
                0.5,
            )
            .unwrap();
        for s in &states {
            let w = Vector3::from_row_slice(&s.omega_body_rad_s);
            let l = inertia * w;
            assert!(
                (l.norm() - l0.norm()).abs() / l0.norm() < 1e-9,
                "|L| drifted to {}",
                l.norm()
            );
            assert!((0.5 * w.dot(&l) - ke0).abs() / ke0 < 1e-9, "KE drifted");
        }
    }

    #[test]
    fn ballistic_trajectory_matches_the_analytic_parabola() {
        let mut model = test_model();
        // Zero aero forces: no lift, no drag, no side force. Thrust is zero
        // because the throttle stays at zero.
        model.aero.cl0 = 0.0;
        model.aero.cl_alpha = 0.0;
        model.aero.cd0 = 0.0;
        model.aero.cd_k = 0.0;
        model.aero.cy_beta = 0.0;
        model.aero.cy_dr = 0.0;
        zero_moments(&mut model);
        let initial = FlightState {
            position_ned_m: [0.0, 0.0, -1000.0],
            velocity_body_m_s: [60.0, 0.0, -5.0],
            attitude: Attitude::identity(),
            omega_body_rad_s: [0.0, 0.0, 0.0],
            fuel_kg: 0.0,
            time_s: 0.0,
        };
        let dt = 0.001;
        let t = 2.0;
        let states = model
            .simulate(
                &initial,
                &ControlInputs::default(),
                &FlightEnvironment::default(),
                dt,
                t,
            )
            .unwrap();
        let s = states.last().unwrap();
        let g = model.gravity_m_s2;
        assert!((s.position_ned_m[0] - 60.0 * t).abs() < 1e-9);
        assert!(s.position_ned_m[1].abs() < 1e-12);
        let z_exact = -1000.0 + (-5.0) * t + 0.5 * g * t * t;
        assert!((s.position_ned_m[2] - z_exact).abs() < 1e-8);
        assert!((s.velocity_body_m_s[0] - 60.0).abs() < 1e-9);
        assert!((s.velocity_body_m_s[2] - (-5.0 + g * t)).abs() < 1e-8);
    }

    #[test]
    fn coordinated_level_turn_satisfies_the_steady_turn_relation() {
        let mut model = test_model();
        let phi = 30.0_f64.to_radians();
        let speed = 60.0;
        let mass = model.total_mass_kg(&FlightState {
            position_ned_m: [0.0, 0.0, -2000.0],
            velocity_body_m_s: [speed, 0.0, 0.0],
            attitude: Attitude::identity(),
            omega_body_rad_s: [0.0; 3],
            fuel_kg: 0.0,
            time_s: 0.0,
        })
        .unwrap();
        let g = model.gravity_m_s2;
        let (density, _) = model
            .ambient(&FlightState {
                position_ned_m: [0.0, 0.0, -2000.0],
                velocity_body_m_s: [speed, 0.0, 0.0],
                attitude: Attitude::identity(),
                omega_body_rad_s: [0.0; 3],
                fuel_kg: 0.0,
                time_s: 0.0,
            })
            .unwrap();
        let q_bar = 0.5 * density * speed * speed * model.aero.reference_area_m2;
        let cl_needed = mass * g / (phi.cos() * q_bar);
        // Pure lift, no drag, no moments: this isolates the frame and
        // gravity terms in the equations of motion. Axisymmetric inertia
        // (I_xz = 0, I_zz = I_yy) so a steady turn is torque-free: with
        // unequal I_yy/I_zz, Euler's equation needs a moment to balance
        // omega x (I omega) for a constant body-axis rate vector.
        zero_moments(&mut model);
        model.mass_properties.ixz = 0.0;
        model.mass_properties.izz = model.mass_properties.iyy;
        model.aero.cl0 = cl_needed;
        model.aero.cl_alpha = 0.0;
        model.aero.cd0 = 0.0;
        model.aero.cd_k = 0.0;
        model.aero.cy_beta = 0.0;
        model.aero.cy_dr = 0.0;
        let psi_dot = g * phi.tan() / speed;
        let initial = FlightState {
            position_ned_m: [0.0, 0.0, -2000.0],
            velocity_body_m_s: [speed, 0.0, 0.0],
            attitude: Attitude::from_euler(phi, 0.0, 0.0),
            omega_body_rad_s: [0.0, psi_dot * phi.sin(), psi_dot * phi.cos()],
            fuel_kg: 0.0,
            time_s: 0.0,
        };
        let env = FlightEnvironment::default();
        let controls = ControlInputs::default();
        let d = model.derivatives(&initial, &controls, &env).unwrap();
        for (i, name) in ["x", "y", "z"].iter().enumerate() {
            assert!(d[3 + i].abs() < 1e-8, "{name} accel {} should vanish", d[3 + i]);
        }
        for (i, name) in ["p", "q", "r"].iter().enumerate() {
            assert!(d[10 + i].abs() < 1e-8, "{name} rate accel should vanish");
        }
        // Integrate for 2 s: altitude, speed and heading rate hold.
        let states = model.simulate(&initial, &controls, &env, 0.002, 2.0).unwrap();
        let end = states.last().unwrap();
        let (_, _, yaw_end) = end.attitude.to_euler().unwrap();
        let heading_rate = yaw_end / 2.0;
        assert!(
            (heading_rate - psi_dot).abs() < 1e-4,
            "heading rate {heading_rate} vs g tan(phi)/V {psi_dot}"
        );
        assert!((end.position_ned_m[2] + 2000.0).abs() < 0.05, "altitude drifted");
        let speed_end = Vector3::from_row_slice(&end.velocity_body_m_s).norm();
        assert!((speed_end - speed).abs() < 1e-4, "speed drifted to {speed_end}");
    }

    #[test]
    fn trim_level_drives_the_force_and_pitch_residuals_to_zero() {
        let model = test_model();
        let trim = model.trim_level(120.0, 2000.0, 1500.0).unwrap();
        assert!(
            trim.converged,
            "trim did not converge: residual {:?} / {}",
            trim.force_residual, trim.moment_residual
        );
        assert!(trim.iterations < 30);
        assert!(trim.alpha_rad > 0.0 && trim.alpha_rad < 0.2);
        assert!(trim.elevator_rad.abs() <= model.elevator.limit_rad);
        assert!((0.0..=1.0).contains(&trim.throttle));
        // The trimmed state's derivatives have no body acceleration or pitch
        // acceleration (zero rates), up to the residual.
        let controls = ControlInputs {
            elevator_rad: trim.elevator_rad,
            throttle: trim.throttle,
            ..Default::default()
        };
        let d = model
            .derivatives(&trim.state, &controls, &FlightEnvironment::default())
            .unwrap();
        for (i, value) in d.iter().enumerate().take(6).skip(3) {
            assert!(value.abs() < 1e-6, "body accel {} = {}", i - 3, value);
        }
        assert!(d[11].abs() < 1e-6, "pitch accel {}", d[11]);
        println!(
            "trim: alpha {:.4} deg, elevator {:.4} deg, throttle {:.4}, {} iterations",
            trim.alpha_rad.to_degrees(),
            trim.elevator_rad.to_degrees(),
            trim.throttle,
            trim.iterations
        );
    }

    #[test]
    fn aero_derivatives_have_the_physical_signs() {
        let table = test_table();
        let controls = ControlInputs::default();
        let rho = 1.225;
        let a = 340.0;
        let cl_of = |alpha: f64| -> f64 {
            let v = [200.0 * alpha.cos(), 0.0, 200.0 * alpha.sin()];
            let f = evaluate_aero(&table, v, [0.0; 3], &controls, rho, a).unwrap();
            let lift = -f.force_body_n[2] * alpha.cos() + f.force_body_n[0] * alpha.sin();
            let q_bar = 0.5 * rho * 200.0_f64.powi(2) * table.reference_area_m2;
            lift / q_bar
        };
        let alpha0 = 0.05;
        let h1 = 1e-4;
        let h2 = 1e-5;
        let d1 = (cl_of(alpha0 + h1) - cl_of(alpha0 - h1)) / (2.0 * h1);
        let d2 = (cl_of(alpha0 + h2) - cl_of(alpha0 - h2)) / (2.0 * h2);
        assert!((d1 - table.cl_alpha).abs() < 1e-6, "CL_alpha {d1}");
        assert!((d2 - table.cl_alpha).abs() < 1e-6, "CL_alpha {d2}");
        // Damping/stability signs.
        assert!(table.cl_p < 0.0 && table.cn_r < 0.0 && table.cl_beta < 0.0);
        assert!(table.cn_beta > 0.0 && table.cm_q < 0.0 && table.cm_alpha < 0.0);
        assert!(table.cl_alpha > 0.0);
        // Roll damping and yaw damping oppose the rate; dihedral roll and
        // weathercock yaw respond to sideslip in the right direction.
        let base = evaluate_aero(&table, [200.0, 0.0, 0.0], [0.0; 3], &controls, rho, a).unwrap();
        let rolled =
            evaluate_aero(&table, [200.0, 0.0, 0.0], [0.02, 0.0, 0.0], &controls, rho, a).unwrap();
        assert!(rolled.moment_body_nm[0] < base.moment_body_nm[0]);
        let yawed =
            evaluate_aero(&table, [200.0, 0.0, 0.0], [0.0, 0.0, 0.02], &controls, rho, a).unwrap();
        assert!(yawed.moment_body_nm[2] < base.moment_body_nm[2]);
        let side = evaluate_aero(
            &table,
            [200.0, 200.0 * 0.06, 0.0],
            [0.0; 3],
            &controls,
            rho,
            a,
        )
        .unwrap();
        assert!(side.beta_rad > 0.0);
        assert!(table.cl_beta * side.beta_rad < 0.0, "right sideslip rolls left");
        assert!(table.cn_beta * side.beta_rad > 0.0, "right sideslip yaws right");
    }

    #[test]
    fn envelope_violations_and_bad_inputs_are_refused_by_name() {
        let model = test_model();
        let controls = ControlInputs::default();
        let env = FlightEnvironment::default();
        let s0 = steady_state(&model, 100.0, 1000.0, 100.0);
        // Angle of attack past the band.
        let mut s = s0;
        s.velocity_body_m_s[2] = 100.0 * 0.6; // alpha ~ 31 deg
        let err = model.derivatives(&s, &controls, &env).unwrap_err();
        assert!(
            matches!(err, FlightError::OutOfEnvelope { field: "alpha_deg", .. }),
            "{err:?}"
        );
        // Mach past the ceiling.
        let mut fast = s0;
        fast.velocity_body_m_s = [300.0, 0.0, 0.0];
        let err = model.derivatives(&fast, &controls, &env).unwrap_err();
        assert!(
            matches!(err, FlightError::OutOfEnvelope { field: "mach", .. }),
            "{err:?}"
        );
        // Sideslip past the band.
        let mut side = s0;
        side.velocity_body_m_s[1] = 100.0 * 0.5;
        let err = model.derivatives(&side, &controls, &env).unwrap_err();
        assert!(
            matches!(err, FlightError::OutOfEnvelope { field: "beta_deg", .. }),
            "{err:?}"
        );
        // Non-positive-definite inertia.
        let mut bad = model.clone();
        bad.mass_properties.ixx = -1.0;
        assert!(matches!(bad.validate(), Err(FlightError::BadInertia { .. })));
        // Bad time step.
        assert!(matches!(
            model.step(&s0, &controls, &env, 0.0),
            Err(FlightError::BadTimeStep(_))
        ));
        assert!(matches!(
            model.step(&s0, &controls, &env, f64::NAN),
            Err(FlightError::BadTimeStep(_))
        ));
        // Empty tank with throttle open.
        let mut dry = s0;
        dry.fuel_kg = 0.0;
        let open = ControlInputs {
            throttle: 0.5,
            ..Default::default()
        };
        assert!(matches!(
            model.derivatives(&dry, &open, &env),
            Err(FlightError::OutOfFuel(_))
        ));
        // Non-finite control command.
        let nan_controls = ControlInputs {
            elevator_rad: f64::NAN,
            ..Default::default()
        };
        assert!(matches!(
            model.derivatives(&s0, &nan_controls, &env),
            Err(FlightError::NonFiniteState {
                field: "elevator_rad",
                ..
            })
        ));
        // Non-finite wind.
        let bad_env = FlightEnvironment {
            wind_ned_m_s: [0.0, f64::INFINITY, 0.0],
        };
        assert!(matches!(
            model.derivatives(&s0, &controls, &bad_env),
            Err(FlightError::NonFiniteState {
                field: "wind_ned_m_s[i]",
                ..
            })
        ));
        // Trim airspeed.
        assert!(matches!(
            model.trim_level(0.0, 1000.0, 100.0),
            Err(FlightError::BadTrimAirspeed(_))
        ));
    }

    #[test]
    fn control_surfaces_report_saturation_and_follow_lag_and_rate_limits() {
        let surface = ControlSurface {
            position_rad: 0.0,
            limit_rad: 0.2,
            rate_limit_rad_s: 0.5,
            time_constant_s: 0.0,
        };
        // Command beyond the limit is clipped and both saturations reported.
        let step = surface.step(1.0, 0.1).unwrap();
        assert!(step.position_saturated);
        assert!(step.rate_saturated);
        assert!((step.position_rad - 0.05).abs() < 1e-12);
        // Held there, the surface settles at the limit.
        let mut s = surface;
        let mut last = step;
        for _ in 0..50 {
            last = s.step(1.0, 0.1).unwrap();
            s.position_rad = last.position_rad;
        }
        assert!(last.position_saturated);
        assert!((last.position_rad - 0.2).abs() < 1e-12);
        // Inside the limit nothing is flagged.
        let small = surface.step(0.01, 0.1).unwrap();
        assert!(!small.position_saturated && !small.rate_saturated);
        // First-order lag approaches the command without overshoot.
        let mut lagged = ControlSurface {
            position_rad: 0.0,
            limit_rad: 0.2,
            rate_limit_rad_s: 0.0,
            time_constant_s: 0.1,
        };
        let one = lagged.step(0.1, 0.05).unwrap();
        assert!(one.position_rad > 0.0 && one.position_rad < 0.1);
        for _ in 0..200 {
            let st = lagged.step(0.1, 0.05).unwrap();
            lagged.position_rad = st.position_rad;
        }
        assert!((lagged.position_rad - 0.1).abs() < 1e-6);
        // Invalid surface numbers are refused by name.
        let zero_limit = ControlSurface {
            limit_rad: 0.0,
            ..surface
        };
        assert!(matches!(
            zero_limit.validate("aileron"),
            Err(FlightError::BadControlSurface { name: "aileron" })
        ));
    }

    #[test]
    fn fuel_burn_reduces_mass_and_replay_is_deterministic() {
        let model = test_model();
        let trim = model.trim_level(120.0, 2000.0, 1500.0).unwrap();
        let controls = ControlInputs {
            elevator_rad: trim.elevator_rad,
            throttle: trim.throttle,
            ..Default::default()
        };
        let env = FlightEnvironment::default();
        let a = model
            .simulate(&trim.state, &controls, &env, 0.01, 1.0)
            .unwrap();
        let b = model
            .simulate(&trim.state, &controls, &env, 0.01, 1.0)
            .unwrap();
        assert_eq!(a.len(), 101);
        for (sa, sb) in a.iter().zip(b.iter()) {
            assert_eq!(sa.position_ned_m, sb.position_ned_m);
            assert_eq!(sa.velocity_body_m_s, sb.velocity_body_m_s);
            assert_eq!(sa.attitude, sb.attitude);
            assert_eq!(sa.omega_body_rad_s, sb.omega_body_rad_s);
            assert_eq!(sa.fuel_kg, sb.fuel_kg);
        }
        let end = a.last().unwrap();
        assert!(end.fuel_kg < trim.state.fuel_kg);
        // Thrust and fuel flow are pinned by the same numbers the engine
        // reports at the trim altitude's own density, so the burned fuel is
        // the integral of its own flow (the aircraft holds altitude, so the
        // density stays essentially constant over the one-second window).
        let (density, _) = model.ambient(&trim.state).unwrap();
        let thr = model.engine.thrust_n(controls.throttle, density);
        let flow = model.engine.fuel_flow_kg_s(thr, controls.throttle);
        assert!(flow > 0.0);
        let mass0 = model.total_mass_kg(&trim.state).unwrap();
        let mass1 = model.total_mass_kg(end).unwrap();
        assert!((mass0 - mass1 - (trim.state.fuel_kg - end.fuel_kg)).abs() < 1e-12);
        // The burn over one second is close to the flow at the trim altitude
        // (density drops slightly as the aircraft climbs or descends).
        let burned = trim.state.fuel_kg - end.fuel_kg;
        assert!(burned > 0.9 * flow && burned < 1.1 * flow, "burned {burned} vs {flow}");
    }

    #[test]
    fn rk4_time_step_refinement_is_fourth_order() {
        let model = test_model();
        let state = steady_state(&model, 120.0, 2000.0, 1000.0);
        let controls = ControlInputs {
            elevator_rad: 0.01,
            throttle: 0.5,
            ..Default::default()
        };
        let env = FlightEnvironment::default();
        let t = 0.2;
        let run = |dt: f64| -> [f64; 3] {
            let s = model.simulate(&state, &controls, &env, dt, t).unwrap();
            let e = s.last().unwrap();
            [
                e.position_ned_m[2],
                e.velocity_body_m_s[2],
                e.omega_body_rad_s[1],
            ]
        };
        // Reference from a very fine step.
        let reference = run(0.00025);
        let err = |dt: f64| -> f64 {
            let a = run(dt);
            ((a[0] - reference[0]).powi(2)
                + (a[1] - reference[1]).powi(2)
                + (a[2] - reference[2]).powi(2))
            .sqrt()
        };
        let e1 = err(0.02);
        let e2 = err(0.01);
        let ratio = e1 / e2;
        println!("RK4 refinement: h=0.02 err {e1:.3e}, h=0.01 err {e2:.3e}, ratio {ratio:.2}");
        // Fourth order: halving the step cuts the error by about 16.
        assert!(ratio > 10.0, "RK4 refinement ratio {ratio} too small");
    }
}
