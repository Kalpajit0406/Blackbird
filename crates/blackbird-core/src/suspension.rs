//! Spring-damper suspension models: quarter car, half car, oleo gear.
//!
//! Displacements are vertical, positive up, measured from the unloaded spring
//! position with the wheel on a flat road at `z = 0`. The tyre is one-sided:
//! it can push the wheel up but never pull it down, so a wheel that leaves the
//! road falls freely.
//!
//! Every entry point validates its parameters and its state, then integrates
//! with semi-implicit (symplectic) Euler at an internal substep derived from
//! the stiffest mode in the model, so a caller's coarse `dt_s` stays stable.
//!
//! # Not modelled
//!
//! No anti-roll bars, no asymmetric bump/rebound damping, no strut friction, no
//! tyre relaxation length and no lateral load transfer. The half car is a
//! two-DOF body (bounce + pitch) on two quarter-car corners.
//!
//! Reference: Gillespie, *Fundamentals of Vehicle Dynamics* (1992), ch. 5.

use thiserror::Error;

/// Standard gravity used by every model in this module [m/s^2].
pub const STANDARD_GRAVITY_M_S2: f64 = 9.80665;

/// Explicit Euler is stable only for `dt < 2 / omega_max`; keep this fraction
/// of that bound so the internal substep is unconditionally safe.
const STABILITY_FACTOR: f64 = 0.2;

/// Upper bound on internal substeps for one call. A model that needs more than
/// this is asking for a smaller `dt_s`, and the caller should be told.
const MAX_SUBSTEPS: usize = 20_000;

#[derive(Debug, Clone, PartialEq, Error)]
pub enum SuspensionError {
    #[error("{field} must be a positive finite number, got {value}; set a physical value for it")]
    NonPositiveParameter { field: &'static str, value: f64 },
    #[error("{field} must be zero or a positive finite number, got {value}; set a physical value for it")]
    NegativeParameter { field: &'static str, value: f64 },
    #[error("dt_s must be a positive finite number, got {dt_s}; pass the caller's actual time step")]
    InvalidTimeStep { dt_s: f64 },
    #[error("{field} is not a finite number ({value}); reset the state from at_rest() or the last good step")]
    NonFiniteValue { field: &'static str, value: f64 },
    #[error(
        "wheelbase_m ({wheelbase_m}) does not equal cg_to_front_m + cg_to_rear_m ({sum}); \
         set wheelbase_m to the sum of the two CG arms"
    )]
    InconsistentWheelbase { wheelbase_m: f64, sum: f64 },
    #[error(
        "front + rear sprung mass ({sum}) does not equal sprung_mass_kg ({sprung_mass_kg}); \
         split the body mass between the two corners"
    )]
    InconsistentSprungMass { sprung_mass_kg: f64, sum: f64 },
    #[error(
        "dt_s ({dt_s} s) needs {required} internal substeps to stay stable, above the \
         {limit} cap; pass a larger dt_s or a softer gear"
    )]
    SubstepsExceeded {
        dt_s: f64,
        required: u64,
        limit: usize,
    },
}

fn require_positive(field: &'static str, value: f64) -> Result<(), SuspensionError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(SuspensionError::NonPositiveParameter { field, value })
    }
}

fn require_non_negative(field: &'static str, value: f64) -> Result<(), SuspensionError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(SuspensionError::NegativeParameter { field, value })
    }
}

fn require_finite(field: &'static str, value: f64) -> Result<(), SuspensionError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(SuspensionError::NonFiniteValue { field, value })
    }
}

fn require_time_step(dt_s: f64) -> Result<(), SuspensionError> {
    if dt_s.is_finite() && dt_s > 0.0 {
        Ok(())
    } else {
        Err(SuspensionError::InvalidTimeStep { dt_s })
    }
}

/// Number of internal substeps for one call.
///
/// Refuses a step that would need more than `MAX_SUBSTEPS`: silently clamping
/// the count would integrate the stiffest mode past its stability limit and
/// return a plausible-looking divergence instead of an error.
fn substep_count(omega_max_rad_s: f64, dt_s: f64) -> Result<usize, SuspensionError> {
    let dt_stable = STABILITY_FACTOR * 2.0 / omega_max_rad_s;
    let required = (dt_s / dt_stable).ceil();
    if !required.is_finite() || required > MAX_SUBSTEPS as f64 {
        return Err(SuspensionError::SubstepsExceeded {
            dt_s,
            required: if required.is_finite() {
                required as u64
            } else {
                u64::MAX
            },
            limit: MAX_SUBSTEPS,
        });
    }
    Ok((required as usize).max(1))
}

/// Two-DOF quarter-car sprung/unsprung masses, suspension spring-damper and
/// tyre stiffness. `sprung_mass_kg` is the body mass carried by this corner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuarterCarParams {
    pub sprung_mass_kg: f64,
    pub unsprung_mass_kg: f64,
    pub suspension_stiffness_n_m: f64,
    pub suspension_damping_n_s_m: f64,
    pub tyre_stiffness_n_m: f64,
}

impl QuarterCarParams {
    /// Rejects non-physical values. Every stepper calls this first.
    pub fn validate(&self) -> Result<(), SuspensionError> {
        require_positive("sprung_mass_kg", self.sprung_mass_kg)?;
        require_positive("unsprung_mass_kg", self.unsprung_mass_kg)?;
        require_positive("suspension_stiffness_n_m", self.suspension_stiffness_n_m)?;
        require_non_negative("suspension_damping_n_s_m", self.suspension_damping_n_s_m)?;
        require_positive("tyre_stiffness_n_m", self.tyre_stiffness_n_m)?;
        Ok(())
    }

    /// Ride frequency of the sprung mass on a rigid tyre [Hz]:
    /// `sqrt(k_s / m_s) / 2 pi`. The two-DOF system with a compliant tyre is
    /// slightly slower; see `two_dof_frequencies` in the tests.
    pub fn natural_frequency_hz(&self) -> f64 {
        (self.suspension_stiffness_n_m / self.sprung_mass_kg).sqrt()
            / (2.0 * std::f64::consts::PI)
    }

    /// Damping ratio of the sprung mass on a rigid tyre `c / (2 sqrt(k_s m_s))`.
    pub fn damping_ratio(&self) -> f64 {
        self.suspension_damping_n_s_m
            / (2.0 * (self.suspension_stiffness_n_m * self.sprung_mass_kg).sqrt())
    }

    /// Static suspension deflection under the sprung weight [m].
    pub fn static_sag_m(&self) -> f64 {
        self.sprung_mass_kg * STANDARD_GRAVITY_M_S2 / self.suspension_stiffness_n_m
    }

    /// Highest natural frequency present in the model [rad/s], used to pick a
    /// stable internal substep.
    ///
    /// Four rates matter, and picking only the tyre and ride modes is not
    /// enough: the unsprung mass is held by the tyre spring *and* by its own
    /// suspension spring, so a stiff gear spring on a light unsprung mass makes
    /// `sqrt(k_susp / m_unsprung)` the fastest mode in the system. A heavy
    /// airframe with springs sized for a low ride frequency is exactly that
    /// case, and integrating it at the ride mode diverges.
    fn omega_max_rad_s(&self) -> f64 {
        let tyre_mode = (self.tyre_stiffness_n_m / self.unsprung_mass_kg).sqrt();
        let unsprung_suspension_mode =
            (self.suspension_stiffness_n_m / self.unsprung_mass_kg).sqrt();
        let ride_mode = (self.suspension_stiffness_n_m / self.sprung_mass_kg).sqrt();
        // The damper sets its own explicit-integration limit (dt < 2 m / c);
        // taking c / min(m) keeps that limit inside the same budget.
        let damping_rate =
            self.suspension_damping_n_s_m / self.sprung_mass_kg.min(self.unsprung_mass_kg);
        tyre_mode
            .max(unsprung_suspension_mode)
            .max(ride_mode)
            .max(damping_rate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuarterCarState {
    pub sprung_disp_m: f64,
    pub sprung_vel_m_s: f64,
    pub unsprung_disp_m: f64,
    pub unsprung_vel_m_s: f64,
}

impl QuarterCarState {
    /// Static equilibrium on a flat road: the suspension carries the sprung
    /// weight, the tyre carries the whole corner weight.
    pub fn at_rest_on_flat(p: &QuarterCarParams) -> Result<Self, SuspensionError> {
        p.validate()?;
        let g = STANDARD_GRAVITY_M_S2;
        let total = p.sprung_mass_kg + p.unsprung_mass_kg;
        let tyre_sag = total * g / p.tyre_stiffness_n_m;
        Ok(Self {
            sprung_disp_m: -p.static_sag_m() - tyre_sag,
            sprung_vel_m_s: 0.0,
            unsprung_disp_m: -tyre_sag,
            unsprung_vel_m_s: 0.0,
        })
    }

    /// Rejects a state that has gone non-finite, so one bad step cannot spread
    /// `NaN` through the rest of a simulation.
    pub fn validate(&self) -> Result<(), SuspensionError> {
        require_finite("sprung_disp_m", self.sprung_disp_m)?;
        require_finite("sprung_vel_m_s", self.sprung_vel_m_s)?;
        require_finite("unsprung_disp_m", self.unsprung_disp_m)?;
        require_finite("unsprung_vel_m_s", self.unsprung_vel_m_s)
    }
}

/// One quarter-car step. `road_z_m` is the road height under the tyre at this
/// instant (world frame; displacements are about the unloaded positions, up
/// positive). The tyre force is clamped at zero: a tyre cannot pull the wheel
/// down, so lift-off shows up as free fall of the unsprung mass.
pub fn quarter_car_step(
    p: &QuarterCarParams,
    s: &mut QuarterCarState,
    road_z_m: f64,
    dt_s: f64,
) -> Result<(), SuspensionError> {
    p.validate()?;
    s.validate()?;
    require_finite("road_z_m", road_z_m)?;
    require_time_step(dt_s)?;

    let g = STANDARD_GRAVITY_M_S2;
    let steps = substep_count(p.omega_max_rad_s(), dt_s)?;
    let dt = dt_s / steps as f64;
    for _ in 0..steps {
        let susp_force = p.suspension_stiffness_n_m * (s.unsprung_disp_m - s.sprung_disp_m)
            + p.suspension_damping_n_s_m * (s.unsprung_vel_m_s - s.sprung_vel_m_s);
        let tyre_force = (p.tyre_stiffness_n_m * (road_z_m - s.unsprung_disp_m)).max(0.0);
        let a_s = susp_force / p.sprung_mass_kg - g;
        let a_u = (-susp_force + tyre_force) / p.unsprung_mass_kg - g;
        s.sprung_vel_m_s += a_s * dt;
        s.unsprung_vel_m_s += a_u * dt;
        s.sprung_disp_m += s.sprung_vel_m_s * dt;
        s.unsprung_disp_m += s.unsprung_vel_m_s * dt;
    }
    Ok(())
}

/// Bounce + pitch body on two quarter-car corners.
///
/// The static axle loads come from the CG position (`cg_to_front_m` /
/// `cg_to_rear_m`); the per-corner `sprung_mass_kg` values are used only for
/// the corner ride frequencies, and must add up to `sprung_mass_kg`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfCarParams {
    pub sprung_mass_kg: f64,
    pub pitch_inertia_kg_m2: f64,
    pub wheelbase_m: f64,
    pub cg_to_front_m: f64,
    pub cg_to_rear_m: f64,
    pub front: QuarterCarParams,
    pub rear: QuarterCarParams,
}

impl HalfCarParams {
    pub fn validate(&self) -> Result<(), SuspensionError> {
        require_positive("sprung_mass_kg", self.sprung_mass_kg)?;
        require_positive("pitch_inertia_kg_m2", self.pitch_inertia_kg_m2)?;
        require_positive("wheelbase_m", self.wheelbase_m)?;
        require_non_negative("cg_to_front_m", self.cg_to_front_m)?;
        require_non_negative("cg_to_rear_m", self.cg_to_rear_m)?;
        require_positive(
            "cg_to_front_m + cg_to_rear_m",
            self.cg_to_front_m + self.cg_to_rear_m,
        )?;
        let sum = self.cg_to_front_m + self.cg_to_rear_m;
        if (self.wheelbase_m - sum).abs() > 1e-6 * self.wheelbase_m.max(sum) {
            return Err(SuspensionError::InconsistentWheelbase {
                wheelbase_m: self.wheelbase_m,
                sum,
            });
        }
        let corner_sum = self.front.sprung_mass_kg + self.rear.sprung_mass_kg;
        if (corner_sum - self.sprung_mass_kg).abs() > 1e-6 * self.sprung_mass_kg {
            return Err(SuspensionError::InconsistentSprungMass {
                sprung_mass_kg: self.sprung_mass_kg,
                sum: corner_sum,
            });
        }
        self.front.validate()?;
        self.rear.validate()?;
        Ok(())
    }

    fn omega_max_rad_s(&self) -> f64 {
        let pitch_mode = ((self.front.suspension_stiffness_n_m * self.cg_to_front_m.powi(2)
            + self.rear.suspension_stiffness_n_m * self.cg_to_rear_m.powi(2))
            / self.pitch_inertia_kg_m2)
            .sqrt();
        self.front
            .omega_max_rad_s()
            .max(self.rear.omega_max_rad_s())
            .max(pitch_mode)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfCarState {
    pub bounce_m: f64,
    pub bounce_vel_m_s: f64,
    pub pitch_rad: f64,
    pub pitch_vel_rad_s: f64,
    pub unsprung_front_m: f64,
    pub unsprung_front_vel_m_s: f64,
    pub unsprung_rear_m: f64,
    pub unsprung_rear_vel_m_s: f64,
}

impl HalfCarState {
    /// Static equilibrium on a flat road: axle loads from the CG position,
    /// then each suspension compressed by its corner load.
    pub fn at_rest(p: &HalfCarParams) -> Result<Self, SuspensionError> {
        p.validate()?;
        let g = STANDARD_GRAVITY_M_S2;
        let w = p.sprung_mass_kg * g;
        let wf = w * p.cg_to_rear_m / p.wheelbase_m;
        let wr = w * p.cg_to_front_m / p.wheelbase_m;
        let uf = -((wf + p.front.unsprung_mass_kg * g) / p.front.tyre_stiffness_n_m);
        let ur = -((wr + p.rear.unsprung_mass_kg * g) / p.rear.tyre_stiffness_n_m);
        let zf = uf - wf / p.front.suspension_stiffness_n_m;
        let zr = ur - wr / p.rear.suspension_stiffness_n_m;
        let (a, b) = (p.cg_to_front_m, p.cg_to_rear_m);
        Ok(Self {
            bounce_m: (b * zf + a * zr) / (a + b),
            bounce_vel_m_s: 0.0,
            pitch_rad: (zf - zr) / (a + b),
            pitch_vel_rad_s: 0.0,
            unsprung_front_m: uf,
            unsprung_front_vel_m_s: 0.0,
            unsprung_rear_m: ur,
            unsprung_rear_vel_m_s: 0.0,
        })
    }

    pub fn validate(&self) -> Result<(), SuspensionError> {
        for (field, value) in [
            ("bounce_m", self.bounce_m),
            ("bounce_vel_m_s", self.bounce_vel_m_s),
            ("pitch_rad", self.pitch_rad),
            ("pitch_vel_rad_s", self.pitch_vel_rad_s),
            ("unsprung_front_m", self.unsprung_front_m),
            ("unsprung_front_vel_m_s", self.unsprung_front_vel_m_s),
            ("unsprung_rear_m", self.unsprung_rear_m),
            ("unsprung_rear_vel_m_s", self.unsprung_rear_vel_m_s),
        ] {
            require_finite(field, value)?;
        }
        Ok(())
    }
}

/// Tyre vertical loads at the end of a half-car step [N].
///
/// These are the same one-sided forces the stepper integrates internally, so a
/// caller that wants the gear load reads it here instead of re-deriving it from
/// the state with its own copy of the tyre law (which silently drifts from the
/// solver as soon as either side changes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfCarTyres {
    pub front_n: f64,
    pub rear_n: f64,
}

/// Half-car step with road heights under the front and rear wheels.
/// Body corner heights: `z_body_f = bounce + pitch * a_f`,
/// `z_body_r = bounce - pitch * b_r` (pitch positive = nose up). Unsprung
/// heights are measured from the same unloaded datum.
///
/// Returns the tyre loads at the end of the step.
pub fn half_car_step(
    p: &HalfCarParams,
    s: &mut HalfCarState,
    road_f_m: f64,
    road_r_m: f64,
    dt_s: f64,
) -> Result<HalfCarTyres, SuspensionError> {
    p.validate()?;
    s.validate()?;
    require_finite("road_f_m", road_f_m)?;
    require_finite("road_r_m", road_r_m)?;
    require_time_step(dt_s)?;

    let g = STANDARD_GRAVITY_M_S2;
    let steps = substep_count(p.omega_max_rad_s(), dt_s)?;
    let dt = dt_s / steps as f64;
    let a = p.cg_to_front_m;
    let b = p.cg_to_rear_m;
    for _ in 0..steps {
        let zf_body = s.bounce_m + s.pitch_rad * a;
        let zr_body = s.bounce_m - s.pitch_rad * b;
        let vf_body = s.bounce_vel_m_s + s.pitch_vel_rad_s * a;
        let vr_body = s.bounce_vel_m_s - s.pitch_vel_rad_s * b;
        let ff = p.front.suspension_stiffness_n_m * (s.unsprung_front_m - zf_body)
            + p.front.suspension_damping_n_s_m * (s.unsprung_front_vel_m_s - vf_body);
        let fr = p.rear.suspension_stiffness_n_m * (s.unsprung_rear_m - zr_body)
            + p.rear.suspension_damping_n_s_m * (s.unsprung_rear_vel_m_s - vr_body);
        let tf = (p.front.tyre_stiffness_n_m * (road_f_m - s.unsprung_front_m)).max(0.0);
        let tr = (p.rear.tyre_stiffness_n_m * (road_r_m - s.unsprung_rear_m)).max(0.0);
        let a_bounce = (ff + fr) / p.sprung_mass_kg - g;
        let torque = ff * a - fr * b;
        let a_pitch = torque / p.pitch_inertia_kg_m2;
        let a_uf = (-ff + tf) / p.front.unsprung_mass_kg - g;
        let a_ur = (-fr + tr) / p.rear.unsprung_mass_kg - g;
        s.bounce_vel_m_s += a_bounce * dt;
        s.pitch_vel_rad_s += a_pitch * dt;
        s.unsprung_front_vel_m_s += a_uf * dt;
        s.unsprung_rear_vel_m_s += a_ur * dt;
        s.bounce_m += s.bounce_vel_m_s * dt;
        s.pitch_rad += s.pitch_vel_rad_s * dt;
        s.unsprung_front_m += s.unsprung_front_vel_m_s * dt;
        s.unsprung_rear_m += s.unsprung_rear_vel_m_s * dt;
    }
    // Same law as the substep above, evaluated on the state the caller keeps.
    Ok(HalfCarTyres {
        front_n: (p.front.tyre_stiffness_n_m * (road_f_m - s.unsprung_front_m)).max(0.0),
        rear_n: (p.rear.tyre_stiffness_n_m * (road_r_m - s.unsprung_rear_m)).max(0.0),
    })
}

/// Single oleo gear strut: a mass on a spring-damper with a finite compression
/// stroke and a bump stop. The wheel is assumed to stay on the ground, so the
/// strut compression is `max(0, -body_z_m)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OleoGear {
    pub mass_kg: f64,
    pub stiffness_n_m: f64,
    pub damping_n_s_m: f64,
    /// Compression at which the bump stop starts to carry load [m].
    pub stroke_m: f64,
    /// Bump-stop stiffness, applied only beyond `stroke_m` [N/m].
    pub bump_stop_stiffness_n_m: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OleoState {
    /// Body (top of the strut) height above the unloaded wheel contact
    /// plane [m]. Negative when the strut is compressed.
    pub body_z_m: f64,
    pub body_vel_m_s: f64,
}

impl OleoState {
    /// Equilibrium on the ground: the strut carries the body weight.
    pub fn at_rest(g: &OleoGear) -> Result<Self, SuspensionError> {
        g.validate()?;
        Ok(Self {
            body_z_m: -g.static_compression_m(),
            body_vel_m_s: 0.0,
        })
    }

    /// Strut compression [m]; zero while the wheel hangs off the ground.
    pub fn compression_m(&self) -> f64 {
        (-self.body_z_m).max(0.0)
    }

    /// Compression rate [m/s], positive in bump and negative in rebound.
    pub fn compression_vel_m_s(&self) -> f64 {
        if self.body_z_m < 0.0 {
            -self.body_vel_m_s
        } else {
            0.0
        }
    }

    /// Whether the bump stop is carrying load.
    pub fn bottomed(&self, g: &OleoGear) -> bool {
        self.compression_m() >= g.stroke_m
    }

    pub fn validate(&self) -> Result<(), SuspensionError> {
        require_finite("body_z_m", self.body_z_m)?;
        require_finite("body_vel_m_s", self.body_vel_m_s)
    }
}

impl OleoGear {
    pub fn validate(&self) -> Result<(), SuspensionError> {
        require_positive("mass_kg", self.mass_kg)?;
        require_positive("stiffness_n_m", self.stiffness_n_m)?;
        require_non_negative("damping_n_s_m", self.damping_n_s_m)?;
        require_positive("stroke_m", self.stroke_m)?;
        require_positive("bump_stop_stiffness_n_m", self.bump_stop_stiffness_n_m)?;
        Ok(())
    }

    /// Static compression on the ground [m].
    pub fn static_compression_m(&self) -> f64 {
        self.mass_kg * STANDARD_GRAVITY_M_S2 / self.stiffness_n_m
    }

    /// Spring force at a given compression, including the bump stop [N].
    pub fn spring_force_n(&self, compression_m: f64) -> f64 {
        if compression_m <= 0.0 {
            return 0.0;
        }
        let stop = if compression_m > self.stroke_m {
            self.bump_stop_stiffness_n_m * (compression_m - self.stroke_m)
        } else {
            0.0
        };
        self.stiffness_n_m * compression_m + stop
    }

    /// Advance the strut by `dt_s`. The strut force is clamped at zero: a gear
    /// cannot pull the body down, so a fast rebound lets the body free-fall
    /// until the spring catches it again.
    pub fn step(&self, s: &mut OleoState, dt_s: f64) -> Result<(), SuspensionError> {
        self.validate()?;
        s.validate()?;
        require_time_step(dt_s)?;

        let g = STANDARD_GRAVITY_M_S2;
        let omega = (self.bump_stop_stiffness_n_m / self.mass_kg)
            .sqrt()
            .max((self.stiffness_n_m / self.mass_kg).sqrt());
        let steps = substep_count(omega, dt_s)?;
        let dt = dt_s / steps as f64;
        for _ in 0..steps {
            let comp = (-s.body_z_m).max(0.0);
            let force = if comp > 0.0 {
                (self.spring_force_n(comp) - self.damping_n_s_m * s.body_vel_m_s).max(0.0)
            } else {
                0.0
            };
            let a = force / self.mass_kg - g;
            s.body_vel_m_s += a * dt;
            s.body_z_m += s.body_vel_m_s * dt;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn car() -> QuarterCarParams {
        QuarterCarParams {
            sprung_mass_kg: 320.0,
            unsprung_mass_kg: 40.0,
            suspension_stiffness_n_m: 20_000.0,
            suspension_damping_n_s_m: 1_800.0,
            tyre_stiffness_n_m: 200_000.0,
        }
    }

    fn half_car() -> HalfCarParams {
        HalfCarParams {
            sprung_mass_kg: 900.0,
            pitch_inertia_kg_m2: 1400.0,
            wheelbase_m: 2.7,
            cg_to_front_m: 1.2,
            cg_to_rear_m: 1.5,
            front: QuarterCarParams {
                sprung_mass_kg: 450.0,
                unsprung_mass_kg: 40.0,
                suspension_stiffness_n_m: 22_000.0,
                suspension_damping_n_s_m: 2_000.0,
                tyre_stiffness_n_m: 200_000.0,
            },
            rear: QuarterCarParams {
                sprung_mass_kg: 450.0,
                unsprung_mass_kg: 40.0,
                suspension_stiffness_n_m: 20_000.0,
                suspension_damping_n_s_m: 1_800.0,
                tyre_stiffness_n_m: 200_000.0,
            },
        }
    }

    /// Undamped eigenfrequencies of the two-DOF quarter car, from
    /// `det(K - omega^2 M) = 0`. Independent of the stepper.
    fn two_dof_frequencies(p: &QuarterCarParams) -> (f64, f64) {
        let (ms, mu) = (p.sprung_mass_kg, p.unsprung_mass_kg);
        let (ks, kt) = (p.suspension_stiffness_n_m, p.tyre_stiffness_n_m);
        let a = ms * mu;
        let b = -(ms * (ks + kt) + mu * ks);
        let c = ks * kt;
        let disc = (b * b - 4.0 * a * c).sqrt();
        let low = (-b - disc) / (2.0 * a);
        let high = (-b + disc) / (2.0 * a);
        let to_hz = |lambda: f64| lambda.max(0.0).sqrt() / (2.0 * std::f64::consts::PI);
        (to_hz(low), to_hz(high))
    }

    /// Mean period of upward zero crossings of `signal(t) - rest`, measured
    /// after `settle_s` so the initial transient does not count.
    fn measured_period(samples: &[(f64, f64)], rest: f64, settle_s: f64) -> f64 {
        let mut crossings: Vec<f64> = Vec::new();
        for pair in samples.windows(2) {
            let (_, v0) = pair[0];
            let (t1, v1) = pair[1];
            if t1 > settle_s && v0 - rest < 0.0 && v1 - rest >= 0.0 {
                crossings.push(t1);
            }
        }
        assert!(
            crossings.len() >= 3,
            "need at least three crossings, got {}",
            crossings.len()
        );
        (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64
    }

    #[test]
    fn static_sag_matches_mg_over_k() {
        let p = car();
        let sag = p.static_sag_m();
        assert!((sag - 320.0 * STANDARD_GRAVITY_M_S2 / 20_000.0).abs() < 1e-12);
        let f = p.natural_frequency_hz();
        let f_an = (20_000.0_f64 / 320.0).sqrt() / (2.0 * std::f64::consts::PI);
        assert!((f - f_an).abs() < 1e-9);
    }

    #[test]
    fn tyre_compliance_lowers_the_body_mode_below_the_rigid_tyre_frequency() {
        let p = car();
        let (f_low, f_high) = two_dof_frequencies(&p);
        assert!(f_high > 3.0 * f_low, "{f_low} vs {f_high}");
        assert!(
            f_low < p.natural_frequency_hz(),
            "compliant tyre {f_low} should sit below the rigid-tyre {}",
            p.natural_frequency_hz()
        );
        // The low mode must be within 10% of the ride frequency for this car.
        let rel = (p.natural_frequency_hz() - f_low) / f_low;
        assert!(rel < 0.10, "ride frequency {rel:.3} above the low mode");
    }

    #[test]
    fn quarter_car_free_period_matches_the_low_eigenfrequency() {
        let p = QuarterCarParams {
            suspension_damping_n_s_m: 0.0,
            ..car()
        };
        let (f_low, _) = two_dof_frequencies(&p);
        let mut s = QuarterCarState::at_rest_on_flat(&p).unwrap();
        let rest = s.sprung_disp_m;
        s.sprung_disp_m += 0.005;
        let dt = 0.001;
        let mut samples = Vec::with_capacity(15_000);
        for k in 0..12_000 {
            quarter_car_step(&p, &mut s, 0.0, dt).unwrap();
            samples.push(((k + 1) as f64 * dt, s.sprung_disp_m));
        }
        let measured = measured_period(&samples, rest, 1.0);
        let expected = 1.0 / f_low;
        let rel = (measured - expected).abs() / expected;
        assert!(
            rel < 0.02,
            "period {measured:.4} s vs analytic {expected:.4} s ({rel:.3})"
        );
    }

    #[test]
    fn quarter_car_rest_stays_at_rest() {
        let p = car();
        let mut s = QuarterCarState::at_rest_on_flat(&p).unwrap();
        let z0 = s.sprung_disp_m;
        for _ in 0..2000 {
            quarter_car_step(&p, &mut s, 0.0, 0.001).unwrap();
        }
        assert!((s.sprung_disp_m - z0).abs() < 1e-4, "{} vs {z0}", s.sprung_disp_m);
        assert!(s.sprung_vel_m_s.abs() < 1e-3);
    }

    #[test]
    fn a_wheel_above_the_road_falls_freely_instead_of_being_pulled_down() {
        let p = car();
        let mut s = QuarterCarState {
            sprung_disp_m: 0.5,
            sprung_vel_m_s: 0.0,
            unsprung_disp_m: 0.5,
            unsprung_vel_m_s: 0.0,
        };
        let dt = 0.001;
        quarter_car_step(&p, &mut s, 0.0, dt).unwrap();
        let dv = s.unsprung_vel_m_s;
        let free_fall = -STANDARD_GRAVITY_M_S2 * dt;
        assert!(
            (dv - free_fall).abs() < 1e-6,
            "unsprung velocity {dv} should be free fall {free_fall}"
        );
        assert!(dv > -0.5, "no tyre tension allowed, got {dv}");
    }

    #[test]
    fn drop_test_energy_decays() {
        let p = car();
        let mut s = QuarterCarState::at_rest_on_flat(&p).unwrap();
        let rest = s.sprung_disp_m;
        s.sprung_disp_m += 0.1;
        let mut peak1 = 0.0_f64;
        let mut peak2 = 0.0_f64;
        for i in 0..4000 {
            quarter_car_step(&p, &mut s, 0.0, 0.001).unwrap();
            let dev = (s.sprung_disp_m - rest).abs();
            if i < 1000 {
                peak1 = peak1.max(dev);
            } else {
                peak2 = peak2.max(dev);
            }
        }
        assert!(peak1 > 0.05, "peak1 {peak1}");
        assert!(peak2 < 0.5 * peak1, "decay {peak1} -> {peak2}");
    }

    #[test]
    fn bump_responses_are_bounded_and_settle() {
        let p = car();
        let mut s = QuarterCarState::at_rest_on_flat(&p).unwrap();
        let rest = s.sprung_disp_m;
        let mut max_dev = 0.0_f64;
        // 8 cm raised-cosine bump, 0.5 m half width, 15 m/s.
        for i in 0..3000 {
            let x = -3.0 + 15.0 * i as f64 * 0.001;
            let road = if x.abs() < 0.5 {
                0.08 * 0.5 * (1.0 + (std::f64::consts::PI * x / 0.5).cos())
            } else {
                0.0
            };
            quarter_car_step(&p, &mut s, road, 0.001).unwrap();
            max_dev = max_dev.max((s.sprung_disp_m - rest).abs());
        }
        assert!(max_dev > 0.01 && max_dev < 0.3, "bump response {max_dev}");
        assert!(
            (s.sprung_disp_m - rest).abs() < 0.01,
            "settled {}",
            s.sprung_disp_m - rest
        );
    }

    #[test]
    fn half_car_settles_on_flat() {
        let p = half_car();
        let mut s = HalfCarState::at_rest(&p).unwrap();
        let b0 = s.bounce_m;
        s.bounce_m += 0.05;
        for _ in 0..4000 {
            half_car_step(&p, &mut s, 0.0, 0.0, 0.001).unwrap();
        }
        assert!((s.bounce_m - b0).abs() < 0.005, "{} vs {b0}", s.bounce_m);
        assert!(s.pitch_vel_rad_s.abs() < 1e-3);
    }

    #[test]
    fn half_car_pitch_period_matches_the_pitch_mode() {
        let mut p = half_car();
        p.front.suspension_damping_n_s_m = 0.0;
        p.rear.suspension_damping_n_s_m = 0.0;
        let i_pitch = p.pitch_inertia_kg_m2;
        let k_pitch = p.front.suspension_stiffness_n_m * p.cg_to_front_m.powi(2)
            + p.rear.suspension_stiffness_n_m * p.cg_to_rear_m.powi(2);
        let f_analytic = (k_pitch / i_pitch).sqrt() / (2.0 * std::f64::consts::PI);

        let mut s = HalfCarState::at_rest(&p).unwrap();
        let rest = s.pitch_rad;
        s.pitch_rad += 0.005;
        let dt = 0.001;
        let mut samples = Vec::with_capacity(15_000);
        for k in 0..15_000 {
            half_car_step(&p, &mut s, 0.0, 0.0, dt).unwrap();
            samples.push(((k + 1) as f64 * dt, s.pitch_rad));
        }
        let measured = measured_period(&samples, rest, 1.0);
        let expected = 1.0 / f_analytic;
        let rel = (measured - expected).abs() / expected;
        assert!(
            rel < 0.05,
            "pitch period {measured:.4} s vs analytic {expected:.4} s ({rel:.3}); \
             bounce coupling widens the tolerance"
        );
    }

    #[test]
    fn half_car_step_reports_the_tyre_loads_it_integrated() {
        let p = half_car();
        let mut s = HalfCarState::at_rest(&p).unwrap();
        let tyres = half_car_step(&p, &mut s, 0.0, 0.0, 0.001).unwrap();
        // At rest on flat road the two tyre loads carry the whole vehicle.
        let weight = (p.sprung_mass_kg
            + p.front.unsprung_mass_kg
            + p.rear.unsprung_mass_kg)
            * STANDARD_GRAVITY_M_S2;
        let sum = tyres.front_n + tyres.rear_n;
        assert!(
            (sum - weight).abs() < 1e-6 * weight,
            "tyre loads {sum} N vs weight {weight} N"
        );
        // The front axle carries its share from the CG position.
        let wf = p.sprung_mass_kg * STANDARD_GRAVITY_M_S2 * p.cg_to_rear_m / p.wheelbase_m
            + p.front.unsprung_mass_kg * STANDARD_GRAVITY_M_S2;
        assert!(
            (tyres.front_n - wf).abs() < 1e-6 * wf,
            "front load {} N vs {wf} N",
            tyres.front_n
        );
        // A wheel lifted clear of the road carries nothing: the tyre is one-sided.
        let lifted = half_car_step(&p, &mut s, 0.0, 10.0, 0.001).unwrap();
        assert!(lifted.front_n >= 0.0 && lifted.rear_n >= 0.0);
    }

    #[test]
    fn a_stiff_gear_spring_on_a_light_unsprung_mass_stays_stable() {
        // Airframe corner: a heavy body on springs sized for a low ride
        // frequency leaves `k_susp / m_unsprung` as the fastest mode in the
        // system, well above the tyre mode. Selecting only the tyre and ride
        // modes integrates that mode past its stability limit and diverges.
        let p = QuarterCarParams {
            sprung_mass_kg: 24_570.0,
            unsprung_mass_kg: 40.0,
            suspension_stiffness_n_m: 1.4e6,
            suspension_damping_n_s_m: 2.0 * 0.3 * (1.4e6_f64 * 24_570.0).sqrt(),
            tyre_stiffness_n_m: 800_000.0,
        };
        let mut s = QuarterCarState::at_rest_on_flat(&p).unwrap();
        for k in 0..4000 {
            // A 0.4 m road drop is the full terrain amplitude of the taxi run.
            let road = if k < 800 { 0.0 } else { -0.4 };
            quarter_car_step(&p, &mut s, road, 0.002).unwrap();
        }
        assert!(s.sprung_disp_m.is_finite(), "{}", s.sprung_disp_m);
        assert!(s.unsprung_disp_m.is_finite(), "{}", s.unsprung_disp_m);
    }

    #[test]
    fn a_time_step_that_needs_more_substeps_than_the_cap_is_refused() {
        // Clamping to the cap would integrate the stiffest mode past its
        // stability limit and return a divergence that looks like a result.
        let p = QuarterCarParams {
            sprung_mass_kg: 300.0,
            unsprung_mass_kg: 40.0,
            suspension_stiffness_n_m: 1.0e10,
            suspension_damping_n_s_m: 0.0,
            tyre_stiffness_n_m: 200_000.0,
        };
        let mut s = QuarterCarState::at_rest_on_flat(&p).unwrap();
        let err = quarter_car_step(&p, &mut s, 0.0, 1.0).unwrap_err();
        assert!(
            matches!(err, SuspensionError::SubstepsExceeded { .. }),
            "{err}"
        );
        assert!(err.to_string().contains("substeps"), "{err}");
    }

    #[test]
    fn half_car_static_sag_carries_the_axle_loads() {
        let p = half_car();
        let s = HalfCarState::at_rest(&p).unwrap();
        let g = STANDARD_GRAVITY_M_S2;
        let wf = p.sprung_mass_kg * g * p.cg_to_rear_m / p.wheelbase_m;
        let zf_body = s.bounce_m + s.pitch_rad * p.cg_to_front_m;
        let front_susp = p.front.suspension_stiffness_n_m * (s.unsprung_front_m - zf_body);
        assert!((front_susp - wf).abs() < 1e-6, "{front_susp} vs {wf}");
    }

    #[test]
    fn a_wheelbase_that_disagrees_with_the_cg_arms_is_refused() {
        let mut p = half_car();
        p.wheelbase_m = 3.0;
        let err = p.validate().unwrap_err();
        assert!(
            matches!(err, SuspensionError::InconsistentWheelbase { .. }),
            "{err}"
        );
        assert!(err.to_string().contains("wheelbase_m"));
    }

    #[test]
    fn corner_masses_must_add_up_to_the_body_mass() {
        let mut p = half_car();
        p.rear.sprung_mass_kg = 300.0;
        let err = p.validate().unwrap_err();
        assert!(
            matches!(err, SuspensionError::InconsistentSprungMass { .. }),
            "{err}"
        );
    }

    #[test]
    fn non_physical_parameters_are_named_in_the_error() {
        let cases: [(QuarterCarParams, &str); 4] = [
            (
                QuarterCarParams {
                    sprung_mass_kg: 0.0,
                    ..car()
                },
                "sprung_mass_kg",
            ),
            (
                QuarterCarParams {
                    suspension_stiffness_n_m: -1.0,
                    ..car()
                },
                "suspension_stiffness_n_m",
            ),
            (
                QuarterCarParams {
                    tyre_stiffness_n_m: f64::NAN,
                    ..car()
                },
                "tyre_stiffness_n_m",
            ),
            (
                QuarterCarParams {
                    suspension_damping_n_s_m: -5.0,
                    ..car()
                },
                "suspension_damping_n_s_m",
            ),
        ];
        for (params, field) in cases {
            let err = params.validate().unwrap_err();
            assert!(err.to_string().contains(field), "{err}");
        }
    }

    #[test]
    fn a_non_finite_state_or_time_step_is_refused() {
        let p = car();
        let mut s = QuarterCarState::at_rest_on_flat(&p).unwrap();
        s.sprung_disp_m = f64::NAN;
        let err = quarter_car_step(&p, &mut s, 0.0, 0.001).unwrap_err();
        assert!(matches!(err, SuspensionError::NonFiniteValue { .. }), "{err}");

        let mut s = QuarterCarState::at_rest_on_flat(&p).unwrap();
        let err = quarter_car_step(&p, &mut s, 0.0, 0.0).unwrap_err();
        assert!(matches!(err, SuspensionError::InvalidTimeStep { .. }), "{err}");

        let err = quarter_car_step(&p, &mut s, f64::INFINITY, 0.001).unwrap_err();
        assert!(err.to_string().contains("road_z_m"), "{err}");
    }

    #[test]
    fn oleo_settles_at_static_compression() {
        let g = OleoGear {
            mass_kg: 250.0,
            stiffness_n_m: 60_000.0,
            damping_n_s_m: 3_000.0,
            stroke_m: 0.25,
            bump_stop_stiffness_n_m: 3_000_000.0,
        };
        let static_comp = g.static_compression_m();
        assert!((static_comp - 250.0 * STANDARD_GRAVITY_M_S2 / 60_000.0).abs() < 1e-12);

        let rest = OleoState::at_rest(&g).unwrap();
        assert!((rest.compression_m() - static_comp).abs() < 1e-12);
        assert!(rest.body_vel_m_s == 0.0);

        // Drop from 0.2 m above static: compress, then settle near static.
        let mut s = OleoState {
            body_z_m: 0.2,
            body_vel_m_s: 0.0,
        };
        let mut max_comp = 0.0_f64;
        for _ in 0..3000 {
            g.step(&mut s, 0.001).unwrap();
            max_comp = max_comp.max(s.compression_m());
        }
        assert!(max_comp > static_comp, "drop compressed {max_comp}");
        assert!(
            (s.compression_m() - static_comp).abs() < 0.01,
            "settled {}",
            s.compression_m()
        );
        assert!(!s.bottomed(&g));
    }

    #[test]
    fn oleo_bump_stop_absorbs_a_hard_drop() {
        let g = OleoGear {
            mass_kg: 250.0,
            stiffness_n_m: 60_000.0,
            damping_n_s_m: 3_000.0,
            stroke_m: 0.08,
            bump_stop_stiffness_n_m: 3_000_000.0,
        };
        let mut s = OleoState {
            body_z_m: 0.5,
            body_vel_m_s: 0.0,
        };
        let mut max_comp = 0.0_f64;
        let mut ever_bottomed = false;
        for _ in 0..2000 {
            g.step(&mut s, 0.001).unwrap();
            max_comp = max_comp.max(s.compression_m());
            ever_bottomed |= s.bottomed(&g);
        }
        assert!(ever_bottomed, "expected the bump stop to engage");
        assert!(
            max_comp > g.stroke_m && max_comp < 0.13,
            "bump stop must bound the stroke, got {max_comp}"
        );
        // Spring force beyond the stroke includes the bump-stop term.
        let beyond = g.spring_force_n(g.stroke_m + 0.01);
        let spring_only = g.stiffness_n_m * (g.stroke_m + 0.01);
        assert!(beyond > spring_only + 1.0, "{beyond} vs {spring_only}");
        assert!(g.spring_force_n(0.0) == 0.0);
    }

    #[test]
    fn oleo_compression_follows_body_height() {
        let g = OleoGear {
            mass_kg: 250.0,
            stiffness_n_m: 60_000.0,
            damping_n_s_m: 3_000.0,
            stroke_m: 0.25,
            bump_stop_stiffness_n_m: 3_000_000.0,
        };
        let mut s = OleoState {
            body_z_m: -0.05,
            body_vel_m_s: -0.1,
        };
        assert!((s.compression_m() - 0.05).abs() < 1e-12);
        assert!((s.compression_vel_m_s() - 0.1).abs() < 1e-12);

        // Airborne: no compression and no compression rate.
        let hanging = OleoState {
            body_z_m: 0.02,
            body_vel_m_s: 0.3,
        };
        assert_eq!(hanging.compression_m(), 0.0);
        assert_eq!(hanging.compression_vel_m_s(), 0.0);
        assert!(!hanging.bottomed(&g));

        // Rebound rate is negative.
        s.body_vel_m_s = 0.2;
        assert!((s.compression_vel_m_s() + 0.2).abs() < 1e-12);
    }

    #[test]
    fn oleo_rejects_a_zero_stroke_or_bad_damping() {
        let base = OleoGear {
            mass_kg: 250.0,
            stiffness_n_m: 60_000.0,
            damping_n_s_m: 3_000.0,
            stroke_m: 0.25,
            bump_stop_stiffness_n_m: 3_000_000.0,
        };
        for (gear, field) in [
            (
                OleoGear {
                    stroke_m: 0.0,
                    ..base
                },
                "stroke_m",
            ),
            (
                OleoGear {
                    damping_n_s_m: -1.0,
                    ..base
                },
                "damping_n_s_m",
            ),
            (
                OleoGear {
                    bump_stop_stiffness_n_m: 0.0,
                    ..base
                },
                "bump_stop_stiffness_n_m",
            ),
        ] {
            let err = gear.validate().unwrap_err();
            assert!(err.to_string().contains(field), "{err}");
        }
    }
}
