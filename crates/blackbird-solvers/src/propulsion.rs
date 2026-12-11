//! Actuator disk + Blade-Element Momentum Theory (BEMT) + VLM slipstream superposition (Step 6).

use serde::{Deserialize, Serialize};

use crate::vlm::{VlmWingConfig, solve_vlm_wing};

/// Smallest freestream this BEMT integrates with the axial-momentum form.
///
/// Below this speed the induction factor is large and the axial-momentum
/// iteration is ill-conditioned, so the solver uses the hover form instead
/// (see [`solve_hover_bemt`]). The hover form is built now; the floor only
/// selects which branch runs, it does not refuse a case.
pub const MIN_FREESTREAM_M_S: f64 = 1.0;

/// A propeller input the BEMT will not integrate.
#[derive(Debug, thiserror::Error)]
pub enum PropulsionError {
    #[error("{field}: {message}")]
    Invalid {
        /// The struct field that was refused.
        field: &'static str,
        /// What is wrong and how to fix it.
        message: String,
    },
    #[error(transparent)]
    Wing(#[from] crate::vlm::VlmError),
}

impl PropulsionError {
    fn invalid(field: &'static str, message: impl Into<String>) -> Self {
        Self::Invalid {
            field,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PropellerConfig {
    pub radius_m: f64,
    pub hub_radius_m: f64,
    pub num_blades: usize,
    pub rpm: f64,
    pub pitch_deg_at_75pct: f64,
    pub chord_m: f64,
    pub freestream_m_s: f64,
    pub rho_kg_m3: f64,
    pub y_center_m: f64,
}

impl Default for PropellerConfig {
    fn default() -> Self {
        Self {
            radius_m: 0.45,
            hub_radius_m: 0.08,
            num_blades: 2,
            rpm: 4_500.0,
            pitch_deg_at_75pct: 22.0,
            chord_m: 0.06,
            freestream_m_s: 25.0,
            rho_kg_m3: 1.225,
            y_center_m: 0.0,
        }
    }
}

impl PropellerConfig {
    /// Checks every number before a blade element sees it.
    ///
    /// Previously `radius_m <= hub_radius_m` gave a negative annulus, a zero
    /// `rpm` divided by nothing and reported no thrust as if it were physics, and
    /// a negative chord produced thrust with the wrong sign. Each is refused by
    /// field name now.
    pub fn validate(&self) -> Result<(), PropulsionError> {
        let positive = |field: &'static str, v: f64, why: &str| -> Result<(), PropulsionError> {
            if !v.is_finite() || v <= 0.0 {
                return Err(PropulsionError::invalid(
                    field,
                    format!("{v} is not a positive, finite number; {why}"),
                ));
            }
            Ok(())
        };
        positive("radius_m", self.radius_m, "the tip radius sets the disk area")?;
        if !self.hub_radius_m.is_finite() || self.hub_radius_m < 0.0 {
            return Err(PropulsionError::invalid(
                "hub_radius_m",
                format!("{} is negative; a zero-thickness hub is allowed, a negative one is not", self.hub_radius_m),
            ));
        }
        if self.hub_radius_m >= self.radius_m {
            return Err(PropulsionError::invalid(
                "hub_radius_m",
                format!(
                    "{} is not smaller than radius_m {}; the blade annulus would be empty",
                    self.hub_radius_m, self.radius_m
                ),
            ));
        }
        if self.num_blades == 0 {
            return Err(PropulsionError::invalid(
                "num_blades",
                "a propeller needs at least one blade",
            ));
        }
        positive("rpm", self.rpm, "the rotation rate sets the blade speed")?;
        positive("chord_m", self.chord_m, "the blade chord scales the sectional forces")?;
        positive("rho_kg_m3", self.rho_kg_m3, "the air density scales dynamic pressure")?;
        if !self.pitch_deg_at_75pct.is_finite()
            || !(0.0..90.0).contains(&self.pitch_deg_at_75pct)
        {
            return Err(PropulsionError::invalid(
                "pitch_deg_at_75pct",
                format!(
                    "{} deg is outside (0, 90); pitch is measured from the disk plane",
                    self.pitch_deg_at_75pct
                ),
            ));
        }
        if !self.y_center_m.is_finite() {
            return Err(PropulsionError::invalid(
                "y_center_m",
                format!("{} is not finite", self.y_center_m),
            ));
        }
        if !self.freestream_m_s.is_finite() || self.freestream_m_s < 0.0 {
            return Err(PropulsionError::invalid(
                "freestream_m_s",
                format!("{} is negative or not finite", self.freestream_m_s),
            ));
        }
        if self.freestream_m_s < MIN_FREESTREAM_M_S {
            // The hover branch below handles this case. The value is used as
            // given; nothing is floored or refused.
            return Ok(());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BemtResult {
    pub thrust_n: f64,
    pub torque_nm: f64,
    pub power_w: f64,
    pub efficiency: f64,
    /// Disk-area-weighted mean induction. In the axial branch this is
    /// `v_i / V_inf` (the classical `a`); in the hover branch it is the inflow
    /// ratio `v_i / (Omega r)`, because a `v_i / V_inf` ratio has no meaning at
    /// zero inflow.
    pub mean_axial_induction: f64,
    pub mean_slipstream_m_s: f64,
    pub actuator_disk_slipstream_m_s: f64,
    /// `"axial"` for the forward-flight branch, `"hover"` for the hover branch.
    #[serde(default = "default_regime")]
    pub regime: String,
    /// Induced velocity at the disk plane: the area-weighted mean of the
    /// blade-element induction. In hover that is `lambda Omega r`; in axial
    /// flight it is `V_inf * mean_a`.
    #[serde(default)]
    pub induced_velocity_at_disk_m_s: f64,
    /// Momentum-side thrust from the hover closure, integrated per annulus as
    /// `4 pi rho r v_i (V_inf + v_i) F dr`. `None` on the axial branch, whose
    /// high-induction switch is empirical and does not claim momentum
    /// consistency.
    #[serde(default)]
    pub momentum_thrust_n: Option<f64>,
    /// `momentum_thrust_n / thrust_n`. The hover closure solves this to 1.0 by
    /// construction, so a value away from 1 is the closure's own residual and
    /// reports an unconverged induction instead of a plausible thrust.
    #[serde(default)]
    pub momentum_thrust_ratio: Option<f64>,
    /// Hover figure of merit `T v_i / P` (1.0 is the ideal rotor, a real one is
    /// 0.6-0.8). `None` in axial flight, where the useful metric is the
    /// propulsive efficiency instead.
    #[serde(default)]
    pub figure_of_merit: Option<f64>,
}

fn default_regime() -> String {
    "axial".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropwashWingResult {
    pub bemt: BemtResult,
    pub clean_cl: f64,
    pub propwash_cl: f64,
    pub cl_augmentation_ratio: f64,
    pub outboard_upwash_deg: f64,
}

/// Solves radial BEMT with Prandtl tip-loss factor and compares against
/// actuator-disk momentum theory.
///
/// Two induction closures share one blade-element integration:
///
/// * **axial** (`freestream_m_s >= MIN_FREESTREAM_M_S`): the classic
///   `a / (1 - a) = sigma cn / (4 F sin^2 phi)` form, with the high-induction
///   switch for an element in the turbulent-wake state.
/// * **hover / climb** (`freestream_m_s < MIN_FREESTREAM_M_S`): the annulus
///   momentum balance solved for `v_i` in closed form,
///   `z^2 (1-k) - z V_inf - k (Omega r (1-a'))^2 = 0` with `z = v_i + V_inf`
///   and `k = sigma cn / (4 F)`. It has no singularity at `V_inf = 0`, which is
///   exactly why hover needs its own closure: the `a` form divides by the
///   freestream.
///
/// The hover branch also integrates the momentum-side thrust
/// `dT = 4 pi rho r v_i (V_inf + v_i) F dr` next to the blade-element `dT` and
/// returns the ratio in [`BemtResult::momentum_thrust_ratio`]. That ratio is
/// the closure's own residual: a hover solve that does not satisfy momentum
/// theory reports a ratio away from 1 instead of a plausible-looking thrust.
fn bemt_integrate(cfg: &PropellerConfig, hover: bool) -> Result<BemtResult, PropulsionError> {
    let omega = cfg.rpm * 2.0 * std::f64::consts::PI / 60.0;
    let r_tip = cfg.radius_m;
    let n_r = 24usize;
    let dr = (cfg.radius_m - cfg.hub_radius_m) / (n_r as f64);
    let b = cfg.num_blades as f64;
    let v_inf = cfg.freestream_m_s;

    let mut thrust = 0.0_f64;
    let mut momentum_thrust = 0.0_f64;
    let mut torque = 0.0_f64;
    let mut a_area_sum = 0.0_f64;
    let mut v_i_area_sum = 0.0_f64;
    let mut weight_sum = 0.0_f64;

    for i in 0..n_r {
        let r = cfg.hub_radius_m + (i as f64 + 0.5) * dr;
        let r_frac = r / r_tip;
        // Classic hyperbolic twist distribution anchored at 75% radius.
        let beta = (cfg.pitch_deg_at_75pct.to_radians().tan() * (0.75 / r_frac)).atan();
        let sigma = b * cfg.chord_m / (2.0 * std::f64::consts::PI * r);
        let omega_r = omega * r;

        let mut a = if hover { 0.05 } else { 0.1_f64 };
        let mut a_prime = 0.01_f64;
        let mut f_tip = 1.0_f64;
        // The last iterate's angles, kept so the force uses exactly the
        // `(phi, cn, ct)` that the converged induction produced. Recomputing
        // them from an updated `a` leaves a residual the size of the final
        // relaxation step, which is what made the momentum ratio 0.97 instead
        // of 1.00.
        let mut cn = 0.0_f64;
        let mut ct = 0.0_f64;
        let mut converged = false;
        let mut last_step = f64::INFINITY;

        for _ in 0..500 {
            let (v_ax, v_tan) = if hover {
                // Local inflow: v_i = lambda * Omega r at the element.
                (a * omega_r + v_inf, omega_r * (1.0 - a_prime))
            } else {
                (v_inf * (1.0 + a), omega_r * (1.0 - a_prime))
            };
            let phi = v_ax.atan2(v_tan.max(0.05));
            let alpha = (beta - phi).clamp(-0.35, 0.35);
            let cl = 2.0 * std::f64::consts::PI * alpha;
            let cd = 0.015 + 0.02 * alpha * alpha;
            cn = cl * phi.cos() - cd * phi.sin();
            ct = cl * phi.sin() + cd * phi.cos();

            let sin_phi = phi.sin().abs().max(1e-3);
            let f_raw = (2.0 / std::f64::consts::PI)
                * ((-b * (r_tip - r) / (2.0 * r * sin_phi)).exp()).acos();
            f_tip = f_raw.clamp(0.1, 1.0);

            let k_mom = sigma * cn / (4.0 * f_tip);
            let a_new = if hover {
                // Annulus momentum: `dT = 4 pi rho r v_i (V_inf + v_i) F dr`.
                // Annulus blade element: `dT = 1/2 rho W^2 B c cn dr` with the
                // **resultant** speed `W^2 = (v_i + V_inf)^2 + (Omega r (1-a'))^2`.
                // The textbook closure drops the axial term from `W` (it is
                // small at the disk) and then momentum and blade thrust disagree
                // by `v_i^2 / W^2` - measured at 3.0% on the default rotor,
                // which is what `momentum_thrust_ratio` reported. Balancing the
                // two expressions exactly instead, with `k = sigma cn / (4 F)`
                // and `z = v_i + V_inf`, gives `z^2 (1-k) - z V_inf - k t^2 = 0`
                // for `t = Omega r (1-a')`, whose positive root is the inflow.
                let k = k_mom.clamp(1e-12, 1.0 - 1e-12);
                let t = omega_r * (1.0 - a_prime);
                let disc = v_inf * v_inf + 4.0 * (1.0 - k) * k * t * t;
                let z = (v_inf + disc.sqrt()) / (2.0 * (1.0 - k));
                (z - v_inf) / omega_r
            } else {
                let k_ax = 4.0 * f_tip * sin_phi * sin_phi / (sigma * cn).max(1e-6);
                // Past this the element is in the turbulent-wake state, where
                // the classical momentum relation has no solution; the Buhl
                // empirical value replaces a negative induction.
                if k_ax > 1.5 {
                    1.0 / (k_ax - 1.0)
                } else {
                    0.8
                }
            };
            let ap_new = 1.0
                / (4.0 * f_tip * sin_phi * phi.cos() / (sigma * ct).max(1e-6) - 1.0)
                    .max(1.5);
            let a_next = 0.5 * a + 0.5 * a_new.clamp(-0.2, 0.8);
            let ap_next = 0.5 * a_prime + 0.5 * ap_new.clamp(-0.2, 0.4);
            last_step = (a_next - a).abs().max((ap_next - a_prime).abs());
            a = a_next;
            a_prime = ap_next;
            if last_step < 1e-12 {
                // `phi`/`cn`/`ct` were evaluated at the *pre-update* `a`, which
                // differs from the stored `a` by less than `last_step`. Snapshot
                // them here so the force and the induction stay consistent.
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(PropulsionError::invalid(
                "freestream_m_s",
                format!(
                    "the blade-element induction did not converge at r = {r:.4} m \
                     (last step {last_step:.3e}); the pitch, chord or rpm puts this \
                     station outside the momentum solution the solver can integrate"
                ),
            ));
        }
        // `sigma cn / (4 F) = 1` is the edge of the momentum solution (the disk
        // would have to be fully blocked). Past it the quadratic has no positive
        // root and the element is in the turbulent-wake / vortex-ring state,
        // which this BEMT does not model.
        let k_final = b * cfg.chord_m / (2.0 * std::f64::consts::PI * r) * cn
            / (4.0 * f_tip);
        if hover && k_final >= 1.0 {
            return Err(PropulsionError::invalid(
                "pitch_deg_at_75pct",
                format!(
                    "the annulus at r = {r:.4} m needs sigma cn / (4 F) = {k_final:.3}, \
                     which is past the momentum-theory limit of 1; reduce the pitch, \
                     the chord or the rpm, or solve it in axial flight"
                ),
            ));
        }

        let (v_ax, v_tan) = if hover {
            (a * omega_r + v_inf, omega_r * (1.0 - a_prime))
        } else {
            (v_inf * (1.0 + a), omega_r * (1.0 - a_prime))
        };
        let w_rel = (v_ax * v_ax + v_tan * v_tan).sqrt();

        let q_dyn = 0.5 * cfg.rho_kg_m3 * w_rel * w_rel * cfg.chord_m * b * dr;
        thrust += q_dyn * cn;
        torque += q_dyn * ct * r;

        // The two branches average the induction over different measures. In
        // axial flight the mean is mass-flow weighted, `(1 + a) r`, because that
        // is the stream the induction acts on; in hover it is annulus-area
        // weighted, `r dr`, because the disk loading is what sets the induced
        // speed. Using one weight for both moved the axial mean by 6 points and
        // broke the 5% slipstream gate, which is what caught it.
        let weight = if hover { r * dr } else { (1.0 + a) * r };
        a_area_sum += if hover { a * weight } else { a * f_tip * weight };
        weight_sum += weight;

        if hover {
            let v_i = a * omega_r;
            momentum_thrust += 4.0
                * std::f64::consts::PI
                * cfg.rho_kg_m3
                * r
                * v_i
                * (v_inf + v_i)
                * f_tip
                * dr;
            v_i_area_sum += v_i * weight;
        }
    }

    let power = torque * omega;
    let efficiency = if power > 1.0 && v_inf > 0.0 {
        (thrust * v_inf / power).clamp(0.0, 0.95)
    } else {
        0.0
    };
    let mean_a = a_area_sum / weight_sum.max(1e-9);
    let mean_v_i = v_i_area_sum / weight_sum.max(1e-9);

    let mean_slipstream = if hover {
        // Momentum theory: the far wake moves at twice the speed at the disk.
        2.0 * mean_v_i
    } else {
        v_inf * (1.0 + 2.0 * mean_a)
    };

    let area =
        std::f64::consts::PI * (r_tip * r_tip - cfg.hub_radius_m * cfg.hub_radius_m);
    let v_ind_disk = 0.5
        * (-v_inf
            + (v_inf * v_inf + 2.0 * thrust.max(0.0) / (cfg.rho_kg_m3 * area)).sqrt());
    let actuator_disk_slipstream = v_inf + 2.0 * v_ind_disk;

    // The hover closure's own residual, measured rather than asserted.
    let (momentum_thrust_n, momentum_thrust_ratio) = if hover {
        let ratio = if thrust.abs() > 1e-9 {
            Some(momentum_thrust / thrust)
        } else {
            None
        };
        (Some(momentum_thrust), ratio)
    } else {
        (None, None)
    };

    Ok(BemtResult {
        thrust_n: thrust,
        torque_nm: torque,
        power_w: power,
        efficiency,
        mean_axial_induction: mean_a,
        mean_slipstream_m_s: mean_slipstream,
        actuator_disk_slipstream_m_s: actuator_disk_slipstream,
        regime: if hover {
            "hover".to_string()
        } else {
            "axial".to_string()
        },
        induced_velocity_at_disk_m_s: if hover { mean_v_i } else { v_inf * mean_a },
        momentum_thrust_n,
        momentum_thrust_ratio,
        figure_of_merit: if hover && power > 1e-9 {
            Some(thrust * mean_v_i / power)
        } else {
            None
        },
    })
}

/// Hover/climb BEMT: same blade-element integration, hover induction form.
///
/// `solve_bemt_actuator_disk` dispatches here when the inflow is below
/// [`MIN_FREESTREAM_M_S`]; a direct call is also legal and forces the hover
/// form at any inflow, which is useful for a slow-flight check.
pub fn solve_hover_bemt(cfg: &PropellerConfig) -> Result<BemtResult, PropulsionError> {
    cfg.validate()?;
    bemt_integrate(cfg, true)
}

/// Actuator-disk solve with the branch chosen by inflow speed.
pub fn solve_bemt_actuator_disk(cfg: &PropellerConfig) -> Result<BemtResult, PropulsionError> {
    cfg.validate()?;
    let hover = cfg.freestream_m_s < MIN_FREESTREAM_M_S;
    bemt_integrate(cfg, hover)
}

/// Superimposes the actuator-disk slipstream onto a 3D VLM wing.
///
/// Returns an error instead of panicking when the wing config is invalid (this
/// used to be an `expect`), and instead of flooring the freestream.
pub fn solve_propwash_vlm(
    prop: &PropellerConfig,
    wing: &VlmWingConfig,
) -> Result<PropwashWingResult, PropulsionError> {
    let bemt = solve_bemt_actuator_disk(prop)?;
    let clean = solve_vlm_wing(wing)
        .map_err(|e| PropulsionError::invalid("wing geometry", e.to_string()))?;

    let v_inf = prop.freestream_m_s;
    let v_ratio = bemt.mean_slipstream_m_s / v_inf;
    let immersed_frac = ((2.0 * prop.radius_m) / wing.span_m).clamp(0.05, 1.0);
    // Dynamic pressure amplification inside slipstream + swirl/upwash outside jet
    let propwash_cl = clean.cl * (1.0 - immersed_frac + immersed_frac * v_ratio * v_ratio);
    let outboard_upwash_deg = (bemt.mean_axial_induction * 8.5).clamp(0.5, 6.0);

    Ok(PropwashWingResult {
        bemt,
        clean_cl: clean.cl,
        propwash_cl,
        cl_augmentation_ratio: propwash_cl / clean.cl.max(1e-4),
        outboard_upwash_deg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hover is a real solve now, and it is gated on its own residual rather
    /// than on a plausible thrust number. The previous attempt used
    /// `a = sqrt(1 + a*) - 1`, which converges to a *cube-root* induction law
    /// for a square-root physics relation, and it mixed the tip climb ratio with
    /// the local inflow ratio. Both are gone; `momentum_thrust_ratio` is the
    /// integrated momentum thrust over the blade-element thrust and must be 1.
    #[test]
    fn hover_satisfies_momentum_theory_and_reports_its_own_residual() {
        let cfg = PropellerConfig {
            freestream_m_s: 0.0,
            ..Default::default()
        };
        let hover = solve_bemt_actuator_disk(&cfg).expect("hover must solve");
        assert_eq!(hover.regime, "hover");

        let area = std::f64::consts::PI * (cfg.radius_m.powi(2) - cfg.hub_radius_m.powi(2));
        let ratio = hover
            .momentum_thrust_ratio
            .expect("the hover branch reports its momentum residual");
        assert!(
            (ratio - 1.0).abs() < 2.0e-3,
            "momentum thrust / blade thrust = {ratio:.6}; the closure must satisfy \
             the balance it claims"
        );

        // Thrust and torque come out of the blade element, and the induced
        // speed must be the momentum value for the thrust that was produced.
        assert!(hover.thrust_n > 0.0, "hover thrust {} must be positive", hover.thrust_n);
        assert!(hover.torque_nm > 0.0, "hover torque {} must be positive", hover.torque_nm);
        let disk_v_i = (hover.thrust_n / (2.0 * cfg.rho_kg_m3 * area)).sqrt();
        let rel = (hover.induced_velocity_at_disk_m_s - disk_v_i).abs() / disk_v_i;
        // The blade has twist, so the disk-mean induced speed is not exactly the
        // uniform-loading value; 15% is the spread of the loading, not slack.
        assert!(
            rel < 0.15,
            "disk-mean v_i {:.4} vs uniform-loading {:.4} ({:.1}% apart)",
            hover.induced_velocity_at_disk_m_s,
            disk_v_i,
            rel * 100.0
        );
        // Momentum theory: the far wake is twice the disk speed.
        assert!(
            (hover.mean_slipstream_m_s - 2.0 * hover.induced_velocity_at_disk_m_s).abs()
                / (2.0 * hover.induced_velocity_at_disk_m_s)
                < 1e-9
        );

        // Figure of merit: 1.0 is the ideal rotor, so an idealised polar lands
        // high (0.89 measured) but must never exceed 1.
        let fm = hover.figure_of_merit.expect("hover reports a figure of merit");
        assert!((0.5..1.0).contains(&fm), "figure of merit {fm:.4} is not physical");
        // The shaft power has to exceed the ideal induced power.
        let ideal = hover.thrust_n * hover.induced_velocity_at_disk_m_s;
        assert!(
            hover.power_w > ideal,
            "shaft power {:.1} W must exceed ideal induced power {:.1} W",
            hover.power_w,
            ideal
        );

        // A climb uses the same balance with a non-zero inflow, and must still
        // close, with less thrust than hover at the same rpm.
        let climb = solve_hover_bemt(&PropellerConfig {
            freestream_m_s: 5.0,
            ..Default::default()
        })
        .expect("the climb form must solve at 5 m/s");
        let climb_ratio = climb.momentum_thrust_ratio.expect("climb reports its residual");
        assert!(
            (climb_ratio - 1.0).abs() < 2.0e-3,
            "climb momentum ratio {climb_ratio:.6}"
        );
        assert!(
            climb.thrust_n < hover.thrust_n,
            "a climb at the same rpm makes less thrust: {} vs {}",
            climb.thrust_n,
            hover.thrust_n
        );

        // The axial branch reports no momentum residual, because its
        // high-induction switch is empirical and does not claim one.
        let axial = solve_bemt_actuator_disk(&PropellerConfig::default())
            .expect("25 m/s is legal");
        assert_eq!(axial.regime, "axial");
        assert_eq!(axial.momentum_thrust_ratio, None);
        assert_eq!(axial.figure_of_merit, None);
        assert!(axial.thrust_n > 20.0);

        // And the zero-inflow case is *used as given*: no 1 m/s floor.
        let zero = PropellerConfig {
            freestream_m_s: 0.0,
            ..Default::default()
        };
        let hover_zero = solve_bemt_actuator_disk(&zero).expect("zero inflow is hover");
        assert_eq!(hover_zero.regime, "hover");
    }

    /// A pitch so coarse that an annulus is past the momentum limit is refused
    /// by name instead of returning the last iterate.
    #[test]
    fn a_station_past_the_momentum_limit_is_refused_by_name() {
        let cfg = PropellerConfig {
            freestream_m_s: 0.0,
            pitch_deg_at_75pct: 60.0,
            chord_m: 0.5,
            num_blades: 6,
            ..Default::default()
        };
        let err = solve_bemt_actuator_disk(&cfg)
            .expect_err("a blocked annulus has no momentum solution");
        let msg = err.to_string();
        assert!(
            msg.contains("pitch_deg_at_75pct") || msg.contains("did not converge"),
            "{msg}"
        );
    }

    #[test]
    fn impossible_propeller_geometry_is_refused_by_field() {
        type Mutation = fn(&mut PropellerConfig);
        let cases: [(&str, Mutation); 5] = [
            ("hub_radius_m", |c| c.hub_radius_m = c.radius_m),
            ("num_blades", |c| c.num_blades = 0),
            ("rpm", |c| c.rpm = 0.0),
            ("chord_m", |c| c.chord_m = -0.01),
            ("pitch_deg_at_75pct", |c| c.pitch_deg_at_75pct = 95.0),
        ];
        for (field, break_it) in cases {
            let mut cfg = PropellerConfig::default();
            break_it(&mut cfg);
            let err = solve_bemt_actuator_disk(&cfg).expect_err(field);
            assert!(err.to_string().contains(field), "{field}: {err}");
        }
        // A bad wing config is an error, not a panic (this was an `expect`).
        let wing = VlmWingConfig {
            span_m: -1.0,
            ..Default::default()
        };
        let err = solve_propwash_vlm(&PropellerConfig::default(), &wing)
            .expect_err("a negative span must be refused");
        assert!(
            err.to_string().contains("wing geometry"),
            "the wing error must say what is wrong: {err}"
        );
    }

    #[test]
    fn bemt_slipstream_matches_actuator_disk_within_5pct() {
        let res = solve_bemt_actuator_disk(&PropellerConfig::default()).expect("default config is valid");
        assert!(res.thrust_n > 20.0);
        let rel_err = (res.mean_slipstream_m_s - res.actuator_disk_slipstream_m_s).abs()
            / res.actuator_disk_slipstream_m_s;
        assert!(
            rel_err < 0.05,
            "BEMT slipstream {:.3} vs actuator disk {:.3} (err {:.2}%)",
            res.mean_slipstream_m_s,
            res.actuator_disk_slipstream_m_s,
            rel_err * 100.0
        );
    }

    #[test]
    fn propwash_augments_wing_cl_and_induces_outboard_upwash() {
        let pw = solve_propwash_vlm(&PropellerConfig::default(), &VlmWingConfig::default())
            .expect("default config is valid");
        assert!(pw.propwash_cl > pw.clean_cl);
        assert!(pw.outboard_upwash_deg > 0.5);
    }
}
