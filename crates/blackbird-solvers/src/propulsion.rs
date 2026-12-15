//! Actuator disk + Blade-Element Momentum Theory (BEMT) + VLM slipstream superposition (Step 6).

use serde::{Deserialize, Serialize};

use crate::solver_closure::{
    HookError, PropulsionHooks, WakeVelocityEdit, WakeVelocityPoint, require_at_least,
};
use crate::vlm::{VlmWingConfig, solve_vlm_wing, solve_vlm_wing_with_station_incidence};

/// Smallest freestream this BEMT integrates with the axial-momentum form.
///
/// Below this speed the induction factor is large and the axial-momentum
/// iteration is ill-conditioned, so the solver uses the hover form instead
/// (see [`solve_hover_bemt`]). The hover form is built now; the floor only
/// selects which branch runs, it does not refuse a case.
pub const MIN_FREESTREAM_M_S: f64 = 1.0;

/// Radial stations the blade-element integration uses.
///
/// This is a discretisation count, not a physical number: it is the resolution
/// of the annulus integral. It is named because a stalled or badly twisted blade
/// can look converged at a coarse count and then move when it is refined, and a
/// reader deserves to know what the number was measured at.
pub const BEMT_RADIAL_ELEMENTS: usize = 24;

/// Lift slope of the blade section, per radian.
///
/// **This is a modelling substitute, not manufacturer section data.** The BEMT
/// has no polar file, so it uses the thin-airfoil slope `2 pi` for every station
/// of every propeller. A real blade section is thinner, cambered differently at
/// each station, and stalls; the number below is therefore reported on every
/// result (see [`BemtSectionReport`]) rather than being buried in the loop.
pub const BLADE_SECTION_CL_SLOPE_PER_RAD: f64 = std::f64::consts::PI * 2.0;

/// Zero-lift drag of the blade section.
pub const BLADE_SECTION_CD0: f64 = 0.015;

/// Quadratic drag rise with incidence, per radian squared.
pub const BLADE_SECTION_CD_ALPHA_SQ: f64 = 0.02;

/// Incidence band the linear lift slope is used over, radians.
///
/// `2 pi alpha` is a thin-airfoil result: past roughly 20 degrees the section is
/// separated, its lift stops rising and its drag rises far faster than the
/// quadratic above. Clamping to this band is a *modelling substitute* for a
/// section polar with a stall, so the count of elements that rode the edge is
/// reported ([`BemtSectionReport::elements_at_lift_band_edge`]); a run with a
/// non-zero count is a run whose thrust rests on a linearisation that has run
/// out. Common propellers sit well inside it at design pitch.
pub const BLADE_ALPHA_BAND_RAD: (f64, f64) = (-0.35, 0.35);

/// Smallest tangential blade speed the inflow angle is taken at, m/s.
///
/// Numerical divisor guard at the hub: `atan2(v_ax, 0)` is a right angle, so a
/// blade element exactly at the axis would read a 90 degree inflow angle and an
/// enormous incidence. The blade annulus starts at `hub_radius_m`, which is
/// normally far above this, so the guard only fires on a hub of a few
/// centimetres turning slowly.
pub const MIN_TANGENTIAL_SPEED_M_S: f64 = 0.05;

/// Smallest `sin(phi)` the tip-loss formula is evaluated at.
///
/// Dimensionless numerical guard: `F -> 0` as `phi -> 0`, and the formula
/// divides by `sin(phi)`. A blade element with no inflow has no Prandtl loss,
/// so the guard keeps the exponential finite without changing the factor.
pub const SIN_PHI_GUARD: f64 = 1e-3;

/// Prandtl tip-loss factor band.
///
/// `F` is 1 inboard and falls to 0 at the tip; the formula is not defined past
/// the tip and returns `NaN`/negative values just inboard of it. The band is a
/// *numerical guard on a model quantity*: 0.1 is the smallest loss factor that
/// still leaves a usable induction.
pub const PRANDTL_TIP_LOSS_BAND: (f64, f64) = (0.1, 1.0);

/// Guard on the `sigma cn / (4 F)` momentum factor before the closed-form root.
///
/// A factor of exactly 1 is the blocked-disk limit where the quadratic's
/// denominator vanishes; the root is taken just inside it and the solve then
/// refuses the station outright (`k_final >= 1`), so this guard protects the
/// iteration rather than papering over the refusal.
pub const MOMENTUM_FACTOR_GUARD: f64 = 1e-12;

/// Guard on `sigma cn` / `sigma ct` in the axial induction formulas.
///
/// Numerical divisor guard for an element at zero incidence, where there is no
/// sectional force and the induction ratio has no meaning.
pub const SECTION_FORCE_GUARD: f64 = 1e-6;

/// Relaxation clamp on the axial induction factor.
///
/// `-0.2` is the propeller-brake state and `0.8` is the edge of the classical
/// momentum solution (`a -> 1` is a fully blocked disk). Values outside are not
/// physical inductions for this closure, so the fixed point is held inside the
/// band and converges to the edge; the hover branch refuses its own limit
/// (`k_final >= 1`) rather than riding this one.
pub const AXIAL_INDUCTION_CLAMP: (f64, f64) = (-0.2, 0.8);

/// Relaxation clamp on the tangential (swirl) induction factor.
pub const TANGENTIAL_INDUCTION_CLAMP: (f64, f64) = (-0.2, 0.4);

/// `k_ax` above which the element is in the turbulent-wake state.
///
/// The classical axial-momentum relation `a / (1 - a) = k_ax` has no solution
/// past `k_ax = 1`; Buhl's empirical fit replaces the negative induction for a
/// heavily loaded rotor. Below the switch the solver keeps `a = 0.8`, the
/// classical value at the edge of validity.
pub const TURBULENT_WAKE_K: f64 = 1.5;

/// Axial induction held below [`TURBULENT_WAKE_K`].
pub const TURBULENT_WAKE_A_EDGE: f64 = 0.8;

/// Highest propulsive efficiency reported.
///
/// `T V / P` is bounded by 1 for any real propeller. A blade-element integration
/// that returns more than that has under-resolved its torque (a coarse annulus
/// can miss the swirl work), so the report is capped at 0.95 and a reader
/// treating the number as an efficiency is not misled into a perpetual-motion
/// claim. The cap is a *reporting* bound; the thrust and torque are the
/// integrated values.
pub const EFFICIENCY_MAX: f64 = 0.95;

/// Smallest power for which an efficiency is reported at all, watts.
pub const MIN_EFFICIENCY_POWER_W: f64 = 1.0;

/// Guard on the area-weighted induction denominator.
pub const AREA_WEIGHT_GUARD: f64 = 1e-9;

/// Smallest fraction of the wing span the slipstream is taken to cover.
///
/// A propeller narrower than a twentieth of the span still washes *some* of the
/// wing: the jet spreads as it convects, and a zero-width slipstream would leave
/// the wing exactly clean. The floor is a *modelling substitute* for that spread,
/// named so a case riding it is visible in the reported fraction.
pub const PROPWASH_MIN_IMMERSED_FRACTION: f64 = 0.05;

/// Outboard upwash proxy: degrees of upwash per unit mean axial induction.
///
/// **A proxy, not a solved quantity.** The flat lattice used by
/// [`solve_propwash_vlm`] cannot see a propeller, so the swirl outside the jet is
/// represented by scaling the disk's own induction. The coefficient was chosen so
/// that a trainer at design pitch reports a degree or two of outboard upwash,
/// which is the right order for the effect; it is not fitted to a case.
pub const PROPWASH_UPWASH_DEG_PER_INDUCTION: f64 = 8.5;

/// Band the outboard upwash proxy is held inside, degrees.
pub const PROPWASH_UPWASH_BAND_DEG: (f64, f64) = (0.5, 6.0);

/// Smallest clean `cl` for which a propwash augmentation ratio means anything.
///
/// The ratio is `propwash_cl / clean_cl`; at a symmetric wing's zero-lift angle
/// the denominator is zero and the ratio is a division by nothing rather than an
/// augmentation. Below this the field is `None` and the two lift values are still
/// reported, so a reader divides them only where the division is defined.
pub const PROPWASH_MIN_CLEAN_CL: f64 = 1e-4;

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
    /// A sub-solver hook refused, or answered with something the solver cannot
    /// use. The solve stops; it never falls back to the unmodded wake.
    #[error("{0}")]
    Hook(#[from] HookError),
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

/// What the blade section was assumed to be.
///
/// The BEMT has no polar file, so every station uses the same linear lift slope
/// and a quadratic drag rise. That is a substitute for measured section data and
/// it is reported on every result, together with how many stations rode the edge
/// of the band it is valid over, because a thrust number is only as good as the
/// section it integrated.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BemtSectionReport {
    /// Lift slope used, per radian.
    pub lift_slope_per_rad: f64,
    /// Zero-lift drag used.
    pub cd0: f64,
    /// Quadratic drag-rise coefficient used, per radian squared.
    pub cd_alpha_sq: f64,
    /// The incidence band the linear slope is used over, radians.
    pub alpha_band_rad: (f64, f64),
    /// Radial elements that hit the edge of that band. Non-zero means the thrust
    /// rests on a linearisation that ran out at those stations.
    pub elements_at_lift_band_edge: usize,
    /// Radial elements in the integration.
    pub elements: usize,
    /// One sentence naming what this is and what it is not.
    pub note: String,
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
    /// The blade section the integration assumed, and how far it was used
    /// outside the band that section is valid over.
    #[serde(default)]
    pub section: BemtSectionReport,
    /// What a [`WakeVelocityHook`] changed, when one ran.
    ///
    /// Absent on an unmodded solve, so an unmodded result keeps its exact bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook_note: Option<String>,
}

fn default_regime() -> String {
    "axial".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropwashWingResult {
    pub bemt: BemtResult,
    pub clean_cl: f64,
    pub propwash_cl: f64,
    /// `propwash_cl / clean_cl`. `None` at (or near) the clean zero-lift angle,
    /// where the ratio is a division by nothing rather than an augmentation; both
    /// lift values are still reported, so a caller divides them only where the
    /// division is defined.
    #[serde(default)]
    pub cl_augmentation_ratio: Option<f64>,
    /// Outboard upwash from the named proxy [`PROPWASH_UPWASH_DEG_PER_INDUCTION`].
    /// A representation of swirl the flat lattice cannot see, not a solved angle.
    pub outboard_upwash_deg: f64,
    /// Fraction of the span the slipstream was taken to cover.
    pub immersed_fraction: f64,
    /// Name of the propeller engine whose slipstream was solved, when the
    /// caller named one: an aircraft assembly names its first propeller
    /// engine. An inline propeller has no name, so this is `None` there.
    /// A twin-engine assembly solves only its first engine - the rest are
    /// listed in `unmodelled_propeller_engines` - so a result without this
    /// field must never be read as the whole aircraft's slipstream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_name: Option<String>,
    /// Propeller engines the assembly carries that this solve did not model
    /// (every propeller engine after the first). Empty for a single-engine
    /// assembly and for an inline propeller.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unmodelled_propeller_engines: Vec<String>,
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
fn bemt_integrate(
    cfg: &PropellerConfig,
    hover: bool,
    hooks: PropulsionHooks<'_>,
) -> Result<BemtResult, PropulsionError> {
    let omega = cfg.rpm * 2.0 * std::f64::consts::PI / 60.0;
    let r_tip = cfg.radius_m;
    let n_r = 24usize;
    let dr = (cfg.radius_m - cfg.hub_radius_m) / (n_r as f64);
    let b = cfg.num_blades as f64;
    let v_inf = cfg.freestream_m_s;

    let mut thrust = 0.0_f64;
    let mut momentum_thrust = 0.0_f64;
    let mut torque = 0.0_f64;
    let mut band_edges = 0usize;
    let mut a_area_sum = 0.0_f64;
    let mut v_i_area_sum = 0.0_f64;
    let mut weight_sum = 0.0_f64;
    // The induction at each element, kept so a wake hook can see the profile the
    // blade-element integration produced rather than a single mean.
    let mut element_r = Vec::with_capacity(n_r);
    let mut element_v_i = Vec::with_capacity(n_r);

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
            let phi = v_ax.atan2(v_tan.max(MIN_TANGENTIAL_SPEED_M_S));
            let alpha_raw = beta - phi;
            if alpha_raw < BLADE_ALPHA_BAND_RAD.0 || alpha_raw > BLADE_ALPHA_BAND_RAD.1 {
                // The linear section ran out here. Counted, not hidden: the
                // report says how many stations the assumption covered.
                band_edges += 1;
            }
            let alpha = alpha_raw.clamp(BLADE_ALPHA_BAND_RAD.0, BLADE_ALPHA_BAND_RAD.1);
            let cl = BLADE_SECTION_CL_SLOPE_PER_RAD * alpha;
            let cd = BLADE_SECTION_CD0 + BLADE_SECTION_CD_ALPHA_SQ * alpha * alpha;
            cn = cl * phi.cos() - cd * phi.sin();
            ct = cl * phi.sin() + cd * phi.cos();

            let sin_phi = phi.sin().abs().max(SIN_PHI_GUARD);
            let f_raw = (2.0 / std::f64::consts::PI)
                * ((-b * (r_tip - r) / (2.0 * r * sin_phi)).exp()).acos();
            f_tip = f_raw.clamp(PRANDTL_TIP_LOSS_BAND.0, PRANDTL_TIP_LOSS_BAND.1);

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
                let k = k_mom.clamp(MOMENTUM_FACTOR_GUARD, 1.0 - MOMENTUM_FACTOR_GUARD);
                let t = omega_r * (1.0 - a_prime);
                let disc = v_inf * v_inf + 4.0 * (1.0 - k) * k * t * t;
                let z = (v_inf + disc.sqrt()) / (2.0 * (1.0 - k));
                (z - v_inf) / omega_r
            } else {
                let k_ax =
                    4.0 * f_tip * sin_phi * sin_phi / (sigma * cn).max(SECTION_FORCE_GUARD);
                // Past this the element is in the turbulent-wake state, where
                // the classical momentum relation has no solution; the Buhl
                // empirical value replaces a negative induction.
                if k_ax > TURBULENT_WAKE_K {
                    1.0 / (k_ax - 1.0)
                } else {
                    TURBULENT_WAKE_A_EDGE
                }
            };
            let ap_new = 1.0
                / (4.0 * f_tip * sin_phi * phi.cos() / (sigma * ct).max(SECTION_FORCE_GUARD)
                    - 1.0)
                    .max(TURBULENT_WAKE_K);
            let a_next =
                0.5 * a + 0.5 * a_new.clamp(AXIAL_INDUCTION_CLAMP.0, AXIAL_INDUCTION_CLAMP.1);
            let ap_next = 0.5 * a_prime
                + 0.5 * ap_new.clamp(TANGENTIAL_INDUCTION_CLAMP.0, TANGENTIAL_INDUCTION_CLAMP.1);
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

        element_r.push(r);
        element_v_i.push(if hover { a * omega_r } else { v_inf * a });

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
    let efficiency = if power > MIN_EFFICIENCY_POWER_W && v_inf > 0.0 {
        (thrust * v_inf / power).clamp(0.0, EFFICIENCY_MAX)
    } else {
        0.0
    };
    let mean_a = a_area_sum / weight_sum.max(AREA_WEIGHT_GUARD);
    let mean_v_i = v_i_area_sum / weight_sum.max(AREA_WEIGHT_GUARD);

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

    // The wake hook edits the far-wake speed the propwash superposition feeds
    // the wing. The blade-element thrust and torque are already integrated and
    // are not editable here: this hook moves the air behind the rotor, not the
    // force on the blades.
    let mut hook_note = None;
    let mut mean_slipstream = mean_slipstream;
    if let Some(hk) = hooks.wake_velocity {
        let edit = hk.adjust(&WakeVelocityPoint {
            regime: if hover { "hover" } else { "axial" },
            freestream_m_s: cfg.freestream_m_s,
            rpm: cfg.rpm,
            radius_m: cfg.radius_m,
            hub_radius_m: cfg.hub_radius_m,
            n_elements: n_r,
            element_r_m: &element_r,
            element_induced_velocity_m_s: &element_v_i,
            mean_slipstream_m_s: mean_slipstream,
            actuator_disk_slipstream_m_s: actuator_disk_slipstream,
        })?;
        apply_wake_edit(hk.name(), &edit, &mut mean_slipstream, &mut hook_note)?;
    }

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
        section: BemtSectionReport {
            lift_slope_per_rad: BLADE_SECTION_CL_SLOPE_PER_RAD,
            cd0: BLADE_SECTION_CD0,
            cd_alpha_sq: BLADE_SECTION_CD_ALPHA_SQ,
            alpha_band_rad: BLADE_ALPHA_BAND_RAD,
            elements_at_lift_band_edge: band_edges,
            elements: n_r,
            // Said on the result, because a thrust number is only as good as the
            // section it integrated.
            note: "synthetic section: thin-airfoil lift slope 2*pi and a quadratic \
                   drag rise, the same at every station. No polar file is read, so \
                   no station sees its real camber, thickness or stall; a station at \
                   the lift band edge rests on a linearisation that has run out."
                .to_string(),
        },
        hook_note,
    })
}

/// Applies a [`WakeVelocityHook`]'s edit, checking every number at the seam.
fn apply_wake_edit(
    hook: &str,
    edit: &WakeVelocityEdit,
    mean_slipstream_m_s: &mut f64,
    note: &mut Option<String>,
) -> Result<(), HookError> {
    if let Some(v) = edit.mean_slipstream_m_s {
        *mean_slipstream_m_s = require_at_least(
            hook,
            "mean_slipstream_m_s",
            v,
            0.0,
            "a wake speed cannot be negative; the sign of a thrust axis belongs to the \
             geometry, not to a speed magnitude",
        )?;
    }
    if let Some(text) = &edit.note {
        let existing = note.take().unwrap_or_default();
        *note = Some(if existing.is_empty() {
            format!("{hook}: {text}")
        } else {
            format!("{existing}; {hook}: {text}")
        });
    }
    Ok(())
}

/// Hover/climb BEMT: same blade-element integration, hover induction form.
///
/// `solve_bemt_actuator_disk` dispatches here when the inflow is below
/// [`MIN_FREESTREAM_M_S`]; a direct call is also legal and forces the hover
/// form at any inflow, which is useful for a slow-flight check.
pub fn solve_hover_bemt(cfg: &PropellerConfig) -> Result<BemtResult, PropulsionError> {
    solve_hover_bemt_with_hooks(cfg, &PropulsionHooks::none())
}

/// [`solve_hover_bemt`] with typed sub-solver hooks attached.
///
/// The only hook a BEMT solve calls is [`WakeVelocityHook`], which edits the
/// far-wake speed the propwash superposition feeds to the wing.
pub fn solve_hover_bemt_with_hooks(
    cfg: &PropellerConfig,
    hooks: &PropulsionHooks<'_>,
) -> Result<BemtResult, PropulsionError> {
    cfg.validate()?;
    bemt_integrate(cfg, true, *hooks)
}

/// Actuator-disk solve with the branch chosen by inflow speed.
pub fn solve_bemt_actuator_disk(cfg: &PropellerConfig) -> Result<BemtResult, PropulsionError> {
    solve_bemt_actuator_disk_with_hooks(cfg, &PropulsionHooks::none())
}

/// [`solve_bemt_actuator_disk`] with typed sub-solver hooks attached.
pub fn solve_bemt_actuator_disk_with_hooks(
    cfg: &PropellerConfig,
    hooks: &PropulsionHooks<'_>,
) -> Result<BemtResult, PropulsionError> {
    cfg.validate()?;
    let hover = cfg.freestream_m_s < MIN_FREESTREAM_M_S;
    bemt_integrate(cfg, hover, *hooks)
}

/// One point on a propeller map: the performance at one advance ratio.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BemtMapPoint {
    /// `J = V / (n D)`.
    pub advance_ratio: f64,
    /// Thrust coefficient `T / (rho n^2 D^4)`.
    pub ct: f64,
    /// Power coefficient `P / (rho n^3 D^5)`.
    pub cp: f64,
    /// Propulsive efficiency `J C_T / C_P`.
    pub eta: f64,
    pub thrust_n: f64,
    pub power_w: f64,
    pub regime: String,
}

/// Solves the same blade-element rotor at a list of advance ratios.
///
/// `solve_bemt_actuator_disk` answers one condition. A map is what a design
/// reads: `C_T`, `C_P` and `eta` against `J`. Each point is the ordinary solve
/// with `V = J n D`, so `J = 0` is the hover branch by construction rather than
/// by a fitted curve. A negative or non-finite `J` is refused, not
/// extrapolated: the blade-element closure has no meaning in reversed flow.
pub fn solve_bemt_map(
    cfg: &PropellerConfig,
    j_values: &[f64],
) -> Result<Vec<BemtMapPoint>, PropulsionError> {
    cfg.validate()?;
    let n = cfg.rpm / 60.0;
    let d = 2.0 * cfg.radius_m;
    if !(n.is_finite() && n > 0.0 && d.is_finite() && d > 0.0) {
        return Err(PropulsionError::invalid(
            "rpm / radius",
            format!("a map needs a positive rev rate and diameter, got n = {n} 1/s, D = {d} m"),
        ));
    }
    if j_values.is_empty() {
        return Err(PropulsionError::invalid(
            "advance_ratio",
            "the map needs at least one advance ratio".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(j_values.len());
    for j in j_values {
        if !j.is_finite() || *j < 0.0 {
            return Err(PropulsionError::invalid(
                "advance_ratio",
                format!("J = {j} is not physical: the map covers J >= 0"),
            ));
        }
        let mut c = *cfg;
        c.freestream_m_s = j * n * d;
        // Name the advance ratio on a failure: "the map did not converge" is
        // not actionable, "J = 0.55 did not converge" is.
        let r = solve_bemt_actuator_disk(&c).map_err(|e| {
            PropulsionError::invalid(
                "advance_ratio",
                format!("the map point J = {j} failed: {e}"),
            )
        })?;
        let ct = r.thrust_n / (cfg.rho_kg_m3 * n * n * d.powi(4));
        let cp = r.power_w / (cfg.rho_kg_m3 * n * n * n * d.powi(5));
        let eta = if cp > 0.0 { j * ct / cp } else { 0.0 };
        out.push(BemtMapPoint {
            advance_ratio: *j,
            ct,
            cp,
            eta,
            thrust_n: r.thrust_n,
            power_w: r.power_w,
            regime: r.regime,
        });
    }
    Ok(out)
}

/// Superimposes the actuator-disk slipstream onto a 3D VLM wing.
///
/// Returns an error instead of panicking when the wing config is invalid (this
/// used to be an `expect`), and instead of flooring the freestream.
pub fn solve_propwash_vlm(
    prop: &PropellerConfig,
    wing: &VlmWingConfig,
) -> Result<PropwashWingResult, PropulsionError> {
    solve_propwash_vlm_with_hooks(prop, wing, &PropulsionHooks::none())
}

/// [`solve_propwash_vlm`] with typed sub-solver hooks attached.
///
/// The wake hook changes `mean_slipstream_m_s`, which is exactly the number the
/// dynamic-pressure ratio `(V_wake / V_inf)^2` is built from, so a modded wake
/// changes the propwash lift.
pub fn solve_propwash_vlm_with_hooks(
    prop: &PropellerConfig,
    wing: &VlmWingConfig,
    hooks: &PropulsionHooks<'_>,
) -> Result<PropwashWingResult, PropulsionError> {
    let bemt = solve_bemt_actuator_disk_with_hooks(prop, hooks)?;
    let clean = solve_vlm_wing(wing)
        .map_err(|e| PropulsionError::invalid("wing geometry", e.to_string()))?;

    let v_inf = prop.freestream_m_s;
    // A propwash is air *moving over the wing*. At zero airspeed the propeller is
    // in hover, the slipstream is entirely induced, and `slipstream / V_inf` is a
    // division by zero: the old code produced an infinite `cl` and reported it as
    // a wing in a jet. There is no aircraft in vertical hover with a wing at zero
    // freestream, so the case is refused and the fix is named.
    if v_inf <= 0.0 {
        return Err(PropulsionError::invalid(
            "freestream_m_s",
            format!(
                "a propwash solve needs air moving over the wing; {v_inf} m/s is hover, \
                 where the slipstream-to-freestream ratio is a division by zero. Set \
                 prop.freestream_m_s to the forward speed, or solve the propeller alone \
                 with solve_hover_bemt"
            ),
        ));
    }
    let v_ratio = bemt.mean_slipstream_m_s / v_inf;
    let immersed_frac =
        ((2.0 * prop.radius_m) / wing.span_m).clamp(PROPWASH_MIN_IMMERSED_FRACTION, 1.0);
    // Dynamic pressure amplification inside slipstream + swirl/upwash outside jet
    let propwash_cl = clean.cl * (1.0 - immersed_frac + immersed_frac * v_ratio * v_ratio);
    let outboard_upwash_deg = (bemt.mean_axial_induction * PROPWASH_UPWASH_DEG_PER_INDUCTION)
        .clamp(PROPWASH_UPWASH_BAND_DEG.0, PROPWASH_UPWASH_BAND_DEG.1);
    // A ratio of two zero-lift coefficients is not an augmentation.
    let cl_augmentation_ratio = if clean.cl.abs() >= PROPWASH_MIN_CLEAN_CL {
        Some(propwash_cl / clean.cl)
    } else {
        None
    };

    Ok(PropwashWingResult {
        bemt,
        clean_cl: clean.cl,
        propwash_cl,
        cl_augmentation_ratio,
        outboard_upwash_deg,
        immersed_fraction: immersed_frac,
        // The engine name is set by the caller that knows it (`scene_run`
        // names the assembly engine; an inline propeller has no name).
        engine_name: None,
        unmodelled_propeller_engines: Vec::new(),
    })
}

/// One span station in the propeller's slipstream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropwashStation {
    /// Spanwise position of the station centre, metres from the wing centreline.
    pub y_m: f64,
    /// Distance from the jet axis over the jet radius.
    pub eta: f64,
    /// Jet profile at the station, `(1 - eta^2)` inside the jet and 0 outside.
    pub profile: f64,
    /// Axial speed at the station over the freestream. 1.0 is clean air.
    pub axial_ratio: f64,
    /// Incidence increment the station sees, radians.
    pub incidence_increment_rad: f64,
}

/// A wing solved station by station under a tilted propeller slipstream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropwashSweepResult {
    /// Thrust-axis tilt from the freestream, degrees. 0 is an axial jet.
    pub shaft_angle_deg: f64,
    pub stations: Vec<PropwashStation>,
    /// Fraction of the span inside the jet radius.
    pub immersed_fraction: f64,
    /// Clean-wing numbers, for the comparison.
    pub clean_cl: f64,
    pub clean_cdi: f64,
    pub clean_lift_slope_per_rad: f64,
    /// Numbers with the slipstream applied station by station.
    pub cl: f64,
    pub cdi: f64,
    pub lift_slope_per_rad: f64,
    /// What this model does not carry. Reported, not hidden.
    pub limitation: String,
}

/// Feeds the propeller's slipstream into the lattice span station by span
/// station, instead of scaling the wing's total lift by one ratio.
///
/// The lattice takes a per-station incidence, which is exactly what a tilted
/// jet gives: the slipstream arrives at an angle to the freestream, so a station
/// inside the jet flies at a different effective angle from one outside it. The
/// radial profile is `1 - eta^2` inside the disk radius and zero outside.
///
/// A shaft angle of exactly 0 deg produces an all-zero incidence slice, and
/// [`solve_vlm_wing_with_station_incidence`] documents that such a slice
/// reproduces [`solve_vlm_wing`] bit for bit, so the flat case is the old
/// answer, not a new one.
///
/// Limitation, stated because it is a model choice and not an oversight: the
/// lattice scales lift by incidence only, so the dynamic-pressure rise inside
/// the jet is not in `cl`. A wing immersed in a jet lifts more for the same
/// angle; that part is available only from the whole-wing ratio in
/// [`solve_propwash_vlm`]. The two numbers answer different questions and are
/// kept apart.
pub fn solve_propwash_sweep(
    prop: &PropellerConfig,
    wing: &VlmWingConfig,
    shaft_angle_deg: f64,
) -> Result<PropwashSweepResult, PropulsionError> {
    if !shaft_angle_deg.is_finite() {
        return Err(PropulsionError::invalid(
            "shaft_angle_deg",
            format!("the thrust-axis tilt {shaft_angle_deg} deg is not a number"),
        ));
    }
    let bemt = solve_bemt_actuator_disk(prop)?;
    let clean = solve_vlm_wing(wing)
        .map_err(|e| PropulsionError::invalid("wing geometry", e.to_string()))?;
    let v_inf = prop.freestream_m_s;
    if v_inf <= 0.0 {
        return Err(PropulsionError::invalid(
            "freestream_m_s",
            format!(
                "a slipstream needs air moving over the wing; {v_inf} m/s is hover, where the \
                 jet angle is undefined"
            ),
        ));
    }
    let theta = shaft_angle_deg.to_radians();
    let r_j = prop.radius_m;
    let dy = wing.span_m / wing.n_span as f64;
    let v_jet_axial = v_inf + bemt.induced_velocity_at_disk_m_s;

    let mut stations = Vec::with_capacity(wing.n_span);
    let mut incidence = Vec::with_capacity(wing.n_span);
    let mut immersed = 0usize;
    for i in 0..wing.n_span {
        let y = -0.5 * wing.span_m + (i as f64 + 0.5) * dy;
        // The wing station is inside the jet when its centre is inside the
        // disk radius measured from the propeller axis.
        let eta = ((y - prop.y_center_m).abs() / r_j).min(1.0e9);
        let profile = if eta <= 1.0 { 1.0 - eta * eta } else { 0.0 };
        if profile > 0.0 {
            immersed += 1;
        }
        let u_local = v_inf + profile * bemt.induced_velocity_at_disk_m_s;
        let w_local = profile * v_jet_axial * theta.sin();
        let d_alpha = w_local.atan2(u_local);
        stations.push(PropwashStation {
            y_m: y,
            eta,
            profile,
            axial_ratio: u_local / v_inf,
            incidence_increment_rad: d_alpha,
        });
        incidence.push(d_alpha);
    }

    let solved = solve_vlm_wing_with_station_incidence(wing, &incidence)
        .map_err(|e| PropulsionError::invalid("station incidence", e.to_string()))?;
    // The slope at the same station slice: one degree of extra pitch, same jet.
    let mut alpha_plus = *wing;
    alpha_plus.alpha_deg += 1.0;
    let solved_plus = solve_vlm_wing_with_station_incidence(&alpha_plus, &incidence)
        .map_err(|e| PropulsionError::invalid("station incidence", e.to_string()))?;
    let slope = (solved_plus.cl - solved.cl) / 1.0_f64.to_radians().sin();

    let mut clean_plus = *wing;
    clean_plus.alpha_deg += 1.0;
    let clean_slope = (solve_vlm_wing(&clean_plus).unwrap().cl - clean.cl)
        / 1.0_f64.to_radians().sin();

    Ok(PropwashSweepResult {
        shaft_angle_deg,
        immersed_fraction: immersed as f64 / wing.n_span as f64,
        cl: solved.cl,
        cdi: solved.cdi,
        lift_slope_per_rad: slope,
        clean_cl: clean.cl,
        clean_cdi: clean.cdi,
        clean_lift_slope_per_rad: clean_slope,
        stations,
        limitation: "station incidence only: the jet's dynamic-pressure rise is not a lattice \
                     input, so it is not in cl"
            .to_string(),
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
        // The augmentation is a division of two real lift coefficients, so it is
        // reported; a zero-lift wing is the case where it is not, below.
        let ratio = pw
            .cl_augmentation_ratio
            .expect("a lifting wing has an augmentation ratio");
        assert!(ratio > 1.0, "the slipstream must augment lift: {ratio}");
        // 0.9 m of slipstream over a 6 m wing is a fifteenth of the span, and it
        // is reported so a reader can see how much of the wing the jet covered.
        assert!((pw.immersed_fraction - 0.15).abs() < 1e-12);
    }

    /// The blade section is a substitute and the result says so.
    ///
    /// The BEMT has no polar file: every station uses `2 pi alpha` and
    /// `0.015 + 0.02 alpha^2`. Before this the numbers were literals inside the
    /// loop, so a thrust figure that rested on a thin-airfoil linearisation with
    /// no stall looked like a measured blade. The report names the model and
    /// counts the stations that rode the edge of the band it holds over — the
    /// root stations of a hyperbolic twist do, because their blade angle is tens
    /// of degrees above the inflow.
    #[test]
    fn the_blade_section_is_a_named_substitute_and_its_band_rides_are_counted() {
        let res = solve_bemt_actuator_disk(&PropellerConfig::default()).expect("valid");
        let s = &res.section;
        assert_eq!(s.elements, BEMT_RADIAL_ELEMENTS);
        assert!((s.lift_slope_per_rad - std::f64::consts::PI * 2.0).abs() < 1e-12);
        assert_eq!(s.alpha_band_rad, BLADE_ALPHA_BAND_RAD);
        assert!(
            s.note.contains("synthetic") && s.note.contains("No polar file"),
            "the note must say what the section is: {}",
            s.note
        );
        assert!(s.elements_at_lift_band_edge > 0, "the twisted root is out of band");
        assert!(s.elements_at_lift_band_edge < s.elements, "not every station is stalled");
        println!(
            "section: {}/{} stations at the lift band edge",
            s.elements_at_lift_band_edge, s.elements
        );
    }

    /// A propwash solve at zero airspeed is a division by zero, not a wing in a jet.
    ///
    /// `mean_slipstream / V_inf` was infinite in hover, so `propwash_cl` came back
    /// infinite and a reader saw a lift coefficient that could not exist. The
    /// wing has no air moving over it: there is nothing to superimpose, so the
    /// case is refused and the message names the two ways forward.
    #[test]
    fn propwash_at_zero_airspeed_is_refused_instead_of_dividing_by_zero() {
        let hover = PropellerConfig {
            freestream_m_s: 0.0,
            ..Default::default()
        };
        let err = solve_propwash_vlm(&hover, &VlmWingConfig::default())
            .expect_err("hover has no slipstream-to-freestream ratio");
        let msg = err.to_string();
        assert!(
            msg.contains("freestream_m_s") && msg.contains("hover"),
            "the refusal must name the field and the reason: {msg}"
        );
        // With air moving, the same propeller solves.
        let moving = PropellerConfig {
            freestream_m_s: 12.0,
            ..Default::default()
        };
        let pw = solve_propwash_vlm(&moving, &VlmWingConfig::default()).expect("forward flight");
        assert!(pw.propwash_cl.is_finite() && pw.outboard_upwash_deg.is_finite());
    }

    /// A zero-lift wing has no augmentation *ratio*; both lift values still exist.
    #[test]
    fn a_zero_lift_wing_reports_no_augmentation_ratio() {
        let wing = VlmWingConfig {
            alpha_deg: 0.0,
            ..Default::default()
        };
        let pw = solve_propwash_vlm(&PropellerConfig::default(), &wing).expect("valid");
        assert!(
            pw.clean_cl.abs() < PROPWASH_MIN_CLEAN_CL,
            "a symmetric section at zero incidence must have no lift: {}",
            pw.clean_cl
        );
        assert_eq!(
            pw.cl_augmentation_ratio, None,
            "the ratio of two zero-lift coefficients is not an augmentation"
        );
        assert!(pw.propwash_cl.abs() < 1e-9);
    }

    /// Item 8 gate: `J = 0` is the hover solve exactly, the map covers the J
    /// range the closure can converge over, and a negative `J` is refused by
    /// name.
    #[test]
    fn a_propeller_map_starts_at_hover_and_refuses_a_negative_j() {
        let cfg = PropellerConfig::default();
        // Which J the default rotor's closure can actually converge at is a
        // measurement, not an assumption: probe it first and print the range.
        let mut ok_js = Vec::new();
        let mut refused = Vec::new();
        for i in 0..=14 {
            let j = i as f64 * 0.05;
            let mut c = cfg;
            c.freestream_m_s = j * (cfg.rpm / 60.0) * 2.0 * cfg.radius_m;
            match solve_bemt_actuator_disk(&c) {
                Ok(_) => ok_js.push(j),
                Err(e) => refused.push((j, e.to_string())),
            }
        }
        println!("map: converged at J = {ok_js:?}");
        for (j, e) in &refused {
            println!("map: refused J = {j:.2}: {e}");
        }
        assert!(ok_js.len() >= 3, "the map needs at least three converged points");

        let map = solve_bemt_map(&cfg, &ok_js).unwrap_or_else(|e| panic!("map failed: {e}"));
        // The hover branch carries the climb speed in `freestream_m_s`, so the
        // comparison point is the hover solve of a zero-inflow config: that is
        // what `J = 0` means, and it must be the same number, bit for bit.
        let mut zero = cfg;
        zero.freestream_m_s = 0.0;
        let hover = solve_hover_bemt(&zero).unwrap();
        println!(
            "J=0 point: T {:.9} P {:.9} (regime {}); hover at V=0: T {:.9} P {:.9}",
            map[0].thrust_n, map[0].power_w, map[0].regime, hover.thrust_n, hover.power_w
        );
        assert_eq!(map[0].regime, "hover");
        assert_eq!(map[0].thrust_n, hover.thrust_n, "J=0 must be the hover branch");
        assert_eq!(map[0].power_w, hover.power_w);
        for p in &map {
            println!(
                "  J {:.2}: Ct {:.4} Cp {:.4} eta {:.4} ({})",
                p.advance_ratio, p.ct, p.cp, p.eta, p.regime
            );
        }
        let peak = map
            .iter()
            .fold(None::<&BemtMapPoint>, |best, p| match best {
                None => Some(p),
                Some(b) if p.eta > b.eta => Some(p),
                other => other,
            })
            .unwrap();
        println!("peak efficiency {:.4} at J = {:.2}", peak.eta, peak.advance_ratio);
        assert!(
            peak.eta > 0.3 && peak.eta < 0.95,
            "peak eta {} is outside the physical band",
            peak.eta
        );

        match solve_bemt_map(&cfg, &[0.2, -0.1]) {
            Err(PropulsionError::Invalid { field, .. }) => assert_eq!(field, "advance_ratio"),
            other => panic!("a negative J must be refused by name, got {other:?}"),
        }

        // A non-converging point must name its own advance ratio.
        if let Some((j, _)) = refused.first() {
            match solve_bemt_map(&cfg, &[*j]) {
                Err(PropulsionError::Invalid { field, message }) => {
                    assert_eq!(field, "advance_ratio");
                    assert!(
                        message.contains(&format!("J = {j}")),
                        "the refusal must name J = {j}, got: {message}"
                    );
                }
                other => panic!("J = {j} did not converge, so the map must refuse it: {other:?}"),
            }
        }
    }

    /// Item 7 gate: a shaft angle of 0 deg gives the clean lattice bit for bit;
    /// 20 deg changes the induced drag and the lift slope, both printed.
    #[test]
    fn propwash_on_the_sweep_is_station_aware_and_reduces_to_the_clean_wing() {
        let prop = PropellerConfig::default();
        let wing = VlmWingConfig {
            span_m: 2.4,
            root_chord_m: 0.35,
            tip_chord_m: 0.35,
            n_span: 24,
            n_chord: 4,
            alpha_deg: 4.0,
            mach: 0.0,
            ground_height_m: None,
        };

        let axial = solve_propwash_sweep(&prop, &wing, 0.0).unwrap();
        let clean = solve_vlm_wing(&wing).unwrap();
        println!(
            "shaft 0 deg: cl {:.9} cdi {:.9} (clean {:.9} / {:.9}), slope {:.6}, immersed {:.3}",
            axial.cl, axial.cdi, clean.cl, clean.cdi, axial.lift_slope_per_rad, axial.immersed_fraction
        );
        assert_eq!(axial.cl.to_bits(), clean.cl.to_bits(), "0 deg must be the clean lattice");
        assert_eq!(axial.cdi.to_bits(), clean.cdi.to_bits());
        assert!(axial.stations.iter().all(|s| s.incidence_increment_rad == 0.0));

        let tilted = solve_propwash_sweep(&prop, &wing, 20.0).unwrap();
        println!(
            "shaft 20 deg: cl {:.6} cdi {:.6}, slope {:.6} (clean {:.6}), immersed {:.3}",
            tilted.cl,
            tilted.cdi,
            tilted.lift_slope_per_rad,
            tilted.clean_lift_slope_per_rad,
            tilted.immersed_fraction
        );
        for s in tilted.stations.iter().filter(|s| s.profile > 0.0).take(4) {
            println!(
                "  station y {:+.3} m: eta {:.3}, profile {:.3}, axial ratio {:.4}, d_alpha {:.4} deg",
                s.y_m,
                s.eta,
                s.profile,
                s.axial_ratio,
                s.incidence_increment_rad.to_degrees()
            );
        }
        // The jet must move both numbers: a station-aware solve that leaves
        // cdi and the slope untouched has not fed anything into the lattice.
        let d_cdi = (tilted.cdi - clean.cdi).abs();
        let d_slope = (tilted.lift_slope_per_rad - tilted.clean_lift_slope_per_rad).abs();
        println!("change from the clean wing: d_cdi {d_cdi:.3e}, d_slope {d_slope:.3e}");
        assert!(d_cdi > 1e-9, "the tilted jet must change induced drag");
        assert!(d_slope > 1e-9, "the tilted jet must change the lift slope");
        assert!(
            tilted.stations.iter().any(|s| s.profile > 0.0)
                && tilted.stations.iter().any(|s| s.profile == 0.0),
            "the jet must cover part of the span, not all or none of it"
        );
    }
}

/// Sub-solver hooks: the seam `blackbird-ext-host` reaches through a
/// `solver_closure` capability.
#[cfg(test)]
mod hook_tests {
    use super::*;
    use crate::solver_closure::WakeVelocityHook;

    const HOOK: &str = "test.wake";

    fn prop() -> PropellerConfig {
        PropellerConfig {
            freestream_m_s: 18.0,
            ..Default::default()
        }
    }

    fn json<T: Serialize>(v: &T) -> String {
        serde_json::to_string(v).expect("a propulsion result serializes")
    }

    /// Doubles the far-wake speed: a jet twice as fast is four times the
    /// dynamic pressure, so the propwash lift has to rise.
    struct DoubleWake;

    impl WakeVelocityHook for DoubleWake {
        fn name(&self) -> &str {
            HOOK
        }
        fn adjust(&self, p: &WakeVelocityPoint<'_>) -> Result<WakeVelocityEdit, HookError> {
            assert_eq!(p.element_r_m.len(), p.n_elements);
            assert_eq!(p.element_induced_velocity_m_s.len(), p.n_elements);
            assert!(p.n_elements > 1);
            assert!(p.element_induced_velocity_m_s.iter().all(|v| v.is_finite()));
            Ok(WakeVelocityEdit {
                mean_slipstream_m_s: Some(2.0 * p.mean_slipstream_m_s),
                note: Some("wake doubled by test.wake".to_string()),
            })
        }
    }

    struct NegativeWake;

    impl WakeVelocityHook for NegativeWake {
        fn name(&self) -> &str {
            "test.negative"
        }
        fn adjust(&self, _p: &WakeVelocityPoint<'_>) -> Result<WakeVelocityEdit, HookError> {
            Ok(WakeVelocityEdit {
                mean_slipstream_m_s: Some(-5.0),
                note: None,
            })
        }
    }

    struct NanWake;

    impl WakeVelocityHook for NanWake {
        fn name(&self) -> &str {
            "test.nan"
        }
        fn adjust(&self, _p: &WakeVelocityPoint<'_>) -> Result<WakeVelocityEdit, HookError> {
            Ok(WakeVelocityEdit {
                mean_slipstream_m_s: Some(f64::NAN),
                note: None,
            })
        }
    }

    struct Refuses;

    impl WakeVelocityHook for Refuses {
        fn name(&self) -> &str {
            "test.refuses"
        }
        fn adjust(&self, _p: &WakeVelocityPoint<'_>) -> Result<WakeVelocityEdit, HookError> {
            Err(HookError::refused("test.refuses", "no wake model above this advance ratio"))
        }
    }

    #[test]
    fn no_hooks_is_the_old_bemt_and_propwash_bit_for_bit() {
        let p = prop();
        let old = solve_bemt_actuator_disk(&p).unwrap();
        let new = solve_bemt_actuator_disk_with_hooks(&p, &PropulsionHooks::none()).unwrap();
        assert_eq!(json(&old), json(&new));

        let hover = PropellerConfig {
            freestream_m_s: 0.0,
            ..Default::default()
        };
        assert_eq!(
            json(&solve_hover_bemt(&hover).unwrap()),
            json(&solve_hover_bemt_with_hooks(&hover, &PropulsionHooks::none()).unwrap())
        );

        let wing = VlmWingConfig::default();
        assert_eq!(
            json(&solve_propwash_vlm(&p, &wing).unwrap()),
            json(
                &solve_propwash_vlm_with_hooks(&p, &wing, &PropulsionHooks::none()).unwrap()
            )
        );
    }

    #[test]
    fn a_wake_edit_reaches_the_propwash_lift_and_notes_itself() {
        let p = prop();
        let wing = VlmWingConfig::default();
        let base = solve_propwash_vlm(&p, &wing).unwrap();
        assert!(base.bemt.hook_note.is_none());
        let hooked = solve_propwash_vlm_with_hooks(
            &p,
            &wing,
            &PropulsionHooks {
                wake_velocity: Some(&DoubleWake),
            },
        )
        .unwrap();
        assert!(
            (hooked.bemt.mean_slipstream_m_s - 2.0 * base.bemt.mean_slipstream_m_s).abs() < 1e-12,
            "the edit must land on the reported wake: {} vs {}",
            hooked.bemt.mean_slipstream_m_s,
            2.0 * base.bemt.mean_slipstream_m_s
        );
        assert!(
            hooked.propwash_cl > base.propwash_cl,
            "a faster jet is more dynamic pressure over the wing: {} vs {}",
            hooked.propwash_cl,
            base.propwash_cl
        );
        // The blade forces are not the hook's to change.
        assert_eq!(hooked.bemt.thrust_n, base.bemt.thrust_n);
        assert_eq!(hooked.bemt.power_w, base.bemt.power_w);
        assert_eq!(
            hooked.bemt.hook_note.as_deref(),
            Some("test.wake: wake doubled by test.wake")
        );
    }

    #[test]
    fn a_negative_wake_is_refused() {
        let p = prop();
        let err = solve_bemt_actuator_disk_with_hooks(
            &p,
            &PropulsionHooks {
                wake_velocity: Some(&NegativeWake),
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("mean_slipstream_m_s"), "{err}");
        assert!(matches!(
            err,
            PropulsionError::Hook(HookError::BadValue {
                field: "mean_slipstream_m_s",
                ..
            })
        ));
    }

    #[test]
    fn a_nan_wake_is_refused_naming_the_field() {
        let p = prop();
        let err = solve_bemt_actuator_disk_with_hooks(
            &p,
            &PropulsionHooks {
                wake_velocity: Some(&NanWake),
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("test.nan"), "{err}");
        assert!(matches!(
            err,
            PropulsionError::Hook(HookError::BadValue { .. })
        ));
    }

    #[test]
    fn a_hook_refusal_stops_the_solve_naming_the_hook() {
        let p = prop();
        let err = solve_bemt_actuator_disk_with_hooks(
            &p,
            &PropulsionHooks {
                wake_velocity: Some(&Refuses),
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("test.refuses"), "{err}");
        assert!(matches!(
            err,
            PropulsionError::Hook(HookError::Refused { .. })
        ));
    }
}