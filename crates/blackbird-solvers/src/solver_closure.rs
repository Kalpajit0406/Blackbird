//! Typed hooks into the middle of a solver.
//!
//! # Why these exist
//!
//! A whole-solver extension replaces an answer. A *sub-solver* hook edits one
//! decision inside a solver: where a boundary layer transitions, what the
//! post-stall lift is, what incidence a span station sees, what eddy viscosity a
//! turbulence closure returns, what shear a wall law applies, what the wake
//! velocity is. Reimplementing `panel_2d` to try a transition correlation is a
//! fork; these traits are one method each.
//!
//! The traits live here, in one module, rather than beside the solver that calls
//! them, so the seam can be read in one place. `panel_2d`, `vlm`, `propulsion`
//! and `unstructured_rans` each take the ones they call. `blackbird-circuit` is
//! a standalone crate and carries its own [`DeviceStampHook`] equivalent
//! (`blackbird_circuit::DeviceStampHook`), which is why it is not listed here.
//!
//! # The rules every hook obeys
//!
//! * **`Result`, never a silent floor.** A hook that cannot answer returns
//!   [`HookError`] and the solve stops, naming the hook. There is no
//!   `unwrap_or(builtin)` anywhere: "the hook failed" and "the hook said use the
//!   built-in" are different answers and stay different.
//! * **Non-finite is refused at the seam.** Every number a hook returns passes
//!   [`require_finite`] (and every slice [`require_span`]) before the solver
//!   touches it, so a `NaN` cannot reach a coefficient, a matrix, or a
//!   serialized `null` that reads like a measured zero.
//! * **No hooks is byte-identical.** Every hook is an `Option<&dyn …>` on an
//!   additive entry point, and the old signature calls the new one with no
//!   hooks. The numbers are the same to the last bit, pinned by a test per
//!   solver.
//! * **A hook sees what the solver decided.** Each point struct carries the
//!   built-in value beside its inputs, so a wrap can adjust it and an override
//!   can replace it without re-deriving physics it did not write.
//!
//! # Which one is called where
//!
//! | Hook | Called from | Once or per step |
//! |---|---|---|
//! | [`IblTransitionHook`] | `panel_2d::march_one_side` | per laminar march station |
//! | [`PostStallHook`] | `panel_2d::solve_airfoil_2d` | once per solve, after Kirchhoff |
//! | [`StationIncidenceHook`] | `vlm::solve_vlm_wing_impl_with` | once per solve, per station |
//! | [`WakeVelocityHook`] | `propulsion::bemt_integrate` | once per BEMT solve |
//! | [`TurbulenceClosureHook`] | `unstructured_rans::TurbulenceState::refresh_nu_t` | per SIMPLE sweep |
//! | [`WallLawHook`] | `unstructured_rans::wall_traction` / momentum diagonal | per wall face per sweep |

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// A hook refused to answer, or answered with something the solver cannot use.
///
/// One type for all six hooks so a caller has one thing to match on and one
/// spelling to report. `hook` is the hook's own [`Hook::name`] value, so a
/// message never says "a hook failed" without saying which.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum HookError {
    #[error("hook `{hook}` refused the solve: {reason}")]
    Refused { hook: String, reason: String },
    #[error("hook `{hook}` returned {field} = {value}, which is not usable: {reason}")]
    BadValue {
        hook: String,
        field: &'static str,
        value: f64,
        reason: String,
    },
    #[error("hook `{hook}` returned {field} with {got} entries; {want} are required")]
    WrongLength {
        hook: String,
        field: &'static str,
        got: usize,
        want: usize,
    },
}

impl HookError {
    /// A refusal with a stated reason.
    pub fn refused(hook: &str, reason: impl Into<String>) -> Self {
        Self::Refused {
            hook: hook.to_string(),
            reason: reason.into(),
        }
    }

    /// A returned number the solver cannot use.
    pub fn bad_value(
        hook: &str,
        field: &'static str,
        value: f64,
        reason: impl Into<String>,
    ) -> Self {
        Self::BadValue {
            hook: hook.to_string(),
            field,
            value,
            reason: reason.into(),
        }
    }

    /// A returned slice of the wrong size.
    pub fn wrong_length(hook: &str, field: &'static str, got: usize, want: usize) -> Self {
        Self::WrongLength {
            hook: hook.to_string(),
            field,
            got,
            want,
        }
    }
}

/// Refuses a non-finite hook output.
///
/// The one check every numeric hook output goes through. `inf` is refused as
/// well as `NaN`: both serialize to `null` in the results JSON, and both make a
/// matrix singular in a way that reads as "the model found no answer" rather
/// than "the mod was broken".
pub fn require_finite(hook: &str, field: &'static str, value: f64) -> Result<f64, HookError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(HookError::bad_value(
            hook,
            field,
            value,
            "a hook must return a finite number; `inf`/`NaN` cannot be carried into a \
             coefficient, a matrix or the results JSON",
        ))
    }
}

/// [`require_finite`] plus a lower bound.
pub fn require_at_least(
    hook: &str,
    field: &'static str,
    value: f64,
    floor: f64,
    why: &'static str,
) -> Result<f64, HookError> {
    let v = require_finite(hook, field, value)?;
    if v < floor {
        return Err(HookError::bad_value(hook, field, v, why));
    }
    Ok(v)
}

/// Refuses a returned slice whose length or contents the solver cannot use.
pub fn require_span(
    hook: &str,
    field: &'static str,
    values: &[f64],
    want: usize,
) -> Result<(), HookError> {
    if values.len() != want {
        return Err(HookError::wrong_length(hook, field, values.len(), want));
    }
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(HookError::bad_value(
                hook,
                field,
                v,
                format!("entry {i} is not finite; every entry must be a finite number"),
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- panel_2d --

/// Which way a hook wants the laminar march to go at one station.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionDecision {
    /// Use the built-in criterion (free transition e^N, the configured trip, and
    /// the sustained-separation trip).
    Builtin,
    /// Stay laminar at this station even where the built-in criterion fires.
    Laminar,
    /// Become turbulent at this station even where the built-in criterion does
    /// not fire.
    Turbulent,
}

/// One station of the laminar march, as the boundary layer sees it.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct IblTransitionPoint<'a> {
    /// `"upper"` or `"lower"`.
    pub side: &'a str,
    /// Chordwise station, `x/c`.
    pub x_over_c: f64,
    /// Arc length from the stagnation point along this surface, metres.
    pub s_local_m: f64,
    /// Edge velocity at this station, m/s.
    pub ue_m_s: f64,
    /// Momentum thickness, metres.
    pub theta_m: f64,
    /// Shape factor `H = delta*/theta`.
    pub h: f64,
    /// Momentum-thickness Reynolds number.
    pub re_theta: f64,
    /// Amplification factor accumulated so far.
    pub n_amp: f64,
    /// Thwaites pressure-gradient parameter at this station.
    pub lambda: f64,
    /// The critical amplification factor the case asked for.
    pub n_crit: f64,
    /// Whether the case's forced-transition station has been reached.
    pub tripped_by_x: bool,
    /// Whether the sustained-separation trip fires here.
    pub sustained_separation: bool,
    /// What the built-in criterion answers at this station, so a wrap can
    /// adjust the decision instead of re-deriving it.
    pub builtin_would_transition: bool,
}

/// Edits the laminar-to-turbulent decision inside `panel_2d`.
pub trait IblTransitionHook {
    /// Named in every error and in the result's `hook_note`.
    fn name(&self) -> &str;

    fn decide(&self, point: &IblTransitionPoint<'_>) -> Result<TransitionDecision, HookError>;
}

/// The panel solve after everything the model decided, for a post-stall edit.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct PostStallPoint<'a> {
    pub alpha_deg: f64,
    pub reynolds: f64,
    pub mach: f64,
    /// Lift before the viscous-inviscid loop and the Kirchhoff correction.
    pub cl_inviscid: f64,
    /// Lift the built-in model answers, after Kirchhoff.
    pub cl: f64,
    /// Drag the built-in model answers, wave drag and separation penalty included.
    pub cd: f64,
    pub cm_quarter_chord: f64,
    /// Kirchhoff separation factor in `[0, 1]`; 1 is fully attached.
    pub kirchhoff_f: f64,
    /// Where the model put separation, `x/c`, when it separated.
    pub separation_x: Option<f64>,
    /// The integral boundary layer separated on at least one surface.
    pub ibl_separated: bool,
    /// The built-in attached-flow flag.
    pub attached_flow: bool,
    /// The stall angle the model used, degrees.
    pub stall_angle_deg: f64,
    /// Pressure coefficient on the section, as `[x/c, Cp]`.
    pub cp_surface: &'a [[f64; 2]],
}

/// What a [`PostStallHook`] wants changed. Every field is optional: `None` keeps
/// the built-in value.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PostStallEdit {
    pub cl: Option<f64>,
    pub cd: Option<f64>,
    pub cm_quarter_chord: Option<f64>,
    /// Overrides the attached-flow flag the receipt reports.
    pub attached_flow: Option<bool>,
    /// Appended to the result's `hook_note`, so a modded answer says so.
    pub note: Option<String>,
}

impl PostStallEdit {
    /// True when the edit changes nothing.
    pub fn is_empty(&self) -> bool {
        self.cl.is_none()
            && self.cd.is_none()
            && self.cm_quarter_chord.is_none()
            && self.attached_flow.is_none()
            && self.note.is_none()
    }
}

/// Edits the post-stall (Kirchhoff) answer of `panel_2d`.
///
/// This is the hook a stall model wants: the built-in Kirchhoff fit is one
/// correlation over an angle band, and a mod that carries a different one
/// replaces `cl`/`cd` here without touching the panel method or the boundary
/// layer.
pub trait PostStallHook {
    fn name(&self) -> &str;

    fn adjust(&self, point: &PostStallPoint<'_>) -> Result<PostStallEdit, HookError>;
}

/// The hooks a panel solve calls. `Panel2dHooks::none()` is the unmodded path.
#[derive(Clone, Copy, Default)]
pub struct Panel2dHooks<'a> {
    pub ibl_transition: Option<&'a dyn IblTransitionHook>,
    pub post_stall: Option<&'a dyn PostStallHook>,
}

impl<'a> Panel2dHooks<'a> {
    /// No hooks: the exact pre-hook solve.
    pub const fn none() -> Self {
        Self {
            ibl_transition: None,
            post_stall: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.ibl_transition.is_none() && self.post_stall.is_none()
    }
}

// --------------------------------------------------------------------- vlm --

/// Every span station of a lattice solve, before the induced velocities.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct StationIncidencePoint<'a> {
    pub alpha_deg: f64,
    pub mach: f64,
    pub span_m: f64,
    /// Number of span stations; every returned slice must carry this many entries.
    pub n_span: usize,
    /// Station centres, metres from the centreline, `n_span` entries.
    pub station_y_m: &'a [f64],
    /// Station chords, metres, `n_span` entries.
    pub station_chord_m: &'a [f64],
    /// The incidence increment the solver already composed for each station
    /// (terrain orographic upwash, wind gust, propeller slipstream). All zeros
    /// when the case has none, which is the unmodified lattice.
    pub base_increment_rad: &'a [f64],
}

/// Adds a per-station incidence to a VLM solve.
///
/// The returned slice is *added* to `base_increment_rad`, not substituted for
/// it: a wrap adds its own term to whatever the scene already asked for, and an
/// all-zero return reproduces the unmodified lattice bit for bit.
pub trait StationIncidenceHook {
    fn name(&self) -> &str;

    /// `n_span` finite radians to add, one per station.
    fn increment_rad(&self, point: &StationIncidencePoint<'_>) -> Result<Vec<f64>, HookError>;
}

/// The hooks a VLM solve calls.
#[derive(Clone, Copy, Default)]
pub struct VlmHooks<'a> {
    pub station_incidence: Option<&'a dyn StationIncidenceHook>,
}

impl<'a> VlmHooks<'a> {
    pub const fn none() -> Self {
        Self {
            station_incidence: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.station_incidence.is_none()
    }
}

// -------------------------------------------------------------- propulsion --

/// A BEMT solve's induced flow, per blade element.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct WakeVelocityPoint<'a> {
    /// `"hover"` or `"axial"`.
    pub regime: &'a str,
    pub freestream_m_s: f64,
    pub rpm: f64,
    pub radius_m: f64,
    pub hub_radius_m: f64,
    /// Blade elements integrated, one entry per element in the slices below.
    pub n_elements: usize,
    /// Element centre radius, metres.
    pub element_r_m: &'a [f64],
    /// Axial induced velocity at the disk, per element, m/s.
    pub element_induced_velocity_m_s: &'a [f64],
    /// Mean far-wake speed the built-in momentum closure produced, m/s.
    pub mean_slipstream_m_s: f64,
    /// The actuator-disk momentum value for the same thrust, m/s.
    pub actuator_disk_slipstream_m_s: f64,
}

/// What a [`WakeVelocityHook`] wants changed. `None` keeps the built-in value.
///
/// Only the mean far-wake speed is editable because it is the one number the
/// next stage consumes: [`crate::propulsion::solve_propwash_vlm`] turns
/// `mean_slipstream_m_s / V_inf` into the wing's dynamic-pressure ratio. The
/// per-element induction is carried in the point for observation, but editing it
/// would change nothing downstream, and a field that is accepted and ignored is
/// worse than a field that is not offered.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WakeVelocityEdit {
    /// A replacement mean far-wake speed, m/s.
    pub mean_slipstream_m_s: Option<f64>,
    pub note: Option<String>,
}

/// Edits the wake a propeller leaves behind.
///
/// The blade-element forces are **not** editable here: the hook moves the wake
/// the wing sits in, not the thrust the blades produce. A mod that wants a
/// different rotor replaces the whole `propulsion` solver.
pub trait WakeVelocityHook {
    fn name(&self) -> &str;

    fn adjust(&self, point: &WakeVelocityPoint<'_>) -> Result<WakeVelocityEdit, HookError>;
}

/// The hooks a propwash solve calls.
#[derive(Clone, Copy, Default)]
pub struct PropulsionHooks<'a> {
    pub wake_velocity: Option<&'a dyn WakeVelocityHook>,
}

impl<'a> PropulsionHooks<'a> {
    pub const fn none() -> Self {
        Self {
            wake_velocity: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.wake_velocity.is_none()
    }
}

// --------------------------------------------------------- unstructured_rans --

/// The transported turbulence state, cell by cell.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct TurbulenceClosurePoint<'a> {
    /// `"Spalart-Allmaras (one-equation transport)"` or the SST spelling, the
    /// same string the results report.
    pub model: &'a str,
    /// Molecular viscosity, m^2/s.
    pub nu_m2_s: f64,
    /// Strain rate magnitude per cell, 1/s.
    pub strain_inv_s: &'a [f64],
    /// Distance to the nearest wall per cell, metres.
    pub wall_distance_m: &'a [f64],
    /// Turbulent kinetic energy per cell, m^2/s^2 (zeros for SA, which does not
    /// transport `k`).
    pub k_m2_s2: &'a [f64],
    /// Specific dissipation rate per cell, 1/s (zeros for SA).
    pub omega_per_s: &'a [f64],
    /// Eddy viscosity the built-in closure produced, m^2/s. The solver has
    /// already applied its own bound `MAX_EDDY_VISCOSITY_RATIO * nu`.
    pub nu_t_builtin_m2_s: &'a [f64],
}

/// What a [`TurbulenceClosureHook`] wants changed.
///
/// No note channel: this hook runs once per SIMPLE sweep per cell, and the run's
/// own `hook_note` names the hook that replaced the closure. A per-sweep message
/// would have nowhere to go that a reader would find it.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurbulenceClosureEdit {
    /// A replacement eddy viscosity, one finite non-negative entry per cell.
    pub nu_t_m2_s: Option<Vec<f64>>,
}

/// Replaces the eddy viscosity a RANS solve transports with.
///
/// A modelled correlation (a different `fv1`, a machine-learned `nu_t`, a
/// laminar-only run) is one array, not a fork of the SIMPLE loop. The returned
/// values are still bounded by the solver's own `MAX_EDDY_VISCOSITY_RATIO * nu`,
/// and the run reports how many cells rested on that bound, so a hook that
/// returns something enormous is visible rather than silently clipped.
pub trait TurbulenceClosureHook {
    fn name(&self) -> &str;

    fn eddy_viscosity(
        &self,
        point: &TurbulenceClosurePoint<'_>,
    ) -> Result<TurbulenceClosureEdit, HookError>;
}

/// One wall face's shear state.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct WallLawPoint<'a> {
    /// `"off"`, `"log"` or `"scalable"`, the spelling the results report.
    pub law: &'a str,
    /// Tangential velocity in the owner cell, m/s.
    pub u_tangential_m_s: [f64; 3],
    /// Face area, m^2.
    pub area_m2: f64,
    /// Distance from the owner centroid to the face centre, metres.
    pub wall_distance_m: f64,
    /// Effective dynamic viscosity `rho (nu + nu_t)`, Pa s.
    pub mu_eff_pa_s: f64,
    /// Molecular kinematic viscosity, m^2/s.
    pub nu_m2_s: f64,
    /// The shear coefficient the built-in law produced, such that the tangential
    /// wall force is `coefficient * u_tangential`.
    pub coefficient_builtin: f64,
    /// Friction velocity the built-in law measured, m/s.
    pub u_tau_m_s: f64,
    /// Wall distance in wall units.
    pub y_plus: f64,
}

/// What a [`WallLawHook`] wants changed.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WallLawEdit {
    /// A replacement shear coefficient. It is used for both the body-force
    /// integral and the implicit momentum diagonal, so the two cannot drift
    /// apart.
    pub coefficient: Option<f64>,
}

/// Replaces the wall shear coefficient of a RANS solve.
///
/// One number per wall face per sweep, used by both consumers of the law. The
/// `y+` histogram still describes the mesh (the hook cannot change a cell's
/// position), so a run whose faces never reach a wall function still says so.
pub trait WallLawHook {
    fn name(&self) -> &str;

    fn shear_coefficient(&self, point: &WallLawPoint<'_>) -> Result<WallLawEdit, HookError>;
}

/// The hooks a RANS solve calls.
#[derive(Clone, Copy, Default)]
pub struct RansHooks<'a> {
    pub turbulence_closure: Option<&'a dyn TurbulenceClosureHook>,
    pub wall_law: Option<&'a dyn WallLawHook>,
}

impl<'a> RansHooks<'a> {
    pub const fn none() -> Self {
        Self {
            turbulence_closure: None,
            wall_law: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.turbulence_closure.is_none() && self.wall_law.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_non_finite_hook_output_is_refused_naming_the_field() {
        let e = require_finite("test.nan", "cl", f64::NAN).unwrap_err();
        let text = e.to_string();
        assert!(text.contains("test.nan"), "{text}");
        assert!(text.contains("cl"), "{text}");
        assert!(matches!(e, HookError::BadValue { .. }));

        let e = require_finite("test.inf", "cd", f64::INFINITY).unwrap_err();
        assert!(e.to_string().contains("cd"), "{e}");
        // -inf is refused too: a negative infinite drag is not "very small".
        assert!(require_finite("test", "cd", f64::NEG_INFINITY).is_err());
        assert_eq!(require_finite("test", "cd", 0.0).unwrap(), 0.0);
    }

    #[test]
    fn a_span_of_the_wrong_length_is_refused_with_both_counts() {
        let e = require_span("test.span", "increment_rad", &[0.0, 1.0], 3).unwrap_err();
        assert!(matches!(
            e,
            HookError::WrongLength { got: 2, want: 3, .. }
        ));
        assert!(e.to_string().contains("2") && e.to_string().contains("3"));
        assert!(require_span("test.span", "increment_rad", &[0.0, f64::NAN], 2).is_err());
        assert!(require_span("test.span", "increment_rad", &[0.0, 1.0], 2).is_ok());
    }

    #[test]
    fn a_floor_names_the_hook_and_the_reason() {
        let e = require_at_least("test.neg", "cd", -0.1, 0.0, "drag cannot be negative")
            .unwrap_err();
        assert_eq!(
            e,
            HookError::BadValue {
                hook: "test.neg".into(),
                field: "cd",
                value: -0.1,
                reason: "drag cannot be negative".into(),
            }
        );
        assert!(e.to_string().contains("drag cannot be negative"));
    }

    #[test]
    fn an_empty_bundle_says_so() {
        assert!(Panel2dHooks::none().is_empty());
        assert!(VlmHooks::none().is_empty());
        assert!(PropulsionHooks::none().is_empty());
        assert!(RansHooks::none().is_empty());
    }
}
