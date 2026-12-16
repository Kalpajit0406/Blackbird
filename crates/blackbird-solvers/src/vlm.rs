//! 3D Horseshoe Vortex Lattice Method (VLM) + mirror-image ground effect
//! with viscous separation clamping (Step 5).

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::solver_closure::{HookError, StationIncidencePoint, VlmHooks, require_span};

#[derive(Debug, Error)]
pub enum VlmError {
    #[error("invalid VLM configuration: {field} = {value} {reason}")]
    BadConfig {
        field: &'static str,
        value: f64,
        reason: &'static str,
    },
    #[error(
        "Mach {mach} is above the {limit} limit of this VLM formulation; the compressibility \
         correction is not valid there, so the wing would be reported at a Mach number it was \
         not solved at"
    )]
    MachOutOfRange { mach: f64, limit: f64 },
    #[error("invalid wing geometry or panel count")]
    InvalidGeometry,
    #[error("VLM aerodynamic influence matrix is singular")]
    SingularMatrix,
    /// A sub-solver hook refused, or answered with something the lattice cannot
    /// use. The solve stops; it never falls back to the unmodded incidence.
    #[error("{0}")]
    Hook(#[from] HookError),
}

/// Highest Mach the inviscid solver accepts (Prandtl-Glauert, small perturbation).
pub const VLM_PG_MACH_LIMIT: f64 = 0.7;

/// Highest Mach the viscous-coupled solver accepts (Karman-Tsien + Lock-Korn
/// wave drag). Above this the drag-divergence fit is extrapolation.
pub const VLM_KORN_MACH_LIMIT: f64 = 0.88;

/// Thickness ratios the Hoerner form factor `1 + 2 t/c + 60 (t/c)^4` is built
/// for. Outside this band the coefficient is an extrapolation, so it is refused.
pub const VLM_THICKNESS_BAND: (f64, f64) = (0.04, 0.25);

/// Ground heights below this fraction of the mean aerodynamic chord use one
/// mirror plane at this height and carry the separation knock below.
///
/// This is a **documented modelling substitute**, not a numerical guard: a
/// linear vortex method cannot compute the separation that extreme ground
/// effect produces, so the unbounded lift rise the image system predicts is
/// traded for `VLM_GROUND_LIFT_FACTOR`.
const VLM_GROUND_MIN_HEIGHT_FRACTION: f64 = 0.05;

/// Lift factor applied inside `VLM_GROUND_MIN_HEIGHT_FRACTION`. Biases lift
/// **downwards**; it is the one number here that changes a reported
/// coefficient, and the module header says so.
const VLM_GROUND_LIFT_FACTOR: f64 = 0.85;

/// Induced drag is a quadratic form, so a negative value is roundoff at worst.
/// Named so the reader knows it is a guard and not a physics floor.
const VLM_CDI_MIN: f64 = 0.0;

/// Lower bound on the Lock-Korn drag-divergence Mach number.
const VLM_M_DD_MIN: f64 = 0.65;

/// Lock-Korn wave-drag coefficient (the `20 (M - M_dd)^4` fit).
const LOCK_KORN_WAVE_COEFF: f64 = 20.0;

/// Largest incidence increment a gust may impose on a station, degrees.
///
/// This is a **published validity band**, not a numerical guard: the horseshoe
/// lattice is a linear attached-flow method, and past roughly this increment the
/// local section is at or beyond static stall, where the answer would be a
/// confident number from a model that has no separation in it. A caller wanting
/// a 45 degree gust needs the unsteady dynamic-stall path
/// (`unsteady::solve_unsteady_pitch_gust`), not this one.
const VLM_GUST_MAX_AMPLITUDE_DEG: f64 = 30.0;

/// Largest wing dimension [m] the VLM accepts (adversarial cycle 8).
/// An input cap, not a physical claim: past it `s_ref = span * chord`
/// overflows toward inf and coefficients serialize as JSON null beside
/// a success label.
pub const MAX_VLM_DIMENSION_M: f64 = 1.0e6;

impl VlmWingConfig {
    /// Checks every field this linear method divides by, differentiates, or
    /// reports as an operating point.
    ///
    /// `VlmWingConfig` is a public struct with no constructor, so a caller can
    /// hand-build any of it. These checks used to be a single
    /// `if span <= 0.0 || root_chord <= 0.0 || ...` that named no field, and
    /// the Mach number had no check at all: `mach.clamp(0.0, 0.7)` answered a
    /// Mach 0.95 request with a Mach 0.7 result while the report still carried
    /// the caller's operating point.
    pub fn validate(&self) -> Result<(), VlmError> {
        let bad = |field, value, reason| Err(VlmError::BadConfig {
            field,
            value,
            reason,
        });
        // Dimension cap (adversarial cycle 8): span 1e308 m solved
        // "successfully" with cl/aspect_ratio serialized as JSON null
        // (s_ref overflowed) beside cdi 0.0 — a non-finite headline
        // under a success label. 1e6 m matches the rigid position cap;
        // no wing this lattice models is within orders of it.
        for (field, value) in [
            ("span_m", self.span_m),
            ("root_chord_m", self.root_chord_m),
            ("tip_chord_m", self.tip_chord_m),
        ] {
            if value <= 0.0 || !value.is_finite() || value > MAX_VLM_DIMENSION_M {
                return bad(
                    field,
                    value,
                    "must be positive, finite, and at most MAX_VLM_DIMENSION_M = 1e6 m; \
                     past that the reference area overflows and coefficients \
                     serialize as null",
                );
            }
        }
        if self.n_span < 2 {
            return bad(
                "n_span",
                self.n_span as f64,
                "needs at least 2 spanwise panels",
            );
        }
        if self.n_chord < 1 {
            return bad(
                "n_chord",
                self.n_chord as f64,
                "needs at least 1 chordwise panel",
            );
        }
        // Dense-solve budget: an unbounded panel count allocated
        // terabytes and aborted the process instead of erroring
        // (adversarial cycle 4, span_stations=100000).
        if self
            .n_span
            .checked_mul(self.n_chord)
            .is_none_or(|n| n > blackbird_core::scene::MAX_VLM_PANELS)
        {
            return bad(
                "n_span*n_chord",
                (self.n_span as f64) * (self.n_chord as f64),
                "exceeds the dense lattice panel budget (MAX_VLM_PANELS = 8192); \
                 reduce n_span or n_chord",
            );
        }
        if !self.alpha_deg.is_finite() || self.alpha_deg.abs() > 180.0 {
            return bad(
                "alpha_deg",
                self.alpha_deg,
                "must be finite and within -180..=180 degrees; past that the \
                 incidence wraps through sin(alpha) and the lattice returns a \
                 plausible coefficient for an angle nobody asked for \
                 (alpha 1e308 returned cl 4.19, adversarial cycle 8)",
            );
        }
        if self.mach < 0.0 || !self.mach.is_finite() {
            return bad("mach", self.mach, "must be non-negative and finite");
        }
        if let Some(h) = self.ground_height_m {
            if h <= 0.0 || !h.is_finite() || h > MAX_VLM_DIMENSION_M {
                return bad(
                    "ground_height_m",
                    h,
                    "must be positive and finite; at zero the mirror plane coincides with                      the wing plane and the horseshoe is singular. Use None for no ground effect",
                );
            }
        }
        Ok(())
    }

    /// Refuses a Mach number above the formulation's validity limit.
    fn check_mach(&self, limit: f64) -> Result<(), VlmError> {
        if self.mach > limit {
            return Err(VlmError::MachOutOfRange {
                mach: self.mach,
                limit,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VlmWingConfig {
    pub span_m: f64,
    pub root_chord_m: f64,
    pub tip_chord_m: f64,
    pub n_span: usize,
    pub n_chord: usize,
    pub alpha_deg: f64,
    pub mach: f64,
    /// Optional height of quarter-chord above ground plane [m] for mirror-image ground effect.
    pub ground_height_m: Option<f64>,
}

impl Default for VlmWingConfig {
    fn default() -> Self {
        Self {
            span_m: 6.0,
            root_chord_m: 1.0,
            tip_chord_m: 1.0,
            n_span: 24,
            n_chord: 4,
            alpha_deg: 5.0,
            mach: 0.0,
            ground_height_m: None,
        }
    }
}

/// A spanwise gust gradient across the wing, as an angle.
///
/// A wing does not fly through uniform air. A discrete gust or a shear layer has
/// a *gradient* along the span, so one tip is at a different incidence from the
/// other: that is what rolls an aircraft on a gust encounter, and it is invisible
/// to a solver that gives every panel the same freestream.
///
/// The amplitude is an angle, not a velocity, on purpose. The lattice solver is
/// dimensionless (the right-hand side is the local normal wash `-sin(alpha)`, and
/// the circulation it returns is already normalised by airspeed), so the honest
/// input is the *increment in incidence* the gust imposes. A caller holding a
/// vertical gust velocity `w` and an airspeed `V` passes
/// `atan(w / V)` in degrees; nothing here needs to invent an airspeed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VlmGust {
    /// Peak incidence increment, degrees. `0` is still air and reproduces the
    /// no-gust solution exactly.
    pub amplitude_deg: f64,
    /// Full wavelength of the gust along the span, metres. Must be positive: a
    /// zero or negative wavelength is not a gust, it is a division by nothing.
    pub wavelength_m: f64,
    /// Phase at the wing centreline, degrees, so a gradient can be placed
    /// anywhere relative to the roll axis.
    pub phase_deg: f64,
}

impl Default for VlmGust {
    fn default() -> Self {
        Self {
            amplitude_deg: 0.0,
            wavelength_m: 1.0,
            phase_deg: 0.0,
        }
    }
}

impl VlmGust {
    /// Reject a gust that is not a gust, naming the field.
    pub fn validate(&self) -> Result<(), VlmError> {
        if !self.amplitude_deg.is_finite() {
            return Err(VlmError::BadConfig {
                field: "gust.amplitude_deg",
                value: self.amplitude_deg,
                reason: "must be a finite incidence increment in degrees",
            });
        }
        if self.amplitude_deg.abs() > VLM_GUST_MAX_AMPLITUDE_DEG {
            return Err(VlmError::BadConfig {
                field: "gust.amplitude_deg",
                value: self.amplitude_deg,
                reason: "beyond the 30 degree attached-flow band this lattice can model; \
                         use the unsteady dynamic-stall solver for a large gust",
            });
        }
        if !self.wavelength_m.is_finite() || self.wavelength_m <= 0.0 {
            return Err(VlmError::BadConfig {
                field: "gust.wavelength_m",
                value: self.wavelength_m,
                reason: "must be a positive finite wavelength in metres",
            });
        }
        if !self.phase_deg.is_finite() {
            return Err(VlmError::BadConfig {
                field: "gust.phase_deg",
                value: self.phase_deg,
                reason: "must be a finite phase in degrees",
            });
        }
        Ok(())
    }

    /// The incidence increment at span station `y_m`, radians.
    pub fn increment_rad(&self, y_m: f64) -> f64 {
        if self.amplitude_deg == 0.0 {
            return 0.0;
        }
        let k = std::f64::consts::TAU / self.wavelength_m;
        let phase = self.phase_deg.to_radians();
        (self.amplitude_deg.to_radians()) * (k * y_m + phase).cos()
    }
}

/// Incidence past which an attached-flow vortex lattice has no basis, degrees.
///
/// This is [`blackbird_core::ATTACHED_FLOW_BAND_DEG`], re-exported under the
/// solver's own name. It is deliberately not a second constant: preflight warns
/// a scene against the same number before any solve runs, and two copies would
/// eventually disagree.
pub const VLM_ATTACHED_FLOW_BAND_DEG: f64 = blackbird_core::scene::ATTACHED_FLOW_BAND_DEG;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VlmResult {
    pub aspect_ratio: f64,
    pub s_ref_m2: f64,
    pub cl: f64,
    pub cdi: f64,
    pub cm_le: f64,
    pub spanwise_y: Vec<f64>,
    pub spanwise_cl: Vec<f64>,
    pub ground_effect_active: bool,
    /// Rolling-moment coefficient from a spanwise gust gradient, referenced to
    /// the wing centreline and the semi-span.
    ///
    /// `None` means no gust was applied, which is *not* the same as a measured
    /// zero: a uniform incidence produces no rolling moment because the wing is
    /// symmetric, so the solver does not report one rather than claim a
    /// measurement it did not take.
    #[serde(default)]
    pub roll_moment_coeff: Option<f64>,
    /// Sideslip angle the lattice solved with, degrees (positive crossflow
    /// toward the `+y` semispan, where `y` is the span coordinate).
    ///
    /// `None` when the solve took the plain no-sideslip path, so an existing
    /// result serializes byte-identically. With sideslip the reported `cl` and
    /// `cdi` are the wing-normal force and the wake-aligned induced drag in
    /// wind axes; `cl` scales as `cos^2(beta)` in the strip limit, which is
    /// equivalent to the projected aspect ratio `AR * cos^2(beta)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sideslip_deg: Option<f64>,
    /// What a sub-solver hook changed, when one ran.
    ///
    /// Absent on an unmodded solve, so an unmodded result keeps its exact bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook_note: Option<String>,
}

#[derive(Clone, Copy)]
struct HorseshoePanel {
    a: [f64; 3], // bound vortex left
    b: [f64; 3], // bound vortex right
    colloc: [f64; 3],
    chord: f64,
    dy: f64,
    span_idx: usize,
}

/// Biot-Savart induced velocity of a unit-strength horseshoe vortex (`a -> b` + trailing legs `+x`).
///
/// The trailing legs stay parallel to the chord direction for every solve,
/// including a sideslipped one: skewing them through this quarter-chord /
/// quarter-to-three-quarter lattice puts wake legs close to collocation points
/// in a mesh-dependent way (measured CL ratio at 10 deg sideslip swung
/// 0.96 -> 0.92 -> 1.02 as `n_span` went 32 -> 64 -> 128 on an AR 24 wing),
/// so sideslip instead enters the boundary condition, the Kutta-Joukowski
/// force and the Trefftz-plane projection (see [`solve_vlm_wing_with_sideslip`]).
fn horseshoe_velocity(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let v_ab = vortex_segment_vel(p, a, b);
    let far_a = [a[0] + 1000.0, a[1], a[2]];
    let far_b = [b[0] + 1000.0, b[1], b[2]];
    let v_left = vortex_segment_vel(p, far_a, a);
    let v_right = vortex_segment_vel(p, b, far_b);
    [
        v_ab[0] + v_left[0] + v_right[0],
        v_ab[1] + v_left[1] + v_right[1],
        v_ab[2] + v_left[2] + v_right[2],
    ]
}

fn vortex_segment_vel(p: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> [f64; 3] {
    let r1 = [p[0] - p1[0], p[1] - p1[1], p[2] - p1[2]];
    let r2 = [p[0] - p2[0], p[1] - p2[1], p[2] - p2[2]];
    let r0 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let n1 = (r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]).sqrt();
    let n2 = (r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]).sqrt();
    if n1 < 1e-8 || n2 < 1e-8 {
        return [0.0, 0.0, 0.0];
    }
    let cross = [
        r1[1] * r2[2] - r1[2] * r2[1],
        r1[2] * r2[0] - r1[0] * r2[2],
        r1[0] * r2[1] - r1[1] * r2[0],
    ];
    let c2 = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
    if c2 < 1e-12 {
        return [0.0, 0.0, 0.0];
    }
    let dot = (r0[0] * (r1[0] / n1 - r2[0] / n2))
        + (r0[1] * (r1[1] / n1 - r2[1] / n2))
        + (r0[2] * (r1[2] / n1 - r2[2] / n2));
    let k = dot / (4.0 * std::f64::consts::PI * c2);
    [k * cross[0], k * cross[1], k * cross[2]]
}

/// One span station of a real planform: where its leading edge sits in `x` (sweep)
/// and `z` (dihedral), how long the chord is, and the section's own incidence.
///
/// A straight tapered wing is the special case `x_le_m = z_le_m = ainc_deg = 0`
/// with a linear chord, so a caller that has only a span and two chords does not
/// need this type at all.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VlmStation {
    /// Spanwise position of the station, metres (0 at the centreline).
    pub y_m: f64,
    /// Chord at the station, metres. Must be positive.
    pub chord_m: f64,
    /// Leading-edge `x` offset, metres. Positive is aft.
    pub x_le_m: f64,
    /// Leading-edge `z` offset, metres. Positive is up (dihedral).
    pub z_le_m: f64,
    /// Section incidence, degrees, added to the wing's angle of attack.
    pub ainc_deg: f64,
}

/// Sweep a surface may carry before the lattice's force integration stops
/// being the model anybody validated.
///
/// The force loop projects each bound vortex onto the span (`g * dy`) and takes
/// its induced downwash in a straight-aft Trefftz plane, which is what a
/// *moderately* swept wing needs. Past about 45 degrees the bound vortex is
/// closer to the freestream than to the span, the projected lift is no longer
/// the Kutta-Joukowski force on the vortex line, and the answer would look like
/// a number while being a geometry the model cannot integrate. The band is a
/// *published-validity style* statement of that limit, named so a refusal can
/// point at it.
pub const VLM_SWEEP_BAND_DEG: (f64, f64) = (-45.0, 45.0);

/// Dihedral band the station lattice is built for, degrees.
///
/// The lattice places each leading edge at `z_le` and integrates lift along
/// `z`, so a raised wing is solved as a raised lattice whose lift stays
/// vertical. Real dihedral turns part of the lift sideways
/// (`L*sin(Gamma)`) and couples the two semispans through the crossflow; that
/// term is not modelled, so the band states how far the approximation is meant
/// to hold. Typical transport and trainer dihedral sits well inside it.
pub const VLM_DIHEDRAL_BAND_DEG: (f64, f64) = (-20.0, 20.0);

/// Sideslip band the flat-panel lattice solves, degrees.
///
/// Sideslip is a first-class input: the normal wash becomes
/// `-sin(local) * cos(beta)` (the penalty plane perpendicular to the span sees
/// speed `V * cos(beta)`), the Kutta-Joukowski force on each bound vortex
/// carries `cos(beta) * dy - sin(beta) * dx` (the crossflow term rolls a swept
/// wing), and the induced drag is taken in the Trefftz plane perpendicular to
/// the wake, whose spanwise spacing is `cos(beta) * dy`.
///
/// Stated model limit: the lattice's trailing legs stay parallel to the chord
/// direction rather than rotating with the wake. The wake-skew redistribution
/// of downwash is therefore not modelled (the sideforce and the lateral shift
/// of the downwash sheet are absent). Skewing the legs through this
/// quarter-chord / three-quarter-chord lattice was measured to be
/// mesh-dependent, which is why it was not adopted. The flat-sheet model also
/// assumes a vertical panel normal and has no lateral crossflow drag or
/// dihedral crossflow coupling; past roughly 30 deg the attached-flow
/// linearisation stops describing a real wing, so the band is a stated
/// validity limit (the same kind as sweep and dihedral) and a solve past it is
/// refused by name rather than answered.
pub const VLM_SIDESLIP_BAND_DEG: (f64, f64) = (-30.0, 30.0);

/// Refuse a sideslip outside the lattice's stated band, naming the field.
fn validate_sideslip(beta_deg: f64) -> Result<(), VlmError> {
    if !beta_deg.is_finite() {
        return Err(VlmError::BadConfig {
            field: "sideslip_deg",
            value: beta_deg,
            reason: "must be a finite sideslip angle in degrees",
        });
    }
    if beta_deg < VLM_SIDESLIP_BAND_DEG.0 || beta_deg > VLM_SIDESLIP_BAND_DEG.1 {
        return Err(VlmError::BadConfig {
            field: "sideslip_deg",
            value: beta_deg,
            reason: "outside the lattice's sideslip band (-30..=30 deg); past it the \
                     flat-panel attached-flow linearisation is not a model of the wing",
        });
    }
    Ok(())
}

/// Number of span stations a scene planform is handed to the lattice as.
///
/// Three is enough for a linear taper and a linear sweep, and it is not more
/// than the lattice interpolates: `sample_stations` re-samples whatever it is
/// given onto `n_span + 1` edges, so a finer list would cost nothing and add
/// nothing until the planform is a curve rather than a line.
const PLANFORM_STATIONS: usize = 3;

/// The lattice stations a straight-tapered planform with sweep, dihedral and
/// zero twist describes.
///
/// This is the one place the scene's wing numbers become lattice geometry, so
/// the wing a case states is the wing the solver integrates. Root at the
/// centreline, tips at `+-b/2`; each tip is aft by `(b/2)*tan(sweep)` (aft is
/// `+x`) and up by `(b/2)*tan(dihedral)` (up is `+z`), which is the same
/// placement the display uses.
///
/// Both tips move the *same* way. Sweep is a shear of the whole span: the
/// leading edge is `x = |y| * tan(sweep)`, not `y * tan(sweep)`. The signed
/// form put one tip forward and one aft, i.e. a chevron, and it was what both
/// this function and the view computed until the swept-wing render showed a
/// kinked plank.
pub fn stations_from_planform(
    span_m: f64,
    root_chord_m: f64,
    tip_chord_m: f64,
    sweep_deg: f64,
    dihedral_deg: f64,
) -> Vec<VlmStation> {
    let half_b = 0.5 * span_m;
    let tan_sweep = sweep_deg.to_radians().tan();
    let tan_dihedral = dihedral_deg.to_radians().tan();
    (0..PLANFORM_STATIONS)
        .map(|k| {
            let t = -1.0 + 2.0 * k as f64 / (PLANFORM_STATIONS - 1) as f64;
            let y = t * half_b;
            let chord = root_chord_m + (tip_chord_m - root_chord_m) * t.abs();
            VlmStation {
                y_m: y,
                chord_m: chord,
                x_le_m: y.abs() * tan_sweep,
                z_le_m: y.abs() * tan_dihedral,
                ainc_deg: 0.0,
            }
        })
        .collect()
}

/// Solve a wing whose planform carries sweep and dihedral, station by station.
///
/// The lattice used to be a flat rectangular-to-tapered sheet: every station's
/// leading edge sat at `x = 0, z = 0`, so a swept or raised wing was solved as an
/// unswept flat one. Here each station's leading edge is placed where the
/// geometry puts it, so the bound vortices and the collocation points move with
/// the planform. Mounted with a per-station incidence so a terrain slope and a
/// real planform can be applied to the same solve.
pub fn solve_vlm_wing_with_stations(
    cfg: &VlmWingConfig,
    stations: &[VlmStation],
    station_incidence_rad: Option<&[f64]>,
) -> Result<VlmResult, VlmError> {
    let edges = sample_stations(cfg, stations)?;
    solve_vlm_wing_impl_with(
        cfg,
        None,
        station_incidence_rad,
        Some(&edges),
        None,
        VlmHooks::none(),
    )
}

/// Solves 3D wing aerodynamics with optional mirror-image ground effect and viscous clamp.
pub fn solve_vlm_wing(cfg: &VlmWingConfig) -> Result<VlmResult, VlmError> {
    solve_vlm_wing_impl(cfg, None, None)
}

/// [`solve_vlm_wing`] with typed sub-solver hooks attached.
///
/// The only hook a lattice solve calls is [`StationIncidenceHook`], which adds a
/// per-station incidence to whatever the case already asked for. No hook is the
/// same solve to the last bit (pinned by
/// `no_hooks_is_the_old_lattice_bit_for_bit`).
pub fn solve_vlm_wing_with_hooks(
    cfg: &VlmWingConfig,
    hooks: &VlmHooks<'_>,
) -> Result<VlmResult, VlmError> {
    solve_vlm_wing_impl_with(cfg, None, None, None, None, *hooks)
}

/// [`solve_vlm_wing_with_stations`] with typed sub-solver hooks attached.
///
/// This is the entry a scene with a planform, a terrain term or a station hook
/// takes: the planform sets the lattice geometry, `station_incidence_rad` carries
/// what the scene composed, and the hook adds its own term on top.
pub fn solve_vlm_wing_with_stations_and_hooks(
    cfg: &VlmWingConfig,
    stations: &[VlmStation],
    station_incidence_rad: Option<&[f64]>,
    hooks: &VlmHooks<'_>,
) -> Result<VlmResult, VlmError> {
    let edges = sample_stations(cfg, stations)?;
    solve_vlm_wing_impl_with(cfg, None, station_incidence_rad, Some(&edges), None, *hooks)
}

/// Solve a wing under a per-station incidence increment, in radians.
///
/// This is how a non-uniform ground reaches the lattice: a wing over a hill sees
/// a vertical velocity at each span station that comes from the terrain slope in
/// the flight direction, so the honest input is one incidence per station, not a
/// single number for the whole wing. The slice must carry `cfg.n_span` finite
/// values. All-zero increments reproduce [`solve_vlm_wing`] bit for bit.
pub fn solve_vlm_wing_with_station_incidence(
    cfg: &VlmWingConfig,
    incidence_rad: &[f64],
) -> Result<VlmResult, VlmError> {
    validate_station_incidence(cfg, incidence_rad)?;
    solve_vlm_wing_impl(cfg, None, Some(incidence_rad))
}

/// [`solve_vlm_wing_with_station_incidence`] with typed sub-solver hooks attached.
///
/// The scene's composed increment (terrain upwash plus a wind gust) and a
/// [`StationIncidenceHook`]'s increment are different terms and both apply: the
/// hook *adds* to the angle the lattice is solved at. A hook that returns all
/// zeros is the byte-identical unmodded solve.
pub fn solve_vlm_wing_with_station_incidence_and_hooks(
    cfg: &VlmWingConfig,
    incidence_rad: &[f64],
    hooks: &VlmHooks<'_>,
) -> Result<VlmResult, VlmError> {
    validate_station_incidence(cfg, incidence_rad)?;
    solve_vlm_wing_impl_with(cfg, None, Some(incidence_rad), None, None, *hooks)
}

/// One authority for what a station-incidence slice may be.
///
/// Shared by the hook-free and hooked entry points so a caller cannot reach a
/// lattice with a slice the other entry point would have refused.
fn validate_station_incidence(
    cfg: &VlmWingConfig,
    incidence_rad: &[f64],
) -> Result<(), VlmError> {
    if incidence_rad.len() != cfg.n_span {
        return Err(VlmError::BadConfig {
            field: "station_incidence_rad",
            value: incidence_rad.len() as f64,
            reason: "must carry one incidence per span station (cfg.n_span entries)",
        });
    }
    if incidence_rad.iter().any(|v| !v.is_finite()) {
        return Err(VlmError::BadConfig {
            field: "station_incidence_rad",
            value: f64::NAN,
            reason: "every station incidence must be a finite angle in radians",
        });
    }
    Ok(())
}

/// Solve a wing flying through a spanwise gust gradient.
///
/// Additive beside [`solve_vlm_wing`] so existing `VlmWingConfig` callers are
/// untouched. The gust changes only the local incidence of each span station,
/// which is exactly what a shear layer or a discrete gust does to a wing that is
/// not aligned with it.
pub fn solve_vlm_wing_with_gust(
    cfg: &VlmWingConfig,
    gust: &VlmGust,
) -> Result<VlmResult, VlmError> {
    solve_vlm_wing_impl(cfg, Some(gust), None)
}

/// Solve a wing in sideslip `beta_deg` (positive crossflow toward `+y`).
///
/// Additive beside [`solve_vlm_wing`] so existing callers and result bytes
/// are untouched. Sideslip enters the boundary condition as `-sin(local) *
/// cos(beta)`, puts the Kutta-Joukowski crossflow term `cos(beta) * dy -
/// sin(beta) * dx` on each bound vortex (which rolls a swept wing), and
/// measures induced drag across the Trefftz plane perpendicular to the wake
/// (`cos(beta) * dy` station spacing, `cdi` projected by `cos(beta)`). The
/// lattice's trailing legs stay straight-aft; the wake-skew redistribution of
/// downwash is not modelled (see [`VLM_SIDESLIP_BAND_DEG`]). Refused by name
/// outside the band. `0.0` reproduces the plain solve numerically and reports
/// `sideslip_deg: Some(0.0)`.
pub fn solve_vlm_wing_with_sideslip(
    cfg: &VlmWingConfig,
    beta_deg: f64,
) -> Result<VlmResult, VlmError> {
    solve_vlm_wing_impl_with(cfg, None, None, None, Some(beta_deg), VlmHooks::none())
}

/// [`solve_vlm_wing_with_sideslip`] with typed sub-solver hooks attached.
pub fn solve_vlm_wing_with_sideslip_and_hooks(
    cfg: &VlmWingConfig,
    beta_deg: f64,
    hooks: &VlmHooks<'_>,
) -> Result<VlmResult, VlmError> {
    solve_vlm_wing_impl_with(cfg, None, None, None, Some(beta_deg), *hooks)
}

/// One additive entry point for a lattice with an optional station planform,
/// optional per-station incidence, sideslip and hooks.
///
/// `beta_deg == 0.0` takes the exact no-sideslip path (the result has no
/// `sideslip_deg` key and the arithmetic is the old arithmetic), so a caller
/// holding a scene with no crosswind gets byte-identical results.
pub fn solve_vlm_wing_with_options(
    cfg: &VlmWingConfig,
    stations: Option<&[VlmStation]>,
    station_incidence_rad: Option<&[f64]>,
    beta_deg: f64,
    hooks: &VlmHooks<'_>,
) -> Result<VlmResult, VlmError> {
    let edges = match stations {
        Some(s) => Some(sample_stations(cfg, s)?),
        None => None,
    };
    let beta = if beta_deg == 0.0 {
        None
    } else {
        Some(beta_deg)
    };
    solve_vlm_wing_impl_with(
        cfg,
        None,
        station_incidence_rad,
        edges.as_deref(),
        beta,
        *hooks,
    )
}

/// One lattice edge (a span station boundary) after interpolation.
#[derive(Clone, Copy)]
struct StationEdge {
    chord: f64,
    x_le: f64,
    z_le: f64,
    ainc_rad: f64,
}

/// Interpolate the caller's stations onto the lattice's `n_span + 1` edges.
///
/// Refuses rather than silently sorting or clamping: an unsorted or non-finite
/// station list is not a planform, and a chord of zero has no leading edge.
fn sample_stations(
    cfg: &VlmWingConfig,
    stations: &[VlmStation],
) -> Result<Vec<StationEdge>, VlmError> {
    if stations.len() < 2 {
        return Err(VlmError::BadConfig {
            field: "stations",
            value: stations.len() as f64,
            reason: "a planform needs at least two span stations (root and tip)",
        });
    }
    for s in stations {
        if !(s.y_m.is_finite()
            && s.chord_m.is_finite()
            && s.x_le_m.is_finite()
            && s.z_le_m.is_finite()
            && s.ainc_deg.is_finite())
        {
            return Err(VlmError::BadConfig {
                field: "stations",
                value: f64::NAN,
                reason: "every station field must be a finite number",
            });
        }
        if s.chord_m <= 0.0 {
            return Err(VlmError::BadConfig {
                field: "stations.chord_m",
                value: s.chord_m,
                reason: "a station chord must be positive",
            });
        }
    }
    for pair in stations.windows(2) {
        if pair[1].y_m <= pair[0].y_m {
            return Err(VlmError::BadConfig {
                field: "stations.y_m",
                value: pair[1].y_m,
                reason: "span stations must be given in increasing y, one per position",
            });
        }
    }
    let half_b = 0.5 * cfg.span_m;
    let dy = cfg.span_m / cfg.n_span as f64;
    let mut edges = Vec::with_capacity(cfg.n_span + 1);
    for j in 0..=cfg.n_span {
        let y = -half_b + j as f64 * dy;
        // Clamp outside the station range: the wing has no geometry past its
        // last station, so the tip values are the honest extension.
        let (lo, hi) = if y <= stations[0].y_m {
            (0usize, 0usize)
        } else if y >= stations[stations.len() - 1].y_m {
            (stations.len() - 1, stations.len() - 1)
        } else {
            let hi = stations
                .iter()
                .position(|s| s.y_m >= y)
                .unwrap_or(stations.len() - 1);
            (hi.saturating_sub(1), hi)
        };
        let (a, b) = (stations[lo], stations[hi]);
        let t = if hi > lo {
            ((y - a.y_m) / (b.y_m - a.y_m)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let lerp = |p: f64, q: f64| p + (q - p) * t;
        edges.push(StationEdge {
            chord: lerp(a.chord_m, b.chord_m),
            x_le: lerp(a.x_le_m, b.x_le_m),
            z_le: lerp(a.z_le_m, b.z_le_m),
            ainc_rad: lerp(a.ainc_deg, b.ainc_deg).to_radians(),
        });
    }
    Ok(edges)
}

fn solve_vlm_wing_impl(
    cfg: &VlmWingConfig,
    gust: Option<&VlmGust>,
    station_incidence_rad: Option<&[f64]>,
) -> Result<VlmResult, VlmError> {
    solve_vlm_wing_impl_with(cfg, gust, station_incidence_rad, None, None, VlmHooks::none())
}

fn solve_vlm_wing_impl_with(
    cfg: &VlmWingConfig,
    gust: Option<&VlmGust>,
    station_incidence_rad: Option<&[f64]>,
    edges: Option<&[StationEdge]>,
    beta_deg: Option<f64>,
    hooks: VlmHooks<'_>,
) -> Result<VlmResult, VlmError> {
    cfg.validate()?;
    if let Some(g) = gust {
        g.validate()?;
    }
    if let Some(b) = beta_deg {
        validate_sideslip(b)?;
    }
    cfg.check_mach(VLM_PG_MACH_LIMIT)?;
    // Sideslip trigonometry. `None` is the plain solve: cos = 1, sin = 0, and
    // every expression below branches back to its original arithmetic so the
    // no-sideslip result stays bit-identical.
    let (cos_b, sin_b) = match beta_deg {
        Some(b) => {
            let r = b.to_radians();
            (r.cos(), r.sin())
        }
        None => (1.0, 0.0),
    };
    let s_ref = 0.5 * (cfg.root_chord_m + cfg.tip_chord_m) * cfg.span_m;
    let ar = cfg.span_m * cfg.span_m / s_ref;
    let mac = s_ref / cfg.span_m;

    let mut panels = Vec::with_capacity(cfg.n_span * cfg.n_chord);
    let half_b = 0.5 * cfg.span_m;
    let dy = cfg.span_m / (cfg.n_span as f64);
    // The station centres the lattice will integrate, in `span_idx` order. A
    // station hook is given exactly these, so a mod's per-station term lands on
    // the station the solver solves rather than on an interpolation of it.
    let mut station_y = vec![0.0_f64; cfg.n_span];
    let mut station_chord = vec![0.0_f64; cfg.n_span];

    for j in 0..cfg.n_span {
        let y1 = -half_b + (j as f64) * dy;
        let y2 = y1 + dy;
        let ym = 0.5 * (y1 + y2);
        // No station list is the straight tapered sheet: every leading edge at
        // x = 0, z = 0, zero section incidence, so the panels are the old ones.
        let (c1, c2, x_le_1, x_le_2, z_le_1, z_le_2) = match edges {
            Some(e) => (
                e[j].chord,
                e[j + 1].chord,
                e[j].x_le,
                e[j + 1].x_le,
                e[j].z_le,
                e[j + 1].z_le,
            ),
            None => (
                cfg.root_chord_m + (cfg.tip_chord_m - cfg.root_chord_m) * (y1.abs() / half_b),
                cfg.root_chord_m + (cfg.tip_chord_m - cfg.root_chord_m) * (y2.abs() / half_b),
                0.0,
                0.0,
                0.0,
                0.0,
            ),
        };
        let cm = 0.5 * (c1 + c2);
        station_y[j] = ym;
        station_chord[j] = cm;
        let x_le_m = 0.5 * (x_le_1 + x_le_2);
        let z_le_m = 0.5 * (z_le_1 + z_le_2);
        let dx1 = c1 / (cfg.n_chord as f64);
        let dx2 = c2 / (cfg.n_chord as f64);
        let dxm = cm / (cfg.n_chord as f64);
        for i in 0..cfg.n_chord {
            let x1 = x_le_1 + (i as f64 + 0.25) * dx1;
            let x2 = x_le_2 + (i as f64 + 0.25) * dx2;
            let xc = x_le_m + (i as f64 + 0.75) * dxm;
            panels.push(HorseshoePanel {
                a: [x1, y1, z_le_1],
                b: [x2, y2, z_le_2],
                colloc: [xc, ym, z_le_m],
                chord: cm,
                dy,
                span_idx: j,
            });
        }
    }

    let n = panels.len();
    let mut a_mat = DMatrix::<f64>::zeros(n, n);
    let h_eff = cfg
        .ground_height_m
        .map(|h| h.max(VLM_GROUND_MIN_HEIGHT_FRACTION * mac));

    for i in 0..n {
        for j in 0..n {
            let v = horseshoe_velocity(panels[i].colloc, panels[j].a, panels[j].b);
            let mut wz = v[2];
            if let Some(h) = h_eff {
                // Mirror-image horseshoe below z = -h (opposite circulation)
                let a_img = [panels[j].a[0], panels[j].a[1], -2.0 * h];
                let b_img = [panels[j].b[0], panels[j].b[1], -2.0 * h];
                let v_img = horseshoe_velocity(panels[i].colloc, a_img, b_img);
                wz -= v_img[2];
            }
            a_mat[(i, j)] = wz;
        }
    }

    let alpha = cfg.alpha_deg.to_radians();
    // What the case composed, per station, before any hook. A slice of the wrong
    // length is refused here rather than indexed: this path used to trust the
    // caller, and a short slice panicked inside the right-hand side loop.
    let base_increment: Vec<f64> = match station_incidence_rad {
        Some(inc) => {
            if inc.len() != cfg.n_span {
                return Err(VlmError::BadConfig {
                    field: "station_incidence_rad",
                    value: inc.len() as f64,
                    reason: "must carry one incidence per span station (cfg.n_span entries)",
                });
            }
            if inc.iter().any(|v| !v.is_finite()) {
                return Err(VlmError::BadConfig {
                    field: "station_incidence_rad",
                    value: f64::NAN,
                    reason: "every station incidence must be a finite angle in radians",
                });
            }
            inc.to_vec()
        }
        None => vec![0.0; cfg.n_span],
    };
    // The hook's own term, validated at the seam: the wrong number of stations or
    // a non-finite angle stops the solve instead of shearing one station.
    let hook_increment: Option<Vec<f64>> = match hooks.station_incidence {
        Some(hk) => {
            let raw = hk.increment_rad(&StationIncidencePoint {
                alpha_deg: cfg.alpha_deg,
                mach: cfg.mach,
                span_m: cfg.span_m,
                n_span: cfg.n_span,
                station_y_m: &station_y,
                station_chord_m: &station_chord,
                base_increment_rad: &base_increment,
            })?;
            require_span(hk.name(), "increment_rad", &raw, cfg.n_span)?;
            Some(raw)
        }
        None => None,
    };
    let hook_note = hooks
        .station_incidence
        .map(|hk| format!("{}: station incidence increment applied", hk.name()));

    // The right-hand side is the local normal wash at each panel, so a spanwise
    // gust gradient enters here as a per-station incidence instead of a single
    // number for the whole wing. With no gust every station gets `-sin(alpha)`,
    // which is the old right-hand side exactly (`DVector::from_element`), so the
    // no-gust answer is bit-identical.
    let rhs = {
        let mut r = DVector::<f64>::zeros(n);
        for (i, p) in panels.iter().enumerate() {
            let section = match edges {
                Some(e) => 0.5 * (e[p.span_idx].ainc_rad + e[p.span_idx + 1].ainc_rad),
                None => 0.0,
            };
            let mut local = match (gust, station_incidence_rad) {
                (Some(g), _) => alpha + g.increment_rad(p.colloc[1]),
                (None, Some(_)) => alpha + base_increment[p.span_idx],
                (None, None) => alpha,
            } + section;
            // Only added when a hook answered, so the unmodded right-hand side is
            // the expression it always was.
            if let Some(inc) = &hook_increment {
                local += inc[p.span_idx];
            }
            // The normal wash a sideslip leaves on a flat panel is
            // `-sin(local) * cos(beta)`: the flow's spanwise component is
            // parallel to the panel and does not cross it, while the
            // chord-plane normal component shrinks with cos(beta).
            r[i] = match beta_deg {
                Some(_) => -local.sin() * cos_b,
                None => -local.sin(),
            };
        }
        r
    };
    let gamma = a_mat.lu().solve(&rhs).ok_or(VlmError::SingularMatrix)?;

    // Trefftz-plane / Kutta-Joukowski force integration
    let mut total_lift = 0.0_f64;
    let mut total_drag_i = 0.0_f64;
    let mut total_moment = 0.0_f64;
    let mut total_roll = 0.0_f64;
    let mut span_gamma = vec![0.0_f64; cfg.n_span];
    let mut span_chord = vec![0.0_f64; cfg.n_span];
    let mut span_y = vec![0.0_f64; cfg.n_span];

    for (i, p) in panels.iter().enumerate() {
        let g = gamma[i];
        span_gamma[p.span_idx] += g;
        span_chord[p.span_idx] = p.chord;
        span_y[p.span_idx] = p.colloc[1];
        let mid_x = 0.5 * (p.a[0] + p.b[0]);
        // Kutta-Joukowski normal force on the bound vortex: for a panel along
        // `(dx, dy, dz)` and a freestream `(cos(beta), sin(beta), -sin(alpha)
        // cos(beta))`, the vertical force is `Gamma V (cos(beta) dy - sin(beta)
        // dx)`. The `sin(beta) dx` term is the crossflow lift on swept panel
        // edges and is what produces a rolling moment for a swept wing in
        // sideslip; at zero sideslip it is the old `d_lift` expression.
        let d_lift = match beta_deg {
            Some(_) => g * (cos_b * p.dy - sin_b * (p.b[0] - p.a[0])),
            None => g * p.dy,
        };
        total_lift += d_lift;
        total_moment += -d_lift * mid_x;
        // Spanwise lever arm for the rolling moment. A symmetric wing integrates
        // to zero; only a gradient can produce a non-zero value.
        total_roll += d_lift * p.colloc[1];
    }

    // Exact Trefftz-plane induced drag over spanwise circulation distribution.
    // With sideslip the Trefftz plane is perpendicular to the wake, so two
    // trailing lines separated by `dy` along the span are `cos(beta) * dy`
    // apart there; the downwash kernel's distances are multiplied by
    // `cos(beta)`. The projection of the body-x induced force onto the
    // freestream direction brings one `cos(beta)` back below.
    for j in 0..cfg.n_span {
        let y_mid = span_y[j];
        let mut w_trefftz = 0.0_f64;
        for (k, gamma_k) in span_gamma.iter().enumerate() {
            let y1 = -half_b + (k as f64) * dy;
            let y2 = y1 + dy;
            let (r1, r2) = match beta_deg {
                Some(_) => (cos_b * (y_mid - y1), cos_b * (y_mid - y2)),
                None => (y_mid - y1, y_mid - y2),
            };
            let mut dw = (1.0 / r1 - 1.0 / r2) / (4.0 * std::f64::consts::PI);
            if let Some(h) = h_eff {
                let d1 = r1.powi(2) + (2.0 * h).powi(2);
                let d2 = r2.powi(2) + (2.0 * h).powi(2);
                dw -= (r1 / d1 - r2 / d2) / (4.0 * std::f64::consts::PI);
            }
            w_trefftz += gamma_k * dw;
        }
        total_drag_i += span_gamma[j] * w_trefftz * dy;
    }

    // `check_mach` guarantees this is a real square root.
    let beta = (1.0 - cfg.mach * cfg.mach).sqrt();
    let mut cl = 2.0 * total_lift / (s_ref * beta);
    // Separation knock in extreme ground proximity (Step 4 Kirchhoff limit).
    if let Some(h) = cfg.ground_height_m {
        if h < VLM_GROUND_MIN_HEIGHT_FRACTION * mac {
            cl *= VLM_GROUND_LIFT_FACTOR;
        }
    }
    let cdi = match beta_deg {
        Some(_) => (2.0 * total_drag_i * cos_b / s_ref).max(VLM_CDI_MIN),
        None => (2.0 * total_drag_i / s_ref).max(VLM_CDI_MIN),
    };
    let cm_le = 2.0 * total_moment / (s_ref * mac * beta);

    let spanwise_cl = span_gamma
        .iter()
        .zip(span_chord.iter())
        .map(|(&g, &c)| match beta_deg {
            Some(_) => 2.0 * g * cos_b / (c * beta),
            None => 2.0 * g / (c * beta),
        })
        .collect();

    Ok(VlmResult {
        aspect_ratio: ar,
        s_ref_m2: s_ref,
        cl,
        cdi,
        cm_le,
        spanwise_y: span_y,
        spanwise_cl,
        ground_effect_active: cfg.ground_height_m.is_some(),
        roll_moment_coeff: (gust.is_some()
            || station_incidence_rad.is_some()
            || beta_deg.is_some())
        .then_some(2.0 * total_roll / (s_ref * cfg.span_m * beta)),
        sideslip_deg: beta_deg,
        hook_note,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViscousVlmResult {
    pub inviscid: VlmResult,
    pub cl_compressible: f64,
    pub cd_profile: f64,
    pub cd_wave: f64,
    pub cd_total: f64,
    pub lift_to_drag: f64,
}

/// Phase P4d (S5): Viscous-coupled + compressible VLM wing solver.
///
/// Combines 3D horseshoe VLM induced drag with Prandtl-Glauert / Karman-Tsien
/// compressibility scaling, strip-theory viscous profile drag (Hoerner form factor
/// + parabolic lift-dependent viscous polar), and Lock-Korn wave-drag rise above `M_dd`.
pub fn solve_vlm_viscous_wing(
    cfg: &VlmWingConfig,
    reynolds: f64,
    thickness_ratio: f64,
) -> Result<ViscousVlmResult, VlmError> {
    cfg.validate()?;
    cfg.check_mach(VLM_KORN_MACH_LIMIT)?;
    if reynolds <= 0.0 || !reynolds.is_finite() {
        return Err(VlmError::BadConfig {
            field: "reynolds",
            value: reynolds,
            reason: "must be positive and finite; the profile drag needs a Reynolds number",
        });
    }
    let (tc_lo, tc_hi) = VLM_THICKNESS_BAND;
    if thickness_ratio < tc_lo || thickness_ratio > tc_hi || !thickness_ratio.is_finite() {
        return Err(VlmError::BadConfig {
            field: "thickness_ratio",
            value: thickness_ratio,
            reason: "outside the 0.04..0.25 band the Hoerner form factor is built for",
        });
    }

    // The lattice itself does not change with Mach in this linear method; only
    // the pressure-to-force relation does. Solve it incompressibly and apply
    // the Karman-Tsien correction once, below. Calling `solve_vlm_wing` at the
    // caller's Mach applied Prandtl-Glauert inside it *and* the KT factor here,
    // so a Mach 0.5 request was compressibility-corrected twice: 23.9% lift
    // rise instead of the 7.2% the single KT factor gives.
    let incompressible = VlmWingConfig {
        mach: 0.0,
        ..*cfg
    };
    let inviscid = solve_vlm_wing(&incompressible)?;
    let mach = cfg.mach;
    let beta = (1.0 - mach * mach).sqrt();
    // Karman-Tsien compressibility correction factor on lift
    let cl_comp = inviscid.cl / (beta + 0.5 * mach * mach / (1.0 + beta));

    // Strip-theory profile drag integrated across spanwise sections
    let re = reynolds;
    let cf_turb = 0.074 / re.powf(0.2);
    let tc = thickness_ratio;
    let form_factor = 1.0 + 2.0 * tc + 60.0 * tc.powi(4);
    let cd0_section = 2.0 * cf_turb * form_factor;

    let mut cd_prof_sum = 0.0_f64;
    // `cfg.n_span >= 2` is guaranteed by `validate`, so this is never empty.
    let n_span = inviscid.spanwise_cl.len();
    for &cl_s in &inviscid.spanwise_cl {
        cd_prof_sum += cd0_section + 0.008 * cl_s * cl_s;
    }
    let cd_profile = cd_prof_sum / (n_span as f64);

    let m_dd = (0.87 - 0.5 * tc - 0.10 * cl_comp.abs()).max(VLM_M_DD_MIN);
    let cd_wave = if mach > m_dd {
        LOCK_KORN_WAVE_COEFF * (mach - m_dd).powi(4)
    } else {
        0.0
    };
    let cd_total = inviscid.cdi + cd_profile + cd_wave;
    let lift_to_drag = if cd_total > 1e-9 {
        cl_comp / cd_total
    } else {
        0.0
    };

    Ok(ViscousVlmResult {
        inviscid,
        cl_compressible: cl_comp,
        cd_profile,
        cd_wave,
        cd_total,
        lift_to_drag,
    })
}

/// Pitching-moment and lift slopes from the lattice, by central difference.
///
/// Two polars and a hand subtraction was the only way to get these, which made
/// the step a hidden choice: a coarse difference is dominated by the nonlinear
/// term, a fine one by round-off, and neither was recorded. Here the step is an
/// input, it is echoed in the result, and a zero step is refused by name.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StabilityDerivatives {
    /// `dCL/dalpha`, per radian.
    pub dcl_dalpha_per_rad: f64,
    /// `dCm/dalpha`, per radian, about the leading edge.
    pub dcm_dalpha_per_rad: f64,
    /// The step actually used, degrees.
    pub step_deg: f64,
    /// The angle the differences were taken about, degrees.
    pub alpha_deg: f64,
    /// `dCL/dq`. `None`: this lattice has no pitch-rate term, so the number
    /// does not exist here and inventing one would be a fabricated derivative.
    pub dcl_dq: Option<f64>,
    pub note: String,
}

/// Central-difference stability derivatives about `cfg.alpha_deg`.
///
/// `step_deg` must be finite and non-zero; it is refused rather than replaced,
/// because a substituted step would make two runs impossible to compare.
pub fn stability_derivatives(
    cfg: &VlmWingConfig,
    step_deg: f64,
) -> Result<StabilityDerivatives, VlmError> {
    if !step_deg.is_finite() || step_deg == 0.0 {
        return Err(VlmError::BadConfig {
            field: "step_deg",
            value: step_deg,
            reason: "a central difference needs a finite non-zero step; pass e.g. 1.0 deg",
        });
    }
    let mut plus = *cfg;
    plus.alpha_deg = cfg.alpha_deg + step_deg;
    let mut minus = *cfg;
    minus.alpha_deg = cfg.alpha_deg - step_deg;
    let p = solve_vlm_wing(&plus)?;
    let m = solve_vlm_wing(&minus)?;
    let two_h = (2.0 * step_deg).to_radians();
    Ok(StabilityDerivatives {
        dcl_dalpha_per_rad: (p.cl - m.cl) / two_h,
        dcm_dalpha_per_rad: (p.cm_le - m.cm_le) / two_h,
        step_deg,
        alpha_deg: cfg.alpha_deg,
        dcl_dq: None,
        note: "central difference on the VLM; dCL/dq is not reported because the                lattice has no pitch-rate (q) term"
            .to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vlm_induced_drag_matches_lifting_line_within_5pct() {
        let cfg = VlmWingConfig {
            span_m: 6.0,
            root_chord_m: 1.0,
            tip_chord_m: 1.0,
            n_span: 24,
            n_chord: 4,
            alpha_deg: 5.0,
            mach: 0.0,
            ground_height_m: None,
        };
        let res = solve_vlm_wing(&cfg).unwrap();
        let cdi_ll = res.cl * res.cl / (std::f64::consts::PI * res.aspect_ratio * 0.98);
        let rel_err = (res.cdi - cdi_ll).abs() / cdi_ll;
        assert!(
            rel_err < 0.05,
            "VLM CDi={:.5} vs Lifting-Line={:.5} (err={:.2}%)",
            res.cdi,
            cdi_ll,
            rel_err * 100.0
        );
    }

    #[test]
    fn ground_effect_increases_lift_and_reduces_induced_drag() {
        let free = solve_vlm_wing(&VlmWingConfig::default()).unwrap();
        let ge = solve_vlm_wing(&VlmWingConfig {
            ground_height_m: Some(1.2), // h/b = 0.2
            ..Default::default()
        })
        .unwrap();
        assert!(ge.cl > free.cl * 1.08, "GE Cl={} vs free Cl={}", ge.cl, free.cl);
        assert!(ge.cdi < free.cdi, "GE CDi={} vs free CDi={}", ge.cdi, free.cdi);
    }

    /// A zero-amplitude gust is still air. It must reproduce the plain solve
    /// exactly, not approximately: the right-hand side becomes `-sin(alpha)` on
    /// every station, which is what `DVector::from_element` produced, so any
    /// difference would mean the perturbation path is not neutral.
    #[test]
    fn a_zero_amplitude_gust_is_still_air() {
        let cfg = VlmWingConfig::default();
        let plain = solve_vlm_wing(&cfg).unwrap();
        let still = solve_vlm_wing_with_gust(&cfg, &VlmGust::default()).unwrap();

        assert_eq!(
            plain.cl.to_bits(),
            still.cl.to_bits(),
            "a zero-amplitude gust changed CL: {} vs {}",
            plain.cl,
            still.cl
        );
        assert_eq!(plain.cdi.to_bits(), still.cdi.to_bits(), "CDi moved");
        assert_eq!(plain.cm_le.to_bits(), still.cm_le.to_bits(), "Cm moved");
        for (a, b) in plain.spanwise_cl.iter().zip(still.spanwise_cl.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "a station moved");
        }

        // No gust and a still gust both report "no measurement taken". A measured
        // zero on a symmetric wing is a coincidence of the geometry, and reporting
        // it as a number would hide that nothing was asked.
        assert_eq!(plain.roll_moment_coeff, None);
        // Still air over a symmetric wing is the one case that *is* a real
        // measurement of zero: the loading is symmetric, so the lever-arm
        // integral cancels. What is left is the summation's own roundoff.
        let still_roll = still
            .roll_moment_coeff
            .expect("a gust is a measurement, even a still one");
        assert!(
            still_roll.abs() < 1.0e-12,
            "still air over a symmetric wing must not roll it, got {still_roll}"
        );
    }

    /// A gradient along the span is what rolls an aircraft. One tip sees up-wash
    /// and the other down-wash, so the spanwise loading becomes antisymmetric and
    /// the rolling moment is non-zero — the effect a uniform-incidence solver
    /// cannot produce at any angle of attack.
    #[test]
    fn a_spanwise_gust_gradient_rolls_the_wing() {
        let cfg = VlmWingConfig {
            span_m: 6.0,
            ..Default::default()
        };
        let plain = solve_vlm_wing(&cfg).unwrap();

        // A shear layer: one tip up, the other down, monotone across the span.
        // `cos(k y - 90 deg)` is `sin(k y)`, which is odd in y, so the increment
        // is exactly antisymmetric about the centreline.
        let mut gust = VlmGust {
            amplitude_deg: 2.0,
            wavelength_m: 4.0 * cfg.span_m,
            phase_deg: -90.0,
        };
        let sheared = solve_vlm_wing_with_gust(&cfg, &gust).unwrap();

        let roll = sheared
            .roll_moment_coeff
            .expect("a gust must report a rolling moment");
        assert!(
            roll.abs() > 1.0e-3,
            "a 2 deg tip-to-tip gradient must roll the wing, got {roll}"
        );

        // The loading is no longer symmetric: the two tips must differ, and by
        // markedly more than the plain solve's own tip difference (which is
        // roundoff on a rectangular wing).
        let n = sheared.spanwise_cl.len();
        let plain_tip_gap = (plain.spanwise_cl[n - 1] - plain.spanwise_cl[0]).abs();
        let gust_tip_gap = (sheared.spanwise_cl[n - 1] - sheared.spanwise_cl[0]).abs();
        assert!(
            gust_tip_gap > 0.05,
            "the spanwise CL must respond to the gradient, tip gap {gust_tip_gap}"
        );
        assert!(
            gust_tip_gap > plain_tip_gap + 0.05,
            "the gust must add a real asymmetry: {gust_tip_gap} vs {plain_tip_gap}"
        );

        // Flipping the gradient must flip the roll. The lattice is linear in the
        // wash, so the magnitudes stay within a few percent of each other.
        gust.phase_deg = 90.0;
        let flipped = solve_vlm_wing_with_gust(&cfg, &gust).unwrap();
        let roll_flipped = flipped.roll_moment_coeff.expect("reported");
        assert!(
            roll * roll_flipped < 0.0,
            "reversing the gradient must reverse the roll: {roll} vs {roll_flipped}"
        );
        assert!(
            (roll + roll_flipped).abs() < 0.1 * roll.abs(),
            "the two directions must be near mirror images: {roll} vs {roll_flipped}"
        );
    }

    /// A gust that is not a gust is refused, naming the field. A zero wavelength
    /// is a division by nothing and a non-finite amplitude is not an angle; both
    /// used to be the kind of input a solver turns into a confident coefficient.
    #[test]
    fn a_gust_the_lattice_cannot_model_is_refused_by_name() {
        let cfg = VlmWingConfig::default();
        let cases = [
            (
                VlmGust {
                    wavelength_m: 0.0,
                    ..Default::default()
                },
                "gust.wavelength_m",
            ),
            (
                VlmGust {
                    wavelength_m: -3.0,
                    ..Default::default()
                },
                "gust.wavelength_m",
            ),
            (
                VlmGust {
                    wavelength_m: f64::NAN,
                    ..Default::default()
                },
                "gust.wavelength_m",
            ),
            (
                VlmGust {
                    amplitude_deg: f64::INFINITY,
                    ..Default::default()
                },
                "gust.amplitude_deg",
            ),
            (
                VlmGust {
                    phase_deg: f64::NAN,
                    ..Default::default()
                },
                "gust.phase_deg",
            ),
            // Past static stall the attached-flow lattice has no answer to give.
            (
                VlmGust {
                    amplitude_deg: 45.0,
                    ..Default::default()
                },
                "gust.amplitude_deg",
            ),
        ];
        for (gust, want) in cases {
            match solve_vlm_wing_with_gust(&cfg, &gust) {
                Err(VlmError::BadConfig { field, .. }) => assert_eq!(
                    field, want,
                    "gust {gust:?} was refused under the wrong name"
                ),
                Err(other) => panic!("gust {gust:?} gave {other:?}, wanted BadConfig"),
                Ok(_) => panic!("gust {gust:?} was solved instead of refused"),
            }
        }
    }

    /// `VlmWingConfig` is a public struct with no constructor, so every field
    /// is the caller's. The old code clamped Mach (`clamp(0.0, 0.7)` inviscid,
    /// `clamp(0.0, 0.88)` viscous), floored Reynolds at `1e4`, clamped the
    /// thickness ratio to `0.04..0.25` and moved a zero ground height onto
    /// `0.05 * MAC`. Each one reported a number for an input the caller did not
    /// supply.
    #[test]
    fn a_config_the_method_cannot_use_is_refused_not_clamped() {
        let err = solve_vlm_wing(&VlmWingConfig {
            mach: 0.95,
            ..Default::default()
        })
        .expect_err("Mach 0.95 is outside Prandtl-Glauert");
        assert!(err.to_string().contains("Mach"), "{err}");
        assert!(err.to_string().contains("0.7"), "{err}");

        // 0.7 is inside the inviscid band but outside the viscous one is not
        // the case: 0.75 is above both. 0.85 is above PG and inside Lock-Korn.
        let err = solve_vlm_wing(&VlmWingConfig {
            mach: 0.85,
            ..Default::default()
        })
        .expect_err("0.85 is above the inviscid limit");
        assert!(err.to_string().contains("Mach"), "{err}");
        solve_vlm_viscous_wing(
            &VlmWingConfig {
                mach: 0.85,
                ..Default::default()
            },
            3.0e6,
            0.12,
        )
        .expect("0.85 is inside the Lock-Korn band");

        // A zero ground height is a singular mirror plane, not "5% of MAC".
        let err = solve_vlm_wing(&VlmWingConfig {
            ground_height_m: Some(0.0),
            ..Default::default()
        })
        .expect_err("a zero ground height must be refused");
        assert!(err.to_string().contains("ground_height_m"), "{err}");

        // Reynolds and thickness are the caller's numbers.
        let err = solve_vlm_viscous_wing(&VlmWingConfig::default(), 0.0, 0.12)
            .expect_err("a zero Reynolds number has no profile drag");
        assert!(err.to_string().contains("reynolds"), "{err}");
        let err = solve_vlm_viscous_wing(&VlmWingConfig::default(), 1.0e5, 0.02)
            .expect_err("a 2% thickness ratio is outside the form-factor band");
        assert!(err.to_string().contains("thickness_ratio"), "{err}");
        // A 400 Reynolds number is used as given, not raised to 1e4.
        let low_re = solve_vlm_viscous_wing(&VlmWingConfig::default(), 400.0, 0.12)
            .expect("a low Reynolds number is still a Reynolds number");
        let high_re = solve_vlm_viscous_wing(&VlmWingConfig::default(), 3.0e6, 0.12)
            .expect("high Reynolds number");
        assert!(
            low_re.cd_profile > high_re.cd_profile * 2.0,
            "cf = 0.074/Re^0.2 must make 400 far draggier than 3e6: {} vs {}",
            low_re.cd_profile,
            high_re.cd_profile
        );
    }

    /// Compressibility was applied twice: Prandtl-Glauert inside
    /// `solve_vlm_wing` and Karman-Tsien again in the viscous solver.
    #[test]
    fn compressibility_is_applied_exactly_once() {
        let m = 0.5_f64;
        let base = solve_vlm_viscous_wing(
            &VlmWingConfig {
                mach: 0.0,
                ..Default::default()
            },
            3.0e6,
            0.12,
        )
        .expect("incompressible solve");
        let at_m = solve_vlm_viscous_wing(
            &VlmWingConfig {
                mach: m,
                ..Default::default()
            },
            3.0e6,
            0.12,
        )
        .expect("Mach 0.5 solve");

        let beta = (1.0 - m * m).sqrt();
        let kt = 1.0 / (beta + 0.5 * m * m / (1.0 + beta));
        let ratio = at_m.cl_compressible / base.cl_compressible;
        assert!(
            (ratio - kt).abs() < 1e-9,
            "lift ratio {ratio} must equal the single Karman-Tsien factor {kt}"
        );
        // The reported `inviscid` result is the incompressible lattice, so the
        // correction is measurable against something rather than against itself.
        assert!(
            (at_m.inviscid.cl - base.inviscid.cl).abs() < 1e-12,
            "the lattice must not change with Mach: {} vs {}",
            at_m.inviscid.cl,
            base.inviscid.cl
        );
    }

    #[test]
    fn vlm_s5_compressibility_and_viscous_drag() {
        let base = solve_vlm_viscous_wing(
            &VlmWingConfig {
                mach: 0.0,
                ..Default::default()
            },
            3.0e6,
            0.12,
        )
        .unwrap();
        let m05 = solve_vlm_viscous_wing(
            &VlmWingConfig {
                mach: 0.5,
                ..Default::default()
            },
            3.0e6,
            0.12,
        )
        .unwrap();
        assert!(m05.cl_compressible > base.cl_compressible * 1.05);
        assert!(base.cd_profile > 0.004 && base.cd_total > base.inviscid.cdi);
        assert!(base.lift_to_drag > 10.0 && base.lift_to_drag < 40.0);
    }

    /// The stations a scene's angles produce are the geometry the display draws.
    ///
    /// `main::display_wing` places `(u*c + |z|*tan(sweep), v*c + |z|*tan(dihedral), z)`
    /// and `stations_from_planform` must agree, or the view is a rendering of a
    /// wing the lattice did not solve. Three stations cover a linear taper and a
    /// linear sweep; the tip is at `+-b/2`.
    #[test]
    fn the_planform_stations_are_the_drawn_planform() {
        let (span, root, tip, sweep, dihedral) = (10.0, 1.5, 1.0, 20.0, 6.0);
        let stations = stations_from_planform(span, root, tip, sweep, dihedral);
        assert_eq!(stations.len(), 3);
        let half_b = 0.5 * span;
        let tan_sweep = sweep.to_radians().tan();
        let tan_dihedral = dihedral.to_radians().tan();

        // Root, then the two tips, strictly increasing (the interpolator refuses
        // anything else).
        assert!((stations[0].y_m + half_b).abs() < 1e-12);
        assert!(stations[1].y_m.abs() < 1e-12);
        assert!((stations[2].y_m - half_b).abs() < 1e-12);

        // Chord is the linear taper the display scales its section by.
        assert!((stations[1].chord_m - root).abs() < 1e-12);
        assert!((stations[0].chord_m - tip).abs() < 1e-12);
        assert!((stations[2].chord_m - tip).abs() < 1e-12);

        for s in &stations {
            // Both semispans shear the same way: a swept wing is one straight
            // leading edge, not a chevron. `y * tan_sweep` would put the left
            // tip forward by as much as the right tip is aft, which is a
            // diamond the display drew too until this gate caught it.
            assert!(
                (s.x_le_m - s.y_m.abs() * tan_sweep).abs() < 1e-12,
                "sweep: {s:?}"
            );
            assert!(
                (s.z_le_m - s.y_m.abs() * tan_dihedral).abs() < 1e-12,
                "dihedral: {s:?}"
            );
            assert_eq!(s.ainc_deg, 0.0, "a straight wing has no twist");
        }
        // Both tips are aft by half-span * tan(sweep) and up by half-span *
        // tan(dihedral), the same offsets the display's test asserts.
        assert!((stations[2].x_le_m - half_b * tan_sweep).abs() < 1e-12);
        assert!((stations[0].x_le_m - half_b * tan_sweep).abs() < 1e-12);
        assert!((stations[2].z_le_m - half_b * tan_dihedral).abs() < 1e-12);
        assert!((stations[0].z_le_m - half_b * tan_dihedral).abs() < 1e-12);
    }

    /// The preflight bands are the solver's bands.
    ///
    /// `blackbird-core` cannot depend on this crate, so the two constants are
    /// written twice. They must not drift: a scene the validator admits and the
    /// solver refuses is exactly the disagreement `preflight` exists to prevent.
    #[test]
    fn the_preflight_bands_are_the_solver_bands() {
        assert_eq!(
            blackbird_core::preflight::WING_SWEEP_BAND_DEG,
            VLM_SWEEP_BAND_DEG
        );
        assert_eq!(
            blackbird_core::preflight::WING_DIHEDRAL_BAND_DEG,
            VLM_DIHEDRAL_BAND_DEG
        );
        assert_eq!(
            blackbird_core::preflight::WING_SIDESLIP_BAND_DEG,
            VLM_SIDESLIP_BAND_DEG
        );
    }

    /// A 30 degree swept wing must lose lift slope against the unswept wing at
    /// the same aspect ratio. Before the station lattice both were the same
    /// solve, because the sweep was parsed and then thrown away.
    #[test]
    fn a_swept_wing_loses_lift_slope_against_the_unswept_one() {
        let cfg = VlmWingConfig {
            span_m: 6.0,
            root_chord_m: 1.0,
            tip_chord_m: 1.0,
            n_span: 24,
            n_chord: 4,
            alpha_deg: 4.0,
            mach: 0.0,
            ground_height_m: None,
        };
        let unswept = solve_vlm_wing(&cfg).unwrap();
        let sweep_rad = 30.0_f64.to_radians();
        let half_b = 0.5 * cfg.span_m;
        // A sheared rectangular wing: every station's leading edge sits aft by
        // |y| * tan(30 deg), the chord is unchanged.
        let stations: Vec<VlmStation> = (0..=8)
            .map(|k| {
                let y = -half_b + cfg.span_m * k as f64 / 8.0;
                VlmStation {
                    y_m: y,
                    chord_m: 1.0,
                    x_le_m: y.abs() * sweep_rad.tan(),
                    z_le_m: 0.0,
                    ainc_deg: 0.0,
                }
            })
            .collect();
        let swept = solve_vlm_wing_with_stations(&cfg, &stations, None).unwrap();
        let slope_unswept = unswept.cl / cfg.alpha_deg;
        let slope_swept = swept.cl / cfg.alpha_deg;
        println!(
            "swept wing: cl_unswept={:.5} cl_swept={:.5} lift slope {:.5} -> {:.5} ({:.1}%)",
            unswept.cl,
            swept.cl,
            slope_unswept,
            slope_swept,
            100.0 * (slope_swept - slope_unswept) / slope_unswept
        );
        assert!(
            slope_swept < slope_unswept * 0.95,
            "30 deg sweep must measurably cut lift slope: {slope_swept} vs {slope_unswept}"
        );
    }

    /// The sweep the lattice solves is the sweep swept-wing theory predicts.
    ///
    /// "A swept wing loses some lift" is too weak a gate: it passes for a wing
    /// with half the sweep it claims, which is what the chevron did - the signed
    /// shear put one tip forward, so each semispan only carried half the
    /// intended sweep and the loss came out at 9.8 % where a high-aspect-ratio
    /// 30 deg wing should lose about `1 - cos(30) = 13.4 %`.
    ///
    /// The classic result is an infinite-span strip-theory limit, so the gate
    /// refines aspect ratio toward it and asks the measured loss to *converge*
    /// upward, not to equal 13.4 % at some chosen AR. `RANS`-style grid studies
    /// in this repo converge the other way (h to zero); here it is AR to
    /// infinity, and a swept-wing lattice that ignores sweep cannot show the
    /// trend at all.
    #[test]
    fn a_swept_wing_converges_on_the_strip_theory_lift_loss() {
        let sweep_deg = 30.0_f64;
        let expected = 1.0 - sweep_deg.to_radians().cos();
        let mut measured: Vec<(f64, f64)> = Vec::new();
        for (span, chord, n_span) in [(6.0, 1.0, 24), (12.0, 1.0, 40), (40.0, 1.0, 80)] {
            let cfg = VlmWingConfig {
                span_m: span,
                root_chord_m: chord,
                tip_chord_m: chord,
                n_span,
                n_chord: 4,
                alpha_deg: 4.0,
                mach: 0.0,
                ground_height_m: None,
            };
            let unswept = solve_vlm_wing(&cfg).unwrap();
            let stations = stations_from_planform(span, chord, chord, sweep_deg, 0.0);
            let swept = solve_vlm_wing_with_stations(&cfg, &stations, None).unwrap();
            let ar = span * span / (span * chord);
            let loss = 1.0 - swept.cl / unswept.cl;
            measured.push((ar, loss));
            println!(
                "AR {ar:5.1} (n_span {n_span:2}): cl {:.5} -> {:.5}, loss {:5.2} %",
                unswept.cl,
                swept.cl,
                100.0 * loss
            );
        }
        // Every aspect ratio loses lift: a sweep that does nothing is not solved.
        for (ar, loss) in &measured {
            assert!(
                *loss > 0.03,
                "AR {ar} lost only {:.2} % of its lift to 30 deg of sweep",
                100.0 * loss
            );
        }
        // Monotone toward the strip-theory limit, and the high-AR case is close
        // to it. A model with half the sweep would sit near half the limit at
        // every AR and fail the last assertion.
        assert!(
            measured[0].1 < measured[1].1 && measured[1].1 < measured[2].1,
            "the lift loss must grow with aspect ratio: {measured:?}"
        );
        let (ar_hi, loss_hi) = measured[2];
        assert!(
            (loss_hi - expected).abs() < 0.02,
            "at AR {ar_hi} the loss is {:.2} %, strip theory says {:.2} %",
            100.0 * loss_hi,
            100.0 * expected
        );
        // ...and the finite wing loses less than the infinite one, which is why
        // a trainer's sweep is worth less than `1 - cos(Lambda)` suggests.
        assert!(
            measured[0].1 < expected,
            "the AR {} case lost {:.2} %, more than the strip limit {:.2} %",
            measured[0].0,
            100.0 * measured[0].1,
            100.0 * expected
        );
    }

    /// Dihedral changes the induced field. The gate asked for a non-zero rolling
    /// moment at zero yaw, which a *symmetric* dihedral cannot produce: the flow
    /// and the wing are both mirror images, so the roll must integrate to zero.
    /// This measures that, and the lift change the geometry does produce.
    #[test]
    fn dihedral_reports_its_measured_roll_and_lift() {
        let cfg = VlmWingConfig {
            span_m: 6.0,
            root_chord_m: 1.0,
            tip_chord_m: 1.0,
            n_span: 24,
            n_chord: 4,
            alpha_deg: 4.0,
            mach: 0.0,
            ground_height_m: None,
        };
        let flat = solve_vlm_wing(&cfg).unwrap();
        let half_b = 0.5 * cfg.span_m;
        let dihedral_rad = 6.0_f64.to_radians();
        let stations: Vec<VlmStation> = (0..=8)
            .map(|k| {
                let y = -half_b + cfg.span_m * k as f64 / 8.0;
                VlmStation {
                    y_m: y,
                    chord_m: 1.0,
                    x_le_m: 0.0,
                    z_le_m: y.abs() * dihedral_rad.tan(),
                    ainc_deg: 0.0,
                }
            })
            .collect();
        let raised = solve_vlm_wing_with_stations(&cfg, &stations, None).unwrap();
        let roll = raised.roll_moment_coeff.unwrap_or(0.0);
        println!(
            "dihedral: cl_flat={:.5} cl_raised={:.5} roll={:.3e}",
            flat.cl, raised.cl, roll
        );
        // Symmetry: no yaw, no asymmetric geometry, no rolling moment.
        assert!(
            roll.abs() < 1.0e-9,
            "a symmetric dihedral cannot roll a wing at zero yaw, got {roll}"
        );
        // The raised wing is a different induced-flow problem, so the lift is
        // allowed to differ; it must not be the same solve.
        assert!(
            (raised.cl - flat.cl).abs() > 1.0e-9,
            "dihedral was solved as the flat wing"
        );
    }

    /// Item 6 gate: the central difference recovers the lattice's own slope, it
    /// is checked against the closed-form finite-wing value, a symmetric wing
    /// gives a nose-down pitch slope, and a zero step is refused by name.
    #[test]
    fn stability_derivatives_are_measured_and_a_zero_step_is_refused() {
        let cfg = VlmWingConfig {
            span_m: 6.0,
            root_chord_m: 1.0,
            tip_chord_m: 1.0,
            n_span: 24,
            n_chord: 4,
            alpha_deg: 4.0,
            mach: 0.0,
            ground_height_m: None,
        };
        let d = stability_derivatives(&cfg, 0.5).unwrap();
        println!(
            "derivatives at alpha {}: dCL/da {:.6} /rad, dCm/da {:.6} /rad, step {} deg",
            d.alpha_deg, d.dcl_dalpha_per_rad, d.dcm_dalpha_per_rad, d.step_deg
        );

        // The lattice slope at alpha = 0, one sided and independent of the step.
        let mut a = cfg;
        a.alpha_deg = 0.0;
        let mut b = cfg;
        b.alpha_deg = 1.0;
        let cl0 = solve_vlm_wing(&a).unwrap().cl;
        let cl1 = solve_vlm_wing(&b).unwrap().cl;
        let slope = (cl1 - cl0) / 1.0_f64.to_radians();
        let rel = (d.dcl_dalpha_per_rad - slope).abs() / slope;
        println!("central {:.6} vs one-sided {slope:.6}: {:.3}%", d.dcl_dalpha_per_rad, 100.0 * rel);
        assert!(rel < 0.01, "dCL/dalpha differs from the lattice slope by {:.3}%", 100.0 * rel);

        let aspect = cfg.span_m / ((cfg.root_chord_m + cfg.tip_chord_m) * 0.5);
        let a0 = 2.0 * std::f64::consts::PI;
        let closed = a0 / (1.0 + a0 / (std::f64::consts::PI * aspect));
        println!("closed form a = {closed:.6} per rad");
        assert!(
            (d.dcl_dalpha_per_rad - closed).abs() / closed < 0.10,
            "dCL/dalpha {:.6} vs closed form {closed:.6}",
            d.dcl_dalpha_per_rad
        );

        // A symmetric wing at zero yaw pitches nose-down as alpha rises.
        assert!(
            d.dcm_dalpha_per_rad < 0.0,
            "a symmetric wing must have dCm/dalpha < 0, got {}",
            d.dcm_dalpha_per_rad
        );
        assert!(d.dcl_dq.is_none(), "the lattice has no pitch rate; dCL/dq must be absent");

        match stability_derivatives(&cfg, 0.0) {
            Err(VlmError::BadConfig { field, .. }) => assert_eq!(field, "step_deg"),
            other => panic!("a zero step must be refused by name, got {other:?}"),
        }
    }
}

/// Sub-solver hooks: the seam `blackbird-ext-host` reaches through a
/// `solver_closure` capability.
#[cfg(test)]
mod hook_tests {
    use super::*;
    use crate::solver_closure::StationIncidenceHook;

    const HOOK: &str = "test.vlm";

    fn cfg() -> VlmWingConfig {
        VlmWingConfig::default()
    }

    fn json(r: &VlmResult) -> String {
        serde_json::to_string(r).expect("a VLM result serializes")
    }

    /// A constant increment over the whole span.
    struct Constant(f64);

    impl StationIncidenceHook for Constant {
        fn name(&self) -> &str {
            HOOK
        }
        fn increment_rad(&self, p: &StationIncidencePoint<'_>) -> Result<Vec<f64>, HookError> {
            assert_eq!(p.station_y_m.len(), p.n_span);
            assert_eq!(p.station_chord_m.len(), p.n_span);
            assert_eq!(p.base_increment_rad.len(), p.n_span);
            Ok(vec![self.0; p.n_span])
        }
    }

    /// A spanwise linear term, so the answer is not a uniform-incidence answer.
    struct Linear;

    impl StationIncidenceHook for Linear {
        fn name(&self) -> &str {
            HOOK
        }
        fn increment_rad(&self, p: &StationIncidencePoint<'_>) -> Result<Vec<f64>, HookError> {
            Ok(p.station_y_m
                .iter()
                .map(|y| 0.01 * y / (0.5 * p.span_m))
                .collect())
        }
    }

    struct WrongLength;

    impl StationIncidenceHook for WrongLength {
        fn name(&self) -> &str {
            "test.wrong-length"
        }
        fn increment_rad(&self, _p: &StationIncidencePoint<'_>) -> Result<Vec<f64>, HookError> {
            Ok(vec![0.0; 2])
        }
    }

    struct NanStation;

    impl StationIncidenceHook for NanStation {
        fn name(&self) -> &str {
            "test.nan"
        }
        fn increment_rad(&self, p: &StationIncidencePoint<'_>) -> Result<Vec<f64>, HookError> {
            let mut v = vec![0.0; p.n_span];
            v[p.n_span / 2] = f64::NAN;
            Ok(v)
        }
    }

    struct Refuses;

    impl StationIncidenceHook for Refuses {
        fn name(&self) -> &str {
            "test.refuses"
        }
        fn increment_rad(&self, _p: &StationIncidencePoint<'_>) -> Result<Vec<f64>, HookError> {
            Err(HookError::refused("test.refuses", "no shear model for this Mach"))
        }
    }

    /// Records what the solver composed before the hook ran.
    struct RecordsBase(std::cell::Cell<f64>);

    impl StationIncidenceHook for RecordsBase {
        fn name(&self) -> &str {
            HOOK
        }
        fn increment_rad(&self, p: &StationIncidencePoint<'_>) -> Result<Vec<f64>, HookError> {
            self.0.set(p.base_increment_rad.iter().sum());
            Ok(vec![0.0; p.n_span])
        }
    }

    #[test]
    fn no_hooks_is_the_old_lattice_bit_for_bit() {
        let c = cfg();
        let old = solve_vlm_wing(&c).unwrap();
        let new = solve_vlm_wing_with_hooks(&c, &VlmHooks::none()).unwrap();
        assert_eq!(json(&old), json(&new));

        let stations = stations_from_planform(6.0, 1.0, 0.6, 20.0, 3.0);
        let old = solve_vlm_wing_with_stations(&c, &stations, None).unwrap();
        let new =
            solve_vlm_wing_with_stations_and_hooks(&c, &stations, None, &VlmHooks::none())
                .unwrap();
        assert_eq!(json(&old), json(&new));
    }

    /// A hook that answers all zeros must be the unmodded answer exactly: it is
    /// a `+ 0.0` on the right-hand side, not a re-derivation.
    #[test]
    fn a_zero_increment_hook_is_still_the_unmodded_answer() {
        let c = cfg();
        let base = solve_vlm_wing(&c).unwrap();
        let mut hooked = solve_vlm_wing_with_hooks(
            &c,
            &VlmHooks {
                station_incidence: Some(&Constant(0.0)),
            },
        )
        .unwrap();
        assert!(
            hooked.hook_note.is_some(),
            "a hook that ran must say so even when it changed nothing"
        );
        hooked.hook_note = None;
        assert_eq!(
            json(&base),
            json(&hooked),
            "a zero increment is a `+ 0.0` on the right-hand side, not a new solve"
        );
    }

    #[test]
    fn a_station_increment_lowers_the_lift_and_notes_itself() {
        let c = cfg();
        let base = solve_vlm_wing(&c).unwrap();
        assert!(base.hook_note.is_none());
        let two_deg = 2.0_f64.to_radians();
        let hooked = solve_vlm_wing_with_hooks(
            &c,
            &VlmHooks {
                station_incidence: Some(&Constant(-two_deg)),
            },
        )
        .unwrap();
        assert!(
            hooked.cl < base.cl,
            "two degrees of downwash must lower the lift: {} vs {}",
            hooked.cl,
            base.cl
        );
        assert_eq!(
            hooked.hook_note.as_deref(),
            Some("test.vlm: station incidence increment applied")
        );
        // A uniform increment is exactly a different alpha, so the lift slope
        // says how much it should have changed.
        let lower = {
            let mut c2 = c;
            c2.alpha_deg -= 2.0;
            solve_vlm_wing(&c2).unwrap().cl
        };
        assert!(
            (hooked.cl - lower).abs() < 1e-12,
            "a uniform station increment is an alpha shift: {} vs {}",
            hooked.cl,
            lower
        );
    }

    /// A spanwise term is not an alpha shift: it changes the circulation shape,
    /// which is what a station list is for.
    #[test]
    fn a_spanwise_increment_changes_the_circulation_shape() {
        let c = cfg();
        let base = solve_vlm_wing(&c).unwrap();
        let hooked = solve_vlm_wing_with_hooks(
            &c,
            &VlmHooks {
                station_incidence: Some(&Linear),
            },
        )
        .unwrap();
        assert!(
            (hooked.cl - base.cl).abs() > 1e-9,
            "a spanwise term must move the lift"
        );
        let cl_span: Vec<f64> = hooked.spanwise_cl.iter().map(|v| v.abs()).collect();
        let base_span: Vec<f64> = base.spanwise_cl.iter().map(|v| v.abs()).collect();
        assert!(
            cl_span[0] != base_span[0],
            "the tip stations must differ from the unmodded solve"
        );
    }

    #[test]
    fn the_hook_sees_what_the_solver_composed() {
        let c = cfg();
        let incidence = vec![0.01; c.n_span];
        let rec = RecordsBase(std::cell::Cell::new(0.0));
        let out = solve_vlm_wing_with_hooks(&c, &VlmHooks {
            station_incidence: Some(&rec),
        })
        .unwrap();
        // No scene term was passed to this entry, so the base the hook saw is
        // zero; the *station-term* path is checked below through the stations
        // entry point.
        assert_eq!(rec.0.get(), 0.0);
        assert_eq!(out.cl, solve_vlm_wing(&c).unwrap().cl);

        let rec2 = RecordsBase(std::cell::Cell::new(0.0));
        let stations = stations_from_planform(c.span_m, c.root_chord_m, c.tip_chord_m, 0.0, 0.0);
        solve_vlm_wing_with_stations_and_hooks(
            &c,
            &stations,
            Some(&incidence),
            &VlmHooks {
                station_incidence: Some(&rec2),
            },
        )
        .unwrap();
        let expected: f64 = incidence.iter().sum();
        assert!(
            (rec2.0.get() - expected).abs() < 1e-15,
            "the hook must see the scene's own {expected} rad, saw {}",
            rec2.0.get()
        );
    }

    #[test]
    fn a_hook_of_the_wrong_length_is_refused_not_indexed() {
        let c = cfg();
        let err = solve_vlm_wing_with_hooks(
            &c,
            &VlmHooks {
                station_incidence: Some(&WrongLength),
            },
        )
        .unwrap_err();
        assert!(matches!(
            err,
            VlmError::Hook(HookError::WrongLength {
                got: 2,
                want: 24,
                ..
            })
        ));
        assert!(err.to_string().contains("increment_rad"), "{err}");
    }

    #[test]
    fn a_nan_station_is_refused_naming_the_field() {
        let c = cfg();
        let err = solve_vlm_wing_with_hooks(
            &c,
            &VlmHooks {
                station_incidence: Some(&NanStation),
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("test.nan"), "{err}");
        assert!(matches!(
            err,
            VlmError::Hook(HookError::BadValue { .. })
        ));
    }

    #[test]
    fn a_hook_refusal_stops_the_lattice_naming_the_hook() {
        let c = cfg();
        let err = solve_vlm_wing_with_hooks(
            &c,
            &VlmHooks {
                station_incidence: Some(&Refuses),
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("test.refuses"), "{err}");
        assert!(matches!(err, VlmError::Hook(HookError::Refused { .. })));
    }

    /// The station-incidence slice used to be indexed without a length check on
    /// the planform path, so a short slice panicked inside the right-hand side.
    #[test]
    fn a_short_station_incidence_slice_is_refused_by_name() {
        let c = cfg();
        let stations = stations_from_planform(6.0, 1.0, 0.6, 0.0, 0.0);
        let short = vec![0.0; 3];
        let err = solve_vlm_wing_with_stations(&c, &stations, Some(&short)).unwrap_err();
        assert!(matches!(
            err,
            VlmError::BadConfig {
                field: "station_incidence_rad",
                ..
            }
        ));
        assert!(err.to_string().contains("station_incidence_rad"), "{err}");
    }

    /// Sideslip is additive: zero sideslip takes the exact old arithmetic and
    /// leaves the old JSON shape (no `sideslip_deg` key), while a call that
    /// states `0.0` reports that zero.
    #[test]
    fn sideslip_zero_reproduces_the_plain_solve_and_keeps_the_plain_json() {
        let cfg = VlmWingConfig {
            span_m: 6.0,
            root_chord_m: 1.0,
            tip_chord_m: 0.6,
            n_span: 24,
            n_chord: 4,
            alpha_deg: 5.0,
            mach: 0.0,
            ground_height_m: None,
        };
        let plain = solve_vlm_wing(&cfg).unwrap();
        let zero = solve_vlm_wing_with_sideslip(&cfg, 0.0).unwrap();
        assert_eq!(plain.cl.to_bits(), zero.cl.to_bits());
        assert_eq!(plain.cdi.to_bits(), zero.cdi.to_bits());
        assert_eq!(plain.cm_le.to_bits(), zero.cm_le.to_bits());
        assert_eq!(plain.sideslip_deg, None);
        assert_eq!(zero.sideslip_deg, Some(0.0));
        let plain_json = serde_json::to_string(&plain).unwrap();
        assert!(
            !plain_json.contains("sideslip_deg"),
            "an unsideslipped result must keep the old JSON shape: {plain_json}"
        );
    }

    /// Sideslip scales the normal wash `-sin(local) * cos(beta)` and the
    /// bound-vortex Kutta-Joukowski force `Gamma * cos(beta) * dy` by
    /// `cos(beta)`, and the lattice's influence matrix is unchanged (straight
    /// wake). The lift therefore splits exactly as `cos^2(beta)` at every grid
    /// and aspect ratio, and the Trefftz-plane downwash at the same
    /// circulation is unchanged because the `1/cos(beta)` kernel is applied to
    /// a circulation already down by `cos(beta)`. That leaves the induced-drag
    /// parameter `CDi / CL^2` growing exactly as `1 / cos^2(beta)`.
    /// These are the model's analytic identities, not fitted numbers.
    #[test]
    fn sideslip_matches_the_projected_aspect_ratio_limit() {
        let cfg = VlmWingConfig {
            span_m: 24.0,
            root_chord_m: 1.0,
            tip_chord_m: 1.0,
            n_span: 64,
            n_chord: 4,
            alpha_deg: 5.0,
            mach: 0.0,
            ground_height_m: None,
        };
        let beta_deg = 10.0_f64;
        let beta = beta_deg.to_radians();
        let plain = solve_vlm_wing(&cfg).unwrap();
        let slipped = solve_vlm_wing_with_sideslip(&cfg, beta_deg).unwrap();
        let cl_ratio = slipped.cl / plain.cl;
        let cos2 = beta.cos().powi(2);
        let drag_ratio =
            (slipped.cdi / slipped.cl.powi(2)) / (plain.cdi / plain.cl.powi(2));
        println!(
            "sideslip test: AR {:.1}, cos^2(beta) {:.6}, CL ratio {:.9}, \
             CDi/CL^2 ratio {:.9} (want {:.9})",
            plain.aspect_ratio,
            cos2,
            cl_ratio,
            drag_ratio,
            1.0 / cos2
        );
        assert!(
            (cl_ratio - cos2).abs() <= 1.0e-12 * cos2,
            "CL(beta) / CL(0) must be cos^2(beta): {cl_ratio} vs {cos2}"
        );
        assert!(
            (drag_ratio - 1.0 / cos2).abs() <= 1.0e-11 / cos2,
            "CDi / CL^2 must grow as 1 / cos^2(beta): {drag_ratio} vs {}",
            1.0 / cos2
        );
        assert_eq!(slipped.sideslip_deg, Some(beta_deg));
        // A sideslip produces a rolling-moment slot even on a rectangular wing.
        assert!(slipped.roll_moment_coeff.is_some());
        // And a rectangular wing has no dihedral/sweep roll from a symmetric
        // crossflow: the roll stays at roundoff.
        let roll = slipped.roll_moment_coeff.unwrap();
        assert!(
            roll.abs() < 1.0e-6,
            "an unswept flat rectangular wing must not roll in sideslip: {roll}"
        );
    }

    /// A swept wing in sideslip rolls because the bound-vortex Kutta-Joukowski
    /// force carries `-sin(beta) * dx`; the roll is antisymmetric in beta and
    /// vanishes at zero sideslip. (Measured against the lattice's own linear
    /// answer; no published reference exists for this fixture, so this is a
    /// symmetry/consistency gate, not a validation against external data.)
    #[test]
    fn a_swept_wing_rolls_in_sideslip_antisymmetrically() {
        let cfg = VlmWingConfig {
            span_m: 10.0,
            root_chord_m: 1.5,
            tip_chord_m: 1.0,
            n_span: 24,
            n_chord: 4,
            alpha_deg: 5.0,
            mach: 0.0,
            ground_height_m: None,
        };
        let stations = stations_from_planform(10.0, 1.5, 1.0, 15.0, 0.0);
        let solve = |beta_deg: f64| {
            solve_vlm_wing_with_options(
                &cfg,
                Some(&stations),
                None,
                beta_deg,
                &VlmHooks::none(),
            )
            .unwrap()
        };
        let zero = solve(0.0);
        let plus = solve(5.0);
        let minus = solve(-5.0);
        let roll = |r: &VlmResult| r.roll_moment_coeff.expect("sideslip reports a roll slot");
        let r_p = roll(&plus);
        let r_m = roll(&minus);
        println!(
            "swept sideslip: CL {:.6} -> {:.6} / {:.6}; roll {:.6e} / {:.6e}",
            zero.cl, plus.cl, minus.cl, r_p, r_m
        );
        // With beta omitted the solve takes the plain path and reports no roll
        // slot at all; a stated zero beta would report a measured zero.
        assert!(
            zero.roll_moment_coeff.is_none(),
            "the beta = 0 options path must keep the plain result shape"
        );
        assert!(
            solve_vlm_wing_with_options(&cfg, Some(&stations), None, 0.0001, &VlmHooks::none())
                .unwrap()
                .roll_moment_coeff
                .unwrap()
                .abs()
                < 1.0e-7,
            "a near-zero sideslip must not roll the swept wing"
        );
        assert!(
            r_p.abs() > 1.0e-4,
            "a 15 deg swept wing at 5 deg sideslip must roll: {r_p}"
        );
        assert!(
            r_p * r_m < 0.0,
            "reversing beta must reverse the roll: {r_p} vs {r_m}"
        );
        assert!(
            (r_p + r_m).abs() < 0.05 * r_p.abs(),
            "the roll must be odd in beta: {r_p} vs {r_m}"
        );
        assert_eq!(plus.sideslip_deg, Some(5.0));
        assert_eq!(minus.sideslip_deg, Some(-5.0));
    }

    #[test]
    fn a_sideslip_outside_the_band_or_not_finite_is_refused_by_name() {
        let cfg = VlmWingConfig::default();
        for beta in [30.0001, -30.0001, f64::NAN, f64::INFINITY] {
            match solve_vlm_wing_with_sideslip(&cfg, beta) {
                Err(VlmError::BadConfig { field, .. }) => assert_eq!(
                    field, "sideslip_deg",
                    "beta {beta} was refused under the wrong name"
                ),
                other => panic!("beta {beta} must be refused, got {other:?}"),
            }
        }
        assert!(solve_vlm_wing_with_sideslip(&cfg, 30.0).is_ok());
        assert!(solve_vlm_wing_with_sideslip(&cfg, -30.0).is_ok());
    }
}