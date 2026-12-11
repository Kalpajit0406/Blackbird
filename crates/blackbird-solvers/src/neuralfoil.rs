//! Calibrated thin-airfoil / drag-bucket surrogate used as a second opinion
//! beside `panel_2d` (~1-5 ms/point). It is **not** the NeuralFoil MLP: there
//! are no trained weights here, only an analytic model with empirical
//! coefficients. Treat it as a plausibility check, never as reference data.

use blackbird_core::Airfoil;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralFoilPrediction {
    pub cl: f64,
    pub cd: f64,
    pub cm: f64,
    pub confidence: f64,
    pub disagreement_warning: Option<String>,
    /// Set when the airfoil's thickness or camber fell outside the band the
    /// surrogate's coefficients were fitted over. The prediction is still
    /// returned, evaluated at the band edge, but it is not a prediction *for
    /// this section* and the note says which number moved.
    #[serde(default)]
    pub geometry_clamp_note: Option<String>,
    /// Set when the operating point (Reynolds number or Mach) fell outside the
    /// band the coefficients were fitted over. The prediction uses the value it
    /// was given -- it is not silently evaluated at a band edge -- but the note
    /// says the second opinion is an extrapolation.
    #[serde(default)]
    pub validity_note: Option<String>,
}

/// Reynolds band the surrogate's empirical coefficients were fitted over.
///
/// Outside this band the analytic terms still evaluate, but the comparison is
/// an extrapolation and [`NeuralFoilPrediction::validity_note`] says so. This
/// replaces two silent floors -- `reynolds.max(5e4)` in the lift-slope term and
/// `reynolds.max(1e4)` in the flat-plate friction -- which answered a low-Re
/// question with a high-Re number instead of naming the extrapolation.
pub const SURROGATE_REYNOLDS_BAND: (f64, f64) = (5.0e4, 1.0e7);

/// Mach band the surrogate's Prandtl-Glauert factor was fitted over. Above this
/// the compressibility correction is not the surrogate's; `panel_2d` carries the
/// real compressible handling.
pub const SURROGATE_MACH_MAX: f64 = 0.7;

/// Calibration constants of the analytic surface.
///
/// Every one of these is a coefficient of a *fit*, not a physical property.
/// They are named, and their meaning is stated, so that a reader comparing this
/// surrogate against a real solver can see exactly what it is made of. The whole
/// block is a documented modelling substitute: the module is a plausibility
/// check on `panel_2d`, never reference data.
pub mod fit {
    /// Zero-lift angle per unit camber, radians. Thin-airfoil result: a camber
    /// line with unit max camber permits its forward stagnation point at
    /// `-2 * camber`, which is the classical `alpha_0 = -2 m`.
    pub const ZERO_LIFT_PER_CAMBER: f64 = -2.0;

    /// Reynolds-thickness penalty on the lift slope: `1 - a (1e6/Re)^b`.
    ///
    /// A viscous thinning of the thin-airfoil `2 pi`. Two coefficients, fitted so
    /// that the slope is close to `2 pi` at `Re = 1e6` and falls at low Reynolds
    /// number, as measured sections do. A *documented modelling substitute*.
    pub const SLOPE_RE_PENALTY: f64 = 0.12;
    pub const SLOPE_RE_EXPONENT: f64 = 0.15;

    /// Angle past which the linear lift is bled off, degrees, and the rate.
    ///
    /// The surrogate has no stall model; this linear bleed stands in for the
    /// lift roll-off so a polar does not climb forever. It is *not* a stall
    /// prediction -- `panel_2d` reports `attached_flow` and a Kirchhoff branch
    /// for that, and this surrogate is not consulted for it.
    pub const LIFT_LINEAR_BAND_DEG: f64 = 12.0;
    pub const LIFT_POST_BAND_RATE_PER_DEG: f64 = 0.04;

    /// Flat-plate skin friction: `cf = 0.074 / Re^0.2` (turbulent, one side).
    pub const CF_COEFFICIENT: f64 = 0.074;
    pub const CF_RE_EXPONENT: f64 = 0.2;

    /// Form factor `1 + 2 t + 60 t^4` (Hoerner). The `2` and `60` are the
    /// published fit's own numbers.
    pub const FORM_FACTOR_LINEAR: f64 = 2.0;
    pub const FORM_FACTOR_QUARTIC: f64 = 60.0;

    /// Camber times this gives the bucket's optimum lift coefficient.
    pub const CAMBER_TO_CL_OPT: f64 = 10.0;

    /// Drag-bucket width: `cd = cd0 + k (cl - cl_opt)^2`.
    pub const BUCKET_WIDTH: f64 = 0.0045;

    /// Pitching moment of a cambered section, per unit camber and per unit beta:
    /// `cm = -0.25 pi * camber * 2 / beta`. The thin-airfoil `-pi/2` per unit
    /// camber about the quarter chord.
    pub const MOMENT_PER_CAMBER: f64 = -0.25 * std::f64::consts::PI * 2.0;

    /// Confidence the surrogate assigns itself inside / outside its alpha band.
    pub const CONFIDENCE_IN_BAND: f64 = 0.95;
    pub const CONFIDENCE_OUT_OF_BAND: f64 = 0.65;

    /// Factor applied to the confidence when the geometry was clamped, and the
    /// lowest confidence ever reported.
    pub const CONFIDENCE_GEOMETRY_PENALTY: f64 = 0.5;
    pub const CONFIDENCE_FLOOR: f64 = 0.1;

    /// Divisor guard on a near-zero drag when the disagreement is taken
    /// relatively. Dimensionless numerical guard; the absolute `dCl` test is
    /// unaffected by it.
    pub const CD_RELATIVE_GUARD: f64 = 1e-4;
}

/// Calibrated analytic surrogate (thin-airfoil lift slope + Hoerner/Squire-Young
/// drag bucket). Not trained MLP weights.
pub struct NeuralFoilSurrogate {
    pub cl_tolerance: f64,
    pub cd_rel_tolerance: f64,
}

impl Default for NeuralFoilSurrogate {
    fn default() -> Self {
        Self {
            cl_tolerance: 0.12,
            cd_rel_tolerance: 0.35,
        }
    }
}

impl NeuralFoilSurrogate {
    /// Estimates `(Cl, Cd, Cm)` from airfoil geometry features + operating point
    /// and compares against the primary `panel_2d` solver.
    pub fn predict_and_cross_check(
        &self,
        airfoil: &Airfoil,
        alpha_deg: f64,
        reynolds: f64,
        mach: f64,
        panel_cl: f64,
        panel_cd: f64,
    ) -> NeuralFoilPrediction {
        let (max_t, max_camber, geometry_clamp_note) = estimate_thickness_and_camber(airfoil);
        let alpha_rad = alpha_deg.to_radians();
        let beta = (1.0 - mach.clamp(0.0, SURROGATE_MACH_MAX).powi(2)).sqrt();

        // Thin-airfoil + viscous slope calibrated surrogate layer. The Reynolds
        // number is used as given: a low-Re case used to be evaluated at the
        // 5e4 band edge and reported as if it were a 5e4 prediction.
        let a0 = fit::ZERO_LIFT_PER_CAMBER * max_camber; // zero-lift AoA [rad]
        let cl_slope = 2.0
            * std::f64::consts::PI
            * (1.0 - fit::SLOPE_RE_PENALTY * (1e6 / reynolds).powf(fit::SLOPE_RE_EXPONENT));
        let cl_raw = cl_slope * (alpha_rad - a0) / beta;
        let cl = if alpha_deg.abs() <= fit::LIFT_LINEAR_BAND_DEG {
            cl_raw
        } else {
            cl_raw
                * (1.0
                    - fit::LIFT_POST_BAND_RATE_PER_DEG
                        * (alpha_deg.abs() - fit::LIFT_LINEAR_BAND_DEG))
        };

        // Hoerner/Squire-Young calibrated drag bucket, also at the real Reynolds
        // number (the flat-plate friction used to be floored at 1e4).
        let cf_plate = fit::CF_COEFFICIENT / reynolds.powf(fit::CF_RE_EXPONENT);
        let form_factor =
            1.0 + fit::FORM_FACTOR_LINEAR * max_t + fit::FORM_FACTOR_QUARTIC * max_t.powi(4);
        let cl_opt = fit::CAMBER_TO_CL_OPT * max_camber;
        let cd = 2.0 * cf_plate * form_factor + fit::BUCKET_WIDTH * (cl - cl_opt).powi(2);
        let cm = fit::MOMENT_PER_CAMBER * max_camber / beta;

        // A clamped geometry cannot carry the same confidence as one inside
        // the band, whatever the angle of attack is doing. The old line was
        // `(confidence * 0.5).min(confidence)` -- a no-op, since the product is
        // always the smaller of the two.
        let mut confidence: f64 = if alpha_deg.abs() <= 10.0 {
            fit::CONFIDENCE_IN_BAND
        } else {
            fit::CONFIDENCE_OUT_OF_BAND
        };
        if geometry_clamp_note.is_some() {
            confidence = (confidence * fit::CONFIDENCE_GEOMETRY_PENALTY).max(fit::CONFIDENCE_FLOOR);
        }

        let d_cl = (panel_cl - cl).abs();
        let d_cd_rel = (panel_cd - cd).abs() / cd.max(fit::CD_RELATIVE_GUARD);

        // The operating point is a second band the coefficients were fitted
        // over. Outside it the prediction is an extrapolation, which is a fact
        // about the comparison the caller has to see.
        let mut notes: Vec<String> = Vec::new();
        if !reynolds.is_finite() || reynolds <= 0.0 {
            notes.push(format!(
                "Reynolds number {reynolds} is not a positive number; the surrogate's viscous \
                 terms were evaluated at it and are not a prediction"
            ));
        } else if !(SURROGATE_REYNOLDS_BAND.0..=SURROGATE_REYNOLDS_BAND.1).contains(&reynolds) {
            notes.push(format!(
                "Reynolds {reynolds:.3e} is outside the surrogate's fitted band \
                 {:.1e}..{:.1e}; this second opinion is an extrapolation",
                SURROGATE_REYNOLDS_BAND.0, SURROGATE_REYNOLDS_BAND.1
            ));
        }
        if !mach.is_finite() || mach < 0.0 {
            notes.push(format!("Mach {mach} is not a physical subsonic value"));
        } else if mach > SURROGATE_MACH_MAX {
            notes.push(format!(
                "Mach {mach:.3} is above the surrogate's {SURROGATE_MACH_MAX:.2} band; the \
                 Prandtl-Glauert factor is held at the band edge and panel_2d carries the \
                 real compressible correction"
            ));
        }
        let validity_note = if notes.is_empty() {
            None
        } else {
            Some(notes.join("; "))
        };
        let disagreement_warning = if d_cl > self.cl_tolerance || d_cd_rel > self.cd_rel_tolerance {
            Some(format!(
                "Panel2D vs surrogate disagreement: |dCl|={d_cl:.4} (tol {:.2}), rel_dCd={:.1}% (tol {:.0}%)",
                self.cl_tolerance,
                d_cd_rel * 100.0,
                self.cd_rel_tolerance * 100.0
            ))
        } else {
            None
        };

        NeuralFoilPrediction {
            cl,
            cd,
            cm,
            confidence,
            disagreement_warning,
            geometry_clamp_note,
            validity_note,
        }
    }
}

/// Geometry band the surrogate's coefficients were fitted over.
///
/// These are the clamp limits that used to be applied silently, so a 45 %
/// thick section was scored as 40 % and a heavily cambered one as 10 %
/// camber with nothing to say the input had been moved.
const CALIBRATION_THICKNESS: (f64, f64) = (0.01, 0.40);
const CALIBRATION_CAMBER: (f64, f64) = (-0.10, 0.10);

fn estimate_thickness_and_camber(airfoil: &Airfoil) -> (f64, f64, Option<String>) {
    let mut z_max = f64::NEG_INFINITY;
    let mut z_min = f64::INFINITY;
    let mut sum_mid = 0.0_f64;
    for p in &airfoil.points {
        z_max = z_max.max(p[1]);
        z_min = z_min.min(p[1]);
        sum_mid += p[1];
    }
    let t_raw = z_max - z_min;
    let c_raw = sum_mid / airfoil.points.len().max(1) as f64;
    let (lo, hi) = CALIBRATION_THICKNESS;
    let t = t_raw.clamp(lo, hi);
    let (clo, chi) = CALIBRATION_CAMBER;
    let camber = c_raw.clamp(clo, chi);
    let note = if (t - t_raw).abs() > 1e-12 || (camber - c_raw).abs() > 1e-12 {
        Some(format!(
            "geometry outside the surrogate's calibration band: thickness {:+.3} -> {t:.3} \
             (band {lo:.2}..{hi:.2}), camber {:+.3} -> {camber:.3} (band {clo:.2}..{chi:.2}); \
             the prediction is evaluated at the band edge and is not a prediction for this section",
            t_raw, c_raw
        ))
    } else {
        None
    };
    (t, camber, note)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn foil() -> Airfoil {
        Airfoil::naca4("2412", 65).expect("NACA 2412")
    }

    /// The surrogate used to floor the Reynolds number at 5e4 in its lift-slope
    /// term and 1e4 in its flat-plate friction, so a low-Re case was answered
    /// with a high-Re number and nothing said the input had been moved.
    #[test]
    fn the_reynolds_number_reaches_the_coefficients_and_out_of_band_says_so() {
        let f = foil();
        let s = NeuralFoilSurrogate::default();

        let in_band = s.predict_and_cross_check(&f, 4.0, 1.0e6, 0.0, 0.5, 0.008);
        assert!(
            in_band.validity_note.is_none(),
            "Re = 1e6 is inside the fitted band: {:?}",
            in_band.validity_note
        );

        // Two Reynolds numbers inside the band must give two different drag
        // numbers: a floor would pin them to the same value.
        let low = s.predict_and_cross_check(&f, 4.0, 6.0e4, 0.0, 0.5, 0.008);
        let high = s.predict_and_cross_check(&f, 4.0, 1.0e7, 0.0, 0.5, 0.008);
        assert!(
            low.cd > high.cd * 1.2,
            "skin friction must fall with Reynolds: cd(6e4)={} cd(1e7)={}",
            low.cd,
            high.cd
        );

        // Below the band the number is still computed, but the note calls it an
        // extrapolation instead of silently evaluating at 5e4.
        let below = s.predict_and_cross_check(&f, 4.0, 1.0e4, 0.0, 0.5, 0.008);
        let note = below.validity_note.as_deref().unwrap_or("");
        assert!(note.contains("outside"), "note: {note}");
        assert!(note.contains("1.000e4"), "note: {note}");
        assert!(
            below.cd > low.cd,
            "a smaller Reynolds must give more friction, not the band-edge value"
        );

        // Above the Mach band the Prandtl-Glauert factor is held, and the note
        // names panel_2d as the real compressible answer.
        let fast = s.predict_and_cross_check(&f, 2.0, 1.0e6, 0.85, 0.5, 0.008);
        let note = fast.validity_note.as_deref().unwrap_or("");
        assert!(note.contains("Mach"), "note: {note}");
        assert!(note.contains("panel_2d"), "note: {note}");

        // A non-physical Reynolds number is reported, not divided through.
        let bad = s.predict_and_cross_check(&f, 4.0, 0.0, 0.0, 0.5, 0.008);
        assert!(
            bad.validity_note
                .as_deref()
                .unwrap_or("")
                .contains("not a positive number"),
            "note: {:?}",
            bad.validity_note
        );
    }

    /// A clamped geometry must lower the confidence, and the old expression did
    /// not.
    ///
    /// `(confidence * 0.5).min(confidence).max(0.1)` is a no-op in the middle: the
    /// product is always the smaller operand, so `.min(confidence)` returned the
    /// product unchanged. It looked like a penalty and was one, but the dead term
    /// that it made a reader check is what this gate pins: a clamped section is
    /// reported at half the in-band confidence, never above it.
    #[test]
    fn a_clamped_geometry_reduces_confidence_and_floors_it() {
        let s = NeuralFoilSurrogate::default();
        // A thin flat plate is inside the calibration band; a very thick one is not.
        let inside = Airfoil::naca4("0012", 65).expect("NACA 0012");
        let p_in = s.predict_and_cross_check(&inside, 4.0, 1.0e6, 0.0, 0.5, 0.008);
        assert!(p_in.geometry_clamp_note.is_none(), "{:?}", p_in.geometry_clamp_note);
        assert!((p_in.confidence - fit::CONFIDENCE_IN_BAND).abs() < 1e-12);

        // Synthesise a 60 % thick section: outside the 0.01..0.40 thickness band.
        let mut thick = Airfoil::naca4("0012", 65).expect("NACA 0012");
        for p in thick.points.iter_mut() {
            p[1] *= 5.0;
        }
        let p_out = s.predict_and_cross_check(&thick, 4.0, 1.0e6, 0.0, 0.5, 0.008);
        assert!(p_out.geometry_clamp_note.is_some(), "60 % thickness is out of band");
        assert!(
            p_out.confidence < p_in.confidence,
            "a clamped section cannot keep the in-band confidence: {} vs {}",
            p_out.confidence,
            p_in.confidence
        );
        assert!(
            p_out.confidence >= fit::CONFIDENCE_FLOOR - 1e-12,
            "the reported confidence must never fall below the floor: {}",
            p_out.confidence
        );
    }
}
