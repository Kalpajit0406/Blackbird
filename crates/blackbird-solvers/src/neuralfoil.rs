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
        let a0 = -2.0 * max_camber; // approximate zero-lift AoA [rad]
        let cl_slope = 2.0 * std::f64::consts::PI * (1.0 - 0.12 * (1e6 / reynolds).powf(0.15));
        let cl_raw = cl_slope * (alpha_rad - a0) / beta;
        let cl = if alpha_deg.abs() <= 12.0 {
            cl_raw
        } else {
            cl_raw * (1.0 - 0.04 * (alpha_deg.abs() - 12.0))
        };

        // Hoerner/Squire-Young calibrated drag bucket, also at the real Reynolds
        // number (the flat-plate friction used to be floored at 1e4).
        let cf_plate = 0.074 / reynolds.powf(0.2);
        let form_factor = 1.0 + 2.0 * max_t + 60.0 * max_t.powi(4);
        let cl_opt = 10.0 * max_camber;
        let cd = 2.0 * cf_plate * form_factor + 0.0045 * (cl - cl_opt).powi(2);
        let cm = -0.25 * std::f64::consts::PI * max_camber * 2.0 / beta;

        // A clamped geometry cannot carry the same confidence as one inside
        // the band, whatever the angle of attack is doing.
        let mut confidence: f64 = if alpha_deg.abs() <= 10.0 { 0.95 } else { 0.65 };
        if geometry_clamp_note.is_some() {
            confidence = (confidence * 0.5).min(confidence).max(0.1);
        }

        let d_cl = (panel_cl - cl).abs();
        let d_cd_rel = (panel_cd - cd).abs() / cd.max(1e-4);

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
}
