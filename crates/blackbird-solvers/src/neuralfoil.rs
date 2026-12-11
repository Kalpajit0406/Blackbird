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
        let (max_t, max_camber) = estimate_thickness_and_camber(airfoil);
        let alpha_rad = alpha_deg.to_radians();
        let beta = (1.0 - mach.clamp(0.0, 0.7).powi(2)).sqrt();

        // Thin-airfoil + viscous slope calibrated surrogate layer
        let a0 = -2.0 * max_camber; // approximate zero-lift AoA [rad]
        let cl_slope = 2.0 * std::f64::consts::PI * (1.0 - 0.12 * (1e6 / reynolds.max(5e4)).powf(0.15));
        let cl_raw = cl_slope * (alpha_rad - a0) / beta;
        let cl = if alpha_deg.abs() <= 12.0 {
            cl_raw
        } else {
            cl_raw * (1.0 - 0.04 * (alpha_deg.abs() - 12.0))
        };

        // Hoerner/Squire-Young calibrated drag bucket
        let cf_plate = 0.074 / reynolds.max(1e4).powf(0.2);
        let form_factor = 1.0 + 2.0 * max_t + 60.0 * max_t.powi(4);
        let cl_opt = 10.0 * max_camber;
        let cd = 2.0 * cf_plate * form_factor + 0.0045 * (cl - cl_opt).powi(2);
        let cm = -0.25 * std::f64::consts::PI * max_camber * 2.0 / beta;

        let confidence = if alpha_deg.abs() <= 10.0 { 0.95 } else { 0.65 };

        let d_cl = (panel_cl - cl).abs();
        let d_cd_rel = (panel_cd - cd).abs() / cd.max(1e-4);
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
        }
    }
}

fn estimate_thickness_and_camber(airfoil: &Airfoil) -> (f64, f64) {
    let mut z_max = f64::NEG_INFINITY;
    let mut z_min = f64::INFINITY;
    let mut sum_mid = 0.0_f64;
    for p in &airfoil.points {
        z_max = z_max.max(p[1]);
        z_min = z_min.min(p[1]);
        sum_mid += p[1];
    }
    let t = (z_max - z_min).clamp(0.01, 0.40);
    let camber = (sum_mid / airfoil.points.len().max(1) as f64).clamp(-0.1, 0.1);
    (t, camber)
}
