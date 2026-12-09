//! Phase 3: Linear elastic fracture mechanics — Stress intensity factor `K_I`
//! (displacement correlation & J-integral), maximum hoop stress crack angle,
//! and Paris-law fatigue crack growth post-processing on a fixed crack.

use std::path::Path;

use blackbird_core::scene::sha256_hex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::material::{MaterialError, load_material};

#[derive(Debug, Error)]
pub enum FractureError {
    #[error(transparent)]
    Material(#[from] MaterialError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid fracture input: {0}")]
    InvalidInput(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FractureScene {
    pub case_name: String,
    pub material: String,
    pub remote_stress_pa: f64,
    pub half_crack_m: f64,
    pub half_width_m: f64,
    #[serde(default)]
    pub plane_strain: bool,
    #[serde(default)]
    pub k_ii_pa_sqrt_m: f64,
    #[serde(default)]
    pub paris_c: Option<f64>,
    #[serde(default)]
    pub paris_m: Option<f64>,
    #[serde(default)]
    pub delta_cycles: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FractureResult {
    pub case_name: String,
    pub k_i_pa_sqrt_m: f64,
    pub j_integral_j_m2: f64,
    pub k_from_j_pa_sqrt_m: f64,
    pub crack_growth_angle_deg: f64,
    pub paris_da_m: Option<f64>,
    pub results_hash: String,
}

/// Displacement correlation `K_I` from crack-opening displacement `v_open` at
/// distance `r` behind the crack tip: `K_I = E' * v_open / 4 * sqrt(2*pi / r)`.
pub fn k_i_from_displacement_correlation(
    e_pa: f64,
    nu: f64,
    plane_strain: bool,
    v_open_half_m: f64,
    r_m: f64,
) -> f64 {
    let e_eff = if plane_strain {
        e_pa / (1.0 - nu * nu)
    } else {
        e_pa
    };
    0.25 * e_eff * v_open_half_m * (2.0 * std::f64::consts::PI / r_m).sqrt()
}

/// Maximum hoop stress criterion for mixed-mode crack propagation angle (radians).
pub fn max_hoop_stress_angle_rad(k_i: f64, k_ii: f64) -> f64 {
    if k_ii.abs() <= 1e-12 {
        return 0.0;
    }
    let ratio = k_i / k_ii;
    let term = (ratio * ratio + 8.0).sqrt();
    let tan_half = 0.25 * (ratio - term.copysign(ratio));
    2.0 * tan_half.atan()
}

pub fn run_fracture_analysis(
    scene: &FractureScene,
    materials_dir: Option<&Path>,
) -> Result<FractureResult, FractureError> {
    if scene.half_crack_m <= 0.0 || scene.half_width_m <= scene.half_crack_m {
        return Err(FractureError::InvalidInput(
            "require 0 < half_crack_m < half_width_m".into(),
        ));
    }
    let mat = load_material(&scene.material, materials_dir)?;
    let el = mat.require_isotropic_elastic()?;

    // Feddersen finite-width correction for centre-cracked tension plate:
    // F(a/W) = sqrt(sec(pi * a / (2 * W)))
    let ratio = scene.half_crack_m / scene.half_width_m;
    let f_geom = (1.0 / (std::f64::consts::FRAC_PI_2 * ratio).cos()).sqrt();
    let k_i = scene.remote_stress_pa * (std::f64::consts::PI * scene.half_crack_m).sqrt() * f_geom;

    // J-integral relation J = (K_I^2 + K_II^2) / E'
    let e_eff = if scene.plane_strain {
        el.e_pa / (1.0 - el.nu * el.nu)
    } else {
        el.e_pa
    };
    let j_integral = (k_i * k_i + scene.k_ii_pa_sqrt_m * scene.k_ii_pa_sqrt_m) / e_eff;
    let k_from_j = (j_integral * e_eff).sqrt();
    let angle_deg = max_hoop_stress_angle_rad(k_i, scene.k_ii_pa_sqrt_m).to_degrees();

    let paris_da_m = match (scene.paris_c, scene.paris_m, scene.delta_cycles) {
        (Some(c), Some(m), Some(dn)) => {
            let dk_mpa = k_i * 1e-6;
            Some(c * dk_mpa.powf(m) * dn)
        }
        _ => None,
    };

    let results_hash = sha256_hex(&serde_json::to_vec(&k_i)?);
    Ok(FractureResult {
        case_name: scene.case_name.clone(),
        k_i_pa_sqrt_m: k_i,
        j_integral_j_m2: j_integral,
        k_from_j_pa_sqrt_m: k_from_j,
        crack_growth_angle_deg: angle_deg,
        paris_da_m,
        results_hash,
    })
}
