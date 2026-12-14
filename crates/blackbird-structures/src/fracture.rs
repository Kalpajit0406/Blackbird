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
// Unknown fields are refused, not dropped: a typo'd key beside the
// correct one used to parse and solve as if it had never been written.
#[serde(deny_unknown_fields)]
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
    /// Load (stress) ratio `R = sigma_min / sigma_max` for the fatigue cycle.
    /// `0.0` is a zero-to-max (pulsating) cycle, where `delta_K == K_max`.
    #[serde(default)]
    pub stress_ratio_r: f64,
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

/// Maximum hoop stress criterion for mixed-mode crack propagation angle
/// (radians), from Erdogan & Sih (1963).
///
/// The candidate angles solve `K_I sin(theta) + K_II (3 cos(theta) - 1) = 0`,
/// which for `t = tan(theta/2)` is `2 K_II t^2 - K_I t - K_II = 0`, i.e.
/// `t = (K_I +- sqrt(K_I^2 + 8 K_II^2)) / (4 K_II)`. Both roots satisfy the
/// equation, so the choice has to be the root that *maximises* the hoop
/// stress, not the one whose sign matches `K_II`. Writing `r = K_I / K_II`
/// and `s = sqrt(r^2 + 8)`, that root is `(r - s) / 4` when `r >= 0` and
/// `(r + s) / 4` when `r < 0`, which is the `copysign` below.
///
/// Validity: this assumes `K_I >= 0`. Under net compression the crack faces
/// overlap, LEFM does not apply, and the "maximise the hoop stress" branch
/// flips to the other root — `run_fracture_analysis` refuses `K_I < 0` for
/// that reason rather than returning an angle from the wrong branch.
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
    require_finite("remote_stress_pa", scene.remote_stress_pa)?;
    require_finite("half_crack_m", scene.half_crack_m)?;
    require_finite("half_width_m", scene.half_width_m)?;
    require_finite("k_ii_pa_sqrt_m", scene.k_ii_pa_sqrt_m)?;
    require_finite("stress_ratio_r", scene.stress_ratio_r)?;
    if scene.half_crack_m <= 0.0 || scene.half_width_m <= scene.half_crack_m {
        return Err(FractureError::InvalidInput(
            "require 0 < half_crack_m < half_width_m".into(),
        ));
    }
    // `K_I < 0` is net compression: the crack faces overlap, LEFM does not
    // apply, and the maximum-hoop-stress branch this module uses selects the
    // wrong root. Refusing is the only honest answer; the old code returned
    // an angle from the minimum-stress root without saying so.
    if scene.remote_stress_pa < 0.0 {
        return Err(FractureError::InvalidInput(format!(
            "remote_stress_pa ({}) is compressive; linear-elastic fracture mechanics needs a \
             tensile remote stress (K_I >= 0), and the crack-growth angle is undefined otherwise",
            scene.remote_stress_pa
        )));
    }
    let mat = load_material(&scene.material, materials_dir)?;
    let el = mat.require_isotropic_elastic()?;

    // Feddersen finite-width correction for centre-cracked tension plate:
    // F(a/W) = sqrt(sec(pi * a / (2 * W))). This is the closed form without
    // the polynomial Tada adds; it is within ~1% of the tabulated values for
    // a/W <= 0.5 and diverges as a/W -> 1, which is why a/W is validated.
    let ratio = scene.half_crack_m / scene.half_width_m;
    let f_geom = (1.0 / (std::f64::consts::FRAC_PI_2 * ratio).cos()).sqrt();
    let k_i = scene.remote_stress_pa * (std::f64::consts::PI * scene.half_crack_m).sqrt() * f_geom;

    // J-integral relation J = (K_I^2 + K_II^2) / E'. Note this makes
    // `k_from_j_pa_sqrt_m = sqrt(K_I^2 + K_II^2)` exactly: it is the combined
    // mode magnitude recovered from J, NOT an independent second estimate of
    // K_I. An independent K_I needs a measured crack-opening displacement fed
    // to `k_i_from_displacement_correlation`.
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
            if !(0.0..1.0).contains(&scene.stress_ratio_r) {
                return Err(FractureError::InvalidInput(format!(
                    "stress_ratio_r must be in [0, 1), got {}",
                    scene.stress_ratio_r
                )));
            }
            if !c.is_finite() || c <= 0.0 {
                return Err(FractureError::InvalidInput(format!(
                    "paris_c must be positive and finite (m/cycle with delta_K in MPa*sqrt(m)), \
                     got {c}"
                )));
            }
            if !m.is_finite() || m <= 0.0 {
                return Err(FractureError::InvalidInput(format!(
                    "paris_m must be positive and finite, got {m}"
                )));
            }
            if !dn.is_finite() || dn < 0.0 {
                return Err(FractureError::InvalidInput(format!(
                    "delta_cycles must be finite and non-negative, got {dn}"
                )));
            }
            // Paris law da/dN = C (delta_K)^m over the cyclic range:
            // delta_K = K_max - K_min = (1 - R) * K_max, with K_max = K_I.
            // C is expected in units of m/cycle with delta_K in MPa*sqrt(m).
            let dk_mpa = k_i * (1.0 - scene.stress_ratio_r) * 1e-6;
            // Zero stress range (R -> 1, or no tensile load) is a real
            // no-growth case: da/dN = 0, not an error.
            Some(c * dk_mpa.powf(m) * dn)
        }
        _ => None,
    };

    let mut result = FractureResult {
        case_name: scene.case_name.clone(),
        k_i_pa_sqrt_m: k_i,
        j_integral_j_m2: j_integral,
        k_from_j_pa_sqrt_m: k_from_j,
        crack_growth_angle_deg: angle_deg,
        paris_da_m,
        results_hash: String::new(),
    };
    // Hash the whole result, not just K_I: the old receipt hashed `k_i` alone,
    // so two runs that differed in J, angle or Paris growth still produced the
    // same hash.
    result.results_hash = sha256_hex(&serde_json::to_vec(&serde_json::json!({
        "case_name": result.case_name,
        "k_i_pa_sqrt_m": result.k_i_pa_sqrt_m,
        "j_integral_j_m2": result.j_integral_j_m2,
        "k_from_j_pa_sqrt_m": result.k_from_j_pa_sqrt_m,
        "crack_growth_angle_deg": result.crack_growth_angle_deg,
        "paris_da_m": result.paris_da_m,
    }))?);
    Ok(result)
}

fn require_finite(field: &'static str, value: f64) -> Result<(), FractureError> {
    if !value.is_finite() {
        return Err(FractureError::InvalidInput(format!(
            "{field} must be finite, got {value}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn materials_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("materials")
    }

    fn scene(r: f64) -> FractureScene {
        FractureScene {
            case_name: "paris_ratio".to_string(),
            material: "Steel 4340".to_string(),
            remote_stress_pa: 100.0e6,
            half_crack_m: 0.01,
            half_width_m: 1.0,
            plane_strain: false,
            k_ii_pa_sqrt_m: 0.0,
            stress_ratio_r: r,
            paris_c: Some(1e-11),
            paris_m: Some(3.0),
            delta_cycles: Some(1e5),
        }
    }

    #[test]
    fn paris_growth_uses_cyclic_delta_k() {
        // R = 0 -> delta_K = K_max; R = 0.5 -> delta_K halves, so
        // da/dN drops by 2^m = 8.
        let a0 = run_fracture_analysis(&scene(0.0), Some(&materials_dir()))
            .unwrap()
            .paris_da_m
            .unwrap();
        let a5 = run_fracture_analysis(&scene(0.5), Some(&materials_dir()))
            .unwrap()
            .paris_da_m
            .unwrap();
        let ratio = a0 / a5;
        assert!(
            (ratio - 8.0).abs() / 8.0 < 1e-9,
            "expected ratio 8.0, got {ratio}"
        );
    }

    #[test]
    fn paris_zero_stress_range_gives_no_growth() {
        let a = run_fracture_analysis(&scene(1.0), Some(&materials_dir()));
        // R = 1.0 is not a valid Paris cycle in this model.
        assert!(a.is_err());
        let mut s = scene(0.999);
        s.remote_stress_pa = 0.0;
        let zero = run_fracture_analysis(&s, Some(&materials_dir()))
            .unwrap()
            .paris_da_m;
        assert_eq!(zero, Some(0.0));
    }

    fn expect_input_error(scene: &FractureScene, needle: &str) {
        match run_fracture_analysis(scene, Some(&materials_dir())) {
            Err(FractureError::InvalidInput(message)) => assert!(
                message.contains(needle),
                "error should name {needle}, got {message}"
            ),
            other => panic!("expected InvalidInput naming {needle}, got {other:?}"),
        }
    }

    #[test]
    fn compressive_remote_stress_is_refused() {
        // Under net compression the crack faces close, LEFM does not apply and
        // the maximum-hoop-stress branch selects the wrong root. The old code
        // still returned an angle there.
        let mut s = scene(0.0);
        s.remote_stress_pa = -50.0e6;
        expect_input_error(&s, "compressive");
    }

    #[test]
    fn non_physical_paris_parameters_are_refused() {
        let mut bad_c = scene(0.0);
        bad_c.paris_c = Some(0.0);
        expect_input_error(&bad_c, "paris_c");

        let mut bad_m = scene(0.0);
        bad_m.paris_m = Some(-2.0);
        expect_input_error(&bad_m, "paris_m");

        let mut bad_dn = scene(0.0);
        bad_dn.delta_cycles = Some(-5.0);
        expect_input_error(&bad_dn, "delta_cycles");
    }

    #[test]
    fn non_finite_inputs_are_refused_by_field_name() {
        let mut s = scene(0.0);
        s.half_crack_m = f64::NAN;
        expect_input_error(&s, "half_crack_m");

        let mut s = scene(0.0);
        s.k_ii_pa_sqrt_m = f64::INFINITY;
        expect_input_error(&s, "k_ii_pa_sqrt_m");
    }

    #[test]
    fn results_hash_covers_more_than_k_i() {
        // Same K_I, different mode mix / geometry -> the receipt must differ.
        let base = run_fracture_analysis(&scene(0.25), Some(&materials_dir())).unwrap();
        let mut mixed = scene(0.25);
        mixed.k_ii_pa_sqrt_m = 1.0e6;
        let mixed = run_fracture_analysis(&mixed, Some(&materials_dir())).unwrap();
        assert!(
            (base.k_i_pa_sqrt_m - mixed.k_i_pa_sqrt_m).abs() < 1e-6 * base.k_i_pa_sqrt_m.abs(),
            "fixture must keep K_I equal: {} vs {}",
            base.k_i_pa_sqrt_m,
            mixed.k_i_pa_sqrt_m
        );
        assert_ne!(base.results_hash, mixed.results_hash);
        assert_ne!(base.j_integral_j_m2, mixed.j_integral_j_m2);
        assert_ne!(base.crack_growth_angle_deg, mixed.crack_growth_angle_deg);

        // Same inputs -> identical hash (determinism).
        let again = run_fracture_analysis(&scene(0.25), Some(&materials_dir())).unwrap();
        assert_eq!(base.results_hash, again.results_hash);
    }
}
