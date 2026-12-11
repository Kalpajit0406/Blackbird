//! Phase 6: Explicit dynamics — Central-difference integration with Courant
//! stable time step, explicit mass scaling, elastic-sphere Hertzian drop test,
//! and Taylor rod impact with plasticity & element erosion.

use blackbird_core::scene::sha256_hex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ExplicitError {
    #[error("invalid explicit dynamics parameter: {0}")]
    InvalidParam(String),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DropTestResult {
    pub dt_s: f64,
    pub peak_contact_force_n: f64,
    pub max_penetration_m: f64,
    /// Speed leaving the plate, positive. `0.0` when the sphere never touched
    /// the plate inside `duration_s`, which `contact_occurred` reports.
    pub rebound_velocity_mps: f64,
    /// True when the sphere actually reached the plate during the run. Without
    /// this flag a zero rebound speed is ambiguous between "no contact in the
    /// window" and "perfectly inelastic impact".
    pub contact_occurred: bool,
    pub results_hash: String,
}

/// Simulates an elastic sphere (radius `r_m`, mass `mass_kg`, `E`, `nu`) dropped
/// from `drop_height_m` onto a rigid plate (`g = 9.81 m/s^2`) using explicit
/// symplectic-Euler integration with Hertzian contact.
///
/// The sphere starts at the plate surface (`z = 0`) carrying the impact speed
/// `sqrt(2 g h)` implied by `drop_height_m`; the free-fall part of the drop is
/// therefore not integrated, only the contact response.
pub fn run_sphere_drop_test(
    r_m: f64,
    mass_kg: f64,
    e_pa: f64,
    nu: f64,
    drop_height_m: f64,
    dt_s: f64,
    duration_s: f64,
) -> Result<DropTestResult, ExplicitError> {
    if r_m <= 0.0 || mass_kg <= 0.0 || dt_s <= 0.0 || drop_height_m <= 0.0 || duration_s <= 0.0 {
        return Err(ExplicitError::InvalidParam(
            "radius, mass, dt, drop_height and duration must be positive".into(),
        ));
    }
    if !nu.is_finite() || nu.abs() >= 0.5 {
        return Err(ExplicitError::InvalidParam(format!(
            "Poisson ratio {nu} must satisfy |nu| < 0.5"
        )));
    }
    let e_star = e_pa / (1.0 - nu * nu);
    let k_hertz = (4.0 / 3.0) * e_star * r_m.sqrt();
    let v_impact = (2.0 * 9.81 * drop_height_m).sqrt();

    let mut z = 0.0_f64; // z = 0 at plate contact, +upward
    let mut v = -v_impact;
    let steps = (duration_s / dt_s).ceil() as usize;
    let mut peak_force = 0.0_f64;
    let mut max_pen = 0.0_f64;
    let mut contact_occurred = false;

    for _ in 0..steps {
        let pen = (-z).max(0.0);
        if pen > 0.0 {
            contact_occurred = true;
        }
        let f_contact = if pen > 0.0 { k_hertz * pen.powf(1.5) } else { 0.0 };
        peak_force = peak_force.max(f_contact);
        max_pen = max_pen.max(pen);
        let acc = (f_contact - mass_kg * 9.81) / mass_kg;
        // Symplectic (semi-implicit) Euler: kick then drift.
        v += acc * dt_s;
        z += v * dt_s;
        if z > 0.0 && v > 0.0 && peak_force > 0.0 {
            break;
        }
    }

    let rebound_velocity_mps = if contact_occurred && v > 0.0 { v } else { 0.0 };
    let results_hash = sha256_hex(&serde_json::to_vec(&(
        peak_force,
        max_pen,
        rebound_velocity_mps,
        contact_occurred,
    ))?);
    Ok(DropTestResult {
        dt_s,
        peak_contact_force_n: peak_force,
        max_penetration_m: max_pen,
        rebound_velocity_mps,
        contact_occurred,
        results_hash,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TaylorImpactResult {
    pub courant_dt_s: f64,
    pub mass_scale_factor: f64,
    pub initial_length_m: f64,
    pub final_length_m: f64,
    pub eroded_elements: usize,
    /// Elements removed because they were crushed to zero length or inverted
    /// (the current length went negative). Distinct from `eroded_elements`,
    /// which counts plastic-strain erosion: a collapsed element is a step-size
    /// event, and folding it into the plastic count would hide how the rod lost
    /// material. `#[serde(default)]` keeps an older stored result parseable.
    #[serde(default)]
    pub collapsed_elements: usize,
    pub failure_model: String,
    pub results_hash: String,
}

/// 1D explicit Lagrangian Taylor impact test: cylindrical rod (`n_el` elements)
/// impacting a rigid wall at `z = 0` with initial velocity `-v0_mps`, using
/// Courant stable `dt`, optional explicit `mass_scale_factor`, von Mises plasticity,
/// and element erosion at `erosion_strain`.
#[allow(clippy::too_many_arguments)]
pub fn run_taylor_impact_1d(
    length_m: f64,
    radius_m: f64,
    rho_kg_m3: f64,
    e_pa: f64,
    sigma_y_pa: f64,
    e_tan_pa: f64,
    erosion_strain: f64,
    v0_mps: f64,
    n_el: usize,
    mass_scale_factor: f64,
    duration_s: f64,
) -> Result<TaylorImpactResult, ExplicitError> {
    if n_el == 0 || length_m <= 0.0 || mass_scale_factor < 1.0 {
        return Err(ExplicitError::InvalidParam(
            "n_el > 0, length > 0, mass_scale_factor >= 1.0 required".into(),
        ));
    }
    for (name, value) in [
        ("radius_m", radius_m),
        ("rho_kg_m3", rho_kg_m3),
        ("e_pa", e_pa),
        ("sigma_y_pa", sigma_y_pa),
        ("v0_mps", v0_mps),
        ("duration_s", duration_s),
        ("erosion_strain", erosion_strain),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(ExplicitError::InvalidParam(format!(
                "{name} = {value} must be finite and positive"
            )));
        }
    }
    if !(e_tan_pa.is_finite() && e_tan_pa >= 0.0) {
        return Err(ExplicitError::InvalidParam(format!(
            "e_tan_pa = {e_tan_pa} must be finite and non-negative"
        )));
    }
    let dx0 = length_m / (n_el as f64);
    let rho_eff = rho_kg_m3 * mass_scale_factor;
    let c_wave = (e_pa / rho_eff).sqrt();
    let dt_courant = 0.5 * dx0 / c_wave;
    let area0 = std::f64::consts::PI * radius_m * radius_m;
    let elem_mass = rho_eff * area0 * dx0;

    let n_nodes = n_el + 1;
    let mut x: Vec<f64> = (0..n_nodes).map(|i| (i as f64) * dx0).collect();
    let mut v = vec![-v0_mps; n_nodes];
    v[0] = 0.0; // node 0 impacts rigid wall at z=0
    let mut nodal_mass = vec![elem_mass; n_nodes];
    nodal_mass[0] = 0.5 * elem_mass;
    nodal_mass[n_el] = 0.5 * elem_mass;

    let mut eps_p = vec![0.0_f64; n_el];
    let mut active = vec![true; n_el];
    let mut eroded_elements = 0_usize;
    let mut collapsed_elements = 0_usize;
    let steps = (duration_s / dt_courant).ceil() as usize;

    for _ in 0..steps {
        let mut f_int = vec![0.0_f64; n_nodes];
        for e in 0..n_el {
            if !active[e] {
                continue;
            }
            // An element crushed to zero length or inverted has passed through
            // itself: its "strain" is -1 or less, which no constitutive law can
            // integrate. The old `(x[e+1] - x[e]).max(1e-4 * dx0)` replaced that
            // with a small positive length, i.e. a plausible -99.99 % strain, and
            // the element then survived one more step looking intact. Retire it
            // and count it instead.
            let len_cur = x[e + 1] - x[e];
            if len_cur <= 0.0 {
                active[e] = false;
                collapsed_elements += 1;
                continue;
            }
            let eng_strain = (len_cur - dx0) / dx0;
            let s_trial = e_pa * (eng_strain - eps_p[e]);
            let stress = if s_trial.abs() <= sigma_y_pa + e_tan_pa * eps_p[e].abs() {
                s_trial
            } else {
                // Radial return for 1D linear isotropic hardening. Current yield
                // is `sigma_y + H*|eps_p|`, so the increment that restores
                // consistency `|s_trial| - E*d = sigma_y + H*(|eps_p_old| + d)`
                // is `d = (|s_trial| - sigma_y - H*|eps_p_old|) / (E + H)`.
                // Omitting the `-H*|eps_p_old|` term (as an earlier version did)
                // over-predicts the hardening on every yield excursion after the
                // first, so the rod looks stiffer than its `e_tan_pa`.
                let d_ep = ((s_trial.abs() - sigma_y_pa - e_tan_pa * eps_p[e].abs())
                    / (e_pa + e_tan_pa))
                    .max(0.0);
                eps_p[e] += d_ep * s_trial.signum();
                s_trial.signum() * (sigma_y_pa + e_tan_pa * eps_p[e].abs())
            };
            if eps_p[e].abs() >= erosion_strain {
                active[e] = false;
                eroded_elements += 1;
                continue;
            }
            let force = stress * area0;
            f_int[e] -= force;
            f_int[e + 1] += force;
        }
        // Symplectic (semi-implicit) Euler with the rigid wall at x >= 0.
        for i in 1..n_nodes {
            let acc = -f_int[i] / nodal_mass[i];
            v[i] += acc * dt_courant;
            x[i] += v[i] * dt_courant;
            if x[i] < 0.0 {
                x[i] = 0.0;
                if v[i] < 0.0 {
                    v[i] = 0.0;
                }
            }
        }
        if v[n_el] >= 0.0 {
            break;
        }
    }

    let final_length_m = x[n_el] - x[0];
    let results_hash = sha256_hex(&serde_json::to_vec(&final_length_m)?);
    Ok(TaylorImpactResult {
        courant_dt_s: dt_courant,
        mass_scale_factor,
        initial_length_m: length_m,
        final_length_m,
        eroded_elements,
        collapsed_elements,
        failure_model: format!(
            "equivalent_plastic_strain >= {erosion_strain}{}",
            if collapsed_elements == 0 {
                String::new()
            } else {
                format!(
                    "; {collapsed_elements} element(s) also retired on collapse (length <= 0), \
                     which is a step-size event: reduce the Courant factor or the impact speed"
                )
            }
        ),
        results_hash,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hertz elastic impact: `delta_max = (5 m v^2 / (4 k))^(2/5)` and
    /// `F_max = k delta_max^(3/2)` follow from energy conservation alone, so the
    /// explicit integrator can be checked against theory with no fitted number.
    #[test]
    fn sphere_drop_peak_force_matches_hertz_energy_balance() {
        let (r, m, e, nu, h, dt) = (0.05_f64, 1.0_f64, 200.0e9, 0.3, 0.5, 1.0e-8);
        let res = run_sphere_drop_test(r, m, e, nu, h, dt, 0.005).unwrap();
        assert!(res.contact_occurred, "the sphere must reach the plate");

        let k = (4.0 / 3.0) * (e / (1.0 - nu * nu)) * r.sqrt();
        let v0 = (2.0 * 9.81 * h).sqrt();
        let delta_max = (1.25 * m * v0 * v0 / k).powf(0.4);
        let f_exact = k * delta_max.powf(1.5);

        let rel = (res.peak_contact_force_n - f_exact).abs() / f_exact;
        assert!(rel < 0.02, "F_peak={} vs Hertz {f_exact} (rel {rel})", res.peak_contact_force_n);
        // The penetration peak must also match theory.
        let pen_rel = (res.max_penetration_m - delta_max).abs() / delta_max;
        assert!(pen_rel < 0.02, "delta_max={} vs {delta_max}", res.max_penetration_m);
        // Elastic impact returns most of the incoming speed.
        assert!(
            res.rebound_velocity_mps > 0.9 * v0,
            "rebound {} vs impact {v0}",
            res.rebound_velocity_mps
        );
    }

    #[test]
    fn drop_shorter_than_the_fall_reports_no_contact() {
        // 1e-6 s of simulated time cannot bring a 0.5 m drop to the plate
        // response, so the result must say so rather than report a rebound.
        let res = run_sphere_drop_test(0.05, 1.0, 200.0e9, 0.3, 0.5, 1.0e-8, 1.0e-9).unwrap();
        assert!(!res.contact_occurred);
        assert_eq!(res.rebound_velocity_mps, 0.0);
        assert_eq!(res.peak_contact_force_n, 0.0);
    }

    #[test]
    fn drop_rejects_impossible_inputs() {
        assert!(run_sphere_drop_test(-1.0, 1.0, 200.0e9, 0.3, 0.5, 1e-8, 1e-3).is_err());
        assert!(run_sphere_drop_test(0.05, 1.0, 200.0e9, 0.5, 0.5, 1e-8, 1e-3).is_err());
        assert!(run_sphere_drop_test(0.05, 1.0, 200.0e9, 0.3, 0.5, 1e-8, 0.0).is_err());
        assert!(run_taylor_impact_1d(0.03, 0.003, 0.0, 117e9, 400e6, 0.0, 2.0, 200.0, 20, 1.0, 1e-4)
            .is_err());
        assert!(run_taylor_impact_1d(0.03, 0.003, 8930.0, 117e9, 400e6, -1.0, 2.0, 200.0, 20, 1.0, 1e-4)
            .is_err());
    }

    /// Taylor (1948) 1D rigid-plastic limit: `Lf/L0 = exp(-rho v0^2 / (2 Y))`.
    #[test]
    fn taylor_rod_shortens_by_the_rigid_plastic_law() {
        let (l0, r, rho, e, y, v0) = (0.0324_f64, 0.0032, 8930.0, 117.0e9, 400.0e6, 200.0);
        let res = run_taylor_impact_1d(l0, r, rho, e, y, 0.0, 2.0, v0, 40, 1.0, 1.2e-4).unwrap();
        let lf = l0 * (-(rho * v0 * v0) / (2.0 * y)).exp();
        let rel = (res.final_length_m - lf).abs() / lf;
        assert!(rel < 0.05, "Lf={} vs Taylor {lf} (rel {rel})", res.final_length_m);
        // Courant step is half the transit time of one element.
        let expected_dt = 0.5 * (l0 / 40.0) / (e / rho).sqrt();
        assert!((res.courant_dt_s - expected_dt).abs() / expected_dt < 1e-12);
    }

    /// Hardening must soften the rod relative to the perfectly plastic case:
    /// the same impact with `E_tan > 0` leaves a longer rod.
    #[test]
    fn hardening_increases_taylor_final_length() {
        let base = (0.0324_f64, 0.0032, 8930.0, 117.0e9, 400.0e6, 200.0);
        let plastic = run_taylor_impact_1d(
            base.0, base.1, base.2, base.3, base.4, 0.0, 2.0, base.5, 40, 1.0, 1.2e-4,
        )
        .unwrap();
        let hardening = run_taylor_impact_1d(
            base.0, base.1, base.2, base.3, base.4, 2.0e9, 2.0, base.5, 40, 1.0, 1.2e-4,
        )
        .unwrap();
        assert!(
            hardening.final_length_m > plastic.final_length_m,
            "hardening Lf {} should exceed perfectly plastic Lf {}",
            hardening.final_length_m,
            plastic.final_length_m
        );
    }

    #[test]
    fn erosion_counts_elements_once() {
        // Tiny erosion strain so elements fail early; the count must be
        // bounded by the element count and non-zero.
        let res =
            run_taylor_impact_1d(0.0324, 0.0032, 8930.0, 117.0e9, 400.0e6, 0.0, 1.0e-4, 200.0, 40, 1.0, 1.2e-4)
                .unwrap();
        assert!(res.eroded_elements <= 40, "eroded {}", res.eroded_elements);
        assert!(res.eroded_elements > 0, "expected some erosion");
        assert!(res.failure_model.contains("1e-4") || res.failure_model.contains("0.0001"));
    }

    /// A step long enough to crush an element through itself must be visible.
    ///
    /// `v0 = 40 km/s` is about 11x the elastic wave speed, so one Courant step
    /// moves the free node further than a whole element length and element 0
    /// inverts. The old `(x[e+1] - x[e]).max(1e-4 * dx0)` replaced that
    /// inversion with a small positive length -- a plausible -99.99 % strain --
    /// and the element survived another step looking intact.
    #[test]
    fn a_crushed_element_is_retired_and_counted_not_given_a_fake_length() {
        let res = run_taylor_impact_1d(
            0.0324, 0.0032, 8930.0, 117.0e9, 400.0e6, 0.0, 2.0, 40_000.0, 20, 1.0, 1.2e-5,
        )
        .unwrap();
        assert!(
            res.collapsed_elements > 0,
            "an inverted element must be counted: {res:?}"
        );
        assert!(
            res.failure_model.contains("collapse"),
            "the failure model must name the collapse: {}",
            res.failure_model
        );
        assert!(
            res.final_length_m.is_finite() && res.final_length_m >= 0.0,
            "final length {} must stay physical",
            res.final_length_m
        );

        // With a realistic erosion strain the elements retire on plastic strain
        // before they can invert, so the collapse counter stays at zero: the two
        // removal paths are distinct and a collapse means the step was too long.
        let eroding = run_taylor_impact_1d(
            0.0324, 0.0032, 8930.0, 117.0e9, 400.0e6, 0.0, 0.05, 200.0, 40, 1.0, 1.2e-4,
        )
        .unwrap();
        assert_eq!(
            eroding.collapsed_elements, 0,
            "{}",
            eroding.failure_model
        );
        assert!(eroding.eroded_elements > 0, "{}", eroding.failure_model);
    }
}
