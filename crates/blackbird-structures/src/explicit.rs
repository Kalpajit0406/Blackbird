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
    pub rebound_velocity_mps: f64,
    pub results_hash: String,
}

/// Simulates an elastic sphere (radius `r_m`, mass `mass_kg`, `E`, `nu`) dropped
/// from `drop_height_m` onto a rigid plate (`g = 9.81 m/s^2`) using explicit
/// central-difference integration with Hertzian contact.
pub fn run_sphere_drop_test(
    r_m: f64,
    mass_kg: f64,
    e_pa: f64,
    nu: f64,
    drop_height_m: f64,
    dt_s: f64,
    duration_s: f64,
) -> Result<DropTestResult, ExplicitError> {
    if r_m <= 0.0 || mass_kg <= 0.0 || dt_s <= 0.0 || drop_height_m <= 0.0 {
        return Err(ExplicitError::InvalidParam(
            "radius, mass, dt, and drop_height must be positive".into(),
        ));
    }
    let e_star = e_pa / (1.0 - nu * nu);
    let k_hertz = (4.0 / 3.0) * e_star * r_m.sqrt();
    let v_impact = (2.0 * 9.81 * drop_height_m).sqrt();

    let mut z = 0.0_f64; // z = 0 at plate contact, +upward
    let mut v = -v_impact;
    let steps = (duration_s / dt_s).ceil() as usize;
    let mut peak_force = 0.0_f64;
    let mut max_pen = 0.0_f64;

    for _ in 0..steps {
        let pen = (-z).max(0.0);
        let f_contact = if pen > 0.0 { k_hertz * pen.powf(1.5) } else { 0.0 };
        peak_force = peak_force.max(f_contact);
        max_pen = max_pen.max(pen);
        let acc = (f_contact - mass_kg * 9.81) / mass_kg;
        // Symplectic / central-difference velocity-Verlet update
        v += acc * dt_s;
        z += v * dt_s;
        if z > 0.0 && v > 0.0 && peak_force > 0.0 {
            break;
        }
    }

    let results_hash = sha256_hex(&serde_json::to_vec(&(peak_force, max_pen))?);
    Ok(DropTestResult {
        dt_s,
        peak_contact_force_n: peak_force,
        max_penetration_m: max_pen,
        rebound_velocity_mps: v,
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
    let steps = (duration_s / dt_courant).ceil() as usize;

    for _ in 0..steps {
        let mut f_int = vec![0.0_f64; n_nodes];
        for e in 0..n_el {
            if !active[e] {
                continue;
            }
            let len_cur = (x[e + 1] - x[e]).max(1e-4 * dx0);
            let eng_strain = (len_cur - dx0) / dx0;
            let s_trial = e_pa * (eng_strain - eps_p[e]);
            let stress = if s_trial.abs() <= sigma_y_pa {
                s_trial
            } else {
                let d_ep = (s_trial.abs() - sigma_y_pa) / (e_pa + e_tan_pa);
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
        // Central difference update; rigid wall at x >= 0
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
        failure_model: format!("equivalent_plastic_strain >= {erosion_strain}"),
        results_hash,
    })
}
