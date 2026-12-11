//! Phase P6.3: Aeroacoustics — Ffowcs Williams-Hawkings (FWH) far-field
//! loading noise + 1D Helmholtz FEM acoustic duct modal solver.
//!
//! Scope, stated plainly:
//! - The far-field term is the **compact dipole** (loading) term only, with the
//!   retarded-time delay dropped (observer in the far field, source small compared
//!   with the acoustic wavelength). Thickness and quadrupole terms are not modelled.
//! - The input is an unsteady **force** history in newtons. Passing a pressure
//!   history in Pa is a unit error and will give a wrong level.

use faer::Mat;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AcousticsError {
    #[error("duct length must be positive and finite, got {0} m")]
    BadDuctLength(f64),
    #[error("speed of sound must be positive and finite, got {0} m/s")]
    BadSoundSpeed(f64),
    #[error("Helmholtz eigensolve failed: {0}")]
    EigenFailed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FwhResult {
    pub observer_distance_m: f64,
    pub p_rms_pa: f64,
    pub oaspl_db: f64,
    pub pressure_history_pa: Vec<f64>,
}

/// Computes far-field FWH loading-noise pressure `p'(t)` (Farassat 1A compact
/// dipole approximation) from an unsteady aerodynamic force history `force_history_n`
/// in newtons.
pub fn solve_fwh_compact_dipole(
    force_history_n: &[f64],
    dt_s: f64,
    observer_pos_m: [f64; 3],
    c_sound_m_s: f64,
) -> FwhResult {
    let r = (observer_pos_m[0].powi(2) + observer_pos_m[1].powi(2) + observer_pos_m[2].powi(2))
        .sqrt()
        .max(1e-3);
    let cos_theta = observer_pos_m[2] / r;
    let coeff = cos_theta / (4.0 * std::f64::consts::PI * c_sound_m_s * r);

    let mut p_hist = Vec::with_capacity(force_history_n.len());
    for i in 0..force_history_n.len() {
        let df_dt = if i == 0 && force_history_n.len() > 1 {
            (force_history_n[1] - force_history_n[0]) / dt_s
        } else if i + 1 == force_history_n.len() && i > 0 {
            (force_history_n[i] - force_history_n[i - 1]) / dt_s
        } else if force_history_n.len() > 2 {
            (force_history_n[i + 1] - force_history_n[i - 1]) / (2.0 * dt_s)
        } else {
            0.0
        };
        p_hist.push(coeff * df_dt);
    }

    let mean_sq = p_hist.iter().map(|p| p * p).sum::<f64>() / (p_hist.len().max(1) as f64);
    let p_rms_pa = mean_sq.sqrt();
    let p_ref = 20.0e-6_f64;
    let oaspl_db = if p_rms_pa > 1e-12 {
        20.0 * (p_rms_pa / p_ref).log10()
    } else {
        0.0
    };

    FwhResult {
        observer_distance_m: r,
        p_rms_pa,
        oaspl_db,
        pressure_history_pa: p_hist,
    }
}

/// Computes natural acoustic frequencies `f_n` (Hz) of a 1D closed-closed duct of length `L`
/// via linear FEM (`K * p = omega^2 * M * p`) using `faer` eigendecomposition.
///
/// Returns `AcousticsError` for a non-physical duct or sound speed instead of
/// panicking inside a eigensolver.
pub fn solve_helmholtz_duct_modes_hz(
    length_m: f64,
    c_sound_m_s: f64,
    n_el: usize,
) -> Result<Vec<f64>, AcousticsError> {
    if !length_m.is_finite() || length_m <= 0.0 {
        return Err(AcousticsError::BadDuctLength(length_m));
    }
    if !c_sound_m_s.is_finite() || c_sound_m_s <= 0.0 {
        return Err(AcousticsError::BadSoundSpeed(c_sound_m_s));
    }
    let n_el = n_el.max(4);
    let n_nodes = n_el + 1;
    let h = length_m / (n_el as f64);
    let mut k_mat = Mat::<f64>::zeros(n_nodes, n_nodes);
    let mut m_mat = Mat::<f64>::zeros(n_nodes, n_nodes);

    for e in 0..n_el {
        let ke = 1.0 / h;
        k_mat[(e, e)] += ke;
        k_mat[(e, e + 1)] -= ke;
        k_mat[(e + 1, e)] -= ke;
        k_mat[(e + 1, e + 1)] += ke;

        let m_diag = h / 3.0;
        let m_off = h / 6.0;
        m_mat[(e, e)] += m_diag;
        m_mat[(e, e + 1)] += m_off;
        m_mat[(e + 1, e)] += m_off;
        m_mat[(e + 1, e + 1)] += m_diag;
    }

    // Solve M^-1 K via symmetric Cholesky-free generalized transform M_lumped^(-1/2) K M_lumped^(-1/2)
    // or exact M^-1 K with `faer` self-adjoint eigensolver
    let m_inv_k = {
        let m_lu = faer::linalg::solvers::PartialPivLu::new(m_mat.as_ref());
        use faer::prelude::Solve;
        m_lu.solve(&k_mat)
    };
    let eig = m_inv_k
        .eigen()
        .map_err(|e| AcousticsError::EigenFailed(format!("{e:?}")))?;
    let mut freqs: Vec<f64> = eig
        .S()
        .column_vector()
        .iter()
        .filter_map(|c| {
            let lam = c.re;
            if lam > 1e-3 {
                Some(c_sound_m_s * lam.sqrt() / (2.0 * std::f64::consts::PI))
            } else {
                None
            }
        })
        .collect();
    freqs.sort_by(f64::total_cmp);
    Ok(freqs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwh_dipole_and_helmholtz_duct_modes_match_theory() {
        // Closed-closed 1 m duct at c = 343 m/s -> f_1 = 171.5 Hz, f_2 = 343.0 Hz
        let modes = solve_helmholtz_duct_modes_hz(1.0, 343.0, 40).expect("duct modes");
        let f1_ref = 343.0 / 2.0;
        let f2_ref = 343.0;
        assert!((modes[0] - f1_ref).abs() / f1_ref < 0.01, "f1={}", modes[0]);
        assert!((modes[1] - f2_ref).abs() / f2_ref < 0.01, "f2={}", modes[1]);

        // Non-physical input is a structured error, not a panic.
        assert!(matches!(
            solve_helmholtz_duct_modes_hz(0.0, 343.0, 20),
            Err(AcousticsError::BadDuctLength(_))
        ));
        assert!(matches!(
            solve_helmholtz_duct_modes_hz(1.0, -1.0, 20),
            Err(AcousticsError::BadSoundSpeed(_))
        ));

        // Sinusoidal lift at 50 Hz -> finite OASPL
        let dt = 0.001;
        let f_hist: Vec<f64> = (0..200)
            .map(|i| 10.0 * (2.0 * std::f64::consts::PI * 50.0 * (i as f64) * dt).sin())
            .collect();
        let fwh = solve_fwh_compact_dipole(&f_hist, dt, [0.0, 0.0, 10.0], 343.0);
        assert!(fwh.oaspl_db > 50.0 && fwh.oaspl_db < 130.0);
    }

    #[test]
    fn dipole_level_scales_with_force_rate() {
        // p' = cos(theta) / (4 pi c r) * dF/dt: doubling dF/dt must add 6.02 dB.
        let dt = 1e-3;
        let make = |amp: f64| -> Vec<f64> {
            (0..64)
                .map(|i| amp * (2.0 * std::f64::consts::PI * 100.0 * (i as f64) * dt).sin())
                .collect()
        };
        let a = solve_fwh_compact_dipole(&make(1.0), dt, [0.0, 0.0, 5.0], 343.0);
        let b = solve_fwh_compact_dipole(&make(2.0), dt, [0.0, 0.0, 5.0], 343.0);
        let delta_db = b.oaspl_db - a.oaspl_db;
        assert!((delta_db - 6.0206).abs() < 0.01, "delta={delta_db} dB");

        // ... and with the inverse distance: doubling the range drops it by the same amount.
        let far = solve_fwh_compact_dipole(&make(1.0), dt, [0.0, 0.0, 10.0], 343.0);
        let d2 = a.oaspl_db - far.oaspl_db;
        assert!((d2 - 6.0206).abs() < 0.01, "range delta={d2} dB");
    }
}
