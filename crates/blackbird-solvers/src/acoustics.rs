//! Phase P6.3: Aeroacoustics — Ffowcs Williams-Hawkings (FWH) far-field
//! loading/thickness noise + 1D Helmholtz FEM acoustic duct modal solver.

use faer::Mat;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FwhResult {
    pub observer_distance_m: f64,
    pub p_rms_pa: f64,
    pub oaspl_db: f64,
    pub pressure_history_pa: Vec<f64>,
}

/// Computes far-field FWH loading-noise pressure `p'(t)` (Farassat 1A compact
/// dipole approximation) from an unsteady aerodynamic force history `f_z(t)`.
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
pub fn solve_helmholtz_duct_modes_hz(length_m: f64, c_sound_m_s: f64, n_el: usize) -> Vec<f64> {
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
    let eig = m_inv_k.eigen().expect("Helmholtz eigen");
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
    freqs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwh_dipole_and_helmholtz_duct_modes_match_theory() {
        // Closed-closed 1 m duct at c = 343 m/s -> f_1 = 171.5 Hz, f_2 = 343.0 Hz
        let modes = solve_helmholtz_duct_modes_hz(1.0, 343.0, 40);
        let f1_ref = 343.0 / 2.0;
        let f2_ref = 343.0;
        assert!((modes[0] - f1_ref).abs() / f1_ref < 0.01, "f1={}", modes[0]);
        assert!((modes[1] - f2_ref).abs() / f2_ref < 0.01, "f2={}", modes[1]);

        // Sinusoidal lift at 50 Hz -> finite OASPL
        let dt = 0.001;
        let f_hist: Vec<f64> = (0..200)
            .map(|i| 10.0 * (2.0 * std::f64::consts::PI * 50.0 * (i as f64) * dt).sin())
            .collect();
        let fwh = solve_fwh_compact_dipole(&f_hist, dt, [0.0, 0.0, 10.0], 343.0);
        assert!(fwh.oaspl_db > 50.0 && fwh.oaspl_db < 130.0);
    }
}
