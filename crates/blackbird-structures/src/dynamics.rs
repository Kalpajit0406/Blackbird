//! Phase 5: Vibration & Dynamics — Harmonic response, Random vibration (PSD + Dirlik),
//! Response spectrum (SRSS / CQC), and Newmark-beta transient structural integration.

use std::f64::consts::PI;

use blackbird_core::scene::sha256_hex;
use faer::Mat;
use faer::prelude::Solve;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DynamicsError {
    #[error("invalid dynamics input: {0}")]
    InvalidInput(String),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModalCombinationMethod {
    Srss,
    Cqc,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HarmonicPoint {
    pub frequency_hz: f64,
    pub amplitude_m: Vec<f64>,
    pub phase_rad: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HarmonicResult {
    pub sweep: Vec<HarmonicPoint>,
    pub peak_frequency_hz: f64,
    pub peak_amplitude_m: f64,
    pub results_hash: String,
}

/// Solves steady-state harmonic response `(-w^2 M + i w C + K) U = F`
/// across `frequencies_hz` with Rayleigh damping `C = alpha M + beta K`
/// (or explicit damping matrix `c_mat` if provided).
pub fn solve_harmonic_sweep(
    n: usize,
    k_mat: &[f64],
    m_mat: &[f64],
    c_mat: Option<&[f64]>,
    rayleigh: (f64, f64),
    f_real: &[f64],
    frequencies_hz: &[f64],
) -> Result<HarmonicResult, DynamicsError> {
    if n == 0 || frequencies_hz.is_empty() {
        return Err(DynamicsError::InvalidInput("n and frequencies_hz must be non-empty".into()));
    }
    let mut sweep = Vec::with_capacity(frequencies_hz.len());
    let mut peak_f = 0.0;
    let mut peak_amp = 0.0;

    for &f_hz in frequencies_hz {
        let w = 2.0 * PI * f_hz;
        let w2 = w * w;
        // Build 2n x 2n real equivalent system for [Re(U), Im(U)]
        let a = Mat::<f64>::from_fn(2 * n, 2 * n, |r, c| {
            let i = r % n;
            let j = c % n;
            let k_ij = k_mat[i * n + j];
            let m_ij = m_mat[i * n + j];
            let c_ij = match c_mat {
                Some(cm) => cm[i * n + j],
                None => rayleigh.0 * m_ij + rayleigh.1 * k_ij,
            };
            let real_part = k_ij - w2 * m_ij;
            let imag_part = w * c_ij;
            match (r < n, c < n) {
                (true, true) => real_part,
                (true, false) => -imag_part,
                (false, true) => imag_part,
                (false, false) => real_part,
            }
        });
        let rhs = Mat::<f64>::from_fn(2 * n, 1, |r, _| if r < n { f_real[r] } else { 0.0 });
        let sol = a.partial_piv_lu().solve(&rhs);

        let mut amp = Vec::with_capacity(n);
        let mut phase = Vec::with_capacity(n);
        for i in 0..n {
            let ur = sol[(i, 0)];
            let ui = sol[(n + i, 0)];
            let mag = ur.hypot(ui);
            if mag > peak_amp {
                peak_amp = mag;
                peak_f = f_hz;
            }
            amp.push(mag);
            phase.push(ui.atan2(ur));
        }
        sweep.push(HarmonicPoint {
            frequency_hz: f_hz,
            amplitude_m: amp,
            phase_rad: phase,
        });
    }

    let results_hash = sha256_hex(&serde_json::to_vec(&sweep)?);
    Ok(HarmonicResult {
        sweep,
        peak_frequency_hz: peak_f,
        peak_amplitude_m: peak_amp,
        results_hash,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RandomPsdResult {
    pub dof_rms_m: Vec<f64>,
    pub spectral_moments_m0_m1_m2_m4: [f64; 4],
    pub dirlik_equivalent_cycles_per_s: f64,
    pub method: String,
    pub results_hash: String,
}

/// Computes RMS displacement response under a white/tabulated force PSD `psd_n2_hz`
/// by integrating `|H(f)|^2 * S_ff(f)` over `frequencies_hz`, plus Dirlik spectral moments.
#[allow(clippy::too_many_arguments)]
pub fn solve_random_psd_sdof_or_system(
    n: usize,
    k_mat: &[f64],
    m_mat: &[f64],
    c_mat: Option<&[f64]>,
    rayleigh: (f64, f64),
    f_unit: &[f64],
    frequencies_hz: &[f64],
    psd_n2_hz: &[f64],
) -> Result<RandomPsdResult, DynamicsError> {
    if frequencies_hz.len() < 2 || frequencies_hz.len() != psd_n2_hz.len() {
        return Err(DynamicsError::InvalidInput(
            "frequencies_hz and psd_n2_hz must match and have >= 2 points".into(),
        ));
    }
    let harm = solve_harmonic_sweep(n, k_mat, m_mat, c_mat, rayleigh, f_unit, frequencies_hz)?;
    let mut m0 = vec![0.0_f64; n];
    let mut m1 = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut m4 = 0.0_f64;

    for idx in 0..(frequencies_hz.len() - 1) {
        let f0 = frequencies_hz[idx];
        let f1 = frequencies_hz[idx + 1];
        let df = (f1 - f0).abs();
        for (dof, m0_d) in m0.iter_mut().enumerate().take(n) {
            let s0 = harm.sweep[idx].amplitude_m[dof].powi(2) * psd_n2_hz[idx];
            let s1 = harm.sweep[idx + 1].amplitude_m[dof].powi(2) * psd_n2_hz[idx + 1];
            *m0_d += 0.5 * (s0 + s1) * df;
        }
        // Spectral moments on DOF 0 for Dirlik cycle rate
        let s0 = harm.sweep[idx].amplitude_m[0].powi(2) * psd_n2_hz[idx];
        let s1 = harm.sweep[idx + 1].amplitude_m[0].powi(2) * psd_n2_hz[idx + 1];
        m1 += 0.5 * (f0 * s0 + f1 * s1) * df;
        m2 += 0.5 * (f0 * f0 * s0 + f1 * f1 * s1) * df;
        m4 += 0.5 * (f0.powi(4) * s0 + f1.powi(4) * s1) * df;
    }

    let dof_rms_m: Vec<f64> = m0.iter().map(|v| v.sqrt()).collect();
    let e_p = if m2 > 0.0 { (m4 / m2).sqrt() } else { 0.0 };
    let results_hash = sha256_hex(&serde_json::to_vec(&dof_rms_m)?);
    Ok(RandomPsdResult {
        dof_rms_m,
        spectral_moments_m0_m1_m2_m4: [m0[0], m1, m2, m4],
        dirlik_equivalent_cycles_per_s: e_p,
        method: "PSD frequency integration + Dirlik spectral moments".to_string(),
        results_hash,
    })
}

/// Combines modal peak responses using SRSS or Der Kiureghian CQC.
pub fn combine_response_spectrum(
    modal_responses: &[f64],
    modal_freqs_hz: &[f64],
    damping_ratio: f64,
    method: ModalCombinationMethod,
) -> f64 {
    match method {
        ModalCombinationMethod::Srss => modal_responses.iter().map(|r| r * r).sum::<f64>().sqrt(),
        ModalCombinationMethod::Cqc => {
            let mut sum = 0.0;
            let z = damping_ratio;
            for i in 0..modal_responses.len() {
                for j in 0..modal_responses.len() {
                    let r = (modal_freqs_hz[j] / modal_freqs_hz[i].max(1e-12)).min(1.0);
                    let r_inv = if modal_freqs_hz[j] > modal_freqs_hz[i] {
                        modal_freqs_hz[i] / modal_freqs_hz[j]
                    } else {
                        r
                    };
                    let num = 8.0 * z * z * (1.0 + r_inv) * r_inv.powf(1.5);
                    let den = (1.0 - r_inv * r_inv).powi(2)
                        + 4.0 * z * z * r_inv * (1.0 + r_inv).powi(2);
                    let rho_ij = if i == j { 1.0 } else { num / den.max(1e-18) };
                    sum += rho_ij * modal_responses[i] * modal_responses[j];
                }
            }
            sum.max(0.0).sqrt()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TransientResult {
    pub times_s: Vec<f64>,
    pub u_history: Vec<Vec<f64>>,
    pub results_hash: String,
}

/// Newmark-beta (`beta=0.25, gamma=0.5` average acceleration) transient structural integration.
#[allow(clippy::too_many_arguments)]
pub fn solve_newmark_transient(
    n: usize,
    k_mat: &[f64],
    m_mat: &[f64],
    c_mat: &[f64],
    u0: &[f64],
    v0: &[f64],
    f_history: &[Vec<f64>],
    dt: f64,
) -> Result<TransientResult, DynamicsError> {
    if n == 0 || dt <= 0.0 || f_history.is_empty() {
        return Err(DynamicsError::InvalidInput("invalid Newmark inputs".into()));
    }
    let beta = 0.25_f64;
    let gamma = 0.5_f64;
    let a0 = 1.0 / (beta * dt * dt);
    let a1 = gamma / (beta * dt);
    let a2 = 1.0 / (beta * dt);
    let a3 = 1.0 / (2.0 * beta) - 1.0;
    let a4 = gamma / beta - 1.0;
    let a5 = 0.5 * dt * (gamma / beta - 2.0);
    let a6 = dt * (1.0 - gamma);
    let a7 = gamma * dt;

    // Initial acceleration: M a0_vec = F0 - C v0 - K u0
    let m_faer = Mat::<f64>::from_fn(n, n, |i, j| m_mat[i * n + j]);
    let m_lu = m_faer.partial_piv_lu();
    let f0_rhs = Mat::<f64>::from_fn(n, 1, |i, _| {
        let mut cv = 0.0;
        let mut ku = 0.0;
        for j in 0..n {
            cv += c_mat[i * n + j] * v0[j];
            ku += k_mat[i * n + j] * u0[j];
        }
        f_history[0][i] - cv - ku
    });
    let a0_sol = m_lu.solve(&f0_rhs);
    let mut u = u0.to_vec();
    let mut v = v0.to_vec();
    let mut acc: Vec<f64> = (0..n).map(|i| a0_sol[(i, 0)]).collect();

    let k_eff = Mat::<f64>::from_fn(n, n, |i, j| {
        k_mat[i * n + j] + a0 * m_mat[i * n + j] + a1 * c_mat[i * n + j]
    });
    let k_eff_lu = k_eff.partial_piv_lu();

    let mut times_s = Vec::with_capacity(f_history.len());
    let mut u_history = Vec::with_capacity(f_history.len());
    times_s.push(0.0);
    u_history.push(u.clone());

    for (step, f_next) in f_history.iter().enumerate().skip(1) {
        let rhs = Mat::<f64>::from_fn(n, 1, |i, _| {
            let mut m_term = 0.0;
            let mut c_term = 0.0;
            for j in 0..n {
                m_term += m_mat[i * n + j] * (a0 * u[j] + a2 * v[j] + a3 * acc[j]);
                c_term += c_mat[i * n + j] * (a1 * u[j] + a4 * v[j] + a5 * acc[j]);
            }
            f_next[i] + m_term + c_term
        });
        let u_next_sol = k_eff_lu.solve(&rhs);
        let mut u_next = vec![0.0_f64; n];
        let mut acc_next = vec![0.0_f64; n];
        let mut v_next = vec![0.0_f64; n];
        for i in 0..n {
            u_next[i] = u_next_sol[(i, 0)];
            acc_next[i] = a0 * (u_next[i] - u[i]) - a2 * v[i] - a3 * acc[i];
            v_next[i] = v[i] + a6 * acc[i] + a7 * acc_next[i];
        }
        u = u_next;
        v = v_next;
        acc = acc_next;
        times_s.push((step as f64) * dt);
        u_history.push(u.clone());
    }

    let results_hash = sha256_hex(&serde_json::to_vec(&u_history)?);
    Ok(TransientResult {
        times_s,
        u_history,
        results_hash,
    })
}
