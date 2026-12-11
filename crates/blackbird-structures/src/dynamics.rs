//! Phase 5: Vibration & Dynamics — harmonic response, random vibration (PSD
//! spectral moments, peak rate, and the Dirlik rainflow-range density),
//! response spectrum (SRSS / CQC), and Newmark-beta transient integration.
//!
//! The random-vibration path integrates `|H(f)|^2 S_ff(f)` over a tabulated force
//! PSD and reports the displacement spectral moments on DOF 0. The Dirlik
//! (1985) closed-form rainflow-range density is implemented from those
//! moments; see `dirlik_rainflow_range_pdf` and `RandomPsdResult::dirlik`.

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

fn require_square(name: &str, data: &[f64], n: usize) -> Result<(), DynamicsError> {
    if data.len() != n * n {
        return Err(DynamicsError::InvalidInput(format!(
            "{name} must hold n*n = {} entries, got {}",
            n * n,
            data.len()
        )));
    }
    if let Some(idx) = data.iter().position(|v| !v.is_finite()) {
        return Err(DynamicsError::InvalidInput(format!("{name}[{idx}] is not finite")));
    }
    Ok(())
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
    require_square("k_mat", k_mat, n)?;
    require_square("m_mat", m_mat, n)?;
    if let Some(cm) = c_mat {
        require_square("c_mat", cm, n)?;
    }
    if f_real.len() != n {
        return Err(DynamicsError::InvalidInput(format!(
            "f_real must hold {n} entries, got {}",
            f_real.len()
        )));
    }
    if let Some(&f) = frequencies_hz.iter().find(|f| !(f.is_finite() && **f >= 0.0)) {
        return Err(DynamicsError::InvalidInput(format!(
            "frequency {f} must be finite and non-negative"
        )));
    }
    let mut sweep = Vec::with_capacity(frequencies_hz.len());
    let mut peak_f = frequencies_hz[0];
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
            if !mag.is_finite() {
                return Err(DynamicsError::InvalidInput(format!(
                    "harmonic response at {f_hz} Hz is not finite on DOF {i}: the \
                     (K - w^2 M + i w C) system is singular, which is what an \
                     undamped resonance looks like. Add damping or move the \
                     frequency off the natural frequency."
                )));
            }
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
pub struct DirlikResult {
    /// `alpha = m1 / sqrt(m0 m2)` in `[0, 1]` (0 for a narrow-band process).
    pub alpha: f64,
    /// `gamma = m0 m2 / m1^2` (Dirlik's bandwidth parameter), `>= 1`.
    pub gamma: f64,
    /// `x0 = dt/alpha * ...` scale: `x* = (gamma-1) * 2 * sqrt(m0) / gamma`.
    pub x_scale_m: f64,
    /// Rainflow-range rate `nu_d = alpha * sqrt(m2/m0) / (2*pi)` cycles/s.
    pub range_rate_hz: f64,
    /// Damage-equivalent rate for slope `m_slope`: `nu_d * E[S^(m_slope)]`
    /// folded into `equivalent_range_rate`. For the common `m_slope = 3`
    /// this is `nu_d * (2*sqrt(2*m0))^3 * Gamma-factor` from the density.
    pub equivalent_range_rate_hz: f64,
}

/// Dirlik (1985) rainflow-range density in the normalised range `Z = S/(2 sqrt(m0))`.
/// The density is the published three-term form divided by its own integral,
/// so it integrates to 1 over `S >= 0` by construction.
fn dirlik_pz(z: f64, alpha: f64, gamma: f64) -> f64 {
    let r_z = 1.0 - gamma + (gamma - (gamma - 1.0).abs()) * (-gamma * z).exp();
    let gauss = (-0.5 * z * z).exp();
    let term_a = r_z * gauss / (2.0 * PI).sqrt();
    let term_b = (gamma / alpha) * (-gamma * z / alpha).exp();
    let term_c = ((gamma - 1.0) / (alpha * alpha)) * z * gauss / (2.0 * PI).sqrt();
    term_a + term_b + term_c
}

fn dirlik_z_integral(alpha: f64, gamma: f64) -> f64 {
    let n = 8000usize;
    let z_max = 16.0_f64;
    let dz = z_max / n as f64;
    let mut total = 0.0;
    for i in 0..n {
        let z = (i as f64 + 0.5) * dz;
        total += dirlik_pz(z, alpha, gamma) * dz;
    }
    total
}

/// Below this bandwidth the Dirlik form is numerically singular, not merely
/// inaccurate: `dirlik_pz` carries `gamma/alpha` and `(gamma-1)/alpha^2` terms.
/// A narrow-band process (`alpha -> 0`) is handled by its own limit, the
/// Rayleigh density `p(z) = z exp(-z^2/2)`, which is what Dirlik reduces to.
/// `1e-6` is far below any bandwidth a measured spectrum produces (`alpha` for
/// a typical offshore wind response is 0.2-0.9) and far above the point where
/// `1/alpha^2` overflows a double.
const DIRLIK_MIN_ALPHA: f64 = 1e-6;

/// `E[S^slope]` under the Dirlik range density, or under its Rayleigh limit for
/// a narrow-band process. Quadrature of the stated density on a fixed grid in
/// `Z = S/(2 sqrt(m0))`; `None` when the density cannot be normalised (a
/// non-positive or non-finite integral), which used to be hidden by a
/// `max(1e-12)` and produced a plausible-looking damage rate.
fn dirlik_range_moment(alpha: f64, gamma: f64, sqrt_m0: f64, slope: f64) -> Option<f64> {
    let (n, z_max) = (4000usize, 12.0_f64);
    let dz = z_max / n as f64;
    let narrow_band = alpha <= DIRLIK_MIN_ALPHA;
    let norm = if narrow_band { 1.0 } else { dirlik_z_integral(alpha, gamma) };
    if !norm.is_finite() || norm <= 0.0 {
        return None;
    }
    let mut moment = 0.0_f64;
    for i in 0..n {
        let z = (i as f64 + 0.5) * dz;
        let s = 2.0 * sqrt_m0 * z;
        // z density -> S density: dS = 2 sqrt(m0) dz, and the division by
        // 2 sqrt(m0) cancels in p(S) dS, leaving the z density times dz.
        let z_pdf = if narrow_band {
            z * (-0.5 * z * z).exp()
        } else {
            dirlik_pz(z, alpha, gamma) / norm
        };
        moment += z_pdf * s.powf(slope) * dz;
    }
    if !moment.is_finite() || moment < 0.0 {
        return None;
    }
    Some(moment)
}

/// Dirlik (1985) rainflow-range probability density `p(S)` for a Gaussian
/// process with spectral moments `m0, m1, m2` (Hz units). Returns `None`
/// for a degenerate moment set.
pub fn dirlik_rainflow_range_pdf(range_m: f64, m0: f64, m1: f64, m2: f64) -> Option<f64> {
    if !(m0 > 0.0 && m1 > 0.0 && m2 > 0.0 && range_m >= 0.0)
        || !m0.is_finite()
        || !m1.is_finite()
        || !m2.is_finite()
        || !range_m.is_finite()
    {
        return None;
    }
    let sqrt_m0 = m0.sqrt();
    let alpha = (m1 / (m0 * m2).sqrt()).clamp(0.0, 1.0);
    if alpha <= DIRLIK_MIN_ALPHA {
        let z = range_m / (2.0 * sqrt_m0);
        return Some((z / sqrt_m0) * (-0.5 * z * z).exp());
    }
    let gamma = m0 * m2 / (m1 * m1);
    let z = range_m / (2.0 * sqrt_m0);
    let norm = dirlik_z_integral(alpha, gamma);
    if !norm.is_finite() || norm <= 0.0 {
        return None;
    }
    Some(dirlik_pz(z, alpha, gamma) / norm / (2.0 * sqrt_m0))
}

/// Dirlik summary from spectral moments (Hz-based). `slope` is the S-N slope
/// exponent `m` used for the damage-equivalent rate.
pub fn dirlik_from_moments(m0: f64, m1: f64, m2: f64, m4: f64, slope: f64) -> Option<DirlikResult> {
    if !(m0 > 0.0 && m1 > 0.0 && m2 > 0.0 && m4 > 0.0 && slope > 0.0)
        || ![m0, m1, m2, m4, slope].iter().all(|v| v.is_finite())
    {
        return None;
    }
    let alpha = (m1 / (m0 * m2).sqrt()).clamp(0.0, 1.0);
    let gamma = m0 * m2 / (m1 * m1);
    if !gamma.is_finite() || gamma <= 0.0 {
        return None;
    }
    let sqrt_m0 = m0.sqrt();
    let x_scale = (gamma - 1.0).abs() * 2.0 * sqrt_m0 / gamma;
    let range_rate = alpha * (m2 / m0).sqrt() / (2.0 * PI);
    // E[S^slope] under the Dirlik density (its Rayleigh limit for a narrow
    // band), quadratured in Z below. A density that cannot be normalised is
    // `None`, never a clamped 1e-12 that invents a damage rate.
    let moment = dirlik_range_moment(alpha, gamma, sqrt_m0, slope)?;
    Some(DirlikResult {
        alpha,
        gamma,
        x_scale_m: x_scale,
        range_rate_hz: range_rate,
        equivalent_range_rate_hz: range_rate * moment,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RandomPsdResult {
    pub dof_rms_m: Vec<f64>,
    /// Spectral moments `m0`, `m1`, `m2`, `m4` of the displacement response on
    /// DOF 0 only (the moments of the other DOFs are not reported).
    pub spectral_moments_m0_m1_m2_m4: [f64; 4],
    /// Mean rate of peaks `sqrt(m4/m2)` on DOF 0, in Hz.
    #[serde(alias = "dirlik_equivalent_cycles_per_s")]
    pub peak_rate_hz: f64,
    /// Dirlik rainflow-range summary from the same moments (S-N slope 3).
    /// `None` when the moments are degenerate (zero response).
    #[serde(default)]
    pub dirlik: Option<DirlikResult>,
    pub method: String,
    pub results_hash: String,
}

/// Computes the RMS displacement response under a tabulated force PSD
/// `psd_n2_hz` (N^2/Hz) by integrating `|H(f)|^2 * S_ff(f)` with the trapezoid
/// rule on a strictly increasing, non-negative frequency grid, and reports the
/// displacement spectral moments and the peak rate on DOF 0.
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
    if n == 0 || f_unit.len() != n {
        return Err(DynamicsError::InvalidInput(format!(
            "f_unit must hold n = {n} entries, got {}",
            f_unit.len()
        )));
    }
    if let Some((idx, &f)) = frequencies_hz
        .iter()
        .enumerate()
        .find(|(i, f)| !(f.is_finite() && **f >= 0.0 && (*i == 0 || **f > frequencies_hz[i - 1])))
    {
        return Err(DynamicsError::InvalidInput(format!(
            "frequencies_hz[{idx}] = {f} must be finite, non-negative and strictly increasing"
        )));
    }
    if let Some((idx, &s)) = psd_n2_hz
        .iter()
        .enumerate()
        .find(|(_, s)| !(s.is_finite() && **s >= 0.0))
    {
        return Err(DynamicsError::InvalidInput(format!(
            "psd_n2_hz[{idx}] = {s} must be finite and non-negative"
        )));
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
    let peak_rate_hz = if m2 > 0.0 { (m4 / m2).sqrt() } else { 0.0 };
    let dirlik = dirlik_from_moments(m0[0], m1, m2, m4, 3.0);
    let results_hash = sha256_hex(&serde_json::to_vec(&dof_rms_m)?);
    Ok(RandomPsdResult {
        dof_rms_m,
        spectral_moments_m0_m1_m2_m4: [m0[0], m1, m2, m4],
        peak_rate_hz,
        dirlik,
        method: "PSD frequency integration (trapezoid); spectral moments, peak rate sqrt(m4/m2) and Dirlik rainflow ranges on DOF 0" 
            .to_string(),
        results_hash,
    })
}

/// Combines modal peak responses with SRSS or the Der Kiureghian CQC
/// correlation coefficient
/// `rho_ij = 8 z^2 (1+r) r^1.5 / ((1-r^2)^2 + 4 z^2 r (1+r)^2)`,
/// `r = min(f_i,f_j)/max(f_i,f_j)` (the coefficient is symmetric in its two
/// frequencies). `damping_ratio` must be in `(0, 1)`; at zero damping the
/// coefficient is `0/0` for repeated frequencies, so it is refused rather than
/// silently returning NaN.
pub fn combine_response_spectrum(
    modal_responses: &[f64],
    modal_freqs_hz: &[f64],
    damping_ratio: f64,
    method: ModalCombinationMethod,
) -> Result<f64, DynamicsError> {
    if modal_responses.is_empty() || modal_responses.len() != modal_freqs_hz.len() {
        return Err(DynamicsError::InvalidInput(
            "modal_responses and modal_freqs_hz must be non-empty and equal length".into(),
        ));
    }
    if let Some((idx, &r)) = modal_responses
        .iter()
        .enumerate()
        .find(|(_, r)| !(r.is_finite() && **r >= 0.0))
    {
        return Err(DynamicsError::InvalidInput(format!(
            "modal_responses[{idx}] = {r} must be finite and non-negative"
        )));
    }
    if let Some(&f) = modal_freqs_hz.iter().find(|f| !(f.is_finite() && **f > 0.0)) {
        return Err(DynamicsError::InvalidInput(format!(
            "modal frequency {f} must be finite and positive"
        )));
    }
    match method {
        ModalCombinationMethod::Srss => Ok(modal_responses.iter().map(|r| r * r).sum::<f64>().sqrt()),
        ModalCombinationMethod::Cqc => {
            if !(damping_ratio.is_finite() && damping_ratio > 0.0 && damping_ratio < 1.0) {
                return Err(DynamicsError::InvalidInput(format!(
                    "CQC damping_ratio = {damping_ratio} must lie strictly inside (0, 1)"
                )));
            }
            let z = damping_ratio;
            let mut sum = 0.0;
            for i in 0..modal_responses.len() {
                for j in 0..modal_responses.len() {
                    let rho_ij = if i == j {
                        1.0
                    } else {
                        let r = modal_freqs_hz[i].min(modal_freqs_hz[j])
                            / modal_freqs_hz[i].max(modal_freqs_hz[j]);
                        let num = 8.0 * z * z * (1.0 + r) * r.powf(1.5);
                        let den = (1.0 - r * r).powi(2)
                            + 4.0 * z * z * r * (1.0 + r).powi(2);
                        num / den
                    };
                    sum += rho_ij * modal_responses[i] * modal_responses[j];
                }
            }
            Ok(sum.sqrt())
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
    if u0.len() != n || v0.len() != n {
        return Err(DynamicsError::InvalidInput(
            "u0 and v0 must both hold n entries".into(),
        ));
    }
    if let Some((idx, row)) = f_history.iter().enumerate().find(|(_, row)| row.len() != n) {
        return Err(DynamicsError::InvalidInput(format!(
            "f_history[{idx}] has {} entries, expected {n}",
            row.len()
        )));
    }
    require_square("k_mat", k_mat, n)?;
    require_square("m_mat", m_mat, n)?;
    require_square("c_mat", c_mat, n)?;
    if let Some(&v) = u0.iter().chain(v0).chain(f_history.iter().flatten()).find(|v| !v.is_finite()) {
        return Err(DynamicsError::InvalidInput(format!("non-finite state or force entry {v}")));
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
    if (0..n).any(|i| !a0_sol[(i, 0)].is_finite()) {
        return Err(DynamicsError::InvalidInput(
            "initial acceleration is not finite: the mass matrix M is singular, so \
             every dynamic degree of freedom needs a non-zero mass. A massless DOF \
             cannot be time-integrated by Newmark-beta."
                .into(),
        ));
    }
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
            if !u_next[i].is_finite() {
                return Err(DynamicsError::InvalidInput(format!(
                    "step {step} produced a non-finite displacement on DOF {i}: the \
                     effective stiffness K + a0 M + a1 C is singular, which happens \
                     with a rigid-body mode or an unconstrained DOF."
                )));
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sdof(f_n: f64, zeta: f64, m: f64) -> (f64, f64, f64) {
        let w_n = 2.0 * PI * f_n;
        let k = m * w_n * w_n;
        (k, m, 2.0 * zeta * w_n * m)
    }

    /// One-DOF harmonic amplitude must equal the closed-form
    /// `F0 / sqrt((k - m w^2)^2 + (c w)^2)`.
    #[test]
    fn harmonic_sdof_matches_the_frequency_response() {
        let (k, m, c) = sdof(10.0, 0.05, 1.0);
        let f = 12.0_f64;
        let f0 = 3.0_f64;
        let w = 2.0 * PI * f;
        let expected = f0 / ((k - m * w * w).powi(2) + (c * w).powi(2)).sqrt();
        let res = solve_harmonic_sweep(1, &[k], &[m], Some(&[c]), (0.0, 0.0), &[f0], &[f]).unwrap();
        let got = res.sweep[0].amplitude_m[0];
        assert!((got - expected).abs() / expected < 1e-12, "{got} vs {expected}");
        // A pure stiffness force (f = 0) gives the static deflection.
        let stat = solve_harmonic_sweep(1, &[k], &[m], Some(&[c]), (0.0, 0.0), &[f0], &[0.0]).unwrap();
        assert!((stat.sweep[0].amplitude_m[0] - f0 / k).abs() < 1e-15);
        assert!((stat.sweep[0].phase_rad[0]).abs() < 1e-15);
    }

    #[test]
    fn harmonic_rejects_bad_shapes_and_frequencies() {
        let (k, m, c) = sdof(10.0, 0.05, 1.0);
        // k_mat has the wrong length for n = 2.
        assert!(solve_harmonic_sweep(2, &[k], &[m, 0.0, 0.0, m], Some(&[c]), (0.0, 0.0), &[0.0, 0.0], &[1.0]).is_err());
        // Force vector length mismatch.
        assert!(solve_harmonic_sweep(1, &[k], &[m], Some(&[c]), (0.0, 0.0), &[0.0, 0.0], &[1.0]).is_err());
        // Negative frequency.
        assert!(solve_harmonic_sweep(1, &[k], &[m], Some(&[c]), (0.0, 0.0), &[1.0], &[-1.0]).is_err());
        // Non-finite matrix entry.
        assert!(solve_harmonic_sweep(1, &[f64::NAN], &[m], Some(&[c]), (0.0, 0.0), &[1.0], &[1.0]).is_err());
    }

    /// With a zero force the peak is zero, but the reported peak frequency must
    /// still be a frequency from the sweep, never the sentinel 0.
    #[test]
    fn harmonic_zero_force_reports_a_real_frequency() {
        let (k, m, c) = sdof(10.0, 0.05, 1.0);
        let res = solve_harmonic_sweep(1, &[k], &[m], Some(&[c]), (0.0, 0.0), &[0.0], &[5.0, 10.0, 15.0]).unwrap();
        assert_eq!(res.peak_amplitude_m, 0.0);
        assert_eq!(res.peak_frequency_hz, 5.0);
    }

    #[test]
    fn dirlik_density_integrates_to_one_and_gives_a_rate() {
        // Broad-band moments from a unit response: m0=1, choose f moments.
        let (m0, m1, m2, m4) = (1.0_f64, 4.0_f64, 25.0_f64, 900.0_f64);
        let d = dirlik_from_moments(m0, m1, m2, m4, 3.0).expect("valid moments");
        assert!((d.alpha - 0.8).abs() < 1e-12, "alpha {}", d.alpha);
        assert!((d.gamma - 25.0 / 16.0).abs() < 1e-12, "gamma {}", d.gamma);
        assert!(d.range_rate_hz > 0.0);
        // Integrate the density numerically: it must be 1 over S >= 0.
        let n = 8000usize;
        let s_max = 12.0 * (2.0 * m0.sqrt());
        let ds = s_max / n as f64;
        let mut total = 0.0;
        for i in 0..n {
            let s = (i as f64 + 0.5) * ds;
            total += dirlik_rainflow_range_pdf(s, m0, m1, m2).unwrap() * ds;
        }
        assert!((total - 1.0).abs() < 0.02, "Dirlik density integrates to {total}");
        // Narrow-band limit (alpha -> 0): density stays valid and integrates to 1.
        let (m0n, m1n, m2n) = (1.0_f64, 0.01_f64, 1.0_f64);
        let mut total_n = 0.0;
        for i in 0..n {
            let s = (i as f64 + 0.5) * ds;
            total_n += dirlik_rainflow_range_pdf(s, m0n, m1n, m2n).unwrap_or(0.0) * ds;
        }
        assert!((total_n - 1.0).abs() < 0.05, "narrow-band density integrates to {total_n}");
        // Degenerate moments give None, never NaN.
        assert!(dirlik_rainflow_range_pdf(1.0, 0.0, 1.0, 1.0).is_none());
        assert!(dirlik_from_moments(0.0, 1.0, 1.0, 1.0, 3.0).is_none());

        // A non-finite moment used to pass the `> 0.0` test and produce NaN
        // inside the quadrature.
        assert!(dirlik_from_moments(f64::INFINITY, 1.0, 1.0, 1.0, 3.0).is_none());
        assert!(dirlik_rainflow_range_pdf(1.0, 1.0, f64::NAN, 1.0).is_none());
    }

    #[test]
    fn a_narrow_band_spectrum_uses_the_rayleigh_limit_not_a_floored_alpha() {
        // `alpha = m1 / sqrt(m0 m2) -> 0` for a narrow-band process, and the
        // Dirlik density carries `gamma/alpha` plus `(gamma-1)/alpha^2` terms, so
        // it is numerically singular there. The limit is the Rayleigh range
        // density, whose `m`-th moment is `2^(3m/2) m0^(m/2) Gamma(1+m/2)`
        // because `S = 2 sqrt(m0) z` and `E[z^m] = 2^(m/2) Gamma(1+m/2)`.
        // Checked against that closed form, so this is not a self-consistency
        // check of the quadrature.
        let (m0, slope) = (1.0_f64, 3.0_f64);
        let sqrt_m0 = m0.sqrt();
        let expected = 2.0_f64.powf(1.5 * slope) * m0.powf(0.5 * slope) * gamma_fn(1.0 + 0.5 * slope);
        let got = dirlik_range_moment(0.0, 1.0e18, sqrt_m0, slope)
            .expect("the Rayleigh limit is integrable");
        assert!(
            (got - expected).abs() / expected < 1e-3,
            "Rayleigh E[S^3] = {got}, closed form {expected}"
        );

        // The whole summary must be finite, not NaN from `1/alpha^2`.
        let d = dirlik_from_moments(m0, 1.0e-9, 1.0, 1.0, slope)
            .expect("a narrow-band moment set is valid");
        assert!(d.equivalent_range_rate_hz.is_finite() && d.equivalent_range_rate_hz > 0.0);
        assert!(d.x_scale_m.is_finite(), "x_scale {}", d.x_scale_m);

        // And the pdf agrees with the Rayleigh form at a sample point.
        let (m1n, m2n) = (1.0e-9_f64, 1.0_f64);
        let s = 1.5 * sqrt_m0;
        let z = s / (2.0 * sqrt_m0);
        let want = (z / sqrt_m0) * (-0.5 * z * z).exp();
        let p = dirlik_rainflow_range_pdf(s, m0, m1n, m2n).expect("narrow band is valid");
        assert!((p - want).abs() / want < 1e-9, "pdf {p} vs Rayleigh {want}");
    }

    /// Lanczos `ln(Gamma(x))` for the closed-form check above (x > 0).
    fn gamma_fn(x: f64) -> f64 {
        const G: [f64; 9] = [
            0.999_999_999_999_809_9,
            676.520_368_121_885_1,
            -1_259.139_216_722_402_8,
            771.323_428_777_653_1,
            -176.615_029_162_140_6,
            12.507_343_278_686_905,
            -0.138_571_095_265_720_12,
            9.984_369_578_019_572e-6,
            1.505_632_735_149_311_6e-7,
        ];
        if x < 0.5 {
            return std::f64::consts::PI / ((std::f64::consts::PI * x).sin() * gamma_fn(1.0 - x));
        }
        let x = x - 1.0;
        let mut a = G[0];
        let t = x + 7.5;
        for (i, &g) in G.iter().enumerate().skip(1) {
            a += g / (x + i as f64);
        }
        (2.0 * std::f64::consts::PI).sqrt() * t.powf(x + 0.5) * (-t).exp() * a
    }

    #[test]
    fn random_psd_rejects_negative_or_unsorted_input() {
        let (k, m, c) = sdof(20.0, 0.04, 2.0);
        let freqs = vec![1.0, 2.0, 3.0];
        // Negative PSD is not a physical input.
        assert!(solve_random_psd_sdof_or_system(1, &[k], &[m], Some(&[c]), (0.0, 0.0), &[1.0], &freqs, &[1.0, -2.0, 1.0]).is_err());
        // Descending frequencies make the trapezoid meaningless.
        assert!(solve_random_psd_sdof_or_system(1, &[k], &[m], Some(&[c]), (0.0, 0.0), &[1.0], &[3.0, 2.0, 1.0], &[1.0, 1.0, 1.0]).is_err());
        // Load vector length mismatch.
        assert!(solve_random_psd_sdof_or_system(1, &[k], &[m], Some(&[c]), (0.0, 0.0), &[1.0, 0.0], &freqs, &[1.0, 1.0, 1.0]).is_err());
        // A well-formed call still works and the reported m0 matches the RMS^2.
        let ok = solve_random_psd_sdof_or_system(1, &[k], &[m], Some(&[c]), (0.0, 0.0), &[1.0], &freqs, &[1.0, 1.0, 1.0]).unwrap();
        assert!((ok.spectral_moments_m0_m1_m2_m4[0] - ok.dof_rms_m[0].powi(2)).abs() < 1e-18);
    }

    /// CQC against the published Der Kiureghian coefficient for two modes
    /// 10 Hz and 12 Hz, zeta = 0.05, responses 1.0 and 0.5.
    ///   rho = 0.2298117..., U = sqrt(1 + 0.25 + 2 rho 0.5) = 1.216474...
    #[test]
    fn cqc_matches_der_kiureghian_and_is_symmetric() {
        let r1 = combine_response_spectrum(&[1.0, 0.5], &[10.0, 12.0], 0.05, ModalCombinationMethod::Cqc).unwrap();
        assert!((r1 - 1.216474).abs() < 1e-5, "CQC = {r1}");
        let r2 = combine_response_spectrum(&[0.5, 1.0], &[12.0, 10.0], 0.05, ModalCombinationMethod::Cqc).unwrap();
        assert!((r1 - r2).abs() < 1e-14, "CQC is not symmetric in the modes: {r1} vs {r2}");
        let srss = combine_response_spectrum(&[1.0, 0.5], &[10.0, 12.0], 0.05, ModalCombinationMethod::Srss).unwrap();
        assert!((srss - 1.25_f64.sqrt()).abs() < 1e-15);
        assert!(r1 > srss, "correlated modes must combine above SRSS");
    }

    #[test]
    fn cqc_refuses_inputs_that_would_divide_by_zero() {
        // Zero damping: rho is 0/0 for repeated frequencies.
        assert!(combine_response_spectrum(&[1.0, 1.0], &[10.0, 10.0], 0.0, ModalCombinationMethod::Cqc).is_err());
        assert!(combine_response_spectrum(&[1.0], &[0.0], 0.05, ModalCombinationMethod::Cqc).is_err());
        assert!(combine_response_spectrum(&[], &[], 0.05, ModalCombinationMethod::Srss).is_err());
        assert!(combine_response_spectrum(&[1.0, 2.0], &[1.0], 0.05, ModalCombinationMethod::Srss).is_err());
        assert!(combine_response_spectrum(&[-1.0], &[1.0], 0.05, ModalCombinationMethod::Srss).is_err());
    }

    /// Forced SDOF driven off resonance: the steady-state amplitude must match
    /// `F0 / sqrt((k - m w^2)^2 + (c w)^2)`. The free-decay gate never exercises
    /// the force term, so this covers it.
    #[test]
    fn newmark_forced_steady_state_matches_the_frequency_response() {
        let (k, m, c) = sdof(5.0, 0.05, 1.0);
        let f_drive = 7.0_f64;
        let w = 2.0 * PI * f_drive;
        let f0 = 1.0_f64;
        let dt = 1.0 / (100.0 * f_drive);
        let steps = 6000; // 60 drive cycles, ~13 decay times at zeta = 0.05
        let f_hist: Vec<Vec<f64>> = (0..steps)
            .map(|i| vec![f0 * (w * (i as f64) * dt).sin()])
            .collect();
        let res = solve_newmark_transient(1, &[k], &[m], &[c], &[0.0], &[0.0], &f_hist, dt).unwrap();
        let expected = f0 / ((k - m * w * w).powi(2) + (c * w).powi(2)).sqrt();
        let tail = &res.u_history[steps - 100..];
        let peak = tail.iter().map(|u| u[0].abs()).fold(0.0_f64, f64::max);
        let rel = (peak - expected).abs() / expected;
        assert!(rel < 0.01, "steady peak {peak} vs {expected} (rel {rel})");
        assert_eq!(res.times_s.len(), res.u_history.len());
    }

    /// An undamped SDOF driven exactly at its natural frequency makes
    /// `K - w^2 M` singular. The solve then yields non-finite values; that must be
    /// an error, not a quiet zero peak (`NaN > peak` is false, so the old code
    /// reported `peak_amplitude_m = 0` for a ringing structure).
    #[test]
    fn harmonic_undamped_resonance_is_an_error_not_a_zero_peak() {
        let (k, m, _c) = sdof(10.0, 0.0, 1.0);
        let err = solve_harmonic_sweep(1, &[k], &[m], Some(&[0.0]), (0.0, 0.0), &[1.0], &[10.0])
            .expect_err("undamped resonance must not report a zero peak");
        assert!(
            err.to_string().contains("singular"),
            "error must name the singular system: {err}"
        );
        // Damping resolves it; the same call must then succeed.
        let (k, m, c) = sdof(10.0, 0.05, 1.0);
        assert!(solve_harmonic_sweep(1, &[k], &[m], Some(&[c]), (0.0, 0.0), &[1.0], &[10.0]).is_ok());
    }

    /// Newmark-beta needs an invertible mass matrix to start (initial
    /// acceleration) and to build the effective stiffness.
    #[test]
    fn newmark_refuses_a_singular_mass_matrix() {
        let (k, _m, c) = sdof(5.0, 0.05, 1.0);
        // A massless second DOF: M = diag(1, 0).
        let err = solve_newmark_transient(
            2,
            &[k, 0.0, 0.0, k],
            &[1.0, 0.0, 0.0, 0.0],
            &[c, 0.0, 0.0, c],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[vec![0.0, 0.0], vec![0.0, 0.0]],
            0.01,
        )
        .expect_err("a massless DOF cannot be integrated");
        assert!(
            err.to_string().contains("mass matrix"),
            "error must name the mass matrix: {err}"
        );
    }

    #[test]
    fn newmark_rejects_inconsistent_inputs() {
        let (k, m, c) = sdof(5.0, 0.05, 1.0);
        let f_hist = vec![vec![0.0], vec![0.0]];
        // Force row shorter than n.
        assert!(solve_newmark_transient(2, &[k, 0.0, 0.0, k], &[m, 0.0, 0.0, m], &[c, 0.0, 0.0, c], &[0.0, 0.0], &[0.0, 0.0], &f_hist, 0.01).is_err());
        // initial displacement vector length mismatch.
        assert!(solve_newmark_transient(1, &[k], &[m], &[c], &[0.0, 0.0], &[0.0], &f_hist, 0.01).is_err());
        // Non-positive time step.
        assert!(solve_newmark_transient(1, &[k], &[m], &[c], &[0.0], &[0.0], &f_hist, 0.0).is_err());
        // Matrix length mismatch.
        assert!(solve_newmark_transient(2, &[k], &[m, 0.0, 0.0, m], &[c, 0.0, 0.0, c], &[0.0, 0.0], &[0.0, 0.0], &f_hist, 0.01).is_err());
    }
}
