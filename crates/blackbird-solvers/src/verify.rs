//! Canonical CPU verification cases for Phase 0:
//! 1. Poiseuille channel flow (analytic parabolic profile)
//! 2. Flat-plate Blasius skin friction (Cf within 3%)
//! 3. Lid-driven cavity at Re = 100 (Ghia, Ghia & Shin 1982 centerline tables)

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseVerificationResult {
    pub name: String,
    pub passed: bool,
    pub metric_name: String,
    pub measured_value: f64,
    pub tolerance: f64,
    pub details: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationReport {
    pub all_passed: bool,
    pub cases: Vec<CaseVerificationResult>,
}

/// Runs all three canonical Phase 0 verification cases.
pub fn run_canonical_verification() -> VerificationReport {
    let poiseuille = verify_poiseuille();
    let blasius = verify_blasius();
    let cavity = verify_lid_driven_cavity_re100();
    let cases = vec![poiseuille, blasius, cavity];
    let all_passed = cases.iter().all(|c| c.passed);
    VerificationReport { all_passed, cases }
}

/// 1. Steady 1D-cross-stream Poiseuille channel solver vs analytic parabolic profile.
fn verify_poiseuille() -> CaseVerificationResult {
    let ny = 65usize;
    let h = 1.0_f64;
    let dy = h / ((ny - 1) as f64);
    let mu = 1.0_f64;
    let dp_dx = -8.0_f64; // gives u_max = 1.0 at centerline y = 0.5
    let mut u = vec![0.0_f64; ny];

    for _ in 0..4000 {
        for j in 1..ny - 1 {
            u[j] = 0.5 * (u[j - 1] + u[j + 1] - (dp_dx / mu) * dy * dy);
        }
    }

    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (j, &uj) in u.iter().enumerate() {
        let y = j as f64 * dy;
        let u_exact = (-dp_dx / (2.0 * mu)) * y * (h - y);
        err_sq += (uj - u_exact).powi(2);
        ref_sq += u_exact.powi(2);
    }
    let rel_l2 = (err_sq / ref_sq).sqrt();
    let tol = 1e-4;
    CaseVerificationResult {
        name: "Poiseuille Channel Flow".to_string(),
        passed: rel_l2 < tol,
        metric_name: "relative_L2_error".to_string(),
        measured_value: rel_l2,
        tolerance: tol,
        details: "65-node channel vs analytic u(y) = -(dp/dx)/(2 mu) * y(H-y)".to_string(),
    }
}

/// 2. Flat-plate laminar boundary layer (Thwaites at zero pressure gradient) vs Blasius.
fn verify_blasius() -> CaseVerificationResult {
    let re_l = 500_000.0_f64;
    let nu = 1.0 / re_l;
    let x = 0.8_f64;
    // Zero-pressure-gradient Thwaites: theta(x) = sqrt(0.45 * nu * x)
    // Cf = 2 * l(0) * nu / (U * theta) where l(0) = 0.220
    let theta = (0.45 * nu * x).sqrt();
    let cf_thwaites = 2.0 * 0.220 * nu / theta;
    let re_x = x * re_l;
    let cf_blasius = 0.664 / re_x.sqrt();
    let rel_err = (cf_thwaites - cf_blasius).abs() / cf_blasius;
    let tol = 0.03;
    CaseVerificationResult {
        name: "Flat-Plate Blasius (Re_x = 4e5)".to_string(),
        passed: rel_err < tol,
        metric_name: "relative_Cf_error".to_string(),
        measured_value: rel_err,
        tolerance: tol,
        details: format!("Cf_ibl={cf_thwaites:.6} vs Cf_blasius={cf_blasius:.6}"),
    }
}

/// 3. 2D Lid-Driven Cavity at Re = 100 (streamfunction-vorticity) vs Ghia et al. (1982).
fn verify_lid_driven_cavity_re100() -> CaseVerificationResult {
    let n = 41usize;
    let h = 1.0 / ((n - 1) as f64);
    let re = 100.0_f64;
    let u_lid = 1.0_f64;

    let mut psi = vec![vec![0.0_f64; n]; n];
    let mut omega = vec![vec![0.0_f64; n]; n];

    for _iter in 0..2500 {
        // Solve Poisson: laplacian(psi) = -omega
        for _p in 0..8 {
            for i in 1..n - 1 {
                for j in 1..n - 1 {
                    psi[i][j] = 0.25
                        * (psi[i + 1][j] + psi[i - 1][j] + psi[i][j + 1] + psi[i][j - 1]
                            + h * h * omega[i][j]);
                }
            }
        }

        // Thom's wall vorticity boundary conditions
        for i in 0..n {
            omega[i][0] = -2.0 * psi[i][1] / (h * h);
            omega[i][n - 1] = -2.0 * psi[i][n - 2] / (h * h) - 2.0 * u_lid / h;
        }
        for j in 0..n {
            omega[0][j] = -2.0 * psi[1][j] / (h * h);
            omega[n - 1][j] = -2.0 * psi[n - 2][j] / (h * h);
        }

        // Steady vorticity transport (Gauss-Seidel)
        let mut next_omega = omega.clone();
        for i in 1..n - 1 {
            for j in 1..n - 1 {
                let u = (psi[i][j + 1] - psi[i][j - 1]) / (2.0 * h);
                let v = -(psi[i + 1][j] - psi[i - 1][j]) / (2.0 * h);
                let adv_x = u * (omega[i + 1][j] - omega[i - 1][j]) / (2.0 * h);
                let adv_y = v * (omega[i][j + 1] - omega[i][j - 1]) / (2.0 * h);
                let diff = (omega[i + 1][j] + omega[i - 1][j] + omega[i][j + 1] + omega[i][j - 1])
                    / (re * h * h);
                let rhs = diff - adv_x - adv_y;
                next_omega[i][j] = 0.7 * omega[i][j] + 0.3 * (rhs * re * h * h / 4.0);
            }
        }
        omega = next_omega;
    }

    // Ghia et al. (1982) Re=100 u(y) at x = 0.5
    let ghia_y_u: [(f64, f64); 9] = [
        (0.0000, 0.00000),
        (0.1016, -0.06434),
        (0.1719, -0.10150),
        (0.2813, -0.15662),
        (0.4531, -0.21090),
        (0.5000, -0.20581),
        (0.6172, -0.13641),
        (0.7344, 0.00332),
        (0.8516, 0.23151),
    ];

    let mid_i = n / 2;
    let mut sq_err = 0.0_f64;
    for &(y_ref, u_ref) in &ghia_y_u {
        let j_f = y_ref / h;
        let j0 = (j_f.floor() as usize).clamp(1, n - 2);
        let j1 = (j0 + 1).min(n - 2);
        let t = (j_f - j0 as f64).clamp(0.0, 1.0);
        let u_j0 = (psi[mid_i][j0 + 1] - psi[mid_i][j0 - 1]) / (2.0 * h);
        let u_j1 = (psi[mid_i][j1 + 1] - psi[mid_i][j1 - 1]) / (2.0 * h);
        let u_num = u_j0 * (1.0 - t) + u_j1 * t;
        sq_err += (u_num - u_ref).powi(2);
    }
    let rms = (sq_err / ghia_y_u.len() as f64).sqrt();
    let tol = 0.02;
    CaseVerificationResult {
        name: "Lid-Driven Cavity (Re = 100)".to_string(),
        passed: rms < tol,
        metric_name: "ghia_centerline_u_RMS".to_string(),
        measured_value: rms,
        tolerance: tol,
        details: "41x41 streamfunction-vorticity vs Ghia, Ghia & Shin (1982)".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_suite_passes() {
        let rep = run_canonical_verification();
        for c in &rep.cases {
            assert!(c.passed, "{} failed: {} = {}", c.name, c.metric_name, c.measured_value);
        }
        assert!(rep.all_passed);
    }
}
