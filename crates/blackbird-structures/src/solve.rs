//! Linear, eigenvalue, and nonlinear solver drivers backed by `faer`.

use faer::{Mat, Side};
use faer::prelude::Solve;
use thiserror::Error;

use crate::assemble::{AssembledSystem, DirichletBc};

pub const DENSE_EIGEN_MAX_DOF: usize = 600;

#[derive(Debug, Error)]
pub enum SolveError {
    #[error("system has zero free DOFs")]
    NoFreeDofs,
    #[error("singular or ill-conditioned stiffness matrix (rigid-body mode or unconstrained DOF)")]
    SingularMatrix,
    #[error("non-finite solution detected")]
    NonFiniteSolution,
    #[error("dense eigensolver free DOF count {0} exceeds Phase 2 limit ({DENSE_EIGEN_MAX_DOF}); use iterative eigensolver (Phase 5)")]
    DenseEigenLimitExceeded(usize),
    #[error("mass/stiffness matrix is not positive definite for generalized eigenvalue solve")]
    EigenFactorizationFailed,
    #[error(
        "{method} did not reach tolerance {:.1e}: {iterations} iterations, relative residual {rel_residual:.3e}",
        .tolerance
    )]
    NotConverged {
        method: &'static str,
        iterations: usize,
        rel_residual: f64,
        tolerance: f64,
    },
    #[error(
        "generalized eigenvalue {mode} is {eigenvalue:.6e} (< 0): the assembled stiffness is \
         indefinite, so the model has a rigid-body mechanism or negative stiffness. Reporting it \
         as a 0 Hz frequency would look like a valid mode"
    )]
    IndefiniteStiffness { mode: usize, eigenvalue: f64 },
    #[error(
        "eigenvector {mode} cannot be normalized: the back-substitution gave an all-zero mode \
         shape (largest free-DOF component {max_component}), so no shape can be reported for it. \
         Scaling that against a floor would print a 1e18-sized 'mode' that looks real"
    )]
    ZeroModeShape { mode: usize, max_component: f64 },
    #[error("vector '{name}' must hold n = {n} entries, got {got}")]
    LengthMismatch {
        name: &'static str,
        n: usize,
        got: usize,
    },
    #[error(
        "Dirichlet BC on node {node} DOF {dof} maps to global DOF {gdof}, but the system has only \
         {n_dof} DOFs; the support would have been silently ignored"
    )]
    BcOutOfRange {
        node: usize,
        dof: usize,
        gdof: usize,
        n_dof: usize,
    },
}

#[derive(Debug, Clone)]
pub struct EigenOutput {
    pub eigenvalues: Vec<f64>,
    pub frequencies_hz: Vec<f64>,
    pub mode_shapes: Vec<Vec<f64>>,
}

#[derive(Debug, Clone)]
pub struct LinearSolveOutput {
    pub displacements: Vec<f64>,
    pub reactions: Vec<f64>,
}

/// Solves `K * u = F` with Dirichlet BCs via exact free/constrained partitioning
/// using `faer` partial-pivoted LU factorization, then computes `R = K * u - F`.
pub fn solve_linear_system(sys: &AssembledSystem) -> Result<LinearSolveOutput, SolveError> {
    let n = sys.n_dof;
    let mut is_constrained = vec![false; n];
    let mut prescribed = vec![0.0_f64; n];
    for bc in &sys.dirichlet {
        let gdof = bc.node * sys.dof_per_node + bc.dof;
        // An out-of-range BC used to be skipped, so the structure was solved
        // with that support missing and the result looked like a valid answer.
        if gdof >= n {
            return Err(SolveError::BcOutOfRange {
                node: bc.node,
                dof: bc.dof,
                gdof,
                n_dof: n,
            });
        }
        is_constrained[gdof] = true;
        prescribed[gdof] = bc.value;
    }

    let free_dofs: Vec<usize> = (0..n).filter(|&d| !is_constrained[d]).collect();
    if free_dofs.is_empty() {
        return Err(SolveError::NoFreeDofs);
    }

    let nf = free_dofs.len();
    let k_ff = Mat::<f64>::from_fn(nf, nf, |i, j| {
        sys.k_global[free_dofs[i] * n + free_dofs[j]]
    });

    // Check for zero diagonal rows before factorization
    for i in 0..nf {
        if k_ff[(i, i)].abs() <= 1e-18 {
            return Err(SolveError::SingularMatrix);
        }
    }

    let rhs = Mat::<f64>::from_fn(nf, 1, |i, _| {
        let gi = free_dofs[i];
        let mut val = sys.f_global[gi];
        for (gc, &c) in is_constrained.iter().enumerate() {
            if c {
                val -= sys.k_global[gi * n + gc] * prescribed[gc];
            }
        }
        val
    });

    let lu = k_ff.partial_piv_lu();
    let sol = lu.solve(&rhs);

    let mut u = prescribed;
    for (idx, &gi) in free_dofs.iter().enumerate() {
        let v = sol[(idx, 0)];
        if !v.is_finite() {
            return Err(SolveError::NonFiniteSolution);
        }
        u[gi] = v;
    }

    // Reactions R = K * u - F
    let mut reactions = vec![0.0_f64; n];
    for (i, rx) in reactions.iter_mut().enumerate() {
        let mut ku = 0.0;
        for (j, &uj) in u.iter().enumerate() {
            ku += sys.k_global[i * n + j] * uj;
        }
        let r = ku - sys.f_global[i];
        *rx = if is_constrained[i] { r } else { 0.0 };
    }

    Ok(LinearSolveOutput {
        displacements: u,
        reactions,
    })
}

/// Solves generalized symmetric eigenvalue problem `K * phi = lambda * M * phi`
/// for constrained systems using `faer` Cholesky + symmetric eigendecomposition.
/// Fails loudly if free DOFs exceed `DENSE_EIGEN_MAX_DOF`.
pub fn solve_generalized_eigen(
    k_global: &[f64],
    m_global: &[f64],
    n_dof: usize,
    dof_per_node: usize,
    dirichlet: &[DirichletBc],
    n_modes: usize,
) -> Result<EigenOutput, SolveError> {
    let mut is_constrained = vec![false; n_dof];
    for bc in dirichlet {
        let gdof = bc.node * dof_per_node + bc.dof;
        if gdof >= n_dof {
            return Err(SolveError::BcOutOfRange {
                node: bc.node,
                dof: bc.dof,
                gdof,
                n_dof,
            });
        }
        is_constrained[gdof] = true;
    }
    let free_dofs: Vec<usize> = (0..n_dof).filter(|&d| !is_constrained[d]).collect();
    let nf = free_dofs.len();
    if nf == 0 {
        return Err(SolveError::NoFreeDofs);
    }
    if nf > DENSE_EIGEN_MAX_DOF {
        return Err(SolveError::DenseEigenLimitExceeded(nf));
    }

    let k_ff = Mat::<f64>::from_fn(nf, nf, |i, j| {
        0.5 * (k_global[free_dofs[i] * n_dof + free_dofs[j]]
            + k_global[free_dofs[j] * n_dof + free_dofs[i]])
    });
    let m_ff = Mat::<f64>::from_fn(nf, nf, |i, j| {
        0.5 * (m_global[free_dofs[i] * n_dof + free_dofs[j]]
            + m_global[free_dofs[j] * n_dof + free_dofs[i]])
    });

    let llt = m_ff
        .llt(Side::Lower)
        .map_err(|_| SolveError::EigenFactorizationFailed)?;
    let l = llt.L();
    // Solve L * Y = K_ff -> Y = L^-1 * K_ff, then L * A^T = Y^T -> A = L^-1 * K_ff * L^-T
    let mut y = k_ff.clone();
    for j in 0..nf {
        for i in 0..nf {
            let mut sum = y[(i, j)];
            for k in 0..i {
                sum -= l[(i, k)] * y[(k, j)];
            }
            y[(i, j)] = sum / l[(i, i)];
        }
    }
    let mut a_std = Mat::<f64>::zeros(nf, nf);
    for i in 0..nf {
        for j in 0..=i {
            let mut sum = y[(i, j)];
            for k in 0..j {
                sum -= l[(j, k)] * a_std[(i, k)];
            }
            let val = sum / l[(j, j)];
            a_std[(i, j)] = val;
            a_std[(j, i)] = val;
        }
    }

    let eig = a_std
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| SolveError::EigenFactorizationFailed)?;
    let evals = eig.S().column_vector();
    let evecs = eig.U();

    let mut pairs: Vec<(f64, usize)> = (0..nf).map(|i| (evals[i], i)).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let keep = n_modes.min(nf);
    let mut eigenvalues = Vec::with_capacity(keep);
    let mut frequencies_hz = Vec::with_capacity(keep);
    let mut mode_shapes = Vec::with_capacity(keep);

    for &(lam, col) in pairs.iter().take(keep) {
        // A negative eigenvalue used to be clamped to 0.0, which printed as a
        // 0 Hz "mode" and hid an indefinite stiffness matrix (a mechanism the
        // BCs do not remove, or negative stiffness).
        if lam < -1e-10 * lam.abs().max(1.0) {
            return Err(SolveError::IndefiniteStiffness {
                mode: eigenvalues.len(),
                eigenvalue: lam,
            });
        }
        let lam_pos = lam.max(0.0);
        eigenvalues.push(lam_pos);
        frequencies_hz.push(lam_pos.sqrt() / (2.0 * std::f64::consts::PI));

        // Back-substitute L^T * phi_f = v
        let mut phi_f = vec![0.0_f64; nf];
        for i in (0..nf).rev() {
            let mut sum = evecs[(i, col)];
            for k in (i + 1)..nf {
                sum -= l[(k, i)] * phi_f[k];
            }
            phi_f[i] = sum / l[(i, i)];
        }
        let max_a = phi_f.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_a <= 0.0 || !max_a.is_finite() {
            // An all-zero back-substitution cannot be normalized. The old
            // `max(1e-18)` scaled it to 1e18 and reported that as a mode shape.
            return Err(SolveError::ZeroModeShape {
                mode: mode_shapes.len(),
                max_component: max_a,
            });
        }
        let mut phi_full = vec![0.0_f64; n_dof];
        for (idx, &gi) in free_dofs.iter().enumerate() {
            phi_full[gi] = phi_f[idx] / max_a;
        }
        mode_shapes.push(phi_full);
    }

    Ok(EigenOutput {
        eigenvalues,
        frequencies_hz,
        mode_shapes,
    })
}

/// Phase 5 / 3A.1: Jacobi-preconditioned Conjugate Gradient solver for SPD systems
/// with optional warm-start initial guess `x_init` (`x_prev`). Returns `(x, iterations)`.
pub fn solve_cg_jacobi_warm(
    a: &[f64],
    b: &[f64],
    x_init: Option<&[f64]>,
    n: usize,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), SolveError> {
    if n == 0 {
        return Err(SolveError::NoFreeDofs);
    }
    if a.len() != n * n {
        return Err(SolveError::LengthMismatch {
            name: "a",
            n: n * n,
            got: a.len(),
        });
    }
    if b.len() != n {
        return Err(SolveError::LengthMismatch {
            name: "b",
            n,
            got: b.len(),
        });
    }
    if !(tol.is_finite() && tol > 0.0) {
        return Err(SolveError::NotConverged {
            method: "PCG (invalid tolerance)",
            iterations: 0,
            rel_residual: f64::NAN,
            tolerance: tol,
        });
    }
    let mut inv_diag = vec![0.0_f64; n];
    for i in 0..n {
        let d = a[i * n + i];
        if d.abs() <= 1e-18 {
            return Err(SolveError::SingularMatrix);
        }
        inv_diag[i] = 1.0 / d;
    }

    let mut x = match x_init {
        Some(init) if init.len() == n => init.to_vec(),
        Some(init) => {
            return Err(SolveError::LengthMismatch {
                name: "x_init",
                n,
                got: init.len(),
            })
        }
        None => vec![0.0_f64; n],
    };
    let mut r = vec![0.0_f64; n];
    for i in 0..n {
        let mut ax_i = 0.0;
        for (j, &xj) in x.iter().enumerate() {
            ax_i += a[i * n + j] * xj;
        }
        r[i] = b[i] - ax_i;
    }
    let mut z: Vec<f64> = (0..n).map(|i| inv_diag[i] * r[i]).collect();
    let mut p = z.clone();
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-18);
    let mut rz_old: f64 = r.iter().zip(z.iter()).map(|(ri, zi)| ri * zi).sum();

    for iter in 0..max_iter {
        let r_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if r_norm / b_norm <= tol {
            return Ok((x, iter));
        }
        if !r_norm.is_finite() {
            return Err(SolveError::NonFiniteSolution);
        }
        let mut ap = vec![0.0_f64; n];
        for (i, ap_i) in ap.iter_mut().enumerate() {
            let mut s = 0.0;
            for (j, &pj) in p.iter().enumerate() {
                s += a[i * n + j] * pj;
            }
            *ap_i = s;
        }
        let pap: f64 = p.iter().zip(ap.iter()).map(|(pi, api)| pi * api).sum();
        if pap.abs() <= 1e-30 {
            return Err(SolveError::SingularMatrix);
        }
        let alpha = rz_old / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            z[i] = inv_diag[i] * r[i];
        }
        let rz_new: f64 = r.iter().zip(z.iter()).map(|(ri, zi)| ri * zi).sum();
        let beta = rz_new / rz_old.max(1e-30); // floor: CG beta at an exactly-converged residual; rz_old == 0 ends the iteration
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz_old = rz_new;
    }
    // Exhausting the iteration budget is not convergence. The old code returned
    // `Ok((x, max_iter))`, so a caller could not tell a solved system from a
    // truncated one: the "solution" was whatever the last iteration produced.
    let rel_residual = r.iter().map(|v| v * v).sum::<f64>().sqrt() / b_norm;
    if rel_residual <= tol {
        Ok((x, max_iter))
    } else {
        Err(SolveError::NotConverged {
            method: "PCG (Jacobi)",
            iterations: max_iter,
            rel_residual,
            tolerance: tol,
        })
    }
}

/// Phase 5: Jacobi-preconditioned Conjugate Gradient solver for SPD systems
/// (cold start wrapper).
pub fn solve_cg_jacobi(
    a: &[f64],
    b: &[f64],
    n: usize,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, SolveError> {
    let (x, _) = solve_cg_jacobi_warm(a, b, None, n, tol, max_iter)?;
    Ok(x)
}

/// Phase 5: Inverse-iteration + Gram-Schmidt orthogonalization iterative eigensolver
/// for the lowest `n_modes` modes of `K * phi = lambda * M * phi` using `solve_cg_jacobi`.
pub fn solve_iterative_lowest_eigen(
    k: &[f64],
    m: &[f64],
    n: usize,
    n_modes: usize,
    max_iter: usize,
) -> Result<EigenOutput, SolveError> {
    let keep = n_modes.min(n);
    let mut eigenvalues = Vec::with_capacity(keep);
    let mut frequencies_hz = Vec::with_capacity(keep);
    let mut mode_shapes: Vec<Vec<f64>> = Vec::with_capacity(keep);

    for m_idx in 0..keep {
        let mut v: Vec<f64> = (0..n).map(|i| ((i + m_idx + 1) as f64).sin() + 1.0).collect();
        let mut lam = 0.0;
        for _ in 0..max_iter {
            // M-orthogonalize against previously found modes
            for prev in &mode_shapes {
                let mut v_m_p = 0.0;
                for i in 0..n {
                    for j in 0..n {
                        v_m_p += v[i] * m[i * n + j] * prev[j];
                    }
                }
                for (i, &pi) in prev.iter().enumerate() {
                    v[i] -= v_m_p * pi;
                }
            }
            let mut mv = vec![0.0_f64; n];
            for (i, mv_i) in mv.iter_mut().enumerate() {
                for (j, &vj) in v.iter().enumerate() {
                    *mv_i += m[i * n + j] * vj;
                }
            }
            let w = solve_cg_jacobi(k, &mv, n, 1e-10, 500)?;
            // Rayleigh quotient. `den = w^T M w` must be positive (M is a mass
            // matrix); `num = w^T K w` must be non-negative (K positive
            // semi-definite). Both were previously forced through `.max(...)`,
            // which turned an indefinite problem into a plausible frequency.
            let mut num = 0.0;
            let mut den = 0.0;
            for i in 0..n {
                for j in 0..n {
                    num += w[i] * k[i * n + j] * w[j];
                    den += w[i] * m[i * n + j] * w[j];
                }
            }
            if !(den.is_finite() && den > 0.0) {
                return Err(SolveError::EigenFactorizationFailed);
            }
            let rayleigh = num / den;
            if rayleigh < 0.0 {
                return Err(SolveError::IndefiniteStiffness {
                    mode: eigenvalues.len(),
                    eigenvalue: rayleigh,
                });
            }
            lam = rayleigh;
            let norm_m = den.sqrt();
            v = w.into_iter().map(|val| val / norm_m).collect();
        }
        eigenvalues.push(lam);
        frequencies_hz.push(lam.sqrt() / (2.0 * std::f64::consts::PI));
        mode_shapes.push(v);
    }

    Ok(EigenOutput {
        eigenvalues,
        frequencies_hz,
        mode_shapes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A budget too small to solve must fail, not return the last iterate as if
    /// it were the answer. The old code returned `Ok((x, max_iter))`.
    #[test]
    fn cg_budget_exhaustion_is_an_error_not_a_silent_answer() {
        // SP D 2x2, condition number ~4.
        let a = [4.0, 1.0, 1.0, 3.0];
        let b = [1.0, 2.0];
        // 20 iterations is plenty; the exact solution is reached in 2.
        let (x, iters) = solve_cg_jacobi_warm(&a, &b, None, 2, 1e-12, 20).unwrap();
        assert!(iters <= 2, "2x2 SPD should converge in <= 2 steps, took {iters}");
        assert!((4.0 * x[0] + x[1] - 1.0).abs() < 1e-10);
        assert!((x[0] + 3.0 * x[1] - 2.0).abs() < 1e-10);

        // One iteration at a tolerance it cannot reach must be reported.
        let err = solve_cg_jacobi_warm(&a, &b, None, 2, 1e-15, 1)
            .expect_err("one iteration cannot reach 1e-15 on a 2x2 SPD system");
        match err {
            SolveError::NotConverged { iterations, rel_residual, .. } => {
                assert_eq!(iterations, 1);
                assert!(rel_residual > 1e-15, "reported residual {rel_residual}");
            }
            other => panic!("expected NotConverged, got {other}"),
        }
    }

    #[test]
    fn cg_refuses_bad_shapes_and_guesses() {
        let a = [4.0, 1.0, 1.0, 3.0];
        let b = [1.0, 2.0];
        // Matrix shorter than n*n.
        assert!(matches!(
            solve_cg_jacobi(&[4.0, 1.0], &b, 2, 1e-12, 10),
            Err(SolveError::LengthMismatch { name: "a", .. })
        ));
        // Right-hand side shorter than n.
        assert!(matches!(
            solve_cg_jacobi(&a, &[1.0], 2, 1e-12, 10),
            Err(SolveError::LengthMismatch { name: "b", .. })
        ));
        // A warm start of the wrong length is a caller bug, not a cold start.
        assert!(matches!(
            solve_cg_jacobi_warm(&a, &b, Some(&[0.0]), 2, 1e-12, 10),
            Err(SolveError::LengthMismatch { name: "x_init", .. })
        ));
        // Zero diagonal.
        assert!(matches!(
            solve_cg_jacobi(&[0.0, 0.0, 0.0, 1.0], &b, 2, 1e-12, 10),
            Err(SolveError::SingularMatrix)
        ));
    }

    /// A BC on a DOF that does not exist is a bad model, not a support to skip.
    #[test]
    fn out_of_range_bc_is_refused_not_ignored() {
        use crate::assemble::{AssembledSystem, DirichletBc};
        let mut sys = AssembledSystem {
            n_dof: 4,
            dof_per_node: 2,
            k_global: vec![0.0; 16],
            f_global: vec![0.0; 4],
            dirichlet: vec![DirichletBc { node: 9, dof: 0, value: 0.0 }],
        };
        for i in 0..4 {
            sys.k_global[i * 4 + i] = 1.0;
        }
        assert!(matches!(
            solve_linear_system(&sys),
            Err(SolveError::BcOutOfRange { node: 9, .. })
        ));
        // A BC on a real DOF still solves.
        sys.dirichlet = vec![DirichletBc { node: 0, dof: 0, value: 0.0 }];
        assert!(solve_linear_system(&sys).is_ok());
        // The same guard applies to the eigenvalue path.
        assert!(matches!(
            solve_generalized_eigen(
                &[1.0, 0.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0, 1.0],
                2,
                1,
                &[DirichletBc { node: 5, dof: 0, value: 0.0 }],
                1
            ),
            Err(SolveError::BcOutOfRange { node: 5, .. })
        ));
    }

    /// A negative generalized eigenvalue means the assembled stiffness is
    /// indefinite. It used to be clamped to `0.0`, which printed as a valid
    /// 0 Hz mode.
    #[test]
    fn negative_generalized_eigenvalue_is_refused_not_clamped_to_zero() {
        // K indefinite (negative stiffness on the free DOF), M positive.
        let k = [-1.0];
        let m = [1.0];
        let err = solve_generalized_eigen(&k, &m, 1, 1, &[], 1)
            .expect_err("K = -1 is indefinite");
        assert!(
            matches!(err, SolveError::IndefiniteStiffness { .. }),
            "expected IndefiniteStiffness, got {err}"
        );
        // The same system with positive stiffness gives the closed-form
        // frequency sqrt(k/m) / 2 pi = 1/(2 pi).
        let out = solve_generalized_eigen(&[1.0], &m, 1, 1, &[], 1).unwrap();
        assert!((out.frequencies_hz[0] - 1.0 / (2.0 * std::f64::consts::PI)).abs() < 1e-12);
    }
}