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
        if gdof < n {
            is_constrained[gdof] = true;
            prescribed[gdof] = bc.value;
        }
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
        if gdof < n_dof {
            is_constrained[gdof] = true;
        }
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
        let max_a = phi_f.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1e-18);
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
