//! Linear, eigenvalue, and nonlinear solver drivers backed by `faer`.

use faer::Mat;
use faer::prelude::Solve;
use thiserror::Error;

use crate::assemble::AssembledSystem;

#[derive(Debug, Error)]
pub enum SolveError {
    #[error("system has zero free DOFs")]
    NoFreeDofs,
    #[error("singular or ill-conditioned stiffness matrix (rigid-body mode or unconstrained DOF)")]
    SingularMatrix,
    #[error("non-finite solution detected")]
    NonFiniteSolution,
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
