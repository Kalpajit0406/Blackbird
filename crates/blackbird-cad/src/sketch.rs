//! Phase P7.1: SolidWorks-style 2D Parametric Sketcher & Constraint Solver
//! (damped Gauss-Newton / Levenberg-Marquardt solver over geometric & dimensional constraints).

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SketchError {
    #[error("point id {0} not found in sketch")]
    UnknownPoint(usize),
    #[error("sketch constraint solver did not converge (residual {0:.3e})")]
    DidNotConverge(f64),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SketchPoint {
    pub id: usize,
    pub x: f64,
    pub y: f64,
    pub fixed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SketchConstraint {
    Coincident { a: usize, b: usize },
    Distance { a: usize, b: usize, dist: f64 },
    Horizontal { a: usize, b: usize },
    Vertical { a: usize, b: usize },
    Parallel { a1: usize, a2: usize, b1: usize, b2: usize },
    Perpendicular { a1: usize, a2: usize, b1: usize, b2: usize },
    EqualLength { a1: usize, a2: usize, b1: usize, b2: usize },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Sketch2d {
    pub points: Vec<SketchPoint>,
    pub constraints: Vec<SketchConstraint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SketchSolveReport {
    pub converged: bool,
    pub iterations: usize,
    pub final_residual: f64,
    pub free_dofs: usize,
}

impl Sketch2d {
    fn index_of(&self, id: usize) -> Result<usize, SketchError> {
        self.points
            .iter()
            .position(|p| p.id == id)
            .ok_or(SketchError::UnknownPoint(id))
    }

    /// Solves all 2D geometric and dimensional constraints via damped Gauss-Newton.
    pub fn solve(&mut self, max_iters: usize, tol: f64) -> Result<SketchSolveReport, SketchError> {
        // Map free point coordinates to variable indices
        let mut var_map = Vec::new();
        for (i, pt) in self.points.iter().enumerate() {
            if !pt.fixed {
                var_map.push((i, 0usize));
                var_map.push((i, 1usize));
            }
        }
        let n_vars = var_map.len();
        let n_eq = self.constraints.len();
        if n_vars == 0 || n_eq == 0 {
            let res = self.max_abs_residual()?;
            return Ok(SketchSolveReport {
                converged: res <= tol,
                iterations: 0,
                final_residual: res,
                free_dofs: n_vars,
            });
        }

        let mut iters = 0usize;
        for it in 0..max_iters.max(1) {
            iters = it + 1;
            let r = self.eval_residuals()?;
            let last_res = r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if last_res <= tol {
                return Ok(SketchSolveReport {
                    converged: true,
                    iterations: iters,
                    final_residual: last_res,
                    free_dofs: n_vars,
                });
            }

            // Finite-difference Jacobian J (n_eq x n_vars)
            let eps = 1e-7_f64;
            let mut jac = vec![vec![0.0_f64; n_vars]; n_eq];
            for (col, &(pidx, coord)) in var_map.iter().enumerate() {
                let save = if coord == 0 {
                    self.points[pidx].x
                } else {
                    self.points[pidx].y
                };
                if coord == 0 {
                    self.points[pidx].x = save + eps;
                } else {
                    self.points[pidx].y = save + eps;
                }
                let rp = self.eval_residuals()?;
                if coord == 0 {
                    self.points[pidx].x = save;
                } else {
                    self.points[pidx].y = save;
                }
                for row in 0..n_eq {
                    jac[row][col] = (rp[row] - r[row]) / eps;
                }
            }

            // Normal equations (J^T J + lambda I) dx = -J^T r
            let lambda = 1e-6_f64;
            let mut a_mat = vec![vec![0.0_f64; n_vars]; n_vars];
            let mut b_vec = vec![0.0_f64; n_vars];
            for i in 0..n_vars {
                a_mat[i][i] = lambda;
                for row in 0..n_eq {
                    b_vec[i] -= jac[row][i] * r[row];
                    for j in 0..n_vars {
                        a_mat[i][j] += jac[row][i] * jac[row][j];
                    }
                }
            }
            let dx = solve_dense_linear(&mut a_mat, &mut b_vec);
            for (col, &(pidx, coord)) in var_map.iter().enumerate() {
                if coord == 0 {
                    self.points[pidx].x += dx[col];
                } else {
                    self.points[pidx].y += dx[col];
                }
            }
        }

        let last_res = self.max_abs_residual()?;
        if last_res <= tol {
            Ok(SketchSolveReport {
                converged: true,
                iterations: iters,
                final_residual: last_res,
                free_dofs: n_vars,
            })
        } else {
            Err(SketchError::DidNotConverge(last_res))
        }
    }

    fn max_abs_residual(&self) -> Result<f64, SketchError> {
        Ok(self
            .eval_residuals()?
            .into_iter()
            .map(f64::abs)
            .fold(0.0_f64, f64::max))
    }

    fn eval_residuals(&self) -> Result<Vec<f64>, SketchError> {
        let mut res = Vec::with_capacity(self.constraints.len());
        for c in &self.constraints {
            match *c {
                SketchConstraint::Coincident { a, b } => {
                    let pa = &self.points[self.index_of(a)?];
                    let pb = &self.points[self.index_of(b)?];
                    res.push(((pa.x - pb.x).powi(2) + (pa.y - pb.y).powi(2)).sqrt());
                }
                SketchConstraint::Distance { a, b, dist } => {
                    let pa = &self.points[self.index_of(a)?];
                    let pb = &self.points[self.index_of(b)?];
                    let d = ((pa.x - pb.x).powi(2) + (pa.y - pb.y).powi(2)).sqrt();
                    res.push(d - dist);
                }
                SketchConstraint::Horizontal { a, b } => {
                    let pa = &self.points[self.index_of(a)?];
                    let pb = &self.points[self.index_of(b)?];
                    res.push(pb.y - pa.y);
                }
                SketchConstraint::Vertical { a, b } => {
                    let pa = &self.points[self.index_of(a)?];
                    let pb = &self.points[self.index_of(b)?];
                    res.push(pb.x - pa.x);
                }
                SketchConstraint::Parallel { a1, a2, b1, b2 } => {
                    let p1 = &self.points[self.index_of(a1)?];
                    let p2 = &self.points[self.index_of(a2)?];
                    let q1 = &self.points[self.index_of(b1)?];
                    let q2 = &self.points[self.index_of(b2)?];
                    res.push((p2.x - p1.x) * (q2.y - q1.y) - (p2.y - p1.y) * (q2.x - q1.x));
                }
                SketchConstraint::Perpendicular { a1, a2, b1, b2 } => {
                    let p1 = &self.points[self.index_of(a1)?];
                    let p2 = &self.points[self.index_of(a2)?];
                    let q1 = &self.points[self.index_of(b1)?];
                    let q2 = &self.points[self.index_of(b2)?];
                    res.push((p2.x - p1.x) * (q2.x - q1.x) + (p2.y - p1.y) * (q2.y - q1.y));
                }
                SketchConstraint::EqualLength { a1, a2, b1, b2 } => {
                    let p1 = &self.points[self.index_of(a1)?];
                    let p2 = &self.points[self.index_of(a2)?];
                    let q1 = &self.points[self.index_of(b1)?];
                    let q2 = &self.points[self.index_of(b2)?];
                    let la = ((p2.x - p1.x).powi(2) + (p2.y - p1.y).powi(2)).sqrt();
                    let lb = ((q2.x - q1.x).powi(2) + (q2.y - q1.y).powi(2)).sqrt();
                    res.push(la - lb);
                }
            }
        }
        Ok(res)
    }
}

fn solve_dense_linear(a: &mut [Vec<f64>], b: &mut [f64]) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let mut piv = k;
        let mut max_v = a[k][k].abs();
        for (r, row) in a.iter().enumerate().skip(k + 1) {
            if row[k].abs() > max_v {
                max_v = row[k].abs();
                piv = r;
            }
        }
        a.swap(k, piv);
        b.swap(k, piv);
        let diag = if a[k][k].abs() > 1e-14 { a[k][k] } else { 1e-14 };
        for i in (k + 1)..n {
            let f = a[i][k] / diag;
            let (head, tail) = a.split_at_mut(i);
            for (dst, &src) in tail[0][k..n].iter_mut().zip(head[k][k..n].iter()) {
                *dst -= f * src;
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i][j] * x[j];
        }
        let diag = if a[i][i].abs() > 1e-14 { a[i][i] } else { 1e-14 };
        x[i] = sum / diag;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sketch_solves_3_4_5_right_triangle_from_perturbed_initial_guess() {
        let mut sk = Sketch2d {
            points: vec![
                SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: true },
                SketchPoint { id: 1, x: 3.5, y: 0.4, fixed: false },
                SketchPoint { id: 2, x: 0.3, y: 4.5, fixed: false },
            ],
            constraints: vec![
                SketchConstraint::Horizontal { a: 0, b: 1 },
                SketchConstraint::Distance { a: 0, b: 1, dist: 3.0 },
                SketchConstraint::Vertical { a: 0, b: 2 },
                SketchConstraint::Distance { a: 1, b: 2, dist: 5.0 },
            ],
        };
        let rep = sk.solve(40, 1e-9).unwrap();
        assert!(rep.converged);
        assert!((sk.points[1].x - 3.0).abs() < 1e-8);
        assert!(sk.points[1].y.abs() < 1e-8);
        assert!(sk.points[2].x.abs() < 1e-8);
        assert!((sk.points[2].y - 4.0).abs() < 1e-8);
    }
}
