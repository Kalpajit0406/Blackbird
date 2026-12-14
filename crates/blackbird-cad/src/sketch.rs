//! Phase P7.1: SolidWorks-style 2D parametric sketcher and constraint solver.
//! Levenberg–Marquardt over geometric and dimensional constraints, with
//! adaptive damping, step rejection, and a rank-based remaining-mobility count.

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SketchError {
    #[error("point id {0} not found in sketch")]
    UnknownPoint(usize),
    #[error("sketch constraint solver did not converge (residual {0:.3e})")]
    DidNotConverge(f64),
    #[error("sketch constraint solver stalled: no damping trial reduced the residual (residual {residual:.3e}, damping {damping:.3e})")]
    Stalled { residual: f64, damping: f64 },
    #[error("sketch solve tolerance must be finite and positive (got {0})")]
    BadTolerance(f64),
    #[error("sketch distance constraint on points {a} and {b} is not positive (got {dist})")]
    BadDistance { a: usize, b: usize, dist: f64 },
}

/// Levenberg–Marquardt damping bounds and per-iteration trial count.
const LM_LAMBDA_MIN: f64 = 1e-12;
const LM_LAMBDA_MAX: f64 = 1e12;
const LM_MAX_DAMPING_TRIES: usize = 40;

/// Smallest relative pivot magnitude that counts as an independent constraint
/// row when the sketch's mobility is measured.
///
/// The Jacobian is a forward difference with `eps = 1e-7`, so its entries carry
/// roughly `1e-8` relative error; a smaller rank tolerance would treat that
/// difference noise as independent rows and over-report `free_dofs`.
const MIN_RELATIVE_PIVOT_TOL: f64 = 1e-12;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SketchPoint {
    pub id: usize,
    pub x: f64,
    pub y: f64,
    pub fixed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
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

    /// Solves all 2D geometric and dimensional constraints by
    /// Levenberg–Marquardt: the damping `lambda` is adapted each iteration and
    /// a step that increases the residual is rejected and retried with more
    /// damping. A fixed small damping (a plain Gauss–Newton step) can overshoot
    /// on a nonlinear constraint and diverge, and it cannot recover.
    ///
    /// `free_dofs` in the report is the remaining mobility
    /// `n_vars - rank(J)`, not the number of free coordinates: a sketch whose
    /// coordinates are all constrained by its constraint set has no DOF left.
    pub fn solve(&mut self, max_iters: usize, tol: f64) -> Result<SketchSolveReport, SketchError> {
        if !tol.is_finite() || tol <= 0.0 {
            return Err(SketchError::BadTolerance(tol));
        }
        // Map free point coordinates to variable indices
        let mut var_map = Vec::new();
        for (i, pt) in self.points.iter().enumerate() {
            if !pt.fixed {
                var_map.push((i, 0usize));
                var_map.push((i, 1usize));
            }
        }
        let n_vars = var_map.len();
        // Residual rows, not constraints: Coincident contributes two
        // rows (dx and dy), every other constraint one. Counting
        // constraints here truncated the Jacobian's second Coincident
        // row out of the normal equations.
        let n_eq = self.eval_residuals()?.len();
        if n_vars == 0 || n_eq == 0 {
            let res = self.max_abs_residual()?;
            let rank = if n_eq == 0 { 0 } else { self.jacobian_rank(&var_map, tol)? };
            return Ok(SketchSolveReport {
                converged: res <= tol,
                iterations: 0,
                final_residual: res,
                free_dofs: n_vars - rank,
            });
        }

        let mut iters = 0usize;
        let mut lambda = 1e-3_f64;
        'outer: for it in 0..max_iters.max(1) {
            iters = it + 1;
            let r = self.eval_residuals()?;
            let cost = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            let max_res = r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if max_res <= tol {
                let rank = self.jacobian_rank(&var_map, tol)?;
                return Ok(SketchSolveReport {
                    converged: true,
                    iterations: iters,
                    final_residual: max_res,
                    free_dofs: n_vars - rank,
                });
            }

            // Finite-difference Jacobian J (n_eq x n_vars)
            let jac = self.jacobian(&var_map, &r)?;
            // Step size scaled by the coordinate magnitude, so "the step did
            // nothing" is judged relative to the sketch's own size.
            let x_norm = self
                .points
                .iter()
                .map(|p| p.x.abs().max(p.y.abs()))
                .fold(1.0_f64, f64::max);

            // Try the LM step, raising the damping until the cost drops.
            let mut accepted = false;
            for _ in 0..LM_MAX_DAMPING_TRIES {
                let mut a_mat = vec![vec![0.0_f64; n_vars]; n_vars];
                let mut b_vec = vec![0.0_f64; n_vars];
                for i in 0..n_vars {
                    for row in 0..n_eq {
                        b_vec[i] -= jac[row][i] * r[row];
                        for j in 0..n_vars {
                            a_mat[i][j] += jac[row][i] * jac[row][j];
                        }
                    }
                }
                // Levenberg damping: `J^T J + lambda I`.
                //
                // Scaling the damping by the diagonal of `J^T J` (Marquardt)
                // is wrong for a sketch: an under-constrained sketch has a
                // rank-deficient `J^T J`, so a coordinate that no constraint
                // touches has a near-zero diagonal and the solve amplifies
                // that coordinate enormously. Measured case: one distance
                // constraint between two free points diverged on the very
                // first Marquardt step and then stalled at 5% residual.
                // Plain `lambda I` keeps the matrix positive definite with
                // condition proportional to `1 + ||J||^2 / lambda`.
                for (i, row) in a_mat.iter_mut().enumerate() {
                    row[i] += lambda;
                }
                let Some(dx) = solve_dense_linear(&mut a_mat, &mut b_vec) else {
                    lambda = (lambda * 10.0).min(LM_LAMBDA_MAX);
                    continue;
                };
                let step_norm = dx.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let saved: Vec<(usize, usize, f64)> = var_map
                    .iter()
                    .map(|&(p, c)| {
                        let v = if c == 0 { self.points[p].x } else { self.points[p].y };
                        (p, c, v)
                    })
                    .collect();
                for (col, &(pidx, coord)) in var_map.iter().enumerate() {
                    if coord == 0 {
                        self.points[pidx].x += dx[col];
                    } else {
                        self.points[pidx].y += dx[col];
                    }
                }
                let cost_new = self
                    .eval_residuals()?
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt();
                // Compare with a relative slack: at convergence the cost is
                // flat, and a strict `<=` rejects the rounding-level changes
                // that remain, which raises the damping until the trial gives
                // up even though the sketch is already solved.
                if cost_new.is_finite() && cost_new <= cost * (1.0 + 1e-14) {
                    lambda = (lambda * 0.3).max(LM_LAMBDA_MIN);
                    accepted = true;
                    // A step this small cannot make further progress, so the
                    // result is whatever the residual says it is.
                    if step_norm <= 1e-15 * x_norm {
                        break 'outer;
                    }
                    break;
                }
                for (p, c, v) in saved {
                    if c == 0 {
                        self.points[p].x = v;
                    } else {
                        self.points[p].y = v;
                    }
                }
                lambda = (lambda * 10.0).min(LM_LAMBDA_MAX);
            }
            if !accepted {
                let res = self.max_abs_residual()?;
                if res <= tol {
                    let rank = self.jacobian_rank(&var_map, tol)?;
                    return Ok(SketchSolveReport {
                        converged: true,
                        iterations: iters,
                        final_residual: res,
                        free_dofs: n_vars - rank,
                    });
                }
                return Err(SketchError::Stalled {
                    residual: res,
                    damping: lambda,
                });
            }
        }

        let last_res = self.max_abs_residual()?;
        if last_res <= tol {
            let rank = self.jacobian_rank(&var_map, tol)?;
            Ok(SketchSolveReport {
                converged: true,
                iterations: iters,
                final_residual: last_res,
                free_dofs: n_vars - rank,
            })
        } else {
            Err(SketchError::DidNotConverge(last_res))
        }
    }

    fn jacobian(&mut self, var_map: &[(usize, usize)], r0: &[f64]) -> Result<Vec<Vec<f64>>, SketchError> {
        let n_vars = var_map.len();
        let n_eq = r0.len();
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
                jac[row][col] = (rp[row] - r0[row]) / eps;
            }
        }
        Ok(jac)
    }

    /// Numeric rank of the constraint Jacobian, from a row echelon reduction
    /// with a relative pivot tolerance. This is what decides how much mobility
    /// the sketch has left.
    ///
    /// The Jacobian is formed by a forward difference with `eps = 1e-7`, so each
    /// entry carries a relative error around `1e-8`. A caller tolerance below
    /// [`MIN_RELATIVE_PIVOT_TOL`] would then accept pivots that are pure
    /// difference noise and report more mobility than the sketch has, so the
    /// rank test uses the larger of the two. This is a numerical resolution
    /// bound (stated here once), not a physics floor: the caller's `tol` is
    /// still what decides convergence.
    fn jacobian_rank(&mut self, var_map: &[(usize, usize)], tol: f64) -> Result<usize, SketchError> {
        if var_map.is_empty() {
            return Ok(0);
        }
        let r0 = self.eval_residuals()?;
        let jac = self.jacobian(var_map, &r0)?;
        let n_vars = var_map.len();
        let mut rows: Vec<Vec<f64>> = jac;
        let scale = rows
            .iter()
            .flat_map(|r| r.iter())
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        let pivot_tol = if scale > 0.0 {
            tol.max(MIN_RELATIVE_PIVOT_TOL) * scale
        } else {
            tol
        };
        let mut rank = 0usize;
        for col in 0..n_vars {
            let Some(piv) = (rank..rows.len()).max_by(|&a, &b| {
                rows[a][col]
                    .abs()
                    .partial_cmp(&rows[b][col].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            }) else {
                break;
            };
            if rows[piv][col].abs() <= pivot_tol {
                continue;
            }
            rows.swap(rank, piv);
            let head = rows[rank].clone();
            let inv = 1.0 / head[col];
            for row in rows.iter_mut().skip(rank + 1) {
                let f = row[col] * inv;
                if f != 0.0 {
                    for (j, h) in head.iter().enumerate().skip(col) {
                        row[j] -= f * h;
                    }
                }
            }
            rank += 1;
            if rank == rows.len() {
                break;
            }
        }
        Ok(rank)
    }

    fn max_abs_residual(&self) -> Result<f64, SketchError> {
        Ok(self
            .eval_residuals()?
            .into_iter()
            .map(f64::abs)
            .fold(0.0_f64, f64::max))
    }

    fn eval_residuals(&self) -> Result<Vec<f64>, SketchError> {
        let mut res = Vec::with_capacity(self.constraints.len() + 1);
        for c in &self.constraints {
            match *c {
                SketchConstraint::Coincident { a, b } => {
                    // Two rows, dx and dy: coincidence removes two
                    // degrees of freedom. The old single distance row
                    // had rank 1, so `free_dofs` reported 3 for two
                    // free coincident points where the geometry leaves
                    // 2 (the pair translating together), and its
                    // gradient vanished at the solution, which is the
                    // worst place for a least-squares row to go flat.
                    let pa = &self.points[self.index_of(a)?];
                    let pb = &self.points[self.index_of(b)?];
                    res.push(pa.x - pb.x);
                    res.push(pa.y - pb.y);
                }
                SketchConstraint::Distance { a, b, dist } => {
                    if !dist.is_finite() || dist <= 0.0 {
                        return Err(SketchError::BadDistance { a, b, dist });
                    }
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

/// Solves the dense system in place by Gaussian elimination with partial
/// pivoting. Returns `None` when the matrix is numerically singular, instead
/// of substituting a floor on the pivot and returning a meaningless step.
fn solve_dense_linear(a: &mut [Vec<f64>], b: &mut [f64]) -> Option<Vec<f64>> {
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
        if a[k][k].abs() <= 1e-14 {
            return None;
        }
        let diag = a[k][k];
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
        if a[i][i].abs() <= 1e-14 {
            return None;
        }
        x[i] = sum / a[i][i];
    }
    Some(x)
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
        // 2 free points = 4 coordinates, 4 independent constraints, so the
        // sketch is fully constrained and has no mobility left.
        assert_eq!(rep.free_dofs, 0, "report: {rep:?}");
    }

    #[test]
    fn remaining_mobility_is_counted_from_the_constraint_rank() {
        // One distance between two free points leaves 3 DOF (translation,
        // rotation, and the mirror image of the point pair). The old report
        // returned the free coordinate count (4), which is not mobility.
        let mut sk = Sketch2d {
            points: vec![
                SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: false },
                SketchPoint { id: 1, x: 2.4, y: 0.3, fixed: false },
            ],
            constraints: vec![SketchConstraint::Distance { a: 0, b: 1, dist: 2.0 }],
        };
        let rep = sk.solve(50, 1e-10).unwrap();
        assert!(rep.converged);
        assert_eq!(rep.free_dofs, 3, "report: {rep:?}");
        let d = (sk.points[1].x - sk.points[0].x).hypot(sk.points[1].y - sk.points[0].y);
        assert!((d - 2.0).abs() < 1e-9, "distance {d}");

        // No constraints at all: every coordinate is free.
        let mut free = Sketch2d {
            points: vec![SketchPoint { id: 0, x: 1.0, y: 1.0, fixed: false }],
            constraints: Vec::new(),
        };
        assert_eq!(free.solve(10, 1e-9).unwrap().free_dofs, 2);
        // Nothing to solve and no residual is converged, not an error.
        assert!(free.solve(10, 1e-9).unwrap().converged);
    }

    #[test]
    fn solver_rejects_unphysical_or_ambiguous_input() {
        let mut sk = Sketch2d {
            points: vec![
                SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: true },
                SketchPoint { id: 1, x: 1.0, y: 0.0, fixed: false },
            ],
            constraints: vec![SketchConstraint::Distance { a: 0, b: 1, dist: -2.0 }],
        };
        let err = sk.solve(20, 1e-9).expect_err("a negative distance is not a length");
        assert!(err.to_string().contains("not positive"), "error: {err}");
        sk.constraints = vec![SketchConstraint::Distance { a: 0, b: 9, dist: 1.0 }];
        let err = sk.solve(20, 1e-9).expect_err("unknown point id");
        assert!(matches!(err, SketchError::UnknownPoint(9)), "error: {err}");
        sk.constraints = vec![SketchConstraint::Horizontal { a: 0, b: 1 }];
        let err = sk.solve(20, 0.0).expect_err("a zero tolerance solves nothing");
        assert!(matches!(err, SketchError::BadTolerance(_)), "error: {err}");
    }

    #[test]
    fn inconsistent_constraints_fail_instead_of_reporting_success() {
        // Both points are fixed 2 m apart but constrained to 3 m: no motion
        // can ever satisfy this, so the solver must say so.
        let mut sk = Sketch2d {
            points: vec![
                SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: true },
                SketchPoint { id: 1, x: 2.0, y: 0.0, fixed: true },
            ],
            constraints: vec![SketchConstraint::Distance { a: 0, b: 1, dist: 3.0 }],
        };
        let rep = sk.solve(10, 1e-9).expect("no variables is still a report");
        assert!(!rep.converged, "report: {rep:?}");
        assert!((rep.final_residual - 1.0).abs() < 1e-12, "{rep:?}");
    }

    #[test]
    fn lm_recovers_when_a_plain_gauss_newton_step_would_overshoot() {
        // A distant, badly scaled start on a strongly nonlinear constraint
        // set. Damping is what keeps this converging; an undamped step
        // oscillates or diverges and then reports no convergence.
        let mut sk = Sketch2d {
            points: vec![
                SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: true },
                SketchPoint { id: 1, x: 40.0, y: -35.0, fixed: false },
                SketchPoint { id: 2, x: 41.0, y: 20.0, fixed: false },
            ],
            constraints: vec![
                SketchConstraint::Distance { a: 0, b: 1, dist: 1.0 },
                SketchConstraint::Distance { a: 1, b: 2, dist: 1.0 },
                SketchConstraint::Horizontal { a: 0, b: 1 },
                SketchConstraint::Parallel { a1: 0, a2: 1, b1: 1, b2: 2 },
            ],
        };
        let rep = sk.solve(400, 1e-9).expect("damped solve converges");
        assert!(rep.converged, "report: {rep:?}");
        let d01 = (sk.points[1].x - sk.points[0].x).abs();
        assert!((d01 - 1.0).abs() < 1e-6, "|P0P1| = {d01}");
        assert!(sk.points[1].y.abs() < 1e-6, "horizontal: y = {}", sk.points[1].y);
    }

    #[test]
    fn coincident_pins_two_points_together() {
        // Coincident is two residual rows (dx, dy), so it removes two
        // degrees of freedom: two free points (4 coordinates) keep
        // exactly the 2 DOF of the pair translating together. The old
        // single distance row reported free_dofs = 3 — a mobility the
        // geometry does not have (refresh cycle 1, pipeline-gaps §3.6).
        let mut sk = Sketch2d {
            points: vec![
                SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: false },
                SketchPoint { id: 1, x: 0.7, y: -0.4, fixed: false },
            ],
            constraints: vec![SketchConstraint::Coincident { a: 0, b: 1 }],
        };
        let rep = sk.solve(200, 1e-9).expect("coincident solves");
        assert!(rep.converged, "report: {rep:?}");
        assert_eq!(rep.free_dofs, 2, "two rows over 4 coordinates: {rep:?}");
        assert!((sk.points[0].x - sk.points[1].x).abs() < 1e-9);
        assert!((sk.points[0].y - sk.points[1].y).abs() < 1e-9);

        // Coincident to a fixed point fully constrains the free point:
        // 2 coordinates, 2 independent rows, no mobility left, and the
        // point lands on the fixed one.
        let mut pinned = Sketch2d {
            points: vec![
                SketchPoint { id: 0, x: 1.5, y: -2.0, fixed: true },
                SketchPoint { id: 1, x: 0.7, y: -0.4, fixed: false },
            ],
            constraints: vec![SketchConstraint::Coincident { a: 0, b: 1 }],
        };
        let rep = pinned.solve(200, 1e-9).expect("pinned coincident solves");
        assert!(rep.converged, "report: {rep:?}");
        assert_eq!(rep.free_dofs, 0, "report: {rep:?}");
        assert!((pinned.points[1].x - 1.5).abs() < 1e-9, "x = {}", pinned.points[1].x);
        assert!((pinned.points[1].y + 2.0).abs() < 1e-9, "y = {}", pinned.points[1].y);
    }

    #[test]
    fn perpendicular_makes_a_right_angle() {
        // Two segments sharing point 0: one pinned horizontal by fixing
        // its far end on the x-axis, the other constrained perpendicular
        // to it. The free end must land on the y-axis.
        let mut sk = Sketch2d {
            points: vec![
                SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: true },
                SketchPoint { id: 1, x: 3.0, y: 0.0, fixed: true },
                SketchPoint { id: 2, x: 1.0, y: 1.0, fixed: false },
            ],
            constraints: vec![SketchConstraint::Perpendicular {
                a1: 0,
                a2: 1,
                b1: 0,
                b2: 2,
            }],
        };
        let rep = sk.solve(200, 1e-9).expect("perpendicular solves");
        assert!(rep.converged, "report: {rep:?}");
        // P2 must lie on the line through P0 perpendicular to P0->P1,
        // i.e. the y-axis.
        assert!(sk.points[2].x.abs() < 1e-6, "x = {}", sk.points[2].x);
    }

    #[test]
    fn equal_length_matches_two_segments() {
        // One segment fixed at length 2, a second free segment must be
        // pulled to the same length. The free end keeps its direction
        // only in the least-squares sense, so assert the length, not
        // the position.
        let mut sk = Sketch2d {
            points: vec![
                SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: true },
                SketchPoint { id: 1, x: 2.0, y: 0.0, fixed: true },
                SketchPoint { id: 2, x: 0.0, y: 0.0, fixed: true },
                SketchPoint { id: 3, x: 0.3, y: 0.9, fixed: false },
            ],
            constraints: vec![SketchConstraint::EqualLength {
                a1: 0,
                a2: 1,
                b1: 2,
                b2: 3,
            }],
        };
        let rep = sk.solve(200, 1e-9).expect("equal-length solves");
        assert!(rep.converged, "report: {rep:?}");
        let len = (sk.points[3].x - sk.points[2].x)
            .hypot(sk.points[3].y - sk.points[2].y);
        assert!((len - 2.0).abs() < 1e-6, "length = {len}");
    }
}
