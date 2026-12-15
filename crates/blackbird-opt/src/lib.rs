//! Phase P6.5: Parametric Design Exploration — Latin Hypercube Sampling (LHS)
//! DOE, RBF Response Surface Model (RSM), and Multi-Objective NSGA-II.
//!
//! This module is a *design-exploration* layer: it samples a design space,
//! fits a response surface, and searches a Pareto front. It evaluates
//! whatever objective the caller supplies, so it holds no physics of its own.
//! Every entry point validates its inputs and returns [`OptError`] rather than
//! panicking on a bad matrix or an inconsistent evaluation.

use faer::Mat;
use faer::linalg::solvers::PartialPivLu;
use faer::prelude::Solve;
use serde::{Deserialize, Serialize};

/// An input or evaluation the optimiser will not use.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum OptError {
    #[error("bounds[{index}] is not a finite interval: ({lo}, {hi})")]
    BadBounds { index: usize, lo: f64, hi: f64 },
    #[error("no design bounds were given")]
    NoBounds,
    #[error("sample count must be >= 1, got {0}")]
    BadSampleCount(usize),
    #[error("sample {index} has {got} dimensions, expected {want}")]
    SampleDimension { index: usize, got: usize, want: usize },
    #[error("sample {index} has no coordinates; a surrogate needs at least one design dimension")]
    EmptySample { index: usize },
    #[error("sample {index} coordinate {coord} is not finite: {value}")]
    NonFiniteSample { index: usize, coord: usize, value: f64 },
    #[error("query coordinate {coord} is not finite: {value}")]
    NonFiniteQuery { coord: usize, value: f64 },
    #[error("sample count {samples} does not match value count {values}")]
    SampleValueMismatch { samples: usize, values: usize },
    #[error("value {index} is not finite: {value}")]
    NonFiniteValue { index: usize, value: f64 },
    #[error("rbf shape parameter must be finite and > 0, got {0}")]
    BadShapeParameter(f64),
    #[error("rbf surrogate is empty: fit it before predicting")]
    EmptySurrogate,
    #[error("query point has {got} dimensions, the surrogate was fit in {want}")]
    QueryDimension { got: usize, want: usize },
    #[error("rbf system is singular for these samples (duplicate or collinear centres)")]
    SingularSystem,
    #[error("evaluation returned {got} objectives, earlier evaluations returned {want}")]
    ObjectiveCountChanged { got: usize, want: usize },
    #[error("objective {index} of a design is not finite: {value}")]
    NonFiniteObjective { index: usize, value: f64 },
    #[error("an evaluation returned no objectives")]
    NoObjectives,
    #[error(
        "population size must be >= 2 (one parent cannot breed), got {0}"
    )]
    BadPopulationSize(usize),
}

/// Deterministic LCG-seeded Latin Hypercube Sample in `[bounds[d].0, bounds[d].1]`.
///
/// Every bound must be a finite interval with `hi > lo`; a bad bound is
/// reported by index instead of silently producing samples outside the range.
pub fn latin_hypercube_sample(
    bounds: &[(f64, f64)],
    n_samples: usize,
    seed: u64,
) -> Result<Vec<Vec<f64>>, OptError> {
    if bounds.is_empty() {
        return Err(OptError::NoBounds);
    }
    for (index, &(lo, hi)) in bounds.iter().enumerate() {
        if !(lo.is_finite() && hi.is_finite() && hi > lo) {
            return Err(OptError::BadBounds { index, lo, hi });
        }
    }
    if n_samples == 0 {
        return Err(OptError::BadSampleCount(n_samples));
    }
    let dim = bounds.len();
    let n = n_samples;
    let mut rng = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_f64 = || -> f64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let mut cols: Vec<Vec<usize>> = Vec::with_capacity(dim);
    for _ in 0..dim {
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (next_f64() * ((i + 1) as f64)) as usize % (i + 1);
            perm.swap(i, j);
        }
        cols.push(perm);
    }

    let mut out = vec![vec![0.0_f64; dim]; n];
    for (i, row) in out.iter_mut().enumerate() {
        for d in 0..dim {
            let u = (cols[d][i] as f64 + next_f64()) / (n as f64);
            row[d] = bounds[d].0 + u * (bounds[d].1 - bounds[d].0);
        }
    }
    Ok(out)
}

/// Objective-range floor used by the NSGA-II crowding distance, in objective
/// units.
///
/// A front whose members all share the same value of objective `m` has no range
/// to normalise by, and the interior contribution would be `0 / 0`. Dividing by
/// this floor makes that contribution exactly zero, which is the correct reading
/// -- the front is not spread in that objective -- while the two endpoints keep
/// `crowding = infinity` as NSGA-II specifies. A *numerical* guard for a
/// degenerate normalisation, not a tolerance on any objective's value.
const CROWDING_ZERO_SPAN: f64 = 1.0e-12;

/// Multiquadric Radial Basis Function (RBF) Response Surface Model:
/// `f(x) = sum_i w_i * sqrt(|x - c_i|^2 + c^2)`.
#[derive(Debug, Clone)]
pub struct RbfSurrogate {
    centers: Vec<Vec<f64>>,
    weights: Vec<f64>,
    c_shape: f64,
}

impl RbfSurrogate {
    /// Fits the interpolant through `(samples[i], values[i])`.
    ///
    /// The samples must be non-empty, all the same dimension, and there must
    /// be exactly one value per sample. A singular interpolation matrix
    /// (duplicate centres) is reported, not silently solved.
    pub fn fit(samples: &[Vec<f64>], values: &[f64], c_shape: f64) -> Result<Self, OptError> {
        if samples.is_empty() {
            return Err(OptError::EmptySurrogate);
        }
        if samples.len() != values.len() {
            return Err(OptError::SampleValueMismatch {
                samples: samples.len(),
                values: values.len(),
            });
        }
        if !(c_shape.is_finite() && c_shape > 0.0) {
            return Err(OptError::BadShapeParameter(c_shape));
        }
        let want = samples[0].len();
        if want == 0 {
            return Err(OptError::EmptySample { index: 0 });
        }
        for (index, sample) in samples.iter().enumerate() {
            if sample.len() != want {
                return Err(OptError::SampleDimension {
                    index,
                    got: sample.len(),
                    want,
                });
            }
            // A non-finite coordinate used to reach the distance matrix, turn
            // it into NaN and be reported as `SingularSystem`, which names the
            // wrong cause and hides which sample carried the bad number.
            for (coord, &value) in sample.iter().enumerate() {
                if !value.is_finite() {
                    return Err(OptError::NonFiniteSample { index, coord, value });
                }
            }
        }
        for (index, &value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(OptError::NonFiniteValue { index, value });
            }
        }

        let n = samples.len();
        let mut mat = Mat::<f64>::zeros(n, n);
        let mut rhs = Mat::<f64>::zeros(n, 1);
        for i in 0..n {
            rhs[(i, 0)] = values[i];
            for j in 0..n {
                let d2: f64 = samples[i]
                    .iter()
                    .zip(samples[j].iter())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                mat[(i, j)] = (d2 + c_shape * c_shape).sqrt();
            }
        }
        let lu = PartialPivLu::new(mat.as_ref());
        let sol = lu.solve(&rhs);
        let weights: Vec<f64> = (0..n).map(|i| sol[(i, 0)]).collect();
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(OptError::SingularSystem);
        }
        Ok(Self {
            centers: samples.to_vec(),
            weights,
            c_shape,
        })
    }

    /// Evaluates the fitted surface. The query must have the fitted dimension.
    pub fn predict(&self, x: &[f64]) -> Result<f64, OptError> {
        let Some(first) = self.centers.first() else {
            return Err(OptError::EmptySurrogate);
        };
        let want = first.len();
        if x.len() != want {
            return Err(OptError::QueryDimension { got: x.len(), want });
        }
        for (coord, &value) in x.iter().enumerate() {
            if !value.is_finite() {
                return Err(OptError::NonFiniteQuery { coord, value });
            }
        }
        let value: f64 = self
            .centers
            .iter()
            .zip(self.weights.iter())
            .map(|(c, &w)| {
                let d2: f64 = c.iter().zip(x.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
                w * (d2 + self.c_shape * self.c_shape).sqrt()
            })
            .sum();
        Ok(value)
    }

    /// Number of design variables the surface was fit in.
    pub fn dimension(&self) -> usize {
        self.centers.first().map(|c| c.len()).unwrap_or(0)
    }

    /// Number of samples behind the fit.
    pub fn sample_count(&self) -> usize {
        self.centers.len()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Individual {
    pub x: Vec<f64>,
    pub objectives: Vec<f64>,
    pub rank: usize,
    pub crowding: f64,
}

/// Multi-objective NSGA-II optimizer (minimization) returning the non-dominated Pareto front.
///
/// Validation: the bounds must form finite intervals, the population must be
/// at least 2, and every evaluation must return the same non-zero number of
/// finite objectives. A changing objective count would compare `f1` of one
/// design against an unrelated quantity of another, so it is refused.
pub fn nsga2_minimize<F>(
    bounds: &[(f64, f64)],
    pop_size: usize,
    generations: usize,
    seed: u64,
    eval: F,
) -> Result<Vec<Individual>, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    if bounds.is_empty() {
        return Err(OptError::NoBounds);
    }
    for (index, &(lo, hi)) in bounds.iter().enumerate() {
        if !(lo.is_finite() && hi.is_finite() && hi > lo) {
            return Err(OptError::BadBounds { index, lo, hi });
        }
    }
    let n = pop_size;
    // The population size is a resolution the caller chose. `pop_size.max(8)`
    // silently solved an 8-individual problem for a request of 4, so the returned
    // Pareto front described a search the caller did not ask for. Two is the only
    // real lower bound (binary tournament needs a second individual); below that
    // is refused by name.
    if n < 2 {
        return Err(OptError::BadPopulationSize(n));
    }
    let dim = bounds.len();
    let mut expected_objectives: Option<usize> = None;
    let mut evaluate = |x: &[f64]| -> Result<Vec<f64>, OptError> {
        let objectives = eval(x);
        if objectives.is_empty() {
            return Err(OptError::NoObjectives);
        }
        for (index, &value) in objectives.iter().enumerate() {
            if !value.is_finite() {
                return Err(OptError::NonFiniteObjective { index, value });
            }
        }
        match expected_objectives {
            None => expected_objectives = Some(objectives.len()),
            Some(want) if want != objectives.len() => {
                return Err(OptError::ObjectiveCountChanged {
                    got: objectives.len(),
                    want,
                });
            }
            Some(_) => {}
        }
        Ok(objectives)
    };

    let mut rng = seed.wrapping_add(0x517c_c1b7_2722_0a95);
    let mut rand_01 = || -> f64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let init_x = latin_hypercube_sample(bounds, n, seed)?;
    let mut pop: Vec<Individual> = Vec::with_capacity(n);
    for x in init_x {
        let objectives = evaluate(&x)?;
        pop.push(Individual {
            x,
            objectives,
            rank: 0,
            crowding: 0.0,
        });
    }

    for _gen in 0..generations {
        assign_fronts_and_crowding(&mut pop);
        let mut children = Vec::with_capacity(n);
        for _ in 0..n {
            // Binary tournament on (rank, crowding) is the NSGA-II selection;
            // plain uniform parent choice used to ignore the ranking entirely.
            let pick = |pop: &Vec<Individual>, r: &mut dyn FnMut() -> f64| -> usize {
                let a = (r() * n as f64) as usize % n;
                let b = (r() * n as f64) as usize % n;
                let better = pop[a]
                    .rank
                    .cmp(&pop[b].rank)
                    .then_with(|| pop[b].crowding.total_cmp(&pop[a].crowding));
                if better.is_le() {
                    a
                } else {
                    b
                }
            };
            let ia = pick(&pop, &mut rand_01);
            let ib = pick(&pop, &mut rand_01);
            let (p1, p2) = (&pop[ia], &pop[ib]);
            let mut child_x = vec![0.0_f64; dim];
            for (d, child) in child_x.iter_mut().enumerate() {
                let alpha = rand_01();
                let mut val = alpha * p1.x[d] + (1.0 - alpha) * p2.x[d];
                if rand_01() < 0.25 {
                    let span = bounds[d].1 - bounds[d].0;
                    val += (rand_01() - 0.5) * 0.2 * span;
                }
                *child = val.clamp(bounds[d].0, bounds[d].1);
            }
            let objectives = evaluate(&child_x)?;
            children.push(Individual {
                x: child_x,
                objectives,
                rank: 0,
                crowding: 0.0,
            });
        }
        pop.extend(children);
        assign_fronts_and_crowding(&mut pop);
        pop.sort_by(|a, b| {
            a.rank
                .cmp(&b.rank)
                .then_with(|| b.crowding.total_cmp(&a.crowding))
        });
        pop.truncate(n);
    }

    assign_fronts_and_crowding(&mut pop);
    Ok(pop.into_iter().filter(|ind| ind.rank == 0).collect())
}

fn dominates(a: &[f64], b: &[f64]) -> bool {
    let mut strictly_better = false;
    for (va, vb) in a.iter().zip(b.iter()) {
        if va > vb {
            return false;
        }
        if va < vb {
            strictly_better = true;
        }
    }
    strictly_better
}

fn assign_fronts_and_crowding(pop: &mut [Individual]) {
    let n = pop.len();
    if n == 0 {
        return;
    }
    let mut dom_count = vec![0usize; n];
    let mut dom_set: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut fronts: Vec<Vec<usize>> = Vec::new();
    let mut f0 = Vec::new();

    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            if dominates(&pop[i].objectives, &pop[j].objectives) {
                dom_set[i].push(j);
            } else if dominates(&pop[j].objectives, &pop[i].objectives) {
                dom_count[i] += 1;
            }
        }
        if dom_count[i] == 0 {
            pop[i].rank = 0;
            f0.push(i);
        }
    }
    fronts.push(f0);
    let mut rank = 0usize;
    while !fronts[rank].is_empty() {
        let mut next_f = Vec::new();
        for &i in &fronts[rank] {
            for &j in &dom_set[i] {
                dom_count[j] -= 1;
                if dom_count[j] == 0 {
                    pop[j].rank = rank + 1;
                    next_f.push(j);
                }
            }
        }
        rank += 1;
        fronts.push(next_f);
    }

    let m_obj = pop.first().map(|p| p.objectives.len()).unwrap_or(0);
    for ind in pop.iter_mut() {
        ind.crowding = 0.0;
    }
    for f in fronts {
        if f.len() <= 2 {
            for &idx in &f {
                pop[idx].crowding = f64::INFINITY;
            }
            continue;
        }
        for m in 0..m_obj {
            let mut sorted = f.clone();
            sorted.sort_by(|&a, &b| pop[a].objectives[m].total_cmp(&pop[b].objectives[m]));
            pop[sorted[0]].crowding = f64::INFINITY;
            pop[*sorted.last().unwrap()].crowding = f64::INFINITY;
            let span = (pop[*sorted.last().unwrap()].objectives[m] - pop[sorted[0]].objectives[m])
                .max(CROWDING_ZERO_SPAN);
            for w in 1..(sorted.len() - 1) {
                if pop[sorted[w]].crowding.is_finite() {
                    pop[sorted[w]].crowding +=
                        (pop[sorted[w + 1]].objectives[m] - pop[sorted[w - 1]].objectives[m]) / span;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lhs_rbf_and_nsga2_schaffer_pareto_front() {
        let samples = latin_hypercube_sample(&[(0.0, 2.0), (0.0, 2.0)], 16, 42).unwrap();
        let vals: Vec<f64> = samples.iter().map(|x| x[0] * x[0] + x[1]).collect();
        let rbf = RbfSurrogate::fit(&samples, &vals, 0.5).unwrap();
        let pred = rbf.predict(&[1.0, 1.0]).unwrap();
        assert!((pred - 2.0).abs() < 0.25, "pred={pred}");

        // Schaffer N.1: f1(x)=x^2, f2(x)=(x-2)^2 -> Pareto front x in [0, 2]
        let front = nsga2_minimize(&[(-4.0, 4.0)], 32, 30, 7, |x| {
            vec![x[0] * x[0], (x[0] - 2.0).powi(2)]
        })
        .unwrap();
        assert!(front.len() >= 8);
        assert!(front.iter().all(|ind| ind.x[0] >= -0.05 && ind.x[0] <= 2.05));
    }

    #[test]
    fn rbf_interpolates_the_training_points_exactly() {
        // A multiquadric interpolant passes through its belongs-to data.
        let samples = latin_hypercube_sample(&[(0.0, 1.0), (0.0, 1.0)], 12, 3).unwrap();
        let vals: Vec<f64> = samples
            .iter()
            .map(|x| (1.5 * x[0] - 0.5).sin() + 0.2 * x[1])
            .collect();
        let rbf = RbfSurrogate::fit(&samples, &vals, 0.7).unwrap();
        assert_eq!(rbf.dimension(), 2);
        assert_eq!(rbf.sample_count(), 12);
        for (s, v) in samples.iter().zip(vals.iter()) {
            let p = rbf.predict(s).unwrap();
            assert!((p - v).abs() < 1e-9, "predict({s:?}) = {p} vs {v}");
        }
    }

    #[test]
    fn opt_entry_points_refuse_bad_input() {
        assert_eq!(
            latin_hypercube_sample(&[], 4, 0).unwrap_err(),
            OptError::NoBounds
        );
        assert_eq!(
            latin_hypercube_sample(&[(1.0, 1.0)], 4, 0).unwrap_err(),
            OptError::BadBounds { index: 0, lo: 1.0, hi: 1.0 }
        );
        assert_eq!(
            latin_hypercube_sample(&[(0.0, 1.0)], 0, 0).unwrap_err(),
            OptError::BadSampleCount(0)
        );

        // RBF: mismatched lengths, ragged dimensions, and a singular fit.
        assert_eq!(
            RbfSurrogate::fit(&[], &[], 0.5).unwrap_err(),
            OptError::EmptySurrogate
        );
        assert_eq!(
            RbfSurrogate::fit(&[vec![0.0]], &[], 0.5).unwrap_err(),
            OptError::SampleValueMismatch { samples: 1, values: 0 }
        );
        assert_eq!(
            RbfSurrogate::fit(&[vec![0.0], vec![1.0, 2.0]], &[1.0, 2.0], 0.5).unwrap_err(),
            OptError::SampleDimension { index: 1, got: 2, want: 1 }
        );
        assert!(matches!(
            RbfSurrogate::fit(&[vec![0.0]], &[f64::NAN], 0.5),
            Err(OptError::NonFiniteValue { index: 0, .. })
        ));
        // A non-finite coordinate used to poison the matrix and be reported as
        // a singular system; a zero-dimensional sample is not a design point.
        assert_eq!(
            RbfSurrogate::fit(&[vec![]], &[1.0], 0.5).unwrap_err(),
            OptError::EmptySample { index: 0 }
        );
        assert!(matches!(
            RbfSurrogate::fit(&[vec![0.0, 1.0], vec![1.0, f64::NAN]], &[0.0, 1.0], 0.5),
            Err(OptError::NonFiniteSample { index: 1, coord: 1, .. })
        ));
        let finite_fit = RbfSurrogate::fit(&[vec![0.0], vec![1.0]], &[0.0, 1.0], 0.5).unwrap();
        assert!(matches!(
            finite_fit.predict(&[f64::INFINITY]),
            Err(OptError::NonFiniteQuery { coord: 0, .. })
        ));
        // Two identical centres make the interpolation matrix singular.
        assert_eq!(
            RbfSurrogate::fit(&[vec![0.0], vec![0.0]], &[1.0, 2.0], 0.5).unwrap_err(),
            OptError::SingularSystem
        );
        let ok = RbfSurrogate::fit(&[vec![0.0], vec![1.0]], &[0.0, 1.0], 0.5).unwrap();
        assert_eq!(
            ok.predict(&[0.0, 1.0]).unwrap_err(),
            OptError::QueryDimension { got: 2, want: 1 }
        );

        // NSGA-II: changing objective count, non-finite objective, empty set.
        let call = std::cell::Cell::new(0u32);
        assert_eq!(
            nsga2_minimize(&[(0.0, 1.0)], 8, 1, 0, |_| {
                let n = call.get() + 1;
                call.set(n);
                if n == 1 {
                    vec![0.0]
                } else {
                    vec![0.0, 1.0]
                }
            })
            .unwrap_err(),
            OptError::ObjectiveCountChanged { got: 2, want: 1 }
        );
        assert_eq!(
            nsga2_minimize(&[(0.0, 1.0)], 8, 1, 0, |_| vec![]).unwrap_err(),
            OptError::NoObjectives
        );
        assert!(matches!(
            nsga2_minimize(&[(0.0, 1.0)], 8, 1, 0, |_| vec![f64::INFINITY]),
            Err(OptError::NonFiniteObjective { .. })
        ));
        // The population size is a resolution, not a hint: a request of 4 used to
        // be silently raised to 8 by `pop_size.max(8)`, and a request of 1 is
        // refused rather than bred from itself. With 0 generations the evaluation
        // count is exactly the initial population.
        assert_eq!(
            nsga2_minimize(&[(0.0, 1.0)], 1, 1, 0, |_| vec![0.0]).unwrap_err(),
            OptError::BadPopulationSize(1)
        );
        let evals = std::cell::Cell::new(0usize);
        let front = nsga2_minimize(&[(0.0, 1.0)], 4, 0, 0, |_| {
            evals.set(evals.get() + 1);
            vec![0.0]
        })
        .unwrap();
        assert_eq!(evals.get(), 4, "a population of 4 must evaluate 4 designs");
        assert_eq!(front.len(), 4, "all-equal objectives are one front");
    }

    #[test]
    fn nsga2_returns_a_nondominated_front() {
        // ZDT1-style front: f2 = g * (1 - sqrt(f1/g)), g = 1 for the optimum.
        let front = nsga2_minimize(&[(0.0, 1.0), (0.0, 1.0)], 40, 60, 11, |x| {
            let g = 1.0 + 9.0 * x[1];
            let f1 = x[0];
            let f2 = g * (1.0 - (f1 / g).sqrt());
            vec![f1, f2]
        })
        .unwrap();
        assert!(front.len() >= 10, "front size {}", front.len());
        // No member of the returned front may dominate another.
        for a in &front {
            for b in &front {
                assert!(!dominates(&a.objectives, &b.objectives), "front is not clean");
            }
        }
        // The front must actually trade off, not collapse to one point.
        let min_f1 = front
            .iter()
            .map(|i| i.objectives[0])
            .fold(f64::INFINITY, f64::min);
        let max_f1 = front
            .iter()
            .map(|i| i.objectives[0])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(max_f1 - min_f1 > 0.2, "f1 spread {}", max_f1 - min_f1);
    }
}
