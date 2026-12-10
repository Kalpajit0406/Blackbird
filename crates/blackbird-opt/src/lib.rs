//! Phase P6.5: Parametric Design Exploration — Latin Hypercube Sampling (LHS)
//! DOE, RBF Response Surface Model (RSM), and Multi-Objective NSGA-II.

use faer::Mat;
use faer::linalg::solvers::PartialPivLu;
use faer::prelude::Solve;
use serde::{Deserialize, Serialize};

/// Deterministic LCG-seeded Latin Hypercube Sample in `[bounds[d].0, bounds[d].1]`.
pub fn latin_hypercube_sample(bounds: &[(f64, f64)], n_samples: usize, seed: u64) -> Vec<Vec<f64>> {
    let dim = bounds.len();
    let n = n_samples.max(1);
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
    out
}

/// Thin-plate / multiquadric Radial Basis Function (RBF) Response Surface Model.
pub struct RbfSurrogate {
    centers: Vec<Vec<f64>>,
    weights: Vec<f64>,
    c_shape: f64,
}

impl RbfSurrogate {
    pub fn fit(samples: &[Vec<f64>], values: &[f64], c_shape: f64) -> Self {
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
        let sol = PartialPivLu::new(mat.as_ref()).solve(&rhs);
        let weights = (0..n).map(|i| sol[(i, 0)]).collect();
        Self {
            centers: samples.to_vec(),
            weights,
            c_shape,
        }
    }

    pub fn predict(&self, x: &[f64]) -> f64 {
        self.centers
            .iter()
            .zip(self.weights.iter())
            .map(|(c, &w)| {
                let d2: f64 = c.iter().zip(x.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
                w * (d2 + self.c_shape * self.c_shape).sqrt()
            })
            .sum()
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
pub fn nsga2_minimize<F>(
    bounds: &[(f64, f64)],
    pop_size: usize,
    generations: usize,
    seed: u64,
    eval: F,
) -> Vec<Individual>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    let n = pop_size.max(8);
    let dim = bounds.len();
    let mut rng = seed.wrapping_add(0x517c_c1b7_2722_0a95);
    let mut rand_01 = || -> f64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let init_x = latin_hypercube_sample(bounds, n, seed);
    let mut pop: Vec<Individual> = init_x
        .into_iter()
        .map(|x| {
            let objectives = eval(&x);
            Individual {
                x,
                objectives,
                rank: 0,
                crowding: 0.0,
            }
        })
        .collect();

    for _gen in 0..generations {
        assign_fronts_and_crowding(&mut pop);
        let mut children = Vec::with_capacity(n);
        for _ in 0..n {
            let p1 = &pop[(rand_01() * n as f64) as usize % n];
            let p2 = &pop[(rand_01() * n as f64) as usize % n];
            let mut child_x = vec![0.0_f64; dim];
            for d in 0..dim {
                let alpha = rand_01();
                let mut val = alpha * p1.x[d] + (1.0 - alpha) * p2.x[d];
                if rand_01() < 0.25 {
                    let span = bounds[d].1 - bounds[d].0;
                    val += (rand_01() - 0.5) * 0.2 * span;
                }
                child_x[d] = val.clamp(bounds[d].0, bounds[d].1);
            }
            let objectives = eval(&child_x);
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
    pop.into_iter().filter(|ind| ind.rank == 0).collect()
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
                .max(1e-12);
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
        let samples = latin_hypercube_sample(&[(0.0, 2.0), (0.0, 2.0)], 16, 42);
        let vals: Vec<f64> = samples.iter().map(|x| x[0] * x[0] + x[1]).collect();
        let rbf = RbfSurrogate::fit(&samples, &vals, 0.5);
        let pred = rbf.predict(&[1.0, 1.0]);
        assert!((pred - 2.0).abs() < 0.25, "pred={pred}");

        // Schaffer N.1: f1(x)=x^2, f2(x)=(x-2)^2 -> Pareto front x in [0, 2]
        let front = nsga2_minimize(&[(-4.0, 4.0)], 32, 30, 7, |x| {
            vec![x[0] * x[0], (x[0] - 2.0).powi(2)]
        });
        assert!(front.len() >= 8);
        assert!(front.iter().all(|ind| ind.x[0] >= -0.05 && ind.x[0] <= 2.05));
    }
}
