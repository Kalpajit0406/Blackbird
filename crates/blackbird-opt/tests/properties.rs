//! Deterministic property/behaviour tests for `blackbird-opt`.
//!
//! Everything here is driven by fixed seeds: the crate's own seeded samplers
//! and optimizer, plus a tiny [`SplitMix64`] helper for generating points
//! without adding a dev-dependency. No test draws from OS entropy, so a
//! failure is always reproducible from the seed named in the test.

use blackbird_opt::{OptError, RbfSurrogate, latin_hypercube_sample, nsga2_minimize};

/// Minimal SplitMix64 generator (fixed seed in, fixed stream out).
///
/// `blackbird-opt` has no `dev-dependencies`, and these tests must stay
/// deterministic, so the few points that are not produced by
/// [`latin_hypercube_sample`] come from here instead of `rand`.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` from the top 53 bits, mirroring the crate's LCG.
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Uniform integer in `0..n` (`n >= 1` at every call site below).
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// `n` seeded points in `[0, 1)^dim`.
fn seeded_points(seed: u64, n: usize, dim: usize) -> Vec<Vec<f64>> {
    let mut rng = SplitMix64(seed);
    (0..n)
        .map(|_| (0..dim).map(|_| rng.next_f64()).collect())
        .collect()
}

/// Fisher-Yates shuffle of `items` under a fixed seed.
fn shuffled<T: Clone>(items: &[T], seed: u64) -> Vec<T> {
    let mut out = items.to_vec();
    let mut rng = SplitMix64(seed);
    for i in (1..out.len()).rev() {
        let j = rng.below(i + 1);
        out.swap(i, j);
    }
    out
}

/// Pareto dominance for minimization: all objectives no worse, one better.
fn dominates(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b).all(|(x, y)| x <= y) && a.iter().zip(b).any(|(x, y)| x < y)
}

fn schaffer(x: &[f64]) -> Vec<f64> {
    vec![x[0] * x[0], (x[0] - 2.0).powi(2)]
}

#[test]
fn lhs_stratifies_every_dimension_and_is_seed_deterministic() {
    let n = 50;
    let bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)];
    let samples = latin_hypercube_sample(&bounds, n, 42).unwrap();
    assert_eq!(samples.len(), n);
    assert!(samples.iter().all(|row| row.len() == 3));
    assert!(
        samples
            .iter()
            .flatten()
            .all(|v| v.is_finite() && (0.0..1.0).contains(v)),
        "every LHS coordinate must lie in [0, 1)"
    );

    // Stratification: in each dimension the `floor(x * n)` buckets over the
    // rows are exactly a permutation of `0..n` (one sample per stratum).
    let expected: Vec<usize> = (0..n).collect();
    for (d, _) in samples[0].iter().enumerate() {
        let mut buckets: Vec<usize> = samples
            .iter()
            .map(|row| (row[d] * n as f64).floor() as usize)
            .collect();
        buckets.sort_unstable();
        assert_eq!(buckets, expected, "dimension {d} is not stratified");
    }

    // Same seed -> bit-identical samples; a different seed -> different ones.
    let rerun = latin_hypercube_sample(&bounds, n, 42).unwrap();
    assert_eq!(samples, rerun, "the same seed must reproduce the sample");
    let other = latin_hypercube_sample(&bounds, n, 43).unwrap();
    assert_ne!(samples, other, "a different seed must resample");

    // The stratification survives the affine map to non-unit bounds: mapping
    // each coordinate back to `[0, 1)` still yields a permutation of strata.
    let scaled = [(-2.0, 2.0), (10.0, 20.0), (0.0, 5.0)];
    let scaled_samples = latin_hypercube_sample(&scaled, n, 42).unwrap();
    for (d, &(lo, hi)) in scaled.iter().enumerate() {
        let mut buckets: Vec<usize> = scaled_samples
            .iter()
            .map(|row| {
                assert!((lo..hi).contains(&row[d]), "sample outside its bounds");
                (((row[d] - lo) / (hi - lo)) * n as f64).floor() as usize
            })
            .collect();
        buckets.sort_unstable();
        assert_eq!(buckets, expected, "scaled dimension {d} is not stratified");
    }
}

#[test]
fn lhs_single_sample_lands_in_bounds() {
    let samples = latin_hypercube_sample(&[(-1.0, 3.0)], 1, 7).unwrap();
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].len(), 1);
    assert!(
        (-1.0..3.0).contains(&samples[0][0]),
        "n=1 sample {} must lie in its bounds",
        samples[0][0]
    );
}

#[test]
fn rbf_interpolates_training_points_for_several_shape_parameters() {
    // Seeded (SplitMix64) 2-D points, analytic response.
    let samples = seeded_points(0x00C0_FFEE, 16, 2);
    let analytic = |x: &[f64]| (x[0] - 0.3).powi(2) + (2.0 * x[1]).sin() - 0.5 * x[0] * x[1];
    let values: Vec<f64> = samples.iter().map(|x| analytic(x)).collect();

    let midpoint: Vec<f64> = samples[0]
        .iter()
        .zip(&samples[1])
        .map(|(a, b)| 0.5 * (a + b))
        .collect();

    for c_shape in [0.5, 0.9, 1.5] {
        let rbf = RbfSurrogate::fit(&samples, &values, c_shape).unwrap();
        assert_eq!(rbf.dimension(), 2);
        assert_eq!(rbf.sample_count(), samples.len());
        for (x, y) in samples.iter().zip(&values) {
            let pred = rbf.predict(x).unwrap();
            assert!(
                (pred - y).abs() < 1e-8,
                "c={c_shape}: interpolant must reproduce its data, predict({x:?}) = {pred} vs {y}"
            );
        }
        let at_midpoint = rbf.predict(&midpoint).unwrap();
        assert!(
            at_midpoint.is_finite(),
            "c={c_shape}: prediction at a midpoint must be finite, got {at_midpoint}"
        );
    }
}

#[test]
fn rbf_prediction_is_invariant_to_training_order() {
    // The interpolant through a set of points does not depend on the order
    // they were listed in; only floating-point pivoting in the solve may move
    // the answer, and only far below any tolerance that matters here.
    let samples = latin_hypercube_sample(&[(0.0, 1.0), (0.0, 1.0)], 14, 99).unwrap();
    let analytic = |x: &[f64]| (1.5 * x[0] - 0.5).sin() + 0.2 * x[1] + x[0] * x[1];
    let values: Vec<f64> = samples.iter().map(|x| analytic(x)).collect();

    let order = shuffled(&(0..samples.len()).collect::<Vec<_>>(), 1234);
    let shuffled_samples: Vec<Vec<f64>> = order.iter().map(|&i| samples[i].clone()).collect();
    let shuffled_values: Vec<f64> = order.iter().map(|&i| values[i]).collect();
    assert_ne!(shuffled_samples, samples, "the seeded shuffle must reorder");

    let forward = RbfSurrogate::fit(&samples, &values, 0.7).unwrap();
    let reordered = RbfSurrogate::fit(&shuffled_samples, &shuffled_values, 0.7).unwrap();
    for probe in [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.25, 0.75]] {
        let a = forward.predict(&probe).unwrap();
        let b = reordered.predict(&probe).unwrap();
        assert!(a.is_finite() && b.is_finite());
        assert!(
            (a - b).abs() < 1e-6,
            "probe {probe:?}: order changed the prediction, {a} vs {b}"
        );
    }
}

#[test]
fn nsga2_schaffer_front_is_nondominated_bounded_and_near_the_optimal_sum() {
    let bounds = [(-4.0, 4.0)];
    let front = nsga2_minimize(&bounds, 40, 40, 12_345, schaffer).unwrap();
    assert!(!front.is_empty(), "NSGA-II must return a front");

    for ind in &front {
        assert!(
            (bounds[0].0..=bounds[0].1).contains(&ind.x[0]),
            "front point {} left the bounds",
            ind.x[0]
        );
        assert!(
            ind.objectives.iter().all(|v| v.is_finite()),
            "front objectives must be finite"
        );
        // The reported objectives are the analytic Schaffer values at `x`.
        let expected = schaffer(&ind.x);
        for (got, want) in ind.objectives.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-12, "objective {got} != analytic {want}");
        }
    }

    // Pairwise nondominated: no member of the returned front dominates another.
    for (i, a) in front.iter().enumerate() {
        for b in front.iter().skip(i + 1) {
            assert!(!dominates(&a.objectives, &b.objectives), "front is not clean");
            assert!(!dominates(&b.objectives, &a.objectives), "front is not clean");
        }
    }

    // The front must actually trade off between the two minimizers 0 and 2,
    // not collapse to a single point.
    let min_f1 = front.iter().map(|i| i.objectives[0]).fold(f64::INFINITY, f64::min);
    let min_f2 = front.iter().map(|i| i.objectives[1]).fold(f64::INFINITY, f64::min);
    assert!(min_f1 < 0.5, "no front point near the f1 minimizer: {min_f1}");
    assert!(min_f2 < 0.5, "no front point near the f2 minimizer: {min_f2}");

    // f1 + f2 = x^2 + (x - 2)^2 = 2 (x - 1)^2 + 2, so over any bounds the
    // constrained minimum is attained at x = clamp(1, bounds) and equals 2
    // when the bounds contain 1. The best front point must come within 0.05
    // of that true constrained minimum sum.
    let x_star = 1.0f64.clamp(bounds[0].0, bounds[0].1);
    let true_min_sum = x_star * x_star + (x_star - 2.0).powi(2);
    let best_sum = front
        .iter()
        .map(|i| i.objectives[0] + i.objectives[1])
        .fold(f64::INFINITY, f64::min);
    assert!(
        best_sum <= true_min_sum + 0.05,
        "best f1+f2 {best_sum} is more than 0.05 above the true minimum {true_min_sum}"
    );
}

#[test]
fn nsga2_front_is_deterministic_for_a_fixed_seed() {
    let run = |seed: u64| {
        nsga2_minimize(&[(-4.0, 4.0)], 24, 20, seed, schaffer)
            .unwrap()
            .into_iter()
            .map(|ind| (ind.x, ind.objectives))
            .collect::<Vec<_>>()
    };
    let first = run(555);
    let second = run(555);
    assert_eq!(first, second, "the same seed must rebuild the identical front");
    let other_seed = run(556);
    assert_ne!(first, other_seed, "a different seed must search differently");
}

/// Analytic toy aerodynamics for the end-to-end test below.
///
/// Design variables: `x[0]` a planform (chord) scale in `[0, 2]`, `x[1]` a
/// twist offset in `[-1, 1]`. `drag` is minimized at `(0.4, 0)`; `lift` must
/// reach [`LIFT_MIN`]. The unconstrained drag optimum is infeasible
/// (lift 1.8 < 2.6), and the constrained optimum sits on the lift boundary
/// at `(0.8, 0)` with drag 0.46: feasibility needs `x >= 0.8 + 1.5 y^2`,
/// along which drag grows with `|y|`.
fn drag(x: &[f64]) -> f64 {
    (x[0] - 0.4).powi(2) + x[1].powi(2) + 0.3
}

fn lift(x: &[f64]) -> f64 {
    1.0 + 2.0 * x[0] - 3.0 * x[1].powi(2)
}

const LIFT_MIN: f64 = 2.6;

/// Drag plus an exact-style penalty on the lift shortfall: the linear term
/// dominates the drag gradient at the boundary, so the penalized optimum is
/// the constrained optimum rather than a point slightly inside the violation.
fn penalized_drag(x: &[f64]) -> f64 {
    let shortfall = (LIFT_MIN - lift(x)).max(0.0);
    drag(x) + 20.0 * shortfall + 50.0 * shortfall * shortfall
}

#[test]
fn mdo_penalized_drag_run_improves_on_the_seeded_baseline_and_stays_feasible() {
    let bounds = [(0.0, 2.0), (-1.0, 1.0)];
    const POP: usize = 32;
    const SEED: u64 = 2026;
    /// Required improvement over the best feasible seeded initial design.
    const MARGIN: f64 = 0.05;

    // Baseline: the best *feasible* drag in the seeded initial population.
    // `nsga2_minimize` seeds its initial population with exactly this LHS
    // call, so this is the design the optimizer starts from.
    let initial = latin_hypercube_sample(&bounds, POP, SEED).unwrap();
    let baseline_drag = initial
        .iter()
        .filter(|x| lift(x) >= LIFT_MIN)
        .map(|x| drag(x))
        .fold(f64::INFINITY, f64::min);
    assert!(
        baseline_drag.is_finite(),
        "the seeded initial population must contain a feasible design"
    );

    let front = nsga2_minimize(&bounds, POP, 50, SEED, |x| vec![penalized_drag(x)]).unwrap();
    assert!(!front.is_empty());
    let best = front
        .iter()
        .min_by(|a, b| a.objectives[0].total_cmp(&b.objectives[0]))
        .unwrap();

    // The returned design is inside the bounds, finite, and truly feasible
    // (lift recomputed here, not via the penalized objective).
    for (d, &(lo, hi)) in bounds.iter().enumerate() {
        assert!(
            (lo..=hi).contains(&best.x[d]),
            "design variable {d} = {} left its bounds",
            best.x[d]
        );
    }
    assert!(best.objectives[0].is_finite());
    assert!(
        lift(&best.x) >= LIFT_MIN,
        "result must be feasible: lift {} < {LIFT_MIN} at x = {:?}",
        lift(&best.x),
        best.x
    );

    // And it beats the best seeded starting design by the stated margin,
    // landing near the analytic constrained optimum (0.8, 0) / drag 0.46.
    let result_drag = drag(&best.x);
    assert!(
        result_drag <= baseline_drag - MARGIN,
        "drag {result_drag} must improve on the seeded baseline {baseline_drag} by >= {MARGIN}"
    );
    let constrained_optimum_drag = drag(&[0.8, 0.0]);
    assert!((lift(&[0.8, 0.0]) - LIFT_MIN).abs() < 1e-12);
    assert!(
        result_drag <= constrained_optimum_drag + 0.05,
        "drag {result_drag} should be within 0.05 of the constrained optimum \
         {constrained_optimum_drag}"
    );
}

#[test]
fn opt_entry_points_reject_bad_shape_bounds_and_population() {
    // The one `OptError` variant the in-crate tests do not exercise: the RBF
    // shape parameter must be finite and positive.
    let samples = [vec![0.0], vec![1.0]];
    assert_eq!(
        RbfSurrogate::fit(&samples, &[0.0, 1.0], 0.0).unwrap_err(),
        OptError::BadShapeParameter(0.0)
    );
    assert_eq!(
        RbfSurrogate::fit(&samples, &[0.0, 1.0], -0.5).unwrap_err(),
        OptError::BadShapeParameter(-0.5)
    );
    assert_eq!(
        RbfSurrogate::fit(&samples, &[0.0, 1.0], f64::INFINITY).unwrap_err(),
        OptError::BadShapeParameter(f64::INFINITY)
    );
    // NaN != NaN, so match the variant instead of comparing payloads.
    assert!(matches!(
        RbfSurrogate::fit(&samples, &[0.0, 1.0], f64::NAN),
        Err(OptError::BadShapeParameter(_))
    ));

    // Bad bounds are reported by index at every entry point, including a
    // reversed interval in a later dimension and non-finite endpoints.
    assert_eq!(
        latin_hypercube_sample(&[(0.0, 1.0), (2.0, 1.0)], 4, 0).unwrap_err(),
        OptError::BadBounds { index: 1, lo: 2.0, hi: 1.0 }
    );
    assert!(matches!(
        latin_hypercube_sample(&[(f64::NAN, 1.0)], 4, 0),
        Err(OptError::BadBounds { index: 0, .. })
    ));
    assert!(matches!(
        latin_hypercube_sample(&[(0.0, f64::INFINITY)], 4, 0),
        Err(OptError::BadBounds { index: 0, .. })
    ));
    assert_eq!(
        nsga2_minimize(&[], 8, 1, 0, |_| vec![0.0]).unwrap_err(),
        OptError::NoBounds
    );
    assert_eq!(
        nsga2_minimize(&[(1.0, 0.0)], 8, 1, 0, |_| vec![0.0]).unwrap_err(),
        OptError::BadBounds { index: 0, lo: 1.0, hi: 0.0 }
    );

    // Population sizes below 2 cannot breed (0 is not covered in-crate).
    assert_eq!(
        nsga2_minimize(&[(0.0, 1.0)], 0, 1, 0, |_| vec![0.0]).unwrap_err(),
        OptError::BadPopulationSize(0)
    );
}
