//! Phase 3: Fatigue analysis — S-N curve lookup, ASTM E1049-85 rainflow cycle
//! counting, Goodman / Soderberg / Gerber mean-stress corrections, Miner damage.
//! Multiaxial fatigue uses signed von Mises equivalent stress (documented approximation).

use std::path::Path;

use blackbird_core::scene::sha256_hex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::material::{MaterialError, SnPoint, load_material};

#[derive(Debug, Error)]
pub enum FatigueError {
    #[error(transparent)]
    Material(#[from] MaterialError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid fatigue input: {0}")]
    InvalidInput(String),
    /// The mean stress is at or past the static strength, so the correction's
    /// denominator is zero or negative. That is a *failed* part, not a clamp:
    /// the Goodman/Soderberg/Gerber line reaches `sigma_a = 0` there, so no
    /// alternating amplitude has a finite equivalent.
    #[error(
        "mean stress {s_mean_pa:.4e} Pa is at or above {strength_name} {strength_pa:.4e} Pa \
         for the {model:?} correction, so the equivalent reversed stress is unbounded: the part \
         has already failed under the mean load. Reduce the mean stress or use a stronger \
         material; the amplitude {s_amp_pa:.4e} Pa cannot be corrected against a static failure"
    )]
    StaticFailureAtMeanStress {
        s_amp_pa: f64,
        s_mean_pa: f64,
        strength_name: &'static str,
        strength_pa: f64,
        model: MeanStressModel,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum MeanStressModel {
    None,
    #[default]
    Goodman,
    Soderberg,
    Gerber,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FatigueCycle {
    pub stress_amplitude_pa: f64,
    pub mean_stress_pa: f64,
    pub count: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
// Unknown fields are refused, not dropped: a typo'd key beside the
// correct one used to parse and solve as if it had never been written.
#[serde(deny_unknown_fields)]
pub struct FatigueScene {
    pub case_name: String,
    pub material: String,
    #[serde(default)]
    pub mean_stress_model: MeanStressModel,
    /// Stress history (Pa) for rainflow counting (uniaxial or signed von Mises).
    pub stress_history_pa: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FatigueResult {
    pub case_name: String,
    pub material: String,
    pub mean_stress_model: MeanStressModel,
    pub cycles: Vec<FatigueCycle>,
    pub miner_damage_per_block: f64,
    pub life_blocks: f64,
    pub life_cycles_equivalent: f64,
    pub scatter_band_note: String,
    pub results_hash: String,
}

/// Extracts turning points and performs ASTM E1049-85 rainflow cycle counting.
pub fn rainflow_count(history: &[f64]) -> Vec<FatigueCycle> {
    if history.len() < 2 {
        return Vec::new();
    }
    // Extract peaks and valleys
    let mut tp = Vec::with_capacity(history.len());
    tp.push(history[0]);
    for i in 1..(history.len() - 1) {
        let d1 = history[i] - history[i - 1];
        let d2 = history[i + 1] - history[i];
        if (d1 >= 0.0 && d2 < 0.0) || (d1 <= 0.0 && d2 > 0.0) {
            tp.push(history[i]);
        }
    }
    tp.push(*history.last().unwrap());

    let mut stack: Vec<f64> = Vec::with_capacity(tp.len());
    let mut cycles = Vec::new();

    for pt in tp {
        stack.push(pt);
        while stack.len() >= 3 {
            let n = stack.len();
            let x = (stack[n - 1] - stack[n - 2]).abs();
            let y = (stack[n - 2] - stack[n - 3]).abs();
            if x >= y {
                let s_a = 0.5 * y;
                let s_m = 0.5 * (stack[n - 2] + stack[n - 3]);
                if n == 3 {
                    // Half cycle
                    cycles.push(FatigueCycle {
                        stress_amplitude_pa: s_a,
                        mean_stress_pa: s_m,
                        count: 0.5,
                    });
                    stack.remove(0);
                } else {
                    // Full cycle
                    cycles.push(FatigueCycle {
                        stress_amplitude_pa: s_a,
                        mean_stress_pa: s_m,
                        count: 1.0,
                    });
                    stack.remove(n - 2);
                    stack.remove(n - 3);
                }
            } else {
                break;
            }
        }
    }

    for i in 0..stack.len().saturating_sub(1) {
        let s_a = 0.5 * (stack[i + 1] - stack[i]).abs();
        let s_m = 0.5 * (stack[i + 1] + stack[i]);
        if s_a > 0.0 {
            cycles.push(FatigueCycle {
                stress_amplitude_pa: s_a,
                mean_stress_pa: s_m,
                count: 0.5,
            });
        }
    }
    cycles
}

/// Applies the selected mean-stress correction to obtain an equivalent fully-reversed
/// stress amplitude `sigma_ar`.
///
/// A compressive mean (`s_mean <= 0`) is treated as fully reversed
/// (`sigma_ar = s_amp`). That is the conservative convention used by most
/// design codes: the beneficial effect of a compressive mean is ignored
/// rather than credited.
///
/// Returns `Err(FatigueError::StaticFailureAtMeanStress)` when the mean stress
/// reaches the strength that correction divides by (`S_u` for Goodman and
/// Gerber, `S_y` for Soderberg). At that point the correction line ends at
/// `sigma_a = 0`: the part is statically failed and **no** alternating
/// amplitude has a finite equivalent. The old code clamped the denominator to
/// `1e-6`, which turned a failed part into an enormous but plausible-looking
/// equivalent stress (and then into a finite, quotable life).
pub fn equivalent_reversed_stress(
    s_amp: f64,
    s_mean: f64,
    yield_pa: f64,
    ultimate_pa: f64,
    model: MeanStressModel,
) -> Result<f64, FatigueError> {
    if !s_amp.is_finite() || s_amp < 0.0 {
        return Err(FatigueError::InvalidInput(format!(
            "stress amplitude must be finite and non-negative, got {s_amp}"
        )));
    }
    if !s_mean.is_finite() {
        return Err(FatigueError::InvalidInput(format!(
            "mean stress must be finite, got {s_mean}"
        )));
    }
    if s_mean <= 0.0 || model == MeanStressModel::None {
        return Ok(s_amp);
    }
    // The denominator of every correction below divides by one of these, so a
    // non-positive or non-finite strength is refused here rather than producing
    // a sign-flipped or NaN correction.
    let (strength_name, strength_pa) = match model {
        MeanStressModel::None => return Ok(s_amp),
        MeanStressModel::Goodman | MeanStressModel::Gerber => ("ultimate strength", ultimate_pa),
        MeanStressModel::Soderberg => ("yield strength", yield_pa),
    };
    if !strength_pa.is_finite() || strength_pa <= 0.0 {
        return Err(FatigueError::InvalidInput(format!(
            "{strength_name} for the {model:?} correction must be finite and positive, got \
             {strength_pa}"
        )));
    }
    let ratio = s_mean / strength_pa;
    let denom = match model {
        MeanStressModel::None => 1.0,
        MeanStressModel::Goodman | MeanStressModel::Soderberg => 1.0 - ratio,
        MeanStressModel::Gerber => 1.0 - ratio * ratio,
    };
    if denom <= 0.0 {
        return Err(FatigueError::StaticFailureAtMeanStress {
            s_amp_pa: s_amp,
            s_mean_pa: s_mean,
            strength_name,
            strength_pa,
            model,
        });
    }
    Ok(s_amp / denom)
}

/// Log-log S-N life `N(sigma_ar)` from tabulated points.
///
/// Outside the tabulated stress range the curve is clamped to the end points,
/// which is the usual "runout" treatment: below the lowest tabulated stress the
/// life is the tabulated runout cycle count (e.g. 1e7), NOT infinite. That is
/// conservative for a steel with a genuine endurance limit (it still accumulates
/// a little damage below the knee) and is the only defensible choice for a
/// material such as aluminium, whose S-N curve keeps falling. `sigma_ar == 0`
/// gives a non-finite life because there is no cycle to count.
pub fn sn_cycles_for_stress(sn: &[SnPoint], sigma_ar: f64) -> f64 {
    // A NaN/infinity amplitude matched none of the comparisons below and fell
    // through to the last tabulated life, reporting a finite cycle count for
    // an undefined stress. Return a non-finite life instead (the caller's
    // `damage += count / n_f` then stays undefined rather than under-reporting).
    if !sigma_ar.is_finite() {
        return f64::NAN;
    }
    if sigma_ar <= 0.0 {
        return f64::INFINITY;
    }
    let mut pts = sn.to_vec();
    pts.sort_by(|a, b| a.cycles.total_cmp(&b.cycles));
    if pts.is_empty() {
        return f64::INFINITY;
    }
    // Below the lowest tabulated stress: clamp at the runout cycle count.
    if sigma_ar <= pts.last().unwrap().stress_amplitude_pa {
        return pts.last().unwrap().cycles;
    }
    // Above the highest tabulated stress: clamp at the shortest tabulated life.
    if sigma_ar >= pts[0].stress_amplitude_pa {
        return pts[0].cycles;
    }
    for w in pts.windows(2) {
        let s0 = w[0].stress_amplitude_pa;
        let s1 = w[1].stress_amplitude_pa;
        // A flat endurance plateau (s0 == s1) has no log-log slope; testing
        // it used to divide 0 by 0 when sigma_ar equalled the plateau stress.
        // Positive, decreasing brackets only; a validated curve is that.
        if !(s0 > 0.0 && s1 > 0.0) || s1 >= s0 {
            continue;
        }
        if sigma_ar <= s0 && sigma_ar >= s1 {
            let t = (sigma_ar.ln() - s0.ln()) / (s1.ln() - s0.ln());
            let log_n = w[0].cycles.ln() + t * (w[1].cycles.ln() - w[0].cycles.ln());
            return log_n.exp();
        }
    }
    pts.last().unwrap().cycles
}

pub fn run_fatigue_analysis(
    scene: &FatigueScene,
    materials_dir: Option<&Path>,
) -> Result<FatigueResult, FatigueError> {
    if scene.stress_history_pa.len() < 2 {
        return Err(FatigueError::InvalidInput(
            "stress_history_pa must contain at least 2 points".into(),
        ));
    }
    // A non-finite sample in the middle of the history was silently skipped by
    // the turning-point comparison (every comparison with NaN is false), which
    // changed the cycle count instead of reporting the bad sample. Name it.
    for (i, &value) in scene.stress_history_pa.iter().enumerate() {
        if !value.is_finite() {
            return Err(FatigueError::InvalidInput(format!(
                "stress_history_pa[{i}] is not finite: {value}"
            )));
        }
    }
    let mat = load_material(&scene.material, materials_dir)?;
    let strength = mat.require_strength()?;
    let sn = mat.require_sn_curve()?;

    let cycles = rainflow_count(&scene.stress_history_pa);
    let mut damage = 0.0_f64;
    let mut total_cycles = 0.0_f64;
    for c in &cycles {
        let s_eq = equivalent_reversed_stress(
            c.stress_amplitude_pa,
            c.mean_stress_pa,
            strength.yield_pa,
            strength.ultimate_pa,
            scene.mean_stress_model,
        )?;
        let n_f = sn_cycles_for_stress(sn, s_eq);
        damage += c.count / n_f;
        total_cycles += c.count;
    }

    let life_blocks = if damage > 0.0 {
        1.0 / damage
    } else {
        f64::INFINITY
    };
    let life_cycles_equivalent = if damage > 0.0 {
        total_cycles / damage
    } else {
        f64::INFINITY
    };

    let results_hash = sha256_hex(&serde_json::to_vec(&life_cycles_equivalent)?);
    Ok(FatigueResult {
        case_name: scene.case_name.clone(),
        material: mat.name,
        mean_stress_model: scene.mean_stress_model,
        cycles,
        miner_damage_per_block: damage,
        life_blocks,
        life_cycles_equivalent,
        scatter_band_note: "S-N log-log interpolation; typical metallic fatigue scatter band is +/- 2x on life".to_string(),
        results_hash,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const YS: f64 = 900.0e6;
    const UTS: f64 = 1_100.0e6;

    #[test]
    fn a_mean_stress_at_the_static_strength_is_a_failed_part_not_a_clamp() {
        // Goodman: sigma_a / S_e + sigma_m / S_u = 1. At a mean of exactly S_u the
        // line ends at sigma_a = 0, so the equivalent reversed stress is
        // unbounded. The old `denom.max(1e-6)` returned 1e6 * sigma_a here and
        // then a finite, quotable life for a part that had already failed.
        let err = equivalent_reversed_stress(50.0e6, UTS, YS, UTS, MeanStressModel::Goodman)
            .expect_err("a mean at the ultimate strength must be refused");
        assert!(
            matches!(err, FatigueError::StaticFailureAtMeanStress { .. }),
            "wrong error: {err}"
        );
        assert!(err.to_string().contains("already failed"), "{err}");
        assert!(err.to_string().contains("ultimate strength"), "{err}");

        // Just below it the correction is finite and grows steeply.
        let near = equivalent_reversed_stress(50.0e6, 0.99 * UTS, YS, UTS, MeanStressModel::Goodman)
            .expect("0.99 S_u is a valid mean");
        assert!((near - 50.0e6 / 0.01).abs() < 1.0, "near {near}");

        // Soderberg divides by the yield strength, so it fails earlier.
        let err = equivalent_reversed_stress(50.0e6, YS, YS, UTS, MeanStressModel::Soderberg)
            .expect_err("Soderberg at the yield strength must be refused");
        assert!(err.to_string().contains("yield strength"), "{err}");

        // Gerber divides by 1 - (sigma_m/S_u)^2: the same endpoint.
        let err = equivalent_reversed_stress(50.0e6, UTS, YS, UTS, MeanStressModel::Gerber)
            .expect_err("Gerber at the ultimate strength must be refused");
        assert!(err.to_string().contains("ultimate strength"), "{err}");
    }

    #[test]
    fn the_corrections_order_themselves_and_ignore_a_compressive_mean() {
        // Soderberg is the most conservative (smallest denominator), then
        // Goodman, then Gerber: the same mean stress must give
        // sigma_ar(Soderberg) > sigma_ar(Goodman) > sigma_ar(Gerber).
        let mean = 200.0e6;
        let amp = 100.0e6;
        let sod = equivalent_reversed_stress(amp, mean, YS, UTS, MeanStressModel::Soderberg)
            .expect("valid Soderberg mean");
        let good = equivalent_reversed_stress(amp, mean, YS, UTS, MeanStressModel::Goodman)
            .expect("valid Goodman mean");
        let ger = equivalent_reversed_stress(amp, mean, YS, UTS, MeanStressModel::Gerber)
            .expect("valid Gerber mean");
        assert!(sod > good && good > ger, "S {sod} G {good} Ger {ger}");
        assert!((good - amp / (1.0 - mean / UTS)).abs() < 1e-6, "Goodman {good}");

        // A compressive mean is ignored (conservative) and needs no strength.
        assert_eq!(
            equivalent_reversed_stress(amp, -80.0e6, YS, UTS, MeanStressModel::Goodman).unwrap(),
            amp
        );
        // `None` returns the amplitude as given.
        assert_eq!(
            equivalent_reversed_stress(amp, mean, YS, UTS, MeanStressModel::None).unwrap(),
            amp
        );
    }

    #[test]
    fn sn_interpolation_brackets_a_decreasing_curve_and_never_divides_by_zero() {
        let sn = vec![
            SnPoint { cycles: 1.0e4, stress_amplitude_pa: 1.5e8 },
            SnPoint { cycles: 1.0e7, stress_amplitude_pa: 1.0e8 },
            SnPoint { cycles: 1.0e9, stress_amplitude_pa: 1.0e8 },
        ];
        // Log-log midpoint between 1e4 and 1e7 cycles.
        let mid = sn_cycles_for_stress(&sn, (1.5e8_f64 * 1.0e8).sqrt());
        let want = (1.0e4_f64 * 1.0e7).sqrt();
        assert!((mid - want).abs() / want < 1e-12, "mid {mid} want {want}");
        // Clamped at the tabulated ends (shortest and runout life). The
        // plateau stress is the runout stress, so it returns the runout life.
        assert_eq!(sn_cycles_for_stress(&sn, 2.0e8), 1.0e4);
        assert_eq!(sn_cycles_for_stress(&sn, 1.0e8), 1.0e9);
        // A mid-curve plateau stress still interpolates finitely.
        let mid_plateau = vec![
            SnPoint { cycles: 1.0e4, stress_amplitude_pa: 1.5e8 },
            SnPoint { cycles: 1.0e5, stress_amplitude_pa: 1.2e8 },
            SnPoint { cycles: 1.0e7, stress_amplitude_pa: 1.2e8 },
            SnPoint { cycles: 1.0e9, stress_amplitude_pa: 1.0e8 },
        ];
        let at_plateau = sn_cycles_for_stress(&mid_plateau, 1.2e8);
        assert!(at_plateau.is_finite() && at_plateau > 0.0, "plateau life {at_plateau}");
        // Undefined inputs do not fall through to a made-up finite life.
        assert!(sn_cycles_for_stress(&sn, f64::NAN).is_nan());
        assert_eq!(sn_cycles_for_stress(&sn, -1.0), f64::INFINITY);
        assert_eq!(sn_cycles_for_stress(&sn, 0.0), f64::INFINITY);
    }

    #[test]
    fn a_non_finite_stress_history_is_refused_naming_its_index() {
        for (i, bad) in [f64::NAN, f64::INFINITY].into_iter().enumerate() {
            let mut history = vec![0.0, 1.0e7, 2.0e7, 1.0e7];
            history[i + 1] = bad;
            let scene = FatigueScene {
                case_name: "bad_history".into(),
                material: "Steel 4340".into(),
                mean_stress_model: MeanStressModel::Goodman,
                stress_history_pa: history,
            };
            let err = run_fatigue_analysis(&scene, None).expect_err("non-finite sample must refuse");
            assert!(
                err.to_string().contains(&format!("stress_history_pa[{}]", i + 1)),
                "error should name the index: {err}"
            );
        }
    }

    #[test]
    fn non_physical_inputs_are_refused_by_name() {
        for (amp, mean, y, u, model, what) in [
            (f64::NAN, 10.0e6, YS, UTS, MeanStressModel::Goodman, "stress amplitude"),
            (-1.0, 10.0e6, YS, UTS, MeanStressModel::Goodman, "stress amplitude"),
            (10.0e6, f64::INFINITY, YS, UTS, MeanStressModel::Goodman, "mean stress"),
            (10.0e6, 10.0e6, YS, 0.0, MeanStressModel::Goodman, "ultimate strength"),
            (10.0e6, 10.0e6, f64::NAN, UTS, MeanStressModel::Soderberg, "yield strength"),
        ] {
            let err = equivalent_reversed_stress(amp, mean, y, u, model).expect_err(what);
            assert!(
                err.to_string().contains(what),
                "{what}: unexpected message {err}"
            );
        }
    }
}
