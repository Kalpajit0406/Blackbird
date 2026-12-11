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
pub fn equivalent_reversed_stress(
    s_amp: f64,
    s_mean: f64,
    yield_pa: f64,
    ultimate_pa: f64,
    model: MeanStressModel,
) -> f64 {
    if s_mean <= 0.0 || model == MeanStressModel::None {
        return s_amp;
    }
    match model {
        MeanStressModel::None => s_amp,
        MeanStressModel::Goodman => {
            let denom = (1.0 - s_mean / ultimate_pa).max(1e-6);
            s_amp / denom
        }
        MeanStressModel::Soderberg => {
            let denom = (1.0 - s_mean / yield_pa).max(1e-6);
            s_amp / denom
        }
        MeanStressModel::Gerber => {
            let denom = (1.0 - (s_mean / ultimate_pa).powi(2)).max(1e-6);
            s_amp / denom
        }
    }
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
        );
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
