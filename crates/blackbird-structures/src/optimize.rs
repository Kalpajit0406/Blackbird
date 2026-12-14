//! Phase 7: Design optimization — 2D SIMP topology optimization (OC + sensitivity filter)
//! and bar/beam sizing optimization.

use blackbird_core::scene::sha256_hex;
use faer::Mat;
use faer::prelude::Solve;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum OptimizeError {
    #[error("invalid optimization parameter: {0}")]
    InvalidParam(String),
    #[error(
        "the SIMP stiffness solve returned a non-finite displacement; \
         the design has a mechanism — check the supports and the load path"
    )]
    SingularSystem,
    #[error(
        "the initial uniform design has compliance {compliance_j:.3e} J: with no strain energy there          is no reduction to report (check that the load vector is non-zero and the supports leave a \
         load path)"
    )]
    NoInitialCompliance { compliance_j: f64 },
    #[error(
        "the sensitivity filter for element {element} has no neighbour weight (sum {sum}); \
         the filter radius {r_min} must be large enough that at least the element itself is included"
    )]
    EmptyFilter {
        element: usize,
        sum: f64,
        r_min: f64,
    },
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SimpTopologyResult {
    pub nx: usize,
    pub ny: usize,
    pub volume_fraction_target: f64,
    pub volume_fraction_achieved: f64,
    pub initial_compliance_j: f64,
    pub final_compliance_j: f64,
    pub compliance_reduction_fraction: f64,
    pub densities: Vec<f64>,
    pub iterations: usize,
    pub results_hash: String,
}

fn unit_q4_plane_stress_ke(e_pa: f64, nu: f64) -> [[f64; 8]; 8] {
    let k = [
        0.5 - nu / 6.0,
        0.125 + nu / 8.0,
        -0.25 - nu / 12.0,
        -0.125 + 3.0 * nu / 8.0,
        -0.25 + nu / 12.0,
        -0.125 - nu / 8.0,
        nu / 6.0,
        0.125 - 3.0 * nu / 8.0,
    ];
    let fac = e_pa / (1.0 - nu * nu);
    let idx = [
        [0, 1, 2, 3, 4, 5, 6, 7],
        [1, 0, 7, 6, 5, 4, 3, 2],
        [2, 7, 0, 5, 6, 3, 4, 1],
        [3, 6, 5, 0, 7, 2, 1, 4],
        [4, 5, 6, 7, 0, 1, 2, 3],
        [5, 4, 3, 2, 1, 0, 7, 6],
        [6, 3, 4, 1, 2, 7, 0, 5],
        [7, 2, 1, 4, 3, 6, 5, 0],
    ];
    let mut ke = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        for j in 0..8 {
            ke[i][j] = fac * k[idx[i][j]];
        }
    }
    ke
}

/// Void density in the SIMP interpolation. The interpolated stiffness is
/// `E_min + rho^penal (E0 - E_min)`, so an exactly-zero density would leave only
/// `E_min`; `1e-3` is the classic 88-line SIMP void value and keeps the
/// stiffness matrix conditioned while reading as "no material".
const SIMP_VOID_DENSITY: f64 = 1e-3;

/// Bisection tolerance on the optimality-criteria multiplier, relative to the
/// bracket width. `1e-4` is the value the published 88-line SIMP code uses and
/// is far below the move limit, so the volume constraint is satisfied to
/// `1e-4 * volume` before the update stops.
const OC_BISECTION_RTOL: f64 = 1e-4;

/// Runs 2D SIMP topology optimization on the classic MBB half-beam
/// (left edge symmetry `ux=0`, bottom-right roller `uy=0`, top-left downward load).
/// Dense-stiffness DOF budget for the SIMP MBB solver (adversarial
/// cycle 8): the analysis assembles a dense `n_dof x n_dof` matrix, so
/// the grid is capped where that matrix is 32 MiB instead of aborting
/// on allocation for absurd grids.
pub const MAX_SIMP_DENSE_DOF: usize = 2048;

pub fn run_simp_mbb_2d(
    nx: usize,
    ny: usize,
    vol_frac: f64,
    penal: f64,
    r_min: f64,
    max_iter: usize,
) -> Result<SimpTopologyResult, OptimizeError> {
    if nx < 4 || ny < 2 || vol_frac <= 0.0 || vol_frac >= 1.0 {
        return Err(OptimizeError::InvalidParam(
            "require nx >= 4, ny >= 2, 0 < vol_frac < 1".into(),
        ));
    }
    if !penal.is_finite() || penal <= 0.0 {
        return Err(OptimizeError::InvalidParam(
            "require a finite penal > 0 (the SIMP exponent, typically 3)".into(),
        ));
    }
    if !r_min.is_finite() || r_min <= 0.0 {
        return Err(OptimizeError::InvalidParam(
            "require a finite r_min > 0 (the sensitivity filter radius, in elements)".into(),
        ));
    }
    // Dense-stiffness budget (adversarial cycle 8): `analyze` builds a
    // dense n_dof x n_dof matrix and LU-factorizes it, so nx=ny=100000
    // allocated ~1e20 bytes and aborted the process (rc -6) instead of
    // erroring. Cap the DOF count where the dense matrix is 2048^2 f64
    // = 32 MiB; the shipped default is 18x6 (266 dof).
    let n_dof_cap = nx
        .checked_add(1)
        .and_then(|x| ny.checked_add(1).and_then(|y| x.checked_mul(y)))
        .and_then(|n| n.checked_mul(2));
    match n_dof_cap {
        Some(n_dof) if n_dof <= MAX_SIMP_DENSE_DOF => {}
        _ => {
            return Err(OptimizeError::InvalidParam(format!(
                "nx={nx} ny={ny} exceeds the dense-stiffness budget \
                 (MAX_SIMP_DENSE_DOF = {MAX_SIMP_DENSE_DOF} dof; the solver \
                 builds a dense dof x dof matrix): reduce nx or ny"
            )));
        }
    }
    if max_iter == 0 {
        return Err(OptimizeError::InvalidParam(
            "require max_iter >= 1 so at least one density update happens".into(),
        ));
    }
    let e0 = 1.0_f64;
    let e_min = 1e-6_f64;
    let nu = 0.3_f64;
    let ke0 = unit_q4_plane_stress_ke(e0, nu);

    let n_el = nx * ny;
    let n_nodes = (nx + 1) * (ny + 1);
    let n_dof = 2 * n_nodes;

    // Symmetry on left edge (i=0 -> ux=0), roller at bottom-right (i=nx, j=0 -> uy=0)
    // Node numbering: j=0 at bottom, j=ny at top; nid = i*(ny+1) + j
    let mut is_fixed = vec![false; n_dof];
    for j in 0..=ny {
        is_fixed[2 * j] = true; // i=0, ux=0
    }
    is_fixed[2 * (nx * (ny + 1)) + 1] = true; // bottom-right (nx, 0), uy=0
    let free_dofs: Vec<usize> = (0..n_dof).filter(|&d| !is_fixed[d]).collect();
    let nf = free_dofs.len();

    let mut f_vec = vec![0.0_f64; n_dof];
    f_vec[2 * ny + 1] = -1.0; // top-left node (0, ny), downward Fy = -1

    let mut rho = vec![vol_frac; n_el];
    let mut initial_compliance = 0.0_f64;

    // Precompute sensitivity filter weights
    let mut filter_nbrs: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_el];
    for i1 in 0..nx {
        for j1 in 0..ny {
            let e1 = i1 * ny + j1;
            let r_ceil = r_min.ceil() as isize;
            for di in -r_ceil..=r_ceil {
                for dj in -r_ceil..=r_ceil {
                    let i2 = i1 as isize + di;
                    let j2 = j1 as isize + dj;
                    if i2 >= 0 && i2 < nx as isize && j2 >= 0 && j2 < ny as isize {
                        let dist = ((di * di + dj * dj) as f64).sqrt();
                        if dist <= r_min {
                            filter_nbrs[e1].push(((i2 as usize) * ny + (j2 as usize), r_min - dist));
                        }
                    }
                }
            }
        }
    }

    // Assemble, solve and score one design. Used by every optimality-criteria
    // iteration and once more after the loop, so the reported compliance
    // belongs to the densities that are actually returned.
    let analyze = |rho: &[f64]| -> Result<(Vec<f64>, f64, Vec<f64>), OptimizeError> {
        let mut k_glob = vec![0.0_f64; n_dof * n_dof];
        let mut elem_maps = Vec::with_capacity(n_el);
        for i in 0..nx {
            for j in 0..ny {
                let e = i * ny + j;
                let n_bl = i * (ny + 1) + j;
                let n_br = (i + 1) * (ny + 1) + j;
                let n_tr = (i + 1) * (ny + 1) + (j + 1);
                let n_tl = i * (ny + 1) + (j + 1);
                // Counter-clockwise Q4: bl, br, tr, tl
                let map = [
                    2 * n_bl, 2 * n_bl + 1,
                    2 * n_br, 2 * n_br + 1,
                    2 * n_tr, 2 * n_tr + 1,
                    2 * n_tl, 2 * n_tl + 1,
                ];
                let e_eff = e_min + rho[e].powf(penal) * (e0 - e_min);
                for a in 0..8 {
                    for b in 0..8 {
                        k_glob[map[a] * n_dof + map[b]] += e_eff * ke0[a][b];
                    }
                }
                elem_maps.push(map);
            }
        }

        let k_ff = Mat::<f64>::from_fn(nf, nf, |r, c| k_glob[free_dofs[r] * n_dof + free_dofs[c]]);
        let rhs = Mat::<f64>::from_fn(nf, 1, |r, _| f_vec[free_dofs[r]]);
        let u_f = k_ff.partial_piv_lu().solve(&rhs);
        let mut u = vec![0.0_f64; n_dof];
        for (idx_f, &gd) in free_dofs.iter().enumerate() {
            let value = u_f[(idx_f, 0)];
            if !value.is_finite() {
                return Err(OptimizeError::SingularSystem);
            }
            u[gd] = value;
        }

        let mut compliance = 0.0_f64;
        let mut dc = vec![0.0_f64; n_el];
        for (e, map) in elem_maps.iter().enumerate() {
            let mut ue_k_ue = 0.0;
            for a in 0..8 {
                for b in 0..8 {
                    ue_k_ue += u[map[a]] * ke0[a][b] * u[map[b]];
                }
            }
            let e_eff = e_min + rho[e].powf(penal) * (e0 - e_min);
            compliance += e_eff * ue_k_ue;
            dc[e] = -penal * rho[e].powf(penal - 1.0) * (e0 - e_min) * ue_k_ue;
        }
        if !compliance.is_finite() {
            return Err(OptimizeError::SingularSystem);
        }
        Ok((u, compliance, dc))
    };

    for iter in 0..max_iter {
        let (_, compliance, dc) = analyze(&rho)?;
        if iter == 0 {
            initial_compliance = compliance;
        }

        // Sensitivity filter
        let mut dcn = vec![0.0_f64; n_el];
        for e in 0..n_el {
            let mut num = 0.0;
            let mut den = 0.0;
            for &(nbr, w) in &filter_nbrs[e] {
                num += w * rho[nbr] * dc[nbr];
                den += w;
            }
            // The element itself is always a neighbour (distance 0, weight
            // `r_min`), so `den >= r_min > 0`. The old `den.max(1e-12)` would
            // have divided by 1e-12 and produced a 1e12-scaled sensitivity if
            // that invariant ever broke; name it instead.
            if den <= 0.0 || !den.is_finite() {
                return Err(OptimizeError::EmptyFilter {
                    element: e,
                    sum: den,
                    r_min,
                });
            }
            dcn[e] = num / (rho[e] * den);
        }

        // Optimality Criteria (OC) update with bisection
        let mut l1 = 0.0_f64;
        let mut l2 = 1e9_f64;
        let move_lim = 0.2_f64;
        let mut rho_new = rho.clone();
        loop {
            // Relative bracket width. `l2` starts at 1e9 and is only ever
            // replaced by a positive midpoint, so `l1 + l2 > 0`; the old
            // `(l1 + l2).max(1e-12)` floor was dead code that would have hidden
            // a broken bracket.
            let rel_width = (l2 - l1) / (l1 + l2);
            if !rel_width.is_finite() || rel_width <= OC_BISECTION_RTOL {
                break;
            }
            let lmid = 0.5 * (l1 + l2);
            let mut v_sum = 0.0;
            for e in 0..n_el {
                // `dcn <= 0` for minimum compliance (it is `-penal * rho^(p-1)
                // * u'Ke u` under a non-negative filter), so the ratio is
                // non-negative. An element with exactly zero strain energy has
                // no optimality ratio: `be = 0` sends it to the void density,
                // which is where the update would take it anyway. The old
                // `.max(1e-12)` reached the same density through a floor.
                let ratio = -dcn[e] / lmid;
                let be = if ratio > 0.0 { ratio.sqrt() } else { 0.0 };
                let cand = (rho[e] * be)
                    .min(rho[e] + move_lim)
                    .min(1.0)
                    .max(rho[e] - move_lim)
                    .max(SIMP_VOID_DENSITY);
                rho_new[e] = cand;
                v_sum += cand;
            }
            if v_sum > vol_frac * (n_el as f64) {
                l1 = lmid;
            } else {
                l2 = lmid;
            }
        }
        rho = rho_new;
    }

    // Score the design that is actually returned (the loop's last update
    // happens after the last solve).
    let (_, final_compliance, _) = analyze(&rho)?;
    let vol_achieved = rho.iter().sum::<f64>() / (n_el as f64);
    // A uniform design with no strain energy has nothing to reduce: the old
    // `initial_compliance.max(1e-18)` turned 0/0 into a reported 100 % gain.
    if initial_compliance <= 0.0 || !initial_compliance.is_finite() {
        return Err(OptimizeError::NoInitialCompliance {
            compliance_j: initial_compliance,
        });
    }
    let reduction = (initial_compliance - final_compliance) / initial_compliance;
    let results_hash = sha256_hex(&serde_json::to_vec(&rho)?);
    Ok(SimpTopologyResult {
        nx,
        ny,
        volume_fraction_target: vol_frac,
        volume_fraction_achieved: vol_achieved,
        initial_compliance_j: initial_compliance,
        final_compliance_j: final_compliance,
        compliance_reduction_fraction: reduction,
        densities: rho,
        iterations: max_iter,
        results_hash,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SizingOptResult {
    pub initial_mass_kg: f64,
    pub optimized_mass_kg: f64,
    pub final_tip_deflection_m: f64,
    pub optimized_width_m: f64,
    pub optimized_height_m: f64,
    /// True when the manufacturing minimum `b_min_m` (not the deflection
    /// limit) set the width, so `final_tip_deflection_m < delta_max_m`.
    pub width_limited_by_b_min: bool,
    pub results_hash: String,
}

fn require_positive(name: &str, value: f64) -> Result<(), OptimizeError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(OptimizeError::InvalidParam(format!(
            "{name} must be a positive finite number, got {value}"
        )))
    }
}

/// Optimizes rectangular cantilever cross-section `(b, h = 2 b)` to minimize
/// mass subject to tip deflection `delta <= delta_max`. The width is held at
/// or above the manufacturing minimum `b_min_m`; when that minimum governs,
/// the reported deflection is below `delta_max` and the mass is recomputed
/// from the actual section.
pub fn optimize_cantilever_sizing(
    length_m: f64,
    e_pa: f64,
    rho_kg_m3: f64,
    tip_load_n: f64,
    delta_max_m: f64,
    b_init_m: f64,
    b_min_m: f64,
) -> Result<SizingOptResult, OptimizeError> {
    require_positive("length_m", length_m)?;
    require_positive("e_pa", e_pa)?;
    require_positive("rho_kg_m3", rho_kg_m3)?;
    require_positive("delta_max_m", delta_max_m)?;
    require_positive("b_init_m", b_init_m)?;
    if !tip_load_n.is_finite() {
        return Err(OptimizeError::InvalidParam(format!(
            "tip_load_n must be finite, got {tip_load_n}"
        )));
    }
    if !b_min_m.is_finite() || b_min_m < 0.0 {
        return Err(OptimizeError::InvalidParam(format!(
            "b_min_m must be finite and >= 0 (0 disables the minimum), got {b_min_m}"
        )));
    }
    // With h = 2*b, I = b*(2b)^3 / 12 = (2/3) b^4, A = 2 b^2.
    // delta = P L^3 / (3 E I) <= delta_max -> b_opt = (P L^3 / (2 E delta_max))^(1/4)
    let load = tip_load_n.abs();
    let b_opt = (load * length_m.powi(3) / (2.0 * e_pa * delta_max_m)).powf(0.25);
    let b = b_opt.max(b_min_m);
    let h = 2.0 * b;
    let initial_mass = rho_kg_m3 * (2.0 * b_init_m * b_init_m) * length_m;
    let opt_mass = rho_kg_m3 * (b * h) * length_m;
    let i_opt = b * h.powi(3) / 12.0;
    let final_delta = if i_opt > 0.0 {
        load * length_m.powi(3) / (3.0 * e_pa * i_opt)
    } else {
        0.0
    };
    let results_hash = sha256_hex(&serde_json::to_vec(&(b, opt_mass))?);
    Ok(SizingOptResult {
        initial_mass_kg: initial_mass,
        optimized_mass_kg: opt_mass,
        final_tip_deflection_m: final_delta,
        optimized_width_m: b,
        optimized_height_m: h,
        width_limited_by_b_min: b > b_opt,
        results_hash,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simp_reduces_compliance_and_holds_the_volume_target() {
        let res = run_simp_mbb_2d(18, 6, 0.5, 3.0, 1.5, 25).unwrap();
        assert!(
            res.final_compliance_j < res.initial_compliance_j,
            "C {:.3} -> {:.3}",
            res.initial_compliance_j,
            res.final_compliance_j
        );
        assert!(
            res.compliance_reduction_fraction >= 0.30,
            "reduction {:.3}",
            res.compliance_reduction_fraction
        );
        let vol_err = (res.volume_fraction_achieved - 0.5).abs();
        assert!(vol_err <= 0.01, "volume error {vol_err}");
        assert_eq!(res.densities.len(), 18 * 6);
        assert!(res.densities.iter().all(|d| (1e-3..=1.0).contains(d)));
    }

    #[test]
    fn simp_is_deterministic() {
        let a = run_simp_mbb_2d(10, 4, 0.5, 3.0, 1.2, 6).unwrap();
        let b = run_simp_mbb_2d(10, 4, 0.5, 3.0, 1.2, 6).unwrap();
        assert_eq!(a.results_hash, b.results_hash);
        assert_eq!(a.densities, b.densities);
    }

    #[test]
    fn simp_rejects_non_physical_settings() {
        for (nx, ny, vol, penal, r_min, iters, needle) in [
            (2_usize, 4_usize, 0.5, 3.0, 1.5, 5_usize, "nx >= 4"),
            (10, 1, 0.5, 3.0, 1.5, 5, "ny >= 2"),
            (10, 4, 0.0, 3.0, 1.5, 5, "vol_frac"),
            (10, 4, 1.0, 3.0, 1.5, 5, "vol_frac"),
            (10, 4, 0.5, 0.0, 1.5, 5, "penal"),
            (10, 4, 0.5, 3.0, 0.0, 5, "r_min"),
            (10, 4, 0.5, 3.0, 1.5, 0, "max_iter"),
        ] {
            let err = run_simp_mbb_2d(nx, ny, vol, penal, r_min, iters).unwrap_err();
            assert!(
                matches!(err, OptimizeError::InvalidParam(_)),
                "{err}"
            );
            assert!(err.to_string().contains(needle), "{err} vs {needle}");
        }
    }

    #[test]
    fn sizing_hits_the_deflection_limit_and_lightens_the_section() {
        let opt = optimize_cantilever_sizing(1.0, 200.0e9, 7850.0, 1000.0, 0.001, 0.1, 0.0).unwrap();
        assert!(opt.optimized_mass_kg < opt.initial_mass_kg);
        assert!(!opt.width_limited_by_b_min);
        let rel = (opt.final_tip_deflection_m - 0.001).abs() / 0.001;
        assert!(rel < 1e-6, "deflection {:.6e} (rel {rel:.2e})", opt.final_tip_deflection_m);
        // Mass from the closed-form section.
        let (b, h) = (opt.optimized_width_m, opt.optimized_height_m);
        assert!((h - 2.0 * b).abs() < 1e-15);
        let mass = 7850.0 * b * h * 1.0;
        assert!((opt.optimized_mass_kg - mass).abs() < 1e-9);
    }

    #[test]
    fn sizing_honours_the_manufacturing_minimum() {
        let unconstrained =
            optimize_cantilever_sizing(1.0, 200.0e9, 7850.0, 1000.0, 0.001, 0.1, 0.0).unwrap();
        let b_min = 2.0 * unconstrained.optimized_width_m;
        let limited =
            optimize_cantilever_sizing(1.0, 200.0e9, 7850.0, 1000.0, 0.001, 0.1, b_min).unwrap();
        assert!(limited.width_limited_by_b_min);
        assert!((limited.optimized_width_m - b_min).abs() < 1e-15);
        assert!(
            limited.final_tip_deflection_m < 0.001,
            "a thicker section must deflect less, got {}",
            limited.final_tip_deflection_m
        );
        assert!(limited.optimized_mass_kg > unconstrained.optimized_mass_kg);
    }

    #[test]
    fn sizing_rejects_non_physical_inputs() {
        let base = (1.0, 200.0e9, 7850.0, 1000.0, 0.001, 0.1, 0.0);
        for (idx, value, needle) in [
            (0_usize, 0.0_f64, "length_m"),
            (1, -1.0, "e_pa"),
            (2, 0.0, "rho_kg_m3"),
            (4, 0.0, "delta_max_m"),
            (5, 0.0, "b_init_m"),
            (6, -1.0, "b_min_m"),
        ] {
            let mut args = base;
            match idx {
                0 => args.0 = value,
                1 => args.1 = value,
                2 => args.2 = value,
                4 => args.4 = value,
                5 => args.5 = value,
                _ => args.6 = value,
            }
            let err =
                optimize_cantilever_sizing(args.0, args.1, args.2, args.3, args.4, args.5, args.6)
                    .unwrap_err();
            assert!(err.to_string().contains(needle), "{err} vs {needle}");
        }
        let err = optimize_cantilever_sizing(1.0, 200.0e9, 7850.0, f64::NAN, 0.001, 0.1, 0.0)
            .unwrap_err();
        assert!(err.to_string().contains("tip_load_n"), "{err}");
    }
}
