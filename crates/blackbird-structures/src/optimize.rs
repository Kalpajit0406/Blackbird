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

/// Runs 2D SIMP topology optimization on the classic MBB half-beam
/// (left edge symmetry `ux=0`, bottom-right roller `uy=0`, top-left downward load).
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
    let mut final_compliance = 0.0_f64;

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

    for iter in 0..max_iter {
        let mut k_glob = vec![0.0_f64; n_dof * n_dof];
        let mut elem_maps = Vec::with_capacity(n_el);
        for i in 0..nx {
            for j in 0..ny {
                let e = i * ny + j;
                let n_bl = i * (ny + 1) + j;
                let n_br = (i + 1) * (ny + 1) + j;
                let n_tr = (i + 1) * (ny + 1) + (j + 1);
                let n_tl = i * (ny + 1) + (j + 1);
                // Counter-clockwise Q4: tl, tr, br, bl or bl, br, tr, tl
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
            u[gd] = u_f[(idx_f, 0)];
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
        if iter == 0 {
            initial_compliance = compliance;
        }
        final_compliance = compliance;

        // Sensitivity filter
        let mut dcn = vec![0.0_f64; n_el];
        for e in 0..n_el {
            let mut num = 0.0;
            let mut den = 0.0;
            for &(nbr, w) in &filter_nbrs[e] {
                num += w * rho[nbr] * dc[nbr];
                den += w;
            }
            dcn[e] = num / (rho[e] * den.max(1e-12));
        }

        // Optimality Criteria (OC) update with bisection
        let mut l1 = 0.0_f64;
        let mut l2 = 1e9_f64;
        let move_lim = 0.2_f64;
        let mut rho_new = rho.clone();
        while (l2 - l1) / (l1 + l2).max(1e-12) > 1e-4 {
            let lmid = 0.5 * (l1 + l2);
            let mut v_sum = 0.0;
            for e in 0..n_el {
                let be = (-dcn[e] / lmid).max(1e-12).sqrt();
                let cand = (rho[e] * be)
                    .min(rho[e] + move_lim)
                    .min(1.0)
                    .max(rho[e] - move_lim)
                    .max(1e-3);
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

    let vol_achieved = rho.iter().sum::<f64>() / (n_el as f64);
    let reduction = (initial_compliance - final_compliance) / initial_compliance.max(1e-18);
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
    pub results_hash: String,
}

/// Optimizes rectangular cantilever cross-section `(b, h)` to minimize mass
/// subject to tip deflection `delta <= delta_max` (`b >= b_min`, `h = 2*b`).
pub fn optimize_cantilever_sizing(
    length_m: f64,
    e_pa: f64,
    rho_kg_m3: f64,
    tip_load_n: f64,
    delta_max_m: f64,
    b_init_m: f64,
) -> Result<SizingOptResult, OptimizeError> {
    if length_m <= 0.0 || delta_max_m <= 0.0 || b_init_m <= 0.0 {
        return Err(OptimizeError::InvalidParam("positive sizing inputs required".into()));
    }
    // With h = 2*b, I = b*(2b)^3 / 12 = (2/3) b^4, A = 2 b^2.
    // delta = P L^3 / (3 E I) <= delta_max -> b_opt = (P L^3 / (2 E delta_max))^(1/4)
    let b_opt = (tip_load_n.abs() * length_m.powi(3) / (2.0 * e_pa * delta_max_m)).powf(0.25);
    let h_opt = 2.0 * b_opt;
    let initial_mass = rho_kg_m3 * (2.0 * b_init_m * b_init_m) * length_m;
    let opt_mass = rho_kg_m3 * (b_opt * h_opt) * length_m;
    let i_opt = b_opt * h_opt.powi(3) / 12.0;
    let final_delta = tip_load_n.abs() * length_m.powi(3) / (3.0 * e_pa * i_opt);
    let results_hash = sha256_hex(&serde_json::to_vec(&(b_opt, opt_mass))?);
    Ok(SizingOptResult {
        initial_mass_kg: initial_mass,
        optimized_mass_kg: opt_mass,
        final_tip_deflection_m: final_delta,
        optimized_width_m: b_opt,
        optimized_height_m: h_opt,
        results_hash,
    })
}
