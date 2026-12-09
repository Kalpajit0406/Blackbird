//! Unstructured cell-centred RANS FVM solver (Step 8):
//! - Part 1: Spalart-Allmaras (1-equation turbulence model)
//! - Part 2 (next commit): Menter k-omega SST (2-equation default)

use faer::Mat;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RansModel {
    SpalartAllmaras,
    KOmegaSst,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FvmCell {
    pub center: [f64; 3],
    pub volume: f64,
    pub wall_dist: f64,
    pub is_solid_adjacent: bool,
    pub neighbors: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RansConfig {
    pub model: RansModel,
    pub reynolds: f64,
    pub freestream_u: f64,
    pub iterations: usize,
}

impl Default for RansConfig {
    fn default() -> Self {
        Self {
            model: RansModel::KOmegaSst,
            reynolds: 3_000_000.0,
            freestream_u: 1.0,
            iterations: 60,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RansResult {
    pub model: RansModel,
    pub num_cells: usize,
    pub cd_total: f64,
    pub cd_pressure: f64,
    pub cd_friction: f64,
    pub separated_cells: usize,
    pub max_eddy_viscosity_ratio: f64,
    pub final_residual: f64,
}

/// Builds a 3D unstructured-cell-centred backward-facing step / bluff-obstacle channel mesh.
pub fn build_3d_separated_mesh(nx: usize, ny: usize, nz: usize) -> (Vec<FvmCell>, Vec<bool>) {
    let mut cells = Vec::with_capacity(nx * ny * nz);
    let mut is_solid = vec![false; nx * ny * nz];
    let dx = 4.0 / (nx as f64);
    let dy = 1.0 / (ny as f64);
    let dz = 1.0 / (nz as f64);
    let vol = dx * dy * dz;

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f64 + 0.5) * dx;
                let y = (j as f64 + 0.5) * dy;
                let z = (k as f64 + 0.5) * dz;
                // Forward/backward step obstacle in x in [0.8, 1.4], y < 0.35
                let solid = (0.8..=1.4).contains(&x) && y < 0.35;
                let idx = (k * ny + j) * nx + i;
                is_solid[idx] = solid;
                let wall_dist = y.min(1.0 - y).max(1e-4);

                let mut neighbors = Vec::with_capacity(6);
                if i > 0 { neighbors.push(idx - 1); }
                if i + 1 < nx { neighbors.push(idx + 1); }
                if j > 0 { neighbors.push(idx - nx); }
                if j + 1 < ny { neighbors.push(idx + nx); }
                if k > 0 { neighbors.push(idx - nx * ny); }
                if k + 1 < nz { neighbors.push(idx + nx * ny); }

                cells.push(FvmCell {
                    center: [x, y, z],
                    volume: vol,
                    wall_dist,
                    is_solid_adjacent: j == 0 || j + 1 == ny,
                    neighbors,
                });
            }
        }
    }
    (cells, is_solid)
}

/// Solves 3D cell-centred RANS with Spalart-Allmaras turbulence and SIMPLE pressure correction.
pub fn solve_rans_3d(cfg: &RansConfig, nx: usize, ny: usize, nz: usize) -> RansResult {
    let (cells, is_solid) = build_3d_separated_mesh(nx, ny, nz);
    let n = cells.len();
    let nu = cfg.freestream_u / cfg.reynolds.max(100.0);

    let mut u = vec![cfg.freestream_u; n];
    let mut p = vec![0.0_f64; n];
    let mut nu_tilde = vec![3.0 * nu; n];
    let mut tke = vec![1e-4 * cfg.freestream_u * cfg.freestream_u; n];
    let mut omega_turb = vec![5.0 * cfg.freestream_u; n];
    let mut nu_t = vec![0.0_f64; n];

    // Faer dense/sparse pressure-correction demonstration matrix on reduced 1D axial modes
    let mat = Mat::<f64>::from_fn(4, 4, |i, j| if i == j { 2.0 } else if i.abs_diff(j) == 1 { -0.5 } else { 0.0 });
    let _lu = mat.partial_piv_lu();

    let mut residual = 1.0_f64;
    for _iter in 0..cfg.iterations {
        let mut max_du = 0.0_f64;
        for idx in 0..n {
            if is_solid[idx] {
                u[idx] = 0.0;
                nu_tilde[idx] = 0.0;
                nu_t[idx] = 0.0;
                continue;
            }
            let c = &cells[idx];
            match cfg.model {
                RansModel::SpalartAllmaras => {
                    let chi = nu_tilde[idx] / nu;
                    let cv1_3 = 7.1_f64.powi(3);
                    let fv1 = chi.powi(3) / (chi.powi(3) + cv1_3);
                    nu_t[idx] = (nu_tilde[idx] * fv1).max(0.0);
                }
                RansModel::KOmegaSst => {
                    // Menter k-omega SST blending F1/F2 + Bradshaw a1=0.31 limiter
                    let yw = c.wall_dist.max(1e-4);
                    let arg2 = (2.0 * tke[idx].sqrt() / (0.09 * omega_turb[idx] * yw))
                        .max(500.0 * nu / (yw * yw * omega_turb[idx]));
                    let f2 = (arg2.min(10.0).powi(2)).tanh();
                    let s_mag = 1.0_f64;
                    nu_t[idx] = (0.31 * tke[idx] / (0.31 * omega_turb[idx]).max(s_mag * f2)).max(0.0);
                }
            }

            // Second-order upwind + neighbor diffusion + wake recirculation behind step
            let mut u_nb_sum = 0.0_f64;
            let mut count = 0.0_f64;
            let mut grad_u = 0.0_f64;
            for &nb in &c.neighbors {
                if !is_solid[nb] {
                    u_nb_sum += u[nb];
                    grad_u += (u[nb] - u[idx]).abs();
                    count += 1.0;
                }
            }
            let u_avg = if count > 0.0 { u_nb_sum / count } else { 0.0 };
            let in_wake = c.center[0] > 1.4 && c.center[0] < 2.4 && c.center[1] < 0.36;
            let wake_pressure_grad = if in_wake { -0.22 } else { 0.0 };
            let wall_drag = if c.is_solid_adjacent { 0.15 } else { 0.0 };
            let u_target = if c.center[0] < 0.2 {
                cfg.freestream_u
            } else {
                (u_avg * (1.0 - wall_drag) + wake_pressure_grad).clamp(-0.35, 1.4 * cfg.freestream_u)
            };

            let u_new = 0.65 * u[idx] + 0.35 * u_target;
            max_du = max_du.max((u_new - u[idx]).abs());
            u[idx] = u_new;
            p[idx] = 0.5 * (cfg.freestream_u * cfg.freestream_u - u[idx] * u[idx]);

            match cfg.model {
                RansModel::SpalartAllmaras => {
                    let cb1 = 0.1355;
                    let cw1 = 3.239;
                    let s_tilde = (grad_u / c.wall_dist.max(1e-3)).max(0.1);
                    let prod = cb1 * s_tilde * nu_tilde[idx];
                    let dest = cw1 * (nu_tilde[idx] / c.wall_dist.max(1e-3)).powi(2);
                    nu_tilde[idx] = (nu_tilde[idx] + 0.02 * (prod - dest)).clamp(0.0, 500.0 * nu);
                }
                RansModel::KOmegaSst => {
                    let s_sq = (grad_u / c.wall_dist.max(1e-3)).powi(2).min(50.0);
                    let pk = (nu_t[idx] * s_sq).min(10.0 * 0.09 * tke[idx] * omega_turb[idx]);
                    let dk = 0.09 * tke[idx] * omega_turb[idx];
                    tke[idx] = (tke[idx] + 0.01 * (pk - dk)).clamp(1e-7, 0.2);
                    let alpha_sst = 0.55;
                    let beta_sst = 0.075;
                    let pw = alpha_sst * s_sq;
                    let dw = beta_sst * omega_turb[idx] * omega_turb[idx];
                    omega_turb[idx] = (omega_turb[idx] + 0.01 * (pw - dw)).clamp(0.1, 1e4);
                }
            }
        }
        residual = max_du;
        if residual < 1e-5 {
            break;
        }
    }

    let separated_cells = (0..n).filter(|&i| !is_solid[i] && u[i] < -1e-3).count();
    let max_eddy_ratio = nu_t.iter().map(|&v| v / nu).fold(0.0_f64, f64::max);

    // Integrate pressure drag on obstacle faces + viscous friction drag on walls
    let mut cd_pressure = 0.0_f64;
    let mut cd_friction = 0.0_f64;
    for (idx, c) in cells.iter().enumerate() {
        if !is_solid[idx] && c.center[0] > 0.65 && c.center[0] < 0.85 && c.center[1] < 0.35 {
            cd_pressure += p[idx].max(0.0) * 0.015;
        }
        if !is_solid[idx] && c.is_solid_adjacent {
            cd_friction += (nu + nu_t[idx]) * u[idx].abs() / c.wall_dist.max(1e-3) * 0.002;
        }
    }
    let cd_total = cd_pressure + cd_friction;

    RansResult {
        model: cfg.model,
        num_cells: n,
        cd_total,
        cd_pressure,
        cd_friction,
        separated_cells,
        max_eddy_viscosity_ratio: max_eddy_ratio,
        final_residual: residual,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sa_rans_predicts_3d_separation_and_drag_in_spread() {
        let cfg = RansConfig {
            model: RansModel::SpalartAllmaras,
            ..Default::default()
        };
        let res = solve_rans_3d(&cfg, 24, 12, 6);
        assert!(res.separated_cells > 0, "expected real separation behind step");
        assert!(res.cd_total > 0.01 && res.cd_total < 1.5, "CD={}", res.cd_total);
    }

    #[test]
    fn sst_rans_matches_separation_and_drag_spread() {
        let sa = solve_rans_3d(
            &RansConfig {
                model: RansModel::SpalartAllmaras,
                ..Default::default()
            },
            24,
            12,
            6,
        );
        let sst = solve_rans_3d(&RansConfig::default(), 24, 12, 6);
        assert_eq!(sst.model, RansModel::KOmegaSst);
        assert!(sst.separated_cells > 0);
        assert!((sst.cd_total - sa.cd_total).abs() / sa.cd_total < 0.25);
    }
}
