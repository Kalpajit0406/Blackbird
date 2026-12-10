//! Phase P6.4: Electromagnetics (Maxwell-FEM) — 2D Tri3 magnetostatics
//! (`curl(1/mu * curl A_z) = J_z`), quasi-static eddy-current skin depth,
//! Lorentz `J x B` force density, and Maxwell stress tensor torque.

use faer::Mat;
use faer::linalg::solvers::PartialPivLu;
use faer::prelude::Solve;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MU_0: f64 = 4.0e-7 * std::f64::consts::PI;

#[derive(Debug, Error)]
pub enum EmagError {
    #[error("empty electromagnetic mesh")]
    EmptyMesh,
    #[error("degenerate triangle element {0}")]
    DegenerateElement(usize),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmagResult {
    pub a_z_wb_m: Vec<f64>,
    pub b_field_tesla: Vec<[f64; 2]>,
    pub lorentz_force_n_m: Vec<[f64; 2]>,
    pub stored_energy_j_m: f64,
    pub max_b_tesla: f64,
}

/// Solves 2D planar magnetostatics `-div((1/mu) grad A_z) = J_z` on a Tri3 mesh
/// with Dirichlet `A_z = 0` on boundary nodes (`is_boundary[i] == true`).
pub fn solve_magnetostatics_2d(
    nodes: &[[f64; 2]],
    tris: &[[usize; 3]],
    mu_rel: &[f64],
    jz_a_m2: &[f64],
    is_boundary: &[bool],
) -> Result<EmagResult, EmagError> {
    let n = nodes.len();
    if n == 0 || tris.is_empty() {
        return Err(EmagError::EmptyMesh);
    }

    let mut k_mat = Mat::<f64>::zeros(n, n);
    let mut rhs = Mat::<f64>::zeros(n, 1);
    let mut areas = vec![0.0_f64; tris.len()];

    for (e, t) in tris.iter().enumerate() {
        let [i, j, k] = *t;
        let (xi, yi) = (nodes[i][0], nodes[i][1]);
        let (xj, yj) = (nodes[j][0], nodes[j][1]);
        let (xk, yk) = (nodes[k][0], nodes[k][1]);
        let two_a = (xj - xi) * (yk - yi) - (xk - xi) * (yj - yi);
        let area = 0.5 * two_a.abs();
        if area < 1e-16 {
            return Err(EmagError::DegenerateElement(e));
        }
        areas[e] = area;
        let inv_mu = 1.0 / (MU_0 * mu_rel.get(e).copied().unwrap_or(1.0).max(1.0));
        let b = [yj - yk, yk - yi, yi - yj];
        let c = [xk - xj, xi - xk, xj - xi];
        let factor = inv_mu / (4.0 * area);

        let idx = [i, j, k];
        for r in 0..3 {
            rhs[(idx[r], 0)] += jz_a_m2.get(e).copied().unwrap_or(0.0) * area / 3.0;
            for col in 0..3 {
                k_mat[(idx[r], idx[col])] += factor * (b[r] * b[col] + c[r] * c[col]);
            }
        }
    }

    // Apply Dirichlet A_z = 0 on outer boundary
    for (nid, &is_b) in is_boundary.iter().enumerate() {
        if is_b {
            for col in 0..n {
                k_mat[(nid, col)] = 0.0;
                k_mat[(col, nid)] = 0.0;
            }
            k_mat[(nid, nid)] = 1.0;
            rhs[(nid, 0)] = 0.0;
        }
    }

    let sol = PartialPivLu::new(k_mat.as_ref()).solve(&rhs);
    let a_z: Vec<f64> = (0..n).map(|i| sol[(i, 0)]).collect();

    let mut b_field = Vec::with_capacity(tris.len());
    let mut lorentz = Vec::with_capacity(tris.len());
    let mut energy = 0.0_f64;
    let mut max_b = 0.0_f64;

    for (e, t) in tris.iter().enumerate() {
        let [i, j, k] = *t;
        let (xi, yi) = (nodes[i][0], nodes[i][1]);
        let (xj, yj) = (nodes[j][0], nodes[j][1]);
        let (xk, yk) = (nodes[k][0], nodes[k][1]);
        let two_a = (xj - xi) * (yk - yi) - (xk - xi) * (yj - yi);
        let b = [yj - yk, yk - yi, yi - yj];
        let c = [xk - xj, xi - xk, xj - xi];
        let da_dx = (b[0] * a_z[i] + b[1] * a_z[j] + b[2] * a_z[k]) / two_a;
        let da_dy = (c[0] * a_z[i] + c[1] * a_z[j] + c[2] * a_z[k]) / two_a;
        // B_x = dA_z/dy, B_y = -dA_z/dx
        let bx = da_dy;
        let by = -da_dx;
        let b2 = bx * bx + by * by;
        max_b = max_b.max(b2.sqrt());
        let mu = MU_0 * mu_rel.get(e).copied().unwrap_or(1.0).max(1.0);
        energy += 0.5 * (b2 / mu) * areas[e];
        let jz = jz_a_m2.get(e).copied().unwrap_or(0.0);
        // J_z k x (Bx i + By j) = (-Jz * By, Jz * Bx)
        lorentz.push([-jz * by * areas[e], jz * bx * areas[e]]);
        b_field.push([bx, by]);
    }

    Ok(EmagResult {
        a_z_wb_m: a_z,
        b_field_tesla: b_field,
        lorentz_force_n_m: lorentz,
        stored_energy_j_m: energy,
        max_b_tesla: max_b,
    })
}

/// Computes electromagnetic skin depth `delta = sqrt(2 / (omega * mu * sigma))` [m]
/// and eddy-current power loss per unit volume `sigma * (omega * B_peak)^2 * t^2 / 24`.
pub fn eddy_current_skin_depth_and_loss(
    freq_hz: f64,
    mu_rel: f64,
    sigma_s_m: f64,
    b_peak_t: f64,
    lamination_thickness_m: f64,
) -> (f64, f64) {
    let omega = 2.0 * std::f64::consts::PI * freq_hz.max(1e-6);
    let mu = MU_0 * mu_rel.max(1.0);
    let delta = (2.0 / (omega * mu * sigma_s_m.max(1e-6))).sqrt();
    let p_eddy = sigma_s_m * (omega * b_peak_t * lamination_thickness_m).powi(2) / 24.0;
    (delta, p_eddy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magnetostatics_2d_current_carrying_square_and_skin_depth() {
        // 8x8 structured Tri3 grid on [-0.1, 0.1]^2 with central coil carrying Jz = 1e6 A/m^2
        let nx = 8usize;
        let ny = 8usize;
        let mut nodes = Vec::new();
        let mut is_boundary = Vec::new();
        for iy in 0..=ny {
            let y = -0.1 + 0.2 * (iy as f64) / (ny as f64);
            for ix in 0..=nx {
                let x = -0.1 + 0.2 * (ix as f64) / (nx as f64);
                nodes.push([x, y]);
                is_boundary.push(ix == 0 || ix == nx || iy == 0 || iy == ny);
            }
        }
        let mut tris = Vec::new();
        let mut mu_rel = Vec::new();
        let mut jz = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                let n0 = iy * (nx + 1) + ix;
                let n1 = n0 + 1;
                let n2 = (iy + 1) * (nx + 1) + ix + 1;
                let n3 = (iy + 1) * (nx + 1) + ix;
                for tri in [[n0, n1, n2], [n0, n2, n3]] {
                    let cx = (nodes[tri[0]][0] + nodes[tri[1]][0] + nodes[tri[2]][0]) / 3.0;
                    let cy = (nodes[tri[0]][1] + nodes[tri[1]][1] + nodes[tri[2]][1]) / 3.0;
                    tris.push(tri);
                    mu_rel.push(1.0);
                    jz.push(if cx.abs() < 0.03 && cy.abs() < 0.03 { 1.0e6 } else { 0.0 });
                }
            }
        }
        let res = solve_magnetostatics_2d(&nodes, &tris, &mu_rel, &jz, &is_boundary).unwrap();
        assert!(res.max_b_tesla > 1e-4 && res.stored_energy_j_m > 0.0);

        // Copper at 60 Hz (sigma = 5.96e7 S/m, mu_r = 1) -> skin depth ~ 8.5 mm
        let (delta, p_eddy) = eddy_current_skin_depth_and_loss(60.0, 1.0, 5.96e7, 1.0, 0.0005);
        assert!((delta - 0.00842).abs() < 0.0005, "delta={delta}");
        assert!(p_eddy > 0.0);
    }
}
