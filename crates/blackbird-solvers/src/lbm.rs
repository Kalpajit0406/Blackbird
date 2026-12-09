//! CPU `rayon` D3Q19 LBM reference solver (Step 7) matching `lbm_d3q19.wgsl`.

use rayon::prelude::*;

const CX: [i32; 19] = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
const CY: [i32; 19] = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];
const CZ: [i32; 19] = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];
const OPP: [usize; 19] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17];
const W: [f64; 19] = [
    1.0 / 3.0,
    1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
];

/// Runs `steps` of D3Q19 BGK LBM for Poiseuille channel flow (`y=0` and `y=ny-1` bounce-back walls)
/// and returns the centerline `ux(y)` profile.
pub fn solve_lbm_poiseuille_cpu(nx: usize, ny: usize, nz: usize, steps: usize, omega: f64, body_fx: f64) -> Vec<f64> {
    let n_cells = nx * ny * nz;
    let mut f_in = vec![0.0_f64; 19 * n_cells];
    let mut f_out = vec![0.0_f64; 19 * n_cells];
    for q in 0..19 {
        f_in[q * n_cells..(q + 1) * n_cells].fill(W[q]);
    }
    let mut flags = vec![0u8; n_cells];
    for z in 0..nz {
        for x in 0..nx {
            flags[z * nx * ny + x] = 1;
            flags[z * nx * ny + (ny - 1) * nx + x] = 1;
        }
    }

    for _ in 0..steps {
        let mut next_vals = vec![[0.0_f64; 19]; n_cells];
        next_vals.par_iter_mut().enumerate().for_each(|(idx, out_q)| {
            if flags[idx] != 0 {
                *out_q = W;
                return;
            }
            let x = (idx % nx) as i32;
            let y = ((idx / nx) % ny) as i32;
            let z = (idx / (nx * ny)) as i32;

            let mut f_loc = [0.0_f64; 19];
            let mut rho = 0.0_f64;
            let mut ux = 0.0_f64;
            let mut uy = 0.0_f64;
            let mut uz = 0.0_f64;
            for q in 0..19 {
                let nxi = (x - CX[q]).rem_euclid(nx as i32) as usize;
                let nyi = (y - CY[q]).clamp(0, ny as i32 - 1) as usize;
                let nzi = (z - CZ[q]).rem_euclid(nz as i32) as usize;
                let nb = nzi * nx * ny + nyi * nx + nxi;
                let fq = if flags[nb] != 0 {
                    f_in[OPP[q] * n_cells + idx]
                } else {
                    f_in[q * n_cells + nb]
                };
                f_loc[q] = fq;
                rho += fq;
                ux += fq * CX[q] as f64;
                uy += fq * CY[q] as f64;
                uz += fq * CZ[q] as f64;
            }
            let inv_rho = 1.0 / rho.max(1e-6);
            ux = ux * inv_rho + 0.5 * body_fx * inv_rho;
            uy *= inv_rho;
            uz *= inv_rho;
            let uu = 1.5 * (ux * ux + uy * uy + uz * uz);
            for q in 0..19 {
                let cu = CX[q] as f64 * ux + CY[q] as f64 * uy + CZ[q] as f64 * uz;
                let feq = W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
                let ft = (1.0 - 0.5 * omega) * 3.0 * W[q] * (CX[q] as f64) * body_fx;
                out_q[q] = f_loc[q] - omega * (f_loc[q] - feq) + ft;
            }
        });

        for (idx, cell) in next_vals.iter().enumerate() {
            for (q, &v) in cell.iter().enumerate() {
                f_out[q * n_cells + idx] = v;
            }
        }
        std::mem::swap(&mut f_in, &mut f_out);
    }

    let mut ux_prof = vec![0.0_f64; ny];
    for (y, u_out) in ux_prof.iter_mut().enumerate().take(ny - 1).skip(1) {
        let idx = (ny * nx / 2).min(0) + y * nx + nx / 2;
        let mut rho = 0.0_f64;
        let mut ux = 0.0_f64;
        for q in 0..19 {
            let fq = f_in[q * n_cells + idx];
            rho += fq;
            ux += fq * CX[q] as f64;
        }
        *u_out = (ux + 0.5 * body_fx) / rho.max(1e-6);
    }
    ux_prof
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lbm_d3q19_poiseuille_matches_parabolic_profile() {
        let ny = 21usize;
        let ux = solve_lbm_poiseuille_cpu(8, ny, 4, 1_500, 1.0, 1e-5);
        let u_max = ux[ny / 2];
        assert!(u_max > 0.0);
        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for (j, &u) in ux.iter().enumerate().take(ny - 1).skip(1) {
            let y_norm = (j as f64 - 0.5) / ((ny - 2) as f64);
            let u_exact = 4.0 * u_max * y_norm * (1.0 - y_norm);
            err_sq += (u - u_exact).powi(2);
            ref_sq += u_exact.powi(2);
        }
        let rel_l2 = (err_sq / ref_sq).sqrt();
        assert!(rel_l2 < 0.03, "LBM Poiseuille rel_L2 = {rel_l2:.4}");
    }
}
