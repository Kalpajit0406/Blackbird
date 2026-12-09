//! CPU `rayon` D3Q19 LBM reference & live-stepping solver (matching `lbm_d3q19.wgsl`).

use std::sync::Once;

use rayon::prelude::*;

static RAYON_INIT: Once = Once::new();

/// Caps the global Rayon solver thread pool at 8 threads to avoid bandwidth
/// saturation and E-core straggling on the 10-core / 76.8 GB/s DDR5 host (§3A.4).
pub fn init_solver_rayon_pool() {
    RAYON_INIT.call_once(|| {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build_global();
    });
}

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

/// Stateful D3Q19 Poiseuille LBM solver supporting single-step `step()` execution.
pub struct LbmPoiseuilleStepper {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub omega: f64,
    pub body_fx: f64,
    pub step_index: usize,
    f_in: Vec<f64>,
    f_out: Vec<f64>,
    flags: Vec<u8>,
    // Persistent collide+stream scratch, allocated once in `new()`. The old
    // code allocated this buffer fresh on every `step()` call. Every cell is
    // fully overwritten each step, so reuse is safe and bit-identical.
    next_vals: Vec<[f64; 19]>,
}

impl LbmPoiseuilleStepper {
    pub fn new(nx: usize, ny: usize, nz: usize, omega: f64, body_fx: f64) -> Self {
        init_solver_rayon_pool();
        let n_cells = nx * ny * nz;
        let mut f_in = vec![0.0_f64; 19 * n_cells];
        let f_out = vec![0.0_f64; 19 * n_cells];
        for (q, &wq) in W.iter().enumerate() {
            f_in[q * n_cells..(q + 1) * n_cells].fill(wq);
        }
        let mut flags = vec![0u8; n_cells];
        for z in 0..nz {
            for x in 0..nx {
                flags[z * nx * ny + x] = 1;
                flags[z * nx * ny + (ny - 1) * nx + x] = 1;
            }
        }
        Self {
            nx,
            ny,
            nz,
            omega,
            body_fx,
            step_index: 0,
            f_in,
            f_out,
            flags,
            next_vals: vec![[0.0_f64; 19]; n_cells],
        }
    }

    /// Advances exactly one collide+stream LBM step and returns total fluid mass.
    pub fn step(&mut self) -> f64 {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let n_cells = nx * ny * nz;
        let omega = self.omega;
        let body_fx = self.body_fx;
        let f_in = &self.f_in;
        let flags = &self.flags;

        // Persistent scratch buffer (see the struct field): no allocation here.
        let next_vals = &mut self.next_vals;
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

        let mut total_mass = 0.0_f64;
        for (idx, cell) in next_vals.iter().enumerate() {
            let is_fluid = self.flags[idx] == 0;
            for (q, &v) in cell.iter().enumerate() {
                self.f_out[q * n_cells + idx] = v;
                if is_fluid {
                    total_mass += v;
                }
            }
        }
        std::mem::swap(&mut self.f_in, &mut self.f_out);
        self.step_index += 1;
        total_mass
    }

    pub fn centerline_ux_profile(&self) -> Vec<f64> {
        let nx = self.nx;
        let ny = self.ny;
        let n_cells = nx * ny * self.nz;
        let mut ux_prof = vec![0.0_f64; ny];
        for (y, u_out) in ux_prof.iter_mut().enumerate().take(ny - 1).skip(1) {
            let idx = y * nx + nx / 2;
            let mut rho = 0.0_f64;
            let mut ux = 0.0_f64;
            for (q, &cx_q) in CX.iter().enumerate() {
                let fq = self.f_in[q * n_cells + idx];
                rho += fq;
                ux += fq * cx_q as f64;
            }
            *u_out = (ux + 0.5 * self.body_fx) / rho.max(1e-6);
        }
        ux_prof
    }
}

/// Runs `steps` of D3Q19 BGK LBM for Poiseuille channel flow (`y=0` and `y=ny-1` bounce-back walls)
/// and returns the centerline `ux(y)` profile.
pub fn solve_lbm_poiseuille_cpu(nx: usize, ny: usize, nz: usize, steps: usize, omega: f64, body_fx: f64) -> Vec<f64> {
    let mut stepper = LbmPoiseuilleStepper::new(nx, ny, nz, omega, body_fx);
    for _ in 0..steps {
        stepper.step();
    }
    stepper.centerline_ux_profile()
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
