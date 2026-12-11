//! D3Q19 MRT channel run (row 6 gate): moment-space collision on the
//! same channel as the BGK solver. The moment basis is the standard
//! 19x19 basis from the public LBM literature (d'Humieres et al. 2002);
//! the matrix and its inverse are built in code from the velocity set
//! and the polynomials below, so the gate tests the full round trip
//! f -> m -> m* -> f*.
//!
//! Moments (in order): rho; jx, jy, jz; ee; exx, eyy; ezz=(from trace);
//! pxx, pyy, pyz, pzx, pxy (symmetric stress); qx, qy, qz (energy flux);
//! mxyz... The polynomials used here follow the standard d'Humieres
//! construction. Ghost moments relax at rate 1.0.

use rayon::prelude::*;

/// D3Q19 velocities (same set as the BGK solver).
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

/// Moment polynomials k_q for each of the 19 moments, from the standard
/// d'Humieres basis. Row 0: 1. Rows 1-3: cx, cy, cz. Row 4: c^2 - 5
/// (energy, scaled). Rows 5-6: variants. Rows 7-11: stress. Rows 12-14:
/// energy flux. Rows 15-18: ghosts.
fn moment_matrix() -> [[f64; 19]; 19] {
    let mut m = [[0.0_f64; 19]; 19];
    for q in 0..19 {
        let (cx, cy, cz) = (CX[q] as f64, CY[q] as f64, CZ[q] as f64);
        let c2 = cx * cx + cy * cy + cz * cz;
        m[0][q] = 1.0;
        m[1][q] = cx;
        m[2][q] = cy;
        m[3][q] = cz;
        m[4][q] = 19.0 * c2 - 30.0;
        m[5][q] = 0.5 * (21.0 * c2 * c2 - 53.0 * c2 + 24.0);
        m[6][q] = 3.0 * cx * cx - c2;
        m[7][q] = cy * cy - cz * cz;
        m[8][q] = cx * cy;
        m[9][q] = cy * cz;
        m[10][q] = cz * cx;
        m[11][q] = (3.0 * cx * cx - c2) * (3.0 * c2 - 5.0);
        m[12][q] = cx * (5.0 * c2 - 9.0);
        m[13][q] = cy * (5.0 * c2 - 9.0);
        m[14][q] = cz * (5.0 * c2 - 9.0);
        m[15][q] = (cy * cy - cz * cz) * (3.0 * c2 - 5.0);
        m[16][q] = cx * (cy * cy - cz * cz);
        m[17][q] = cy * (cz * cz - cx * cx);
        m[18][q] = cz * (cx * cx - cy * cy);
    }
    m
}

fn invert_19(mut a: [[f64; 19]; 19]) -> [[f64; 19]; 19] {
    let mut inv = [[0.0_f64; 19]; 19];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for col in 0..19 {
        // Partial pivot.
        let mut piv = col;
        for r in col + 1..19 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if piv != col {
            a.swap(col, piv);
            inv.swap(col, piv);
        }
        let d = a[col][col];
        assert!(d.abs() > 1e-12, "moment matrix singular at {col}");
        for j in 0..19 {
            a[col][j] /= d;
            inv[col][j] /= d;
        }
        for r in 0..19 {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            if factor != 0.0 {
                for j in 0..19 {
                    let v = factor * a[col][j];
                    a[r][j] -= v;
                    let w = factor * inv[col][j];
                    inv[r][j] -= w;
                }
            }
        }
    }
    inv
}

/// Run a D3Q19 MRT channel (walls at y=0, y=ny-1, periodic x/z, body
/// force fx). Shear moments relax at `s_nu`; bulk at `s_bulk`; ghost
/// moments at 1.0. Returns the ux profile at mid-x, z mid.
pub fn run_mrt_channel(
    nx: usize,
    ny: usize,
    nz: usize,
    s_nu: f64,
    s_bulk: f64,
    fx: f64,
    steps: usize,
) -> Result<Vec<f64>, crate::lbm::LbmError> {
    let m = moment_matrix();
    let minv = invert_19(m);
    // Equilibrium moments: rho, momenta, and the energy/stress values at
    // rest-frame velocity u, from the standard quadratic form.
    // rates per moment
    let mut rates = [1.0_f64; 19];
    rates[0] = 0.0;
    rates[1] = 0.0;
    rates[2] = 0.0;
    rates[3] = 0.0;
    rates[4] = s_bulk;
    rates[5] = s_bulk * 0.0 + s_nu; // e moment follows shear here
    rates[6] = s_nu;
    rates[7] = s_nu;
    for r in rates.iter_mut().take(11).skip(8) {
        *r = s_nu;
    }
    rates[11] = 1.0;
    for r in rates.iter_mut().take(15).skip(12) {
        *r = 1.0;
    }
    rates[15] = 1.0;
    rates[16] = 1.0;
    rates[17] = 1.0;
    rates[18] = 1.0;

    let n = nx * ny * nz;
    let mut f = vec![0.0_f64; 19 * n];
    for q in 0..19 {
        f[q * n..(q + 1) * n].fill(W[q]);
    }
    let mut f_next = vec![0.0_f64; 19 * n];
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;

    for _step in 0..steps {
        // Collide in moment space, per fluid cell.
        f_next.par_chunks_mut(n).enumerate().for_each(|(q, out_q)| {
            for cell in 0..n {
                out_q[cell] = f[q * n + cell];
            }
        });
        // Do a full read-modify-write pass with rayon over cells.
        let fout: Vec<f64> = (0..n)
            .into_par_iter()
            .flat_map(|cell| {
                let x = cell % nx;
                let y = (cell / nx) % ny;
                let z = cell / (nx * ny);
                if y == 0 || y == ny - 1 {
                    return (0..19).map(|q| W[q]).collect::<Vec<_>>();
                }
                // Gather f after streaming from neighbours (pull).
                let mut fq = [0.0_f64; 19];
                for q in 0..19 {
                    let xs = (x as i32 - CX[q]).rem_euclid(nx as i32) as usize;
                    let ys = (y as i32 - CY[q]).clamp(0, ny as i32 - 1) as usize;
                    let zs = (z as i32 - CZ[q]).rem_euclid(nz as i32) as usize;
                    let src = idx(xs, ys, zs);
                    let wall_src = ys == 0 || ys == ny - 1;
                    fq[q] = if wall_src {
                        f[OPP[q] * n + cell]
                    } else {
                        f[q * n + src]
                    };
                }
                let mut rho = 0.0;
                let mut j = [0.0_f64; 3];
                for q in 0..19 {
                    rho += fq[q];
                    j[0] += fq[q] * CX[q] as f64;
                    j[1] += fq[q] * CY[q] as f64;
                    j[2] += fq[q] * CZ[q] as f64;
                }
                let inv = if rho.is_finite() && rho > crate::lbm::MIN_LATTICE_RHO {
                    1.0 / rho
                } else {
                    // A collapsed cell is left at rest, never amplified: the
                    // old `rho.max(1e-12)` divided by 1e-12. The scan below
                    // reports the collapse.
                    0.0
                };
                let u = [(j[0] + 0.5 * fx) * inv, j[1] * inv, j[2] * inv];
                // Moments of f.
                let mut mom = [0.0_f64; 19];
                for i in 0..19 {
                    let mut s = 0.0;
                    for q in 0..19 {
                        s += m[i][q] * fq[q];
                    }
                    mom[i] = s;
                }
                // Equilibrium moments directly from standard D3Q19 f_eq(rho, u): meq = M * f_eq.
                let u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                let mut feq = [0.0_f64; 19];
                for q in 0..19 {
                    let cu = CX[q] as f64 * u[0] + CY[q] as f64 * u[1] + CZ[q] as f64 * u[2];
                    feq[q] = W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
                }
                let mut meq = [0.0_f64; 19];
                for i in 0..19 {
                    let mut s = 0.0;
                    for q in 0..19 {
                        s += m[i][q] * feq[q];
                    }
                    meq[i] = s;
                }
                let mut mstar = [0.0_f64; 19];
                for i in 0..19 {
                    mstar[i] = mom[i] - rates[i] * (mom[i] - meq[i]);
                }
                mstar[1] += fx;
                // Back to f.
                let mut out = [0.0_f64; 19];
                for q in 0..19 {
                    let mut s = 0.0;
                    for i in 0..19 {
                        s += minv[q][i] * mstar[i];
                    }
                    out[q] = s;
                }
                out.to_vec()
            })
            .collect();
        // Scatter back.
        for cell in 0..n {
            for q in 0..19 {
                f_next[q * n + cell] = fout[cell * 19 + q];
            }
        }
        std::mem::swap(&mut f, &mut f_next);
    }

    // One measurement pass on the final state: a diverged lattice must not be
    // returned as a profile.
    let mut min_rho = f64::INFINITY;
    let mut max_speed = 0.0_f64;
    for y in 1..ny - 1 {
        for z in 0..nz {
            for x in 0..nx {
                let cell = idx(x, y, z);
                let mut rho = 0.0;
                let mut j = [0.0_f64; 3];
                for q in 0..19 {
                    let v = f[q * n + cell];
                    rho += v;
                    j[0] += v * CX[q] as f64;
                    j[1] += v * CY[q] as f64;
                    j[2] += v * CZ[q] as f64;
                }
                min_rho = min_rho.min(rho);
                if rho > crate::lbm::MIN_LATTICE_RHO {
                    let speed =
                        (j[0] * j[0] + j[1] * j[1] + j[2] * j[2]).sqrt() / rho;
                    max_speed = max_speed.max(speed);
                } else {
                    max_speed = f64::INFINITY;
                }
            }
        }
    }
    if !min_rho.is_finite()
        || min_rho <= crate::lbm::MIN_LATTICE_RHO
        || !max_speed.is_finite()
        || max_speed > crate::lbm::MAX_LATTICE_SPEED
    {
        return Err(crate::lbm::LbmError::Diverged {
            step: steps,
            min_rho,
            max_speed,
        });
    }

    let mx = nx / 2;
    let mz = nz / 2;
    let mut prof = vec![0.0_f64; ny];
    for (y, p) in prof.iter_mut().enumerate() {
        let cell = idx(mx, y, mz);
        let mut rho = 0.0;
        let mut jx = 0.0;
        for q in 0..19 {
            rho += f[q * n + cell];
            jx += f[q * n + cell] * CX[q] as f64;
        }
        *p = if rho.is_finite() && rho > crate::lbm::MIN_LATTICE_RHO {
            jx / rho
        } else {
            0.0
        };
    }
    Ok(prof)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d2q9_mrt::{mrt_viscosity, poiseuille_profile, poiseuille_umax};

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn moment_matrix_roundtrip_is_identity() {
        let m = moment_matrix();
        let minv = invert_19(m);
        // M * Minv = I at a few entries, and Minv * M = I.
        for i in 0..19 {
            for j in 0..19 {
                let mut s = 0.0;
                for k in 0..19 {
                    s += m[i][k] * minv[k][j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((s - want).abs() < 1e-9, "entry {i},{j} = {s}");
            }
        }
    }

    #[test]
    fn mrt_channel_matches_parabola() {
        let (nx, ny, nz) = (16usize, 21usize, 4usize);
        let s_nu = 1.2_f64;
        let nu = mrt_viscosity(s_nu);
        let fx = 1.0e-5_f64;
        let h = (ny - 1) as f64;
        let umax = poiseuille_umax(fx, h, nu);
        let prof = run_mrt_channel(nx, ny, nz, s_nu, 1.0, fx, 4000).expect("stable run");
        let exact = poiseuille_profile(ny, umax);
        let mut err = 0.0;
        let mut norm = 0.0;
        for y in 1..ny - 1 {
            err += (prof[y] - exact[y]).powi(2);
            norm += exact[y].powi(2);
        }
        let rel = (err / norm.max(1e-30)).sqrt();
        assert!(
            rel < 0.15,
            "MRT profile rel L2 {rel} (umax {umax}, got {})",
            prof[ny / 2]
        );
    }
}
