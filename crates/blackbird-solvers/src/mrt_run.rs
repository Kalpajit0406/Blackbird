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
    // One authority for the relaxation table. The runner used to carry its own
    // inline copy, which disagreed with `mrt_rates` on the third-order ghosts
    // (1.0 here, `s_nu` there), so the gate that checks the recovered viscosity
    // was checking a table this loop never used.
    let rates = crate::d2q9_mrt::mrt_rates(s_nu, s_bulk);

    let n = nx * ny * nz;
    let mut f = vec![0.0_f64; 19 * n];
    for q in 0..19 {
        f[q * n..(q + 1) * n].fill(W[q]);
    }
    let mut f_next = vec![0.0_f64; 19 * n];
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;

    for _step in 0..steps {
        // Collide in moment space, per fluid cell.
        //
        // There is no pre-copy of `f` into `f_next` here: the gather below reads
        // `f` and the scatter at the end of the step writes every `f_next` entry,
        // so a pre-copy was 19n writes per step that were all overwritten one
        // statement later. Removing it is bit-identical and a full array copy
        // cheaper.
        // Do a full read-modify-write pass with rayon over cells.
        //
        // `flat_map` over `[f64; 19]` rather than over a `Vec` per cell: the old
        // body allocated a 19-element `Vec` for every cell of every step, which
        // dominated the step cost on a channel large enough to be interesting.
        // An array is `IntoIterator` by value, so the values land in the same
        // order with no allocation.
        let fout: Vec<f64> = (0..n)
            .into_par_iter()
            .flat_map(|cell| {
                let x = cell % nx;
                let y = (cell / nx) % ny;
                let z = cell / (nx * ny);
                if y == 0 || y == ny - 1 {
                    // A wall cell holds its rest state, which is `W` itself.
                    return W;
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
                out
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

    /// The rate table the solver runs is the rate table the gate checks.
    ///
    /// `run_mrt_channel` used to hold its own inline copy of the 19 rates, and it
    /// disagreed with `mrt_rates` on the third-order ghosts: `1.0` in the runner,
    /// `s_nu` in the function the viscosity gate calls. The gate then passed
    /// against a table nothing solved with. This pins the runner to the authority
    /// and re-states the two properties that make the table an MRT table rather
    /// than a slower BGK: the shear band carries `s_nu` and the ghosts do not.
    #[test]
    fn the_runner_uses_the_one_rate_table_and_it_is_an_mrt_table() {
        use crate::d2q9_mrt::{moment, mrt_rates, mrt_viscosity};

        let (s_nu, s_bulk) = (1.4_f64, 1.1_f64);
        let rates = mrt_rates(s_nu, s_bulk);

        // Conserved moments 0..=3 relax at zero, or the density and momentum
        // would decay and the solve would not conserve mass.
        for (offset, &rate) in rates[moment::CONSERVED.0..=moment::CONSERVED.1]
            .iter()
            .enumerate()
        {
            let i = moment::CONSERVED.0 + offset;
            assert_eq!(rate, 0.0, "moment {i} must be conserved");
        }
        assert_eq!(rates[moment::ENERGY], s_bulk);
        // The second-order stresses are the shear viscosity: all of them, or the
        // recovered `nu` is not `mrt_viscosity(s_nu)`.
        for (offset, &rate) in rates[moment::SHEAR.0..=moment::SHEAR.1]
            .iter()
            .enumerate()
        {
            let i = moment::SHEAR.0 + offset;
            assert_eq!(rate, s_nu, "shear moment {i} must relax at s_nu");
        }
        // Ghosts are fully relaxed, which is the whole point of the MRT basis.
        for (offset, &rate) in rates[moment::GHOST.0..=moment::GHOST.1]
            .iter()
            .enumerate()
        {
            let i = moment::GHOST.0 + offset;
            assert_eq!(rate, 1.0, "ghost moment {i} must be fully relaxed");
        }

        // A run at this shear rate must recover this viscosity: take the centre
        // velocity of a settled channel and invert Poiseuille.
        let (nx, ny, nz) = (8usize, 13usize, 2usize);
        let fx = 1.0e-5_f64;
        let h = crate::d2q9_mrt::poiseuille_channel_height(ny);
        let prof = run_mrt_channel(nx, ny, nz, s_nu, s_bulk, fx, 6000).expect("stable run");
        let u_centre = prof[ny / 2];
        assert!(u_centre.is_finite() && u_centre > 0.0);
        // u_max = fx h^2 / (8 nu)  =>  nu = fx h^2 / (8 u_max)
        let nu_measured = fx * h * h / (8.0 * u_centre);
        let nu_table = mrt_viscosity(s_nu);
        let rel = (nu_measured - nu_table).abs() / nu_table;
        println!(
            "MRT: nu from the settled profile {nu_measured:.6e}, from s_nu {nu_table:.6e} (rel {:.2}%)",
            rel * 100.0
        );
        assert!(
            rel < 0.10,
            "the profile's viscosity must be the table's: {nu_measured:.4e} vs {nu_table:.4e}"
        );
    }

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

    /// The MRT channel must reproduce the same parabola, with the reference
    /// evaluated at the half-way bounce-back wall.
    ///
    /// This gate is also the reason the reference width matters: the old
    /// `h = ny - 1` made the reference 10.8 % tall at `ny = 21`, and the 15 %
    /// tolerance absorbed it. Both pieces are fixed now, and the tolerance is a
    /// stated accuracy target rather than a fit to the error.
    #[test]
    fn mrt_channel_matches_parabola() {
        let (nx, nz) = (16usize, 4usize);
        let s_nu = 1.2_f64;
        let nu = mrt_viscosity(s_nu);
        let fx = 1.0e-5_f64;
        for ny in [13usize, 21, 33] {
            let h = crate::d2q9_mrt::poiseuille_channel_height(ny);
            let umax = poiseuille_umax(fx, h, nu);
            let prof = run_mrt_channel(nx, ny, nz, s_nu, 1.0, fx, 8000).expect("stable run");
            let exact = poiseuille_profile(ny, umax);
            let mut err = 0.0;
            let mut norm = 0.0;
            for y in 1..ny - 1 {
                err += (prof[y] - exact[y]).powi(2);
                norm += exact[y].powi(2);
            }
            // A reference norm of zero is not a perfect score: it means the
        // comparison has no scale, and the old `.max(1e-30)` would have passed any
        // all-zero field as an exact match.
        assert!(norm > 0.0, "the analytic reference has zero norm; nothing to compare");
        let rel = (err / norm).sqrt();
            println!("MRT ny={ny}: rel L2 {:.3}% (umax {umax:.4e})", rel * 100.0);
            assert!(
                rel < 0.08,
                "MRT ny={ny} rel L2 {rel} (umax {umax:.4e}, got {:.4e})",
                prof[ny / 2]
            );
        }
    }
}
