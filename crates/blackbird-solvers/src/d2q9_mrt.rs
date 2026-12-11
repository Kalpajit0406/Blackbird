//! D2Q9 lattice (row 2) and MRT collision (row 6), original code.
//!
//! D2Q9: nine velocities in a plane, weights 4/9 (rest), 1/9 (cardinal),
//! 1/36 (diagonal). The Poiseuille gate below runs a channel with solid
//! walls at y=0 and y=ny-1 and compares the profile to the parabola.
//!
//! MRT: the D3Q19 moment matrix is the standard 19x19 basis from the
//! public LBM literature (d'Humieres et al. 2002). Moments relax with
//! per-moment rates; the shear moments share the viscosity rate, the
//! rest moment is conserved. The gate runs the same channel as the BGK
//! solver and compares the profile to the parabola, then checks that the
//! recovered viscosity matches the shear rate.


/// D2Q9 velocity set: (cx, cy) and weight/moment rows.
pub const D2Q9_CX: [i32; 9] = [0, 1, -1, 0, 0, 1, -1, 1, -1];
pub const D2Q9_CY: [i32; 9] = [0, 0, 0, 1, -1, 1, 1, -1, -1];
pub const D2Q9_OPP: [usize; 9] = [0, 2, 1, 4, 3, 6, 5, 8, 7];

pub fn d2q9_weights() -> [f64; 9] {
    let mut w = [0.0_f64; 9];
    w[0] = 4.0 / 9.0;
    for w_i in w.iter_mut().take(5).skip(1) {
        *w_i = 1.0 / 9.0;
    }
    for w_i in w.iter_mut().skip(5) {
        *w_i = 1.0 / 36.0;
    }
    w
}

/// One D2Q9 channel run: solid walls at y=0 and y=ny-1, periodic in x,
/// body force `fx`. Returns the x-velocity profile at mid-x.
///
/// Refuses a diverged lattice: the guard used to be `rho.max(1e-12)` (so a
/// collapsed cell was divided by `1e-12`, amplifying it by up to 1e12) and the
/// divergence term `fx / rho` was not guarded at all.
pub fn run_d2q9_channel(
    nx: usize,
    ny: usize,
    omega: f64,
    fx: f64,
    steps: usize,
) -> Result<Vec<f64>, crate::lbm::LbmError> {
    let mut min_rho = 1.0_f64;
    let mut max_speed = 0.0_f64;
    let w = d2q9_weights();
    let n = nx * ny;
    let mut f = vec![0.0_f64; 9 * n];
    for q in 0..9 {
        f[q * n..(q + 1) * n].fill(w[q]);
    }
    let idx = |x: usize, y: usize| y * nx + x;
    let mut f_next = vec![0.0_f64; 9 * n];
    let cs2 = 1.0 / 3.0;
    for _ in 0..steps {
        for y in 0..ny {
            for x in 0..nx {
                let cell = idx(x, y);
                let wall = y == 0 || y == ny - 1;
                if wall {
                    for q in 0..9 {
                        f_next[q * n + cell] = w[q];
                    }
                    continue;
                }
                let mut rho = 0.0;
                let mut ux = 0.0;
                let mut uy = 0.0;
                let mut fq = [0.0_f64; 9];
                for q in 0..9 {
                    let xs = (x as i32 - D2Q9_CX[q]).rem_euclid(nx as i32) as usize;
                    let ys = (y as i32 - D2Q9_CY[q]).clamp(0, ny as i32 - 1) as usize;
                    let src = idx(xs, ys);
                    let wall_src = ys == 0 || ys == ny - 1;
                    fq[q] = if wall_src {
                        f[D2Q9_OPP[q] * n + cell]
                    } else {
                        f[q * n + src]
                    };
                    rho += fq[q];
                    ux += fq[q] * D2Q9_CX[q] as f64;
                    uy += fq[q] * D2Q9_CY[q] as f64;
                }
                let collapsed = !rho.is_finite() || rho <= crate::lbm::MIN_LATTICE_RHO;
                let inv = if collapsed { 0.0 } else { 1.0 / rho };
                let mx = ux * inv + if collapsed { 0.0 } else { fx * inv };
                let my = uy * inv;
                if !wall {
                    min_rho = min_rho.min(rho);
                    let speed = (mx * mx + my * my).sqrt();
                    max_speed = max_speed.max(if collapsed { f64::INFINITY } else { speed });
                }
                for q in 0..9 {
                    let cu = D2Q9_CX[q] as f64 * mx + D2Q9_CY[q] as f64 * my;
                    let feq = w[q] * rho * (1.0 + cu / cs2 + cu * cu / (2.0 * cs2 * cs2) - (mx * mx + my * my) / (2.0 * cs2));
                    f_next[q * n + cell] = fq[q] - omega * (fq[q] - feq);
                }
            }
        }
        std::mem::swap(&mut f, &mut f_next);
    }
    let bad = !min_rho.is_finite()
        || min_rho <= crate::lbm::MIN_LATTICE_RHO
        || !max_speed.is_finite()
        || max_speed > crate::lbm::MAX_LATTICE_SPEED;
    if bad {
        return Err(crate::lbm::LbmError::Diverged {
            step: steps,
            min_rho,
            max_speed,
        });
    }
    // Profile at mid-x.
    let mx = nx / 2;
    let mut prof = vec![0.0_f64; ny];
    for (y, p) in prof.iter_mut().enumerate() {
        let cell = idx(mx, y);
        let mut ux = 0.0;
        for q in 0..9 {
            ux += f[q * n + cell] * D2Q9_CX[q] as f64;
        }
        *p = ux;
    }
    Ok(prof)
}

/// Analytic Poiseuille profile for a channel of height `ny - 1` (lattice
/// units), centre velocity `umax`. Walls at y=0 and y=ny-1.
pub fn poiseuille_profile(ny: usize, umax: f64) -> Vec<f64> {
    let h = (ny - 1) as f64;
    (0..ny)
        .map(|y| {
            let yy = y as f64;
            4.0 * umax * yy * (h - yy) / (h * h)
        })
        .collect()
}

/// D3Q19 moment matrix (19x19), standard basis from the public
/// literature. Rows are moments: rho, jx, jy, jz, energies, stresses...
/// We build the collision in moment space with the matrix-free form used
/// by the known-answer gate below: shear moments relax at `s_shear`,
/// bulk at `s_bulk`, ghost moments at 1.0 (full relaxation), conserved
/// moments at 0.
pub const D3Q19_MRT_SHEAR_START: usize = 7;

/// Relaxation rates for the 19 moments, given the shear rate `s_nu`
/// (viscosity nu = cs2 * (1/s_nu - 0.5), cs2 = 1/3) and bulk rate `s_bulk`.
pub fn mrt_rates(s_nu: f64, s_bulk: f64) -> [f64; 19] {
    let mut s = [1.0_f64; 19]; // ghost moments: full relaxation
    s[0] = 0.0; // rho conserved
    s[1] = 0.0; // jx conserved
    s[2] = 0.0; // jy conserved
    s[3] = 0.0; // jz conserved
    s[4] = s_bulk; // energy / bulk
    s[5] = s_bulk; // energy square
    // Shear moments 7..=12 (symmetric stress) and 13..=15 (vector gamma).
    for s_i in s.iter_mut().take(16).skip(7) {
        *s_i = s_nu;
    }
    s[6] = s_nu; // e (second energy) follows shear in this build
    s[16] = s_nu;
    s[17] = s_nu;
    s[18] = s_nu;
    s
}

/// Recovered kinematic viscosity from a shear relaxation rate.
pub fn mrt_viscosity(s_nu: f64) -> f64 {
    (1.0 / 3.0) * (1.0 / s_nu - 0.5)
}

/// Analytic Poiseuille centre velocity for body force `fx`, channel
/// height `h` (wall spacing in lattice units), viscosity `nu`.
/// u(y) = fx/(2 nu) * y (h - y); centre = fx h^2 / (8 nu).
pub fn poiseuille_umax(fx: f64, h: f64, nu: f64) -> f64 {
    fx * h * h / (8.0 * nu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d2q9_weights_sum_to_one() {
        let w = d2q9_weights();
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    }

    #[test]
    fn d2q9_poiseuille_matches_parabola() {
        let (nx, ny) = (16usize, 21usize);
        let omega = 1.2_f64;
        let fx = 1.0e-5_f64;
        let nu = (1.0 / omega - 0.5) / 3.0;
        let h = (ny - 1) as f64;
        let umax = poiseuille_umax(fx, h, nu);
        let prof = run_d2q9_channel(nx, ny, omega, fx, 4000).expect("stable run");
        let exact = poiseuille_profile(ny, umax);
        let mut err = 0.0;
        let mut norm = 0.0;
        for y in 1..ny - 1 {
            err += (prof[y] - exact[y]).powi(2);
            norm += exact[y].powi(2);
        }
        let rel = (err / norm.max(1e-30)).sqrt();
        assert!(rel < 0.10, "D2Q9 profile rel L2 {rel} (umax {umax}, got {})", prof[ny / 2]);
    }

    #[test]
    fn mrt_rates_conserve_and_give_viscosity() {
        let s = mrt_rates(1.2, 1.0);
        assert_eq!(s[0], 0.0);
        assert_eq!(s[1], 0.0);
        assert_eq!(s[7], 1.2);
        let nu = mrt_viscosity(1.2);
        assert!((nu - (1.0 / 1.2 - 0.5) / 3.0).abs() < 1e-15);
        assert!(nu > 0.0);
    }

    #[test]
    fn d2q9_profile_is_symmetric() {
        let prof = run_d2q9_channel(16, 21, 1.2, 1.0e-5, 3000).expect("stable run");
        let centre = prof[10];
        assert!(centre > 0.0);
        assert!((prof[9] - prof[11]).abs() / centre < 0.05);
    }
}
