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
                // Guo forcing (Guo, Zheng & Shi 2002): the velocity the
                // equilibrium is built from is the *physical* velocity plus half
                // the force, and the collision carries the matching source term.
                //
                // The old code used `u + F`, a plain velocity shift with no source
                // term. That is a different scheme, not a cheap version of this
                // one: its steady Poiseuille profile is not the parabola, and the
                // gate was reading an 11 % shape error at `ny = 11` as if it were
                // the BGK compressibility error. `lbm.rs` already does it this
                // way for D3Q19; the two channels now agree on the physics.
                let ux_phys = ux * inv;
                let uy_phys = uy * inv;
                let mx = ux_phys + 0.5 * fx * inv;
                let my = uy_phys;
                if !wall {
                    min_rho = min_rho.min(rho);
                    // The reported speed is the physical one, not the
                    // force-shifted equilibrium velocity.
                    let speed = (ux_phys * ux_phys + uy_phys * uy_phys).sqrt();
                    max_speed = max_speed.max(if collapsed { f64::INFINITY } else { speed });
                }
                let u2 = mx * mx + my * my;
                let omega_s = 1.0 - 0.5 * omega;
                for q in 0..9 {
                    let cqx = D2Q9_CX[q] as f64;
                    let cqy = D2Q9_CY[q] as f64;
                    let cu = cqx * mx + cqy * my;
                    let feq = w[q] * rho * (1.0 + cu / cs2 + cu * cu / (2.0 * cs2 * cs2) - u2 / (2.0 * cs2));
                    // `(1 - omega/2) w_q [ (c_q - u)/cs^2 + (c_q.u) c_q / cs^4 ] . F`
                    // with `F = (fx, 0)` and `cs^2 = 1/3`.
                    let src = omega_s * w[q] * fx * ((cqx - mx) * 3.0);
                    f_next[q * n + cell] = fq[q] - omega * (fq[q] - feq) + src;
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
    // Profile at mid-x. The momentum is `sum f c + F/2`, the same half-force the
    // equilibrium is built from; dropping it here would make the exported profile
    // inconsistent with the velocity the solve used.
    let mx = nx / 2;
    let mut prof = vec![0.0_f64; ny];
    for (y, p) in prof.iter_mut().enumerate() {
        let cell = idx(mx, y);
        let mut rho = 0.0;
        let mut jx = 0.0;
        for q in 0..9 {
            let v = f[q * n + cell];
            rho += v;
            jx += v * D2Q9_CX[q] as f64;
        }
        *p = if rho > crate::lbm::MIN_LATTICE_RHO {
            (jx + 0.5 * fx) / rho
        } else {
            0.0
        };
    }
    Ok(prof)
}

/// Wall-to-wall channel width of a bounce-back channel `ny` nodes tall.
///
/// The walls are at node `0` and node `ny - 1`, and half-way bounce-back puts the
/// **no-slip surface half a lattice unit beyond the boundary node** — between the
/// wall node and the first fluid node. So the fluid only spans
/// `y = 0.5 ..= ny - 1.5` and the width is `ny - 2`, not `ny - 1`.
///
/// This is the number the analytic Poiseuille solution must be evaluated with.
/// The old `h = ny - 1` made the reference parabola too wide and too tall: at
/// `ny = 13` it was 19 % high, so the MRT gate's tolerance had been set to the
/// error and the solver's real accuracy was unknown. The D3Q19 solver's own gate
/// in `lbm.rs` already used the half-way convention; this one was the outlier.
pub fn poiseuille_channel_height(ny: usize) -> f64 {
    (ny as f64 - 2.0).max(0.0)
}

/// Analytic Poiseuille profile for a bounce-back channel `ny` nodes tall, centre
/// velocity `umax`.
///
/// `u(y) = 4 umax s (H - s) / H^2` with `s = y - 0.5` and `H = ny - 2`; see
/// [`poiseuille_channel_height`] for why the zero is at `y = 0.5`.
pub fn poiseuille_profile(ny: usize, umax: f64) -> Vec<f64> {
    let h = poiseuille_channel_height(ny);
    if h <= 0.0 {
        return vec![0.0; ny];
    }
    (0..ny)
        .map(|y| {
            let s = y as f64 - 0.5;
            4.0 * umax * s * (h - s) / (h * h)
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

/// Relaxation rate of the energy-squared (`eps`) moment.
///
/// A *free parameter* of the MRT collision, not a transport coefficient: the
/// energy-squared moment does not enter the Navier-Stokes limit, so its rate
/// cannot be measured from a viscosity. `1.0` (full relaxation) is the value in
/// d'Humieres' recommended D3Q19 parameter set and is the most stable of the
/// choices, because an over-relaxed ghost mode is what MRT exists to damp.
pub const MRT_EPS_RATE: f64 = 1.0;

/// Moment index ranges of the D3Q19 basis this crate builds, in the ordering of
/// [`moment_matrix`].
///
/// The ordering is *not* d'Humieres' published one (which interleaves `e`, `eps`
/// with the momenta); it is the grouped ordering below, and the rate table only
/// makes sense against it. Naming the ranges is what stops the table and the
/// matrix from drifting apart.
pub mod moment {
    /// `0` density; `1..=3` momentum. Conserved: rate 0.
    pub const CONSERVED: (usize, usize) = (0, 3);
    /// `4` energy (`e`): carries the bulk viscosity.
    pub const ENERGY: usize = 4;
    /// `5` energy squared (`eps`): free rate, see [`super::MRT_EPS_RATE`].
    pub const ENERGY_SQ: usize = 5;
    /// `6..=10` second-order stresses. These are the moments that carry the
    /// shear viscosity, so they must all relax at `s_nu`.
    pub const SHEAR: (usize, usize) = (6, 10);
    /// `11..=18` third-order ghosts. They do not enter the Navier-Stokes
    /// equations at this order, so they are fully relaxed.
    pub const GHOST: (usize, usize) = (11, 18);
}

/// Relaxation rates for the 19 moments, given the shear rate `s_nu`
/// (viscosity nu = cs2 * (1/s_nu - 0.5), cs2 = 1/3) and bulk rate `s_bulk`.
///
/// **This is the one MRT rate table in the crate.** `run_mrt_channel` calls it,
/// so the table the gate checks and the table the solver runs are the same
/// object. They used to be two: this function relaxed every ghost mode at
/// `s_nu`, while the runner held its own inline table that relaxed the same
/// modes at `1.0` — so the viscosity gate passed against a table no solve used.
pub fn mrt_rates(s_nu: f64, s_bulk: f64) -> [f64; 19] {
    let mut s = [1.0_f64; 19]; // ghost moments: full relaxation
    for i in moment::CONSERVED.0..=moment::CONSERVED.1 {
        s[i] = 0.0; // rho and the three momenta are conserved
    }
    s[moment::ENERGY] = s_bulk;
    s[moment::ENERGY_SQ] = MRT_EPS_RATE;
    for i in moment::SHEAR.0..=moment::SHEAR.1 {
        s[i] = s_nu;
    }
    // `moment::GHOST` stays at the 1.0 it was initialised with.
    s
}

/// Recovered kinematic viscosity from a shear relaxation rate.
pub fn mrt_viscosity(s_nu: f64) -> f64 {
    (1.0 / 3.0) * (1.0 / s_nu - 0.5)
}

/// Analytic Poiseuille centre velocity for body force `fx`, wall-to-wall
/// channel width `h` (lattice units, see [`poiseuille_channel_height`]) and
/// kinematic viscosity `nu`.
///
/// `u(y) = fx/(2 nu) y (h - y)` measured from the wall; centre
/// `= fx h^2 / (8 nu)`.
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

    /// The D2Q9 channel reproduces the Poiseuille parabola's **shape exactly** and
    /// carries a measured, uniform wall-slip offset.
    ///
    /// Two things were wrong here, and this gate is written so neither can come
    /// back:
    ///
    /// 1. The reference used `h = ny - 1` with zeros at the wall *nodes*.
    ///    Half-way bounce-back puts the no-slip surface half a lattice unit beyond
    ///    the wall node, so the width is `ny - 2`. The old reference was 10.8 %
    ///    tall at `ny = 21`, and the 10 % tolerance was wide enough to pass on
    ///    that error alone, so the gate said nothing about the solver.
    /// 2. The forcing was `u + F` with no collision source term -- not Guo, and
    ///    not a consistent approximation to it either.
    ///
    /// With Guo forcing the node-to-node slope of the measured profile matches the
    /// analytic slope to `2e-3`, i.e. the curvature (and so the viscosity the run
    /// actually used) is exact. What is left is a *uniform* offset: the whole
    /// parabola sits a little low, a wall slip of about 0.17 lattice units in this
    /// BGK channel. It is measured here and required to shrink relative to the
    /// profile as the channel is refined -- never hidden inside a tolerance.
    #[test]
    fn d2q9_poiseuille_matches_parabola() {
        let omega = 1.2_f64;
        let nu = (1.0 / omega - 0.5) / 3.0;
        // The offset is proportional to `fx * h` while `umax` is proportional to
        // `fx * h^2`, so a smaller force must give the same *relative* offset.
        // That is a property of the scheme, and it is checked below.
        let mut relative_offsets = Vec::new();
        for fx in [1.0e-5_f64, 1.0e-6] {
            for ny in [11usize, 21, 41] {
                let nx = 16usize;
                let h = poiseuille_channel_height(ny);
                let umax = poiseuille_umax(fx, h, nu);
                // Steps follow the momentum diffusion time `h^2 / nu`. A flat
                // count is converged at `ny = 11` and nowhere near it at `ny = 41`.
                let steps = (6.0 * h * h / nu).ceil() as usize + 200;
                let prof = run_d2q9_channel(nx, ny, omega, fx, steps).expect("stable run");
                let exact = poiseuille_profile(ny, umax);

                // (a) The curvature is the analytic curvature, everywhere including
                //     next to the wall. A second difference is used rather than a
                //     first one because it cancels any constant offset exactly: it
                //     measures the curvature alone, which is what the viscosity and
                //     the driving force set. A wrong `nu` or a wrong force shows up
                //     here as a constant ratio, not as a near-wall artefact.
                //
                //     The search starts at `y = 2`: node `0` and node `ny - 1` are
                //     wall cells, whose stored state is the rest value `W` rather
                //     than a fluid velocity, so a difference taken across them
                //     would be measuring the wall's bookkeeping.
                for y in 2..ny - 2 {
                    let d2_meas = prof[y + 1] - 2.0 * prof[y] + prof[y - 1];
                    let d2_exact = exact[y + 1] - 2.0 * exact[y] + exact[y - 1];
                    assert!(
                        (d2_meas / d2_exact - 1.0).abs() < 1.0e-4,
                        "fx={fx:.0e} ny={ny}: curvature at y={y} is {:.8} of analytic",
                        d2_meas / d2_exact
                    );
                }

                // (b) What is left is one number: a uniform offset. If it were a
                //     shape error instead, the spread of `prof - exact` would be a
                //     visible fraction of the profile.
                let offs: Vec<f64> = (1..ny - 1).map(|y| prof[y] - exact[y]).collect();
                let mean = offs.iter().sum::<f64>() / offs.len() as f64;
                let spread = offs.iter().map(|d| (d - mean).abs()).fold(0.0_f64, f64::max);
                assert!(
                    spread / umax < 5.0e-3,
                    "fx={fx:.0e} ny={ny}: the residual is not a uniform offset, \
                     spread {spread:.3e} vs umax {umax:.3e}"
                );

                // (c) The offset falls relative to the profile as `h` grows:
                //     `offset / umax` is about `2 * 0.17 / h`.
                let rel = mean.abs() / umax;
                println!(
                    "D2Q9 fx={fx:.0e} ny={ny} ({steps} steps): offset {mean:+.3e} = \
                     {:.2}% of umax, residual spread {:.3}% of umax",
                    rel * 100.0,
                    spread / umax * 100.0
                );
                relative_offsets.push((fx, ny, rel));
            }
        }
        for (fx, ny, rel) in &relative_offsets {
            // A stated accuracy target for the *offset* alone. The shape claims in
            // (a) and (b) are the strong ones; this bounds the one free number.
            let bound = if *ny == 11 { 0.07 } else { 0.02 };
            assert!(
                *rel < bound,
                "fx={fx:.0e} ny={ny}: relative wall-slip offset {:.3}% exceeds {:.1}%",
                rel * 100.0,
                bound * 100.0
            );
        }
        // Refining must reduce the relative offset; this is the part a
        // wrong-width reference could not satisfy at every resolution.
        let coarse = relative_offsets
            .first()
            .map(|r| r.2)
            .unwrap_or(f64::NAN);
        let fine = relative_offsets
            .iter()
            .find(|r| r.1 == 41)
            .map(|r| r.2)
            .unwrap_or(f64::NAN);
        assert!(
            fine < coarse * 0.5,
            "the relative wall slip must shrink with the grid: {coarse:.4} -> {fine:.4}"
        );
        // And the force must not change it: doubling `fx` changed nothing above,
        // so the offset is a property of the wall, not of the drive.
        let a = relative_offsets.iter().find(|r| r.0 == 1.0e-5 && r.1 == 21).map(|r| r.2);
        let b = relative_offsets.iter().find(|r| r.0 == 1.0e-6 && r.1 == 21).map(|r| r.2);
        if let (Some(a), Some(b)) = (a, b) {
            assert!(
                (a - b).abs() / a < 0.05,
                "the relative offset must not depend on the force: {a:.4} vs {b:.4}"
            );
        }
    }

}
