//! CPU `rayon` D3Q19 LBM reference & live-stepping solver (matching `lbm_d3q19.wgsl`).

use std::path::Path;
use std::sync::Once;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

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

/// Lowest lattice density the collide+stream update will divide by, and the
/// highest lattice speed it is used at.
///
/// The numbers live in [`blackbird_core::lattice`] so the GPU steppers use the
/// same bounds: a CPU step that refused at `1e-2` while its GPU twin divided by
/// `1e-4` would give two verdicts for one lattice. See that module for why the
/// old `rho.max(rho_floor)` guard was worse than no guard at all.
pub use blackbird_core::lattice::{MAX_LATTICE_SPEED, MIN_LATTICE_RHO};

/// A lattice step that cannot be read as a solve.
#[derive(Debug, thiserror::Error)]
pub enum LbmError {
    #[error(
        "lattice diverged at step {step}: a fluid cell fell to density {min_rho:.3e} \
         (floor {MIN_LATTICE_RHO:.0e}) with peak speed {max_speed:.3e}; mass is no longer \
         conserved there, so this is not a flow solution — reduce the body force or the \
         lattice Mach number"
    )]
    Diverged {
        /// Step index the state was measured at.
        step: usize,
        /// Lowest fluid-cell density found.
        min_rho: f64,
        /// Highest fluid-cell speed found.
        max_speed: f64,
    },
    /// The caller's `CancelToken` fired; the step loop stopped between
    /// steps and no profile is returned for the partial run.
    #[error("LBM solve cancelled after {steps_done} steps; no profile is returned for a partial run")]
    Cancelled { steps_done: usize },
    #[error("checkpoint refused: {0}")]
    BadCheckpoint(String),
}

/// Stateful D3Q19 Poiseuille LBM solver supporting single-step `step()` execution.
pub struct LbmPoiseuilleStepper {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub omega: f64,
    pub body_fx: f64,
    pub step_index: usize,
    /// Lowest fluid-cell density after the most recent step.
    pub min_rho: f64,
    /// Highest fluid-cell speed after the most recent step.
    pub max_speed: f64,
    f_in: Vec<f64>,
    f_out: Vec<f64>,
    flags: Vec<u8>,
    // Persistent collide+stream scratch, allocated once in `new()`. The old
    // code allocated this buffer fresh on every `step()` call. Every cell is
    // fully overwritten each step, so reuse is safe and bit-identical.
    next_vals: Vec<[f64; 19]>,
}

/// The solved lattice, cell by cell, for export and inspection.
///
/// Density and velocity are the moments of the current populations, so this is
/// the field the solver holds and not a reconstruction. Pressure is the lattice
/// equation of state `p = c_s^2 rho = rho / 3`, in lattice units.
pub struct LatticeField {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub rho: Vec<f64>,
    pub ux: Vec<f64>,
    pub uy: Vec<f64>,
    pub uz: Vec<f64>,
    /// Fluid/solid mask: `true` where the cell is fluid.
    pub fluid: Vec<bool>,
}

impl LatticeField {
    /// Lattice pressure `rho / 3` at a cell.
    pub fn pressure(&self, index: usize) -> f64 {
        self.rho[index] / 3.0
    }

    /// Solid cells reported at the fluid's mean density, so a reader does not
    /// see a wall as a vacuum.
    pub fn fluid_mean_rho(&self) -> f64 {
        let (sum, n) = self
            .rho
            .iter()
            .zip(self.fluid.iter())
            .filter(|(_, f)| **f)
            .fold((0.0, 0usize), |(s, n), (v, _)| (s + v, n + 1));
        if n == 0 { 0.0 } else { sum / n as f64 }
    }
}

/// Schema tag of a serialized lattice checkpoint. A checkpoint written by
/// another schema is refused, not reinterpreted.
pub const LBM_CHECKPOINT_SCHEMA: &str = "blackbird-lbm-checkpoint/1";

/// A complete lattice state: everything `step()` reads and nothing else.
///
/// A step is a pure function of `populations`, `flags`, `omega` and
/// `body_fx`, so a state that carries those and the step index resumes with no
/// warm-up. `f_out` and the scratch buffer are not saved: they are overwritten
/// before they are read.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LbmCheckpoint {
    /// Schema tag; see [`LBM_CHECKPOINT_SCHEMA`].
    pub schema: String,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub omega: f64,
    pub body_fx: f64,
    /// Steps already taken. A resumed run reports the same index as one that
    /// never stopped.
    pub step_index: usize,
    pub min_rho: f64,
    pub max_speed: f64,
    /// D3Q19 populations, direction-major (`q * n_cells + cell`).
    pub populations: Vec<f64>,
    /// Cell flags: 0 fluid, 1 solid wall.
    pub flags: Vec<u8>,
}

impl LbmPoiseuilleStepper {
    /// Captures the state the solver would resume from.
    pub fn checkpoint(&self) -> LbmCheckpoint {
        LbmCheckpoint {
            schema: LBM_CHECKPOINT_SCHEMA.to_string(),
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
            omega: self.omega,
            body_fx: self.body_fx,
            step_index: self.step_index,
            min_rho: self.min_rho,
            max_speed: self.max_speed,
            populations: self.f_in.clone(),
            flags: self.flags.clone(),
        }
    }

    /// Rebuilds a solver from a checkpoint.
    ///
    /// Every disagreement is named: a foreign schema, a population or flag
    /// array whose length does not match the declared cells, a non-finite
    /// population, or a flag that is neither fluid nor wall. A silently
    /// truncated field would resume a different flow and look like a result.
    pub fn from_checkpoint(cp: &LbmCheckpoint) -> Result<Self, LbmError> {
        if cp.schema != LBM_CHECKPOINT_SCHEMA {
            return Err(LbmError::BadCheckpoint(format!(
                "schema {:?} is not {LBM_CHECKPOINT_SCHEMA:?}",
                cp.schema
            )));
        }
        if cp.nx == 0 || cp.ny == 0 || cp.nz == 0 {
            return Err(LbmError::BadCheckpoint(format!(
                "grid {}x{}x{} has an empty dimension",
                cp.nx, cp.ny, cp.nz
            )));
        }
        let n_cells = cp.nx * cp.ny * cp.nz;
        if cp.populations.len() != 19 * n_cells {
            return Err(LbmError::BadCheckpoint(format!(
                "{} populations for {n_cells} cells; a D3Q19 state needs {}",
                cp.populations.len(),
                19 * n_cells
            )));
        }
        if cp.flags.len() != n_cells {
            return Err(LbmError::BadCheckpoint(format!(
                "{} flags for {n_cells} cells",
                cp.flags.len()
            )));
        }
        if let Some((i, v)) = cp.populations.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(LbmError::BadCheckpoint(format!(
                "population {i} is {v}; a non-finite state cannot be resumed"
            )));
        }
        if let Some((i, f)) = cp.flags.iter().enumerate().find(|(_, f)| **f > 1) {
            return Err(LbmError::BadCheckpoint(format!(
                "flag {i} is {f}; only 0 (fluid) and 1 (wall) exist"
            )));
        }
        if !(cp.omega.is_finite() && cp.omega > 0.0 && cp.omega < 2.0) {
            return Err(LbmError::BadCheckpoint(format!(
                "relaxation {} is outside (0, 2)",
                cp.omega
            )));
        }
        Ok(Self {
            nx: cp.nx,
            ny: cp.ny,
            nz: cp.nz,
            omega: cp.omega,
            body_fx: cp.body_fx,
            step_index: cp.step_index,
            min_rho: cp.min_rho,
            max_speed: cp.max_speed,
            f_in: cp.populations.clone(),
            f_out: vec![0.0_f64; 19 * n_cells],
            flags: cp.flags.clone(),
            next_vals: vec![[0.0_f64; 19]; n_cells],
        })
    }

    /// Writes the checkpoint to `path` as JSON.
    ///
    /// JSON keeps every `f64` exact through `serde_json`'s shortest round-trip
    /// representation, so a resumed run is bit-identical rather than close.
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), LbmError> {
        let json = serde_json::to_string(&self.checkpoint())
            .map_err(|e| LbmError::BadCheckpoint(format!("serialize failed: {e}")))?;
        std::fs::write(path, json)
            .map_err(|e| LbmError::BadCheckpoint(format!("cannot write {}: {e}", path.display())))
    }

    /// Reads a checkpoint from `path`.
    pub fn load_checkpoint(path: &Path) -> Result<Self, LbmError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| LbmError::BadCheckpoint(format!("cannot read {}: {e}", path.display())))?;
        let cp: LbmCheckpoint = serde_json::from_str(&text)
            .map_err(|e| LbmError::BadCheckpoint(format!("{}: {e}", path.display())))?;
        Self::from_checkpoint(&cp)
    }
}

impl LbmPoiseuilleStepper {
    /// Moments of the current populations: the field the solver holds.
    pub fn field(&self) -> LatticeField {
        let n_cells = self.nx * self.ny * self.nz;
        let mut rho = vec![0.0_f64; n_cells];
        let mut ux = vec![0.0_f64; n_cells];
        let mut uy = vec![0.0_f64; n_cells];
        let mut uz = vec![0.0_f64; n_cells];
        let mut fluid = vec![false; n_cells];
        for idx in 0..n_cells {
            if self.flags[idx] != 0 {
                continue;
            }
            fluid[idx] = true;
            let mut r = 0.0_f64;
            let mut j = [0.0_f64; 3];
            for q in 0..19 {
                let f = self.f_in[q * n_cells + idx];
                r += f;
                j[0] += f * CX[q] as f64;
                j[1] += f * CY[q] as f64;
                j[2] += f * CZ[q] as f64;
            }
            rho[idx] = r;
            if r > MIN_LATTICE_RHO {
                ux[idx] = j[0] / r;
                uy[idx] = j[1] / r;
                uz[idx] = j[2] / r;
            }
        }
        LatticeField {
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
            rho,
            ux,
            uy,
            uz,
            fluid,
        }
    }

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
            min_rho: 1.0,
            max_speed: 0.0,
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
            // A collapsed cell is left at rest, never amplified. See
            // `MIN_LATTICE_RHO`; `check_physical` reports the collapse.
            let inv_rho = if rho.is_finite() && rho > MIN_LATTICE_RHO {
                1.0 / rho
            } else {
                0.0
            };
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
        let mut min_rho = f64::INFINITY;
        let mut max_speed = 0.0_f64;
        for (idx, cell) in next_vals.iter().enumerate() {
            let is_fluid = self.flags[idx] == 0;
            let mut rho_cell = 0.0_f64;
            let mut j = [0.0_f64; 3];
            for (q, &v) in cell.iter().enumerate() {
                self.f_out[q * n_cells + idx] = v;
                if is_fluid {
                    total_mass += v;
                    rho_cell += v;
                    j[0] += v * CX[q] as f64;
                    j[1] += v * CY[q] as f64;
                    j[2] += v * CZ[q] as f64;
                }
            }
            if is_fluid {
                min_rho = min_rho.min(rho_cell);
                if rho_cell > MIN_LATTICE_RHO {
                    let speed = (j[0] * j[0] + j[1] * j[1] + j[2] * j[2]).sqrt() / rho_cell;
                    max_speed = max_speed.max(speed);
                } else {
                    max_speed = f64::INFINITY;
                }
            }
        }
        self.min_rho = if min_rho.is_finite() { min_rho } else { 0.0 };
        self.max_speed = max_speed;
        std::mem::swap(&mut self.f_in, &mut self.f_out);
        self.step_index += 1;
        total_mass
    }

    /// Refuses a state the incompressible BGK collision cannot represent.
    ///
    /// Both checks are measurements of the lattice, not of the physics: a
    /// density away from 1 or a speed near the compressibility limit means the
    /// numbers on screen stopped describing a flow.
    pub fn check_physical(&self) -> Result<(), LbmError> {
        let bad_density = !self.min_rho.is_finite() || self.min_rho <= MIN_LATTICE_RHO;
        let bad_speed = !self.max_speed.is_finite() || self.max_speed > MAX_LATTICE_SPEED;
        if bad_density || bad_speed {
            return Err(LbmError::Diverged {
                step: self.step_index,
                min_rho: self.min_rho,
                max_speed: self.max_speed,
            });
        }
        Ok(())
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
            *u_out = if rho.is_finite() && rho > MIN_LATTICE_RHO {
                (ux + 0.5 * self.body_fx) / rho
            } else {
                0.0
            };
        }
        ux_prof
    }
}

/// Runs `steps` of D3Q19 BGK LBM for Poiseuille channel flow (`y=0` and `y=ny-1` bounce-back walls)
/// and returns the centerline `ux(y)` profile.
///
/// Returns an error instead of a profile when the lattice diverged: the old
/// code returned whatever numbers the collapse produced.
pub fn solve_lbm_poiseuille_cpu(
    nx: usize,
    ny: usize,
    nz: usize,
    steps: usize,
    omega: f64,
    body_fx: f64,
) -> Result<Vec<f64>, LbmError> {
    solve_lbm_poiseuille_cpu_cancellable(
        nx, ny, nz, steps, omega, body_fx,
        &blackbird_core::CancelToken::never(),
    )
}

/// [`solve_lbm_poiseuille_cpu`] with cooperative cancellation: the token
/// is polled before every lattice step.
pub fn solve_lbm_poiseuille_cpu_cancellable(
    nx: usize,
    ny: usize,
    nz: usize,
    steps: usize,
    omega: f64,
    body_fx: f64,
    cancel: &blackbird_core::CancelToken,
) -> Result<Vec<f64>, LbmError> {
    let mut stepper = LbmPoiseuilleStepper::new(nx, ny, nz, omega, body_fx);
    for step in 0..steps {
        if cancel.is_cancelled() {
            return Err(LbmError::Cancelled { steps_done: step });
        }
        stepper.step();
        stepper.check_physical()?;
    }
    Ok(stepper.centerline_ux_profile())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cancelled_lbm_run_returns_no_profile() {
        let token = blackbird_core::CancelToken::new();
        token.cancel();
        let err = solve_lbm_poiseuille_cpu_cancellable(8, 9, 4, 10_000, 1.0, 1e-5, &token)
            .expect_err("a cancelled run must not return a profile");
        assert!(matches!(err, LbmError::Cancelled { steps_done: 0 }), "{err}");
    }

    #[test]
    fn a_diverged_lattice_is_refused_instead_of_reported_as_a_profile() {
        // A body force far past what the collision can carry. The old code
        // divided by `rho.max(1e-6)`, so each collapsed cell was amplified and
        // the run returned numbers; now the collapse is measured and named.
        let err = solve_lbm_poiseuille_cpu(8, 9, 4, 400, 1.98, 0.5)
            .expect_err("an unstable run must be refused");
        let msg = err.to_string();
        assert!(msg.contains("lattice diverged"), "{msg}");
        assert!(msg.contains("density"), "{msg}");
        assert!(msg.contains("not a flow solution"), "{msg}");

        // A converged run reports a density near 1 and a small speed, so the
        // check is not simply always failing.
        let mut stepper = LbmPoiseuilleStepper::new(8, 9, 4, 1.0, 1e-5);
        for _ in 0..500 {
            stepper.step();
        }
        stepper.check_physical().expect("stable channel");
        assert!(
            (stepper.min_rho - 1.0).abs() < 1e-2,
            "mass must stay near unity, got {}",
            stepper.min_rho
        );
        assert!(
            stepper.max_speed < 1e-2,
            "a 1e-5 body force must stay slow, got {}",
            stepper.max_speed
        );
    }

    #[test]
    fn lbm_d3q19_poiseuille_matches_parabolic_profile() {
        let ny = 21usize;
        let ux = solve_lbm_poiseuille_cpu(8, ny, 4, 1_500, 1.0, 1e-5).expect("stable run");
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

    /// Item 18 gate: a 50-step run, a checkpoint, and 50 more steps give the
    /// same field as 100 steps in one go, to 1e-12 or better. A truncated
    /// checkpoint is refused by name.
    #[test]
    fn a_checkpoint_resumes_the_step_exactly() {
        let mut a = LbmPoiseuilleStepper::new(8, 21, 4, 1.0, 1.0e-5);
        for _ in 0..50 {
            a.step();
        }
        let cp = a.checkpoint();
        let json = serde_json::to_string(&cp).unwrap();
        let mut resumed = LbmPoiseuilleStepper::from_checkpoint(&cp).unwrap();
        assert_eq!(resumed.step_index, 50);
        for _ in 0..50 {
            resumed.step();
        }
        let mut direct = LbmPoiseuilleStepper::new(8, 21, 4, 1.0, 1.0e-5);
        for _ in 0..100 {
            direct.step();
        }

        let fa = direct.field();
        let fb = resumed.field();
        let mut worst = 0.0_f64;
        for i in 0..fa.rho.len() {
            for (x, y) in [
                (fa.rho[i], fb.rho[i]),
                (fa.ux[i], fb.ux[i]),
                (fa.uy[i], fb.uy[i]),
                (fa.uz[i], fb.uz[i]),
            ] {
                worst = worst.max((x - y).abs());
            }
        }
        println!(
            "checkpoint: 50+50 vs 100 steps, json {} bytes, worst field difference {worst:.3e}",
            json.len()
        );
        assert_eq!(resumed.step_index, direct.step_index);
        assert!(
            worst <= 1e-12,
            "resumed field differs from the direct run by {worst:.3e}"
        );

        // A checkpoint with one population missing is refused, not padded.
        let mut short = cp.clone();
        short.populations.pop();
        match LbmPoiseuilleStepper::from_checkpoint(&short) {
            Err(LbmError::BadCheckpoint(m)) => {
                println!("truncated checkpoint refused: {m}");
                assert!(m.contains("populations"));
            }
            _ => panic!("a truncated checkpoint must be refused"),
        }
        // A foreign schema is refused rather than reinterpreted.
        let mut other = cp.clone();
        other.schema = "something-else/9".to_string();
        assert!(matches!(
            LbmPoiseuilleStepper::from_checkpoint(&other),
            Err(LbmError::BadCheckpoint(_))
        ));
    }
}
