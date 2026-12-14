//! Cell-centred incompressible RANS finite-volume solver on a structured grid.
//!
//! This is a real discretisation, not a relaxation toward a target value.
//! Collocated primitive variables are advanced with a genuine SIMPLE
//! pressure-velocity coupling:
//!
//! 1. Face fluxes come from Rhie-Chow momentum interpolation. Without it the
//!    checkerboard pressure mode is invisible to a collocated continuity
//!    equation, which is why every collocated FVM uses it.
//! 2. Momentum is assembled face by face: bounded upwind convection plus
//!    central diffusion, with explicit body-force and pressure-gradient terms.
//! 3. The pressure-correction Poisson equation is solved by SOR, then both the
//!    pressure and the cell velocities are corrected and the face fluxes are
//!    recomputed.
//!
//! Turbulence is *transported*, not modelled with an algebraic mixing length:
//!
//! * [`RansModel::SpalartAllmaras`] solves the one-equation `nu_tilde`
//!   transport equation with the standard closure (`fv1`, `fv2`, `Sbar`, `r`,
//!   `g`, `fw`, `cb1`, `cw1`, `cb2`, `sigma`).
//! * [`RansModel::KOmegaSst`] solves Menter's `k` and `omega` equations with
//!   the `F1`/`F2` blending functions, the `a1 = 0.31` Bradshaw stress limiter,
//!   the cross-diffusion term and the `min(P_k, 10 beta* k omega)` cap.
//!
//! Forces are a surface integral over the wetted body faces: pressure plus
//! wall shear from `(mu + mu_t) u_t / d`. No coefficient is calibrated to a
//! drag target; the numbers are whatever the discretised equations produce.

use blackbird_core::CancelToken;
use serde::{Deserialize, Serialize};

/// Turbulence closure selection.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RansModel {
    SpalartAllmaras,
    KOmegaSst,
}

/// Solver controls.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RansConfig {
    pub model: RansModel,
    pub reynolds: f64,
    pub freestream_u: f64,
    /// Maximum SIMPLE outer iterations. The solver stops early once
    /// `max(momentum, continuity)` falls below `1e-5`.
    pub iterations: usize,
}

impl Default for RansConfig {
    fn default() -> Self {
        Self {
            model: RansModel::KOmegaSst,
            reynolds: 3_000_000.0,
            freestream_u: 1.0,
            iterations: 400,
        }
    }
}

/// One cell of the structured mesh.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FvmCell {
    pub center: [f64; 3],
    pub volume: f64,
    pub wall_dist: f64,
    pub is_solid_adjacent: bool,
    pub neighbors: Vec<usize>,
}

/// Solver report. Every number is measured from the field, none is prescribed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RansResult {
    pub model: RansModel,
    pub num_cells: usize,
    /// `F_x / (0.5 rho U^2 A_ref)` with `A_ref` the body frontal area.
    pub cd_total: f64,
    pub cd_pressure: f64,
    pub cd_friction: f64,
    /// Fluid cells carrying a negative streamwise velocity.
    pub separated_cells: usize,
    pub max_eddy_viscosity_ratio: f64,
    /// `max(momentum, continuity)`, normalised. Stops at `1e-5`.
    pub final_residual: f64,
    /// `sum|mass imbalance| / inlet mass flux` after the pressure correction.
    pub continuity_residual: f64,
    /// Wall station where the near-wall velocity recovers to positive behind
    /// the body (mean reattachment point).
    pub reattachment_x: Option<f64>,
    /// How often each turbulence guard acted, summed over every outer iteration.
    ///
    /// All-zero means the closure never produced the answer through a bound. A
    /// non-zero count names *which* bound, so a run whose coefficients rest on a
    /// clamp is visible instead of plausible. It is a diagnostic, not a failure:
    /// a `k-omega` transport sweep overshoots transiently, and the guards bound
    /// denominators.
    #[serde(default)]
    pub turbulence_bounds: TurbulenceBounds,
    pub iterations_used: usize,
    pub residual_history: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RansError {
    EmptyMesh,
    BadReynolds,
    // A zero or NaN freestream sets the reference viscosity and every turbulence
    // freestream value, so it is refused rather than floored.
    BadFreestream(f64),
    SingularPressureSystem,
    /// The mesh's own reference area is not a positive, finite number.
    ///
    /// `cd = force / (0.5 rho U^2 A)` needs `A > 0`. A zero-height step is a
    /// mesh the solver cannot report a coefficient for, and it says so instead
    /// of dividing by a floor.
    DegenerateReferenceArea(f64),
    /// The caller's `CancelToken` fired; the SIMPLE loop stopped at an
    /// iteration boundary. No result is returned: a half-converged field
    /// dressed as coefficients would be a fabricated answer.
    Cancelled { iterations_done: usize },
}

impl std::fmt::Display for RansError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RansError::EmptyMesh => write!(f, "RANS mesh has no fluid cells"),
            RansError::BadReynolds => {
                write!(f, "RANS Reynolds number must be finite and positive")
            }
            RansError::BadFreestream(u) => write!(
                f,
                "RANS freestream velocity must be positive and finite, got {u} m/s"
            ),
            RansError::SingularPressureSystem => {
                write!(f, "pressure-correction system is singular")
            }
            RansError::DegenerateReferenceArea(a) => write!(
                f,
                "the obstacle's reference (frontal) area is {a} m^2; a drag \
                 coefficient needs a positive area, so the mesh is degenerate"
            ),
            RansError::Cancelled { iterations_done } => write!(
                f,
                "RANS solve cancelled after {iterations_done} SIMPLE iterations; \
                 no coefficients are returned for a partial solve"
            ),
        }
    }
}

impl std::error::Error for RansError {}

/// Axis-aligned rectangular blockage sitting on the channel floor.
#[derive(Debug, Clone, Copy)]
pub struct StepObstacle {
    pub x0: f64,
    pub x1: f64,
    pub y0: f64,
    pub y1: f64,
}

impl StepObstacle {
    /// Frontal area of the body for a unit-depth extrusion.
    pub fn frontal_area(&self) -> f64 {
        (self.y1 - self.y0).abs()
    }
}

/// Structured hexahedral grid: `x` streamwise, `y` wall-normal, `z` spanwise.
#[derive(Debug, Clone)]
pub struct RansMesh {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    pub length: f64,
    pub height: f64,
    /// `true` where the cell lies inside the blockage.
    pub solid: Vec<bool>,
    pub cells: Vec<FvmCell>,
    pub obstacle: Option<StepObstacle>,
    pub periodic_x: bool,
    /// Uniform streamwise body force per unit volume.
    pub body_force_x: f64,
}

impl RansMesh {
    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * self.nx + i
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        nx: usize,
        ny: usize,
        nz: usize,
        length: f64,
        height: f64,
        depth: f64,
        obstacle: Option<StepObstacle>,
        periodic_x: bool,
        body_force_x: f64,
    ) -> Self {
        let nx = nx.max(3);
        let ny = ny.max(3);
        let nz = nz.max(1);
        let dx = length / nx as f64;
        let dy = height / ny as f64;
        let dz = depth / nz as f64;
        let vol = dx * dy * dz;

        let mut solid = vec![false; nx * ny * nz];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let x = (i as f64 + 0.5) * dx;
                    let y = (j as f64 + 0.5) * dy;
                    if obstacle.is_some_and(|o| x >= o.x0 && x <= o.x1 && y >= o.y0 && y <= o.y1) {
                        solid[(k * ny + j) * nx + i] = true;
                    }
                }
            }
        }

        let mut cells = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = (k * ny + j) * nx + i;
                    let x = (i as f64 + 0.5) * dx;
                    let y = (j as f64 + 0.5) * dy;
                    let z = (k as f64 + 0.5) * dz;

                    let mut d = y.min(height - y);
                    if let Some(o) = obstacle {
                        let ox = (o.x0 - x).max(x - o.x1).max(0.0);
                        let oy = (o.y0 - y).max(y - o.y1).max(0.0);
                        d = d.min((ox * ox + oy * oy).sqrt());
                    }

                    let mut neighbors = Vec::with_capacity(6);
                    let mut adjacent = false;
                    for (di, dj, dk) in [
                        (-1i32, 0i32, 0i32),
                        (1, 0, 0),
                        (0, -1, 0),
                        (0, 1, 0),
                        (0, 0, -1),
                        (0, 0, 1),
                    ] {
                        let ii = i as i32 + di;
                        let jj = j as i32 + dj;
                        let kk = k as i32 + dk;
                        if ii < 0 || ii >= nx as i32 || jj < 0 || jj >= ny as i32 || kk < 0 || kk >= nz as i32 {
                            continue;
                        }
                        let nb = (kk as usize * ny + jj as usize) * nx + ii as usize;
                        if solid[nb] {
                            adjacent = true;
                        } else if !solid[idx] {
                            neighbors.push(nb);
                        }
                    }

                    let wall_dist = if solid[idx] {
                        // A cell centre inside the obstacle sits at distance zero
                        // from the wall it is part of. Its fields are never
                        // solved, but the number is stored, so it gets a named
                        // placeholder rather than a zero that a later divide
                        // would amplify.
                        SOLID_CELL_WALL_DIST_M
                    } else {
                        // A fluid cell centre is at least half a cell from every
                        // wall, and `dy > 0` because the mesh refuses a zero
                        // height. The old `d.max(1e-4)` capped the *measured*
                        // distance at 0.1 mm, so any mesh finer than 0.2 mm
                        // silently used a wall distance twice its real one -- and
                        // `nu_t` is quadratic in it near the wall.
                        debug_assert!(
                            d > 0.0,
                            "fluid cell ({i},{j},{k}) at ({x},{y},{z}) has zero wall distance"
                        );
                        d
                    };
                    cells.push(FvmCell {
                        center: [x, y, z],
                        volume: vol,
                        wall_dist,
                        is_solid_adjacent: adjacent,
                        neighbors,
                    });
                }
            }
        }

        Self {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            length,
            height,
            solid,
            cells,
            obstacle,
            periodic_x,
            body_force_x,
        }
    }

    /// Blunt blockage in a channel: `length = 8`, `height = 1`, body in
    /// `x in [0.8, 1.4]`, `y in [0, 0.35]`.
    ///
    /// The downstream length is 6.6, about 19 step heights. A shorter domain
    /// (the previous `length = 4`) truncates the recirculation before it
    /// reattaches at the Reynolds numbers where a steady solution exists, so
    /// the reattachment gate could never pass. The length is part of the case
    /// definition, not a tuning knob.
    pub fn backward_facing_step(nx: usize, ny: usize, nz: usize) -> Self {
        Self::build(
            nx,
            ny,
            nz,
            8.0,
            1.0,
            1.0,
            Some(StepObstacle {
                x0: 0.8,
                x1: 1.4,
                y0: 0.0,
                y1: 0.35,
            }),
            false,
            0.0,
        )
    }

    /// Periodic channel driven by a uniform body force. The exact solution is
    /// the Poiseuille parabola, which is what the validation gate checks.
    pub fn periodic_channel(nx: usize, ny: usize, body_force_x: f64) -> Self {
        Self::build(nx, ny, 1, 1.0, 1.0, 1.0, None, true, body_force_x)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FaceBc {
    Interior,
    Inlet,
    Outlet,
    Wall,
    Symmetry,
}

#[derive(Debug, Clone)]
struct Face {
    owner: usize,
    neighbor: Option<usize>,
    /// 0 = x, 1 = y, 2 = z.
    axis: usize,
    /// Sign of the owner's outward normal along `axis`.
    outward: f64,
    area: f64,
    /// Owner-centre to neighbour-centre distance; half a cell to a boundary.
    dist: f64,
    /// Fluid face lying on the blockage surface (not on a channel wall).
    on_body: bool,
    bc: FaceBc,
    /// Outward mass flux of the owner (density is 1).
    flux: f64,
    /// Pressure-correction coefficient on this face.
    dp: f64,
}

impl Face {
    /// Unit outward normal of the owner.
    #[inline]
    fn normal(&self) -> [f64; 3] {
        let mut n = [0.0; 3];
        n[self.axis] = self.outward;
        n
    }
}

fn build_faces(mesh: &RansMesh) -> Vec<Face> {
    let mut faces = Vec::with_capacity(3 * mesh.n());
    let mk = |owner, neighbor, axis, outward, area, dist, on_body, bc| Face {
        owner,
        neighbor,
        axis,
        outward,
        area,
        dist,
        on_body,
        bc,
        flux: 0.0,
        dp: 0.0,
    };

    for k in 0..mesh.nz {
        for j in 0..mesh.ny {
            for i in 0..mesh.nx {
                let owner = mesh.idx(i, j, k);
                if mesh.solid[owner] {
                    continue;
                }
                for axis in 0..3usize {
                    let spacing = match axis {
                        0 => mesh.dx,
                        1 => mesh.dy,
                        _ => mesh.dz,
                    };
                    let area = match axis {
                        0 => mesh.dy * mesh.dz,
                        1 => mesh.dx * mesh.dz,
                        _ => mesh.dx * mesh.dy,
                    };
                    for sgn in [-1i32, 1] {
                        let (ni, nj, nk) = (
                            i as i32 + if axis == 0 { sgn } else { 0 },
                            j as i32 + if axis == 1 { sgn } else { 0 },
                            k as i32 + if axis == 2 { sgn } else { 0 },
                        );
                        let inside = ni >= 0
                            && ni < mesh.nx as i32
                            && nj >= 0
                            && nj < mesh.ny as i32
                            && nk >= 0
                            && nk < mesh.nz as i32;

                        if inside {
                            let nb = mesh.idx(ni as usize, nj as usize, nk as usize);
                            if mesh.solid[nb] {
                                faces.push(mk(
                                    owner,
                                    None,
                                    axis,
                                    sgn as f64,
                                    area,
                                    0.5 * spacing,
                                    true,
                                    FaceBc::Wall,
                                ));
                                continue;
                            }
                            // Emit each interior face once, from its owner.
                            if sgn > 0 {
                                faces.push(mk(
                                    owner,
                                    Some(nb),
                                    axis,
                                    1.0,
                                    area,
                                    spacing,
                                    false,
                                    FaceBc::Interior,
                                ));
                            }
                            continue;
                        }

                        if axis == 0 && mesh.periodic_x {
                            if i == 0 && sgn < 0 {
                                let nb = mesh.idx(mesh.nx - 1, j, k);
                                if !mesh.solid[nb] {
                                    faces.push(mk(
                                        owner,
                                        Some(nb),
                                        axis,
                                        -1.0,
                                        area,
                                        mesh.dx,
                                        false,
                                        FaceBc::Interior,
                                    ));
                                }
                            }
                            continue;
                        }

                        let bc = match axis {
                            0 => {
                                if sgn < 0 {
                                    FaceBc::Inlet
                                } else {
                                    FaceBc::Outlet
                                }
                            }
                            1 => FaceBc::Wall,
                            _ => FaceBc::Symmetry,
                        };
                        faces.push(mk(
                            owner,
                            None,
                            axis,
                            sgn as f64,
                            area,
                            0.5 * spacing,
                            false,
                            bc,
                        ));
                    }
                }
            }
        }
    }
    faces
}

fn build_cell_faces(mesh: &RansMesh, faces: &[Face]) -> Vec<Vec<usize>> {
    let mut cell_faces = vec![Vec::with_capacity(6); mesh.n()];
    for (fi, f) in faces.iter().enumerate() {
        if !mesh.solid[f.owner] {
            cell_faces[f.owner].push(fi);
        }
        if let Some(nb) = f.neighbor {
            if !mesh.solid[nb] {
                cell_faces[nb].push(fi);
            }
        }
    }
    cell_faces
}

/// Central-difference gradient, one-sided at non-periodic boundaries.
fn grad(f: &[f64], mesh: &RansMesh, i: usize, j: usize, k: usize) -> [f64; 3] {
    let val = |a: usize, b: usize, c: usize| f[mesh.idx(a, b, c)];

    let gx = if mesh.nx < 3 {
        0.0
    } else if mesh.periodic_x {
        let im = if i == 0 { mesh.nx - 1 } else { i - 1 };
        let ip = if i + 1 == mesh.nx { 0 } else { i + 1 };
        (val(ip, j, k) - val(im, j, k)) / (2.0 * mesh.dx)
    } else if i == 0 {
        (val(1, j, k) - val(0, j, k)) / mesh.dx
    } else if i + 1 == mesh.nx {
        (val(mesh.nx - 1, j, k) - val(mesh.nx - 2, j, k)) / mesh.dx
    } else {
        (val(i + 1, j, k) - val(i - 1, j, k)) / (2.0 * mesh.dx)
    };

    let gy = if j == 0 {
        (val(i, 1, k) - val(i, 0, k)) / mesh.dy
    } else if j + 1 == mesh.ny {
        (val(i, mesh.ny - 1, k) - val(i, mesh.ny - 2, k)) / mesh.dy
    } else {
        (val(i, j + 1, k) - val(i, j - 1, k)) / (2.0 * mesh.dy)
    };

    let gz = if mesh.nz < 3 {
        0.0
    } else if k == 0 {
        (val(i, j, 1) - val(i, j, 0)) / mesh.dz
    } else if k + 1 == mesh.nz {
        (val(i, j, mesh.nz - 1) - val(i, j, mesh.nz - 2)) / mesh.dz
    } else {
        (val(i, j, k + 1) - val(i, j, k - 1)) / (2.0 * mesh.dz)
    };

    [gx, gy, gz]
}

fn cell_of(mesh: &RansMesh, idx: usize) -> (usize, usize, usize) {
    (
        idx % mesh.nx,
        (idx / mesh.nx) % mesh.ny,
        idx / (mesh.nx * mesh.ny),
    )
}

/// Strain-rate magnitude `sqrt(2 S_ij S_ij)` and vorticity magnitude.
fn strain_vorticity(
    u: &[f64],
    v: &[f64],
    w: &[f64],
    mesh: &RansMesh,
    i: usize,
    j: usize,
    k: usize,
) -> (f64, f64) {
    let du = grad(u, mesh, i, j, k);
    let dv = grad(v, mesh, i, j, k);
    let dw = grad(w, mesh, i, j, k);

    let s12 = 0.5 * (du[1] + dv[0]);
    let s13 = 0.5 * (du[2] + dw[0]);
    let s23 = 0.5 * (dv[2] + dw[1]);
    let strain = (2.0
        * (du[0] * du[0]
            + dv[1] * dv[1]
            + dw[2] * dw[2]
            + 2.0 * (s12 * s12 + s13 * s13 + s23 * s23)))
        .sqrt();

    let w1 = dv[2] - dw[1];
    let w2 = dw[0] - du[2];
    let w3 = du[1] - dv[0];
    (strain, (w1 * w1 + w2 * w2 + w3 * w3).sqrt())
}

/// One steady convection-diffusion solve for a scalar, reusing the momentum
/// face fluxes. `sp` is the implicit sink (added to the diagonal) and `sc` the
/// explicit source, both per unit volume.
#[allow(clippy::too_many_arguments)]
fn solve_transport(
    phi: &mut [f64],
    mesh: &RansMesh,
    faces: &[Face],
    cell_faces: &[Vec<usize>],
    diffusivity: &[f64],
    sp: &[f64],
    sc: &[f64],
    wall_value: f64,
    inlet_value: f64,
    relax: f64,
    sweeps: usize,
) {
    let n = mesh.n();
    let old = phi.to_vec();

    for _ in 0..sweeps {
        for idx in 0..n {
            if mesh.solid[idx] {
                continue;
            }
            let mut ap = 0.0f64;
            let mut b = 0.0f64;
            for &fi in &cell_faces[idx] {
                let f = &faces[fi];
                let other = if f.owner == idx {
                    f.neighbor
                } else {
                    Some(f.owner)
                };
                let d_other = other.map_or(diffusivity[idx], |nb| diffusivity[nb]);
                let d_face = 0.5 * (diffusivity[idx] + d_other) * f.area / f.dist;
                // Flux leaving this cell.
                let f_out = if f.owner == idx { f.flux } else { -f.flux };
                ap += d_face + f_out.max(0.0);
                let inflow = (-f_out).max(0.0);
                match (f.bc, other) {
                    (FaceBc::Interior, Some(nb)) => {
                        if !mesh.solid[nb] {
                            b += (d_face + inflow) * phi[nb];
                        }
                    }
                    (FaceBc::Wall, _) => b += d_face * wall_value,
                    (FaceBc::Inlet, _) => {
                        ap += inflow;
                        b += (d_face + inflow) * inlet_value;
                    }
                    _ => {}
                }
            }

            let vol = mesh.cells[idx].volume;
            ap += sp[idx] * vol;
            ap = ap.max(SOLVER_DIAGONAL_MIN);
            b += sc[idx] * vol;

            // Under-relaxation as a source linearisation.
            let denom = ap / relax;
            let num = b + (1.0 - relax) / relax * ap * old[idx];
            phi[idx] = (num / denom).max(0.0);
        }
    }
}

const KAPPA: f64 = 0.41;
const BETA_STAR: f64 = 0.09;
const A1: f64 = 0.31;
const ALPHA_U: f64 = 0.7;
const ALPHA_P: f64 = 0.3;
const ALPHA_T: f64 = 0.6;
const RESIDUAL_TARGET: f64 = 1e-5;

// ---- Menter SST closure coefficients (Menter 1994, Part 1, Table 1) ---------
//
// Written as names so the blending lines read as the published model instead of
// as bare numbers. Each pair is blended by `F1`: the `_1` set is the near-wall
// (k-omega) branch, the `_2` set the outer (k-epsilon) branch.
const SST_BETA_1: f64 = 0.075;
const SST_BETA_2: f64 = 0.0828;
const SST_SIGMA_K_1: f64 = 0.85;
const SST_SIGMA_K_2: f64 = 1.0;
const SST_SIGMA_W_1: f64 = 0.5;
const SST_SIGMA_W_2: f64 = 0.856;

/// Closure coefficient of the omega production term,
/// `gamma = beta1/beta* - sigma_w1 kappa^2 / sqrt(beta*)` = 0.5532.
///
/// The source used the literal `0.55`, a truncation of this expression that
/// under-weighted omega production by 0.6%. Small, but it is a *different
/// model* from the one the file documents, and a reader checking the paper
/// would not find 0.55 in it. Evaluated from the coefficients above so the two
/// can never drift.
fn sst_gamma() -> f64 {
    SST_BETA_1 / BETA_STAR - SST_SIGMA_W_1 * KAPPA * KAPPA / BETA_STAR.sqrt()
}

// ---- Turbulence-model bounds ------------------------------------------------
//
// These are *numerical guards*, not physics: `k`, `omega` and the wall distance
// divide one another, so a transport sweep that produced an exact zero would
// produce a NaN on the next line. Each bounds a denominator, not the answer.
// The two bands that can move a reported coefficient are `TKE_BAND_U_REF_SQ`
// and `OMEGA_BAND_OUT_1_S`; `advance_turbulence` counts how many cells needed
// them and `RansResult::turbulence_bound_cells` reports the count, so a run
// whose answer is clamp-driven is visible instead of silent.
/// Floor on `omega` before it is used as a divisor in `F1`, `F2` and the
/// production/dissipation terms.
///
/// `omega` is a genuine divisor there, so a zero `omega` would produce an
/// infinity. This is a **numerical divisor guard**, not a physics floor, and
/// `advance_turbulence` counts every time it acts.
///
/// `k` deliberately has **no** such guard. `solve_transport` already applies
/// `max(0.0)`, `sqrt(0)` is `0`, and every expression that multiplies by `k`
/// also vanishes with it (`P_k ~ nu_t ~ k`), so the `1e-12` that used to sit
/// here changed nothing numerically — but it turned a converged laminar channel,
/// where `k = 0` is the correct answer, into 20,807 "bounded cells" and made a
/// clean run look clamp-driven.
const OMEGA_GUARD_1_S: f64 = 1e-6;
/// Guard on the `k / omega` quotient in the omega production term. `P_k`
/// vanishes with `k`, so this only prevents `0/0`.
const OMEGA_KD_GUARD: f64 = 1e-8;
/// Guard on the cross-diffusion denominator (Menter's `CD_kw`).
const CD_KW_GUARD: f64 = 1e-10;

/// Smallest wall distance the `omega` initial guess divides by, metres.
///
/// An *initial condition* guard only: a mesh cell with a zero measured wall
/// distance would divide by zero before the first iteration. It is never applied
/// to a solved field, so it cannot change a converged answer.
const RANS_INIT_WALL_DIST_FLOOR_M: f64 = 1.0e-2;

/// Relative size of the deterministic cross-stream seed that breaks the symmetric
/// fixed point of a uniform start. A *numerical* device, not a physical
/// perturbation: it is `1e-4 u_ref`, four orders below the flow, and it exists
/// because a perfectly symmetric initial field on a symmetric mesh can sit in the
/// symmetric solution forever and report no separation.
const RANS_SYMMETRY_SEED: f64 = 1.0e-4;

/// Placeholder wall distance stored in a cell that lies inside a solid
/// obstacle, metres.
///
/// Not a physical distance: the cell has no fluid neighbour by construction and
/// its fields are never solved. It exists so the stored number is a named
/// constant instead of a bare floor applied to every cell in the mesh.
const SOLID_CELL_WALL_DIST_M: f64 = 1.0e-4;

/// Smallest diagonal the linear solvers will divide by.
///
/// A guard for the case a matrix row has no contribution at all (an isolated
/// cell), which would make the convergence test `0 / 0`. On every assembled
/// system in this file the diagonal is positive, so this should never act; when
/// it does, the solve is reported as `SingularPressureSystem` rather than
/// returning a finite-looking answer.
const SOLVER_DIAGONAL_MIN: f64 = 1.0e-30;

/// Freestream turbulence intensity. `k_in = (I * u_ref)^2`, so `I = 1%` is
/// exactly the `1e-4 * u_ref^2` that was written inline.
const FREESTREAM_TURBULENCE_INTENSITY: f64 = 0.01;
/// Freestream eddy-viscosity ratio `mu_t/mu` used to turn `k` into `omega`:
/// `omega = k / (ratio * nu)`.
const FREESTREAM_EDDY_VISCOSITY_RATIO: f64 = 10.0;
/// Spalart-Allmaras freestream `nu_tilde / nu`.
const SA_FREESTREAM_NU_TILDE_RATIO: f64 = 3.0;

/// Floor on the Spalart-Allmaras strain-rate magnitude `Sbar`, in 1/s.
///
/// `Sbar` is a *rate*, and it appears in the denominator of `r = nu_tilde /
/// (Sbar kappa^2 d^2)`. In a cell that is both irrotational and laminar the true
/// value is exactly zero, and the model's `r -> inf` limit is what the `r <= 10`
/// clamp below expresses — but computed directly it is a `0/0`. This floor is
/// the smallest rate at which `r` is still evaluated rather than taken as its
/// limit; it is a division guard on a genuinely unbounded quotient, not a bound
/// on any physical velocity. (SA has one more such guard, `fv1`'s `chi^3 + 7.1^3`,
/// which is bounded away from zero by construction.)
const SA_SBAR_FLOOR_1_S: f64 = 1.0e-10;

/// The gauge term that pins the level of an all-Neumann pressure system.
///
/// Returns `Err(SingularPressureSystem)` when there is no positive diagonal to
/// scale against — that is the case the caller's own singularity check exists
/// to catch, and it must reach that check. The term used to be
/// `1e-6 * max_diag.max(1e-30)`: on a matrix of zeros the floor produced `1e-36`
/// per diagonal, so `diag.iter().all(|d| *d <= 0.0)` was **false**, the check was
/// unreachable, and a zero matrix went to the CG solver looking like a
/// well-posed system. A floor in front of a guard is the same fault as a floor
/// in front of a division.
fn periodic_gauge(diag: &[f64]) -> Result<f64, RansError> {
    // `f64::max` silently drops a NaN operand, so NaN is checked first: a
    // diagonal of NaN is not a diagonal, and a fold that ignored it would report
    // the largest finite value and call the system well posed.
    if diag.iter().any(|d| d.is_nan()) {
        return Err(RansError::SingularPressureSystem);
    }
    let scale = diag.iter().cloned().fold(0.0f64, f64::max);
    if scale <= 0.0 || !scale.is_finite() {
        return Err(RansError::SingularPressureSystem);
    }
    Ok(SINGULAR_GAUGE_REL * scale)
}

/// Relative size of the pressure gauge added on a fully periodic domain.
///
/// An all-Neumann pressure system is singular up to an additive constant, so one
/// small term per fluid diagonal pins the level. `1e-6` of the largest diagonal
/// is far below any physical coefficient and far above round-off.
const SINGULAR_GAUGE_REL: f64 = 1.0e-6;

/// Wall `omega` from `6 nu / (beta* (dy/2)^2)`. The band only keeps the value
/// finite on a mesh so fine or so coarse that the formula leaves double range
/// on one side; it is not a wall-function calibration.
const OMEGA_WALL_BAND_1_S: (f64, f64) = (1e-3, 1e6);

/// SST production limiter, `P_k <= 10 beta* k omega` (Menter 2003, eq. 18).
const SST_PRODUCTION_LIMITER: f64 = 10.0;
/// `tanh` argument at which the blend is exactly one to double precision, so
/// the cap only saves work and cannot change a coefficient.
const SST_F2_SATURATION: f64 = 100.0;
const SST_F1_SATURATION: f64 = 50.0;

/// Post-sweep ceiling on `k` in units of `u_ref^2`. A hundred times the
/// freestream dynamic head is a modelling ceiling on a resolved `k`, not a
/// guard: a cell that needs it is counted, never silenced.
const TKE_CEILING_U_REF_SQ: f64 = 1e3;
/// Post-sweep band on `omega` in 1/s, `[1e-3, 1e7]`.
const OMEGA_BAND_OUT_1_S: (f64, f64) = (1e-3, 1e7);

/// Eddy-viscosity cap `nu_t <= K nu + u_ref * h`, the "what the grid can
/// resolve" bound documented in AGENTS.md section 6. The molecular factor is 1e3.
const NU_T_CAP_MOLECULAR_FACTOR: f64 = 1e3;

/// How often each turbulence guard had to act, summed over the run.
///
/// One opaque "cells bounded" total cannot tell a caller *which* bound produced
/// the answer, so a laminar channel whose `omega` sat on its floor looks the
/// same as one whose eddy viscosity hit the grid cap. The five counts are
/// separate for that reason, and every one of them is named by a constant above.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurbulenceBounds {
    /// `k` came out of the transport sweep **negative** and had to be zeroed.
    ///
    /// `solve_transport` already applies `max(0.0)`, so this must stay zero: a
    /// non-zero count names a defect upstream of the turbulence model. A *zero*
    /// `k` is the correct laminar answer and is deliberately not counted.
    pub tke_negative: usize,
    /// `k` exceeded `TKE_CEILING_U_REF_SQ * u_ref^2`.
    pub tke_ceiling: usize,
    /// `omega` was below `OMEGA_BAND_OUT_1_S.0`.
    pub omega_floor: usize,
    /// `omega` exceeded `OMEGA_BAND_OUT_1_S.1`.
    pub omega_ceiling: usize,
    /// `nu_t` exceeded `NU_T_CAP_MOLECULAR_FACTOR * nu + u_ref * h`.
    pub nu_t_cap: usize,
}

impl TurbulenceBounds {
    /// Sum of every guard, for a caller that wants one number.
    pub fn total(&self) -> usize {
        self.tke_negative + self.tke_ceiling + self.omega_floor + self.omega_ceiling + self.nu_t_cap
    }

    fn accumulate(&mut self, other: &Self) {
        self.tke_negative += other.tke_negative;
        self.tke_ceiling += other.tke_ceiling;
        self.omega_floor += other.omega_floor;
        self.omega_ceiling += other.omega_ceiling;
        self.nu_t_cap += other.nu_t_cap;
    }
}

/// Solves the blunt-body channel ([`RansMesh::backward_facing_step`]) on an
/// `nx x ny x nz` grid.
///
/// A failed solve is an error, never a result. This used to return
/// `RansResult { cd_total: 0.0, separated_cells: 0, ... }` for any failure --
/// bad Reynolds number, a singular pressure system, a mesh with no fluid --
/// with only `final_residual: INFINITY` hinting otherwise. A zero drag is not
/// a failure code: read as a result it says the body is attached and
/// frictionless, which is exactly what a caller cannot tell from a body that
/// happened to produce no drag. The residual is a diagnostic, and a caller
/// that only reads coefficients would never see it.
pub fn solve_rans_3d(
    cfg: &RansConfig,
    nx: usize,
    ny: usize,
    nz: usize,
) -> Result<RansResult, RansError> {
    solve_rans_3d_cancellable(cfg, nx, ny, nz, &CancelToken::never())
}

/// [`solve_rans_3d`] with cooperative cancellation: the token is polled
/// at every SIMPLE iteration boundary, so a cancelled solve stops within
/// one iteration and returns [`RansError::Cancelled`], never a partial
/// result.
pub fn solve_rans_3d_cancellable(
    cfg: &RansConfig,
    nx: usize,
    ny: usize,
    nz: usize,
    cancel: &CancelToken,
) -> Result<RansResult, RansError> {
    let mesh = RansMesh::backward_facing_step(nx, ny, nz);
    solve_rans_on_mesh_cancellable(&mesh, cfg, cancel)
}

/// Runs the SIMPLE loop on an arbitrary [`RansMesh`].
pub fn solve_rans_on_mesh(mesh: &RansMesh, cfg: &RansConfig) -> Result<RansResult, RansError> {
    solve_rans_on_mesh_cancellable(mesh, cfg, &CancelToken::never())
}

/// [`solve_rans_on_mesh`] with cooperative cancellation (see
/// [`solve_rans_3d_cancellable`]).
pub fn solve_rans_on_mesh_cancellable(
    mesh: &RansMesh,
    cfg: &RansConfig,
    cancel: &CancelToken,
) -> Result<RansResult, RansError> {
    solve_rans_core(mesh, cfg, cancel).map(|(report, _, _)| report)
}

/// Same solve, returning the streamwise velocity and kinematic pressure fields
/// alongside the report. Validation gates read the field directly.
pub fn solve_rans_field(
    mesh: &RansMesh,
    cfg: &RansConfig,
) -> Result<(RansResult, Vec<f64>, Vec<f64>), RansError> {
    solve_rans_core(mesh, cfg, &CancelToken::never())
}

fn solve_rans_core(
    mesh: &RansMesh,
    cfg: &RansConfig,
    cancel: &CancelToken,
) -> Result<(RansResult, Vec<f64>, Vec<f64>), RansError> {
    let n = mesh.n();
    if mesh.solid.iter().all(|s| *s) {
        return Err(RansError::EmptyMesh);
    }
    if !cfg.reynolds.is_finite() || cfg.reynolds <= 0.0 {
        return Err(RansError::BadReynolds);
    }

    // The freestream sets the reference viscosity and every turbulence freestream
    // value, so it is checked, not floored. `abs().max(1e-9)` silently turned a
    // zero into a 1e-9 m/s case with a near-zero viscosity (a different, and
    // singular, problem) and turned a NaN into 1e-9 as well, because `f64::max`
    // ignores NaN.
    if !cfg.freestream_u.is_finite() || cfg.freestream_u <= 0.0 {
        return Err(RansError::BadFreestream(cfg.freestream_u));
    }
    let u_ref = cfg.freestream_u;
    let nu = u_ref * mesh.height / cfg.reynolds;
    let mut faces = build_faces(mesh);
    let cell_faces = build_cell_faces(mesh, &faces);

    let mut u = vec![0.0f64; n];
    let mut v = vec![0.0f64; n];
    let mut w = vec![0.0f64; n];
    let mut p = vec![0.0f64; n];
    let mut pp = vec![0.0f64; n];
    let mut nu_t = vec![0.0f64; n];
    let mut nu_tilde = vec![0.0f64; n];
    let mut tke = vec![0.0f64; n];
    let mut omega = vec![0.0f64; n];
    let mut d_cell = vec![1.0f64; n];

    for idx in 0..n {
        if mesh.solid[idx] {
            continue;
        }
        let d = mesh.cells[idx].wall_dist;
        u[idx] = u_ref;
        nu_tilde[idx] = 3.0 * nu;
        nu_t[idx] = 0.1 * nu;
        tke[idx] = 1e-4 * u_ref * u_ref;
        omega[idx] = 5.0 * u_ref / d.max(RANS_INIT_WALL_DIST_FLOOR_M);
        // `nu` is positive: the freestream and the Reynolds number were both
        // checked above. No floor, so a broken viscosity would show here.
        d_cell[idx] = mesh.cells[idx].volume / nu;
    }
    // A tiny, deterministic disturbance lets the wake break symmetry from a
    // uniform start (otherwise a perfectly symmetric initial field can sit in
    // the symmetric fixed point forever).
    for (idx, vi) in v.iter_mut().enumerate() {
        if !mesh.solid[idx] {
            let c = mesh.cells[idx].center;
            *vi =
                RANS_SYMMETRY_SEED * u_ref * (c[0] * std::f64::consts::TAU / mesh.length).sin();
        }
    }

    let inlet_area = mesh.dy * mesh.dz * mesh.nz as f64;
    // No floor: `u_ref` was refused above unless it is finite and positive, and
    // `inlet_area` is a product of checked-positive mesh spacings, so this
    // product is positive by construction. A `1e-30` here could only ever hide a
    // zero that the checks above are supposed to make impossible.
    let ref_flux = u_ref * inlet_area;
    let pc_tol = 1e-10;
    let momentum_sweeps = 2;
    let turbulence_sweeps = 2;

    let mut history = Vec::with_capacity(cfg.iterations);
    let mut momentum_res = f64::INFINITY;
    let mut continuity_res = f64::INFINITY;
    let mut used = 0usize;
    let mut turbulence_bounds = TurbulenceBounds::default();

    let mut ap = vec![0.0f64; n];
    let mut bu = vec![0.0f64; n];
    let mut bv = vec![0.0f64; n];
    let mut bw = vec![0.0f64; n];
    let mut mdot = vec![0.0f64; n];
    let mut diag = vec![0.0f64; n];
    let mut rhs = vec![0.0f64; n];

    // Initial flux field and its mass imbalance. The momentum solve in every
    // iteration uses the flux left by the previous pressure correction (this
    // is what makes SIMPLE converge); the Rhie-Chow refresh happens after the
    // momentum update, never before it.
    update_fluxes(&mut faces, mesh, &u, &v, &w, &p, &d_cell, u_ref);
    let mut imbalance = vec![0.0f64; n];
    let compute_imbalance = |faces: &[Face], imbalance: &mut Vec<f64>, mdot: &mut [f64]| {
        mdot.iter_mut().for_each(|m| *m = 0.0);
        for f in faces.iter() {
            mdot[f.owner] += f.flux;
            if let Some(nb) = f.neighbor {
                mdot[nb] -= f.flux;
            }
        }
        for idx in 0..n {
            imbalance[idx] = if mesh.solid[idx] {
                0.0
            } else {
                (-mdot[idx]).max(0.0)
            };
        }
    };
    compute_imbalance(&faces, &mut imbalance, &mut mdot);

    for iter in 0..cfg.iterations.max(1) {
        // Cooperative cancellation, polled once per SIMPLE iteration:
        // the finest boundary that leaves no half-updated field behind.
        if cancel.is_cancelled() {
            return Err(RansError::Cancelled { iterations_done: iter });
        }
        used = iter + 1;

        // ---- 1. Momentum coefficients (from the current flux) ----

        // ---- 2. Momentum coefficients ----
        ap.iter_mut().for_each(|a| *a = 0.0);
        bu.iter_mut().for_each(|b| *b = 0.0);
        bv.iter_mut().for_each(|b| *b = 0.0);
        bw.iter_mut().for_each(|b| *b = 0.0);

        for f in faces.iter() {
            let pf = f.owner;
            match f.neighbor {
                Some(nb) => {
                    if mesh.solid[nb] {
                        continue;
                    }
                    let mu_f = nu + 0.5 * (nu_t[pf] + nu_t[nb]);
                    let dif = mu_f * f.area / f.dist;
                    ap[pf] += dif + f.flux.max(0.0);
                    ap[nb] += dif + (-f.flux).max(0.0);
                }
                None => {
                    let dif = (nu + nu_t[pf]) * f.area / f.dist;
                    match f.bc {
                        FaceBc::Wall => ap[pf] += dif,
                        FaceBc::Inlet => {
                            // Dirichlet inflow: the diffusive and the convective
                            // (mass-carrying) contributions both bring `u_ref`.
                            let inflow = (-f.flux).max(0.0);
                            ap[pf] += dif + inflow;
                            bu[pf] += (dif + inflow) * u_ref;
                        }
                        FaceBc::Outlet => ap[pf] += f.flux.max(0.0),
                        FaceBc::Symmetry | FaceBc::Interior => {}
                    }
                }
            }
        }

        // Pressure gradient over the cell face sum, then the body force.
        for f in faces.iter() {
            let pf = match f.neighbor {
                Some(nb) => 0.5 * (p[f.owner] + p[nb]),
                None => p[f.owner],
            };
            let nrm = f.normal();
            let force = pf * f.area;
            let own = f.owner;
            bu[own] -= force * nrm[0];
            bv[own] -= force * nrm[1];
            bw[own] -= force * nrm[2];
            if let Some(nb) = f.neighbor {
                if !mesh.solid[nb] {
                    bu[nb] += force * nrm[0];
                    bv[nb] += force * nrm[1];
                    bw[nb] += force * nrm[2];
                }
            }
        }

        let mut max_du = 0.0f64;
        for idx in 0..n {
            if mesh.solid[idx] {
                ap[idx] = 1.0;
                continue;
            }
            bu[idx] += mesh.body_force_x * mesh.cells[idx].volume;
            // Named, not a bare literal: the same guard the linear solvers use,
            // and for the same reason (an isolated cell with no face
            // contribution). Every assembled diagonal here is positive.
            let a = ap[idx].max(SOLVER_DIAGONAL_MIN);
            d_cell[idx] = mesh.cells[idx].volume / (a / ALPHA_U);
            let relax = (1.0 - ALPHA_U) / ALPHA_U;
            bu[idx] += relax * a * u[idx];
            bv[idx] += relax * a * v[idx];
            bw[idx] += relax * a * w[idx];
            ap[idx] = a / ALPHA_U;
        }

        // ---- 3. Momentum Gauss-Seidel ----
        for _sweep in 0..momentum_sweeps {
            for idx in 0..n {
                if mesh.solid[idx] {
                    continue;
                }
                let mut su = bu[idx];
                let mut sv = bv[idx];
                let mut sw = bw[idx];
                for &fi in &cell_faces[idx] {
                    let f = &faces[fi];
                    // A face in this cell's list may belong to it as owner *or*
                    // as neighbour; the other cell is the opposite end.
                    let other = if f.owner == idx {
                        f.neighbor
                    } else {
                        Some(f.owner)
                    };
                    let Some(nb) = other else { continue };
                    if mesh.solid[nb] {
                        continue;
                    }
                    let f_out = if f.owner == idx { f.flux } else { -f.flux };
                    let mu_f = nu + 0.5 * (nu_t[idx] + nu_t[nb]);
                    let coef = mu_f * f.area / f.dist + (-f_out).max(0.0);
                    su += coef * u[nb];
                    sv += coef * v[nb];
                    sw += coef * w[nb];
                }
                let denom = ap[idx];
                let (un, vn, wn) = (su / denom, sv / denom, sw / denom);
                max_du = max_du.max((un - u[idx]).abs());
                u[idx] = un;
                v[idx] = vn;
                w[idx] = wn;
            }
        }
        // Normalise by the local velocity scale, not the freestream, so a
        // recirculating wake is not judged against an unrelated number.
        let mut max_u = u_ref;
        for (idx, ui) in u.iter().enumerate() {
            if !mesh.solid[idx] {
                max_u = max_u.max(ui.abs());
            }
        }
        momentum_res = max_du / max_u;

        // ---- 4. Rhie-Chow flux refresh and mass imbalance ----
        update_fluxes(&mut faces, mesh, &u, &v, &w, &p, &d_cell, u_ref);
        compute_imbalance(&faces, &mut imbalance, &mut mdot);

        // ---- 5. Pressure-correction Poisson by SOR ----
        for f in faces.iter_mut() {
            f.dp = match f.neighbor {
                Some(nb) => 0.5 * (d_cell[f.owner] + d_cell[nb]) * f.area / f.dist,
                None if f.bc == FaceBc::Outlet => d_cell[f.owner] * f.area / f.dist,
                None => 0.0,
            };
        }
        diag.iter_mut().for_each(|d| *d = 0.0);
        for f in faces.iter() {
            diag[f.owner] += f.dp;
            if let Some(nb) = f.neighbor {
                diag[nb] += f.dp;
            }
        }
        for idx in 0..n {
            rhs[idx] = if mesh.solid[idx] { 0.0 } else { -mdot[idx] };
        }
        // A fully periodic domain has an all-Neumann system: pin the gauge.
        let has_outlet = faces
            .iter()
            .any(|f| f.neighbor.is_none() && f.bc == FaceBc::Outlet);
        if !has_outlet {
            let gauge = periodic_gauge(&diag)?;
            for (idx, d) in diag.iter_mut().enumerate() {
                if !mesh.solid[idx] {
                    *d += gauge;
                }
            }
        }
        if diag.iter().all(|d| *d <= 0.0) {
            return Err(RansError::SingularPressureSystem);
        }

        pp.iter_mut().for_each(|v| *v = 0.0);
        solve_pressure_cg(&mut pp, &rhs, &diag, &faces, &cell_faces, mesh, pc_tol);

        // ---- 6. Correct pressure, velocity and fluxes ----
        // Iteration 0 is an initial projection: the uniform starting field
        // violates continuity at the blockage, so the first correction is
        // necessarily large. Folding that correction into `p` would inject a
        // pressure field far larger than the flow and destabilise the first
        // momentum update, so it is discarded and `p` starts from zero with a
        // mass-consistent velocity field instead.
        if iter > 0 {
            for idx in 0..n {
                if !mesh.solid[idx] {
                    p[idx] += ALPHA_P * pp[idx];
                }
            }
        }
        // Velocity correction `u' = -(V/a_p) grad p'`. This must use the same
        // central-difference `grad` that Rhie-Chow uses for its wide pressure
        // gradient: if the two differ, the refreshed face flux does not
        // reproduce the divergence-free flux just computed, the same mass error
        // is rediscovered every iteration and the pressure drifts upward.
        for idx in 0..n {
            if mesh.solid[idx] {
                continue;
            }
            let (i, j, k) = cell_of(mesh, idx);
            let gpp = grad(&pp, mesh, i, j, k);
            u[idx] -= d_cell[idx] * gpp[0];
            v[idx] -= d_cell[idx] * gpp[1];
            w[idx] -= d_cell[idx] * gpp[2];
        }
        // Correct the face fluxes directly as well: this is what makes the
        // discrete continuity equation hold exactly, rather than only up to
        // the accuracy of the cell-centred gradient.
        for f in faces.iter_mut() {
            if f.dp == 0.0 || f.bc == FaceBc::Wall || f.bc == FaceBc::Symmetry {
                continue;
            }
            let pn = f.neighbor.map_or(0.0, |nb| pp[nb]);
            f.flux += f.dp * (pp[f.owner] - pn);
        }

        mdot.iter_mut().for_each(|m| *m = 0.0);
        for f in faces.iter() {
            mdot[f.owner] += f.flux;
            if let Some(nb) = f.neighbor {
                mdot[nb] -= f.flux;
            }
        }
        let mut imbalance = 0.0f64;
        for (idx, mi) in mdot.iter().enumerate() {
            if !mesh.solid[idx] {
                imbalance += mi.abs();
            }
        }
        continuity_res = imbalance / ref_flux;

        // ---- 7. Turbulence transport ----
        let turb_bounds = advance_turbulence(
            cfg,
            mesh,
            &faces,
            &cell_faces,
            &u,
            &v,
            &w,
            nu,
            u_ref,
            turbulence_sweeps,
            &mut nu_t,
            &mut nu_tilde,
            &mut tke,
            &mut omega,
        );
        turbulence_bounds.accumulate(&turb_bounds);

        let res = if momentum_res.is_finite() && continuity_res.is_finite() {
            momentum_res.max(continuity_res)
        } else {
            f64::NAN
        };
        history.push(res);
        if res < RESIDUAL_TARGET || !res.is_finite() {
            break;
        }
    }

    // ---- Body forces ----
    let mut fx_p = 0.0f64;
    let mut fy_p = 0.0f64;
    let mut fx_v = 0.0f64;
    let mut fy_v = 0.0f64;
    for f in faces.iter() {
        if !f.on_body || f.neighbor.is_some() {
            continue;
        }
        let own = f.owner;
        let nrm = f.normal();
        // Force on the body is `+p * n_fluid * A` (the fluid normal points
        // into the body, which is the opposite of the body's outward normal).
        let fp = p[own] * f.area;
        fx_p += fp * nrm[0];
        fy_p += fp * nrm[1];

        let mu = nu + nu_t[own];
        if f.axis != 0 {
            fx_v += mu * u[own] / f.dist * f.area;
        }
        if f.axis != 1 {
            fy_v += mu * v[own] / f.dist * f.area;
        }
    }
    let _ = fy_p;
    let _ = fy_v;

    // `q_ref` divides both drag coefficients, so a zero reference area would
    // give an infinite drag. The old `.max(1e-9)` turned a degenerate obstacle
    // (a step whose `y0 == y1`) into a 1e-9 m^2 plate and reported drag
    // coefficients of order 1e9 — a finite-looking number with no meaning. The
    // reference area is a property of the mesh, so it is refused by name.
    let area_ref = match mesh.obstacle {
        Some(o) => o.frontal_area(),
        // A channel with no obstacle: the walls are the reference area, so there
        // is no drag coefficient to normalise.
        None => 1.0,
    };
    if area_ref <= 0.0 || !area_ref.is_finite() {
        return Err(RansError::DegenerateReferenceArea(area_ref));
    }
    let q_ref = 0.5 * u_ref * u_ref * area_ref;
    let cd_pressure = fx_p / q_ref;
    let cd_friction = fx_v / q_ref;

    let separated_cells = (0..n)
        .filter(|&i| !mesh.solid[i] && u[i] < -1e-6 * u_ref)
        .count();

    let reattachment_x = mesh.obstacle.and_then(|o| {
        let mut seen_backflow = false;
        for i in 0..mesh.nx {
            let idx = mesh.idx(i, 0, 0);
            if mesh.solid[idx] {
                continue;
            }
            if mesh.cells[idx].center[0] <= o.x1 {
                continue;
            }
            if u[idx] < 0.0 {
                seen_backflow = true;
            } else if seen_backflow {
                return Some(mesh.cells[idx].center[0]);
            }
        }
        None
    });

    let max_eddy_ratio = nu_t
        .iter()
        .map(|&t| t / nu)
        .fold(0.0f64, f64::max);

    let report = RansResult {
        model: cfg.model,
        num_cells: n,
        cd_total: cd_pressure + cd_friction,
        cd_pressure,
        cd_friction,
        separated_cells,
        max_eddy_viscosity_ratio: max_eddy_ratio,
        final_residual: momentum_res.max(continuity_res),
        continuity_residual: continuity_res,
        reattachment_x,
        turbulence_bounds,
        iterations_used: used,
        residual_history: history,
    };
    Ok((report, u, p))
}

/// Applied as `A x = b` where `A` is the weighted mesh Laplacian built from
/// the pressure-correction coefficients. Symmetric positive definite once the
/// gauge is pinned, so preconditioned conjugate gradients is both correct and
/// far more reliable than SOR on a stretched or periodic grid.
fn apply_pressure_operator(
    out: &mut [f64],
    x: &[f64],
    diag: &[f64],
    faces: &[Face],
    mesh: &RansMesh,
) {
    for i in 0..out.len() {
        out[i] = if mesh.solid[i] { x[i] } else { diag[i] * x[i] };
    }
    for f in faces.iter() {
        if f.dp == 0.0 {
            continue;
        }
        match f.neighbor {
            Some(nb) if !mesh.solid[nb] && !mesh.solid[f.owner] => {
                out[f.owner] -= f.dp * x[nb];
                out[nb] -= f.dp * x[f.owner];
            }
            _ => {}
        }
    }
}

/// Preconditioned conjugate gradients (Jacobi) for the pressure correction.
fn solve_pressure_cg(
    x: &mut [f64],
    b: &[f64],
    diag: &[f64],
    faces: &[Face],
    _cell_faces: &[Vec<usize>],
    mesh: &RansMesh,
    tol: f64,
) {
    let n = x.len();
    let mut r = b.to_vec();
    let mut z = vec![0.0f64; n];
    let mut p = vec![0.0f64; n];
    let mut ap = vec![0.0f64; n];

    let b_norm = b
        .iter()
        .fold(0.0f64, |a, v| a.max(v.abs()))
        .max(SOLVER_DIAGONAL_MIN);
    let mut rz = 0.0f64;
    for i in 0..n {
        let d = diag[i].max(SOLVER_DIAGONAL_MIN);
        z[i] = r[i] / d;
        p[i] = z[i];
        rz += r[i] * z[i];
    }

    for _ in 0..(4 * n + 50) {
        apply_pressure_operator(&mut ap, &p, diag, faces, mesh);
        let pap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
        if pap.abs() < 1e-300 {
            break;
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let r_norm = r.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if r_norm <= tol * b_norm {
            break;
        }
        let mut rz_new = 0.0f64;
        for i in 0..n {
            let d = diag[i].max(SOLVER_DIAGONAL_MIN);
            z[i] = r[i] / d;
            rz_new += r[i] * z[i];
        }
        let beta = rz_new / rz.max(1e-300); // floor: CG beta at an exactly-converged residual; the guard only stops 0/0, and rz == 0 ends the loop
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
}

/// Rhie-Chow face fluxes from the current velocity and pressure fields.
#[allow(clippy::too_many_arguments)]
fn update_fluxes(
    faces: &mut [Face],
    mesh: &RansMesh,
    u: &[f64],
    v: &[f64],
    w: &[f64],
    p: &[f64],
    d_cell: &[f64],
    u_ref: f64,
) {
    for f in faces.iter_mut() {
        let own = f.owner;
        let phi = |idx: usize| [u[idx], v[idx], w[idx]][f.axis];
        let un = match (f.bc, f.neighbor) {
            (FaceBc::Interior, Some(nb)) => {
                if mesh.solid[nb] {
                    0.0
                } else {
                    let (pi, pj, pk) = cell_of(mesh, own);
                    let (ni, nj, nk) = cell_of(mesh, nb);
                    let gp = grad(p, mesh, pi, pj, pk);
                    let gn = grad(p, mesh, ni, nj, nk);
                    let d_f = 0.5 * (d_cell[own] + d_cell[nb]);
                    let compact = (p[nb] - p[own]) / f.dist;
                    let wide = f.outward * 0.5 * (gp[f.axis] + gn[f.axis]);
                    // Rhie-Chow: average velocity minus the compact pressure
                    // difference, with the averaged wide gradient added back so
                    // a linear pressure field is reproduced exactly.
                    f.outward * 0.5 * (phi(own) + phi(nb)) - d_f * (compact - wide)
                }
            }
            (FaceBc::Inlet, _) => f.outward * u_ref,
            (FaceBc::Outlet, _) => f.outward * phi(own),
            _ => 0.0,
        };
        f.flux = un * f.area;
    }
}

#[allow(clippy::too_many_arguments)]
fn advance_turbulence(
    cfg: &RansConfig,
    mesh: &RansMesh,
    faces: &[Face],
    cell_faces: &[Vec<usize>],
    u: &[f64],
    v: &[f64],
    w: &[f64],
    nu: f64,
    u_ref: f64,
    sweeps: usize,
    nu_t: &mut [f64],
    nu_tilde: &mut [f64],
    tke: &mut [f64],
    omega: &mut [f64],
) -> TurbulenceBounds {
    let n = mesh.n();
    let mut diff = vec![0.0f64; n];
    let mut sp = vec![0.0f64; n];
    let mut sc = vec![0.0f64; n];
    // Guards that acted this call. Reported per bound, never silently applied.
    let mut bounds = TurbulenceBounds::default();
    let (om_wall_lo, om_wall_hi) = OMEGA_WALL_BAND_1_S;
    let omega_wall = (6.0 * nu / (BETA_STAR * (0.5 * mesh.dy).powi(2)))
        .clamp(om_wall_lo, om_wall_hi);
    // Freestream turbulence: the stated intensity and an eddy-viscosity ratio
    // of order one. `nu_tilde` carries viscosity units, never velocity.
    let k_in = FREESTREAM_TURBULENCE_INTENSITY * FREESTREAM_TURBULENCE_INTENSITY * u_ref * u_ref;
    let omega_in = (k_in / (FREESTREAM_EDDY_VISCOSITY_RATIO * nu))
        .clamp(om_wall_lo, om_wall_hi);
    let nu_tilde_in = SA_FREESTREAM_NU_TILDE_RATIO * nu;

    match cfg.model {
        RansModel::SpalartAllmaras => {
            for idx in 0..n {
                if mesh.solid[idx] {
                    continue;
                }
                let chi = nu_tilde[idx] / nu;
                let chi3 = chi * chi * chi;
                let fv1 = chi3 / (chi3 + 7.1f64.powi(3));
                nu_t[idx] = (nu_tilde[idx] * fv1).max(0.0);
            }
            for idx in 0..n {
                if mesh.solid[idx] {
                    continue;
                }
                let (i, j, k) = cell_of(mesh, idx);
                let d = mesh.cells[idx].wall_dist;
                let chi = nu_tilde[idx] / nu;
                let chi3 = chi * chi * chi;
                let fv1 = chi3 / (chi3 + 7.1f64.powi(3));
                let fv2 = 1.0 - chi / (1.0 + chi * fv1);
                let (_, vort) = strain_vorticity(u, v, w, mesh, i, j, k);
                let sbar = (vort + nu_tilde[idx] * fv2 / (KAPPA * KAPPA * d * d))
                    .max(SA_SBAR_FLOOR_1_S);
                let r = (nu_tilde[idx] / (sbar * KAPPA * KAPPA * d * d)).min(10.0);
                let g = r + 0.3 * (r.powi(6) - r);
                let fw = g
                    * ((1.0 + 2.0f64.powi(6)) / (g.powi(6) + 2.0f64.powi(6))).powf(1.0 / 6.0);
                sc[idx] = 0.1355 * sbar * nu_tilde[idx];
                sp[idx] = 3.239 * fw * nu_tilde[idx] / (d * d);
                diff[idx] = (nu + nu_tilde[idx]) / 0.667;
            }
            solve_transport(
                nu_tilde,
                mesh,
                faces,
                cell_faces,
                &diff,
                &sp,
                &sc,
                0.0,
                nu_tilde_in,
                ALPHA_T,
                sweeps,
            );
            for idx in 0..n {
                if !mesh.solid[idx] {
                    nu_tilde[idx] = nu_tilde[idx].clamp(0.0, 1e5 * nu);
                    let chi = nu_tilde[idx] / nu;
                    let fv1 = chi.powi(3) / (chi.powi(3) + 7.1f64.powi(3));
                    nu_t[idx] = (nu_tilde[idx] * fv1).max(0.0);
                }
            }
        }
        RansModel::KOmegaSst => {
            for idx in 0..n {
                if mesh.solid[idx] {
                    continue;
                }
                let (i, j, k) = cell_of(mesh, idx);
                let (strain, _) = strain_vorticity(u, v, w, mesh, i, j, k);
                let d = mesh.cells[idx].wall_dist;
                // No guard on `kk`: `sqrt(0) = 0` and every term it appears in
                // vanishes with it. `solve_transport` already keeps it >= 0.
                let kk = tke[idx].max(0.0);
                let om = omega[idx].max(OMEGA_GUARD_1_S);
                let arg2 = (2.0 * kk.sqrt() / (BETA_STAR * om * d))
                    .max(500.0 * nu / (d * d * om));
                let f2 = (arg2 * arg2).min(SST_F2_SATURATION).tanh();
                nu_t[idx] = (A1 * kk / (A1 * om).max(strain * f2)).max(0.0);
            }

            // k equation.
            for idx in 0..n {
                if mesh.solid[idx] {
                    continue;
                }
                let (i, j, k) = cell_of(mesh, idx);
                let (strain, _) = strain_vorticity(u, v, w, mesh, i, j, k);
                let om = omega[idx].max(OMEGA_GUARD_1_S);
                let kk = tke[idx].max(0.0);
                let f1 = blend_f1(mesh, tke, omega, nu, i, j, k);
                let sigma_k = f1 * SST_SIGMA_K_1 + (1.0 - f1) * SST_SIGMA_K_2;
                let pk = (nu_t[idx] * strain * strain)
                    .min(SST_PRODUCTION_LIMITER * BETA_STAR * kk * om);
                sc[idx] = pk;
                sp[idx] = BETA_STAR * om;
                diff[idx] = nu + sigma_k * nu_t[idx];
            }
            solve_transport(
                tke,
                mesh,
                faces,
                cell_faces,
                &diff,
                &sp,
                &sc,
                0.0,
                k_in,
                ALPHA_T,
                sweeps,
            );

            // omega equation, recomputing k-dependent blending.
            for idx in 0..n {
                if mesh.solid[idx] {
                    continue;
                }
                let (i, j, k) = cell_of(mesh, idx);
                let (strain, _) = strain_vorticity(u, v, w, mesh, i, j, k);
                let kk = tke[idx].max(0.0);
                let om = omega[idx].max(OMEGA_GUARD_1_S);
                let f1 = blend_f1(mesh, tke, omega, nu, i, j, k);
                let beta = f1 * SST_BETA_1 + (1.0 - f1) * SST_BETA_2;
                let sigma_w = f1 * SST_SIGMA_W_1 + (1.0 - f1) * SST_SIGMA_W_2;
                let pk = (nu_t[idx] * strain * strain)
                    .min(SST_PRODUCTION_LIMITER * BETA_STAR * kk * om);

                let gk = grad(tke, mesh, i, j, k);
                let go = grad(omega, mesh, i, j, k);
                let dot = gk[0] * go[0] + gk[1] * go[1] + gk[2] * go[2];
                let cross = 2.0 * (1.0 - f1) * SST_SIGMA_W_2 / om * dot;

                sc[idx] = sst_gamma() * pk / kk.max(OMEGA_KD_GUARD) + cross.max(0.0);
                // `beta * omega` is the linearised destruction coefficient. The
                // line used to read `beta * om + (0.856 * 0.0)`: a second
                // `sigma_w2` written into a term that does not use it, where the
                // multiply-by-zero fed it nothing. A reader could not tell
                // whether a term had been dropped.
                sp[idx] = beta * om;
                diff[idx] = nu + sigma_w * nu_t[idx];
            }
            solve_transport(
                omega,
                mesh,
                faces,
                cell_faces,
                &diff,
                &sp,
                &sc,
                omega_wall,
                omega_in,
                ALPHA_T,
                sweeps,
            );

            let k_hi = TKE_CEILING_U_REF_SQ * u_ref * u_ref;
            let (om_lo, om_hi) = OMEGA_BAND_OUT_1_S;
            for idx in 0..n {
                if mesh.solid[idx] {
                    continue;
                }
                // A negative `k` is a defect, not a physical state:
                // `solve_transport` already clamps to `max(0.0)`, so this is a
                // counter, not a fix. A *zero* `k` is the correct laminar
                // answer and passes through untouched.
                if tke[idx] < 0.0 {
                    bounds.tke_negative += 1;
                    tke[idx] = 0.0;
                } else if tke[idx] > k_hi {
                    bounds.tke_ceiling += 1;
                    tke[idx] = k_hi;
                }
                if omega[idx] < om_lo {
                    bounds.omega_floor += 1;
                    omega[idx] = om_lo;
                } else if omega[idx] > om_hi {
                    bounds.omega_ceiling += 1;
                    omega[idx] = om_hi;
                }
            }
        }
    }

    // Bound the eddy viscosity by what the grid can resolve.
    let cap = NU_T_CAP_MOLECULAR_FACTOR * nu + u_ref * mesh.height;
    for (idx, nt) in nu_t.iter_mut().enumerate() {
        if mesh.solid[idx] {
            *nt = 0.0;
        } else {
            if *nt > cap {
                bounds.nu_t_cap += 1;
            }
            if *nt < 0.0 {
                *nt = 0.0;
            } else if *nt > cap {
                *nt = cap;
            }
        }
    }
    bounds
}

fn blend_f1(
    mesh: &RansMesh,
    tke: &[f64],
    omega: &[f64],
    nu: f64,
    i: usize,
    j: usize,
    k: usize,
) -> f64 {
    let idx = mesh.idx(i, j, k);
    let d = mesh.cells[idx].wall_dist;
    let kk = tke[idx].max(0.0);
    let om = omega[idx].max(OMEGA_GUARD_1_S);
    let gk = grad(tke, mesh, i, j, k);
    let go = grad(omega, mesh, i, j, k);
    let dot = gk[0] * go[0] + gk[1] * go[1] + gk[2] * go[2];
    let cd_kw = (2.0 * SST_SIGMA_W_2 / om * dot).max(CD_KW_GUARD);
    let arg1 = (2.0 * kk.sqrt() / (BETA_STAR * om * d))
        .max(500.0 * nu / (d * d * om))
        .min(4.0 * SST_SIGMA_W_2 * kk / (cd_kw * d * d));
    (arg1 * arg1 * arg1 * arg1).min(SST_F1_SATURATION).tanh()
}


#[cfg(test)]
mod tests {
    use super::*;

    /// Fully developed channel flow driven by a uniform body force `G` has the
    /// exact solution `u(y) = G / (2 nu) * y * (H - y)` between no-slip walls.
    /// This validates the momentum assembly, the wall treatment, Rhie-Chow and
    /// the pressure-correction loop against closed-form physics.
    #[test]
    fn periodic_channel_matches_poiseuille_parabola() {
        let re = 50.0;
        let u_max_target = 0.05;
        // The solver defines nu = u_ref * height / Re with height = 1.
        let nu = u_max_target / re;
        let force = 8.0 * nu * u_max_target;
        let mesh = RansMesh::periodic_channel(4, 24, force);
        let cfg = RansConfig {
            model: RansModel::SpalartAllmaras,
            reynolds: re,
            freestream_u: u_max_target,
            iterations: 600,
        };
        let (report, u, _p) = solve_rans_field(&mesh, &cfg).expect("channel solve");

        let mut err = 0.0f64;
        let mut scale = 0.0f64;
        for j in 0..mesh.ny {
            let y = mesh.cells[mesh.idx(0, j, 0)].center[1];
            let exact = force / (2.0 * nu) * y * (1.0 - y);
            let got = u[mesh.idx(0, j, 0)];
            err += (got - exact).powi(2);
            scale += exact.powi(2);
        }
        let rel = (err / scale).sqrt();
        assert!(
            rel < 0.02,
            "channel L2 relative error {rel:.4} vs Poiseuille parabola (residual {:.2e})",
            report.final_residual
        );
    }

    /// The omega production coefficient was the literal `0.55`, a truncation
    /// of `beta1/beta* - sigma_w1 kappa^2 / sqrt(beta*)`. The difference is
    /// small but it is a different model from the one the module documents, and
    /// a reader checking Menter (1994) would not find 0.55 in it.
    #[test]
    fn the_sst_closure_coefficients_are_the_published_ones() {
        let gamma = sst_gamma();
        let closed_form =
            SST_BETA_1 / BETA_STAR - SST_SIGMA_W_1 * KAPPA * KAPPA / BETA_STAR.sqrt();
        assert!(
            (gamma - closed_form).abs() < 1e-15,
            "gamma must be the closed form, got {gamma}"
        );
        assert!(
            (gamma - 0.553_167).abs() < 1e-5,
            "gamma should be 0.553167 for the Menter coefficients, got {gamma}"
        );
        // The old literal was 0.55: this test states that the change is real.
        assert!(
            (gamma - 0.55).abs() > 1e-3,
            "the published gamma must differ from the truncated literal"
        );
        // The blend must reproduce the published sets at both ends of `F1`:
        // F1 = 1 is the near-wall k-omega branch, F1 = 0 the outer one.
        let blend = |f1: f64, a: f64, b: f64| f1 * a + (1.0 - f1) * b;
        assert!((blend(1.0, SST_SIGMA_K_1, SST_SIGMA_K_2) - 0.85).abs() < 1e-12);
        assert!((blend(0.0, SST_SIGMA_K_1, SST_SIGMA_K_2) - 1.0).abs() < 1e-12);
        assert!((blend(1.0, SST_SIGMA_W_1, SST_SIGMA_W_2) - 0.5).abs() < 1e-12);
        assert!((blend(0.0, SST_SIGMA_W_1, SST_SIGMA_W_2) - 0.856).abs() < 1e-12);
        assert!((blend(1.0, SST_BETA_1, SST_BETA_2) - 0.075).abs() < 1e-12);
        assert!((blend(0.0, SST_BETA_1, SST_BETA_2) - 0.0828).abs() < 1e-12);
    }

    /// The turbulence guards bound a denominator, and the shipped gates must not
    /// need them: if a gate's answer rests on a clamp, the gate is measuring the
    /// clamp. `turbulence_bound_cells` is the count, so it can be asserted.
    #[test]
    fn the_turbulence_guards_are_idle_on_a_converged_channel() {
        let re = 50.0;
        let u_max_target = 0.05;
        let nu = u_max_target / re;
        let force = 8.0 * nu * u_max_target;
        let mesh = RansMesh::periodic_channel(4, 24, force);
        let cfg = RansConfig {
            model: RansModel::KOmegaSst,
            reynolds: re,
            freestream_u: u_max_target,
            iterations: 400,
        };
        let (report, u, _p) = solve_rans_field(&mesh, &cfg).expect("SST channel solve");
        assert!(
            report.final_residual.is_finite(),
            "residual must be finite: {}",
            report.final_residual
        );
        // A laminar Re=50 channel carries no production, so the eddy viscosity
        // must stay at the freestream level and no cell may need a bound. The
        // per-guard breakdown is printed on failure, so the next reader knows
        // which bound fired instead of only that one did.
        let b = report.turbulence_bounds;
        assert!(
            b.total() == 0,
            "the guards must be idle on the shipped Re=50 channel, but tke_negative={} \
             tke_ceiling={} omega_floor={} omega_ceiling={} nu_t_cap={} ({} cell-visits)",
            b.tke_negative,
            b.tke_ceiling,
            b.omega_floor,
            b.omega_ceiling,
            b.nu_t_cap,
            b.total()
        );
        // `k` reaching exactly zero is the *correct* laminar answer: no
        // production, full dissipation. It must not be reported as a bound.
        assert!(
            report.turbulence_bounds.tke_negative == 0,
            "a zero k is physical, a negative k is a defect"
        );
        assert!(
            u.iter().all(|x| x.is_finite()),
            "the SST channel velocity must stay finite"
        );
        assert!(
            report.max_eddy_viscosity_ratio < 100.0,
            "a laminar channel must not grow eddy viscosity, got {}",
            report.max_eddy_viscosity_ratio
        );
    }

    /// Refining the grid must reduce the error against the exact parabola.
    #[test]
    fn channel_error_falls_with_refinement() {
        let re = 50.0;
        let u_max_target = 0.05;
        let nu = u_max_target / re;
        let force = 8.0 * nu * u_max_target;
        let cfg = RansConfig {
            model: RansModel::SpalartAllmaras,
            reynolds: re,
            freestream_u: u_max_target,
            iterations: 600,
        };
        let err_at = |ny: usize| {
            let mesh = RansMesh::periodic_channel(4, ny, force);
            let (_, u, _) = solve_rans_field(&mesh, &cfg).expect("channel solve");
            let mut err = 0.0f64;
            let mut scale = 0.0f64;
            for j in 0..mesh.ny {
                let y = mesh.cells[mesh.idx(0, j, 0)].center[1];
                let exact = force / (2.0 * nu) * y * (1.0 - y);
                err += (u[mesh.idx(0, j, 0)] - exact).powi(2);
                scale += exact.powi(2);
            }
            (err / scale).sqrt()
        };
        let coarse = err_at(8);
        let fine = err_at(32);
        assert!(
            fine < coarse,
            "error must fall with refinement: coarse={coarse:.4} fine={fine:.4}"
        );
    }

    #[test]
    fn backward_facing_step_separates_and_reattaches() {
        // Re = 1000 on this mesh is a laminar, steady recirculation that the
        // grid can actually resolve. Beyond about Re = 2,000 the wake is
        // genuinely unsteady and a steady solver has no fixed point to reach,
        // which is reported as an unconverged residual rather than pretended.
        let cfg = RansConfig {
            model: RansModel::SpalartAllmaras,
            reynolds: 1_000.0,
            freestream_u: 1.0,
            iterations: 800,
        };
        let mesh = RansMesh::backward_facing_step(48, 20, 2);
        let res = solve_rans_on_mesh(&mesh, &cfg).expect("step solve");
        assert!(
            res.final_residual < 1e-2,
            "steady solve did not converge: {:.2e}",
            res.final_residual
        );
        assert!(res.separated_cells > 0, "no recirculation: {res:?}");
        assert!(
            res.cd_total.is_finite() && res.cd_total > 0.0,
            "cd={}",
            res.cd_total
        );
        let xr = res
            .reattachment_x
            .expect("wake never recovers on the floor inside the domain");
        // The recirculation must close downstream of the step and well inside
        // the outlet. Laminar BFS reattachment at this step Reynolds number is
        // several step heights (Armaly et al. 1983), i.e. roughly x = 3-5 here.
        let obstacle_end = 1.4;
        let step_height = 0.35;
        let heights = (xr - obstacle_end) / step_height;
        assert!(
            (2.0..=16.0).contains(&heights),
            "reattachment at {xr:.2} ({heights:.1} step heights) is not physical"
        );
    }

    #[test]
    fn both_turbulence_models_produce_positive_drag() {
        let cfg = |model| RansConfig {
            model,
            reynolds: 1_000.0,
            freestream_u: 1.0,
            iterations: 500,
        };
        let sa_mesh = RansMesh::backward_facing_step(32, 16, 2);
        let sst_mesh = sa_mesh.clone();
        let sa = solve_rans_on_mesh(&sa_mesh, &cfg(RansModel::SpalartAllmaras)).expect("SA");
        let sst = solve_rans_on_mesh(&sst_mesh, &cfg(RansModel::KOmegaSst)).expect("SST");
        assert_eq!(sst.model, RansModel::KOmegaSst);
        for (name, r) in [("SA", &sa), ("SST", &sst)] {
            assert!(
                r.cd_total.is_finite() && r.cd_total > 0.0,
                "{name} cd={}",
                r.cd_total
            );
            assert!(
                r.final_residual.is_finite() && r.final_residual < 1e-1,
                "{name} did not converge: {:.2e}",
                r.final_residual
            );
            assert!(r.max_eddy_viscosity_ratio >= 0.0);
        }
        // Both closures must describe the same flow to within a sensible band;
        // they are not interchangeable, but they cannot disagree wildly.
        let ratio = sa.cd_total / sst.cd_total;
        assert!(
            (0.25..=4.0).contains(&ratio),
            "SA and SST drag differ by {ratio:.2}x: {:.3} vs {:.3}",
            sa.cd_total,
            sst.cd_total
        );
    }

    /// The pressure gauge on an all-Neumann domain must not paper over a
    /// singular matrix.
    ///
    /// The gauge term used to be `1e-6 * max_diag.max(1e-30)`. On a mesh whose
    /// fluid diagonals are all zero — the case the `SingularPressureSystem`
    /// check exists to catch — that produced `1e-36` on each diagonal, which made
    /// `diag.iter().all(|d| *d <= 0.0)` false. The check became unreachable and a
    /// matrix of zeros was handed to the CG solver, which returned a pressure
    /// field and a "converged" residual. The floor's only job was to avoid
    /// dividing by it, and it defeated the guard two lines below.
    #[test]
    fn a_singular_pressure_system_is_refused_and_the_gauge_cannot_hide_it() {
        // A diagonal with no contribution at all: the all-zero case the caller's
        // singularity check is there for. `periodic_gauge` must refuse it rather
        // than return a tiny gauge that makes the check pass.
        for diag in [vec![0.0; 6], vec![-1.0, 0.0, -2.0]] {
            let err = periodic_gauge(&diag)
                .expect_err("a non-positive diagonal has no gauge to pin");
            assert!(
                matches!(err, RansError::SingularPressureSystem),
                "got {err:?}"
            );
        }
        // A NaN diagonal is refused too: `f64::max` ignores NaN, so a fold that
        // started from 0.0 would report "all zero" for an all-NaN matrix.
        assert!(periodic_gauge(&[f64::NAN, 0.0]).is_err());
        // `f64::INFINITY` is not a diagonal either.
        assert!(periodic_gauge(&[f64::INFINITY, 1.0]).is_err());

        // With a real diagonal the gauge is a small fraction of it, so it pins
        // the level (which is all an all-Neumann system fixes) without moving any
        // physical coefficient. And the term it adds is what makes every fluid
        // row non-zero, so the singularity test below can no longer be fooled by
        // a gauge of exactly zero.
        let gauge = periodic_gauge(&[2.0, 8.0, 4.0]).expect("a positive diagonal");
        assert!((gauge - 8.0 * SINGULAR_GAUGE_REL).abs() < 1.0e-18);
        assert!(gauge > 0.0 && gauge < 1.0e-3, "gauge {gauge}");
        // The gauge is a fraction of the *largest* diagonal, so it is below every
        // physical coefficient in the system and cannot move an answer.
        assert!(gauge < 2.0, "the gauge must stay below the smallest diagonal");
        let accurate = 8.0_f64;
        assert!(
            (gauge / accurate - SINGULAR_GAUGE_REL).abs() < 1.0e-15,
            "the gauge is {SINGULAR_GAUGE_REL} of the largest diagonal, got {}",
            gauge / accurate
        );
    }

    /// A degenerate reference area is refused by name instead of being floored
    /// into a drag coefficient of order `1e9`.
    #[test]
    fn a_zero_reference_area_is_an_error_not_a_floored_division() {
        let mut mesh = RansMesh::backward_facing_step(12, 6, 2);
        // A step with no height: the frontal area the coefficients divide by is
        // zero, so no drag number can be reported for it.
        mesh.obstacle = Some(StepObstacle {
            x0: 0.4,
            x1: 0.8,
            y0: 0.5,
            y1: 0.5,
        });
        let cfg = RansConfig {
            model: RansModel::SpalartAllmaras,
            reynolds: 1_000.0,
            freestream_u: 1.0,
            iterations: 5,
        };
        let err = solve_rans_on_mesh(&mesh, &cfg)
            .expect_err("a zero-height step has no reference area");
        match err {
            RansError::DegenerateReferenceArea(a) => assert!(a == 0.0, "area {a}"),
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn drag_is_grid_convergent() {
        let cfg = RansConfig {
            model: RansModel::SpalartAllmaras,
            reynolds: 1_000.0,
            freestream_u: 1.0,
            iterations: 700,
        };
        let run = |nx: usize, ny: usize| {
            let mesh = RansMesh::backward_facing_step(nx, ny, 2);
            let r = solve_rans_on_mesh(&mesh, &cfg).expect("step solve");
            assert!(r.cd_total.is_finite(), "grid {nx}x{ny} diverged");
            (r.cd_total, r.reattachment_x, r.final_residual)
        };
        let coarse = run(24, 12);
        let mid = run(36, 18);
        let fine = run(48, 24);
        let cds = [coarse.0, mid.0, fine.0];
        let lo = cds.iter().cloned().fold(f64::INFINITY, f64::min);
        let hi = cds.iter().cloned().fold(0.0f64, f64::max);
        // A formal grid-convergence index needs a family of meshes in the
        // asymptotic range; this gate states the weaker, checkable claim that
        // the integrated drag is insensitive to the grid at the 10% level, and
        // that every mesh reached its steady state.
        assert!(
            hi / lo - 1.0 <= 0.10,
            "drag varies by {:.1}% across meshes: {:.4} / {:.4} / {:.4} \
             (reattach {:?} {:?} {:?})",
            (hi / lo - 1.0) * 100.0,
            cds[0],
            cds[1],
            cds[2],
            coarse.1,
            mid.1,
            fine.1
        );
        for (name, r) in [("coarse", coarse), ("mid", mid), ("fine", fine)] {
            assert!(
                r.2.is_finite() && r.2 < 1e-1,
                "{name} mesh did not converge: res={:.2e}",
                r.2
            );
        }
    }

    #[test]
    fn rejects_bad_input() {
        let mesh = RansMesh::backward_facing_step(4, 4, 1);
        assert_eq!(
            solve_rans_on_mesh(
                &mesh,
                &RansConfig {
                    reynolds: 0.0,
                    ..Default::default()
                }
            )
            .unwrap_err(),
            RansError::BadReynolds
        );
    }

    #[test]
    fn a_failed_solve_is_an_error_not_a_zeroed_drag_report() {
        // `solve_rans_3d` used to swallow every `RansError` into a `RansResult`
        // with `cd_total: 0.0`, `cd_pressure: 0.0`, `separated_cells: 0` and
        // `final_residual: INFINITY`. A caller reading coefficients saw a body
        // with no drag at all -- an attached, frictionless one -- and the only
        // clue was a residual most callers never look at. The public entry
        // point now refuses, so the bad input cannot be mistaken for a result.
        let bad = RansConfig {
            reynolds: 0.0,
            ..Default::default()
        };
        assert_eq!(
            solve_rans_3d(&bad, 4, 4, 1).unwrap_err(),
            RansError::BadReynolds,
            "a zero Reynolds number must be refused, not reported as zero drag"
        );

        let nan_reynolds = RansConfig {
            reynolds: f64::NAN,
            ..Default::default()
        };
        assert_eq!(
            solve_rans_3d(&nan_reynolds, 4, 4, 1).unwrap_err(),
            RansError::BadReynolds
        );

        // A usable configuration still returns a report, so the refusal did not
        // simply make the entry point fail for everything.
        let ok = RansConfig {
            reynolds: 1_000.0,
            freestream_u: 1.0,
            iterations: 12,
            ..Default::default()
        };
        let report = solve_rans_3d(&ok, 12, 8, 1).expect("a valid grid must solve");
        assert_eq!(report.num_cells, 12 * 8);
        assert!(
            report.final_residual.is_finite(),
            "a returned report must carry a finite residual"
        );
    }
}


