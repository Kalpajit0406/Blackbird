//! Phase P4b (S4): External-flow 3D D3Q19 LBM with STL/triangle mesh voxelizer,
//! Bouzidi interpolated curved-wall bounce-back, Smagorinsky LES, and
//! momentum-exchange aerodynamic force integration (`CD`, `CL`, `CS`).

use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use blackbird_core::lattice::{MAX_LATTICE_SPEED, MIN_LATTICE_RHO};

use crate::{GpuError, block_on_ready, request_compute_device, validate_lattice_budget};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ExtLbmParams {
    nx: u32,
    ny: u32,
    nz: u32,
    step_idx: u32,
    omega_0: f32,
    cs_smag: f32,
    u_inlet: f32,
    /// Density below which a cell is left at rest instead of divided by.
    /// Filled from [`blackbird_core::lattice::MIN_LATTICE_RHO`] so the shader
    /// and the CPU reference kernel refuse at the same value.
    rho_floor: f32,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VoxelGrid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub flags: Vec<u32>,
    pub wall_q: Vec<f32>,
    pub solid_count: usize,
    pub dx: f64,
    pub origin: [f64; 3],
}

impl VoxelGrid {
    /// `true` when the cell at `(ix, iy, iz)` is inside the body.
    fn is_solid(&self, ix: usize, iy: usize, iz: usize) -> bool {
        self.flags[iz * self.nx * self.ny + iy * self.nx + ix] == 1
    }

    /// Frontal projected area of the body in lattice units squared: the number
    /// of `(y, z)` columns that contain any solid cell. This is the reference
    /// area the drag coefficient must be divided by for a stream along `+x`,
    /// measured from the voxelised body instead of guessed from the box size.
    pub fn frontal_area_cells(&self) -> f64 {
        let mut count = 0usize;
        for iz in 0..self.nz {
            for iy in 0..self.ny {
                if (0..self.nx).any(|ix| self.is_solid(ix, iy, iz)) {
                    count += 1;
                }
            }
        }
        count as f64
    }

    /// Height of the body's shadow on the `y` axis, in cells: the number of
    /// `y` rows that contain any solid cell. Used as the reference length for
    /// the Reynolds number and `cd_window_*` reporting.
    pub fn projected_height_cells(&self) -> f64 {
        let mut count = 0usize;
        for iy in 0..self.ny {
            let any = (0..self.nz).any(|iz| (0..self.nx).any(|ix| self.is_solid(ix, iy, iz)));
            if any {
                count += 1;
            }
        }
        count as f64
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ExternalLbmResult {
    pub backend: String,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub steps: usize,
    pub reynolds: f64,
    pub cd: f64,
    pub cl: f64,
    pub cs: f64,
    /// Reference length in lattice cells used by the Reynolds number.
    #[serde(default)]
    pub reference_length_cells: f64,
    /// Reference area in lattice cells squared used by `cd`/`cl`/`cs`.
    #[serde(default)]
    pub reference_area_cells: f64,
    /// Lattice torque about the grid centre (Job 4, r x F momentum exchange).
    #[serde(default)]
    pub torque_lbm: [f64; 3],
    /// Lattice force totals (Job 4; cd/cl/cs are these over q_dyn).
    #[serde(default)]
    pub force_lbm: [f64; 3],
    pub solid_cells: usize,
    pub elapsed_ms: f64,
    pub mlups: f64,
    /// Mean drag over the first half of the averaging window.
    #[serde(default)]
    pub cd_window_first: f64,
    /// Mean drag over the second half of the averaging window.
    #[serde(default)]
    pub cd_window_second: f64,
    /// `|cd_window_second - cd_window_first| / |cd_window_second|`: how much
    /// the mean is still moving between the two halves of the window. A value
    /// near zero means the window is settled; a large value means the run is
    /// still transient and `cd` must not be quoted as a steady result.
    #[serde(default)]
    pub cd_window_drift: f64,
    /// `Some` when the run is shorter than one domain flow-through
    /// (`steps * u_inlet < nx`): the inlet flow has not crossed the domain,
    /// so the wake has not developed and `cd` is a start-up transient, not
    /// a steady coefficient. One flow-through is necessary, not sufficient:
    /// a run past it still reports `cd_window_drift`, and the S4 cylinder
    /// gate is not met on this host. The default 15-step demo call is 0.6%
    /// of a flow-through and used to return `cd = 30.06` with a
    /// `cd_window_drift` of 0.25 — a drift that reads as settled while the
    /// drag is 25x its developed value — because both halves of the
    /// averaging window sit inside the same transient.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settling_note: Option<String>,
    /// Why the GPU kernel did not produce this result, when an adapter existed
    /// but the GPU run failed. `None` means no fallback happened. Never silent:
    /// a CPURayon answer that came from a failed GPU attempt says so here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_fallback_reason: Option<String>,
    /// Lowest fluid-cell density measured in the final lattice state.
    ///
    /// `Some` on the CPU reference path, which holds the whole distribution
    /// field. `None` on the GPU path, whose readback carries the force and the
    /// cell speed but not the density: a runner that cannot see the density
    /// must say so rather than report a value it did not measure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_rho: Option<f64>,
    /// Peak fluid-cell speed measured in the same state (`None` for the same
    /// reason as [`Self::min_rho`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_speed: Option<f64>,
}

const W19: [f32; 19] = [
    1.0 / 3.0,
    1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
];
const CX: [i32; 19] = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
const CY: [i32; 19] = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];
const CZ: [i32; 19] = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];
const OPP: [usize; 19] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17];

/// `CY` mirror index: the lattice direction with the same `x`/`z` and opposite `y`.
/// Used for the slip (free-slip) `y` faces, mirroring `lbm_external.wgsl`.
const FLIP_Y: [usize; 19] = [0, 1, 2, 4, 3, 5, 6, 9, 10, 7, 8, 11, 12, 13, 14, 17, 18, 15, 16];

/// Streaming (pull) plus Bouzidi interpolated bounce-back for one fluid cell.
///
/// Returns the post-streaming populations in `f_loc` and the momentum-exchange
/// force `sum -(f_incident + f_reflected) * c_q` over the wall links in `force`.
/// This is the CPU mirror of the WGSL kernel: `wall_q[cell]` is the sub-voxel
/// wall distance used by both branches (`q <= 0.5` interpolates with the next
/// fluid node behind the cell, `q > 0.5` with the cell's own population).
#[inline]
fn stream_and_bounce(
    f_in: &[f32],
    grid: &VoxelGrid,
    idx: usize,
    u_in: f32,
    uu_in: f32,
) -> ([f32; 19], [f32; 3]) {
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let n_cells = nx * ny * nz;
    let x = (idx % nx) as i32;
    let y = ((idx / nx) % ny) as i32;
    let z = (idx / (nx * ny)) as i32;
    let mut f_loc = [0.0_f32; 19];
    let mut force = [0.0_f32; 3];

    for (q, slot) in f_loc.iter_mut().enumerate() {
        let sx = x - CX[q];
        let sy = y - CY[q];
        let sz = z - CZ[q];
        *slot = if sx < 0 {
            let cu = CX[q] as f32 * u_in;
            W19[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu_in)
        } else if sx >= nx as i32 {
            let nb_prev = (z as usize) * nx * ny + (y as usize) * nx + (nx - 2);
            f_in[q * n_cells + nb_prev]
        } else {
            let ny_i = sy.clamp(0, ny as i32 - 1) as usize;
            let pull_q = if sy < 0 || sy >= ny as i32 { FLIP_Y[q] } else { q };
            let nz_i = sz.rem_euclid(nz as i32) as usize;
            let nb = nz_i * nx * ny + ny_i * nx + sx as usize;
            if grid.flags[nb] == 1 {
                let f_incident = f_in[OPP[q] * n_cells + idx];
                let qw = grid.wall_q[idx].clamp(0.05, 0.95);
                let reflected = if qw < 0.5 {
                    let bx = (x + CX[q]).clamp(0, nx as i32 - 1) as usize;
                    let by = (y + CY[q]).clamp(0, ny as i32 - 1) as usize;
                    let bz = (z + CZ[q]).rem_euclid(nz as i32) as usize;
                    let back = bz * nx * ny + by * nx + bx;
                    let f_back = if grid.flags[back] == 0 {
                        f_in[OPP[q] * n_cells + back]
                    } else {
                        f_incident
                    };
                    2.0 * qw * f_incident + (1.0 - 2.0 * qw) * f_back
                } else {
                    let f_same = f_in[q * n_cells + idx];
                    (0.5 / qw) * f_incident + ((2.0 * qw - 1.0) / (2.0 * qw)) * f_same
                };
                let pair = f_incident + reflected;
                force[0] -= pair * CX[q] as f32;
                force[1] -= pair * CY[q] as f32;
                force[2] -= pair * CZ[q] as f32;
                reflected
            } else {
                f_in[pull_q * n_cells + nb]
            }
        };
    }
    (f_loc, force)
}


/// Body lengths of free stream placed ahead of the body's bounding box.
pub const UPSTREAM_BODY_LENGTHS: f64 = 1.5;
/// Body lengths of wake placed behind the body's bounding box.
pub const DOWNSTREAM_BODY_LENGTHS: f64 = 4.0;
/// Body lengths of clearance on each of the two transverse axes.
pub const LATERAL_BODY_LENGTHS: f64 = 2.0;

/// A Cartesian lattice frame around a body, with (near) cubic cells.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExternalLatticeFrame {
    pub domain_min: [f64; 3],
    pub domain_max: [f64; 3],
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// Lattice spacing, `body_length / cells_across`.
    pub h: f64,
    /// Body bounding-box length along its longest axis.
    pub body_length: f64,
}

/// Bounding box of a triangle mesh, or `None` when the mesh is empty or has a
/// non-finite coordinate.
pub fn mesh_bounds(positions: &[[f64; 3]]) -> Option<([f64; 3], [f64; 3])> {
    if positions.is_empty() {
        return None;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in positions {
        if !p.iter().all(|v| v.is_finite()) {
            return None;
        }
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    Some((lo, hi))
}

/// Builds an external-flow lattice around a body.
///
/// The domain is the body's bounding box padded by [`UPSTREAM_BODY_LENGTHS`],
/// [`DOWNSTREAM_BODY_LENGTHS`] and [`LATERAL_BODY_LENGTHS`], and the `nx/ny/nz`
/// counts are derived from one spacing `h = body_length / cells_across` so the
/// lattice cells are cubic to within a cell of rounding. Asking for
/// rectangular counts instead would stretch the geometry and change the flow:
/// this scheme has no notion of anisotropic spacing.
pub fn external_lattice_for_bounds(
    bounds: ([f64; 3], [f64; 3]),
    cells_across: usize,
) -> Result<ExternalLatticeFrame, GpuError> {
    const MIN_CELLS_PER_AXIS: usize = 8;
    let (lo, hi) = bounds;
    let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    if !ext.iter().all(|e| e.is_finite() && *e >= 0.0) {
        return Err(GpuError::BadInput {
            field: "bounds",
            message: format!("body bounding box is not finite or is inverted: {lo:?}..{hi:?}"),
        });
    }
    let body_length = ext.iter().copied().fold(0.0_f64, f64::max);
    if body_length <= 0.0 {
        return Err(GpuError::BadInput {
            field: "bounds",
            message: "body bounding box has zero extent; the mesh has no volume to voxelise"
                .to_string(),
        });
    }
    if cells_across < MIN_CELLS_PER_AXIS {
        return Err(GpuError::BadInput {
            field: "cells_across",
            message: format!(
                "resolution must be at least {MIN_CELLS_PER_AXIS} cells across the body, got {cells_across}"
            ),
        });
    }
    let h = body_length / cells_across as f64;
    let domain_min = [
        lo[0] - UPSTREAM_BODY_LENGTHS * body_length,
        lo[1] - LATERAL_BODY_LENGTHS * body_length,
        lo[2] - LATERAL_BODY_LENGTHS * body_length,
    ];
    let domain_max = [
        hi[0] + DOWNSTREAM_BODY_LENGTHS * body_length,
        hi[1] + LATERAL_BODY_LENGTHS * body_length,
        hi[2] + LATERAL_BODY_LENGTHS * body_length,
    ];
    let counts = |span: f64| -> usize {
        (((span / h).round() as i64).max(MIN_CELLS_PER_AXIS as i64) + 1) as usize
    };
    Ok(ExternalLatticeFrame {
        domain_min,
        domain_max,
        nx: counts(domain_max[0] - domain_min[0]),
        ny: counts(domain_max[1] - domain_min[1]),
        nz: counts(domain_max[2] - domain_min[2]),
        h,
        body_length,
    })
}

/// Shared precondition check for both voxelizers (CPU and GPU).
///
/// A one-cell axis used to be read as two (`nx.max(2)`) while the grid stayed
/// `nx` wide: the spacing then did not match the grid. A reversed domain gave a
/// negative spacing, an empty triangle list gave an all-fluid grid that looked
/// like a solve, and an out-of-range index panicked inside the ray-parity loop.
pub fn validate_voxel_inputs(
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
    domain_min: [f64; 3],
    domain_max: [f64; 3],
    nx: usize,
    ny: usize,
    nz: usize,
) -> Result<(), GpuError> {
    for (axis, (lo, hi)) in ["x", "y", "z"].iter().zip([
        (domain_min[0], domain_max[0]),
        (domain_min[1], domain_max[1]),
        (domain_min[2], domain_max[2]),
    ]) {
        if !(lo.is_finite() && hi.is_finite()) {
            return Err(GpuError::BadInput {
                field: "domain_bounds",
                message: format!("{axis} bounds must be finite, got {lo}..{hi}"),
            });
        }
        if hi <= lo {
            return Err(GpuError::BadInput {
                field: "domain_bounds",
                message: format!("{axis} max ({hi}) must exceed {axis} min ({lo})"),
            });
        }
    }
    for (axis, n) in [("nx", nx), ("ny", ny), ("nz", nz)] {
        if n < 2 {
            return Err(GpuError::BadInput {
                field: match axis {
                    "nx" => "nx",
                    "ny" => "ny",
                    _ => "nz",
                },
                message: format!(
                    "{axis} must be at least 2 (a one-cell axis has no spacing), got {n}"
                ),
            });
        }
    }
    // Cell budget before any allocation (adversarial cycle 6):
    // nx*ny*nz sized the flags/wall arrays directly, so an absurd
    // grid aborted the process allocating (or overflowed usize).
    // 64M cells is 512 MB of voxel arrays and already past what
    // the solver's 172 bytes/cell governor admits on the 6 GB
    // reference card (~35M cells), so no admissible solve is
    // refused here.
    const MAX_VOXEL_CELLS: usize = 64_000_000;
    let cells = nx.checked_mul(ny).and_then(|v| v.checked_mul(nz));
    if cells.is_none_or(|cells| cells > MAX_VOXEL_CELLS) {
        return Err(GpuError::BadInput {
            field: "nx/ny/nz",
            message: format!(
                "voxel grid {nx}x{ny}x{nz} is past the {MAX_VOXEL_CELLS} cell budget \
                 the voxel arrays allocate from; lower the resolution"
            ),
        });
    }
    if triangles.is_empty() {
        return Err(GpuError::BadInput {
            field: "triangles",
            message: "a voxelizer needs at least one triangle; an empty mesh would read as all fluid"
                .to_string(),
        });
    }
    for (t, tri) in triangles.iter().enumerate() {
        for &vi in tri.iter() {
            if vi >= positions.len() {
                return Err(GpuError::BadInput {
                    field: "triangles",
                    message: format!(
                        "triangle {t} references vertex {vi}, but only {} vertices were given",
                        positions.len()
                    ),
                });
            }
        }
    }
    if let Some((i, p)) = positions
        .iter()
        .enumerate()
        .find(|(_, p)| p.iter().any(|c| !c.is_finite()))
    {
        return Err(GpuError::BadInput {
            field: "positions",
            message: format!("vertex {i} has a non-finite coordinate: {p:?}"),
        });
    }
    Ok(())
}

/// Voxelizes a closed triangle mesh into a Cartesian LBM occupancy grid
/// (`0=fluid`, `1=solid`, `2=inlet`, `3=outlet`) using ray-parity along +X.
pub fn voxelize_mesh_to_grid(
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
    domain_min: [f64; 3],
    domain_max: [f64; 3],
    nx: usize,
    ny: usize,
    nz: usize,
) -> Result<VoxelGrid, GpuError> {
    validate_voxel_inputs(positions, triangles, domain_min, domain_max, nx, ny, nz)?;
    let dx = (domain_max[0] - domain_min[0]) / (nx - 1) as f64;
    let dy = (domain_max[1] - domain_min[1]) / (ny - 1) as f64;
    let dz = (domain_max[2] - domain_min[2]) / (nz - 1) as f64;

    struct TriBox {
        a: [f64; 3],
        b: [f64; 3],
        c: [f64; 3],
        y_min: f64,
        y_max: f64,
        z_min: f64,
        z_max: f64,
    }
    // Precompute triangle 2D YZ bounding boxes for fast ray-parity along +X
    let tri_boxes: Vec<TriBox> = triangles
        .iter()
        .map(|t| {
            let a = positions[t[0]];
            let b = positions[t[1]];
            let c = positions[t[2]];
            TriBox {
                a,
                b,
                c,
                y_min: a[1].min(b[1]).min(c[1]),
                y_max: a[1].max(b[1]).max(c[1]),
                z_min: a[2].min(b[2]).min(c[2]),
                z_max: a[2].max(b[2]).max(c[2]),
            }
        })
        .collect();

    let mut flags = vec![0_u32; nx * ny * nz];
    let mut wall_q = vec![0.5_f32; nx * ny * nz];
    flags
        .par_chunks_mut(nx)
        .zip(wall_q.par_chunks_mut(nx))
        .enumerate()
        .for_each(|(yz_idx, (row, q_row))| {
            let iy = yz_idx % ny;
            let iz = yz_idx / ny;
            let py = domain_min[1] + (iy as f64 + 0.000137) * dy;
            let pz = domain_min[2] + (iz as f64 + 0.000219) * dz;

            let mut x_hits = Vec::new();
            for tb in &tri_boxes {
                if py < tb.y_min || py > tb.y_max || pz < tb.z_min || pz > tb.z_max {
                    continue;
                }
                if let Some(xh) = ray_x_triangle_intersect(py, pz, tb.a, tb.b, tb.c) {
                    x_hits.push(xh);
                }
            }
            x_hits.sort_by(f64::total_cmp);

            for (ix, (cell_flag, q_cell)) in row.iter_mut().zip(q_row.iter_mut()).enumerate() {
                if ix == 0 {
                    *cell_flag = 2; // inlet
                    continue;
                }
                if ix == nx - 1 {
                    *cell_flag = 3; // outlet
                    continue;
                }
                let px = domain_min[0] + (ix as f64) * dx;
                let count_ahead = x_hits.iter().filter(|&&xh| xh > px).count();
                if count_ahead % 2 == 1 {
                    *cell_flag = 1; // inside solid
                } else if let Some(min_dist) = x_hits
                    .iter()
                    .map(|&xh| (xh - px).abs())
                    .filter(|&d| d <= dx)
                    .min_by(f64::total_cmp)
                {
                    *q_cell = (min_dist / dx).clamp(0.05, 0.95) as f32;
                }
            }
        });

    let solid_count = flags.iter().filter(|&&f| f == 1).count();
    Ok(VoxelGrid {
        nx,
        ny,
        nz,
        flags,
        wall_q,
        solid_count,
        dx,
        origin: domain_min,
    })
}

fn ray_x_triangle_intersect(py: f64, pz: f64, a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<f64> {
    let v0y = b[1] - a[1];
    let v0z = b[2] - a[2];
    let v1y = c[1] - a[1];
    let v1z = c[2] - a[2];
    let det = v0y * v1z - v0z * v1y;
    if det.abs() < 1e-14 {
        return None;
    }
    let dy = py - a[1];
    let dz = pz - a[2];
    let u = (dy * v1z - dz * v1y) / det;
    let v = (v0y * dz - v0z * dy) / det;
    if u >= -1e-9 && v >= -1e-9 && (u + v) <= 1.0 + 1e-9 {
        Some(a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]))
    } else {
        None
    }
}

/// Solves 3D external-flow D3Q19 LBM with Smagorinsky LES (`C_s = 0.14`) and
/// momentum-exchange force integration on a `VoxelGrid`.
pub fn solve_external_lbm_3d(
    grid: &VoxelGrid,
    u_inlet: f64,
    reynolds: f64,
    ref_len_cells: f64,
    ref_area_cells: f64,
    steps: usize,
) -> Result<ExternalLbmResult, GpuError> {
    solve_external_lbm_3d_cancellable(
        grid, u_inlet, reynolds, ref_len_cells, ref_area_cells, steps,
        &blackbird_core::CancelToken::never(),
    )
}

/// [`solve_external_lbm_3d`] with cooperative cancellation. The CPU
/// kernel polls the token before every lattice step. The GPU path
/// submits every phase (warmup, each averaging half) in bounded
/// chunks (see `crate::lbm::GpuChunkPlanner`: ~100 ms of steps per
/// submission, awaited before the next chunk), polling the token
/// between chunks, so cancel latency is bounded by about one chunk
/// instead of by a whole phase. Force accumulation lives in the
/// force buffer across chunks of an averaging half, so chunking
/// changes only wall time, not the averaged forces.
pub fn solve_external_lbm_3d_cancellable(
    grid: &VoxelGrid,
    u_inlet: f64,
    reynolds: f64,
    ref_len_cells: f64,
    ref_area_cells: f64,
    steps: usize,
    cancel: &blackbird_core::CancelToken,
) -> Result<ExternalLbmResult, GpuError> {
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let _plan = validate_lattice_budget(nx as u64, ny as u64, nz as u64, 172)?;
    let flow = ExternalLbmFlow::new(u_inlet, reynolds, ref_len_cells)?;
    require_reference_area(ref_area_cells)?;
    let cs_smag = 0.14_f32;

    match try_solve_gpu(grid, &flow, ref_area_cells, cs_smag, steps, cancel) {
        Ok(gpu_res) => Ok(gpu_res),
        Err(err) => {
            // No adapter at all is the documented CPU path (`backend` says
            // "cpu_rayon" and there is nothing to explain). An adapter that
            // exists but fails is a real defect, or a grid past the adapter's
            // buffer limit: the CPU kernel still runs, but the result carries
            // the reason so a slow CPU number is never mistaken for a GPU one.
            let reason = match &err {
                GpuError::NoAdapter => None,
                other => Some(other.to_string()),
            };
            if let Some(reason) = &reason {
                tracing::warn!(
                    reason = %reason,
                    "GPU external-LBM run failed; falling back to the CPU kernel"
                );
            }
            // A cancellation is not a GPU failure to fall back from:
            // rerunning on the CPU would do the very compute the caller
            // asked to stop.
            if matches!(err, GpuError::Cancelled(_)) {
                return Err(err);
            }
            let mut res = solve_external_lbm_cpu_cancellable(
                grid,
                u_inlet,
                reynolds,
                ref_len_cells,
                ref_area_cells,
                steps,
                cancel,
            )?;
            res.gpu_fallback_reason = reason;
            Ok(res)
        }
    }
}

/// Maximum lattice inlet velocity before compressibility error dominates. LBM
/// is a weakly compressible method; past ~0.1 c_s the pressure field is no longer
/// a good stand-in for an incompressible one.
pub const MAX_LATTICE_INLET_VELOCITY: f64 = 0.1;

/// Inlet lattice velocity used by the CLI and MCP external-LBM entry points.
/// Well below [`MAX_LATTICE_INLET_VELOCITY`], so compressive error stays small;
/// the Reynolds number comes from the grid and the reference length, not from
/// this value.
pub const DEFAULT_INLET_VELOCITY: f64 = 0.05;

/// BGK relaxation rate above which the molecular viscosity alone is too small
/// to damp lattice stress and stability depends on the Smagorinsky eddy
/// viscosity. Crossing it is a warning, never a silent clamp: changing `tau`
/// would change the Reynolds number the result claims to be at.
pub const FRAGILE_RELAXATION_RATE: f64 = 1.95;

/// BGK relaxation rate below which the kernels' own floor takes
/// over: both the CPU reference and the WGSL kernels compute
/// `tau0 = 1 / max(omega, 0.1)`, so a stated Reynolds number
/// whose omega falls under this floor is not the Reynolds
/// number simulated -- the run silently solves at the floored
/// viscosity instead (adversarial cycle 7: MCP `re` 1e-300,
/// 1e-6 and 0.001 all returned the identical cd with no label).
/// The floor itself is a kernel-stability guard; what was
/// missing is naming it beside the result, which the shared
/// `reynolds_band` payload block ([`ReynoldsBand`], emitted by
/// both the CLI and MCP external-LBM paths) now does.
pub const MIN_RELAXATION_RATE: f64 = 0.1;

/// Lattice viscosity and relaxation rate derived from the physical case.
///
/// The old code did `reynolds.max(1.0)` and `nu.max(1e-5)`, which silently ran a
/// sub-unit Reynolds number (or a huge one) at the wrong viscosity. Both are now
/// refused with a message naming the field and the fix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExternalLbmFlow {
    /// Inlet lattice velocity the whole derivation is based on.
    pub u_inlet: f64,
    /// Reynolds number based on the lattice reference length.
    pub reynolds: f64,
    /// Body reference length in lattice cells.
    pub ref_len_cells: f64,
    /// Lattice kinematic viscosity, `u_lbm * L_cells / Re`.
    pub nu_lbm: f64,
    /// BGK relaxation time, `3 nu + 1/2`.
    pub tau_0: f64,
    /// BGK relaxation rate, `1 / tau_0`.
    pub omega_0: f64,
}

impl ExternalLbmFlow {
    pub fn new(
        u_inlet: f64,
        reynolds: f64,
        ref_len_cells: f64,
    ) -> Result<Self, GpuError> {
        if !u_inlet.is_finite() || u_inlet <= 0.0 {
            return Err(GpuError::BadInput {
                field: "u_inlet",
                message: format!("inlet lattice velocity must be positive and finite, got {u_inlet}"),
            });
        }
        if u_inlet > MAX_LATTICE_INLET_VELOCITY {
            return Err(GpuError::BadInput {
                field: "u_inlet",
                message: format!(
                    "inlet lattice velocity {u_inlet} exceeds the compressibility limit {MAX_LATTICE_INLET_VELOCITY}; lower it or raise the physical velocity scale"
                ),
            });
        }
        if !reynolds.is_finite() || reynolds <= 0.0 {
            return Err(GpuError::BadInput {
                field: "reynolds",
                message: format!("Reynolds number must be positive and finite, got {reynolds}"),
            });
        }
        if !ref_len_cells.is_finite() || ref_len_cells <= 0.0 {
            return Err(GpuError::BadInput {
                field: "ref_len_cells",
                message: format!("reference length must be positive and finite, got {ref_len_cells}"),
            });
        }
        let nu_lbm = u_inlet * ref_len_cells / reynolds;
        let tau_0 = 3.0 * nu_lbm + 0.5;
        let omega_0 = 1.0 / tau_0;
        if tau_0 <= 0.5 {
            return Err(GpuError::BadInput {
                field: "reynolds",
                message: format!(
                    "lattice viscosity {nu_lbm:.3e} is not positive (tau={tau_0:.6}); the BGK operator is only stable for tau > 0.5, so raise the cell count across the body or lower the Reynolds number"
                ),
            });
        }
        if omega_0 > FRAGILE_RELAXATION_RATE {
            tracing::warn!(
                omega_0,
                tau_0,
                reynolds,
                ref_len_cells,
                "lattice relaxation rate is above {FRAGILE_RELAXATION_RATE}: the molecular viscosity alone cannot damp lattice stress, so this run relies on the Smagorinsky eddy viscosity and needs a resolved grid"
            );
        }
        Ok(Self {
            u_inlet,
            reynolds,
            ref_len_cells,
            nu_lbm,
            tau_0,
            omega_0,
        })
    }

    /// Reynolds-number band verdict for this flow: see
    /// [`ReynoldsBand`]. One implementation for every adapter
    /// (CLI `cfd lbm-external`, MCP `cfd.lbm_external` sync and
    /// async), so the payload block cannot drift between them
    /// (refresh cycle 8 parity; cycle 7 shipped it MCP-only).
    pub fn reynolds_band(&self) -> ReynoldsBand {
        ReynoldsBand::for_flow(self)
    }
}

/// Regime-validity verdict for an external-LBM result, the
/// sibling of a settling verdict (`cd_status` on the MCP path).
/// The band is stated on the BGK relaxation rate the stated
/// `re` implies at this grid, because that is where the solver
/// stops simulating the stated case: below
/// [`MIN_RELAXATION_RATE`] (0.1) the kernels floor omega, so
/// re = 1e-300 / 1e-6 / 0.001 all returned the identical cd --
/// the floored-viscosity answer wearing the stated re; above
/// [`FRAGILE_RELAXATION_RATE`] (1.95) the molecular viscosity
/// cannot damp lattice stress and the run is
/// Smagorinsky-LES-dominated (re = 1000 and re = 1e12 returned
/// the identical cd at res 8). This is a warning block, not a
/// refusal: the coefficients stay, beside the band status, the
/// implied tau/omega/nu, the effective re the floor actually
/// simulates on the low side, and the remedy. Quoting cd as
/// the stated-re drag needs `within_band` (and, where the
/// adapter reports it, a settled `cd_status`).
///
/// Serializes to exactly the `reynolds_band` JSON object both
/// adapters emit; field order and wording are the contract.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ReynoldsBand {
    /// `within_band` or `outside_band`.
    pub status: &'static str,
    /// The stated Reynolds number.
    pub re: f64,
    /// Low side only: the Reynolds number at the floored
    /// viscosity, i.e. the case actually simulated. `None`
    /// (JSON null) otherwise.
    pub effective_re: Option<f64>,
    pub tau_0: f64,
    pub omega_0: f64,
    pub nu_lbm: f64,
    /// `[MIN_RELAXATION_RATE, FRAGILE_RELAXATION_RATE]`.
    pub omega_band: [f64; 2],
    /// Why the run is outside the band; empty within it.
    pub reasons: Vec<String>,
    /// How to get back in band; `None` (JSON null) within it.
    pub remedy: Option<&'static str>,
    pub note: &'static str,
}

impl ReynoldsBand {
    pub fn for_flow(flow: &ExternalLbmFlow) -> Self {
        let mut reasons: Vec<String> = Vec::new();
        let mut effective_re: Option<f64> = None;
        if flow.omega_0 < MIN_RELAXATION_RATE {
            // tau floored at 1/0.1 = 10, nu = (tau - 1/2)/3.
            let floored_nu = (1.0 / MIN_RELAXATION_RATE - 0.5) / 3.0;
            effective_re = Some(flow.u_inlet * flow.ref_len_cells / floored_nu);
            reasons.push(format!(
                "omega_0 {:.3e} is below the {MIN_RELAXATION_RATE} kernel floor: the \
                 kernels compute tau from max(omega, {MIN_RELAXATION_RATE}), so this run \
                 simulated the floored viscosity (effective re {:.3e}), not the stated \
                 re {:.3e}",
                flow.omega_0,
                effective_re.unwrap_or(f64::NAN),
                flow.reynolds
            ));
        }
        if flow.omega_0 > FRAGILE_RELAXATION_RATE {
            reasons.push(format!(
                "omega_0 {:.4} is past the {FRAGILE_RELAXATION_RATE} fragile rate \
                 (tau_0 - 1/2 = {:.3e}): the molecular viscosity alone cannot damp \
                 lattice stress, so the result is Smagorinsky-LES-dominated and \
                 raising re further changes nothing the grid can feel",
                flow.omega_0,
                flow.tau_0 - 0.5
            ));
        }
        let outside = !reasons.is_empty();
        Self {
            status: if outside {
                "outside_band"
            } else {
                "within_band"
            },
            re: flow.reynolds,
            effective_re,
            tau_0: flow.tau_0,
            omega_0: flow.omega_0,
            nu_lbm: flow.nu_lbm,
            omega_band: [MIN_RELAXATION_RATE, FRAGILE_RELAXATION_RATE],
            reasons,
            remedy: if outside {
                Some("raise 'res' (more cells across the body lowers omega at the same re) or move 're' toward the band; do not quote cd as the stated-re drag while status is outside_band")
            } else {
                None
            },
            note: "within_band means the stated re is the re the lattice viscosity represents; it is not validation -- the S4 cylinder gate is NOT met on this host (see s4_gate_note)",
        }
    }
}

/// Refuses a non-positive reference area instead of silently substituting `1.0`.
fn require_reference_area(ref_area_cells: f64) -> Result<(), GpuError> {
    if !ref_area_cells.is_finite() || ref_area_cells <= 0.0 {
        return Err(GpuError::BadInput {
            field: "ref_area_cells",
            message: format!(
                "reference area must be positive and finite, got {ref_area_cells}; cd/cl/cs are force divided by it"
            ),
        });
    }
    Ok(())
}

/// CPU/`rayon` external-flow LBM. Same scheme as `lbm_external.wgsl`:
/// pull streaming, Bouzidi interpolated bounce-back from `grid.wall_q`,
/// Smagorinsky LES, and momentum-exchange wall forces.
pub fn solve_external_lbm_cpu(
    grid: &VoxelGrid,
    u_inlet: f64,
    reynolds: f64,
    ref_len_cells: f64,
    ref_area_cells: f64,
    steps: usize,
) -> Result<ExternalLbmResult, GpuError> {
    solve_external_lbm_cpu_cancellable(
        grid, u_inlet, reynolds, ref_len_cells, ref_area_cells, steps,
        &blackbird_core::CancelToken::never(),
    )
}

/// [`solve_external_lbm_cpu`] with cooperative cancellation, polled
/// before every lattice step.
pub fn solve_external_lbm_cpu_cancellable(
    grid: &VoxelGrid,
    u_inlet: f64,
    reynolds: f64,
    ref_len_cells: f64,
    ref_area_cells: f64,
    steps: usize,
    cancel: &blackbird_core::CancelToken,
) -> Result<ExternalLbmResult, GpuError> {
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let n_cells = nx * ny * nz;
    let _plan = validate_lattice_budget(nx as u64, ny as u64, nz as u64, 172)?;
    let flow = ExternalLbmFlow::new(u_inlet, reynolds, ref_len_cells)?;
    require_reference_area(ref_area_cells)?;
    if steps == 0 {
        return Err(GpuError::BadInput {
            field: "steps",
            message: "step count must be at least one".to_string(),
        });
    }
    let cs_smag = 0.14_f32;
    let omega_0 = flow.omega_0;

    let mut f_a = vec![0.0_f32; 19 * n_cells];
    let mut f_b = vec![0.0_f32; 19 * n_cells];
    let t0 = Instant::now();
    let u_in = u_inlet as f32;
    let uu_in = 1.5 * u_in * u_in;
    for q in 0..19 {
        let cu = CX[q] as f32 * u_in;
        let feq = W19[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu_in);
        f_a[q * n_cells..(q + 1) * n_cells].fill(feq);
    }

    let mut fx_total = 0.0_f64;
    let mut fy_total = 0.0_f64;
    let mut fz_total = 0.0_f64;
    // Forces are averaged over the second half of the run. An instantaneous
    // momentum-exchange sum in a shedding wake is phase dependent, so the
    // reported cd/cl/cs is the mean over the last `steps - window_start` steps
    // (the same window the GPU path averages over). The window is also split in
    // half so the result carries a settling check instead of a bare number.
    let window_start = steps / 2;
    let window_mid = window_start + (steps - window_start) / 2;
    let window_len = (steps - window_start).max(1) as f64;
    let first_len = (window_mid - window_start).max(1) as f64;
    let second_len = (steps - window_mid).max(1) as f64;
    let center = [(nx as f64 - 1.0) * 0.5, (ny as f64 - 1.0) * 0.5, (nz as f64 - 1.0) * 0.5];
    let mut field4: Vec<[f32; 4]> = vec![[0.0; 4]; n_cells];
    let mut torque_sum = [0.0_f64; 3];
    // Per-half force sums (x only needs the drag component for the drift check,
    // but all three are kept so a future lift gate can use them).
    let mut fx_half = [0.0_f64; 2];
    let mut fy_half = [0.0_f64; 2];
    let mut fz_half = [0.0_f64; 2];

    for s in 0..steps {
        if cancel.is_cancelled() {
            let phase = if s < window_start {
                "warmup (before the averaging window)"
            } else if s < window_mid {
                "averaging window first half"
            } else {
                "averaging window second half"
            };
            return Err(GpuError::Cancelled(format!(
                "external LBM {phase} stopped after {s} of {steps} steps; \
                 no coefficients are returned for a partial run"
            )));
        }
        let (f_in, _f_out) = if s % 2 == 0 { (&f_a, &mut f_b) } else { (&f_b, &mut f_a) };
        let step_forces: Vec<[f32; 3]> = (0..n_cells)
            .into_par_iter()
            .map(|idx| {
                if grid.flags[idx] != 0 {
                    return [0.0; 3];
                }
                let (_f_loc, force) = stream_and_bounce(f_in, grid, idx, u_in, uu_in);
                force
            })
            .collect();

        // Collide and write the post-collision planes.
        let (f_in_r, f_out_w) = if s % 2 == 0 { (&f_a, &mut f_b) } else { (&f_b, &mut f_a) };
        let next_planes: Vec<[f32; 19]> = (0..n_cells)
            .into_par_iter()
            .map(|idx| {
                let flag = grid.flags[idx];
                if flag == 1 {
                    return W19;
                }
                if flag == 2 {
                    // Inlet: equilibrium at `u_inlet`, rho = 1.
                    let mut arr = [0.0_f32; 19];
                    for q in 0..19 {
                        let cu = CX[q] as f32 * u_in;
                        arr[q] = W19[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu_in);
                    }
                    return arr;
                }
                if flag == 3 {
                    // Outlet: rho = 1, velocity extrapolated from x - 1 (matches
                    // the WGSL pressure-outlet branch).
                    let x = (idx % nx) as i32;
                    let y = (idx / nx) % ny;
                    let z = idx / (nx * ny);
                    let nb = z * nx * ny + y * nx + (x - 1).max(0) as usize;
                    let (mut rho, mut ux, mut uy, mut uz) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    for q in 0..19 {
                        let fv = f_in_r[q * n_cells + nb];
                        rho += fv;
                        ux += fv * CX[q] as f32;
                        uy += fv * CY[q] as f32;
                        uz += fv * CZ[q] as f32;
                    }
                    // Same guard as the fluid branch: a collapsed upstream
                    // cell is extrapolated as rest, never amplified.
                    let (vx, vy, vz) = if rho.is_finite() && rho > MIN_LATTICE_RHO as f32 {
                        let inv_r = 1.0 / rho;
                        (ux * inv_r, uy * inv_r, uz * inv_r)
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    let uu_o = 1.5 * (vx * vx + vy * vy + vz * vz);
                    let mut arr = [0.0_f32; 19];
                    for q in 0..19 {
                        let cu = CX[q] as f32 * vx + CY[q] as f32 * vy + CZ[q] as f32 * vz;
                        arr[q] = W19[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu_o);
                    }
                    return arr;
                }
                let (f_loc, _force) = stream_and_bounce(f_in_r, grid, idx, u_in, uu_in);
                let mut rho = 0.0_f32;
                let mut ux = 0.0_f32;
                let mut uy = 0.0_f32;
                let mut uz = 0.0_f32;
                for q in 0..19 {
                    rho += f_loc[q];
                    ux += f_loc[q] * CX[q] as f32;
                    uy += f_loc[q] * CY[q] as f32;
                    uz += f_loc[q] * CZ[q] as f32;
                }
                // A collapsed cell is left at rest and reported at the end of
                // the run. `rho.max(1e-4)` turned a 1e-20 cell into a 1e16
                // velocity, so one bad cell produced an enormous drag. The same
                // `inv_rho` feeds the Smagorinsky term below, where 0 is the
                // safe value: no eddy viscosity is added to a cell that has no
                // density to make one from.
                let inv_rho = if rho.is_finite() && rho > MIN_LATTICE_RHO as f32 {
                    1.0 / rho
                } else {
                    0.0
                };
                if inv_rho > 0.0 {
                    ux *= inv_rho;
                    uy *= inv_rho;
                    uz *= inv_rho;
                } else {
                    ux = 0.0;
                    uy = 0.0;
                    uz = 0.0;
                }
                let uu = 1.5 * (ux * ux + uy * uy + uz * uz);
                let mut pi_sq = 0.0_f32;
                let mut feq_arr = [0.0_f32; 19];
                for q in 0..19 {
                    let cu = CX[q] as f32 * ux + CY[q] as f32 * uy + CZ[q] as f32 * uz;
                    feq_arr[q] = W19[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
                    let f_neq = f_loc[q] - feq_arr[q];
                    pi_sq += f_neq * f_neq;
                }
                let tau0 = 1.0 / (omega_0 as f32).max(0.1);
                let tau_sgs = 0.5
                    * ((tau0 * tau0 + 18.0 * cs_smag * cs_smag * pi_sq.sqrt() * inv_rho).sqrt() - tau0);
                let om_eff = 1.0 / (tau0 + tau_sgs).max(0.505);
                let mut out_q = [0.0_f32; 19];
                for q in 0..19 {
                    out_q[q] = f_loc[q] - om_eff * (f_loc[q] - feq_arr[q]);
                }
                out_q
            })
            .collect();

        f_out_w.par_chunks_mut(n_cells).enumerate().for_each(|(q, plane)| {
            for (dst, src) in plane.iter_mut().zip(next_planes.iter()) {
                *dst = src[q];
            }
        });

        if s >= window_start {
            for (dst, src) in field4.iter_mut().zip(step_forces.iter()) {
                *dst = [src[0], src[1], src[2], 0.0];
            }
            let (fl, tl) =
                crate::job4_forces::totals_from_force_field(&field4, nx, ny, center)?;
            fx_total += fl[0];
            fy_total += fl[1];
            fz_total += fl[2];
            torque_sum[0] += tl[0];
            torque_sum[1] += tl[1];
            torque_sum[2] += tl[2];
            let half = usize::from(s >= window_mid);
            fx_half[half] += fl[0];
            fy_half[half] += fl[1];
            fz_half[half] += fl[2];
        }
    }

    // The final state is the one whose forces are reported (over the second
    // half of the window), so it is the state that has to be readable as a
    // flow. A collapsed cell there means the coefficient came from a lattice
    // that no longer conserves mass.
    let final_f: &[f32] = if steps % 2 == 1 { &f_b } else { &f_a };
    let mut min_rho = f64::INFINITY;
    let mut max_speed = 0.0_f64;
    for idx in 0..n_cells {
        if grid.flags[idx] == 1 {
            continue;
        }
        let (mut rho, mut ux, mut uy, mut uz) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
        for q in 0..19 {
            let fv = final_f[q * n_cells + idx];
            rho += fv;
            ux += fv * CX[q] as f32;
            uy += fv * CY[q] as f32;
            uz += fv * CZ[q] as f32;
        }
        let rho = rho as f64;
        min_rho = min_rho.min(rho);
        if rho > MIN_LATTICE_RHO {
            let speed =
                ((ux as f64).powi(2) + (uy as f64).powi(2) + (uz as f64).powi(2)).sqrt() / rho;
            max_speed = max_speed.max(speed);
        }
    }
    // `<=` rather than a negated `>`, so a `NaN` density is caught by the same
    // branch as a collapse (a negated comparison reads as "not greater than",
    // and clippy is right that the positive test is clearer).
    if !min_rho.is_finite() || min_rho <= MIN_LATTICE_RHO
        || !max_speed.is_finite()
        || max_speed > MAX_LATTICE_SPEED
    {
        return Err(GpuError::Diverged {
            step: steps,
            min_rho,
            max_speed,
        });
    }

    let fx_total = fx_total / window_len;
    let fy_total = fy_total / window_len;
    let fz_total = fz_total / window_len;
    let torque_lbm = [
        torque_sum[0] / window_len,
        torque_sum[1] / window_len,
        torque_sum[2] / window_len,
    ];

    let q_dyn = 0.5 * u_inlet * u_inlet * ref_area_cells;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mlups = (n_cells as f64 * steps as f64) / (elapsed_ms * 1000.0);
    let cd = fx_total / q_dyn;
    let (cd_window_first, cd_window_second) = window_halves_cd(fx_half, first_len, second_len, q_dyn);
    Ok(ExternalLbmResult {
        backend: "cpu_rayon".to_string(),
        nx,
        ny,
        nz,
        steps,
        reynolds,
        cd,
        cl: fy_total / q_dyn,
        cs: fz_total / q_dyn,
        reference_length_cells: ref_len_cells,
        reference_area_cells: ref_area_cells,
        torque_lbm,
        force_lbm: [fx_total, fy_total, fz_total],
        solid_cells: grid.solid_count,
        elapsed_ms,
        mlups,
        cd_window_first,
        cd_window_second,
        cd_window_drift: relative_drift(cd_window_first, cd_window_second),
        settling_note: settling_note(nx, u_inlet, steps),
        gpu_fallback_reason: None,
        min_rho: Some(min_rho),
        max_speed: Some(max_speed),
    })
}

/// Settling verdict for an external-LBM run, from the one scale the solver
/// already knows: the inlet flow needs `nx / u_inlet` steps to cross the
/// domain once. A run shorter than that has no developed wake, so its `cd`
/// is a start-up transient — and `cd_window_drift` cannot catch it, because
/// both halves of the averaging window sit inside the same transient (the
/// 15-step demo default read drift 0.25 while `cd` was 25x its developed
/// value). `None` once the run covers a full flow-through; that is
/// necessary, not sufficient, and the drift check still applies there.
fn settling_note(nx: usize, u_inlet: f64, steps: usize) -> Option<String> {
    if u_inlet <= 0.0 || nx == 0 {
        return None;
    }
    let flow_through_steps = nx as f64 / u_inlet;
    if steps as f64 >= flow_through_steps {
        return None;
    }
    Some(format!(
        "unsettled: {steps} steps is {:.1}% of one domain flow-through ({flow_through_steps:.0} steps at u_inlet {u_inlet}); the wake has not developed and cd is a start-up transient, not a steady drag coefficient. Run at least {flow_through_steps:.0} steps before quoting cd, and check cd_window_drift there too — one flow-through is necessary, not sufficient",
        100.0 * steps as f64 / flow_through_steps
    ))
}

/// Drag coefficient over each half of the averaging window from the two
/// per-half force sums.
///
/// The two halves are reported as measured, always. This used to replace a half
/// that summed exactly zero with the *other* half's mean:
///
/// ```text
/// if fx_half[0] == 0.0 && fx_half[1] != 0.0 { (second, second) }
/// ```
///
/// so a window whose first half recorded no force and whose second half
/// recorded some reported two equal halves and a `cd_window_drift` of zero --
/// a perfectly settled window, from the most unsettled window there is. That is
/// the failure mode the settling check exists to catch (an under-converged
/// window reading closer to a reference than the converged one), inverted:
/// here the check reported convergence from a signal that had not converged.
/// A zero sum is a measurement of zero force, not an absent sample; the sample
/// counts are the caller's `.max(1)` step counts and both halves are divided by
/// their own length.
fn window_halves_cd(fx_half: [f64; 2], first_len: f64, second_len: f64, q_dyn: f64) -> (f64, f64) {
    (fx_half[0] / first_len / q_dyn, fx_half[1] / second_len / q_dyn)
}

/// Relative drift between the two window halves: the settling diagnostic.
///
/// A second half whose mean is exactly zero has no scale to be relative to, so
/// the drift is **infinite**, not a large finite number produced by dividing by
/// a floor. That is the honest reading -- the window changed by a finite amount
/// compared with nothing -- and it makes the settling check fail rather than
/// quoting a drift whose size was chosen by a constant.
fn relative_drift(first: f64, second: f64) -> f64 {
    if second == 0.0 {
        return if first == 0.0 { 0.0 } else { f64::INFINITY };
    }
    (second - first).abs() / second.abs()
}

fn try_solve_gpu(
    grid: &VoxelGrid,
    flow: &ExternalLbmFlow,
    ref_area_cells: f64,
    cs_smag: f32,
    steps: usize,
    cancel: &blackbird_core::CancelToken,
) -> Result<ExternalLbmResult, GpuError> {
    // Poll during setup too: adapter/device request, buffer upload
    // and shader compilation precede the first submission, and a
    // cancel landing there must not wait for all of it. Each stage
    // is still individually uninterruptible; the polls bound the
    // wait to the stage in flight.
    let setup_cancelled = || {
        GpuError::Cancelled(
            "external LBM setup (before warmup) cancelled before the first GPU submission; \
             no coefficients are reported for the partial run"
                .to_string(),
        )
    };
    if cancel.is_cancelled() {
        return Err(setup_cancelled());
    }
    let instance = wgpu::Instance::default();
    let adapter = block_on_ready(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|_| GpuError::NoAdapter)?;
    let (device, queue, _) = request_compute_device(&adapter)?;
    if cancel.is_cancelled() {
        return Err(setup_cancelled());
    }

    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let n_cells = nx * ny * nz;
    let mut init_f = vec![0.0_f32; 19 * n_cells];
    let u_in = flow.u_inlet as f32;
    let uu_in = 1.5 * u_in * u_in;
    for q in 0..19 {
        let cu = CX[q] as f32 * u_in;
        let feq = W19[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu_in);
        init_f[q * n_cells..(q + 1) * n_cells].fill(feq);
    }

    let buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ext_lbm_a"),
        contents: bytemuck::cast_slice(&init_f),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buf_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ext_lbm_b"),
        contents: bytemuck::cast_slice(&init_f),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ext_lbm_flags"),
        contents: bytemuck::cast_slice(&grid.flags),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let wall_q_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ext_lbm_wall_q"),
        contents: bytemuck::cast_slice(&grid.wall_q),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let force_bytes = (n_cells * std::mem::size_of::<[f32; 4]>()) as u64;
    let force_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ext_lbm_forces"),
        size: force_bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ext_lbm_readback"),
        size: force_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ext_lbm_params"),
        contents: bytemuck::bytes_of(&ExtLbmParams {
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            step_idx: 0,
            omega_0: flow.omega_0 as f32,
            cs_smag,
            u_inlet: u_in,
            rho_floor: MIN_LATTICE_RHO as f32,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    if cancel.is_cancelled() {
        return Err(setup_cancelled());
    }
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lbm_external_wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("lbm_external.wgsl").into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let make_bg = |in_b: &wgpu::Buffer, out_b: &wgpu::Buffer| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uni_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: in_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: flag_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: force_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wall_q_buf.as_entire_binding() },
            ],
        })
    };
    let bg_ab = make_bg(&buf_a, &buf_b);
    let bg_ba = make_bg(&buf_b, &buf_a);
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let total_wg = (n_cells as u32).div_ceil(128);
    let wg_x = total_wg.min(65_535);
    let wg_y = total_wg.div_ceil(wg_x);

    let t0 = Instant::now();
    // Same averaging window as the CPU path: discard the startup transient,
    // then accumulate each step's wall force and divide by the window length.
    // The window runs in two halves so the result carries a settling check
    // (`cd_window_drift`) instead of a bare number.
    let window_start = steps / 2;
    let window_mid = window_start + (steps - window_start) / 2;
    if cancel.is_cancelled() {
        return Err(GpuError::Cancelled(
            "external LBM setup (before warmup) cancelled before the first GPU submission; \
             no coefficients are reported for the partial run"
                .to_string(),
        ));
    }
    let steps_u32 = u32::try_from(steps).map_err(|_| GpuError::BadInput {
        field: "steps",
        message: format!("{steps} steps exceeds the GPU path's u32 step index; reduce steps"),
    })?;
    let runner = crate::lbm::GpuStepRunner {
        device: &device,
        queue: &queue,
        pipe: &pipe,
        bg_even: &bg_ab,
        bg_odd: &bg_ba,
        wg_x,
        wg_y,
    };
    let mut planner = crate::lbm::GpuChunkPlanner::new();
    runner.run_chunked(
        0..window_start as u32,
        steps_u32,
        "external LBM warmup (before the averaging window)",
        cancel,
        &mut planner,
    )?;

    let center = [(nx as f64 - 1.0) * 0.5, (ny as f64 - 1.0) * 0.5, (nz as f64 - 1.0) * 0.5];
    let mut force_half = [[0.0_f64; 3]; 2];
    let mut torque_half = [[0.0_f64; 3]; 2];
    let mut len_half = [0.0_f64; 2];
    for (half, (lo, hi)) in [(window_start, window_mid), (window_mid, steps)]
        .into_iter()
        .enumerate()
    {
        let len = hi.saturating_sub(lo);
        if len == 0 {
            continue;
        }
        // The token is polled between bounded submitted chunks inside
        // the half (and was polled throughout warmup), so a cancel
        // waits at most for the chunk in flight. The force buffer is
        // zeroed once per half and accumulates across its chunks;
        // only the readback copy is submitted after the last chunk.
        if cancel.is_cancelled() {
            return Err(GpuError::Cancelled(format!(
                "external LBM averaging window {} half cancelled after step {lo} of {steps}; \
                 submitted chunks finished on the device, no further work was submitted, \
                 and no coefficients are reported for the partial run",
                if half == 0 { "first" } else { "second" }
            )));
        }
        queue.write_buffer(&force_buf, 0, &vec![0_u8; force_bytes as usize]);
        runner.run_chunked(
            lo as u32..hi as u32,
            steps_u32,
            if half == 0 {
                "external LBM averaging window first half"
            } else {
                "external LBM averaging window second half"
            },
            cancel,
            &mut planner,
        )?;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&force_buf, 0, &read_buf, 0, force_bytes);
        queue.submit(Some(enc.finish()));
        let slice = read_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let mapped = slice.get_mapped_range().expect("mapped force range");
        let mut force_vals: Vec<[f32; 4]> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        read_buf.unmap();
        let inv_window = 1.0 / len as f32;
        for f in force_vals.iter_mut() {
            f[0] *= inv_window;
            f[1] *= inv_window;
            f[2] *= inv_window;
            f[3] *= inv_window;
        }
        let (fl, tl) =
            crate::job4_forces::totals_from_force_field(&force_vals, nx, ny, center)?;
        force_half[half] = fl;
        torque_half[half] = tl;
        len_half[half] = len as f64;
    }
    // Combine the two half-window means, weighted by how many steps each covers.
    let total_len = (len_half[0] + len_half[1]).max(1.0);
    let mut force_lbm = [0.0_f64; 3];
    let mut torque_lbm = [0.0_f64; 3];
    for axis in 0..3 {
        force_lbm[axis] =
            (force_half[0][axis] * len_half[0] + force_half[1][axis] * len_half[1]) / total_len;
        torque_lbm[axis] =
            (torque_half[0][axis] * len_half[0] + torque_half[1][axis] * len_half[1]) / total_len;
    }
    let (fx_total, fy_total, fz_total) = (force_lbm[0], force_lbm[1], force_lbm[2]);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mlups = (n_cells as f64 * steps as f64) / (elapsed_ms * 1000.0);
    let q_dyn = 0.5 * flow.u_inlet * flow.u_inlet * ref_area_cells;
    let (cd_window_first, cd_window_second) = window_halves_cd(
        [force_half[0][0] * len_half[0], force_half[1][0] * len_half[1]],
        len_half[0].max(1.0),
        len_half[1].max(1.0),
        q_dyn,
    );
    Ok(ExternalLbmResult {
        backend: format!("gpu ({})", adapter.get_info().name),
        nx,
        ny,
        nz,
        steps,
        reynolds: flow.reynolds,
        cd: fx_total / q_dyn,
        cl: fy_total / q_dyn,
        cs: fz_total / q_dyn,
        reference_length_cells: flow.ref_len_cells,
        reference_area_cells: ref_area_cells,
        torque_lbm,
        force_lbm,
        solid_cells: grid.solid_count,
        elapsed_ms,
        mlups,
        cd_window_first,
        cd_window_second,
        cd_window_drift: relative_drift(cd_window_first, cd_window_second),
        settling_note: settling_note(nx, flow.u_inlet, steps),
        gpu_fallback_reason: None,
        // The GPU readback carries force and cell speed, not density.
        min_rho: None,
        max_speed: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn closed_box_mesh(min: [f64; 3], max: [f64; 3]) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let pos = vec![
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ];
        let tris = vec![
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ];
        (pos, tris)
    }

    #[test]
    fn a_window_half_without_force_is_not_copied_from_the_other_half() {
        // The settling check is what separates a converged drag number from an
        // under-converged one. It used to answer "perfectly settled" when a
        // half of the averaging window summed exactly zero force: the other
        // half's mean was copied into both slots, so `cd_window_drift` was 0.
        // A zero sum is a measurement of zero force; the halves must be
        // reported as they came out.
        let q_dyn = 1.0;
        let (first, second) = window_halves_cd([0.0, 5.0], 10.0, 10.0, q_dyn);
        assert_eq!(first, 0.0, "the first half measured no force");
        assert!(
            (second - 0.5).abs() < 1e-12,
            "the second half measured 5.0 over 10 steps: {second}"
        );
        let drift = relative_drift(first, second);
        assert!(
            drift > 0.5,
            "halves of 0 and 0.5 are not settled, but drift read {drift}"
        );

        // The mirror case: a first half with force and an empty second half.
        let (first, second) = window_halves_cd([5.0, 0.0], 10.0, 10.0, q_dyn);
        assert!((first - 0.5).abs() < 1e-12);
        assert_eq!(second, 0.0);
        assert!(
            relative_drift(first, second) > 0.5,
            "halves of 0.5 and 0 are not settled"
        );

        // A genuinely settled window still reads as settled, so the fix did not
        // simply make every window look unsettled.
        let (first, second) = window_halves_cd([5.0, 5.1], 10.0, 10.0, q_dyn);
        let drift = relative_drift(first, second);
        assert!(drift < 0.05, "a 2% half-to-half change is settled: {drift}");

        // And the ordinary two-sided case keeps its own means.
        let (first, second) = window_halves_cd([4.0, 6.0], 10.0, 10.0, q_dyn);
        assert!((first - 0.4).abs() < 1e-12);
        assert!((second - 0.6).abs() < 1e-12);
    }

    /// The voxelizers refuse inputs that used to produce a plausible-looking
    /// empty grid: a reversed domain, a one-cell axis, no triangles, an
    /// out-of-range index, a non-finite vertex.
    #[test]
    fn voxelizer_refuses_unusable_inputs() {
        let (pos, tris) = closed_box_mesh([0.2, -0.15, -0.15], [0.4, 0.15, 0.15]);
        let dmin = [0.0, -0.5, -0.5];
        let dmax = [1.5, 0.5, 0.5];
        assert!(voxelize_mesh_to_grid(&pos, &tris, dmin, dmax, 48, 32, 32).is_ok());

        let reversed =
            voxelize_mesh_to_grid(&pos, &tris, [1.5, -0.5, -0.5], [0.0, 0.5, 0.5], 48, 32, 32);
        assert!(matches!(
            reversed,
            Err(GpuError::BadInput {
                field: "domain_bounds",
                ..
            })
        ));

        let one_cell = voxelize_mesh_to_grid(&pos, &tris, dmin, dmax, 1, 32, 32);
        assert!(matches!(
            one_cell,
            Err(GpuError::BadInput { field: "nx", .. })
        ));

        let empty = voxelize_mesh_to_grid(&pos, &[], dmin, dmax, 48, 32, 32);
        assert!(matches!(
            empty,
            Err(GpuError::BadInput {
                field: "triangles",
                ..
            })
        ));

        let bad_index = voxelize_mesh_to_grid(&pos, &[[0, 1, 99]], dmin, dmax, 48, 32, 32);
        assert!(matches!(
            bad_index,
            Err(GpuError::BadInput {
                field: "triangles",
                ..
            })
        ));

        let mut bad_pos = pos.clone();
        bad_pos[0][0] = f64::NAN;
        let nan = voxelize_mesh_to_grid(&bad_pos, &tris, dmin, dmax, 48, 32, 32);
        assert!(matches!(
            nan,
            Err(GpuError::BadInput {
                field: "positions",
                ..
            })
        ));

        // Adversarial cycle 6: an absurd grid sized the voxel
        // arrays directly and aborted allocating; it is refused
        // by name before any allocation, overflow included.
        for (nx, ny, nz) in [(100_000, 100_000, 100_000), (usize::MAX, 2, 2)] {
            let huge = voxelize_mesh_to_grid(&pos, &tris, dmin, dmax, nx, ny, nz);
            assert!(
                matches!(
                    huge,
                    Err(GpuError::BadInput {
                        field: "nx/ny/nz",
                        ..
                    })
                ),
                "grid {nx}x{ny}x{nz} must refuse by name: {huge:?}"
            );
        }
    }

    /// The reference length and area must come from the voxelised body, not
    /// from the box: a 0.3 x 0.3 square cross-section in a 1 x 1 box would give
    /// a coefficient 11x too small if the box area were used.
    #[test]
    fn frontal_area_and_height_are_measured_from_the_body() {
        let (pos, tris) = closed_box_mesh([0.2, -0.15, -0.15], [0.4, 0.15, 0.15]);
        let grid =
            voxelize_mesh_to_grid(&pos, &tris, [0.0, -0.5, -0.5], [1.5, 0.5, 0.5], 48, 32, 32)
                .expect("valid voxel inputs");
        let height = grid.projected_height_cells();
        let area = grid.frontal_area_cells();
        // 0.3 of 1.0 across 31 intervals is ~9.3 cells, so 9-11 cells wide.
        assert!(
            (8.0..=12.0).contains(&height),
            "projected height should be ~9 cells, got {height}"
        );
        assert!(
            (64.0..=121.0).contains(&area),
            "frontal area should be ~81 cells^2, got {area}"
        );
        // A square cross-section: area is height^2 to within a cell per side.
        let rel = (area - height * height).abs() / (height * height);
        assert!(rel < 0.25, "area {area} vs height^2 {}: {rel}", height * height);
        // The box cross-section is 0.3/1.0 of the box, far from the full box.
        assert!(area < 0.2 * (grid.ny * grid.nz) as f64);
    }

    /// One spacing for all three axes: anisotropic cells would stretch the
    /// geometry, and this scheme has no notion of anisotropic spacing.
    #[test]
    fn lattice_frame_keeps_cells_cubic_and_pads_the_body() {
        let frame = external_lattice_for_bounds(([0.0, 0.0, 0.0], [1.0, 0.2, 0.2]), 20)
            .expect("valid bounds");
        assert!((frame.h - 0.05).abs() < 1e-12);
        let span = [
            frame.domain_max[0] - frame.domain_min[0],
            frame.domain_max[1] - frame.domain_min[1],
            frame.domain_max[2] - frame.domain_min[2],
        ];
        let spacing = [
            span[0] / (frame.nx - 1) as f64,
            span[1] / (frame.ny - 1) as f64,
            span[2] / (frame.nz - 1) as f64,
        ];
        for (axis, s) in spacing.iter().enumerate() {
            assert!(
                (s - frame.h).abs() / frame.h < 0.02,
                "axis {axis} spacing {s} is not within 2% of {0}",
                frame.h
            );
        }
        // Upstream 1.5 body lengths, downstream 4, lateral 2 on each side.
        assert!((frame.domain_min[0] + 1.5).abs() < 1e-12);
        assert!((frame.domain_max[0] - 5.0).abs() < 1e-12);
        assert!((frame.domain_min[1] + 2.0).abs() < 1e-12);
        assert!((frame.domain_max[2] - 2.2).abs() < 1e-12);
    }

    #[test]
    fn lattice_frame_refuses_degenerate_input() {
        assert!(matches!(
            external_lattice_for_bounds(([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]), 20),
            Err(GpuError::BadInput { field: "bounds", .. })
        ));
        assert!(matches!(
            external_lattice_for_bounds(([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), 4),
            Err(GpuError::BadInput { field: "cells_across", .. })
        ));
        assert!(mesh_bounds(&[]).is_none());
        assert!(mesh_bounds(&[[0.0, 0.0, f64::NAN]]).is_none());
        assert_eq!(
            mesh_bounds(&[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]),
            Some(([0.0; 3], [1.0, 2.0, 3.0]))
        );
    }

    #[test]
    fn external_flow_refuses_impossible_inputs() {
        // Sub-unit inlet velocity, zero Reynolds number and a non-positive
        // reference length were all silently corrected before.
        let cases = [
            (0.0, 1000.0, 10.0, "u_inlet"),
            (-0.05, 1000.0, 10.0, "u_inlet"),
            (0.5, 1000.0, 10.0, "u_inlet"),
            (0.05, 0.0, 10.0, "reynolds"),
            (0.05, -1.0, 10.0, "reynolds"),
            (0.05, 1000.0, 0.0, "ref_len_cells"),
        ];
        for (u, re, len, field) in cases {
            match ExternalLbmFlow::new(u, re, len) {
                Err(GpuError::BadInput { field: got, .. }) => assert_eq!(got, field),
                other => panic!("({u}, {re}, {len}) should refuse `{field}`, got {other:?}"),
            }
        }
        // Re = 1000 over 10 cells is a valid lattice case.
        let flow = ExternalLbmFlow::new(0.05, 1000.0, 10.0).expect("valid flow");
        assert!((flow.nu_lbm - 5.0e-4).abs() < 1e-15);
        assert!((flow.tau_0 - 0.5015).abs() < 1e-12);
        assert!((flow.omega_0 - 1.0 / flow.tau_0).abs() < 1e-12);
    }

    #[test]
    fn a_short_run_says_it_is_unsettled_and_a_flow_through_does_not() {
        // Break #3: the 15-step demo default returned cd = 30.06 with a
        // cd_window_drift of 0.25 — a drift that reads as settled while the
        // drag is 25x its developed value, because both halves of the
        // averaging window sit inside the same start-up transient. The
        // verdict comes from the one scale the solver knows: the inlet
        // flow needs nx / u_inlet steps to cross the domain once.
        let note = settling_note(124, 0.05, 15).expect("15 steps is 0.6% of a flow-through");
        assert!(note.contains("unsettled"), "note: {note}");
        assert!(
            note.contains("2480"),
            "the note must name the flow-through scale: {note}"
        );
        assert!(
            settling_note(124, 0.05, 2479).is_some(),
            "one step short of a flow-through is still unsettled"
        );
        assert!(
            settling_note(124, 0.05, 2480).is_none(),
            "a full flow-through clears the note (necessary, not sufficient)"
        );
        assert!(settling_note(0, 0.05, 15).is_none(), "no domain, no verdict");
        assert!(settling_note(124, 0.0, 15).is_none(), "no inflow, no verdict");
    }

    #[test]
    fn voxelize_and_solve_external_lbm_les_bluff_body() {
        let (pos, tris) = closed_box_mesh([0.2, -0.15, -0.15], [0.4, 0.15, 0.15]);
        let grid = voxelize_mesh_to_grid(&pos, &tris, [0.0, -0.5, -0.5], [1.5, 0.5, 0.5], 48, 32, 32)
            .expect("valid voxel inputs");
        assert!(grid.solid_count > 50, "expected solid voxels, got {}", grid.solid_count);

        let res = solve_external_lbm_3d(&grid, 0.04, 25_000.0, 9.6, 9.6 * 9.6, 800).unwrap();
        assert!(res.cd.is_finite() && res.cd > 0.2 && res.cd < 4.0, "cd={}", res.cd);
        assert!(res.cl.abs() < 0.2, "symmetric body cl={}", res.cl);
    }

    /// The WGSL kernel is the reference; the CPU fallback must reproduce it,
    /// including Bouzidi wall interpolation. Different summation orders keep
    /// this approximate, so the tolerance is loose but far tighter than any
    /// scheme mismatch (which changes `cd` by tens of percent).
    #[test]
    fn cpu_fallback_matches_reference_kernel() {
        let (pos, tris) = closed_box_mesh([0.2, -0.15, -0.15], [0.4, 0.15, 0.15]);
        let grid = voxelize_mesh_to_grid(&pos, &tris, [0.0, -0.5, -0.5], [1.5, 0.5, 0.5], 32, 24, 24)
            .expect("valid voxel inputs");
        let cpu = solve_external_lbm_cpu(&grid, 0.04, 25_000.0, 9.6, 9.6 * 9.6, 300)
            .expect("cpu external lbm must run");
        assert_eq!(cpu.backend, "cpu_rayon");
        assert!(cpu.cd.is_finite() && cpu.cd > 0.2 && cpu.cd < 4.0, "cpu cd={}", cpu.cd);
        // A6: 300 steps on a 32-cell domain is 37.5% of one flow-through
        // (800 steps at u_inlet 0.04), so the verdict rides on the real
        // solve too, not just the helper above.
        let note = cpu
            .settling_note
            .expect("300 steps < 800-step flow-through must carry the note");
        assert!(note.contains("unsettled"), "note: {note}");
        assert!(note.contains("800"), "note must name the flow-through scale: {note}");

        // The CPU reference path holds the whole field, so it must report the
        // validity bounds it measured. It used to divide every cell by
        // `rho.max(1e-4)`, which turned a collapsed cell into a huge velocity
        // and a plausible-looking drag on a lattice that had lost its mass.
        let min_rho = cpu
            .min_rho
            .expect("the CPU path reads the density back and reports it");
        let max_speed = cpu
            .max_speed
            .expect("the CPU path reports the peak speed it measured");
        assert!(
            min_rho > MIN_LATTICE_RHO && min_rho < 1.2,
            "a healthy run keeps min_rho near 1, got {min_rho}"
        );
        assert!(
            max_speed > 0.0 && max_speed <= MAX_LATTICE_SPEED,
            "a healthy run stays inside the BGK speed band, got {max_speed}"
        );

        let flow = ExternalLbmFlow::new(0.04, 25_000.0, 9.6).expect("valid lattice flow");
        if let Ok(gpu) = try_solve_gpu(&grid, &flow, 9.6 * 9.6, 0.14, 300, &blackbird_core::CancelToken::never()) {
            // The GPU readback carries force and cell speed, not density. An
            // absent measurement is `None`; inventing a bound here would be the
            // same class of error the guard exists to prevent.
            assert!(
                gpu.min_rho.is_none() && gpu.max_speed.is_none(),
                "the GPU path cannot measure density and must not claim it"
            );
            let rel = (gpu.cd - cpu.cd).abs() / cpu.cd.max(1e-6); // floor: test-only relative error; cpu.cd is asserted finite and positive above
            assert!(
                rel < 0.03,
                "cpu cd {:.4} vs gpu cd {:.4} ({:.1}% apart)",
                cpu.cd,
                gpu.cd,
                rel * 100.0
            );
        }
    }
    /// Cancelling the GPU external path mid-phase must return after
    /// at most the chunk in flight, not after the whole warmup or
    /// averaging half (each was one unbounded submission before
    /// chunking). Skips only when no adapter exists at all; the CPU
    /// path's per-step polling is covered elsewhere.
    #[test]
    fn cancelling_gpu_external_lbm_mid_phase_is_bounded() {
        let (pos, tris) = closed_box_mesh([0.2, -0.15, -0.15], [0.4, 0.15, 0.15]);
        let grid = voxelize_mesh_to_grid(&pos, &tris, [0.0, -0.5, -0.5], [1.5, 0.5, 0.5], 32, 24, 24)
            .expect("valid voxel inputs");
        let flow = ExternalLbmFlow::new(0.04, 25_000.0, 9.6).expect("valid lattice flow");
        let token = blackbird_core::CancelToken::new();
        let solver_token = token.clone();
        let handle = std::thread::spawn(move || {
            try_solve_gpu(&grid, &flow, 9.6 * 9.6, 0.14, 200_000, &solver_token)
        });
        // Long enough that adapter/shader setup has finished and
        // steps are actually submitted when the cancel lands.
        std::thread::sleep(std::time::Duration::from_secs(4));
        let cancel_at = Instant::now();
        token.cancel();
        let result = handle.join().expect("external LBM thread panicked");
        let latency = cancel_at.elapsed();
        match result {
            Err(GpuError::NoAdapter) => {
                eprintln!("external cancel: no GPU adapter, skipping live leg");
            }
            Err(GpuError::Cancelled(msg)) => {
                eprintln!("external cancel latency {latency:?}: {msg}");
                assert!(msg.contains("submitted chunks"), "message: {msg}");
                assert!(
                    latency < std::time::Duration::from_secs(10),
                    "cancel took {latency:?}; chunking must bound it well under a whole phase"
                );
            }
            other => panic!("expected a bounded cancellation, got {other:?}"),
        }
    }

    /// Refresh cycle 8 parity: the shared band verdict both
    /// adapters emit. Bands stated from the omega arithmetic
    /// (u=0.05, L=20): re=10 -> nu=0.1, tau=0.8, omega=1.25
    /// within; re=1e-300 -> omega ~0 below the 0.1 floor,
    /// effective re at floored nu 9.5/3 is 0.05*20/(9.5/3)
    /// = 0.3158; re=1e12 -> omega ~2 past the 1.95 fragile
    /// rate. Serialized keys are exactly the payload contract.
    #[test]
    fn reynolds_band_labels_within_low_and_high() {
        let within = ExternalLbmFlow::new(0.05, 10.0, 20.0).unwrap().reynolds_band();
        assert_eq!(within.status, "within_band");
        assert!(within.reasons.is_empty());
        assert_eq!(within.effective_re, None);
        assert_eq!(within.remedy, None);
        assert_eq!(within.omega_band, [MIN_RELAXATION_RATE, FRAGILE_RELAXATION_RATE]);

        let low = ExternalLbmFlow::new(0.05, 1e-300, 20.0).unwrap().reynolds_band();
        assert_eq!(low.status, "outside_band");
        let eff = low.effective_re.expect("low side names effective re");
        assert!((eff - 0.05 * 20.0 / (9.5 / 3.0)).abs() < 1e-12, "eff {eff}");
        assert!(low.reasons[0].contains("kernel floor"), "{:?}", low.reasons);
        assert!(low.remedy.unwrap().contains("outside_band"));

        let high = ExternalLbmFlow::new(0.05, 1e12, 20.0).unwrap().reynolds_band();
        assert_eq!(high.status, "outside_band");
        assert_eq!(high.effective_re, None);
        assert!(high.reasons[0].contains("LES-dominated"), "{:?}", high.reasons);

        let json = serde_json::to_value(&low).unwrap();
        let mut keys: Vec<&str> =
            json.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            ["effective_re", "note", "nu_lbm", "omega_0", "omega_band",
             "re", "reasons", "remedy", "status", "tau_0"],
            "payload keys are the CLI/MCP parity contract: {json}"
        );
        assert_eq!(json["status"], "outside_band");
        assert_eq!(serde_json::to_value(&within).unwrap()["effective_re"], serde_json::Value::Null);
        assert_eq!(serde_json::to_value(&within).unwrap()["remedy"], serde_json::Value::Null);
    }
}
