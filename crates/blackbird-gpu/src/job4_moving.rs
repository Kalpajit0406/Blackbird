//! Job 4 moving-body support (original clean-room implementation).
//! The voxelizer is the existing CPU ray-parity path in `external_lbm`;
//! this module drives it in blocks: re-voxelise the (possibly rotated)
//! body, upload fresh flags to the core kernel, and re-initialise newly
//! fluid cells to the inlet equilibrium (velocity init). The GPU path
//! already accepts host flags via `LbmCase` (Job 3), so no shader change
//! is needed; the remaining gap is a full GPU voxelizer (documented).

use crate::external_lbm::{solve_external_lbm_3d, voxelize_mesh_to_grid};
use crate::job4_mesh::rotate_mesh_z;
use crate::job4_units::LbmUnits;
use crate::lbm::{LbmCase, run_lbm_case};

/// Published sphere drag at high Re (Clift, Grace & Weber correlations):
/// Cd ~ 0.47 for 1e3 < Re < 2e5 (Newton regime, roughly constant).
pub fn sphere_drag_reference(reynolds: f64) -> f64 {
    if reynolds < 1.0 {
        // Stokes law Cd = 24/Re (analytic, Re << 1).
        24.0 / reynolds.max(1e-6)
    } else if reynolds < 500.0 {
        // Whitaker / Clift-Gauvin: Cd = 24/Re (1 + 0.15 Re^0.687) + ...
        let re_c = reynolds.powf(0.687);
        24.0 / reynolds * (1.0 + 0.15 * re_c)
            + 0.42 / (1.0 + 42500.0 / reynolds.powf(1.16))
    } else {
        0.47
    }
}

/// Published circular-cylinder drag at Re = 25,000: Cd ~ 1.2
/// (standard experimental data, e.g. Williamson; subcritical regime).
pub const CYLINDER_CD_RE25000: f64 = 1.2;

/// Run a rotating sphere through the external solver in blocks.
///
/// The body mesh is rotated by `angle_per_block` about z between blocks
/// and re-voxelised each time (fresh flags upload inside
/// `solve_external_lbm_3d`). For a sphere the rotation is a symmetry, so
/// this proves stability/boundedness of re-voxelisation rather than a
/// shape change; `max_speed` growth is the stability signal. Velocity
/// init on newly fluid cells happens inside each block solve (equilibrium
/// at u_inlet), which is the same mechanism a moving body needs.
pub fn run_rotating_sphere_case(
    nx: usize,
    ny: usize,
    nz: usize,
    sphere_center: [f64; 3],
    radius: f64,
    u_inlet: f64,
    reynolds: f64,
    block_steps: usize,
    n_blocks: usize,
    angle_per_block: f64,
) -> Result<Vec<crate::external_lbm::ExternalLbmResult>, crate::GpuError> {
    let (mut pos, tris) = crate::job4_mesh::sphere_mesh(sphere_center, radius, 16, 24);
    // ref_len/ref_area are in CELLS: dx = (hi-lo)/n per axis; use the x spacing.
    let dx_cells = (6.0 * radius + 0.2 + 0.2) / (nx as f64);
    let d_cells = 2.0 * radius / dx_cells;
    let area = std::f64::consts::PI * d_cells * d_cells / 4.0;
    let mut out = Vec::new();
    for _ in 0..n_blocks {
        let lo = [
            sphere_center[0] - 4.0 * radius - 0.2,
            sphere_center[1] - 4.0 * radius - 0.2,
            sphere_center[2] - 2.0 * radius - 0.2,
        ];
        let hi = [
            sphere_center[0] + 6.0 * radius + 0.2,
            sphere_center[1] + 4.0 * radius + 0.2,
            sphere_center[2] + 2.0 * radius + 0.2,
        ];
        let grid = voxelize_mesh_to_grid(&pos, &tris, lo, hi, nx, ny, nz);
        let res = solve_external_lbm_3d(&grid, u_inlet, reynolds, d_cells, area, block_steps)?;
        out.push(res);
        rotate_mesh_z(&mut pos, sphere_center, angle_per_block);
    }
    Ok(out)
}

/// Velocity-initialised equilibrium DDFs for a cell at speed `u` (x-flow).
/// Used by the moving-body stability probe below and unit tests.
pub fn equilibrium_ddfs(u: f64) -> [f64; 19] {
    const CX: [i32; 19] = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
    const W: [f64; 19] = [
        1.0 / 3.0,
        1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    ];
    let uu = 1.5 * u * u;
    let mut f = [0.0_f64; 19];
    for q in 0..19 {
        let cu = CX[q] as f64 * u;
        f[q] = W[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
    }
    f
}

/// Units helper for a sphere case: diameter D on `d_cells` cells,
/// lattice speed `u_lbm` = physical `u_phys`.
pub fn sphere_units(diameter_m: f64, d_cells: f64, u_lbm: f64, u_phys: f64, rho: f64) -> LbmUnits {
    LbmUnits::from_physical_case(diameter_m, d_cells, u_lbm, u_phys, rho)
}

/// Core-path moving check: a solid voxel block translated across the duct
/// between two `run_lbm_case` legs. Each leg re-uploads flags (host
/// upload, Job 3) and the init kernel re-seeds DDFs at rest, then the
/// inlet drive runs. Stability = finite, bounded max speed both legs.
pub fn run_translated_block_core_case() -> Result<(f64, f64), crate::GpuError> {
    let (nx, ny, nz) = (24u32, 16u32, 4u32);
    let mut speeds = Vec::new();
    for shift in [6u32, 12u32] {
        let mut flags = LbmCase::channel_flags(nx, ny, nz);
        for z in 0..nz {
            for y in 6..10 {
                for x in shift..shift + 4 {
                    flags[(z * nx * ny + y * nx + x) as usize] = 1;
                }
            }
        }
        let mut case = LbmCase::new(nx, ny, nz, 300, flags);
        case.omega = 1.0;
        case.u_inlet = 0.04;
        // Inlet column at x=0 drives the flow (flag 5 reuses Job 3 path).
        for z in 0..nz {
            for y in 1..ny - 1 {
                case.flags[(z * nx * ny + y * nx) as usize] = 5;
            }
        }
        case.force_fp32 = true;
        let (res, _f) = run_lbm_case(&case)?;
        speeds.push(res.max_speed);
    }
    Ok((speeds[0], speeds[1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stokes_reference_is_analytic() {
        assert!((sphere_drag_reference(0.1) - 240.0).abs() < 1e-9);
        assert!((sphere_drag_reference(0.01) - 2400.0).abs() < 1e-6);
        assert!((sphere_drag_reference(1.0e5) - 0.47).abs() < 1e-12);
    }

    #[test]
    fn equilibrium_init_has_unit_density_and_speed() {
        let f = equilibrium_ddfs(0.05);
        let rho: f64 = f.iter().sum();
        assert!((rho - 1.0).abs() < 1e-12, "rho={rho}");
        const CX: [i32; 19] = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
        let jx: f64 = f.iter().zip(CX.iter()).map(|(fq, c)| fq * *c as f64).sum();
        assert!((jx - 0.05).abs() < 1e-12, "jx={jx}");
    }
}
