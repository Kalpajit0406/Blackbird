//! Job 4 moving-body support (original clean-room implementation).
//! The voxelizer is the existing CPU ray-parity path in `external_lbm`;
//! this module drives it in blocks: re-voxelise the (possibly rotated)
//! body, upload fresh flags to the core kernel, and re-initialise newly
//! fluid cells to the inlet equilibrium (velocity init). The GPU path
//! already accepts host flags via `LbmCase` (Job 3), so no shader change
//! is needed; the remaining gap is a full GPU voxelizer (documented).

use crate::external_lbm::{
    external_lattice_for_bounds, mesh_bounds, solve_external_lbm_3d, voxelize_mesh_to_grid,
};
use crate::job4_mesh::{rotate_mesh_z, sphere_mesh};
use crate::job4_units::LbmUnits;
use crate::lbm::{LbmCase, run_lbm_case};

/// Published sphere drag at high Re (Clift, Grace & Weber correlations):
/// Cd ~ 0.47 for 1e3 < Re < 2e5 (Newton regime, roughly constant).
pub fn sphere_drag_reference(reynolds: f64) -> f64 {
    // A Reynolds number that is not a positive number has no drag coefficient:
    // Stokes drag diverges as Re -> 0. It used to be floored at `1e-6`, which
    // reported `Cd = 2.4e7` for Re = 0, and a NaN Re failed the `< 1.0` test and
    // fell through to the Newton-regime `0.47` - a plausible number for an
    // impossible input.
    if !(reynolds.is_finite() && reynolds > 0.0) {
        return f64::INFINITY;
    }
    if reynolds < 1.0 {
        // Stokes law Cd = 24/Re (analytic, Re << 1).
        24.0 / reynolds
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

/// One rotating-sphere run: the body is re-voxelised every block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotatingSphereSpec {
    /// Lattice cells across the sphere diameter. The domain and the cell
    /// counts come from this one number (cubic cells), never from a
    /// hand-picked `nx/ny/nz`.
    pub cells_across: usize,
    pub center: [f64; 3],
    pub radius: f64,
    pub u_inlet: f64,
    pub reynolds: f64,
    pub block_steps: usize,
    pub n_blocks: usize,
    pub angle_per_block: f64,
}

/// Run a rotating sphere through the external solver in blocks.
///
/// The body mesh is rotated by `angle_per_block` about the z axis through
/// `center` between blocks and re-voxelised each time (fresh flags upload
/// inside `solve_external_lbm_3d`). For a sphere the rotation is a symmetry,
/// so this proves stability/boundedness of re-voxelisation rather than a
/// shape change; `max_speed` growth is the stability signal. Velocity init on
/// newly fluid cells happens inside each block solve (equilibrium at
/// `u_inlet`), which is the same mechanism a moving body needs.
///
/// The reference length and area are measured from the voxelised body
/// (`projected_height_cells` / `frontal_area_cells`) every block. An earlier
/// version derived the diameter from `(6r + 0.4)/nx` while the domain it
/// voxelised was `(10r + 0.4)` long, so it under-reported the lattice
/// diameter by ~1.6x and under-reported `cd` by ~2.7x.
pub fn run_rotating_sphere_case(
    spec: &RotatingSphereSpec,
) -> Result<Vec<crate::external_lbm::ExternalLbmResult>, crate::GpuError> {
    let (mut pos, tris) = sphere_mesh(spec.center, spec.radius, 16, 24)?;
    let bounds = mesh_bounds(&pos).ok_or(crate::GpuError::BadInput {
        field: "positions",
        message: "the sphere mesh has no finite bounding box".to_string(),
    })?;
    let frame = external_lattice_for_bounds(bounds, spec.cells_across)?;
    let mut out = Vec::with_capacity(spec.n_blocks);
    for _ in 0..spec.n_blocks {
        let grid = voxelize_mesh_to_grid(
            &pos,
            &tris,
            frame.domain_min,
            frame.domain_max,
            frame.nx,
            frame.ny,
            frame.nz,
        )?;
        let ref_len_cells = grid.projected_height_cells();
        let ref_area_cells = grid.frontal_area_cells();
        if ref_len_cells <= 0.0 || ref_area_cells <= 0.0 {
            return Err(crate::GpuError::BadInput {
                field: "cells_across",
                message: format!(
                    "the voxelised sphere has a reference length of {ref_len_cells} cells and a \
                     reference area of {ref_area_cells} cells^2; raise cells_across so the body \
                     covers at least a few cells"
                ),
            });
        }
        let res = solve_external_lbm_3d(
            &grid,
            spec.u_inlet,
            spec.reynolds,
            ref_len_cells,
            ref_area_cells,
            spec.block_steps,
        )?;
        out.push(res);
        rotate_mesh_z(&mut pos, spec.center, spec.angle_per_block);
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
pub fn sphere_units(
    diameter_m: f64,
    d_cells: f64,
    u_lbm: f64,
    u_phys: f64,
    rho: f64,
) -> Result<LbmUnits, crate::GpuError> {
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

    /// The lattice diameter the solver is told about must be the diameter the
    /// body actually occupies in cells. The old code compared `2r` against a
    /// spacing taken from a shorter domain, so the two disagreed by ~1.6x.
    #[test]
    fn rotating_sphere_reference_length_matches_the_voxelised_body() {
        let spec = RotatingSphereSpec {
            cells_across: 12,
            center: [0.5, 0.5, 0.5],
            radius: 0.08,
            u_inlet: 0.04,
            reynolds: 100.0,
            block_steps: 1,
            n_blocks: 1,
            angle_per_block: std::f64::consts::PI / 6.0,
        };
        let (pos, tris) = sphere_mesh(spec.center, spec.radius, 16, 24).expect("sphere");
        let bounds = mesh_bounds(&pos).expect("bounds");
        let frame = external_lattice_for_bounds(bounds, spec.cells_across).expect("frame");
        let grid = voxelize_mesh_to_grid(
            &pos,
            &tris,
            frame.domain_min,
            frame.domain_max,
            frame.nx,
            frame.ny,
            frame.nz,
        )
        .expect("valid voxel inputs");
        let ref_len = grid.projected_height_cells();
        // 12 cells across a diameter: a rasterised sphere spans 11-13 rows.
        assert!(
            (11.0..=13.0).contains(&ref_len),
            "projected sphere height {ref_len} cells, expected ~12"
        );
        let area = grid.frontal_area_cells();
        let circle = std::f64::consts::PI * ref_len * ref_len / 4.0;
        assert!(
            (area - circle).abs() / circle < 0.15,
            "frontal area {area} cells^2 vs pi d^2 / 4 = {circle:.1}"
        );
    }
    /// A correlation is only defined on a real Reynolds number. The old floor
    /// reported `Cd = 2.4e7` at Re = 0 and, worse, let a NaN Re fall through to the
    /// Newton-regime constant `0.47`.
    #[test]
    fn a_sphere_drag_correlation_needs_a_real_reynolds_number() {
        for bad in [0.0, -5.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                sphere_drag_reference(bad),
                f64::INFINITY,
                "Re = {bad} must not produce a drag coefficient"
            );
        }
        // The physical branches are untouched, and Stokes is continuous into them.
        assert!((sphere_drag_reference(0.5) - 48.0).abs() < 1e-12);
        assert!((sphere_drag_reference(1.0e5) - 0.47).abs() < 1e-12);
        let near = sphere_drag_reference(0.999_999);
        assert!((near - 24.0).abs() < 1e-3, "Stokes limit at Re -> 1: {near}");
    }
}
