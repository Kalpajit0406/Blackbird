//! Grid study for the external-flow LBM cylinder drag (gate S4 input).
//!
//! `blackbird lbm-job4` reports one Cd on one grid. A single number is not a
//! validation, so this study repeats the same physical case (Re = 25,000,
//! finite cylinder, flow along x) on three resolutions and reports the drag
//! and the change between grids. The convective time is held constant by
//! scaling the step count with the diameter in cells, so a grid change is the
//! only variable.
//!
//! It needs a `wgpu` adapter (a CPU fallback also works, slowly), so it is
//! `#[ignore]`d and run on demand:
//!
//! ```text
//! cargo test -p blackbird-gpu --release --test cylinder_drag_grid_study -- --ignored --nocapture
//! ```

use blackbird_gpu::external_lbm::solve_external_lbm_3d;
use blackbird_gpu::job4_mesh::cylinder_mesh_z;
use blackbird_gpu::voxelize_mesh_to_grid;

/// Published subcritical circular-cylinder drag at Re = 25,000.
const CD_REFERENCE: f64 = 1.2;

struct GridCase {
    n: (usize, usize, usize),
    steps: usize,
}

fn run_case(case: &GridCase) -> f64 {
    let (nx, ny, nz) = case.n;
    // Box and body geometry are fixed in metres; only the cell count changes.
    let center = [0.35, 0.5, 0.5];
    let radius = 0.08;
    let half_height = 0.24;
    let (pos, tris) = cylinder_mesh_z(center, radius, half_height, 28).expect("analytic cylinder");
    let grid = voxelize_mesh_to_grid(&pos, &tris, [0.0, 0.0, 0.0], [1.2, 1.0, 1.0], nx, ny, nz)
        .expect("valid voxel inputs");
    // Reference length and area are measured from the voxelised body, the same
    // way the CLI and MCP entry points do it. Deriving them from `2r / (1.2/nx)`
    // instead would use `nx` spacings where the voxelizer places `nx - 1`, which
    // overstates the area (and understates Cd) by a few percent.
    let d_cells = grid.projected_height_cells();
    let area = grid.frontal_area_cells();
    assert!(
        d_cells > 0.0 && area > 0.0,
        "the {nx}x{ny}x{nz} grid did not resolve the body: d={d_cells} cells, area={area} cells^2"
    );
    let res = solve_external_lbm_3d(&grid, 0.05, 25_000.0, d_cells, area, case.steps)
        .expect("external LBM run");
    println!(
        "  {:>3}x{:>3}x{:>3}  {:.1} cells/D  {:>5} steps  Cd = {:.4}  ({:+.1}% vs {:.2})  drift {:.1}%  backend: {}",
        nx,
        ny,
        nz,
        d_cells,
        case.steps,
        res.cd,
        100.0 * (res.cd - CD_REFERENCE) / CD_REFERENCE,
        CD_REFERENCE,
        100.0 * res.cd_window_drift,
        res.backend
    );
    res.cd
}

#[test]
#[ignore = "needs a GPU adapter and a few minutes; run with --ignored --nocapture"]
fn cylinder_re25000_drag_grid_study() {
    let cases = [
        GridCase {
            n: (80, 64, 48),
            steps: 2000,
        },
        GridCase {
            n: (120, 96, 72),
            steps: 3000,
        },
        GridCase {
            n: (160, 128, 96),
            steps: 4000,
        },
        GridCase {
            n: (160, 128, 96),
            steps: 8000,
        },
    ];
    println!("Cylinder drag grid study, Re = 25,000 (reference Cd {CD_REFERENCE}):");
    let cds: Vec<f64> = cases.iter().map(run_case).collect();
    let spatial = &cds[..3];

    for pair in spatial.windows(2) {
        let change = 100.0 * (pair[1] - pair[0]).abs() / pair[0].max(1e-12);
        println!("  grid-to-grid change: {change:.2}%");
    }
    let spread = spatial.iter().cloned().fold(f64::MIN, f64::max)
        - spatial.iter().cloned().fold(f64::MAX, f64::min);
    println!(
        "  spread across the three grids: {spread:.4} ({:.2}% of {CD_REFERENCE})",
        100.0 * spread / CD_REFERENCE
    );
    let time_change = 100.0 * (cds[3] - cds[2]).abs() / cds[2].max(1e-12);
    println!("  finest grid, 4000 -> 8000 steps: {time_change:.2}%");

    // The finest grid is the result to quote. A 5% band is the S4 gate; a miss
    // here is a finding to report, not something to tune away. The assertion
    // only catches a gross regression, because this study's output (the numbers
    // above) is the evidence and not every grid can be pinned to one value.
    let finest = cds[3];
    let rel = (finest - CD_REFERENCE).abs() / CD_REFERENCE;
    println!(
        "  S4 5% band on the finest, time-refined grid: {}",
        if rel < 0.05 { "met" } else { "NOT met" }
    );
    assert!(
        rel < 0.15,
        "finest-grid Cd {finest:.4} is {:.2}% from {CD_REFERENCE}, beyond the 15% sanity bound",
        100.0 * rel
    );
}
