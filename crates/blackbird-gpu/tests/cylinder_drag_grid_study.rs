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

use blackbird_gpu::external_lbm::{ExternalLbmFlow, solve_external_lbm_3d};
use blackbird_gpu::job4_mesh::cylinder_mesh_z;
use blackbird_gpu::voxelize_mesh_to_grid;

/// Published subcritical circular-cylinder drag at Re = 25,000.
const CD_REFERENCE: f64 = 1.2;

struct GridCase {
    n: (usize, usize, usize),
    steps: usize,
    /// Box height in y and z (the blockage direction). The x length stays
    /// 1.2 m; the current S4 grid study uses 1.0 m.
    box_h: f64,
}

fn run_case(case: &GridCase) -> (f64, f64, f64) {
    let (nx, ny, nz) = case.n;
    // Box and body geometry are fixed in metres; only the cell count changes.
    let center = [0.35, 0.5 * case.box_h, 0.5 * case.box_h];
    let radius = 0.08;
    let half_height = 0.24;
    let (pos, tris) = cylinder_mesh_z(center, radius, half_height, 28).expect("analytic cylinder");
    let grid = voxelize_mesh_to_grid(&pos, &tris, [0.0, 0.0, 0.0], [1.2, case.box_h, case.box_h], nx, ny, nz)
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
    // The lattice's own viscosity budget belongs next to the drag.
    // `tau_0 - 1/2 = 3 nu` is the resolved part of the relaxation time; when it
    // is ~1e-4 the Smagorinsky term is the whole dissipation. That is a property
    // of running Re = 25,000 at this inlet speed, not a solver bug, so it is
    // printed instead of being hidden behind one Cd.
    let flow = ExternalLbmFlow::new(0.05, 25_000.0, d_cells).expect("valid lattice flow");
    let tau_resolved = flow.tau_0 - 0.5;
    let res = solve_external_lbm_3d(&grid, 0.05, 25_000.0, d_cells, area, case.steps)
        .expect("external LBM run");
    println!(
        "  {:>3}x{:>3}x{:>3}  {:.1} cells/D  {:>5} steps  Cd = {:.4}  ({:+.1}% vs {:.2})  drift {:.1}%  tau-1/2 = {:.2e}  backend: {}",
        nx,
        ny,
        nz,
        d_cells,
        case.steps,
        res.cd,
        100.0 * (res.cd - CD_REFERENCE) / CD_REFERENCE,
        CD_REFERENCE,
        100.0 * res.cd_window_drift,
        tau_resolved,
        res.backend
    );
    (d_cells, res.cd, tau_resolved)
}

#[test]
#[ignore = "needs a GPU adapter and a few minutes; run with --ignored --nocapture"]
fn cylinder_re25000_drag_grid_study() {
    let cases = [
        GridCase {
            n: (80, 64, 48),
            steps: 2000,
            box_h: 1.0,
        },
        GridCase {
            n: (120, 96, 72),
            steps: 3000,
            box_h: 1.0,
        },
        GridCase {
            n: (160, 128, 96),
            steps: 4000,
            box_h: 1.0,
        },
        GridCase {
            n: (160, 128, 96),
            steps: 8000,
            box_h: 1.0,
        },
        GridCase {
            n: (160, 128, 96),
            steps: 16000,
            box_h: 1.0,
        },
    ];
    println!("Cylinder drag grid study, Re = 25,000 (reference Cd {CD_REFERENCE}):");
    let runs: Vec<(f64, f64, f64)> = cases.iter().map(run_case).collect();
    let cds: Vec<f64> = runs.iter().map(|(_, cd, _)| *cd).collect();
    let cells_per_d = runs.iter().map(|(d, _, _)| *d).collect::<Vec<f64>>();
    let tau_resolved = runs.last().map(|(_, _, t)| *t).unwrap_or(0.0);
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
    let long_change = 100.0 * (cds[4] - cds[3]).abs() / cds[3].max(1e-12);
    println!("  finest grid, 8000 -> 16000 steps: {long_change:.2}%");

    // The finest grid is the result to quote. A 5% band is the S4 gate; a miss
    // here is a finding to report, not something to tune away. The assertion
    // only catches a gross regression, because this study's output (the numbers
    // above) is the evidence and not every grid can be pinned to one value.
    let finest = cds[4];
    let rel = (finest - CD_REFERENCE).abs() / CD_REFERENCE;

    // What the lattice would need to resolve the shear layer itself rather than
    // hand the whole shear rate to the LES term. `tau_0 - 1/2 = 3 nu` and
    // `nu = u d / Re`, so a relaxation-time target fixes the cells per diameter:
    // `d = tau_target * Re / (3 u)`.
    //
    // The target is stated as a fraction of the resolved part: at
    // `tau - 1/2 = 0.05` the molecular term is a sixth of the total relaxation, so
    // the sub-grid model is a correction rather than the whole dissipation. The
    // measurement below uses this run's own `tau_resolved`, not a remembered one:
    // when the flow speed or the Reynolds number changes, the requirement moves.
    let tau_target = 0.05_f64;
    let d_needed = tau_target * 25_000.0 / (3.0 * 0.05);
    let finest_d = cells_per_d[4];
    println!(
        "  resolved-tau: this run has tau-1/2 = {tau_resolved:.2e}; tau-1/2 >= {tau_target} \
         needs {d_needed:.0} cells/D, so the finest grid ({finest_d:.1} cells/D) is \
         {:.0}x short and the Smagorinsky term carries the shear",
        d_needed / finest_d.max(1e-9)
    );
    println!(
        "  S4 gate reachability: a 5% band needs the resolved-tau requirement above; \
         this study CANNOT claim it at {finest_d:.1} cells/D"
    );

    println!(
        "  S4 5% band on the finest, time-refined grid: {} ({:+.1}%)",
        if rel < 0.05 { "met" } else { "NOT met" },
        100.0 * (finest - CD_REFERENCE) / CD_REFERENCE
    );
    // A settled miss is a finding, not a test failure: the gate is reported
    // above and recorded in docs/VALIDATION_GATES.md. The assert below only
    // catches a blown-up or non-finite lattice, so a true miss stays visible
    // in the numbers instead of turning this study red for the wrong reason.
    assert!(
        finest.is_finite() && finest > 0.0 && finest < 5.0,
        "finest-grid Cd {finest:.4} is not a physical lattice result"
    );
}

/// Blockage study (S4 next step): same cells per diameter, same steps, only
/// the box cross-section grows (1.0 -> 1.5 -> 2.0 m, blockage 16% -> 10.7% ->
/// 8% of a 0.16 m diameter). The S4 grid study used the 1.0 m box, so a
/// systematic Cd shift with box size would name blockage as the error source;
/// no shift means the box is not the problem at this resolution. Prints the
/// numbers; asserts only a sanity bound (same 15% as the grid study).
#[test]
#[ignore = "needs a GPU adapter and a few minutes; run with --ignored --nocapture"]
fn cylinder_re25000_blockage_study() {
    let cases = [
        GridCase { n: (120, 96, 72), steps: 4000, box_h: 1.0 },
        GridCase { n: (120, 144, 108), steps: 4000, box_h: 1.5 },
        GridCase { n: (120, 192, 144), steps: 4000, box_h: 2.0 },
    ];
    println!("Cylinder blockage study, Re = 25,000 (reference Cd {CD_REFERENCE}):");
    let mut cds = Vec::new();
    for case in &cases {
        let blockage = 100.0 * 0.16 / case.box_h;
        println!("  box_h = {:.1} m (blockage {blockage:.1}%):", case.box_h);
        let (_, cd, _) = run_case(case);
        cds.push(cd);
    }
    for pair in cds.windows(2) {
        println!("  box-to-box Cd change: {:.2}%", 100.0 * (pair[1] - pair[0]).abs() / pair[0].max(1e-12));
    }
    let spread = cds.iter().cloned().fold(f64::MIN, f64::max) - cds.iter().cloned().fold(f64::MAX, f64::min);
    println!("  Cd spread across box sizes: {spread:.4} ({:.2}% of {CD_REFERENCE})", 100.0 * spread / CD_REFERENCE);
    let rel = (cds[2] - CD_REFERENCE).abs() / CD_REFERENCE;
    println!(
        "  largest-box Cd {} ({:+.1}% vs {CD_REFERENCE}); box effect vs {}: {:+.1}%",
        cds[2],
        100.0 * (cds[2] - CD_REFERENCE) / CD_REFERENCE,
        cds[0],
        100.0 * (cds[2] - cds[0]).abs() / cds[0].max(1e-12)
    );
    assert!(
        rel < 0.15,
        "largest-box Cd {:.4} is {:.2}% from {CD_REFERENCE}, beyond the 15% sanity bound",
        cds[2],
        100.0 * rel
    );
}
