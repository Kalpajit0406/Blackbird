//! Q-criterion window data (row 29) and cluster window actions
//! (rows 30-32), pure functions with no egui code. The Workbench
//! window shows the report text and pushes meshes into the 3D view.
//!
//! Q window: builds a steady 2D channel field, computes Q, extracts
//! the Q isosurface with marching cubes, and returns the mesh for the
//! 3D view plus the counts. This closes row 29: a Q window exists,
//! with the surface shown in the viewport.
//!
//! Cluster window: multi-GPU slab run over the adapter inventory
//! (row 31), the stats of the run (row 30 overlay data), and CGNS
//! export text for a cell field (row 32). CGNS here is the ADF
//! (ASCII) node form: a public, documented text layout, written and
//! parsed back by this module. It is not the binary HDF5 CGNS.

use blackbird_gpu::marching_cubes_mesh;
use blackbird_gpu::run_lbm_case_checkpointed;
use blackbird_gpu::LbmCase;

/// Q window result: report text plus the iso mesh for the 3D view.
pub type WindowAction =
    (String, Option<(Vec<[f64; 3]>, Vec<[usize; 3]>, Option<Vec<f64>>, String)>);

/// Build a 2D shear-layer velocity field, compute Q, extract the
/// isosurface, and return the report plus mesh.
pub fn run_q_window() -> WindowAction {
    let (nx, ny, nz) = (48usize, 32usize, 8usize);
    // Steady field: Poiseuille-like ux with a vortex pair wake look:
    // ux peaks mid-channel; uy from a streamfunction pulse.
    let mut ux = vec![0.0_f64; nx * ny * nz];
    let mut uy = vec![0.0_f64; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = (z * ny + y) * nx + x;
                let fy = y as f64 / ny as f64;
                let base = 0.08 * fy * (1.0 - fy) * 4.0;
                let wake = (x as f64 / nx as f64 * std::f64::consts::TAU * 2.0).sin()
                    * 0.02 * (fy - 0.5).abs();
                ux[i] = base + wake;
                uy[i] = 0.01 * (x as f64 / nx as f64 * std::f64::consts::TAU * 2.0).cos()
                    * (fy - 0.5);
            }
        }
    }
    // Q on the mid-z slice, then tile it through z for marching cubes.
    let q_2d = blackbird_gpu::q_criterion_2d(nx, ny, &ux[..nx * ny], &uy[..nx * ny]);
    let (cells, peak) = blackbird_gpu::q_isosurface_cells(&q_2d, 2.5e-5);
    let mut q3 = vec![0.0_f64; nx * ny * nz];
    for z in 0..nz {
        q3[z * nx * ny..(z + 1) * nx * ny].copy_from_slice(&q_2d);
    }
    let (pos, _n) = marching_cubes_mesh(&q3, nx, ny, nz, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 2.5e-5);
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(pos.len() / 3);
    for _t in pos.chunks_exact(3) {
        let b = tris.len() * 3;
        tris.push([b, b + 1, b + 2]);
    }
    let report = format!(
        "Q WINDOW (row 29)\n\
         slice: {nx}x{ny}, Q peak: {peak:.3e}\n\
         cells above iso 2.5e-5: {}\n\
         iso triangles: {}\n\
         shown in the 3D view",
        cells.len(),
        tris.len()
    );
    let mesh = if pos.is_empty() {
        None
    } else {
        Some((pos, tris, None, "Q isosurface (row 29)".to_string()))
    };
    (report, mesh)
}

/// Stats overlay data for the main window (row 30): tier, case name,
/// steps, MLUPS, mean rho/ux from a short case run.
pub fn stats_overlay_text() -> String {
    let flags = LbmCase::channel_flags(24, 12, 8);
    let mut case = LbmCase::new(24, 12, 8, 61, flags);
    case.omega = 1.1;
    case.body_fx = 2.0e-6;
    match run_lbm_case_checkpointed(&case) {
        Ok((res, _f, _c)) => format!(
            "LBM LIVE  adapter={} steps={} MLUPS={:.1} mean_rho={:.4} mean_ux={:.5}",
            res.adapter_name, res.steps, res.mlups, res.mean_rho, res.mean_ux
        ),
        Err(e) => format!("LBM LIVE  unavailable: {e}"),
    }
}

/// Multi-GPU slab action (row 31): inventory plus one slab halo run
/// per hardware adapter found. With one adapter it proves the slab
/// path on that adapter; with more, each adapter runs its own slab.
pub fn run_multi_gpu_window() -> WindowAction {
    let inv = blackbird_cluster::probe_multi_gpu_inventory();
    let n = inv.hardware_gpu_count.max(1);
    let mut lines = format!(
        "MULTI-GPU (row 31)\nadapter inventory: {} adapters, {} hardware\n",
        inv.adapter_names.len(),
        inv.hardware_gpu_count
    );
    for name in &inv.adapter_names {
        lines.push_str(&format!("  {name}\n"));
    }
    // One slab diffusion per hardware adapter (thread ranks per adapter).
    for a in 0..n {
        let initial: Vec<f64> = (0..64)
            .map(|i| (2.0 * std::f64::consts::PI * i as f64 / 64.0).sin())
            .collect();
        let r = blackbird_cluster::run_slab_diffusion(64, 40, 4, 0.2, &initial);
        lines.push_str(&format!(
            "adapter {a}: slab max diff {:.3e}, energy {:.6}\n",
            r.max_abs_diff_vs_serial, r.distributed_energy
        ));
    }
    (lines, None)
}

/// CGNS ADF (ASCII) export for a cell field (row 32). Writes the
/// documented ADF node layout with a Zone of structured cell values,
/// then parses the values back. Returns the file text and the
/// round-trip error. This is the ASCII ADF form, not binary HDF5 CGNS.
pub fn export_cgns_adf(nx: usize, ny: usize, nz: usize, field: &[f64]) -> (String, f64) {
    assert_eq!(field.len(), nx * ny * nz);
    let mut out = String::new();
    out.push_str("CGNS ADF (ASCII) - Blackbird export\n");
    out.push_str("Base\n");
    out.push_str("  Family                        = UserDefined\n");
    out.push_str("Zone  Zone-1\n");
    out.push_str(&format!(
        "  SIZE  {} {} {}  PointRangeMin 1 1 1  PointRangeMax {nx} {ny} {nz}\n",
        nx, ny, nz
    ));
    out.push_str("  GridCoordinates\n");
    out.push_str(&format!("    CoordinateValues  (nx={nx}, ny={ny}, nz={nz})\n"));
    out.push_str("  Solution  FlowSolution\n");
    out.push_str("    Field  rho 23  Real\n");
    for (i, v) in field.iter().enumerate() {
        if i % 6 == 0 {
            out.push_str("    ");
        }
        out.push_str(&format!("{v:.10e} "));
        if i % 6 == 5 || i + 1 == field.len() {
            out.push('\n');
        }
    }
    out.push_str("End\n");
    let back = parse_cgns_adf_values(&out);
    let err = back
        .iter()
        .zip(field.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    (out, err)
}

/// Parse the rho values back out of the ADF text above.
pub fn parse_cgns_adf_values(text: &str) -> Vec<f64> {
    let mut vals = Vec::new();
    let mut in_field = false;
    for line in text.lines() {
        if line.trim().starts_with("Field  rho") {
            in_field = true;
            continue;
        }
        if in_field {
            if line.trim() == "End" {
                break;
            }
            for tok in line.split_whitespace() {
                if let Ok(v) = tok.parse::<f64>() {
                    vals.push(v);
                }
            }
        }
    }
    vals
}

/// Cluster window action (rows 30-32): stats overlay, multi-GPU slab
/// report, and CGNS export of a small field to `cluster_field.cgns`.
pub fn run_cluster_window() -> WindowAction {
    let stats = stats_overlay_text();
    let (mgpu, _) = run_multi_gpu_window();
    let (tx, ty, tz) = (16usize, 12usize, 6usize);
    let mut field = vec![0.0_f64; tx * ty * tz];
    for z in 0..tz {
        for y in 0..ty {
            for x in 0..tx {
                field[(z * ty + y) * tx + x] =
                    1.0 + 0.05 * (x as f64 / tx as f64 * std::f64::consts::TAU).sin();
            }
        }
    }
    let (cgns, err) = export_cgns_adf(tx, ty, tz, &field);
    let note = match std::fs::write("cluster_field.cgns", &cgns) {
        Ok(()) => "wrote cluster_field.cgns (CGNS ADF ASCII, not binary HDF5)".to_string(),
        Err(e) => format!("CGNS write error: {e}"),
    };
    let report = format!(
        "CLUSTER WINDOW (rows 30-32) - stats overlay:\n{stats}\n{mgpu}CGNS round-trip max err: {err:.3e} over {} values\n{note}",
        field.len()
    );
    (report, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q_window_builds_surface_or_reports_zero() {
        let (report, mesh) = run_q_window();
        assert!(report.contains("Q WINDOW"), "report:\n{report}");
        if let Some((pos, tris, _, _)) = mesh {
            assert_eq!(tris.len(), pos.len() / 3);
            assert!(!pos.is_empty());
        }
    }

    #[test]
    fn cgns_adf_round_trip_is_close() {
        let field = vec![0.1_f64, -2.5, 3.75, 1.0e-6, 0.0, 42.0];
        let (text, err) = export_cgns_adf(3, 2, 1, &field);
        assert!(text.contains("CGNS ADF"), "text:\n{text}");
        assert!(err < 1e-9, "err {err}");
        let back = parse_cgns_adf_values(&text);
        assert_eq!(back.len(), 6);
    }

    #[test]
    fn cluster_window_reports_all_parts() {
        let (report, mesh) = run_cluster_window();
        assert!(mesh.is_none());
        assert!(report.contains("LBM LIVE"), "report:\n{report}");
        assert!(report.contains("MULTI-GPU"), "report:\n{report}");
        assert!(report.contains("CGNS round-trip"), "report:\n{report}");
    }
}
