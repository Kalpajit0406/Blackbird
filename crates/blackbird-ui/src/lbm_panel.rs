//! LBM Job 7-10 panel support: pure actions for the Workbench window.
//!
//! This module holds no egui code. Servers call the action functions,
//! show the report text, and push any returned mesh into the 3D view
//! through the existing `pending_snapshot` path. The UI holds no
//! solver logic: every number here comes from `blackbird-gpu` or
//! `blackbird-cluster`.

use blackbird_cluster::{export_field_vtk, run_job9_report, run_truth_sweep};
use blackbird_gpu::{
    LbmCase, marching_cubes_mesh, mesh_signed_volume, mesh_total_area,
    run_lbm_case_checkpointed, run_lbm_case_from_checkpoint, sphere_mesh, voxelize_mesh_gpu,
    voxelize_mesh_to_grid,
};

/// One action result: report text for the panel, plus an optional
/// triangle mesh `(positions, triangles, scalars, label)` to push
/// into the 3D view.
pub type PanelAction = (String, Option<(Vec<[f64; 3]>, Vec<[usize; 3]>, Option<Vec<f64>>, String)>);

fn channel_case(steps: u32) -> LbmCase {
    let flags = LbmCase::channel_flags(24, 12, 8);
    let mut case = LbmCase::new(24, 12, 8, steps, flags);
    case.omega = 1.1;
    case.body_fx = 2.0e-6;
    case
}

/// Job 7 action: voxelize a sphere mesh on the GPU, compare it to the
/// CPU voxelizer, and build the marching-cubes surface of the sphere.
/// Returns the surface mesh for the 3D view.
pub fn run_voxel_and_surface() -> PanelAction {
    let (center, radius) = ([1.6_f64, 1.6, 1.6], 0.5_f64);
    let (pos, tris) = sphere_mesh(center, radius, 24, 32);
    let domain_min = [0.8_f64, 0.8, 0.8];
    let domain_max = [2.4_f64, 2.4, 2.4];
    let (nx, ny, nz) = (48usize, 40usize, 40usize);

    let cpu = voxelize_mesh_to_grid(&pos, &tris, domain_min, domain_max, nx, ny, nz);
    let gpu = match voxelize_mesh_gpu(&pos, &tris, domain_min, domain_max, nx, ny, nz) {
        Ok(g) => g,
        Err(e) => {
            return (
                format!("GPU voxelizer failed: {e}\nCPU solid cells: {}", cpu.solid_count),
                None,
            );
        }
    };

    let mismatch = cpu
        .flags
        .iter()
        .zip(gpu.grid.flags.iter())
        .filter(|(a, b)| a != b)
        .count();
    let wall_err = cpu
        .wall_q
        .iter()
        .zip(gpu.grid.wall_q.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    // Signed-distance field of the sphere, then marching cubes at 0.
    let dx = (domain_max[0] - domain_min[0]) / (nx - 1) as f64;
    let dy = (domain_max[1] - domain_min[1]) / (ny - 1) as f64;
    let dz = (domain_max[2] - domain_min[2]) / (nz - 1) as f64;
    let mut sdf = vec![0.0_f64; nx * ny * nz];
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let x = domain_min[0] + ix as f64 * dx;
                let y = domain_min[1] + iy as f64 * dy;
                let z = domain_min[2] + iz as f64 * dz;
                let d = ((x - center[0]).powi(2)
                    + (y - center[1]).powi(2)
                    + (z - center[2]).powi(2))
                    .sqrt();
                sdf[(iz * ny + iy) * nx + ix] = d - radius;
            }
        }
    }
    let (mc_pos, _mc_normals) = marching_cubes_mesh(&sdf, nx, ny, nz, domain_min, [dx, dy, dz], 0.0);
    let mut mc_tris: Vec<[usize; 3]> = Vec::with_capacity(mc_pos.len() / 3);
    for _t in mc_pos.chunks_exact(3) {
        let b = mc_tris.len() * 3;
        mc_tris.push([b, b + 1, b + 2]);
    }
    let vol = mesh_signed_volume(&mc_pos).abs();
    let exact_vol = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3);
    let area = mesh_total_area(&mc_pos);
    let exact_area = 4.0 * std::f64::consts::PI * radius * radius;

    let report = format!(
        "JOB7 voxelizer + surface (sphere r={radius}, grid {nx}x{ny}x{nz})\n\
         adapter: {}\n\
         triangles in: {}\n\
         CPU solid cells: {}\n\
         GPU solid cells: {} ({:.2} ms)\n\
         flag mismatches: {mismatch}\n\
         wall_q max err: {wall_err:.3e}\n\
         marching cubes: {} triangles\n\
         volume: {:.5} vs exact {:.5} (rel err {:.2}%)\n\
         area: {:.5} vs exact {:.5} (rel err {:.2}%)",
        gpu.adapter_name,
        tris.len(),
        cpu.solid_count,
        gpu.grid.solid_count,
        gpu.elapsed_ms,
        mc_tris.len(),
        vol,
        exact_vol,
        (vol - exact_vol).abs() / exact_vol * 100.0,
        area,
        exact_area,
        (area - exact_area).abs() / exact_area * 100.0,
    );
    let mesh = if mc_pos.is_empty() {
        None
    } else {
        Some((mc_pos, mc_tris, None, "Job 7 marching cubes: sphere".to_string()))
    };
    (report, mesh)
}

/// Job 8 action: run a continuous case and a checkpoint-restart case.
/// The hash gate must match exactly. Returns no mesh.
pub fn run_checkpoint_gate() -> PanelAction {
    let steps_total = 61_u32;
    let split = 37_u32;

    let continuous = match run_lbm_case_checkpointed(&channel_case(steps_total)) {
        Ok(v) => v,
        Err(e) => return (format!("continuous run failed: {e}"), None),
    };
    let (cont_result, _cont_f, cont_ckpt) = continuous;

    let first = match run_lbm_case_checkpointed(&channel_case(split)) {
        Ok(v) => v,
        Err(e) => return (format!("first-leg run failed: {e}"), None),
    };
    let (_first_result, _first_f, ckpt) = first;
    let mid_hash = ckpt.state_hash();

    let mut second_case = channel_case(steps_total - split);
    let second = match run_lbm_case_from_checkpoint(&mut second_case, &ckpt) {
        Ok(v) => v,
        Err(e) => return (format!("restart run failed: {e}"), None),
    };
    let (_second_result, _second_f, final_ckpt) = second;

    let hash_equal = final_ckpt.state_hash() == cont_ckpt.state_hash();
    let differing = final_ckpt
        .lo
        .iter()
        .zip(cont_ckpt.lo.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
        + final_ckpt
            .hi
            .iter()
            .zip(cont_ckpt.hi.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    let max_diff = final_ckpt
        .lo
        .iter()
        .zip(cont_ckpt.lo.iter())
        .chain(final_ckpt.hi.iter().zip(cont_ckpt.hi.iter()))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    let report = format!(
        "JOB8 checkpoint/restart gate (split {split} + {} = {steps_total} steps)\n\
         adapter: {}\n\
         continuous hash: {:016x}\n\
         mid hash ({} steps): {:016x}\n\
         restored hash: {:016x}\n\
         hash equal: {hash_equal}\n\
         differing stored values: {differing} of {}\n\
         max abs diff: {max_diff}\n\
         continuous mean_rho: {:.6}, MLUPS: {:.1}",
        steps_total - split,
        cont_result.adapter_name,
        cont_ckpt.state_hash(),
        split,
        mid_hash,
        final_ckpt.state_hash(),
        cont_ckpt.stored_len(),
        cont_result.mean_rho,
        cont_result.mlups,
    );
    (report, None)
}

/// Job 9 action: run the slab report and export an analytic field as
/// VTK text. Also writes `job9_field.vtk` in the working folder.
/// Returns no mesh.
pub fn run_slab_and_export() -> PanelAction {
    let report = run_job9_report();
    let slab = &report.slab;
    let text = format!(
        "JOB9 slab + export\n\
         slab: {} cells, {} steps, {} ranks\n\
         max diff vs serial: {:.3e}\n\
         serial energy: {:.6}\n\
         distributed energy: {:.6}\n\
         slab cell counts: {:?}\n\
         GPU adapters: {} (hardware {} )\n\
         VTK round-trip max err: {:.3e} over {} values\n\
         SU2 cfg present: {}",
        slab.nx,
        slab.steps,
        slab.ranks,
        slab.max_abs_diff_vs_serial,
        slab.serial_energy,
        slab.distributed_energy,
        slab.slab_cell_counts,
        report.inventory.adapter_names.join("; "),
        report.inventory.hardware_gpu_count,
        report.vtk_roundtrip_max_err,
        report.vtk_values,
        report.su2_cfg_present,
    );

    // Export one analytic density-like field as VTK legacy text.
    let (tx, ty, tz) = (24usize, 16usize, 10usize);
    let mut field = vec![0.0_f64; tx * ty * tz];
    for z in 0..tz {
        for y in 0..ty {
            for x in 0..tx {
                field[(z * ty + y) * tx + x] =
                    1.0 + 0.1 * (x as f64 / tx as f64 * std::f64::consts::TAU).sin();
            }
        }
    }
    let vtk = export_field_vtk(
        "Blackbird LBM field (Job 9 panel export)",
        tx, ty, tz,
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        "rho",
        &field,
    );
    let note = match std::fs::write("job9_field.vtk", &vtk) {
        Ok(()) => "wrote job9_field.vtk".to_string(),
        Err(e) => format!("VTK write error: {e}"),
    };
    (format!("{text}\n{note}"), None)
}

/// Job 10 action: run the truth sweep and list every row label.
pub fn run_truth_panel() -> PanelAction {
    let t = run_truth_sweep();
    let mut out = format!(
        "JOB10 truth sweep (GPU gates are named, not re-run here: {})\n\
         slab max diff: {:.3e}\n\
         VTK round-trip max err: {:.3e}\n\
         FP16 round trip ok: {}\n\
         largest cubic FP16 55B: {}^3\n\
         largest cubic FP32 96B: {}^3\n",
        t.gpu_gates_rerun_here,
        t.slab_max_diff,
        t.vtk_roundtrip_max_err,
        t.fp16_roundtrip_ok,
        t.largest_cubic_fp16_55b,
        t.largest_cubic_fp32_96b,
    );
    for row in &t.rows {
        out.push_str(&format!("row {:>2}: {:<18} {}\n", row.row, row.label, row.evidence));
    }
    (out, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job7_action_returns_report_and_mesh() {
        let (report, mesh) = run_voxel_and_surface();
        assert!(report.contains("flag mismatches: 0"), "report:\n{report}");
        assert!(report.contains("marching cubes:"), "report:\n{report}");
        let mesh = mesh.expect("surface mesh");
        assert!(!mesh.0.is_empty());
        assert_eq!(mesh.1.len(), mesh.0.len() / 3);
    }

    #[test]
    fn job8_action_hash_gate_matches() {
        let (report, mesh) = run_checkpoint_gate();
        assert!(mesh.is_none());
        assert!(report.contains("hash equal: true"), "report:\n{report}");
        assert!(
            report.contains("differing stored values: 0"),
            "report:\n{report}"
        );
    }

    #[test]
    fn job9_action_reports_slab_and_export() {
        let (report, mesh) = run_slab_and_export();
        assert!(mesh.is_none());
        assert!(report.contains("max diff vs serial:"), "report:\n{report}");
        assert!(report.contains("VTK round-trip max err:"), "report:\n{report}");
    }

    #[test]
    fn job10_action_lists_all_rows() {
        let (report, mesh) = run_truth_panel();
        assert!(mesh.is_none());
        assert!(report.contains("row  1:"), "report:\n{report}");
        assert!(report.contains("row 39:"), "report:\n{report}");
    }
}
