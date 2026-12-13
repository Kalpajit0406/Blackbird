//! Q-criterion window data (row 29) and cluster window actions
//! (rows 30-32), pure functions with no egui code. The Workbench
//! window shows the report text and pushes meshes into the 3D view.
//!
//! Q window: runs the live `Re = 100` cylinder LBM stepper (Phase L1) to
//! shedding onset, takes the solved 2D velocity slice, uses its
//! Q-criterion field, and extracts the iso-surface for the 3D view.
//! The Q field is therefore the Q of an actual solved flow, not of an
//! analytic sketch; the report names the grid, the step count and the
//! adapter so the provenance is visible.
//!
//! Cluster window: multi-GPU slab run over the adapter inventory
//! (row 31), the stats of the run (row 30 overlay data), and a text
//! field dump for a cell field (row 32). That dump is the ADF-style
//! ASCII node sketch documented on `export_cgns_adf`; it is not a
//! conforming CGNS file.

use blackbird_gpu::marching_cubes_mesh;
use blackbird_gpu::run_lbm_case_checkpointed;
use blackbird_gpu::LbmCase;
use blackbird_live::cylinder::CylinderLiveStepper;
use blackbird_live::{LiveFieldSnapshot, LiveStepper};

/// Q window result: report text plus the iso mesh for the 3D view.
pub type WindowAction =
    (String, Option<(Vec<[f64; 3]>, Vec<[usize; 3]>, Option<Vec<f64>>, String)>);

/// Grid, substep count and frame budget for the Q window's cylinder run.
/// Smaller than the L1 verification grid so a UI click stays quick; the
/// physics is the same stepper.
const Q_NX: usize = 192;
const Q_NY: usize = 128;
const Q_SUBSTEPS: usize = 30;
const Q_FRAMES: usize = 160;
/// Iso level as a fraction of the peak Q in the solved field.
const Q_ISO_FRACTION: f64 = 0.25;

/// Run the live cylinder stepper, compute Q on the solved slice, extract
/// the iso-surface, and return the report plus mesh.
///
/// Returns a report-only result (no mesh) when the stepper cannot start or
/// when the solved field has no positive Q peak; nothing is invented to
/// fill the gap.
pub fn run_q_window() -> WindowAction {
    let mut stepper = match CylinderLiveStepper::new(
        Q_NX,
        Q_NY,
        1,
        100.0,
        0.05,
        Q_SUBSTEPS,
        0.01,
    ) {
        Ok(s) => s,
        Err(e) => {
            return (
                format!("Q WINDOW\ncylinder stepper unavailable: {e}\nno field was computed"),
                None,
            );
        }
    };

    let mut last: Option<LiveFieldSnapshot> = None;
    let mut wall_ms = 0.0_f64;
    for _ in 0..Q_FRAMES {
        match stepper.step() {
            Ok(out) => {
                wall_ms += out.wall_time_ms;
                last = Some(out.field);
            }
            Err(e) => {
                return (format!("Q WINDOW\nstepper failed at frame: {e}"), None);
            }
        }
    }
    let label = stepper.fidelity_label();
    let (nx, ny, q_2d) = match last {
        Some(LiveFieldSnapshot::Flow2dSlice { nx, ny, q_crit, .. }) => (nx, ny, q_crit),
        _ => {
            return (
                "Q WINDOW\nstepper returned no 2D flow slice".to_string(),
                None,
            );
        }
    };

    let peak = q_2d.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    if !peak.is_finite() || peak <= 0.0 {
        return (
            format!(
                "Q WINDOW\nslice {nx}x{ny} over {Q_FRAMES} frames ({Q_SUBSTEPS} LBM steps each)\n\
                 peak Q = {peak:.3e}: the flow has no rotation-dominated region yet, \
                 so there is no iso-surface to show\n{label}"
            ),
            None,
        );
    }
    let iso = Q_ISO_FRACTION * peak;
    let (cells, _peak) = blackbird_gpu::q_isosurface_cells(&q_2d, iso);

    // Tile the 2D slice through z so marching cubes sees a slab.
    let nz = 8usize;
    let mut q3 = vec![0.0_f64; nx * ny * nz];
    for z in 0..nz {
        q3[z * nx * ny..(z + 1) * nx * ny].copy_from_slice(&q_2d);
    }
    let (pos, _n) = marching_cubes_mesh(
        &q3,
        nx,
        ny,
        nz,
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        iso,
    );
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(pos.len() / 3);
    for _t in pos.as_chunks::<3>().0 {
        let b = tris.len() * 3;
        tris.push([b, b + 1, b + 2]);
    }
    let report = format!(
        "Q WINDOW\n\
         solved cylinder Re=100 field: {nx}x{ny}, {Q_FRAMES} frames x {Q_SUBSTEPS} LBM steps \
         ({:.2} s wall)\n\
         Q peak: {peak:.3e}, iso at {:.0}% of peak ({iso:.3e})\n\
         cells above iso: {}\n\
         iso triangles: {} (the 2-D slice tiled {nz} cells deep, so the surface is an \
         extrusion of a planar field, not a 3-D volume)\n\
         {label}",
        wall_ms / 1000.0,
        Q_ISO_FRACTION * 100.0,
        cells.len(),
        tris.len()
    );
    let mesh = if pos.is_empty() {
        None
    } else {
        Some((
            pos,
            tris,
            None,
            "Q isosurface of the solved 2-D cylinder slice".to_string(),
        ))
    };
    (report, mesh)
}

/// Grid and time budget for the true 3-D Q-criterion window.
///
/// The Q-criterion of a 2-D slice cannot be the Q of a 3-D field: it never forms
/// `du/dz`, `dw/dz` or `dw/dy`, so three of the nine velocity-gradient entries
/// are missing by construction. This configuration runs the cylinder on a
/// **3-D** lattice (`nz = 24`) on the CPU kernel, which keeps `u_z` on the
/// host, and forms Q from the full 3x3 tensor.
///
/// The lattice is deliberately smaller than the live `192x128` slice: the cost
/// scales with `nz`, and the CPU kernel is the only backend whose readback
/// carries the spanwise velocity.
#[derive(Debug, Clone, Copy)]
pub struct Q3dConfig {
    /// Cells along the stream.
    pub nx: usize,
    /// Cells across the stream.
    pub ny: usize,
    /// Cells along the extruded span. Must be at least 4 for a `z` gradient.
    pub nz: usize,
    /// Frames of [`Self::substeps`] lattice steps each.
    pub frames: usize,
    /// Lattice steps per frame.
    pub substeps: usize,
    /// Reynolds number based on the cylinder diameter.
    pub re: f64,
    /// Inlet lattice velocity, in lattice units (well below the `0.3` bound).
    pub u_inlet: f64,
}

impl Q3dConfig {
    /// The grid the window's button runs: a 13-cell-diameter cylinder.
    pub fn shipped() -> Self {
        Self {
            nx: 96,
            ny: 64,
            nz: 24,
            frames: 50,
            substeps: 30,
            re: 100.0,
            u_inlet: 0.1,
        }
    }

    /// A smaller, faster grid for the gate. Same code path, same kernel, same
    /// tensor; a 5.5-cell-diameter cylinder, so the wake is coarser than the
    /// shipped grid and the numbers below are the gate's own, not the button's.
    pub fn gate() -> Self {
        Self {
            nx: 64,
            ny: 48,
            nz: 24,
            // 600 steps at 0.1 lattice units over a 5.5-cell diameter is about
            // eleven diameters of travel: the wake has separated by then, which
            // is what puts a positive Q in the field. `MAX_LATTICE_INLET_VELOCITY`
            // is 0.1, so this is the fastest this gate can run.
            frames: 20,
            substeps: 30,
            re: 100.0,
            u_inlet: 0.1,
        }
    }

    fn radius_cells(&self) -> f64 {
        // The live slice's 6-cell radius at 128 cells across, scaled to this
        // grid, so the blockage fraction matches the L1 setup.
        6.0 * (self.ny as f64 / 128.0)
    }
}

/// Run the cylinder on a 3-D lattice and return Q from the full tensor.
///
/// The isosurface is marching cubes over the solver's own `nx x ny x nz` cells.
/// The locus is still spanwise invariant, because the cylinder the lattice
/// flags build is extruded along `z` - that is a property of the case, and the
/// report states the measured `z` variation instead of claiming a 3-D wake the
/// geometry cannot produce.
pub fn run_q_window_3d(cfg: &Q3dConfig) -> WindowAction {
    if cfg.nz < 4 {
        return (
            format!(
                "Q WINDOW (3-D)\nnz = {} is too thin for a spanwise gradient; \
                 no field was computed",
                cfg.nz
            ),
            None,
        );
    }
    let r = cfg.radius_cells();
    if !(r.is_finite() && r > 0.0) {
        return (
            format!("Q WINDOW (3-D)\ncylinder radius {r} cells is not a length; no field was computed"),
            None,
        );
    }
    let cx = cfg.nx as f64 * 0.25;
    let cy = cfg.ny as f64 * 0.5;
    let mut stepper = match blackbird_gpu::CylinderLbmStepper::new_cpu_only(
        cfg.nx,
        cfg.ny,
        cfg.nz,
        cx,
        cy,
        r,
        cfg.re,
        cfg.u_inlet,
    ) {
        Ok(s) => s,
        Err(e) => {
            return (
                format!("Q WINDOW (3-D)\ncylinder stepper unavailable: {e}\nno field was computed"),
                None,
            );
        }
    };

    let started = std::time::Instant::now();
    let mut last_max_speed = 0.0_f64;
    let mut last_min_rho = f64::NAN;
    for _ in 0..cfg.frames {
        match stepper.step_n(cfg.substeps) {
            Ok(d) => {
                last_max_speed = d.max_speed;
                last_min_rho = d.min_rho;
            }
            Err(e) => {
                return (format!("Q WINDOW (3-D)\nstepper failed at frame: {e}"), None);
            }
        }
    }
    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
    let field = match stepper.velocity_field_3d() {
        Ok(f) => f,
        Err(e) => {
            return (
                format!("Q WINDOW (3-D)\nthe solved field could not be read: {e}"),
                None,
            );
        }
    };
    let q3 = blackbird_gpu::q_criterion_3d(
        field.nx,
        field.ny,
        field.nz,
        &field.ux,
        &field.uy,
        &field.uz,
    );
    let peak = q3.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let steps = cfg.frames * cfg.substeps;
    let header = format!(
        "Q WINDOW (3-D)\n\
         solved cylinder Re={} on {}x{}x{} lattice cells, {steps} steps ({:.2} s wall, CPU kernel \
         with the full-field readback)\n\
         inlet {:.3} lattice units, cylinder diameter {:.1} cells, min rho {:.4}, peak speed {:.4}",
        cfg.re,
        field.nx,
        field.ny,
        field.nz,
        wall_ms / 1000.0,
        cfg.u_inlet,
        2.0 * r + 1.0,
        last_min_rho,
        last_max_speed
    );
    if !peak.is_finite() || peak <= 0.0 {
        return (
            format!(
                "{header}\n\
                 peak Q = {peak:.3e} from the full 3x3 tensor: the flow has no \
                 rotation-dominated region yet, so there is no iso-surface to show"
            ),
            None,
        );
    }
    let iso = Q_ISO_FRACTION * peak;
    let (cells, _peak) = blackbird_gpu::q_isosurface_cells(&q3, iso);
    let (pos, _n) = marching_cubes_mesh(
        &q3,
        field.nx,
        field.ny,
        field.nz,
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        iso,
    );
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(pos.len() / 3);
    for _t in pos.as_chunks::<3>().0 {
        let b = tris.len() * 3;
        tris.push([b, b + 1, b + 2]);
    }

    // Is the field spanwise invariant? Measure it rather than assume it: the
    // largest |Q(z+1) - Q(z)| between neighbouring planes, and the largest
    // |u_z| anywhere. A cylinder extruded along z should give ~0 for both, and
    // the report says which it is.
    let plane = field.nx * field.ny;
    let mut max_plane_jump = 0.0_f64;
    let mut max_uz = 0.0_f64;
    for z in 0..field.nz {
        let zn = (z + 1) % field.nz;
        for i in 0..plane {
            let d = (q3[zn * plane + i] - q3[z * plane + i]).abs();
            if d > max_plane_jump {
                max_plane_jump = d;
            }
        }
    }
    for &w in &field.uz {
        if w.abs() > max_uz {
            max_uz = w.abs();
        }
    }
    let invariance = max_plane_jump / peak;

    let report = format!(
        "{header}\n\
         Q peak: {peak:.3e} (full 3x3 tensor), iso at {:.0}% of peak ({iso:.3e})\n\
         cells above iso: {}\n\
         iso triangles: {} from marching cubes over the solver's own {}x{}x{} cells\n\
         spanwise variation: max |Q(z+1) - Q(z)| = {max_plane_jump:.3e} ({:.4} of peak), \
         max |u_z| = {max_uz:.3e}: the extruded cylinder's field is spanwise invariant to \
         this level, so the surface is an extrusion of a 2-D flow - measured, not assumed",
        Q_ISO_FRACTION * 100.0,
        cells.len(),
        tris.len(),
        field.nx,
        field.ny,
        field.nz,
        invariance
    );
    let mesh = if pos.is_empty() {
        None
    } else {
        Some((
            pos,
            tris,
            None,
            format!(
                "Q isosurface of the solved 3-D cylinder field ({}x{}x{}, full 3x3 tensor)",
                field.nx, field.ny, field.nz
            ),
        ))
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
        let r = match blackbird_cluster::run_slab_diffusion(64, 40, 4, 0.2, &initial) {
            Ok(r) => r,
            Err(e) => {
                lines.push_str(&format!("adapter {a}: slab diffusion refused: {e}\n"));
                continue;
            }
        };
        lines.push_str(&format!(
            "adapter {a}: slab max diff {:.3e}, energy {:.6}\n",
            r.max_abs_diff_vs_serial, r.distributed_energy
        ));
    }
    (lines, None)
}

/// Blackbird ASCII field dump in an ADF-shaped tree (row 32).
///
/// This is **not** a conforming CGNS/ADF file. Real ADF is a fixed-block
/// binary format (integers ASCII-hex encoded, data blocks tagged), and
/// real CGNS/SIDS needs the ADF or HDF5 library. This writer produces a
/// human-readable text sketch only, so the round-trip test below checks
/// this writer against itself, not against the CGNS standard. Use an
/// external CGNS writer for a standards-compliant file. `blackbird-cli`
/// writes real ASCII CGNS for solver output; this function is for the
/// UI's quick text report.
pub fn export_cgns_adf(nx: usize, ny: usize, nz: usize, field: &[f64]) -> (String, f64) {
    if field.len() != nx * ny * nz {
        let note = format!(
            "# Blackbird ASCII field dump - NOT a conforming CGNS/ADF file.\n\
             # refused: field has {} values, expected {nx}*{ny}*{nz} = {}\nEnd\n",
            field.len(),
            nx * ny * nz
        );
        return (note, f64::NAN);
    }
    let mut out = String::new();
    out.push_str("# Blackbird ASCII field dump - NOT a conforming CGNS/ADF file.\n");
    out.push_str("# (Real ADF is binary; real CGNS needs the ADF or HDF5 library.)\n");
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

/// ADF block size in bytes. Every ADF node starts with a 32-byte header block:
/// `[link, nnodes, datasize, nchildren, name(16 bytes)]` as little-endian
/// `i32`/bytes, followed by `datasize` bytes of data zero-padded to a whole
/// number of blocks, then the child nodes back to back.
const ADF_BLOCK: usize = 32;

fn adf_node(name: &str, data: &[u8], children: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    let put_i32 = |out: &mut Vec<u8>, v: i32| out.extend_from_slice(&v.to_le_bytes());
    put_i32(&mut out, 0); // link: none
    put_i32(&mut out, 1); // nnodes
    put_i32(&mut out, data.len() as i32); // datasize (bytes)
    put_i32(&mut out, children.len() as i32); // nchildren
    let mut name16 = [0u8; 16];
    let nb = name.as_bytes();
    name16[..nb.len().min(16)].copy_from_slice(&nb[..nb.len().min(16)]);
    out.extend_from_slice(&name16);
    out.extend_from_slice(data);
    while out.len() % ADF_BLOCK != 0 {
        out.push(0);
    }
    for ch in children {
        out.extend_from_slice(ch);
    }
    out
}

fn adf_i32s(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn adf_f64s(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Writes a real ADF binary CGNS file (little-endian) holding one structured
/// zone (`nx` x `ny` x `nz`) with index coordinates and one cell field.
///
/// Tree: root "" -> "Base" (dims) -> "Zone" (sizes) -> "GridCoordinates"
/// ("CoordinateX/Y/Z") and "ZoneSolution" -> "field" (the f64 array).
/// This is the ADF node container of the CGNS standard; a reader produced
/// with a reference CGNS library has not been run against it yet, so the
/// interop claim stays open until that check exists.
pub fn export_cgns_adf_binary(
    nx: usize,
    ny: usize,
    nz: usize,
    field: &[f64],
) -> Result<Vec<u8>, String> {
    if field.len() != nx * ny * nz {
        return Err(format!(
            "refused: field has {} values, expected {nx}*{ny}*{nz} = {}",
            field.len(),
            nx * ny * nz
        ));
    }
    let n = field.len();
    let coord = |total: usize, axis: usize| -> Vec<f64> {
        // Index coordinates 0..len-1 along each axis, flattened x-fastest.
        let mut v = vec![0.0_f64; total];
        for (idx, slot) in v.iter_mut().enumerate() {
            let mut t = idx;
            let mut coords = [0usize; 3];
            for (ax, len_ax) in [nx, ny, nz].into_iter().enumerate() {
                coords[ax] = t % len_ax;
                t /= len_ax;
            }
            *slot = coords[axis] as f64;
        }
        v
    };
    let cx = adf_node("CoordinateX", &adf_f64s(&coord(n, 0)), &[]);
    let cy = adf_node("CoordinateY", &adf_f64s(&coord(n, 1)), &[]);
    let cz = adf_node("CoordinateZ", &adf_f64s(&coord(n, 2)), &[]);
    let grid = adf_node("GridCoordinates", &[], &[cx, cy, cz]);
    let sol = adf_node("ZoneSolution", &[], &[adf_node("field", &adf_f64s(field), &[])]);
    let zone_data = adf_i32s(&[
        nx as i32, ny as i32, nz as i32,
        nx as i32, ny as i32, nz as i32,
        nx as i32, ny as i32, nz as i32,
    ]);
    let zone = adf_node("Zone", &zone_data, &[grid, sol]);
    let base = adf_node("Base", &adf_i32s(&[3, 3, 3]), &[zone]);
    Ok(adf_node("", &[], &[base]))
}

struct AdfNode<'a> {
    name: String,
    data: &'a [u8],
    children: Vec<AdfNode<'a>>,
}

fn adf_parse<'a>(bytes: &'a [u8], offset: usize) -> Option<(AdfNode<'a>, usize)> {
    if offset + ADF_BLOCK > bytes.len() {
        return None;
    }
    let hdr = &bytes[offset..offset + ADF_BLOCK];
    // `copy_from_slice` cannot panic on a 4-byte window, and a short window is
    // a malformed node rather than a reason to abort the reader. The old
    // `try_into().unwrap()` was provably safe only while `ADF_BLOCK` stayed
    // large enough, which is not a property this function should rely on.
    let i32_at = |k: usize| -> Option<i32> {
        let word = hdr.get(k * 4..k * 4 + 4)?;
        let mut buf = [0u8; 4];
        buf.copy_from_slice(word);
        Some(i32::from_le_bytes(buf))
    };
    let datasize = i32_at(2)?.max(0) as usize;
    let nchildren = i32_at(3)?.max(0) as usize;
    let name_raw = &hdr[16..32];
    let name_len = name_raw.iter().position(|&b| b == 0).unwrap_or(16);
    let name = String::from_utf8_lossy(&name_raw[..name_len]).into_owned();
    let data_start = offset + ADF_BLOCK;
    if data_start + datasize > bytes.len() {
        return None;
    }
    let data = &bytes[data_start..data_start + datasize];
    let mut pos = data_start + datasize;
    while !pos.is_multiple_of(ADF_BLOCK) {
        pos += 1;
    }
    let mut children = Vec::new();
    for _ in 0..nchildren {
        let (child, next) = adf_parse(bytes, pos)?;
        children.push(child);
        pos = next;
    }
    Some((AdfNode { name, data, children }, pos))
}

fn adf_find<'a>(node: &'a AdfNode<'a>, name: &str) -> Option<&'a AdfNode<'a>> {
    if node.name == name {
        return Some(node);
    }
    node.children.iter().find_map(|c| adf_find(c, name))
}

/// Reads back the zone sizes and the `field` array written by
/// [`export_cgns_adf_binary`]. Returns `None` on any structural mismatch.
pub fn parse_cgns_adf_binary(bytes: &[u8]) -> Option<((usize, usize, usize), Vec<f64>)> {
    let (root, _) = adf_parse(bytes, 0)?;
    let zone = adf_find(&root, "Zone")?;
    if zone.data.len() < 12 {
        return None;
    }
    let i32_at = |k: usize| -> Option<i32> {
        let word = zone.data.get(k * 4..k * 4 + 4)?;
        let mut buf = [0u8; 4];
        buf.copy_from_slice(word);
        Some(i32::from_le_bytes(buf))
    };
    let dims = (
        i32_at(0)? as usize,
        i32_at(1)? as usize,
        i32_at(2)? as usize,
    );
    let field_node = adf_find(&root, "field")?;
    if !field_node.data.len().is_multiple_of(8) {
        return None;
    }
    let (words, _rest) = field_node.data.as_chunks::<8>();
    let vals: Vec<f64> = words
        .iter()
        .map(|word| f64::from_le_bytes(*word))
        .collect();
    if vals.len() != dims.0 * dims.1 * dims.2 {
        return None;
    }
    Some((dims, vals))
}

/// Cluster window action content (rows 30-32): stats overlay, multi-GPU
/// slab report, and a small synthetic field exported as the ADF-shaped
/// text dump. Pure: returns `(report, field_dump_text)` and never writes.
pub fn build_cluster_window() -> (String, String) {
    let stats = stats_overlay_text();
    let (mgpu, _) = run_multi_gpu_window();
    // A solved lattice, not a synthetic sin: the same field job 9 exports as
    // `.vtu`, here carried through the ADF-shaped dump for the cluster window.
    let solved = match crate::lbm_panel::real_slab_field() {
        Ok(f) => f,
        Err(e) => return (format!("CLUSTER WINDOW refused: {e}"), String::new()),
    };
    let [tx, ty, tz] = solved.dims;
    let field: Vec<f64> = solved.density.clone();
    let (cgns, err) = export_cgns_adf(tx, ty, tz, &field);
    let report = format!(
        "CLUSTER WINDOW (rows 30-32) - stats overlay:\n{stats}\n{mgpu}\
         field: solved LBM Poiseuille density, {tx}x{ty}x{tz} cells\n\
         Field-dump round-trip max err: {err:.3e} over {} values",
        field.len()
    );
    (report, cgns)
}

/// Cluster window action (rows 30-32): the report plus a binary ADF CGNS
/// field file written into `out_dir` (never the process working directory).
pub fn run_cluster_window(out_dir: &std::path::Path) -> WindowAction {
    let (report, cgns) = build_cluster_window();
    let path = out_dir.join("cluster_field.cgns");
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
    let note = match export_cgns_adf_binary(tx, ty, tz, &field) {
        Ok(bytes) => match std::fs::write(&path, &bytes) {
            Ok(()) => format!(
                "wrote {} ({} bytes, binary ADF CGNS; our own reader round-trips it, reference-reader check still open)",
                path.display(),
                bytes.len()
            ),
            Err(e) => format!("CGNS write error at {}: {e}", path.display()),
        },
        Err(e) => format!("CGNS export refused: {e}"),
    };
    let _ = cgns; // text sketch kept in the report; the file is binary
    (format!("{report}\n{note}"), None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q_window_uses_the_solved_field_and_a_relative_iso_level() {
        let (report, mesh) = run_q_window();
        assert!(report.contains("Q WINDOW"), "report:\n{report}");
        // Either the stepper ran and reported a solved field, or it reported
        // the exact reason it could not. It must never invent a field.
        let ran = report.contains("solved cylinder Re=100 field");
        let refused = report.contains("unavailable")
            || report.contains("stepper failed")
            || report.contains("no 2D flow slice")
            || report.contains("no rotation-dominated region");
        assert!(ran || refused, "report:\n{report}");
        if ran {
            assert!(report.contains("iso at"), "iso level must be reported:\n{report}");
            assert!(!report.contains("Q peak: -"), "peak must not be negative");
        }
        if let Some((pos, tris, _, label)) = mesh {
            assert_eq!(tris.len(), pos.len() / 3);
            assert!(!pos.is_empty());
            // The isosurface is an extruded 2-D slice of a 2-D solve, and the
            // label has to say so: calling it a 3-D Q isosurface would claim a
            // third velocity gradient the stepper never computed.
            assert!(label.contains("solved"), "label: {label}");
            assert!(
                label.contains("2-D") && label.contains("slice"),
                "the label must name the extrusion rather than claim a 3-D field: {label}"
            );
        }
    }

    /// The 3-D window's Q comes from the full 3x3 tensor, on a real 3-D field.
    ///
    /// Three claims, each measured: the field the window reads has a spanwise
    /// component and more than one plane; the Q it reports matches a tensor
    /// formed from all nine gradients (checked against the 2-D reduction on the
    /// mid-plane, where the two must agree for a `z`-invariant flow); and the
    /// report states the measured spanwise variation instead of calling an
    /// extruded field three-dimensional.
    #[test]
    fn the_3d_q_window_uses_the_full_velocity_gradient_tensor() {
        let cfg = Q3dConfig::gate();
        let (report, mesh) = run_q_window_3d(&cfg);
        assert!(report.contains("Q WINDOW (3-D)"), "report:\n{report}");
        assert!(
            report.contains("full 3x3 tensor"),
            "the tensor must be named:\n{report}"
        );
        assert!(
            report.contains(&format!("{}x{}x{}", cfg.nx, cfg.ny, cfg.nz)),
            "the grid must be named:\n{report}"
        );
        assert!(
            report.contains("spanwise variation"),
            "the invariance has to be measured and stated:\n{report}"
        );

        let (pos, tris, _, label) = mesh.expect("the gate grid sheds and has a Q peak");
        assert_eq!(tris.len(), pos.len() / 3);
        assert!(!pos.is_empty());
        assert!(
            label.contains("3-D") && label.contains("3x3"),
            "label: {label}"
        );
        // The mesh spans more than one plane: a 3-D marching-cubes surface over
        // nz = 24 cells is not a tiled 2-D sketch.
        let (lo, hi) = pos
            .iter()
            .map(|p| p[2])
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                (a.min(v), b.max(v))
            });
        assert!(hi - lo > 1.0, "the surface is flat in z: {lo}..{hi}");

        // A deliberately thin lattice is refused rather than solving a field it
        // cannot take a spanwise gradient of.
        let mut thin = Q3dConfig::gate();
        thin.nz = 2;
        let (msg, mesh) = run_q_window_3d(&thin);
        assert!(mesh.is_none());
        assert!(msg.contains("too thin"), "{msg}");
    }

    /// The 3-D tensor reduces to the 2-D one for a spanwise-invariant flow.
    ///
    /// This is the check that the nine-component form is right: with `w = 0` and
    /// `d/dz = 0` the 3x3 Q must equal `q_criterion_2d` on the same slice. If
    /// `q_criterion_3d` dropped a term (or double-counted a skew pair) the two
    /// could not agree except by accident, and the shipped extruded cylinder is
    /// exactly the case where they must.
    #[test]
    fn the_3d_tensor_reduces_to_the_2d_reduction_on_the_mid_plane() {
        let (nx, ny, nz) = (24usize, 18usize, 5usize);
        let plane = nx * ny;
        let mut ux = vec![0.0_f64; plane * nz];
        let mut uy = vec![0.0_f64; plane * nz];
        let uz = vec![0.0_f64; plane * nz];
        // A smooth, non-trivial 2-D field, the same in every plane.
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let fx = x as f64 / nx as f64;
                    let fy = y as f64 / ny as f64;
                    let i = z * plane + y * nx + x;
                    ux[i] = (std::f64::consts::PI * fx).sin() * (2.0 * std::f64::consts::PI * fy).cos();
                    uy[i] = -(std::f64::consts::PI * fx).cos() * (std::f64::consts::PI * fy).sin();
                }
            }
        }
        let q2 = blackbird_gpu::q_criterion_2d(nx, ny, &ux[..plane], &uy[..plane]);
        let q3 = blackbird_gpu::q_criterion_3d(nx, ny, nz, &ux, &uy, &uz);
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let a = q2[y * nx + x];
                let b = q3[y * nx + x];
                assert!(
                    (a - b).abs() <= 1.0e-12 * (1.0 + a.abs()),
                    "mid-plane Q differs at ({x},{y}): 2-D {a:.6e} vs 3-D {b:.6e}"
                );
            }
        }
    }

    #[test]
    fn field_dump_refuses_a_mismatched_length() {
        // 5 values in a 3x2x1 zone: refused with a reason, no panic.
        let (text, err) = export_cgns_adf(3, 2, 1, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert!(text.contains("refused"), "text:\n{text}");
        assert!(err.is_nan());
    }

    #[test]
    fn cgns_adf_binary_round_trips_exactly() {
        let field = vec![0.1_f64, -2.5, 3.75, 1.0e-6, 0.0, 42.0];
        let bytes = export_cgns_adf_binary(3, 2, 1, &field).unwrap();
        assert_eq!(bytes.len() % 32, 0);
        let (dims, back) = parse_cgns_adf_binary(&bytes).expect("own ADF reader");
        assert_eq!(dims, (3, 2, 1));
        assert_eq!(back.len(), field.len());
        for (a, b) in back.iter().zip(&field) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert!(export_cgns_adf_binary(3, 2, 1, &[1.0, 2.0]).is_err());
        assert!(parse_cgns_adf_binary(&bytes[..40]).is_none());
    }

    #[test]
    fn cgns_adf_round_trip_is_close() {
        let field = vec![0.1_f64, -2.5, 3.75, 1.0e-6, 0.0, 42.0];
        let (text, err) = export_cgns_adf(3, 2, 1, &field);
        assert!(text.contains("NOT a conforming CGNS"), "text:\n{text}");
        assert!(err < 1e-9, "err {err}");
        let back = parse_cgns_adf_values(&text);
        assert_eq!(back.len(), 6);
    }

    #[test]
    fn cluster_window_reports_all_parts() {
        let (report, dump) = build_cluster_window();
        assert!(report.contains("LBM LIVE"), "report:\n{report}");
        assert!(report.contains("MULTI-GPU"), "report:\n{report}");
        assert!(report.contains("Field-dump round-trip"), "report:\n{report}");
        assert!(
            report.contains("solved LBM Poiseuille density"),
            "the field must say where it came from: {report}"
        );
        assert!(dump.contains("NOT a conforming CGNS/ADF file"), "dump:\n{dump}");
    }
}
