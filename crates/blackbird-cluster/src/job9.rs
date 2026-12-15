//! Job 9 (cluster/data): slab halo-exchange diffusion that must match a
//! serial periodic diffusion run, multi-GPU adapter inventory, and
//! LBM field export (VTK legacy) with a text round-trip check.
//!
//! Clean-room note: the slab decomposition, the halo exchange tags, and
//! the VTK writer here are original code written for Blackbird. The VTK
//! legacy file format is a public format specification (Kitware VTK
//! file formats document), not copied code.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::comm::{ClusterError, RankCommunicator, ThreadRankTeam};
use crate::partition::partition_lbm_slabs;

/// Result of one distributed slab diffusion run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlabDiffusionResult {
    pub nx: usize,
    pub steps: usize,
    pub ranks: usize,
    pub alpha: f64,
    pub max_abs_diff_vs_serial: f64,
    pub serial_energy: f64,
    pub distributed_energy: f64,
    pub slab_cell_counts: Vec<usize>,
}

/// Run 1D periodic heat diffusion on X-slabs over `ranks` threads with
/// halo exchange at each step, then gather and compare against the
/// serial periodic diffusion of the same initial field.
pub fn run_slab_diffusion(
    nx: usize,
    steps: usize,
    ranks: usize,
    alpha: f64,
    initial: &[f64],
) -> Result<SlabDiffusionResult, ClusterError> {
    if initial.len() != nx {
        return Err(ClusterError::LengthMismatch {
            field: "initial",
            expected: nx,
            got: initial.len(),
        });
    }
    if let Some(i) = initial.iter().position(|v| !v.is_finite()) {
        return Err(ClusterError::NonFiniteFieldSample(i));
    }
    if !(alpha.is_finite() && alpha > 0.0) {
        return Err(ClusterError::BadSu2Input { field: "alpha", value: alpha });
    }
    // Serial reference.
    let mut u_ref = initial.to_vec();
    let mut u_next = vec![0.0_f64; nx];
    if nx > 0 {
        for _ in 0..steps {
            for i in 0..nx {
                let l = u_ref[(i + nx - 1) % nx];
                let r = u_ref[(i + 1) % nx];
                u_next[i] = u_ref[i] + alpha * (l - 2.0 * u_ref[i] + r);
            }
            u_ref.copy_from_slice(&u_next);
        }
    }
    let serial_energy: f64 = u_ref.iter().map(|v| v * v).sum();

    // Distributed run: one thread per slab, halo exchange per step.
    let slabs = partition_lbm_slabs(nx, 1, 1, ranks);
    let slab_counts: Vec<usize> = slabs.iter().map(|s| s.nx_local).collect();
    let team = ThreadRankTeam::new_team(slabs.len());
    let handles: Vec<_> = team
        .into_iter()
        .zip(slabs)
        .map(|(comm, slab)| {
            let init_local: Vec<f64> = initial[slab.x_start..slab.x_end].to_vec();
            std::thread::spawn(move || -> Result<(f64, Vec<f64>), ClusterError> {
                let mut u = init_local;
                let n_loc = u.len();
                let mut un = vec![0.0_f64; n_loc];
                for s in 0..steps {
                    let tag = s as u32;
                    if n_loc > 0 {
                        comm.send_f64(slab.left_neighbor, tag * 2, &[u[0]])?;
                        comm.send_f64(slab.right_neighbor, tag * 2 + 1, &[u[n_loc - 1]])?;
                        let halo_r = *comm
                            .recv_f64(slab.right_neighbor, tag * 2)?
                            .first()
                            .ok_or(ClusterError::EmptyHalo(tag * 2))?;
                        let halo_l = *comm
                            .recv_f64(slab.left_neighbor, tag * 2 + 1)?
                            .first()
                            .ok_or(ClusterError::EmptyHalo(tag * 2 + 1))?;
                        for i in 0..n_loc {
                            let l = if i == 0 { halo_l } else { u[i - 1] };
                            let r = if i + 1 == n_loc { halo_r } else { u[i + 1] };
                            un[i] = u[i] + alpha * (l - 2.0 * u[i] + r);
                        }
                        u.copy_from_slice(&un);
                    }
                }
                let local_e: f64 = u.iter().map(|v| v * v).sum();
                let total = comm.all_reduce_sum_f64(local_e)?;
                Ok((total, u))
            })
        })
        .collect();

    let mut gathered: Vec<f64> = Vec::with_capacity(nx);
    let mut distributed_energy = 0.0_f64;
    for h in handles {
        let (total, part) = h.join().map_err(|_| ClusterError::WorkerPanicked)??;
        distributed_energy = total;
        gathered.extend(part);
    }
    let max_abs_diff = gathered
        .iter()
        .zip(u_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    Ok(SlabDiffusionResult {
        nx,
        steps,
        ranks: slab_counts.len(),
        alpha,
        max_abs_diff_vs_serial: max_abs_diff,
        serial_energy,
        distributed_energy,
        slab_cell_counts: slab_counts,
    })
}

/// Write an LBM/cell field as a VTK legacy ASCII structured-points file
/// (public Kitware format). `field` is row-major over (nx, ny, nz).
#[allow(clippy::too_many_arguments)]
pub fn export_field_vtk(
    title: &str,
    nx: usize,
    ny: usize,
    nz: usize,
    origin: [f64; 3],
    spacing: [f64; 3],
    name: &str,
    field: &[f64],
) -> Result<String, ClusterError> {
    if field.len() != nx * ny * nz {
        return Err(ClusterError::LengthMismatch {
            field: "field",
            expected: nx * ny * nz,
            got: field.len(),
        });
    }
    // A `nan` in a VTK scalar block is accepted by readers and looks like data.
    if let Some((i, _)) = field.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(ClusterError::NonFiniteFieldSample(i));
    }
    let mut out = String::new();
    let _ = writeln!(out, "# vtk DataFile Version 3.0");
    let _ = writeln!(out, "{}", title);
    let _ = writeln!(out, "ASCII");
    let _ = writeln!(out, "DATASET STRUCTURED_POINTS");
    let _ = writeln!(out, "DIMENSIONS {nx} {ny} {nz}");
    let _ = writeln!(out, "ORIGIN {} {} {}", origin[0], origin[1], origin[2]);
    let _ = writeln!(out, "SPACING {} {} {}", spacing[0], spacing[1], spacing[2]);
    let _ = writeln!(out, "POINT_DATA {}", nx * ny * nz);
    let _ = writeln!(out, "SCALARS {name} float 1");
    let _ = writeln!(out, "LOOKUP_TABLE default");
    for (i, v) in field.iter().enumerate() {
        let _ = write!(out, "{v:.10e}");
        if i % 8 == 7 || i + 1 == field.len() {
            let _ = writeln!(out);
        } else {
            let _ = write!(out, " ");
        }
    }
    Ok(out)
}

/// Parse the scalar block back out of a VTK legacy text written by
/// `export_field_vtk`. Returns the values in file order.
/// Round-trip gate: max error against the source must be tiny.
pub fn parse_field_vtk_scalars(text: &str) -> Result<Vec<f64>, String> {
    let mut lines = text.lines();
    let mut found = false;
    for line in lines.by_ref() {
        if line.trim().starts_with("LOOKUP_TABLE") {
            found = true;
            break;
        }
    }
    if !found {
        return Err("no LOOKUP_TABLE line".to_string());
    }
    let mut vals = Vec::new();
    for line in lines {
        for tok in line.split_whitespace() {
            let v: f64 = tok.parse().map_err(|_| format!("bad number {tok}"))?;
            vals.push(v);
        }
    }
    Ok(vals)
}

/// What a VTK legacy reader learned from one file (item 12).
///
/// Header version and title, the dataset kind, the point/cell count the
/// header declares, and the extrema of the scalar values actually present
/// in the file. `None` extrema mean the scalar block carried no parseable
/// value at all, which is reported rather than dressed as a zero.
#[derive(Debug, Clone, PartialEq)]
pub struct VtkFileInfo {
    pub version: String,
    pub title: String,
    pub dataset: String,
    /// Points declared by `POINT_DATA` (or cell count for unstructured
    /// grids), as stated in the header.
    pub point_count: usize,
    /// Scalar values parsed from the `LOOKUP_TABLE` block.
    pub scalar_count: usize,
    pub scalar_min: Option<f64>,
    pub scalar_max: Option<f64>,
}

/// Read a VTK legacy ASCII file far enough to report its header, its
/// declared point/cell count, and the extrema of its scalar block.
///
/// Refusals are by name: a missing or malformed `# vtk DataFile Version`
/// header line, a `BINARY` body (this reader takes ASCII, and guessing at
/// binary layout would corrupt the extrema), a missing `DATASET` line, or
/// a scalar block whose values are not numbers. The declared count is
/// *not* trusted silently: when the parsed scalar count disagrees with
/// `POINT_DATA`/`CELL_DATA` × the `SCALARS` component count, the mismatch is
/// named in the returned error rather than averaged over.
pub fn parse_field_vtk_file(text: &str) -> Result<VtkFileInfo, ClusterError> {
    let mut lines = text.lines();
    let first = lines.next().unwrap_or("").trim();
    let version = first
        .strip_prefix("# vtk DataFile Version")
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| {
            ClusterError::VtkParse(format!(
                "first line {first:?} is not a '# vtk DataFile Version <n>' header"
            ))
        })?
        .to_string();
    let title = lines.next().unwrap_or("").to_string();
    let encoding = lines.next().unwrap_or("").trim().to_ascii_uppercase();
    if encoding != "ASCII" {
        return Err(ClusterError::VtkParse(format!(
            "encoding line is {encoding:?}; only ASCII VTK legacy files are read here \
             (binary layout is never guessed)"
        )));
    }
    let mut dataset: Option<String> = None;
    let mut point_count: Option<usize> = None;
    let mut scalar_name: Option<String> = None;
    let mut scalar_components: Option<usize> = None;
    let mut values: Vec<f64> = Vec::new();
    let mut in_scalars = false;
    for line in lines {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if !in_scalars {
            let mut parts = line.splitn(2, char::is_whitespace);
            let key = parts.next().unwrap_or("").to_ascii_uppercase();
            let rest = parts.next().map(str::trim).unwrap_or("");
            match key.as_str() {
                "DATASET" => {
                    if rest.is_empty() {
                        return Err(ClusterError::VtkParse(
                            "DATASET line carries no dataset kind".to_string(),
                        ));
                    }
                    dataset = Some(rest.to_string());
                }
                "POINT_DATA" | "CELL_DATA" => {
                    let n: usize = rest.parse().map_err(|_| {
                        ClusterError::VtkParse(format!("{key} count {rest:?} is not a number"))
                    })?;
                    point_count = Some(n);
                }
                "SCALARS" => {
                    // `SCALARS name dataType numComp`: the optional third
                    // token is the **number of components per tuple**, not a
                    // tuple count. The tuple count is the `POINT_DATA` /
                    // `CELL_DATA` number; reading the component count as the
                    // tuple count refused every valid file with more than
                    // one value (`declares 1 tuples but the file carries 4`).
                    let name = rest.split_whitespace().next().unwrap_or("");
                    let components = rest.split_whitespace().nth(2);
                    scalar_name = Some(name.to_string());
                    scalar_components = match components {
                        Some(c) => Some(c.parse().map_err(|_| {
                            ClusterError::VtkParse(format!(
                                "SCALARS {} component count {c:?} is not a number",
                                scalar_name.as_deref().unwrap_or("")
                            ))
                        })?),
                        None => None,
                    };
                }
                "LOOKUP_TABLE" => {
                    if scalar_name.is_none() {
                        return Err(ClusterError::VtkParse(
                            "LOOKUP_TABLE line appears before any SCALARS line".to_string(),
                        ));
                    }
                    in_scalars = true;
                }
                _ => {}
            }
            continue;
        }
        for tok in line.split_whitespace() {
            let v: f64 = tok.parse().map_err(|_| {
                ClusterError::VtkParse(format!("scalar token {tok:?} is not a number"))
            })?;
            values.push(v);
        }
    }
    let dataset = dataset.ok_or_else(|| {
        ClusterError::VtkParse("no DATASET line in the VTK header".to_string())
    })?;
    // Expected values = declared tuples (POINT_DATA / CELL_DATA) × components
    // per tuple (SCALARS third token, 1 when omitted).
    let components = scalar_components.unwrap_or(1);
    if let (Some(tuples), Some(name)) = (point_count, scalar_name.as_deref()) {
        let want = tuples.saturating_mul(components.max(1));
        if want > 0 && values.len() != want {
            return Err(ClusterError::VtkParse(format!(
                "SCALARS {name:?} declares {tuples} tuples but the file carries {} values",
                values.len()
            )));
        }
    }
    let scalar_min = values.iter().copied().fold(None::<f64>, |acc, v| {
        Some(acc.map_or(v, |a: f64| a.min(v)))
    });
    let scalar_max = values.iter().copied().fold(None::<f64>, |acc, v| {
        Some(acc.map_or(v, |a: f64| a.max(v)))
    });
    Ok(VtkFileInfo {
        version,
        title,
        dataset,
        point_count: point_count.unwrap_or(0),
        scalar_count: values.len(),
        scalar_min,
        scalar_max,
    })
}

/// Full Job 9 report data (no GPU kernel runs; threads + text only).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job9Report {
    pub slab: SlabDiffusionResult,
    pub inventory: crate::comm::MultiGpuInventory,
    pub vtk_roundtrip_max_err: f64,
    pub vtk_values: usize,
    pub su2_cfg_present: bool,
}

pub fn run_job9_report() -> Result<Job9Report, ClusterError> {
    let nx = 96usize;
    let initial: Vec<f64> = (0..nx)
        .map(|i| (2.0 * std::f64::consts::PI * i as f64 / nx as f64).sin()
            + 0.3 * (4.0 * std::f64::consts::PI * i as f64 / nx as f64).cos())
        .collect();
    let slab = run_slab_diffusion(nx, 60, 4, 0.2, &initial)?;

    // VTK round trip on a small analytic field.
    let (tx, ty, tz) = (12usize, 10usize, 6usize);
    let mut field = vec![0.0_f64; tx * ty * tz];
    for z in 0..tz {
        for y in 0..ty {
            for x in 0..tx {
                let idx = (z * ty + y) * tx + x;
                field[idx] = ((x as f64) * 0.5).sin() * (y as f64) - (z as f64) * 0.25;
            }
        }
    }
    let text = export_field_vtk(
        "Blackbird LBM field",
        tx, ty, tz,
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        "rho",
        &field,
    )?;
    let back = parse_field_vtk_scalars(&text).map_err(ClusterError::VtkParse)?;
    let max_err = back
        .iter()
        .zip(field.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    // The SU2 config is a real export, not a probe: a refusal is an error, not
    // a `false` that reads like "the config is absent".
    let su2_cfg = crate::export::export_su2_case("job9", 0.2, 6.0e6, 2.0)?;

    Ok(Job9Report {
        slab,
        inventory: crate::comm::probe_multi_gpu_inventory(),
        vtk_roundtrip_max_err: max_err,
        vtk_values: back.len(),
        su2_cfg_present: su2_cfg.contains("MESH_FILENAME="),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_diffusion_matches_serial() {
        let nx = 64usize;
        let initial: Vec<f64> = (0..nx)
            .map(|i| (2.0 * std::f64::consts::PI * i as f64 / nx as f64).cos())
            .collect();
        let r = run_slab_diffusion(nx, 50, 4, 0.2, &initial).unwrap();
        assert_eq!(r.slab_cell_counts.iter().sum::<usize>(), nx);
        assert!(r.max_abs_diff_vs_serial < 1e-12, "diff {}", r.max_abs_diff_vs_serial);
        assert!((r.serial_energy - r.distributed_energy).abs() < 1e-9);
    }

    #[test]
    fn vtk_round_trip_is_close() {
        let field = vec![0.1_f64, -2.5, 3.75, 1.0e-6];
        let text = export_field_vtk("t", 4, 1, 1, [0.0; 3], [1.0; 3], "u", &field).unwrap();
        let back = parse_field_vtk_scalars(&text).unwrap();
        assert_eq!(back.len(), 4);
        for (a, b) in back.iter().zip(field.iter()) {
            assert!((a - b).abs() < 1e-9);
        }
    }

    #[test]
    fn slab_diffusion_refuses_bad_input_instead_of_running_it() {
        let nx = 16usize;
        let initial = vec![0.5_f64; nx];
        assert!(matches!(
            run_slab_diffusion(nx, 3, 2, 0.2, &initial[..nx - 1]),
            Err(ClusterError::LengthMismatch {
                field: "initial",
                ..
            })
        ));
        let mut bad = initial.clone();
        bad[5] = f64::NAN;
        assert!(matches!(
            run_slab_diffusion(nx, 3, 2, 0.2, &bad),
            Err(ClusterError::NonFiniteFieldSample(5))
        ));
        // Zero, negative, infinite and NaN diffusivity all have no meaning here;
        // a naive run would quietly return a plausible-looking field.
        for alpha in [0.0, -0.1, f64::INFINITY, f64::NAN] {
            assert!(matches!(
                run_slab_diffusion(nx, 3, 2, alpha, &initial),
                Err(ClusterError::BadSu2Input { field: "alpha", .. })
            ));
        }
    }

    #[test]
    fn vtk_export_refuses_a_wrong_length_or_non_finite_field() {
        assert!(matches!(
            export_field_vtk("t", 3, 1, 1, [0.0; 3], [1.0; 3], "u", &[1.0, 2.0]),
            Err(ClusterError::LengthMismatch {
                field: "field",
                expected: 3,
                got: 2
            })
        ));
        assert!(matches!(
            export_field_vtk("t", 2, 1, 1, [0.0; 3], [1.0; 3], "u", &[1.0, f64::NAN]),
            Err(ClusterError::NonFiniteFieldSample(1))
        ));
    }

    #[test]
    fn vtk_parse_failure_is_reported_as_a_parse_error() {
        assert!(parse_field_vtk_scalars("# vtk DataFile Version 3.0\nASCII\n").is_err());
        let bad = "# vtk DataFile Version 3.0\nASCII\nSCALARS u float 1\n\
                   LOOKUP_TABLE default\n1.0 oops\n";
        let msg = parse_field_vtk_scalars(bad).expect_err("bad token must fail");
        assert!(msg.contains("oops"), "message was {msg}");
    }

    #[test]
    fn job9_report_round_trips_the_vtk_field() {
        let r = run_job9_report().expect("job9 report");
        assert_eq!(r.vtk_values, 12 * 10 * 6);
        assert!(
            r.vtk_roundtrip_max_err < 1e-6,
            "err {}",
            r.vtk_roundtrip_max_err
        );
        assert!(r.su2_cfg_present);
        assert_eq!(r.slab.slab_cell_counts.iter().sum::<usize>(), r.slab.nx);
    }

    #[test]
    fn vtk_file_reader_reports_header_count_and_extrema() {
        let text = export_field_vtk(
            "read me back",
            2,
            2,
            1,
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            "rho",
            &[-1.5, 2.0, 0.25, 7.0],
        )
        .expect("write vtk");
        let info = parse_field_vtk_file(&text).expect("read written vtk");
        assert_eq!(info.version, "3.0");
        assert_eq!(info.title, "read me back");
        assert_eq!(info.dataset, "STRUCTURED_POINTS");
        assert_eq!(info.point_count, 4, "declared POINT_DATA count");
        assert_eq!(info.scalar_count, 4);
        assert_eq!(info.scalar_min, Some(-1.5));
        assert_eq!(info.scalar_max, Some(7.0));
    }

    #[test]
    fn vtk_file_reader_refuses_bad_headers_by_name() {
        // No VTK header line at all.
        let err = parse_field_vtk_file("not a vtk file\nASCII\n").expect_err("bad header");
        assert!(err.to_string().contains("DataFile Version"), "{err}");
        // A binary body is refused, never guessed at.
        let binary = "# vtk DataFile Version 3.0\nt\nBINARY\nDATASET STRUCTURED_POINTS\n";
        let err = parse_field_vtk_file(binary).expect_err("binary must refuse");
        assert!(err.to_string().contains("ASCII"), "{err}");
        // Truncated scalar block: the header declares 4 tuples, the file
        // carries 3 values.
        let truncated = "# vtk DataFile Version 3.0\nt\nASCII\nDATASET STRUCTURED_POINTS\n\
                         POINT_DATA 4\nSCALARS rho float 1\nLOOKUP_TABLE default\n\
                         1.0 2.0 3.0\n";
        let err = parse_field_vtk_file(truncated).expect_err("truncated scalars must refuse");
        assert!(err.to_string().contains("declares 4 tuples"), "{err}");
    }
}
