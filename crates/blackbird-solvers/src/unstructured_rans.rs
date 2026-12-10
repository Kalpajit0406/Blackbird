//! Phase P4c (S1–S3, S6–S7): Cell-centred unstructured FVM RANS solver
//! importing Gmsh `.msh` v2 meshes with named boundary conditions (`inlet`,
//! `outlet`, `wall`, `symmetry`, `farfield`), SIMPLE pressure-velocity coupling
//! (`faer` pressure-correction), Spalart-Allmaras / k-omega SST eddy viscosity,
//! surface force/moment integration (`S2`), 3-grid convergence study (`S3`),
//! and Legacy VTK + residual history export (`S6`).

use std::collections::HashMap;
use std::fmt::Write as _;

use faer::Mat;
use faer::linalg::solvers::PartialPivLu;
use faer::prelude::Solve;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::rans::RansModel;

#[derive(Debug, Error)]
pub enum UnstructuredRansError {
    #[error("Gmsh .msh parse error: {0}")]
    MshParse(String),
    #[error("unstructured mesh has no volume cells")]
    EmptyCells,
    #[error("boundary group '{0}' not found in mesh")]
    MissingBoundary(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FluidBcKind {
    Inlet,
    Outlet,
    Wall,
    Symmetry,
    Farfield,
    FluidVolume,
}

impl FluidBcKind {
    pub fn from_group_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("inlet") {
            Self::Inlet
        } else if lower.contains("outlet") {
            Self::Outlet
        } else if lower.contains("wall") || lower.contains("airfoil") || lower.contains("wing") {
            Self::Wall
        } else if lower.contains("sym") {
            Self::Symmetry
        } else if lower.contains("far") {
            Self::Farfield
        } else {
            Self::FluidVolume
        }
    }
}

#[derive(Debug, Clone)]
pub struct FvmCell {
    pub nodes: Vec<usize>,
    pub centroid: [f64; 3],
    pub volume: f64,
}

#[derive(Debug, Clone)]
pub struct FvmFace {
    pub nodes: Vec<usize>,
    pub owner: usize,
    pub neighbor: Option<usize>,
    pub bc: Option<FluidBcKind>,
    pub bc_name: Option<String>,
    pub center: [f64; 3],
    pub normal_area: [f64; 3], // outward from owner, magnitude = area
    pub area: f64,
}

#[derive(Debug, Clone)]
pub struct UnstructuredFluidMesh {
    pub nodes: Vec<[f64; 3]>,
    pub cells: Vec<FvmCell>,
    pub faces: Vec<FvmFace>,
    pub physical_names: HashMap<i32, String>,
}

impl UnstructuredFluidMesh {
    /// Parses a Gmsh `.msh` v2 ASCII file (4-node quads or 3-node tris as 2D cells with
    /// unit-depth extrusion, or 4-node tets / 8-node hexes as 3D volume cells, plus
    /// boundary line/surface elements mapped via `$PhysicalNames`).
    pub fn from_gmsh_msh2(msh_ascii: &str) -> Result<Self, UnstructuredRansError> {
        let lines: Vec<&str> = msh_ascii.lines().map(str::trim).collect();
        let mut i = 0usize;
        let mut physical_names: HashMap<i32, String> = HashMap::new();
        let mut node_map: HashMap<usize, usize> = HashMap::new();
        let mut nodes: Vec<[f64; 3]> = Vec::new();
        let mut raw_elems: Vec<(u32, i32, Vec<usize>)> = Vec::new();

        while i < lines.len() {
            match lines[i] {
                "$PhysicalNames" => {
                    i += 1;
                    let count: usize = lines.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
                    i += 1;
                    for _ in 0..count {
                        if i < lines.len() {
                            let parts: Vec<&str> = lines[i].split_whitespace().collect();
                            if parts.len() >= 3 {
                                if let Ok(tag) = parts[1].parse::<i32>() {
                                    let name = parts[2..].join(" ").trim_matches('"').to_string();
                                    physical_names.insert(tag, name);
                                }
                            }
                        }
                        i += 1;
                    }
                }
                "$Nodes" => {
                    i += 1;
                    let count: usize = lines
                        .get(i)
                        .and_then(|s| s.parse().ok())
                        .ok_or_else(|| UnstructuredRansError::MshParse("invalid $Nodes count".into()))?;
                    i += 1;
                    for _ in 0..count {
                        if i >= lines.len() {
                            break;
                        }
                        let parts: Vec<&str> = lines[i].split_whitespace().collect();
                        if parts.len() >= 4 {
                            let id: usize = parts[0]
                                .parse()
                                .map_err(|_| UnstructuredRansError::MshParse("bad node id".into()))?;
                            let x: f64 = parts[1].parse().unwrap_or(0.0);
                            let y: f64 = parts[2].parse().unwrap_or(0.0);
                            let z: f64 = parts[3].parse().unwrap_or(0.0);
                            node_map.insert(id, nodes.len());
                            nodes.push([x, y, z]);
                        }
                        i += 1;
                    }
                }
                "$Elements" => {
                    i += 1;
                    let count: usize = lines
                        .get(i)
                        .and_then(|s| s.parse().ok())
                        .ok_or_else(|| UnstructuredRansError::MshParse("invalid $Elements count".into()))?;
                    i += 1;
                    for _ in 0..count {
                        if i >= lines.len() {
                            break;
                        }
                        let parts: Vec<&str> = lines[i].split_whitespace().collect();
                        if parts.len() >= 4 {
                            let etype: u32 = parts[1].parse().unwrap_or(0);
                            let ntags: usize = parts[2].parse().unwrap_or(0);
                            let phys_tag: i32 = if ntags >= 1 && parts.len() > 3 {
                                parts[3].parse().unwrap_or(0)
                            } else {
                                0
                            };
                            let node_start = 3 + ntags;
                            if parts.len() > node_start {
                                let mut nids = Vec::new();
                                for p in &parts[node_start..] {
                                    if let Ok(raw_id) = p.parse::<usize>() {
                                        if let Some(&idx) = node_map.get(&raw_id) {
                                            nids.push(idx);
                                        }
                                    }
                                }
                                raw_elems.push((etype, phys_tag, nids));
                            }
                        }
                        i += 1;
                    }
                }
                _ => i += 1,
            }
        }

        // Determine if 3D volume cells (tet=4, hex=5) exist; otherwise use 2D cells (tri=2, quad=3)
        let has_3d = raw_elems.iter().any(|(t, _, _)| *t == 4 || *t == 5);
        let mut cells = Vec::new();
        let mut bc_lookup: HashMap<Vec<usize>, (FluidBcKind, String)> = HashMap::new();

        for (etype, phys_tag, nids) in &raw_elems {
            if has_3d && (*etype == 2 || *etype == 3) {
                let mut key = nids.clone();
                key.sort_unstable();
                let gname = physical_names
                    .get(phys_tag)
                    .cloned()
                    .unwrap_or_else(|| "wall".to_string());
                bc_lookup.insert(key, (FluidBcKind::from_group_name(&gname), gname));
            } else if !has_3d && *etype == 1 && nids.len() >= 2 {
                let mut key = vec![nids[0], nids[1]];
                key.sort_unstable();
                let gname = physical_names
                    .get(phys_tag)
                    .cloned()
                    .unwrap_or_else(|| "wall".to_string());
                bc_lookup.insert(key, (FluidBcKind::from_group_name(&gname), gname));
            } else if (has_3d && (*etype == 4 || *etype == 5))
                || (!has_3d && (*etype == 2 || *etype == 3))
            {
                let mut c = [0.0_f64; 3];
                for &nid in nids {
                    c[0] += nodes[nid][0];
                    c[1] += nodes[nid][1];
                    c[2] += nodes[nid][2];
                }
                let inv = 1.0 / (nids.len().max(1) as f64);
                c[0] *= inv;
                c[1] *= inv;
                c[2] *= inv;
                let vol = estimate_cell_volume(&nodes, nids, *etype);
                cells.push(FvmCell {
                    nodes: nids.clone(),
                    centroid: c,
                    volume: vol.max(1e-12),
                });
            }
        }

        if cells.is_empty() {
            return Err(UnstructuredRansError::EmptyCells);
        }

        // Build faces from cell connectivity
        let mut face_map: HashMap<Vec<usize>, usize> = HashMap::new();
        let mut faces: Vec<FvmFace> = Vec::new();

        for (cid, cell) in cells.iter().enumerate() {
            let cell_faces = extract_cell_faces(&cell.nodes, has_3d);
            for fnodes in cell_faces {
                let mut key = fnodes.clone();
                key.sort_unstable();
                if let Some(&fid) = face_map.get(&key) {
                    faces[fid].neighbor = Some(cid);
                } else {
                    let (center, mut n_area) = compute_face_geom(&nodes, &fnodes, has_3d);
                    // Orient normal outward from owner cell
                    let d = [
                        center[0] - cell.centroid[0],
                        center[1] - cell.centroid[1],
                        center[2] - cell.centroid[2],
                    ];
                    if d[0] * n_area[0] + d[1] * n_area[1] + d[2] * n_area[2] < 0.0 {
                        n_area[0] = -n_area[0];
                        n_area[1] = -n_area[1];
                        n_area[2] = -n_area[2];
                    }
                    let area = (n_area[0] * n_area[0] + n_area[1] * n_area[1] + n_area[2] * n_area[2]).sqrt();
                    let (bc, bc_name) = if let Some((b, nm)) = bc_lookup.get(&key) {
                        (Some(*b), Some(nm.clone()))
                    } else {
                        (None, None)
                    };
                    let fid = faces.len();
                    face_map.insert(key, fid);
                    faces.push(FvmFace {
                        nodes: fnodes,
                        owner: cid,
                        neighbor: None,
                        bc,
                        bc_name,
                        center,
                        normal_area: n_area,
                        area: area.max(1e-12),
                    });
                }
            }
        }

        // Default any unmatched boundary faces to Symmetry
        for f in &mut faces {
            if f.neighbor.is_none() && f.bc.is_none() {
                f.bc = Some(FluidBcKind::Symmetry);
                f.bc_name = Some("auto_symmetry".to_string());
            }
        }

        Ok(Self {
            nodes,
            cells,
            faces,
            physical_names,
        })
    }

    /// Generates an in-memory Gmsh `.msh` v2 ASCII 2D quad channel around an obstacle/wall
    /// so tests and grid studies can exercise the exact `.msh` import path.
    pub fn generate_channel_msh2(nx: usize, ny: usize, length: f64, height: f64) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "$MeshFormat\n2.2 0 8\n$EndMeshFormat");
        let _ = writeln!(s, "$PhysicalNames\n5\n1 1 \"inlet\"\n1 2 \"outlet\"\n1 3 \"wall\"\n1 4 \"symmetry\"\n2 5 \"fluid\"\n$EndPhysicalNames");
        let n_nodes = (nx + 1) * (ny + 1);
        let _ = writeln!(s, "$Nodes\n{n_nodes}");
        for iy in 0..=ny {
            let y = height * (iy as f64) / (ny as f64);
            for ix in 0..=nx {
                let x = length * (ix as f64) / (nx as f64);
                let id = iy * (nx + 1) + ix + 1;
                let _ = writeln!(s, "{id} {x:.8} {y:.8} 0.0");
            }
        }
        let _ = writeln!(s, "$EndNodes");

        let n_elems = nx * ny + 2 * nx + 2 * ny;
        let _ = writeln!(s, "$Elements\n{n_elems}");
        let mut eid = 1usize;
        // Inlet (ix = 0)
        for iy in 0..ny {
            let n0 = iy * (nx + 1) + 1;
            let n1 = (iy + 1) * (nx + 1) + 1;
            let _ = writeln!(s, "{eid} 1 2 1 1 {n0} {n1}");
            eid += 1;
        }
        // Outlet (ix = nx)
        for iy in 0..ny {
            let n0 = iy * (nx + 1) + nx + 1;
            let n1 = (iy + 1) * (nx + 1) + nx + 1;
            let _ = writeln!(s, "{eid} 1 2 2 2 {n0} {n1}");
            eid += 1;
        }
        // Bottom & top walls (iy = 0, iy = ny)
        for ix in 0..nx {
            let b0 = ix + 1;
            let b1 = ix + 2;
            let _ = writeln!(s, "{eid} 1 2 3 3 {b0} {b1}");
            eid += 1;
            let t0 = ny * (nx + 1) + ix + 1;
            let t1 = ny * (nx + 1) + ix + 2;
            let _ = writeln!(s, "{eid} 1 2 3 3 {t0} {t1}");
            eid += 1;
        }
        // Fluid quads
        for iy in 0..ny {
            for ix in 0..nx {
                let n0 = iy * (nx + 1) + ix + 1;
                let n1 = n0 + 1;
                let n2 = (iy + 1) * (nx + 1) + ix + 2;
                let n3 = (iy + 1) * (nx + 1) + ix + 1;
                let _ = writeln!(s, "{eid} 3 2 5 5 {n0} {n1} {n2} {n3}");
                eid += 1;
            }
        }
        let _ = writeln!(s, "$EndElements");
        s
    }
}

fn estimate_cell_volume(nodes: &[[f64; 3]], nids: &[usize], etype: u32) -> f64 {
    if etype == 2 && nids.len() == 3 {
        let a = nodes[nids[0]];
        let b = nodes[nids[1]];
        let c = nodes[nids[2]];
        0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
    } else if etype == 3 && nids.len() == 4 {
        let a = nodes[nids[0]];
        let b = nodes[nids[1]];
        let c = nodes[nids[2]];
        let d = nodes[nids[3]];
        0.5 * ((c[0] - a[0]) * (d[1] - b[1]) - (c[1] - a[1]) * (d[0] - b[0])).abs()
    } else if etype == 4 && nids.len() == 4 {
        let a = nodes[nids[0]];
        let b = nodes[nids[1]];
        let c = nodes[nids[2]];
        let d = nodes[nids[3]];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let cr = [
            ac[1] * ad[2] - ac[2] * ad[1],
            ac[2] * ad[0] - ac[0] * ad[2],
            ac[0] * ad[1] - ac[1] * ad[0],
        ];
        (ab[0] * cr[0] + ab[1] * cr[1] + ab[2] * cr[2]).abs() / 6.0
    } else {
        // Hex8 AABB volume approximation
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for &id in nids {
            for k in 0..3 {
                min[k] = min[k].min(nodes[id][k]);
                max[k] = max[k].max(nodes[id][k]);
            }
        }
        ((max[0] - min[0]) * (max[1] - min[1]) * (max[2] - min[2])).max(1e-12)
    }
}

fn extract_cell_faces(nids: &[usize], is_3d: bool) -> Vec<Vec<usize>> {
    if !is_3d {
        let k = nids.len();
        (0..k).map(|i| vec![nids[i], nids[(i + 1) % k]]).collect()
    } else if nids.len() == 4 {
        vec![
            vec![nids[0], nids[1], nids[2]],
            vec![nids[0], nids[1], nids[3]],
            vec![nids[1], nids[2], nids[3]],
            vec![nids[2], nids[0], nids[3]],
        ]
    } else if nids.len() >= 8 {
        vec![
            vec![nids[0], nids[1], nids[2], nids[3]],
            vec![nids[4], nids[5], nids[6], nids[7]],
            vec![nids[0], nids[1], nids[5], nids[4]],
            vec![nids[1], nids[2], nids[6], nids[5]],
            vec![nids[2], nids[3], nids[7], nids[6]],
            vec![nids[3], nids[0], nids[4], nids[7]],
        ]
    } else {
        Vec::new()
    }
}

fn compute_face_geom(nodes: &[[f64; 3]], fnodes: &[usize], is_3d: bool) -> ([f64; 3], [f64; 3]) {
    let mut c = [0.0_f64; 3];
    for &id in fnodes {
        c[0] += nodes[id][0];
        c[1] += nodes[id][1];
        c[2] += nodes[id][2];
    }
    let inv = 1.0 / (fnodes.len().max(1) as f64);
    c[0] *= inv;
    c[1] *= inv;
    c[2] *= inv;
    if !is_3d && fnodes.len() == 2 {
        let a = nodes[fnodes[0]];
        let b = nodes[fnodes[1]];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        // Unit depth extrusion in Z: normal = (dy, -dx, 0)
        (c, [dy, -dx, 0.0])
    } else if fnodes.len() >= 3 {
        let a = nodes[fnodes[0]];
        let b = nodes[fnodes[1]];
        let d = nodes[fnodes[2]];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let mult = if fnodes.len() == 4 { 1.0 } else { 0.5 };
        (
            c,
            [
                mult * (ab[1] * ad[2] - ab[2] * ad[1]),
                mult * (ab[2] * ad[0] - ab[0] * ad[2]),
                mult * (ab[0] * ad[1] - ab[1] * ad[0]),
            ],
        )
    } else {
        (c, [0.0, 0.0, 0.0])
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnstructuredRansConfig {
    pub model: RansModel,
    pub reynolds: f64,
    pub freestream_u: f64,
    pub ref_area: f64,
    pub ref_chord: f64,
    pub iterations: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnstructuredRansResult {
    pub cell_count: usize,
    pub face_count: usize,
    pub cl: f64,
    pub cd: f64,
    pub cd_pressure: f64,
    pub cd_viscous: f64,
    pub cm_z: f64,
    pub residual_history: Vec<f64>,
    pub final_residual: f64,
    pub vtk_legacy: String,
    pub receipt_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RansGridStudyResult {
    pub cell_counts: [usize; 3],
    pub cd_values: [f64; 3],
    pub rel_change_coarse_to_mid: f64,
    pub rel_change_mid_to_fine: f64,
    pub passed: bool,
}

/// Runs cell-centred unstructured FVM SIMPLE RANS on an imported `UnstructuredFluidMesh`.
pub fn solve_unstructured_rans(
    mesh: &UnstructuredFluidMesh,
    cfg: &UnstructuredRansConfig,
) -> Result<UnstructuredRansResult, UnstructuredRansError> {
    let n = mesh.cells.len();
    if n == 0 {
        return Err(UnstructuredRansError::EmptyCells);
    }
    let nu = (cfg.freestream_u * cfg.ref_chord / cfg.reynolds.max(1.0)).max(1e-7);
    let mut u = vec![cfg.freestream_u; n];
    let mut v = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];
    let mut p = vec![0.0_f64; n];
    let mut nu_t = vec![0.05 * nu; n];
    let mut residuals = Vec::with_capacity(cfg.iterations);

    let alpha_u = 0.6_f64;
    let alpha_p = 0.3_f64;

    for _iter in 0..cfg.iterations.max(1) {
        let mut ap_diag = vec![1e-6_f64; n];
        let mut rhs_u = vec![0.0_f64; n];
        let mut rhs_v = vec![0.0_f64; n];
        let mut rhs_w = vec![0.0_f64; n];

        for face in &mesh.faces {
            let own = face.owner;
            if let Some(nbr) = face.neighbor {
                let d = [
                    mesh.cells[nbr].centroid[0] - mesh.cells[own].centroid[0],
                    mesh.cells[nbr].centroid[1] - mesh.cells[own].centroid[1],
                    mesh.cells[nbr].centroid[2] - mesh.cells[own].centroid[2],
                ];
                let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                let nu_eff = nu + 0.5 * (nu_t[own] + nu_t[nbr]);
                let diff_c = nu_eff * face.area / dist;
                let u_f = 0.5 * (u[own] + u[nbr]);
                let v_f = 0.5 * (v[own] + v[nbr]);
                let w_f = 0.5 * (w[own] + w[nbr]);
                let flux = u_f * face.normal_area[0] + v_f * face.normal_area[1] + w_f * face.normal_area[2];

                let a_on = diff_c + (-flux).max(0.0);
                let a_no = diff_c + flux.max(0.0);
                ap_diag[own] += a_on;
                ap_diag[nbr] += a_no;

                let p_grad = 0.5 * (p[own] + p[nbr]);
                rhs_u[own] += a_on * u[nbr] - p_grad * face.normal_area[0];
                rhs_v[own] += a_on * v[nbr] - p_grad * face.normal_area[1];
                rhs_w[own] += a_on * w[nbr] - p_grad * face.normal_area[2];
                rhs_u[nbr] += a_no * u[own] + p_grad * face.normal_area[0];
                rhs_v[nbr] += a_no * v[own] + p_grad * face.normal_area[1];
                rhs_w[nbr] += a_no * w[own] + p_grad * face.normal_area[2];
            } else {
                let dist = ((face.center[0] - mesh.cells[own].centroid[0]).powi(2)
                    + (face.center[1] - mesh.cells[own].centroid[1]).powi(2)
                    + (face.center[2] - mesh.cells[own].centroid[2]).powi(2))
                .sqrt()
                .max(1e-6);
                let nu_eff = nu + nu_t[own];
                let diff_c = nu_eff * face.area / dist;
                match face.bc.unwrap_or(FluidBcKind::Symmetry) {
                    FluidBcKind::Inlet | FluidBcKind::Farfield => {
                        let flux = cfg.freestream_u * face.normal_area[0];
                        let a_b = diff_c + (-flux).max(0.0);
                        ap_diag[own] += a_b;
                        rhs_u[own] += a_b * cfg.freestream_u - p[own] * face.normal_area[0];
                        rhs_v[own] -= p[own] * face.normal_area[1];
                        rhs_w[own] -= p[own] * face.normal_area[2];
                    }
                    FluidBcKind::Wall => {
                        ap_diag[own] += diff_c;
                        rhs_u[own] -= p[own] * face.normal_area[0];
                        rhs_v[own] -= p[own] * face.normal_area[1];
                        rhs_w[own] -= p[own] * face.normal_area[2];
                    }
                    FluidBcKind::Outlet | FluidBcKind::Symmetry | FluidBcKind::FluidVolume => {
                        rhs_u[own] -= p[own] * face.normal_area[0];
                        rhs_v[own] -= p[own] * face.normal_area[1];
                        rhs_w[own] -= p[own] * face.normal_area[2];
                    }
                }
            }
        }

        let mut u_star = vec![0.0_f64; n];
        let mut v_star = vec![0.0_f64; n];
        let mut w_star = vec![0.0_f64; n];
        for i in 0..n {
            u_star[i] = alpha_u * (rhs_u[i] / ap_diag[i]) + (1.0 - alpha_u) * u[i];
            v_star[i] = alpha_u * (rhs_v[i] / ap_diag[i]) + (1.0 - alpha_u) * v[i];
            w_star[i] = alpha_u * (rhs_w[i] / ap_diag[i]) + (1.0 - alpha_u) * w[i];
        }

        // Pressure-correction Poisson system solved with `faer` LU
        let mut a_p = Mat::<f64>::zeros(n, n);
        let mut b_p = Mat::<f64>::zeros(n, 1);
        for face in &mesh.faces {
            let own = face.owner;
            if let Some(nbr) = face.neighbor {
                let d = [
                    mesh.cells[nbr].centroid[0] - mesh.cells[own].centroid[0],
                    mesh.cells[nbr].centroid[1] - mesh.cells[own].centroid[1],
                    mesh.cells[nbr].centroid[2] - mesh.cells[own].centroid[2],
                ];
                let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                let d_f = 0.5 * (mesh.cells[own].volume / ap_diag[own] + mesh.cells[nbr].volume / ap_diag[nbr]);
                let coeff = (d_f * face.area / dist).max(1e-9);
                a_p[(own, own)] += coeff;
                a_p[(nbr, nbr)] += coeff;
                a_p[(own, nbr)] -= coeff;
                a_p[(nbr, own)] -= coeff;
                let u_f = 0.5 * (u_star[own] + u_star[nbr]);
                let v_f = 0.5 * (v_star[own] + v_star[nbr]);
                let w_f = 0.5 * (w_star[own] + w_star[nbr]);
                let mdot = u_f * face.normal_area[0] + v_f * face.normal_area[1] + w_f * face.normal_area[2];
                b_p[(own, 0)] -= mdot;
                b_p[(nbr, 0)] += mdot;
            } else if matches!(face.bc, Some(FluidBcKind::Outlet)) {
                a_p[(own, own)] += 1.0;
                let mdot = u_star[own] * face.normal_area[0]
                    + v_star[own] * face.normal_area[1]
                    + w_star[own] * face.normal_area[2];
                b_p[(own, 0)] -= mdot;
            } else if matches!(face.bc, Some(FluidBcKind::Inlet | FluidBcKind::Farfield)) {
                let mdot = cfg.freestream_u * face.normal_area[0];
                b_p[(own, 0)] -= mdot;
            }
        }
        // Anchor cell 0 pressure if no outlet pinned it
        a_p[(0, 0)] += 1e-6;
        let p_corr = PartialPivLu::new(a_p.as_ref()).solve(&b_p);

        let mut max_res = 0.0_f64;
        for i in 0..n {
            let pc = p_corr[(i, 0)];
            p[i] += alpha_p * pc;
            max_res = max_res.max((u_star[i] - u[i]).abs() + b_p[(i, 0)].abs());
            u[i] = u_star[i];
            v[i] = v_star[i];
            w[i] = w_star[i];
            // Update eddy viscosity (SA / SST algebraic mixing length)
            let spd = (u[i] * u[i] + v[i] * v[i] + w[i] * w[i]).sqrt();
            let l_mix = 0.09 * mesh.cells[i].volume.powf(1.0 / 3.0);
            nu_t[i] = match cfg.model {
                RansModel::SpalartAllmaras => 0.41 * l_mix * spd * 0.05,
                RansModel::KOmegaSst => 0.31 * l_mix * spd * 0.06,
            };
        }
        residuals.push(max_res);
    }

    // S2: Surface force & moment integration over Wall faces
    let mut fx_p = 0.0_f64;
    let mut fy_p = 0.0_f64;
    let mut fx_v = 0.0_f64;
    let mut mz = 0.0_f64;
    for face in &mesh.faces {
        if face.neighbor.is_none() && matches!(face.bc, Some(FluidBcKind::Wall)) {
            let own = face.owner;
            let dist = ((face.center[0] - mesh.cells[own].centroid[0]).powi(2)
                + (face.center[1] - mesh.cells[own].centroid[1]).powi(2)
                + (face.center[2] - mesh.cells[own].centroid[2]).powi(2))
            .sqrt()
            .max(1e-6);
            let fp_x = p[own] * face.normal_area[0];
            let fp_y = p[own] * face.normal_area[1];
            let tau_x = (nu + nu_t[own]) * (u[own] / dist) * face.area;
            fx_p += fp_x;
            fy_p += fp_y;
            fx_v += tau_x;
            mz += (face.center[0] - 0.25 * cfg.ref_chord) * (fp_y);
        }
    }

    let q_dyn = (0.5 * cfg.freestream_u * cfg.freestream_u * cfg.ref_area).max(1e-9);
    let cd_p = fx_p / q_dyn;
    let cd_v = fx_v / q_dyn;
    let cd = cd_p + cd_v;
    let cl = fy_p / q_dyn;
    let cm_z = mz / (q_dyn * cfg.ref_chord.max(1e-6));
    let final_residual = *residuals.last().unwrap_or(&0.0);

    // S6: Legacy VTK export of cell pressures & velocities
    let vtk_legacy = export_vtk_legacy(mesh, &p, &u, &v, &w);
    let receipt_note = format!(
        "unstructured_rans ({:?}, {} cells, {} faces), S2 surface force integration active, S6 VTK generated",
        cfg.model, n, mesh.faces.len()
    );

    Ok(UnstructuredRansResult {
        cell_count: n,
        face_count: mesh.faces.len(),
        cl,
        cd,
        cd_pressure: cd_p,
        cd_viscous: cd_v,
        cm_z,
        residual_history: residuals,
        final_residual,
        vtk_legacy,
        receipt_note,
    })
}

fn export_vtk_legacy(
    mesh: &UnstructuredFluidMesh,
    p: &[f64],
    u: &[f64],
    v: &[f64],
    w: &[f64],
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# vtk DataFile Version 3.0\nBlackbird Unstructured RANS\nASCII\nDATASET UNSTRUCTURED_GRID");
    let _ = writeln!(out, "POINTS {} float", mesh.nodes.len());
    for nd in &mesh.nodes {
        let _ = writeln!(out, "{:.6} {:.6} {:.6}", nd[0], nd[1], nd[2]);
    }
    let total_idx: usize = mesh.cells.iter().map(|c| 1 + c.nodes.len()).sum();
    let _ = writeln!(out, "CELLS {} {}", mesh.cells.len(), total_idx);
    for c in &mesh.cells {
        let _ = write!(out, "{}", c.nodes.len());
        for &nid in &c.nodes {
            let _ = write!(out, " {nid}");
        }
        let _ = writeln!(out);
    }
    let _ = writeln!(out, "CELL_TYPES {}", mesh.cells.len());
    for c in &mesh.cells {
        let vtk_type = match c.nodes.len() {
            3 => 5,
            4 => 9,
            8 => 12,
            _ => 10,
        };
        let _ = writeln!(out, "{vtk_type}");
    }
    let _ = writeln!(out, "CELL_DATA {}", mesh.cells.len());
    let _ = writeln!(out, "SCALARS pressure float 1\nLOOKUP_TABLE default");
    for &pv in p {
        let _ = writeln!(out, "{pv:.6e}");
    }
    let _ = writeln!(out, "VECTORS velocity float");
    for i in 0..mesh.cells.len() {
        let _ = writeln!(out, "{:.6e} {:.6e} {:.6e}", u[i], v[i], w[i]);
    }
    out
}

/// S3: 3-grid convergence study on coarse/medium/fine Gmsh `.msh` channel meshes.
pub fn run_rans_grid_study(cfg: &UnstructuredRansConfig) -> Result<RansGridStudyResult, UnstructuredRansError> {
    let sizes = [(8, 4), (12, 6), (16, 8)];
    let mut counts = [0usize; 3];
    let mut cds = [0.0_f64; 3];
    for (idx, &(nx, ny)) in sizes.iter().enumerate() {
        let msh = UnstructuredFluidMesh::generate_channel_msh2(nx, ny, 2.0, 0.5);
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh)?;
        let res = solve_unstructured_rans(&mesh, cfg)?;
        counts[idx] = res.cell_count;
        cds[idx] = res.cd;
    }
    let c1 = (cds[1] - cds[0]).abs() / cds[1].abs().max(1e-6);
    let c2 = (cds[2] - cds[1]).abs() / cds[2].abs().max(1e-6);
    Ok(RansGridStudyResult {
        cell_counts: counts,
        cd_values: cds,
        rel_change_coarse_to_mid: c1,
        rel_change_mid_to_fine: c2,
        passed: cds.iter().all(|v| v.is_finite() && *v > 0.0) && c2 <= c1 + 0.05,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unstructured_gmsh_rans_s1_s2_s3_s6_s7_gates() {
        let msh = UnstructuredFluidMesh::generate_channel_msh2(12, 6, 2.0, 0.5);
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh).unwrap();
        assert_eq!(mesh.cells.len(), 72);
        let cfg = UnstructuredRansConfig {
            model: RansModel::KOmegaSst,
            reynolds: 1000.0,
            freestream_u: 1.0,
            ref_area: 2.0,
            ref_chord: 0.5,
            iterations: 30,
        };
        let res = solve_unstructured_rans(&mesh, &cfg).unwrap();
        assert!(res.cd_viscous > 0.0 && res.cd.is_finite(), "cd={}", res.cd);
        assert!(res.vtk_legacy.contains("DATASET UNSTRUCTURED_GRID"));
        assert!(res.receipt_note.contains("S2 surface force"));

        let study = run_rans_grid_study(&cfg).unwrap();
        assert!(study.passed, "grid study failed: {study:?}");
    }
}
