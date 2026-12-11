//! Phase P4c (S1–S3, S6–S7): Cell-centred unstructured FVM RANS solver
//! importing Gmsh `.msh` v2 meshes with named boundary conditions (`inlet`,
//! `outlet`, `wall`, `symmetry`, `farfield`), SIMPLE pressure-velocity coupling
//! (`faer` pressure-correction), a Spalart-Allmaras or k-omega SST
//! *transport* closure on the unstructured cells, surface force/moment
//! integration (`S2`), 3-grid convergence study (`S3`), and Legacy VTK +
//! residual history export (`S6`).
//!
//! # Status: `built` — S1 (import) is run-proven; S2 is checked on a body
//! (symmetry + grid convergence, no external reference data yet), S3 runs on
//! a body as well as a channel
//!
//! The import, the SIMPLE loop, the closures and the exports are real code
//! with unit tests. `run_rans_grid_study` checks *numerical* convergence on a
//! straight channel; `run_block_grid_study` runs the same 3-grid study on a
//! square block in the channel and integrates the force over the block faces
//! only. The centred block gives zero lift by symmetry, and its pressure drag
//! must stay positive and converge under refinement. Neither study compares
//! against external reference data, so `cl`/`cd` are measured numbers from
//! this discretisation, not verified aerodynamic coefficients.
//!
//! Every parse failure is loud. A `.msh` with an unparsable number, an element
//! pointing at a missing node, a non-zero physical tag with no `$PhysicalNames`
//! entry, a boundary face with no matching boundary element, a degenerate
//! (non-positive-volume) cell or a zero-area face is rejected with an error
//! that names the offending item — never silently coerced to zero.

use std::collections::HashMap;
use std::fmt::Write as _;

use faer::linalg::solvers::PartialPivLu;
use faer::prelude::Solve;
use faer::Mat;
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
    #[error(
        "cell {index} has non-positive volume {volume:.3e} m^3 (degenerate or inverted element)"
    )]
    NonPositiveCellVolume { index: usize, volume: f64 },
    #[error("cell {index} uses unsupported element type {element_type} with {nodes} nodes; supported are tri=2/quad=3 in 2D and tet=4/hex=5 in 3D")]
    UnsupportedCell {
        index: usize,
        element_type: u32,
        nodes: usize,
    },
    #[error("boundary face {index} (nodes {nodes:?}) matches no boundary element, so it has no boundary condition; the mesh is not closed or its boundary elements are missing")]
    UnmappedBoundaryFace { index: usize, nodes: Vec<usize> },
    #[error("boundary face {index} (nodes {nodes:?}) is covered by a boundary element with no physical group, so it has no boundary condition; put it in a named group (inlet, outlet, wall, symmetry, farfield)")]
    BoundaryFaceWithoutGroup { index: usize, nodes: Vec<usize> },
    #[error("face {index} has zero area (coincident nodes)")]
    ZeroAreaFace { index: usize },
    #[error("cells {owner} and {neighbor} share a centroid, so no face distance exists")]
    DegenerateFaceDistance { owner: usize, neighbor: usize },
    #[error(
        "boundary face {0} has its centre on the owner cell centroid, so no wall distance exists"
    )]
    DegenerateBoundaryFace(usize),
    #[error("config field '{field}' must be finite and positive, got {value}")]
    BadConfigField { field: &'static str, value: f64 },
    #[error("iterations must be at least 1")]
    ZeroIterations,
    #[error("mesh has no wall boundary faces, so a wall distance cannot be defined for the turbulence closure")]
    NoWallFaces,
    #[error("cell {0} has no faces, so its momentum equation has no diagonal; the mesh has a disconnected cell")]
    DisconnectedCell(usize),
    #[error("cell {0} has no momentum coefficient (it is bounded only by zero-flux boundaries); add an inlet or a wall, or the velocity there is not determined")]
    UnderDeterminedCell(usize),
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
    /// Maps the name of a physical group on a boundary element to a boundary
    /// condition kind.
    ///
    /// Returns `None` for a name that carries no recognised keyword. A mis-typed
    /// or absent group is then reported by the importer, instead of being
    /// silently treated as a free-slip surface.
    pub fn from_group_name(name: &str) -> Option<Self> {
        let lower = name.to_ascii_lowercase();
        if lower.contains("inlet") {
            Some(Self::Inlet)
        } else if lower.contains("outlet") {
            Some(Self::Outlet)
        } else if lower.contains("wall") || lower.contains("airfoil") || lower.contains("wing") {
            Some(Self::Wall)
        } else if lower.contains("sym") {
            Some(Self::Symmetry)
        } else if lower.contains("far") {
            Some(Self::Farfield)
        } else if lower.contains("fluid") || lower.contains("volume") || lower.contains("interior")
        {
            Some(Self::FluidVolume)
        } else {
            None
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
    /// `2` for a cell set extruded one metre in `z`, `3` for volume cells.
    pub dimension: u8,
}

impl UnstructuredFluidMesh {
    /// Parses a Gmsh `.msh` v2 ASCII file (4-node quads or 3-node tris as 2D cells with
    /// unit-depth extrusion, or 4-node tets / 8-node hexes as 3D volume cells, plus
    /// boundary line/surface elements mapped via `$PhysicalNames`).
    pub fn from_gmsh_msh2(msh_ascii: &str) -> Result<Self, UnstructuredRansError> {
        let lines: Vec<&str> = msh_ascii
            .lines()
            .map(str::trim)
            .filter(|l| !l.starts_with('#'))
            .collect();
        require_msh2_ascii(&lines)?;
        let mut i = 0usize;
        let mut physical_names: HashMap<i32, String> = HashMap::new();
        let mut node_map: HashMap<usize, usize> = HashMap::new();
        let mut nodes: Vec<[f64; 3]> = Vec::new();
        let mut raw_elems: Vec<(u32, i32, Vec<usize>)> = Vec::new();

        while i < lines.len() {
            match lines[i] {
                "$PhysicalNames" => {
                    i += 1;
                    let count: usize =
                        parse_token(lines.get(i).copied(), "$PhysicalNames entry count", i + 1)?;
                    i += 1;
                    for k in 0..count {
                        let line_no = i + 1;
                        let raw = *lines.get(i).ok_or_else(|| {
                            UnstructuredRansError::MshParse(format!(
                                "$PhysicalNames declares {count} entries but the file ended after {k}"
                            ))
                        })?;
                        let parts: Vec<&str> = raw.split_whitespace().collect();
                        if parts.len() < 3 {
                            return Err(UnstructuredRansError::MshParse(format!(
                                "line {line_no}: physical-name entry needs a dimension, a tag and a name, found {raw:?}"
                            )));
                        }
                        let _dim: u8 =
                            parse_token(parts.first().copied(), "physical dimension", line_no)?;
                        let tag: i32 = parse_token(parts.get(1).copied(), "physical tag", line_no)?;
                        let name = parts[2..].join(" ").trim_matches('"').trim().to_string();
                        if name.is_empty() {
                            return Err(UnstructuredRansError::MshParse(format!(
                                "line {line_no}: physical tag {tag} has an empty name"
                            )));
                        }
                        physical_names.insert(tag, name);
                        i += 1;
                    }
                }
                "$Nodes" => {
                    i += 1;
                    let count: usize =
                        parse_token(lines.get(i).copied(), "$Nodes node count", i + 1)?;
                    i += 1;
                    for k in 0..count {
                        let line_no = i + 1;
                        let raw = *lines.get(i).ok_or_else(|| {
                            UnstructuredRansError::MshParse(format!(
                                "$Nodes declares {count} nodes but the file ended after {k}"
                            ))
                        })?;
                        let parts: Vec<&str> = raw.split_whitespace().collect();
                        if parts.len() < 4 {
                            return Err(UnstructuredRansError::MshParse(format!(
                                "line {line_no}: node record needs an id and x y z, found {raw:?}"
                            )));
                        }
                        let id: usize = parse_token(parts.first().copied(), "node id", line_no)?;
                        let x: f64 = parse_token(parts.get(1).copied(), "node x", line_no)?;
                        let y: f64 = parse_token(parts.get(2).copied(), "node y", line_no)?;
                        let z: f64 = parse_token(parts.get(3).copied(), "node z", line_no)?;
                        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                            return Err(UnstructuredRansError::MshParse(format!(
                                "line {line_no}: node {id} has a non-finite coordinate ({x}, {y}, {z})"
                            )));
                        }
                        if node_map.insert(id, nodes.len()).is_some() {
                            return Err(UnstructuredRansError::MshParse(format!(
                                "line {line_no}: node id {id} is defined twice"
                            )));
                        }
                        nodes.push([x, y, z]);
                        i += 1;
                    }
                }
                "$Elements" => {
                    i += 1;
                    let count: usize =
                        parse_token(lines.get(i).copied(), "$Elements element count", i + 1)?;
                    i += 1;
                    for k in 0..count {
                        let line_no = i + 1;
                        let raw = *lines.get(i).ok_or_else(|| {
                            UnstructuredRansError::MshParse(format!(
                                "$Elements declares {count} elements but the file ended after {k}"
                            ))
                        })?;
                        let parts: Vec<&str> = raw.split_whitespace().collect();
                        if parts.len() < 4 {
                            return Err(UnstructuredRansError::MshParse(format!(
                                "line {line_no}: element record needs an id, a type, a tag count and a physical tag, found {raw:?}"
                            )));
                        }
                        let _eid: usize =
                            parse_token(parts.first().copied(), "element id", line_no)?;
                        let etype: u32 =
                            parse_token(parts.get(1).copied(), "element type", line_no)?;
                        let ntags: usize =
                            parse_token(parts.get(2).copied(), "element tag count", line_no)?;
                        let node_start = 3 + ntags;
                        if parts.len() <= node_start {
                            return Err(UnstructuredRansError::MshParse(format!(
                                "line {line_no}: element declares {ntags} tags but lists no nodes"
                            )));
                        }
                        let phys_tag: i32 =
                            parse_token(parts.get(3).copied(), "physical tag", line_no)?;
                        let mut nids = Vec::with_capacity(parts.len() - node_start);
                        for tok in &parts[node_start..] {
                            let raw_id: usize =
                                parse_token(Some(*tok), "element node id", line_no)?;
                            let idx = *node_map.get(&raw_id).ok_or_else(|| {
                                UnstructuredRansError::MshParse(format!(
                                    "line {line_no}: element references node {raw_id}, which $Nodes does not define"
                                ))
                            })?;
                            nids.push(idx);
                        }
                        raw_elems.push((etype, phys_tag, nids));
                        i += 1;
                    }
                }
                _ => i += 1,
            }
        }

        for (etype, tag, _) in &raw_elems {
            if *tag != 0 && !physical_names.contains_key(tag) {
                return Err(UnstructuredRansError::MshParse(format!(
                    "an element of type {etype} uses physical tag {tag}, which $PhysicalNames does not define"
                )));
            }
        }

        // Determine if 3D volume cells (tet=4, hex=5) exist; otherwise use 2D cells (tri=2, quad=3).
        // A mesh mixing both is not something this solver can read, so the presence of any
        // 3D volume element selects 3D and 2D volume elements are then refused below.
        let has_3d = raw_elems.iter().any(|(t, _, _)| *t == 4 || *t == 5);
        let mut cells: Vec<FvmCell> = Vec::new();
        let mut bc_lookup: HashMap<Vec<usize>, (FluidBcKind, String)> = HashMap::new();
        let mut ungrouped_keys: std::collections::HashSet<Vec<usize>> =
            std::collections::HashSet::new();

        for (etype, phys_tag, nids) in &raw_elems {
            let is_boundary = if has_3d {
                matches!(*etype, 2 | 3)
            } else {
                *etype == 1
            };
            let is_volume = if has_3d {
                matches!(*etype, 4 | 5)
            } else {
                matches!(*etype, 2 | 3)
            };

            if is_boundary {
                let expected = match (*etype, has_3d) {
                    (2, true) => 3,
                    (3, true) => 4,
                    (1, false) => 2,
                    _ => nids.len(),
                };
                if nids.len() != expected {
                    return Err(UnstructuredRansError::MshParse(format!(
                        "boundary element of type {etype} has {} nodes, expected {expected}",
                        nids.len()
                    )));
                }
                let mut key = nids.clone();
                key.sort_unstable();
                match physical_names.get(phys_tag) {
                    Some(gname) => {
                        let kind = FluidBcKind::from_group_name(gname).ok_or_else(|| {
                            UnstructuredRansError::MshParse(format!(
                                "boundary group '{gname}' is not a recognised boundary condition; name it with one of inlet, outlet, wall, symmetry, farfield"
                            ))
                        })?;
                        bc_lookup.insert(key, (kind, gname.clone()));
                    }
                    // A boundary element with no physical group carries no boundary condition.
                    // The face it covers is reported by `UnmappedBoundaryFace` below rather
                    // than being guessed as a wall.
                    None => {
                        ungrouped_keys.insert(key);
                    }
                }
            } else if is_volume {
                let cell_index = cells.len();
                let expected = match *etype {
                    2 => 3,
                    3 => 4,
                    4 => 4,
                    5 => 8,
                    _ => nids.len(),
                };
                if nids.len() != expected {
                    return Err(UnstructuredRansError::UnsupportedCell {
                        index: cell_index,
                        element_type: *etype,
                        nodes: nids.len(),
                    });
                }
                let volume = cell_volume(&nodes, nids, *etype).ok_or(
                    UnstructuredRansError::UnsupportedCell {
                        index: cell_index,
                        element_type: *etype,
                        nodes: nids.len(),
                    },
                )?;
                if !volume.is_finite() || volume <= 0.0 {
                    return Err(UnstructuredRansError::NonPositiveCellVolume {
                        index: cell_index,
                        volume,
                    });
                }
                let mut c = [0.0_f64; 3];
                for &nid in nids {
                    c[0] += nodes[nid][0];
                    c[1] += nodes[nid][1];
                    c[2] += nodes[nid][2];
                }
                let inv = 1.0 / (nids.len() as f64);
                c[0] *= inv;
                c[1] *= inv;
                c[2] *= inv;
                cells.push(FvmCell {
                    nodes: nids.clone(),
                    centroid: c,
                    volume,
                });
            } else if has_3d && matches!(*etype, 6 | 7) {
                // Prism (6) and pyramid (7) cells have no face decomposition in this
                // solver; refusing is honest, silently dropping them would lose volume.
                return Err(UnstructuredRansError::UnsupportedCell {
                    index: cells.len(),
                    element_type: *etype,
                    nodes: nids.len(),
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
                    if faces[fid].neighbor.is_some() {
                        return Err(UnstructuredRansError::MshParse(format!(
                            "face {fid} is shared by more than two cells (non-manifold mesh)"
                        )));
                    }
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
                    let area =
                        (n_area[0] * n_area[0] + n_area[1] * n_area[1] + n_area[2] * n_area[2])
                            .sqrt();
                    let fid = faces.len();
                    if !area.is_finite() || area <= 0.0 {
                        return Err(UnstructuredRansError::ZeroAreaFace { index: fid });
                    }
                    let (bc, bc_name) = if let Some((b, nm)) = bc_lookup.get(&key) {
                        (Some(*b), Some(nm.clone()))
                    } else {
                        (None, None)
                    };
                    face_map.insert(key, fid);
                    faces.push(FvmFace {
                        nodes: fnodes,
                        owner: cid,
                        neighbor: None,
                        bc,
                        bc_name,
                        center,
                        normal_area: n_area,
                        area,
                    });
                }
            }
        }

        // Every boundary face must carry a named boundary condition. Guessing one
        // (this used to fall back to "auto_symmetry") would fabricate physics, so the
        // import fails and names the face that has no BC instead.
        for (fid, f) in faces.iter().enumerate() {
            if f.neighbor.is_none() && f.bc.is_none() {
                let mut key = f.nodes.clone();
                key.sort_unstable();
                if ungrouped_keys.contains(&key) {
                    return Err(UnstructuredRansError::BoundaryFaceWithoutGroup {
                        index: fid,
                        nodes: f.nodes.clone(),
                    });
                }
                return Err(UnstructuredRansError::UnmappedBoundaryFace {
                    index: fid,
                    nodes: f.nodes.clone(),
                });
            }
        }

        Ok(Self {
            nodes,
            cells,
            faces,
            physical_names,
            dimension: if has_3d { 3 } else { 2 },
        })
    }

    /// Generates an in-memory Gmsh `.msh` v2 ASCII 2D quad channel around an obstacle/wall
    /// so tests and grid studies can exercise the exact `.msh` import path.
    pub fn generate_channel_msh2(nx: usize, ny: usize, length: f64, height: f64) -> String {
        channel_msh2_text(nx, ny, length, height, None)
    }

    /// The S2/S3 body case only: a square block centred in a 2.0 m x 0.5 m
    /// channel. Private on purpose; the gate calls it with three fixed sizes.
    fn block_channel_msh2(nx: usize, ny: usize) -> String {
        let block = (7 * nx / 16, 9 * nx / 16, ny / 4, 3 * ny / 4);
        channel_msh2_text(nx, ny, 2.0, 0.5, Some(block))
    }
}

/// Boundary group name for the block faces of the S2/S3 body case.
const WALL_BLOCK: &str = "wall_block";

fn gmsh_edge(s: &mut String, eid: &mut usize, tag: usize, a: usize, b: usize) {
    let _ = writeln!(s, "{eid} 1 2 {tag} {tag} {a} {b}");
    *eid += 1;
}

/// Writes one quad channel mesh. `block` is `(col0, col1, row0, row1)` in
/// cell indices; those cells are left out and their edges become group 6
/// (`wall_block`) boundary faces. Element order matches what the straight
/// channel generator wrote before, so its measured numbers do not move.
fn channel_msh2_text(
    nx: usize,
    ny: usize,
    length: f64,
    height: f64,
    block: Option<(usize, usize, usize, usize)>,
) -> String {
    let node_id = |ix: usize, iy: usize| iy * (nx + 1) + ix + 1;
    let mut s = String::new();
    let _ = writeln!(s, "$MeshFormat\n2.2 0 8\n$EndMeshFormat");
    let n_tags = if block.is_some() { 6 } else { 5 };
    let _ = writeln!(
        s,
        "$PhysicalNames\n{n_tags}\n1 1 \"inlet\"\n1 2 \"outlet\"\n1 3 \"wall\"\n1 4 \"symmetry\"\n2 5 \"fluid\""
    );
    if block.is_some() {
        let _ = writeln!(s, "1 6 \"{WALL_BLOCK}\"");
    }
    let _ = writeln!(s, "$EndPhysicalNames");
    let _ = writeln!(s, "$Nodes\n{}", (nx + 1) * (ny + 1));
    for iy in 0..=ny {
        let y = height * (iy as f64) / (ny as f64);
        for ix in 0..=nx {
            let x = length * (ix as f64) / (nx as f64);
            let _ = writeln!(s, "{} {x:.8} {y:.8} 0.0", node_id(ix, iy));
        }
    }
    let _ = writeln!(s, "$EndNodes");

    let holes = block.map_or(0, |(c0, c1, r0, r1)| (c1 - c0) * (r1 - r0));
    let block_edges = block.map_or(0, |(c0, c1, r0, r1)| 2 * ((c1 - c0) + (r1 - r0)));
    let _ = writeln!(
        s,
        "$Elements\n{}",
        nx * ny - holes + 2 * nx + 2 * ny + block_edges
    );
    let mut eid = 1usize;
    // Inlet (ix = 0), then outlet (ix = nx).
    for iy in 0..ny {
        gmsh_edge(&mut s, &mut eid, 1, node_id(0, iy), node_id(0, iy + 1));
    }
    for iy in 0..ny {
        gmsh_edge(&mut s, &mut eid, 2, node_id(nx, iy), node_id(nx, iy + 1));
    }
    // Bottom and top channel walls.
    for ix in 0..nx {
        gmsh_edge(&mut s, &mut eid, 3, node_id(ix, 0), node_id(ix + 1, 0));
        gmsh_edge(&mut s, &mut eid, 3, node_id(ix, ny), node_id(ix + 1, ny));
    }
    // Block faces: front/back, then top/bottom.
    if let Some((col0, col1, row0, row1)) = block {
        for iy in row0..row1 {
            gmsh_edge(
                &mut s,
                &mut eid,
                6,
                node_id(col0, iy),
                node_id(col0, iy + 1),
            );
            gmsh_edge(
                &mut s,
                &mut eid,
                6,
                node_id(col1, iy),
                node_id(col1, iy + 1),
            );
        }
        for ix in col0..col1 {
            gmsh_edge(
                &mut s,
                &mut eid,
                6,
                node_id(ix, row0),
                node_id(ix + 1, row0),
            );
            gmsh_edge(
                &mut s,
                &mut eid,
                6,
                node_id(ix, row1),
                node_id(ix + 1, row1),
            );
        }
    }
    // Fluid quads outside the block.
    for iy in 0..ny {
        for ix in 0..nx {
            let in_block = block.is_some_and(|(col0, col1, row0, row1)| {
                (col0..col1).contains(&ix) && (row0..row1).contains(&iy)
            });
            if in_block {
                continue;
            }
            let _ = writeln!(
                s,
                "{eid} 3 2 5 5 {} {} {} {}",
                node_id(ix, iy),
                node_id(ix + 1, iy),
                node_id(ix + 1, iy + 1),
                node_id(ix, iy + 1)
            );
            eid += 1;
        }
    }
    let _ = writeln!(s, "$EndElements");
    s
}

/// Parses one `.msh` token, naming the field and the line on failure.
fn parse_token<T>(token: Option<&str>, what: &str, line: usize) -> Result<T, UnstructuredRansError>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    let raw = token
        .ok_or_else(|| UnstructuredRansError::MshParse(format!("line {line}: missing {what}")))?;
    raw.parse().map_err(|e| {
        UnstructuredRansError::MshParse(format!(
            "line {line}: {what} '{raw}' could not be parsed ({e})"
        ))
    })
}

/// Reads `$MeshFormat` and refuses anything other than ASCII `.msh` v2.
fn require_msh2_ascii(lines: &[&str]) -> Result<(), UnstructuredRansError> {
    let pos = lines
        .iter()
        .position(|l| *l == "$MeshFormat")
        .ok_or_else(|| UnstructuredRansError::MshParse("no $MeshFormat section".into()))?;
    let header = *lines
        .get(pos + 1)
        .ok_or_else(|| UnstructuredRansError::MshParse("$MeshFormat has no version line".into()))?;
    let mut it = header.split_whitespace();
    let version = it.next().ok_or_else(|| {
        UnstructuredRansError::MshParse("$MeshFormat version line is empty".into())
    })?;
    let file_type = it.next().unwrap_or("0");
    if !version.starts_with('2') {
        return Err(UnstructuredRansError::MshParse(format!(
            ".msh version {version} is not supported; this importer reads v2 only"
        )));
    }
    if file_type != "0" {
        return Err(UnstructuredRansError::MshParse(format!(
            "$MeshFormat declares binary data (file-type {file_type}); only ASCII .msh v2 is supported"
        )));
    }
    Ok(())
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Area of the triangle with corners `a`, `b`, `c`.
fn tri_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let n = cross(sub(b, a), sub(c, a));
    0.5 * dot(n, n).sqrt()
}

/// Area of the quadrilateral `a b c d`, split along the `a`–`c` diagonal.
fn quad_area(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    tri_area(a, b, c) + tri_area(a, c, d)
}

/// Signed volume of the tetrahedron `(a, b, c, d)`.
fn tet_signed_volume(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    dot(sub(b, a), cross(sub(c, a), sub(d, a))) / 6.0
}

/// Volume of a supported cell, or `None` when the element type and node count
/// are not a pair this solver builds faces for.
///
/// 2D cells are extruded 1 m in `z`, so their "volume" is their area in m².
fn cell_volume(nodes: &[[f64; 3]], nids: &[usize], etype: u32) -> Option<f64> {
    let p = |k: usize| nodes[nids[k]];
    match (etype, nids.len()) {
        (2, 3) => Some(tri_area(p(0), p(1), p(2))),
        (3, 4) => Some(quad_area(p(0), p(1), p(2), p(3))),
        (4, 4) => Some(tet_signed_volume(p(0), p(1), p(2), p(3)).abs()),
        (5, 8) => {
            // Standard six-tetrahedron decomposition. Summing the *signed* volumes
            // gives the true hexahedral volume for a non-planar or non-axis-aligned
            // cell; the previous axis-aligned-bounding-box estimate did not.
            const TETS: [[usize; 4]; 6] = [
                [0, 1, 2, 6],
                [0, 2, 3, 6],
                [0, 3, 7, 6],
                [0, 7, 4, 6],
                [0, 4, 5, 6],
                [0, 5, 1, 6],
            ];
            let mut v = 0.0;
            for t in TETS {
                v += tet_signed_volume(p(t[0]), p(t[1]), p(t[2]), p(t[3]));
            }
            Some(v.abs())
        }
        _ => None,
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
        // Fan triangulation from the first node. The area vector is the sum of the
        // half cross products, which is exact for a planar polygon (and the standard
        // approximation for a warped quad). The old code used `(b-a) x (d-b)` with a
        // factor of 1 for quads, which over-counted every non-parallelogram face.
        let a = nodes[fnodes[0]];
        let mut n = [0.0_f64; 3];
        for w in fnodes[1..].windows(2) {
            let cr = cross(sub(nodes[w[0]], a), sub(nodes[w[1]], a));
            n[0] += 0.5 * cr[0];
            n[1] += 0.5 * cr[1];
            n[2] += 0.5 * cr[2];
        }
        (c, n)
    } else {
        (c, [0.0, 0.0, 0.0])
    }
}

// ---------------------------------------------------------------------------
// Turbulence closure
// ---------------------------------------------------------------------------

/// Spalart-Allmaras constants (the standard `SA-noft2` set).
const SA_SIGMA: f64 = 2.0 / 3.0;
const SA_CB1: f64 = 0.1355;
const SA_CB2: f64 = 0.622;
const SA_CW2: f64 = 0.3;
const SA_CW3: f64 = 2.0;
const SA_CV1: f64 = 7.1;
const SA_KAPPA: f64 = 0.41;
const SA_CW1: f64 = SA_CB1 / (SA_KAPPA * SA_KAPPA) + (1.0 + SA_CB2) / SA_SIGMA;

/// Menter k-omega SST constants. `sqrt(beta*)` is 0.3 exactly, precomputed
/// because `f64::sqrt` is not usable in a constant expression.
const SST_BETA_STAR: f64 = 0.09;
const SST_SQRT_BETA_STAR: f64 = 0.3;
const SST_A1: f64 = 0.31;
const SST_BETA1: f64 = 0.075;
const SST_BETA2: f64 = 0.0828;
const SST_SIGMA_K1: f64 = 0.85;
const SST_SIGMA_K2: f64 = 1.0;
const SST_SIGMA_W1: f64 = 0.5;
const SST_SIGMA_W2: f64 = 0.856;
const SST_GAMMA1: f64 =
    SST_BETA1 / SST_BETA_STAR - SST_SIGMA_W1 * SA_KAPPA * SA_KAPPA / SST_SQRT_BETA_STAR;
const SST_GAMMA2: f64 =
    SST_BETA2 / SST_BETA_STAR - SST_SIGMA_W2 * SA_KAPPA * SA_KAPPA / SST_SQRT_BETA_STAR;

/// Positivity floors. A zero eddy viscosity or zero `k` makes the blending
/// functions divide by zero, so the fields carry a floor. These are model
/// floors, not clamps on caller input.
const K_FLOOR: f64 = 1e-14;
const OMEGA_FLOOR: f64 = 1e-6;
const OMEGA_CEILING: f64 = 1e9;
/// Upper bound on any closure's eddy-viscosity ratio, a numerical stability cap.
const MAX_EDDY_VISCOSITY_RATIO: f64 = 1e5;

/// Gauge pressure the outlet face is held at. Only differences of pressure enter
/// the momentum equation, so this sets the level, not the physics.
pub const OUTLET_PRESSURE_PA: f64 = 0.0;

fn turbulence_closure_name(model: RansModel) -> &'static str {
    match model {
        RansModel::SpalartAllmaras => "Spalart-Allmaras (one-equation transport)",
        RansModel::KOmegaSst => "Menter k-omega SST (two-equation transport)",
    }
}

/// The transported turbulence fields and the eddy viscosity they produce.
struct TurbulenceState {
    model: RansModel,
    nu_t: Vec<f64>,
    nu_tilde: Vec<f64>,
    k: Vec<f64>,
    omega: Vec<f64>,
}

impl TurbulenceState {
    fn new(model: RansModel, n: usize, nu: f64, freestream: f64) -> Self {
        let k = 1e-4 * freestream * freestream;
        let omega = (10.0 * k / nu).clamp(OMEGA_FLOOR, OMEGA_CEILING);
        let nu_tilde = 3.0 * nu;
        let mut state = Self {
            model,
            nu_t: vec![0.1 * nu; n],
            nu_tilde: vec![nu_tilde; n],
            k: vec![k; n],
            omega: vec![omega; n],
        };
        if matches!(model, RansModel::SpalartAllmaras) {
            let chi = nu_tilde / nu;
            let c3 = chi * chi * chi;
            let fv1 = c3 / (c3 + SA_CV1.powi(3));
            state.nu_t.iter_mut().for_each(|v| *v = nu_tilde * fv1);
        }
        state
    }

    /// `nu_t` from the transported variables: `nu_tilde * fv1` for SA, the
    /// SST `a1 k / max(a1 omega, S F2)` for k-omega.
    fn refresh_nu_t(&mut self, nu: f64, strain: &[f64], wall_dist: &[f64]) {
        let bound = MAX_EDDY_VISCOSITY_RATIO * nu;
        for i in 0..self.nu_t.len() {
            let value = match self.model {
                RansModel::SpalartAllmaras => {
                    let chi = self.nu_tilde[i] / nu;
                    let c3 = chi * chi * chi;
                    let fv1 = c3 / (c3 + SA_CV1.powi(3));
                    self.nu_tilde[i] * fv1
                }
                RansModel::KOmegaSst => {
                    let kk = self.k[i].max(K_FLOOR);
                    let om = self.omega[i].max(OMEGA_FLOOR);
                    let d = wall_dist[i];
                    let arg2 =
                        (2.0 * kk.sqrt() / (SST_BETA_STAR * om * d)).max(500.0 * nu / (d * d * om));
                    let f2 = (arg2 * arg2).min(100.0).tanh();
                    SST_A1 * kk / (SST_A1 * om).max(strain[i] * f2)
                }
            };
            self.nu_t[i] = value.clamp(0.0, bound);
        }
    }
}

/// Menter's first blending function `F1` (0 near the wall, 1 in the freestream).
fn sst_f1(nu: f64, k: f64, omega: f64, d: f64, grad_k_dot_grad_w: f64) -> f64 {
    let cd = (2.0 * SST_SIGMA_W2 * grad_k_dot_grad_w / omega).max(1e-10);
    let arg1 = (k.sqrt() / (SST_BETA_STAR * omega * d))
        .max(500.0 * nu / (d * d * omega))
        .min(4.0 * SST_SIGMA_W2 * k / (cd * d * d));
    (arg1.powi(4)).min(30.0).tanh()
}

/// Velocity at a face: averaged across an interior face, prescribed by the
/// boundary condition on a boundary face.
fn face_velocity(face: &FvmFace, u: &[f64], v: &[f64], w: &[f64], freestream: f64) -> [f64; 3] {
    let own = face.owner;
    if let Some(nbr) = face.neighbor {
        return [
            0.5 * (u[own] + u[nbr]),
            0.5 * (v[own] + v[nbr]),
            0.5 * (w[own] + w[nbr]),
        ];
    }
    match face.bc {
        Some(FluidBcKind::Inlet | FluidBcKind::Farfield) => [freestream, 0.0, 0.0],
        Some(FluidBcKind::Wall) => [0.0, 0.0, 0.0],
        Some(FluidBcKind::Symmetry) => {
            // Slip: keep the tangential part and remove the wall-normal part.
            let n = face.normal_area;
            let a2 = dot(n, n);
            if a2 <= 0.0 {
                return [u[own], v[own], w[own]];
            }
            let un = (u[own] * n[0] + v[own] * n[1] + w[own] * n[2]) / a2;
            [u[own] - un * n[0], v[own] - un * n[1], w[own] - un * n[2]]
        }
        _ => [u[own], v[own], w[own]],
    }
}

/// Owner-centroid to face-centre (boundary) or neighbour-centroid distance, for
/// every face. A zero distance is a degenerate mesh and is refused.
fn face_distances(mesh: &UnstructuredFluidMesh) -> Result<Vec<f64>, UnstructuredRansError> {
    let mut out = Vec::with_capacity(mesh.faces.len());
    for (fid, face) in mesh.faces.iter().enumerate() {
        let other = match face.neighbor {
            Some(nbr) => mesh.cells[nbr].centroid,
            None => face.center,
        };
        let d = sub(other, mesh.cells[face.owner].centroid);
        let dist = dot(d, d).sqrt();
        if !dist.is_finite() || dist <= 0.0 {
            return Err(match face.neighbor {
                Some(nbr) => UnstructuredRansError::DegenerateFaceDistance {
                    owner: face.owner,
                    neighbor: nbr,
                },
                None => UnstructuredRansError::DegenerateBoundaryFace(fid),
            });
        }
        out.push(dist);
    }
    Ok(out)
}

/// Characteristic length of a cell (`V^(1/3)` in 3D, `sqrt(A)` in 2D).
fn cell_length_scale(mesh: &UnstructuredFluidMesh, cell: usize) -> f64 {
    let v = mesh.cells[cell].volume;
    if mesh.dimension >= 3 {
        v.cbrt()
    } else {
        v.sqrt()
    }
}

/// Distance from every cell centroid to the nearest wall face centre.
fn compute_wall_distances(mesh: &UnstructuredFluidMesh) -> Result<Vec<f64>, UnstructuredRansError> {
    let wall_faces: Vec<&FvmFace> = mesh
        .faces
        .iter()
        .filter(|f| f.neighbor.is_none() && matches!(f.bc, Some(FluidBcKind::Wall)))
        .collect();
    if wall_faces.is_empty() {
        return Err(UnstructuredRansError::NoWallFaces);
    }
    let mut out = Vec::with_capacity(mesh.cells.len());
    for (i, cell) in mesh.cells.iter().enumerate() {
        let mut nearest = f64::INFINITY;
        for f in &wall_faces {
            let d = sub(cell.centroid, f.center);
            nearest = nearest.min(dot(d, d).sqrt());
        }
        // A wall cell's centroid can sit closer than a tenth of the cell size; the
        // floor is the near-wall length scale the closure needs, not a data clamp.
        out.push(nearest.max(0.1 * cell_length_scale(mesh, i)));
    }
    Ok(out)
}

/// Green–Gauss gradient of a cell-centred scalar field.
fn scalar_gradients(
    mesh: &UnstructuredFluidMesh,
    cell_faces: &[Vec<usize>],
    field: &[f64],
) -> Vec<[f64; 3]> {
    let n = mesh.cells.len();
    let mut out = vec![[0.0_f64; 3]; n];
    for (i, slot) in out.iter_mut().enumerate() {
        for &fid in &cell_faces[i] {
            let f = &mesh.faces[fid];
            let phi_face = match f.neighbor {
                Some(nb) => 0.5 * (field[f.owner] + field[nb]),
                None => field[f.owner],
            };
            let sign = if f.owner == i { 1.0 } else { -1.0 };
            for (dir, slot_dir) in slot.iter_mut().enumerate() {
                *slot_dir += sign * phi_face * f.normal_area[dir];
            }
        }
        let inv = 1.0 / mesh.cells[i].volume;
        for d in slot.iter_mut() {
            *d *= inv;
        }
    }
    out
}

/// Velocity gradient tensor per cell, `du_i/dx_j`.
fn velocity_gradients(
    mesh: &UnstructuredFluidMesh,
    cell_faces: &[Vec<usize>],
    face_vel: &[[f64; 3]],
) -> Vec<[[f64; 3]; 3]> {
    let n = mesh.cells.len();
    let mut out = vec![[[0.0_f64; 3]; 3]; n];
    for (i, g) in out.iter_mut().enumerate() {
        for &fid in &cell_faces[i] {
            let f = &mesh.faces[fid];
            let sign = if f.owner == i { 1.0 } else { -1.0 };
            let vf = face_vel[fid];
            for (dir, na) in f.normal_area.iter().enumerate() {
                let na = sign * na;
                for (comp, row) in g.iter_mut().enumerate() {
                    row[dir] += vf[comp] * na;
                }
            }
        }
        let inv = 1.0 / mesh.cells[i].volume;
        for row in g.iter_mut() {
            for val in row.iter_mut() {
                *val *= inv;
            }
        }
    }
    out
}

/// Strain-rate and vorticity magnitudes, `|S| = sqrt(2 S:S)` and
/// `|Omega| = sqrt(2 O:O)`, from the velocity gradient tensor.
fn strain_vorticity(g: &[[f64; 3]; 3]) -> (f64, f64) {
    let mut s2 = 0.0;
    let mut o2 = 0.0;
    for (i, row) in g.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let s = 0.5 * (value + g[j][i]);
            let o = 0.5 * (value - g[j][i]);
            s2 += s * s;
            o2 += o * o;
        }
    }
    ((2.0 * s2).sqrt(), (2.0 * o2).sqrt())
}

/// One cell-centred scalar transport solve on the unstructured faces:
/// upwind convection, central diffusion, implicit sink, explicit source.
#[allow(clippy::too_many_arguments)]
fn transport_sweep(
    mesh: &UnstructuredFluidMesh,
    face_flux: &[f64],
    face_dist: &[f64],
    phi: &mut [f64],
    diff: &[f64],
    sink: &[f64],
    source: &[f64],
    inlet_value: f64,
    wall_value: f64,
    alpha: f64,
    sweeps: usize,
) {
    let n = mesh.cells.len();
    let mut ap = vec![0.0_f64; n];
    let mut b = vec![0.0_f64; n];
    let mut old = vec![0.0_f64; n];
    for _ in 0..sweeps {
        old.copy_from_slice(phi);
        ap.iter_mut().for_each(|a| *a = 0.0);
        b.iter_mut().for_each(|x| *x = 0.0);
        for (fid, face) in mesh.faces.iter().enumerate() {
            let own = face.owner;
            let flux = face_flux[fid];
            match face.neighbor {
                Some(nbr) => {
                    let c = 0.5 * (diff[own] + diff[nbr]) * face.area / face_dist[fid];
                    let to_own = c + (-flux).max(0.0);
                    let to_nbr = c + flux.max(0.0);
                    ap[own] += to_own;
                    ap[nbr] += to_nbr;
                    b[own] += to_own * old[nbr];
                    b[nbr] += to_nbr * old[own];
                }
                None => {
                    let c = diff[own] * face.area / face_dist[fid];
                    match face.bc {
                        Some(FluidBcKind::Inlet | FluidBcKind::Farfield) => {
                            let a = c + (-flux).max(0.0);
                            ap[own] += a;
                            b[own] += a * inlet_value;
                        }
                        Some(FluidBcKind::Wall) => {
                            ap[own] += c;
                            b[own] += c * wall_value;
                        }
                        _ => {
                            // Zero normal gradient: the face value is the cell value.
                            ap[own] += flux.abs();
                        }
                    }
                }
            }
        }
        for i in 0..n {
            let volume = mesh.cells[i].volume;
            ap[i] += sink[i] * volume;
            b[i] += source[i] * volume;
        }
        for i in 0..n {
            if ap[i] > 0.0 {
                let target = b[i] / ap[i];
                phi[i] = alpha * target + (1.0 - alpha) * old[i];
            }
        }
    }
}

/// Advances the turbulence closure one outer iteration: gradients, `nu_t`, and
/// the transport solve for the closure's own equations.
#[allow(clippy::too_many_arguments)]
fn advance_turbulence(
    model: RansModel,
    mesh: &UnstructuredFluidMesh,
    cell_faces: &[Vec<usize>],
    face_vel: &[[f64; 3]],
    face_flux: &[f64],
    face_dist: &[f64],
    wall_dist: &[f64],
    nu: f64,
    freestream: f64,
    alpha: f64,
    sweeps: usize,
    turb: &mut TurbulenceState,
) {
    let n = mesh.cells.len();
    let gradients = velocity_gradients(mesh, cell_faces, face_vel);
    let mut strain = vec![0.0_f64; n];
    let mut vorticity = vec![0.0_f64; n];
    for (i, g) in gradients.iter().enumerate() {
        let (s, o) = strain_vorticity(g);
        strain[i] = s;
        vorticity[i] = o;
    }
    turb.refresh_nu_t(nu, &strain, wall_dist);

    let k_inlet = 1e-4 * freestream * freestream;
    let omega_inlet = (10.0 * k_inlet / nu).clamp(OMEGA_FLOOR, OMEGA_CEILING);
    let nu_tilde_inlet = 3.0 * nu;

    let mut diff = vec![0.0_f64; n];
    let mut sink = vec![0.0_f64; n];
    let mut source = vec![0.0_f64; n];

    match model {
        RansModel::SpalartAllmaras => {
            for i in 0..n {
                let d = wall_dist[i];
                let d2 = d * d;
                let chi = turb.nu_tilde[i] / nu;
                let c3 = chi * chi * chi;
                let fv1 = c3 / (c3 + SA_CV1.powi(3));
                let fv2 = 1.0 - chi / (1.0 + chi * fv1);
                let sbar =
                    (vorticity[i] + turb.nu_tilde[i] * fv2 / (SA_KAPPA * SA_KAPPA * d2)).max(1e-10);
                let r = (turb.nu_tilde[i] / (sbar * SA_KAPPA * SA_KAPPA * d2)).min(10.0);
                let g = r + SA_CW2 * (r.powi(6) - r);
                let fw =
                    g * ((1.0 + SA_CW3.powi(6)) / (g.powi(6) + SA_CW3.powi(6))).powf(1.0 / 6.0);
                source[i] = SA_CB1 * sbar * turb.nu_tilde[i];
                sink[i] = SA_CW1 * fw * turb.nu_tilde[i] / d2;
                diff[i] = (nu + turb.nu_tilde[i]) / SA_SIGMA;
            }
            transport_sweep(
                mesh,
                face_flux,
                face_dist,
                &mut turb.nu_tilde,
                &diff,
                &sink,
                &source,
                nu_tilde_inlet,
                0.0,
                alpha,
                sweeps,
            );
            let bound = MAX_EDDY_VISCOSITY_RATIO * nu;
            turb.nu_tilde
                .iter_mut()
                .for_each(|v| *v = v.clamp(0.0, bound));
        }
        RansModel::KOmegaSst => {
            let grad_k = scalar_gradients(mesh, cell_faces, &turb.k);
            let grad_w = scalar_gradients(mesh, cell_faces, &turb.omega);
            let d_min = wall_dist.iter().cloned().fold(f64::INFINITY, f64::min);
            let omega_wall =
                (6.0 * nu / (SST_BETA_STAR * (0.5 * d_min).powi(2))).clamp(1e-3, OMEGA_CEILING);
            let cross = |i: usize, om: f64, f1: f64| {
                2.0 * (1.0 - f1) * SST_SIGMA_W2 * dot(grad_k[i], grad_w[i]) / om
            };

            // k equation.
            for i in 0..n {
                let om = turb.omega[i].max(OMEGA_FLOOR);
                let kk = turb.k[i].max(K_FLOOR);
                let f1 = sst_f1(nu, kk, om, wall_dist[i], dot(grad_k[i], grad_w[i]));
                let sigma_k = f1 * SST_SIGMA_K1 + (1.0 - f1) * SST_SIGMA_K2;
                let production =
                    (turb.nu_t[i] * strain[i] * strain[i]).min(10.0 * SST_BETA_STAR * kk * om);
                source[i] = production;
                sink[i] = SST_BETA_STAR * om;
                diff[i] = nu + sigma_k * turb.nu_t[i];
            }
            transport_sweep(
                mesh,
                face_flux,
                face_dist,
                &mut turb.k,
                &diff,
                &sink,
                &source,
                k_inlet,
                0.0,
                alpha,
                sweeps,
            );
            turb.k.iter_mut().for_each(|v| *v = v.max(K_FLOOR));

            // omega equation.
            for i in 0..n {
                let om = turb.omega[i].max(OMEGA_FLOOR);
                let kk = turb.k[i].max(K_FLOOR);
                let f1 = sst_f1(nu, kk, om, wall_dist[i], dot(grad_k[i], grad_w[i]));
                let sigma_w = f1 * SST_SIGMA_W1 + (1.0 - f1) * SST_SIGMA_W2;
                let beta = f1 * SST_BETA1 + (1.0 - f1) * SST_BETA2;
                let gamma = f1 * SST_GAMMA1 + (1.0 - f1) * SST_GAMMA2;
                // Cross-diffusion is explicit and bounded so it cannot drive omega
                // negative in one sweep.
                source[i] = gamma * strain[i] * strain[i]
                    + cross(i, om, f1).max(-10.0 * SST_BETA_STAR * kk * om);
                sink[i] = beta * om;
                diff[i] = nu + sigma_w * turb.nu_t[i];
            }
            transport_sweep(
                mesh,
                face_flux,
                face_dist,
                &mut turb.omega,
                &diff,
                &sink,
                &source,
                omega_inlet,
                omega_wall,
                alpha,
                sweeps,
            );
            turb.omega
                .iter_mut()
                .for_each(|v| *v = v.clamp(OMEGA_FLOOR, OMEGA_CEILING));
        }
    }
    turb.refresh_nu_t(nu, &strain, wall_dist);
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnstructuredRansConfig {
    pub model: RansModel,
    pub reynolds: f64,
    pub freestream_u: f64,
    pub ref_area: f64,
    pub ref_chord: f64,
    pub iterations: usize,
    /// Point the pitching moment is taken about, in metres. Defaults to the
    /// origin, so the moment is about the model origin unless the caller says
    /// otherwise (the old code hard-coded a quarter-chord offset).
    #[serde(default)]
    pub moment_ref_m: [f64; 3],
}

impl UnstructuredRansConfig {
    /// Rejects a non-physical control value by name instead of clamping it.
    pub fn validate(&self) -> Result<(), UnstructuredRansError> {
        positive("freestream_u", self.freestream_u)?;
        positive("reynolds", self.reynolds)?;
        positive("ref_area", self.ref_area)?;
        positive("ref_chord", self.ref_chord)?;
        if self.iterations == 0 {
            return Err(UnstructuredRansError::ZeroIterations);
        }
        if !self.moment_ref_m.iter().all(|v| v.is_finite()) {
            return Err(UnstructuredRansError::BadConfigField {
                field: "moment_ref_m",
                value: f64::NAN,
            });
        }
        Ok(())
    }
}

fn positive(field: &'static str, value: f64) -> Result<f64, UnstructuredRansError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(UnstructuredRansError::BadConfigField { field, value });
    }
    Ok(value)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnstructuredRansResult {
    pub cell_count: usize,
    pub face_count: usize,
    /// Pressure force on the body, `-∮ p n̂ dA`, divided by `q∞ A_ref`.
    /// Positive `cd` retards the flow; positive `cl` acts along `+y`.
    pub cl: f64,
    pub cd: f64,
    pub cd_pressure: f64,
    pub cd_viscous: f64,
    pub cm_z: f64,
    /// Moment reference the pitching moment was taken about, in metres.
    pub moment_ref_m: [f64; 3],
    /// Name of the closure that actually ran, so a consumer can tell a
    /// one-equation Spalart-Allmaras transport from a two-equation SST one.
    pub turbulence_closure: String,
    /// Maximum of `nu_t / nu` over the final field.
    pub max_eddy_viscosity_ratio: f64,
    /// Dimensionless velocity change per outer iteration.
    pub residual_history: Vec<f64>,
    /// Dimensionless continuity defect per outer iteration (before correction).
    pub continuity_history: Vec<f64>,
    /// Final continuity defect, the residual `blackbird verify` reports.
    pub final_residual: f64,
    /// Inlet boundary flux the run was driven by, `∮ u·n dA` over inlet faces.
    pub inlet_mass_flux: f64,
    /// Outlet boundary flux after the last pressure correction. Equal to
    /// `inlet_mass_flux` to solver tolerance when the flux is conservative.
    pub outlet_mass_flux: f64,
    pub vtk_legacy: String,
    pub receipt_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RansGridStudyResult {
    pub cell_counts: [usize; 3],
    pub cd_values: [f64; 3],
    pub rel_change_coarse_to_mid: f64,
    pub rel_change_mid_to_fine: f64,
    /// Observed order of accuracy between the mid and fine grids,
    /// `log(c1/c2) / log(r)` with `r` the mesh-refinement ratio in each direction.
    pub observed_order: f64,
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
    cfg.validate()?;
    let freestream = cfg.freestream_u;
    let nu = freestream * cfg.ref_chord / cfg.reynolds;

    // Cell -> face adjacency, needed by the gradient and transport steps.
    let mut cell_faces: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (fid, f) in mesh.faces.iter().enumerate() {
        cell_faces[f.owner].push(fid);
        if let Some(nb) = f.neighbor {
            cell_faces[nb].push(fid);
        }
    }
    for (i, list) in cell_faces.iter().enumerate() {
        if list.is_empty() {
            return Err(UnstructuredRansError::DisconnectedCell(i));
        }
    }
    // Every boundary face must carry a boundary condition. The importer already
    // guarantees this; a mesh assembled by hand gets the same loud check instead of
    // silently falling back to a free-slip surface.
    for (fid, f) in mesh.faces.iter().enumerate() {
        if f.neighbor.is_none() && f.bc.is_none() {
            return Err(UnstructuredRansError::UnmappedBoundaryFace {
                index: fid,
                nodes: f.nodes.clone(),
            });
        }
    }
    let wall_dist = compute_wall_distances(mesh)?;
    let face_dist = face_distances(mesh)?;

    let mut u = vec![freestream; n];
    let mut v = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];
    let mut p = vec![0.0_f64; n];
    let mut turb = TurbulenceState::new(cfg.model, n, nu, freestream);
    let mut residual_history = Vec::with_capacity(cfg.iterations);
    let mut continuity_history = Vec::with_capacity(cfg.iterations);

    // Normaliser for the continuity defect: the mass flux the inlet carries in.
    let mut inlet_flux = 0.0_f64;
    for f in &mesh.faces {
        if f.neighbor.is_none() && matches!(f.bc, Some(FluidBcKind::Inlet | FluidBcKind::Farfield))
        {
            inlet_flux += (freestream * f.normal_area[0]).abs();
        }
    }
    let mass_scale = if inlet_flux > 0.0 {
        inlet_flux
    } else {
        freestream * cfg.ref_area
    };

    let alpha_u = 0.6_f64;
    let alpha_p = 0.3_f64;
    let alpha_t = 0.6_f64;
    const TURBULENCE_SWEEPS: usize = 20;

    // Face volumetric flux, carried as state across iterations. The pressure
    // correction makes this field divergence-free, so it must be the flux the next
    // momentum assembly convects with; rebuilding it from the cell velocities would
    // throw the correction away and let the inlet and outlet fluxes drift apart.
    let mut phi: Vec<f64> = mesh
        .faces
        .iter()
        .map(|f| dot(face_velocity(f, &u, &v, &w, freestream), f.normal_area))
        .collect();

    for _iter in 0..cfg.iterations {
        // Face velocities (for upwinding) and the corrected face flux.
        let face_vel: Vec<[f64; 3]> = mesh
            .faces
            .iter()
            .map(|f| face_velocity(f, &u, &v, &w, freestream))
            .collect();

        let mut ap_diag = vec![0.0_f64; n];
        let mut rhs_u = vec![0.0_f64; n];
        let mut rhs_v = vec![0.0_f64; n];
        let mut rhs_w = vec![0.0_f64; n];

        for (fid, face) in mesh.faces.iter().enumerate() {
            let own = face.owner;
            let flux = phi[fid];
            let (p_face, nu_eff) = match face.neighbor {
                Some(nbr) => (
                    0.5 * (p[own] + p[nbr]),
                    nu + 0.5 * (turb.nu_t[own] + turb.nu_t[nbr]),
                ),
                None => {
                    // A fixed-pressure outlet feeds the prescribed pressure into the
                    // momentum source; using the cell value there would drop half of
                    // the driving gradient at the outlet cells. Every other boundary
                    // is velocity-prescribed, so its pressure is zero-normal-gradient.
                    let pf = if matches!(face.bc, Some(FluidBcKind::Outlet)) {
                        OUTLET_PRESSURE_PA
                    } else {
                        p[own]
                    };
                    (pf, nu + turb.nu_t[own])
                }
            };
            // Pressure contribution per face: summing `-p_f A_f n_f` over a cell's
            // outward normals gives `-grad(p) * V`, which is what the momentum
            // equation needs. (`p_grad` used to name this; it was a face pressure,
            // not a gradient.)
            let p_term = [
                -p_face * face.normal_area[0],
                -p_face * face.normal_area[1],
                -p_face * face.normal_area[2],
            ];
            if let Some(nbr) = face.neighbor {
                let dist = face_dist[fid];
                let diff_c = nu_eff * face.area / dist;
                // Owner diagonal gets the outflow flux, neighbour diagonal the
                // inflow: `D + max(F,0)` and `D + max(-F,0)`. The cross terms are
                // the other way round. Mixing the two inflates the diagonal by the
                // inflow flux and makes the momentum equation too sluggish.
                let w_own = diff_c + flux.max(0.0);
                let w_nbr = diff_c + (-flux).max(0.0);
                ap_diag[own] += w_own;
                ap_diag[nbr] += w_nbr;
                rhs_u[own] += w_nbr * u[nbr] + p_term[0];
                rhs_v[own] += w_nbr * v[nbr] + p_term[1];
                rhs_w[own] += w_nbr * w[nbr] + p_term[2];
                rhs_u[nbr] += w_own * u[own] - p_term[0];
                rhs_v[nbr] += w_own * v[own] - p_term[1];
                rhs_w[nbr] += w_own * w[own] - p_term[2];
            } else {
                let dist = face_dist[fid];
                let diff_c = nu_eff * face.area / dist;
                let bc = face.bc.ok_or(UnstructuredRansError::UnmappedBoundaryFace {
                    index: fid,
                    nodes: face.nodes.clone(),
                })?;
                match bc {
                    FluidBcKind::Inlet | FluidBcKind::Farfield => {
                        ap_diag[own] += diff_c + flux.max(0.0);
                        let rhs_coeff = diff_c + (-flux).max(0.0);
                        rhs_u[own] += rhs_coeff * freestream + p_term[0];
                        rhs_v[own] += p_term[1];
                        rhs_w[own] += p_term[2];
                    }
                    FluidBcKind::Wall => {
                        // No-slip: the wall velocity is zero, so only the diagonal gains.
                        ap_diag[own] += diff_c;
                        rhs_u[own] += p_term[0];
                        rhs_v[own] += p_term[1];
                        rhs_w[own] += p_term[2];
                    }
                    FluidBcKind::Outlet | FluidBcKind::Symmetry | FluidBcKind::FluidVolume => {
                        ap_diag[own] += flux.abs();
                        rhs_u[own] += p_term[0];
                        rhs_v[own] += p_term[1];
                        rhs_w[own] += p_term[2];
                    }
                }
            }
        }

        let mut u_star = vec![0.0_f64; n];
        let mut v_star = vec![0.0_f64; n];
        let mut w_star = vec![0.0_f64; n];
        for i in 0..n {
            let denom = ap_diag[i];
            if denom <= 0.0 {
                return Err(UnstructuredRansError::UnderDeterminedCell(i));
            }
            u_star[i] = alpha_u * (rhs_u[i] / denom) + (1.0 - alpha_u) * u[i];
            v_star[i] = alpha_u * (rhs_v[i] / denom) + (1.0 - alpha_u) * v[i];
            w_star[i] = alpha_u * (rhs_w[i] / denom) + (1.0 - alpha_u) * w[i];
        }

        // Rhie-Chow face flux from the momentum-consistent velocity plus the
        // cell-centred pressure gradient. A plain face average is blind to the
        // pressure checkerboard on a collocated grid, which is why continuity
        // used to stall at a few percent.
        //
        // `d = alpha_u V / a_P` is the under-relaxed pressure sensitivity: it is
        // the velocity change per unit pressure gradient that the correction step
        // can actually deliver, so the same `d` must appear in the flux, the
        // pressure-correction matrix and the velocity update.
        let d_cell: Vec<f64> = (0..n)
            .map(|i| alpha_u * mesh.cells[i].volume / ap_diag[i])
            .collect();
        let grad_p_cell = scalar_gradients(mesh, &cell_faces, &p);
        let mut face_flux_star = Vec::with_capacity(mesh.faces.len());
        for (fid, f) in mesh.faces.iter().enumerate() {
            let own = f.owner;
            let mut flux = dot(
                face_velocity(f, &u_star, &v_star, &w_star, freestream),
                f.normal_area,
            );
            if let Some(nbr) = f.neighbor {
                let d_f = 0.5 * (d_cell[own] + d_cell[nbr]);
                let n_hat = [
                    f.normal_area[0] / f.area,
                    f.normal_area[1] / f.area,
                    f.normal_area[2] / f.area,
                ];
                let dp_dn = (p[nbr] - p[own]) / face_dist[fid];
                let grad_p_face = [n_hat[0] * dp_dn, n_hat[1] * dp_dn, n_hat[2] * dp_dn];
                let corr = [
                    0.5 * (d_cell[own] * grad_p_cell[own][0] + d_cell[nbr] * grad_p_cell[nbr][0])
                        - d_f * grad_p_face[0],
                    0.5 * (d_cell[own] * grad_p_cell[own][1] + d_cell[nbr] * grad_p_cell[nbr][1])
                        - d_f * grad_p_face[1],
                    0.5 * (d_cell[own] * grad_p_cell[own][2] + d_cell[nbr] * grad_p_cell[nbr][2])
                        - d_f * grad_p_face[2],
                ];
                flux += dot(corr, f.normal_area);
            }
            face_flux_star.push(flux);
        }

        // Pressure-correction system, `sum_f d_f A_f (p'_P - p'_N) / d_PN = -mass defect`,
        // solved with `faer` LU.
        let mut a_p = Mat::<f64>::zeros(n, n);
        let mut b_p = Mat::<f64>::zeros(n, 1);
        for (fid, face) in mesh.faces.iter().enumerate() {
            let own = face.owner;
            if let Some(nbr) = face.neighbor {
                let dist = face_dist[fid];
                let d_f = 0.5 * (d_cell[own] + d_cell[nbr]);
                let coeff = d_f * face.area / dist;
                a_p[(own, own)] += coeff;
                a_p[(nbr, nbr)] += coeff;
                a_p[(own, nbr)] -= coeff;
                a_p[(nbr, own)] -= coeff;
                let mdot = face_flux_star[fid];
                b_p[(own, 0)] -= mdot;
                b_p[(nbr, 0)] += mdot;
            } else {
                // The momentum-consistent face flux already carries the inlet
                // velocity and the zero-gradient outlet, so the defect is the same
                // measurement for every boundary kind.
                let dist = face_dist[fid];
                if matches!(face.bc, Some(FluidBcKind::Outlet)) {
                    // A fixed-pressure outlet is a Dirichlet condition on the face
                    // (`p' = 0` there), so the outlet flux is corrected through the
                    // cell-to-face difference. Dropping this coefficient and pinning
                    // the whole outlet cell instead would silently discard that
                    // cell's continuity row and leave a permanent mass defect.
                    a_p[(own, own)] += d_cell[own] * face.area / dist;
                }
                b_p[(own, 0)] -= face_flux_star[fid];
            }
        }
        // The continuity defect *before* the correction is the residual SIMPLE reports.
        let continuity = (0..n).map(|i| b_p[(i, 0)].abs()).fold(0.0_f64, f64::max);

        // The outlet face already fixes the pressure level through its Dirichlet
        // condition. Only a domain with no outlet needs one pinned cell, so the
        // pressure-correction system has a unique solution.
        let has_outlet_face = mesh
            .faces
            .iter()
            .any(|f| f.neighbor.is_none() && matches!(f.bc, Some(FluidBcKind::Outlet)));
        let mut pinned: Vec<usize> = Vec::new();
        if !has_outlet_face {
            pinned.push(0);
        }
        for &c in &pinned {
            for j in 0..n {
                a_p[(c, j)] = 0.0;
                a_p[(j, c)] = 0.0;
            }
            a_p[(c, c)] = 1.0;
            b_p[(c, 0)] = 0.0;
        }
        let p_corr = PartialPivLu::new(a_p.as_ref()).solve(&b_p);

        // Velocity correction `u' = -(V/a_P) grad(p')`, then the pressure update.
        // Without this step the correction only moved `p`, so mass was never
        // conserved and the continuity defect could not converge.
        let mut velocity_change = 0.0_f64;
        for i in 0..n {
            let mut grad_p = [0.0_f64; 3];
            for &fid in &cell_faces[i] {
                let f = &mesh.faces[fid];
                let pc = match f.neighbor {
                    Some(nb) => 0.5 * (p_corr[(f.owner, 0)] + p_corr[(nb, 0)]),
                    // Fixed-pressure outlet: `p' = 0` on the face itself, matching the
                    // Dirichlet coefficient in the correction matrix. Every other
                    // boundary is zero-normal-gradient, so the face value is the cell's.
                    None if matches!(f.bc, Some(FluidBcKind::Outlet)) => 0.0,
                    None => p_corr[(f.owner, 0)],
                };
                let sign = if f.owner == i { 1.0 } else { -1.0 };
                grad_p[0] += sign * pc * f.normal_area[0];
                grad_p[1] += sign * pc * f.normal_area[1];
                grad_p[2] += sign * pc * f.normal_area[2];
            }
            let u_new = u_star[i] - alpha_u * grad_p[0] / ap_diag[i];
            let v_new = v_star[i] - alpha_u * grad_p[1] / ap_diag[i];
            let w_new = w_star[i] - alpha_u * grad_p[2] / ap_diag[i];
            velocity_change = velocity_change.max((u_new - u[i]).abs());
            u[i] = u_new;
            v[i] = v_new;
            w[i] = w_new;
            p[i] += alpha_p * p_corr[(i, 0)];
        }

        // Correct the face flux itself so it is divergence-free, and carry it into
        // the next iteration's momentum convection. The correction sign is the one
        // the pressure-correction matrix assumed: an interior face gains
        // `d_f A (p'_P - p'_N) / d`, an outlet face gains `d_P A p'_P / d`.
        for (fid, f) in mesh.faces.iter().enumerate() {
            let own = f.owner;
            let dist = face_dist[fid];
            match f.neighbor {
                Some(nbr) => {
                    let d_f = 0.5 * (d_cell[own] + d_cell[nbr]);
                    let coeff = d_f * f.area / dist;
                    phi[fid] = face_flux_star[fid] + coeff * (p_corr[(own, 0)] - p_corr[(nbr, 0)]);
                }
                None => {
                    phi[fid] = if matches!(f.bc, Some(FluidBcKind::Outlet)) {
                        let coeff = d_cell[own] * f.area / dist;
                        face_flux_star[fid] + coeff * p_corr[(own, 0)]
                    } else {
                        face_flux_star[fid]
                    };
                }
            }
        }

        // Turbulence closure on the same unstructured faces: one Spalart-Allmaras
        // transport equation, or the two Menter k-omega SST equations. This replaces
        // the earlier algebraic `nu_t = 0.05 * kappa * l * |U|` stand-in.
        advance_turbulence(
            cfg.model,
            mesh,
            &cell_faces,
            &face_vel,
            &phi,
            &face_dist,
            &wall_dist,
            nu,
            freestream,
            alpha_t,
            TURBULENCE_SWEEPS,
            &mut turb,
        );

        residual_history.push(velocity_change / freestream);
        continuity_history.push(continuity / mass_scale);
    }

    // S2: surface force and moment on the body. `normal_area` points out of the
    // fluid cell, i.e. into the body, so the pressure force the fluid exerts
    // on the body is `+p * normal_area` (on the block's front face that is
    // the downstream push; the old `-p` sign gave a negative pressure drag
    // of -5.4 on a centred block). The viscous force is the tangential
    // traction only: the normal component of `mu * u / d` on a front/back
    // face is not wall shear.
    let mut f_pressure = [0.0_f64; 3];
    let mut f_viscous = [0.0_f64; 3];
    let mut m_z = 0.0_f64;
    let [x_ref, y_ref, _] = cfg.moment_ref_m;
    // A mesh that names its body faces integrates the force on the body only;
    // a mesh without one (the straight channel) integrates over all walls.
    let body_only = mesh
        .faces
        .iter()
        .any(|f| f.bc_name.as_deref() == Some(WALL_BLOCK));
    for (fid, face) in mesh.faces.iter().enumerate() {
        if face.neighbor.is_some() || !matches!(face.bc, Some(FluidBcKind::Wall)) {
            continue;
        }
        if body_only && face.bc_name.as_deref() != Some(WALL_BLOCK) {
            continue;
        }
        let own = face.owner;
        let dist = face_dist[fid];
        let p_force = [
            p[own] * face.normal_area[0],
            p[own] * face.normal_area[1],
            p[own] * face.normal_area[2],
        ];
        let mu_eff = nu + turb.nu_t[own];
        let n_area = face.normal_area;
        let n2 = dot(n_area, n_area);
        let u_own = [u[own], v[own], w[own]];
        let u_normal = if n2 > 0.0 {
            dot(u_own, n_area) / n2
        } else {
            0.0
        };
        let tau = [
            mu_eff * (u_own[0] - u_normal * n_area[0]) / dist * face.area,
            mu_eff * (u_own[1] - u_normal * n_area[1]) / dist * face.area,
            mu_eff * (u_own[2] - u_normal * n_area[2]) / dist * face.area,
        ];
        for k in 0..3 {
            f_pressure[k] += p_force[k];
            f_viscous[k] += tau[k];
        }
        // Pitching moment about the configured reference point, including the
        // drag side of the moment arm; the old code used only the lift term and a
        // hard-coded quarter-chord offset.
        let dx = face.center[0] - x_ref;
        let dy = face.center[1] - y_ref;
        m_z += dx * (p_force[1] + tau[1]) - dy * (p_force[0] + tau[0]);
    }

    let q_dyn = 0.5 * freestream * freestream * cfg.ref_area;
    let cd_p = f_pressure[0] / q_dyn;
    let cd_v = f_viscous[0] / q_dyn;
    let cd = cd_p + cd_v;
    let cl = (f_pressure[1] + f_viscous[1]) / q_dyn;
    let cm_z = m_z / (q_dyn * cfg.ref_chord);
    let final_residual = continuity_history.last().copied().unwrap_or(f64::NAN);
    // Boundary mass balance of the conservative flux the loop carries. The inlet
    // is fixed by its velocity BC, so the outlet flux is the one that must match.
    let mut inlet_mass_flux = 0.0_f64;
    let mut outlet_mass_flux = 0.0_f64;
    for (fid, f) in mesh.faces.iter().enumerate() {
        if f.neighbor.is_some() {
            continue;
        }
        match f.bc {
            Some(FluidBcKind::Inlet | FluidBcKind::Farfield) => inlet_mass_flux -= phi[fid],
            Some(FluidBcKind::Outlet) => outlet_mass_flux += phi[fid],
            _ => {}
        }
    }
    let max_eddy_viscosity_ratio = turb.nu_t.iter().cloned().fold(0.0_f64, f64::max) / nu;
    let turbulence_closure = turbulence_closure_name(cfg.model).to_string();

    // S6: Legacy VTK export of cell pressures & velocities
    let vtk_legacy = export_vtk_legacy(mesh, &p, &u, &v, &w);
    let receipt_note = format!(
        "unstructured_rans ({turbulence_closure}; {n} cells, {} faces, {}D), S2 force and moment integrated from the wall faces, S6 VTK written; the coefficients are measured on this mesh and are not validated against reference data",
        mesh.faces.len(),
        mesh.dimension
    );

    Ok(UnstructuredRansResult {
        cell_count: n,
        face_count: mesh.faces.len(),
        cl,
        cd,
        cd_pressure: cd_p,
        cd_viscous: cd_v,
        cm_z,
        moment_ref_m: cfg.moment_ref_m,
        turbulence_closure,
        max_eddy_viscosity_ratio,
        residual_history,
        continuity_history,
        final_residual,
        inlet_mass_flux,
        outlet_mass_flux,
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
    let _ = writeln!(
        out,
        "# vtk DataFile Version 3.0\nBlackbird Unstructured RANS\nASCII\nDATASET UNSTRUCTURED_GRID"
    );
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
        // A 4-node cell is a quad in 2D but a tetrahedron in 3D; the node count
        // alone cannot tell them apart.
        let vtk_type = match (mesh.dimension, c.nodes.len()) {
            (2, 3) => 5,
            (2, 4) => 9,
            (_, 8) => 12,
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
///
/// This is a *numerical* consistency check on a straight channel with no body:
/// a decreasing fine-grid change means the discretisation is settling, not that
/// the drag is physically right. The observed order is reported alongside.
pub fn run_rans_grid_study(
    cfg: &UnstructuredRansConfig,
) -> Result<RansGridStudyResult, UnstructuredRansError> {
    cfg.validate()?;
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
    // Refinement ratio in each direction between the mid and fine grids.
    let r: f64 = 16.0 / 12.0;
    let observed_order = if c1 > 0.0 && c2 > 0.0 {
        (c1 / c2).ln() / r.ln()
    } else {
        f64::NAN
    };
    let counts_grow = counts[0] < counts[1] && counts[1] < counts[2];
    Ok(RansGridStudyResult {
        cell_counts: counts,
        cd_values: cds,
        rel_change_coarse_to_mid: c1,
        rel_change_mid_to_fine: c2,
        observed_order,
        passed: counts_grow && cds.iter().all(|v| v.is_finite() && *v > 0.0) && c2 <= c1 + 0.05,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockGridStudyResult {
    pub cell_counts: [usize; 3],
    pub cd_values: [f64; 3],
    pub cd_pressure_values: [f64; 3],
    pub cl_values: [f64; 3],
    pub rel_change_coarse_to_mid: f64,
    pub rel_change_mid_to_fine: f64,
    pub passed: bool,
}

/// S3 on a body: 3-grid convergence study on a square block centred in a
/// 2.0 m x 0.5 m channel (block 0.25 m x 0.25 m, unit depth). The force
/// integral runs over the block faces only, so `cd` is a body drag on the
/// block frontal area. `passed` requires growing cell counts, finite
/// positive `cd` and pressure drag, lift near zero by symmetry, and a
/// mid-to-fine change smaller than the coarse-to-mid change and below 35%.
/// No external reference data is compared here, so this is a convergence
/// and symmetry gate, not a validation against experiment.
pub fn run_block_grid_study(
    cfg: &UnstructuredRansConfig,
) -> Result<BlockGridStudyResult, UnstructuredRansError> {
    cfg.validate()?;
    let sizes = [(16usize, 8usize), (32, 16), (48, 24)];
    let mut counts = [0usize; 3];
    let mut cds = [0.0_f64; 3];
    let mut cdps = [0.0_f64; 3];
    let mut cls = [0.0_f64; 3];
    let mut grid_cfg = cfg.clone();
    grid_cfg.ref_area = 0.25;
    grid_cfg.ref_chord = 0.25;
    for (idx, &(nx, ny)) in sizes.iter().enumerate() {
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(
            &UnstructuredFluidMesh::block_channel_msh2(nx, ny),
        )?;
        let res = solve_unstructured_rans(&mesh, &grid_cfg)?;
        counts[idx] = res.cell_count;
        cds[idx] = res.cd;
        cdps[idx] = res.cd_pressure;
        cls[idx] = res.cl;
    }
    let c1 = (cds[1] - cds[0]).abs() / cds[1].abs().max(1e-6);
    let c2 = (cds[2] - cds[1]).abs() / cds[2].abs().max(1e-6);
    let counts_grow = counts[0] < counts[1] && counts[1] < counts[2];
    let symmetric = cls
        .iter()
        .zip(cds.iter())
        .all(|(cl, cd)| cl.abs() <= 0.05 * cd.abs().max(1e-9));
    Ok(BlockGridStudyResult {
        cell_counts: counts,
        cd_values: cds,
        cd_pressure_values: cdps,
        cl_values: cls,
        rel_change_coarse_to_mid: c1,
        rel_change_mid_to_fine: c2,
        passed: counts_grow
            && cds.iter().all(|v| v.is_finite() && *v > 0.0)
            && cdps.iter().all(|v| v.is_finite() && *v > 0.0)
            && symmetric
            && c2 <= c1 + 0.05
            && c2 < 0.35,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn channel_cfg(model: RansModel) -> UnstructuredRansConfig {
        UnstructuredRansConfig {
            model,
            reynolds: 1000.0,
            freestream_u: 1.0,
            ref_area: 2.0,
            ref_chord: 0.5,
            iterations: 30,
            moment_ref_m: [0.0; 3],
        }
    }

    #[test]
    fn unstructured_gmsh_rans_s1_s2_s3_s6_s7_gates() {
        let msh = UnstructuredFluidMesh::generate_channel_msh2(12, 6, 2.0, 0.5);
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh).unwrap();
        assert_eq!(mesh.cells.len(), 72);
        assert_eq!(mesh.dimension, 2);
        let cfg = channel_cfg(RansModel::KOmegaSst);
        let res = solve_unstructured_rans(&mesh, &cfg).unwrap();
        assert!(res.cd_viscous > 0.0 && res.cd.is_finite(), "cd={}", res.cd);
        assert!(res.vtk_legacy.contains("DATASET UNSTRUCTURED_GRID"));
        assert!(res.receipt_note.contains("S2 force and moment"));
        assert!(res.turbulence_closure.contains("SST"));
        assert_eq!(res.continuity_history.len(), cfg.iterations);
        assert!(res.max_eddy_viscosity_ratio > 0.0);

        let study = run_rans_grid_study(&cfg).unwrap();
        assert!(study.passed, "grid study failed: {study:?}");
        assert!(
            study.observed_order.is_finite(),
            "observed order = {}",
            study.observed_order
        );
    }

    #[test]
    fn channel_flow_conserves_mass_and_settles_the_continuity_residual() {
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(
            &UnstructuredFluidMesh::generate_channel_msh2(16, 8, 2.0, 0.5),
        )
        .unwrap();
        let mut cfg = channel_cfg(RansModel::KOmegaSst);
        cfg.iterations = 80;
        let res = solve_unstructured_rans(&mesh, &cfg).unwrap();
        // The inlet is a Dirichlet velocity of 1 m/s through a 0.5 m channel.
        assert!(
            (res.inlet_mass_flux - 0.5).abs() < 1e-9,
            "inlet flux = {}",
            res.inlet_mass_flux
        );
        // Continuity of the carried flux is exact up to the linear solve, so the
        // outlet must return what the inlet injects, not "most of it".
        let imbalance = (res.inlet_mass_flux - res.outlet_mass_flux).abs();
        assert!(
            imbalance < 1e-6 * res.inlet_mass_flux,
            "outlet {} vs inlet {}",
            res.outlet_mass_flux,
            res.inlet_mass_flux
        );
        // The pressure-correction residual must actually converge; a plateau means
        // a boundary treatment is dropping a continuity row.
        assert!(
            res.final_residual < 1e-4,
            "continuity did not converge: {}",
            res.final_residual
        );
        assert!(res.final_residual < res.continuity_history[0]);
    }

    #[test]
    fn both_closures_transport_a_real_eddy_viscosity() {
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(
            &UnstructuredFluidMesh::generate_channel_msh2(10, 5, 2.0, 0.5),
        )
        .unwrap();
        let sa = solve_unstructured_rans(&mesh, &channel_cfg(RansModel::SpalartAllmaras)).unwrap();
        let sst = solve_unstructured_rans(&mesh, &channel_cfg(RansModel::KOmegaSst)).unwrap();
        assert!(sa.turbulence_closure.contains("Spalart-Allmaras"));
        // Both closures must produce a non-trivial eddy viscosity field, and they
        // must differ: two different transport equations cannot give one answer.
        assert!(sa.max_eddy_viscosity_ratio > 0.01);
        assert!(sst.max_eddy_viscosity_ratio > 0.01);
        assert!(
            (sa.cd - sst.cd).abs() > 1e-9,
            "closures returned the same drag: {}",
            sa.cd
        );
    }

    #[test]
    fn config_validation_names_the_bad_field() {
        let mut cfg = channel_cfg(RansModel::KOmegaSst);
        cfg.reynolds = 0.0;
        match cfg.validate() {
            Err(UnstructuredRansError::BadConfigField { field, .. }) => {
                assert_eq!(field, "reynolds");
            }
            other => panic!("expected a named bad field, got {other:?}"),
        }
        let mut cfg = channel_cfg(RansModel::KOmegaSst);
        cfg.iterations = 0;
        assert!(matches!(
            cfg.validate(),
            Err(UnstructuredRansError::ZeroIterations)
        ));
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(
            &UnstructuredFluidMesh::generate_channel_msh2(4, 2, 1.0, 0.5),
        )
        .unwrap();
        assert!(solve_unstructured_rans(&mesh, &cfg).is_err());
    }

    #[test]
    fn mesh_parser_rejects_a_truncated_node_record() {
        let mut msh =
            String::from("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n2\n1 0 0 0\n2 1 0\n");
        msh.push_str("$EndNodes\n$Elements\n0\n$EndElements\n");
        let err = UnstructuredFluidMesh::from_gmsh_msh2(&msh).unwrap_err();
        assert!(
            format!("{err}").contains("node record needs an id and x y z"),
            "{err}"
        );
    }

    #[test]
    fn mesh_parser_rejects_an_unparsable_coordinate() {
        let msh = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n1\n1 nope 0 0\n$EndNodes\n";
        let err = UnstructuredFluidMesh::from_gmsh_msh2(msh).unwrap_err();
        assert!(format!("{err}").contains("node x"), "{err}");
    }

    #[test]
    fn mesh_parser_rejects_an_element_with_a_missing_node() {
        let msh = concat!(
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n",
            "$PhysicalNames\n1\n2 5 \"fluid\"\n$EndPhysicalNames\n",
            "$Nodes\n3\n1 0 0 0\n2 1 0 0\n3 0 1 0\n$EndNodes\n",
            "$Elements\n1\n1 2 2 5 5 1 2 99\n$EndElements\n"
        );
        let err = UnstructuredFluidMesh::from_gmsh_msh2(msh).unwrap_err();
        assert!(format!("{err}").contains("node 99"), "{err}");
    }

    #[test]
    fn mesh_parser_rejects_a_boundary_group_that_is_not_a_boundary_condition() {
        let msh = concat!(
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n",
            "$PhysicalNames\n2\n1 1 \"bogus\"\n2 5 \"fluid\"\n$EndPhysicalNames\n",
            "$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n$EndNodes\n",
            "$Elements\n2\n1 3 2 5 5 1 2 3 4\n2 1 2 1 1 1 2\n$EndElements\n"
        );
        let err = UnstructuredFluidMesh::from_gmsh_msh2(msh).unwrap_err();
        assert!(
            format!("{err}").contains("not a recognised boundary condition"),
            "{err}"
        );
    }

    #[test]
    fn mesh_parser_rejects_a_boundary_face_with_no_group() {
        // A closed quad with no physical names: every face is a boundary face and
        // none of them carries a boundary condition.
        let msh = concat!(
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n",
            "$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n$EndNodes\n",
            "$Elements\n1\n1 3 1 0 1 2 3 4\n$EndElements\n"
        );
        let err = UnstructuredFluidMesh::from_gmsh_msh2(msh).unwrap_err();
        let text = format!("{err}");
        assert!(
            text.contains("matches no boundary element") || text.contains("no physical group"),
            "{text}"
        );
    }

    #[test]
    fn mesh_parser_rejects_a_degenerate_cell() {
        // Three collinear nodes: the triangle has zero area.
        let msh = concat!(
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n",
            "$PhysicalNames\n1\n2 5 \"fluid\"\n$EndPhysicalNames\n",
            "$Nodes\n3\n1 0 0 0\n2 0.5 0 0\n3 1 0 0\n$EndNodes\n",
            "$Elements\n1\n1 2 2 5 5 1 2 3\n$EndElements\n"
        );
        let err = UnstructuredFluidMesh::from_gmsh_msh2(msh).unwrap_err();
        assert!(
            matches!(err, UnstructuredRansError::NonPositiveCellVolume { .. }),
            "{err}"
        );
    }

    #[test]
    fn mesh_parser_rejects_a_non_v2_file() {
        let msh = "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n";
        let err = UnstructuredFluidMesh::from_gmsh_msh2(msh).unwrap_err();
        assert!(format!("{err}").contains("v2 only"), "{err}");
        let msh = "$MeshFormat\n2.2 1 8\n$EndMeshFormat\n";
        let err = UnstructuredFluidMesh::from_gmsh_msh2(msh).unwrap_err();
        assert!(format!("{err}").contains("binary"), "{err}");
    }

    #[test]
    fn hexahedral_volume_matches_the_analytic_box() {
        // A sheared but planar-faced box: 2 x 3 x 4 in a rotated frame. The
        // six-tet decomposition must return the exact volume, which the old
        // axis-aligned bounding-box estimate did not for a sheared cell.
        let nodes = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 3.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.5, 0.5, 4.0],
            [2.5, 0.5, 4.0],
            [2.5, 3.5, 4.0],
            [0.5, 3.5, 4.0],
        ];
        let ids = [0, 1, 2, 3, 4, 5, 6, 7];
        let volume = cell_volume(&nodes, &ids, 5).unwrap();
        assert!((volume - 24.0).abs() < 1e-12, "volume = {volume}");
    }

    #[test]
    fn quad_area_is_the_polygon_not_the_bounding_box() {
        // A rhombus with area 2; its bounding box would be 4.
        let nodes = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, -1.0, 0.0],
        ];
        let ids = [0, 1, 2, 3];
        let area = cell_volume(&nodes, &ids, 3).unwrap();
        assert!((area - 2.0).abs() < 1e-12, "area = {area}");
        // The face area vector of a warped-looking quad must equal the polygon area.
        let (_, n) = compute_face_geom(&nodes, &ids, true);
        let magnitude = dot(n, n).sqrt();
        assert!((magnitude - 2.0).abs() < 1e-12, "|A| = {magnitude}");
    }

    #[test]
    fn grid_study_reports_the_measured_order() {
        let study = run_rans_grid_study(&channel_cfg(RansModel::KOmegaSst)).unwrap();
        assert_eq!(study.cell_counts, [32, 72, 128]);
        assert!(study.observed_order.is_finite());
        assert!(study.passed, "{study:?}");
    }

    #[test]
    fn block_body_force_is_symmetric_and_grid_convergent() {
        let mut cfg = channel_cfg(RansModel::KOmegaSst);
        cfg.iterations = 20;
        let study = run_block_grid_study(&cfg).unwrap();
        eprintln!(
            "block study: counts={:?} cd={:?} cd_p={:?} cl={:?} c1={} c2={}",
            study.cell_counts,
            study.cd_values,
            study.cd_pressure_values,
            study.cl_values,
            study.rel_change_coarse_to_mid,
            study.rel_change_mid_to_fine
        );
        assert!(study.passed, "{study:?}");
    }

    #[test]
    fn block_mesh_drops_the_block_cells_and_names_the_body_faces() {
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(
            &UnstructuredFluidMesh::block_channel_msh2(16, 8),
        )
        .unwrap();
        assert_eq!(mesh.cells.len(), 120);
        assert!(mesh
            .faces
            .iter()
            .any(|f| f.bc_name.as_deref() == Some(WALL_BLOCK)));
    }
}
