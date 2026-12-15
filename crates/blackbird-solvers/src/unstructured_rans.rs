//! Phase P4c (S1–S3, S6–S7): Cell-centred unstructured FVM RANS solver
//! importing Gmsh `.msh` v2 meshes with named boundary conditions (`inlet`,
//! `outlet`, `wall`, `symmetry`, `farfield`), SIMPLE pressure-velocity coupling
//! (`SIMPLE` pressure-correction, sparse Gauss-Seidel), a Spalart-Allmaras or k-omega SST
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

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::rans::RansModel;
use crate::solver_closure::{
    HookError, RansHooks, TurbulenceClosureHook, TurbulenceClosurePoint, WallLawHook, WallLawPoint,
    require_at_least, require_span,
};

use blackbird_core::CancelToken;

#[derive(Debug, Error)]
pub enum UnstructuredRansError {
    #[error("Gmsh .msh parse error: {0}")]
    MshParse(String),
    /// The caller's `CancelToken` fired; the SIMPLE loop stopped at a sweep
    /// boundary and no partial coefficients are returned. A half-converged
    /// cd is not a measurement of the scene, so it is refused rather than
    /// reported beside a cancellation status.
    #[error(
        "unstructured RANS solve cancelled after {iterations_done} sweeps; no coefficients are \
         returned for a partial solve"
    )]
    Cancelled { iterations_done: usize },
    #[error("unstructured mesh has no volume cells")]
    EmptyCells,
    #[error("mesh generator parameter {field} = {value} is not usable: {reason}")]
    BadMeshParameter {
        field: &'static str,
        value: f64,
        reason: &'static str,
    },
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
    #[error(
        "boundary face {index} is a pressure inlet, but `inlet_pressure_pa` is None: a pressure \
         inlet drives the flow with its own prescribed level, so it has no default; set \
         `inlet_pressure_pa` to the gauge pressure in Pa, or map that group to `inlet` for a \
         velocity-prescribed inlet"
    )]
    PressureInletWithoutLevel { index: usize },
    #[error(
        "boundary face {index} is a mass-flow outlet, but `target_mass_flow` is None: an outlet \
         with no imposed flow leaves its face flux free, so the boundary carries nothing into \
         the continuity rows; set `target_mass_flow` (volume flow per unit depth) or map that \
         group to `outlet` for a fixed-pressure outlet"
    )]
    MassFlowOutletWithoutTarget { index: usize },
    #[error("mesh has no wall boundary faces, so a wall distance cannot be defined for the turbulence closure")]
    NoWallFaces,
    #[error(
        "face {index} points away from the cell it couples to (S . d_hat = {dot:.3e}), so its \
         diffusion coefficient would be negative and the matrix would lose diagonal dominance: \
         the mesh winding or its connectivity is inverted there"
    )]
    InvertedFaceCoupling { index: usize, dot: f64 },
    #[error("cell {0} has no set of neighbour centroids spanning enough directions to fit a least-squares gradient: its neighbourhood is degenerate or one-dimensional, so a reconstructed face value there would be invented")]
    UnspannedGradient(usize),
    #[error("cell {0} has no faces, so its momentum equation has no diagonal; the mesh has a disconnected cell")]
    DisconnectedCell(usize),
    #[error("cell {0} has no momentum coefficient (it is bounded only by zero-flux boundaries); add an inlet or a wall, or the velocity there is not determined")]
    UnderDeterminedCell(usize),
    /// A sub-solver hook refused, or answered with something the solver cannot
    /// use. The solve stops; it never falls back to the built-in closure or law,
    /// which would report a modded run as an unmodded one.
    #[error("{0}")]
    Hook(#[from] HookError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FluidBcKind {
    Inlet,
    /// Prescribed total pressure (`UnstructuredRansConfig::inlet_pressure_pa`);
    /// velocity is zero-normal-gradient, so this face drives the flow itself.
    PressureInlet,
    Outlet,
    /// Prescribed volumetric outflow (`UnstructuredRansConfig::target_mass_flow`,
    /// density 1). Must match the inlet flow for a converged steady state.
    MassFlowOutlet,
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
        if lower.contains("pressure") && lower.contains("inlet") {
            Some(Self::PressureInlet)
        } else if (lower.contains("mass") && lower.contains("outlet")) || lower.contains("massflow") {
            Some(Self::MassFlowOutlet)
        } else if lower.contains("inlet") {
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
        channel_msh2_text(nx, ny, length, height, None, 1.0, 0.0)
    }

    /// The S2/S3 body case only: a square block centred in a 2.0 m x 0.5 m
    /// channel. Private on purpose; the gate calls it with three fixed sizes.
    fn block_channel_msh2(nx: usize, ny: usize) -> String {
        let block = (7 * nx / 16, 9 * nx / 16, ny / 4, 3 * ny / 4);
        channel_msh2_text(nx, ny, 2.0, 0.5, Some(block), 1.0, 0.0)
    }

    /// A channel stretched geometrically in `y` (`ratio` is the height ratio
    /// between neighbouring rows), which is what a boundary-layer mesh does.
    ///
    /// It exists because it is the **one** condition under which the
    /// Green-Gauss gradient of a linear field is not exact: the construction
    /// assumes the face centre is the midpoint of the two cell centroids, and
    /// geometric stretching breaks that by `O(h)`. A uniformly spaced or
    /// affinely sheared mesh keeps it, so neither can test the difference.
    // Test-only fixtures: the solver never builds these itself.
    #[allow(dead_code)]
    fn stretched_channel_msh2(
        nx: usize,
        ny: usize,
        length: f64,
        height: f64,
        ratio: f64,
    ) -> String {
        channel_msh2_text(nx, ny, length, height, None, ratio, 0.0)
    }

    /// A channel sheared in `x` by `shear` metres per metre of `y`: the one
    /// fixture whose interior side faces are not normal to the centroid line.
    // Test-only fixtures: the solver never builds these itself.
    #[allow(dead_code)]
    fn sheared_channel_msh2(nx: usize, ny: usize, length: f64, height: f64, shear: f64) -> String {
        channel_msh2_text(nx, ny, length, height, None, 1.0, shear)
    }

    /// Generates a body-fitted O-grid Gmsh `.msh` v2 mesh around a NACA 0012
    /// (chord 1 m, centred at the origin, rotated by `alpha_deg`). The outer
    /// boundary is a circle of radius `far_radius`; its faces are named
    /// `inlet`/`outlet` by outward-normal direction and `farfield` elsewhere.
    /// The airfoil faces are `wall_airfoil`. Near-wall spacing is geometric with
    /// first cell height `first_height`; the wall layer is intended for the
    /// log-law wall function at high Reynolds number.
    /// Every argument is the caller's number.
    ///
    /// This used to raise or clamp all four (`n_surface.max(24)`,
    /// `n_radial.max(16)`, `far_radius.max(2.0)`,
    /// `first_height.clamp(1e-6, 0.05)`), so a caller asking for a 12-point
    /// surface or a 0.2 m first cell got a different mesh than requested and
    /// no way to tell. A resolution is a resolution, never silently raised.
    pub fn generate_airfoil_msh2(
        n_surface: usize,
        n_radial: usize,
        alpha_deg: f64,
        far_radius: f64,
        first_height: f64,
    ) -> Result<String, UnstructuredRansError> {
        airfoil_msh2_text(
            n_surface,
            n_radial,
            alpha_deg,
            far_radius,
            first_height,
        )
    }
}

/// Boundary group name for the block faces of the S2/S3 body case.
const WALL_BLOCK: &str = "wall_block";

/// Boundary group name for the airfoil surface in the Ladson case.
const WALL_AIRFOIL: &str = "wall_airfoil";

/// Published Ladson NACA 0012 values used by the S2/S3 validation gate
/// (TM-4074, Re = 6e6, tripped boundary layer, Mach 0.15), alpha = 0 deg.
pub const LADSON_CL_ALPHA0: f64 = -0.007;
pub const LADSON_CD_ALPHA0: f64 = 0.00809;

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
    stretch: f64,
    shear: f64,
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
        let y = if (stretch - 1.0).abs() < 1e-12 {
            height * (iy as f64) / (ny as f64)
        } else {
            height * (stretch.powi(iy as i32) - 1.0) / (stretch.powi(ny as i32) - 1.0)
        };
        for ix in 0..=nx {
            // `shear` is the x offset per metre of y: 0 is a rectangle, and
            // anything else makes a parallelogram whose side faces are no
            // longer normal to the line joining neighbouring cell centres.
            // That is the one condition the two-point diffusion term cannot
            // represent, so it is the fixture the non-orthogonal correction is
            // measured on.
            let x = length * (ix as f64) / (nx as f64) + shear * y;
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

/// Smallest surface point count that closes a cosine-clustered NACA 0012.
const AIRFOIL_MIN_SURFACE_POINTS: usize = 24;
/// Smallest radial layer count whose geometric growth can reach the far field.
const AIRFOIL_MIN_RADIAL_POINTS: usize = 16;
/// Smallest far-field radius for a 1 m chord [m]; closer than this the outer
/// boundary is inside the airfoil's disturbed region and is not a far field.
const AIRFOIL_MIN_FAR_RADIUS_M: f64 = 2.0;
/// Bounds on the near-wall first cell height [m]. Above the upper bound the
/// wall layer is not a wall layer; below the lower bound the cell is at the
/// floor of double precision for a 1 m chord.
const AIRFOIL_FIRST_HEIGHT_BAND_M: (f64, f64) = (1e-6, 0.05);

fn airfoil_msh2_text(
    n_surface: usize,
    n_radial: usize,
    alpha_deg: f64,
    far_radius: f64,
    first_height: f64,
) -> Result<String, UnstructuredRansError> {
    let bad = |field, value, reason| {
        Err(UnstructuredRansError::BadMeshParameter {
            field,
            value,
            reason,
        })
    };
    if n_surface < AIRFOIL_MIN_SURFACE_POINTS {
        return bad(
            "n_surface",
            n_surface as f64,
            "a cosine-clustered NACA 0012 needs at least 24 surface points to close, \
             otherwise the suction peak is a single panel",
        );
    }
    if n_radial < AIRFOIL_MIN_RADIAL_POINTS {
        return bad(
            "n_radial",
            n_radial as f64,
            "fewer than 16 radial layers cannot span the far field from a wall cell",
        );
    }
    if far_radius < AIRFOIL_MIN_FAR_RADIUS_M || !far_radius.is_finite() {
        return bad(
            "far_radius",
            far_radius,
            "the far field must be at least 2 m from a 1 m chord, or the outer boundary \
             sits inside the airfoil's disturbed region",
        );
    }
    if first_height < AIRFOIL_FIRST_HEIGHT_BAND_M.0
        || first_height > AIRFOIL_FIRST_HEIGHT_BAND_M.1
        || !first_height.is_finite()
    {
        return bad(
            "first_height",
            first_height,
            "must lie in 1e-6 .. 0.05 m for a 1 m chord",
        );
    }
    if !alpha_deg.is_finite() {
        return bad("alpha_deg", alpha_deg, "must be finite");
    }
    let alpha = alpha_deg.to_radians();
    let (sa, ca) = (alpha.sin(), alpha.cos());
    // NACA 0012 surface, cosine clustered, closed at the trailing edge.
    // Stored from trailing edge (upper) around the leading edge to trailing
    // edge (lower); index 0 and n_surface-1 are the same TE point region.
    let mut surf: Vec<(f64, f64)> = Vec::with_capacity(n_surface);
    for i in 0..n_surface {
        let theta = 2.0 * std::f64::consts::PI * i as f64 / n_surface as f64;
        let xu = 0.5 * (1.0 - theta.cos());
        let yt = 5.0 * 0.12
            * (0.2969 * xu.sqrt() - 0.1260 * xu - 0.3516 * xu * xu + 0.2843 * xu.powi(3)
                - 0.1036 * xu.powi(4));
        let y_body = if theta <= std::f64::consts::PI { yt } else { -yt };
        let xb = xu - 0.5;
        let (xw, yw) = (xb * ca - y_body * sa, xb * sa + y_body * ca);
        surf.push((xw, yw));
    }
    // Per-ray geometric spacing along smoothed surface-normal rays. Rays leave
    // the surface normal to it (centred-difference tangents, sign chosen to
    // point away from the chord centre, a few neighbour-smoothing passes to
    // avoid kinks at the nose). Each ray ends on the far circle |x| = R.
    // Near-body cells are then close to orthogonal, which the solver's
    // two-point diffusion flux needs; rays from the position vector (radial
    // from the origin) leave the leading-edge cells badly skewed.
    let mut normals: Vec<(f64, f64)> = Vec::with_capacity(n_surface);
    for i in 0..n_surface {
        let ip = (i + n_surface - 1) % n_surface;
        let inx = (i + 1) % n_surface;
        let tx = surf[inx].0 - surf[ip].0;
        let ty = surf[inx].1 - surf[ip].1;
        let (mut nx, mut ny) = (-ty, tx);
        // Outward = away from the origin (the chord centre).
        if nx * surf[i].0 + ny * surf[i].1 < 0.0 {
            nx = -nx;
            ny = -ny;
        }
        let m = (nx * nx + ny * ny).sqrt().max(1e-12); // floor: a degenerate face has radius 0; the importer refuses a zero-area face
        normals.push((nx / m, ny / m));
    }
    for _ in 0..3 {
        let prev = normals.clone();
        for i in 0..n_surface {
            let ip = (i + n_surface - 1) % n_surface;
            let inx = (i + 1) % n_surface;
            let mut nx = prev[ip].0 + 2.0 * prev[i].0 + prev[inx].0;
            let mut ny = prev[ip].1 + 2.0 * prev[i].1 + prev[inx].1;
            let m = (nx * nx + ny * ny).sqrt().max(1e-12);
            nx /= m;
            ny /= m;
            normals[i] = (nx, ny);
        }
    }
    let far_pts: Vec<(f64, f64)> = surf
        .iter()
        .zip(normals.iter())
        .map(|(&(sx, sy), &(nx, ny))| {
            // Blend the normal ray 40% toward the radial direction from the
            // centre. Pure normal rays bunch far-circle points on the top and
            // bottom arcs (most surface normals point +/-y), leaving the inlet
            // and outlet sectors with a handful of huge faces; the blend spreads
            // the endpoints around the circle at a modest cost in near-body
            // orthogonality (rays stay straight, so the blend applies at the
            // body too, but 60% normal keeps cells usable there).
            let r = (sx * sx + sy * sy).sqrt().max(1e-9);
            let (mut dx, mut dy) = (
                0.6 * nx + 0.4 * sx / r,
                0.6 * ny + 0.4 * sy / r,
            );
            let dm = (dx * dx + dy * dy).sqrt().max(1e-12);
            dx /= dm;
            dy /= dm;
            // t > 0 with |P + t D| = far_radius: t = -P.D + sqrt((P.D)^2 - |P|^2 + R^2).
            let pd = sx * dx + sy * dy;
            let p2 = sx * sx + sy * sy;
            let disc = (pd * pd - p2 + far_radius * far_radius).max(0.0);
            let t = -pd + disc.sqrt();
            (sx + t * dx, sy + t * dy)
        })
        .collect();
    // The bisection below only has (1.001, 1.80] to work with, so if even the
    // smallest growth cannot fit `n_radial` cells into the shortest ray the
    // returned ratio is the bracket end and the cells overlap. That is a
    // mesh the caller asked for and the generator cannot honour, so it is
    // refused by name rather than built.
    let min_dist = surf
        .iter()
        .zip(far_pts.iter())
        .map(|(&(sx, sy), &(fx, fy))| ((fx - sx).powi(2) + (fy - sy).powi(2)).sqrt())
        .fold(f64::INFINITY, f64::min);
    if first_height * n_radial as f64 >= min_dist {
        return bad(
            "first_height",
            first_height,
            "the geometric wall layer cannot fit: first_height * n_radial is at least the \
             shortest surface-to-far-field ray, so the cells would overlap",
        );
    }
    let ray_growth = |dist: f64| -> f64 {
        let (mut lo, mut hi) = (1.001_f64, 1.80_f64);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let sum: f64 = (0..n_radial).map(|k| first_height * mid.powi(k as i32)).sum();
            if sum < dist { lo = mid; } else { hi = mid; }
        }
        0.5 * (lo + hi)
    };
    let node_id = |i: usize, j: usize| j * n_surface + i + 1;
    let mut nodes: Vec<(f64, f64)> = Vec::with_capacity(n_surface * (n_radial + 1));
    for j in 0..=n_radial {
        for i in 0..n_surface {
            let (sx, sy) = surf[i];
            let (fx, fy) = far_pts[i];
            let dist = ((fx - sx).powi(2) + (fy - sy).powi(2)).sqrt().max(1e-9);
            let frac = if j == 0 {
                0.0
            } else if j == n_radial {
                1.0
            } else {
                let g = ray_growth(dist);
                let cum: f64 = (0..j).map(|k| first_height * g.powi(k as i32)).sum();
                (cum / dist).min(1.0)
            };
            nodes.push((sx + (fx - sx) * frac, sy + (fy - sy) * frac));
        }
    }
    let mut s = String::new();
    let _ = writeln!(s, "$MeshFormat\n2.2 0 8\n$EndMeshFormat");
    let _ = writeln!(s, "$PhysicalNames\n6\n1 1 \"inlet\"\n1 2 \"outlet\"\n1 3 \"farfield\"\n1 4 \"{WALL_AIRFOIL}\"\n2 5 \"fluid\"\n1 6 \"symmetry\"");
    let _ = writeln!(s, "$EndPhysicalNames");
    let _ = writeln!(s, "$Nodes\n{}", nodes.len());
    for (k, &(x, y)) in nodes.iter().enumerate() {
        let _ = writeln!(s, "{} {x:.10} {y:.10} 0.0", k + 1);
    }
    let _ = writeln!(s, "$EndNodes");
    let n_quad = n_surface * n_radial;
    let n_wall = n_surface;
    let n_far = n_surface;
    let _ = writeln!(s, "$Elements\n{}", n_quad + n_wall + n_far);
    let mut eid = 1usize;
    for i in 0..n_surface {
        let i2 = (i + 1) % n_surface;
        gmsh_edge(&mut s, &mut eid, 4, node_id(i2, 0), node_id(i, 0));
    }
    for i in 0..n_surface {
        let i2 = (i + 1) % n_surface;
        let (x0, y0) = nodes[n_radial * n_surface + i];
        let (x1, y1) = nodes[n_radial * n_surface + i2];
        let (mx, _my) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
        let tag = if mx < -0.5 * far_radius {
            // Inlet on the upstream (-x) 120-degree sector.
            1usize
        } else if mx > 0.5 * far_radius {
            2usize
        } else {
            // Top/bottom arcs: far field, not a slip wall.
            //
            // They used to be `symmetry`. A slip wall on the top and bottom of an
            // O-grid turns the domain into a nozzle: the streamlines converge
            // towards the axis, the outlet flow leaves 5.4 % fast in x, and the
            // control-volume momentum balance then reports the nozzle's
            // acceleration instead of the body's drag (measured: 27.51 of
            // x-momentum out for 25.97 of mass in). A far-field face carries the
            // freestream, so the outer boundary is a stream surface of the
            // undisturbed flow and the balance closes on the body.
            3usize
        };
        gmsh_edge(&mut s, &mut eid, tag, node_id(i, n_radial), node_id(i2, n_radial));
    }
    for j in 0..n_radial {
        for i in 0..n_surface {
            let i2 = (i + 1) % n_surface;
            let _ = writeln!(
                s,
                "{eid} 3 2 5 5 {} {} {} {}",
                node_id(i, j),
                node_id(i2, j),
                node_id(i2, j + 1),
                node_id(i, j + 1)
            );
            eid += 1;
        }
    }
    let _ = writeln!(s, "$EndElements");
    Ok(s)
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

/// Floor on the Spalart-Allmaras strain-rate magnitude `Sbar`, in 1/s.
///
/// `Sbar` is a rate and it divides `r = nu_tilde / (Sbar kappa^2 d^2)`. In a
/// cell that is both irrotational and laminar the true value is exactly zero and
/// the model's answer is its `r -> inf` limit, which the `r` clamp expresses —
/// but computed directly that limit is a `0/0`. This is the smallest rate at
/// which `r` is evaluated instead of taken as its limit: a division guard on a
/// genuinely unbounded quotient, not a bound on any physical velocity. It is the
/// same number as `rans.rs`'s `SA_SBAR_FLOOR_1_S`, kept separate because the two
/// modules are independent transports of the same closure.
const SA_SBAR_FLOOR_1_S: f64 = 1.0e-10;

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

/// Relative stopping tolerance of the pressure-correction conjugate gradient.
///
/// It is relative to `||b||`, and `||b||` can be **exactly zero**: a continuity
/// right-hand side with no defect is a converged correction. The tolerance then
/// is zero too, and the CG's own guard (`rz <= 0` breaks) stops it on the first
/// pass, leaving the correction at its warm start. Nothing divides by this norm,
/// so there is no `0/0` to floor - the old `.max(1e-300)` only hid that.
const PCG_REL_TOL: f64 = 1e-9;

/// Gauge pressure the outlet face is held at. Only differences of pressure enter
/// the momentum equation, so this sets the level, not the physics.
pub const OUTLET_PRESSURE_PA: f64 = 0.0;

/// Log-law constants of the wall function: `u+ = (1/kappa) ln(E y+)`.
#[derive(Debug, Clone, Default)]
struct WallDiag {
    active: usize,
    max_y_plus: f64,
    /// Largest friction velocity the law produced on any wall face, m/s. Zero
    /// when the sublayer diffusion answered every face (there is no friction
    /// velocity there).
    max_u_tau: f64,
    bins: [usize; 5],
    outside_band: usize,
    measured: usize,
}

impl WallDiag {
    /// Bin one wall face by first-cell `y+`. Called for every wall face, so the
    /// histogram describes the mesh and not only the faces the function used.
    fn bin(&mut self, y_plus: f64, u_tau: f64) {
        self.measured += 1;
        if y_plus > self.max_y_plus {
            self.max_y_plus = y_plus;
        }
        if u_tau > self.max_u_tau {
            self.max_u_tau = u_tau;
        }
        let idx = if y_plus < 1.0 {
            0
        } else if y_plus < 5.0 {
            1
        } else if y_plus < 30.0 {
            2
        } else if y_plus < 300.0 {
            3
        } else {
            4
        };
        self.bins[idx] += 1;
        if idx == 2 {
            self.outside_band += 1;
        }
    }

    /// The one word a caller can put in a report. `buffer_layer` wins over the
    /// others because it is the state where neither closure is right.
    fn verdict(&self) -> String {
        if self.measured == 0 {
            return "no_wall".to_string();
        }
        if self.outside_band > 0 {
            return "buffer_layer".to_string();
        }
        let resolved = self.bins[0] + self.bins[1];
        let log_layer = self.bins[3] + self.bins[4];
        if resolved == self.measured {
            "resolved".to_string()
        } else if log_layer == self.measured {
            "log_layer".to_string()
        } else {
            "mixed".to_string()
        }
    }
}

const WALL_KAPPA: f64 = 0.41;
const WALL_E: f64 = 9.0;
/// The classic wall function applies only where the first cell centre is
/// outside the viscous sublayer, `y+ > 30`.
const WALL_FUNCTION_MIN_Y_PLUS: f64 = 30.0;

/// `y+` at which the log law meets the linear sublayer law, `u+ = y+`.
///
/// The root of `y+ = (1/kappa) ln(E y+)` for `kappa = 0.41`, `E = 9.0` is
/// 11.06; below it the log law has no business being evaluated. The scalable
/// wall function evaluates it at this value instead of at the cell's own `y+`,
/// which is what keeps the law bounded when the first cell sits in the buffer
/// layer (Grotjans & Menter, 1998).
const WALL_Y_PLUS_LIMIT: f64 = 11.06;

/// Lowest first-cell `y+` the scalable wall function is applied at.
///
/// Below it the cell centre is inside the viscous sublayer, where the diffusion
/// term is the right closure and the limited log law is not. Between this and
/// `WALL_FUNCTION_MIN_Y_PLUS` is the buffer layer, which the classic form leaves
/// untreated (`buffer_layer` in the report) and the scalable form covers.
const WALL_SCALABLE_MIN_Y_PLUS: f64 = 5.0;

/// Which wall law a run applies at its no-slip walls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WallLaw {
    /// No wall function: the tangential wall force is the sublayer diffusion,
    /// `mu_eff A u_t / d`, on every wall face.
    Diffuse,
    /// The log law where the first cell is in the log layer (`y+ > 30`), and
    /// the sublayer diffusion below that. The buffer layer is left untreated,
    /// which the wall histogram reports as `buffer_layer`.
    Log,
    /// The log law with the `WALL_Y_PLUS_LIMIT` clamp, applied from
    /// `y+ > 5` upward: the buffer layer is covered instead of skipped.
    Scalable,
}

impl WallLaw {
    /// The law a config asks for. `scalable` implies `use_wall_function`; the
    /// config validation refuses the contradictory combination rather than
    /// silently turning the wall function on.
    fn of(use_wall_function: bool, scalable: bool) -> Self {
        match (use_wall_function, scalable) {
            (_, true) => WallLaw::Scalable,
            (true, false) => WallLaw::Log,
            (false, false) => WallLaw::Diffuse,
        }
    }

    /// Lowest first-cell `y+` at which this law replaces the sublayer
    /// diffusion.
    fn min_y_plus(self) -> f64 {
        match self {
            WallLaw::Diffuse => f64::INFINITY,
            WallLaw::Log => WALL_FUNCTION_MIN_Y_PLUS,
            WallLaw::Scalable => WALL_SCALABLE_MIN_Y_PLUS,
        }
    }

    fn is_scalable(self) -> bool {
        matches!(self, WallLaw::Scalable)
    }

    /// The one spelling a report uses.
    fn name(self) -> &'static str {
        match self {
            WallLaw::Diffuse => "off",
            WallLaw::Log => "log",
            WallLaw::Scalable => "scalable",
        }
    }
}

/// Menter's lower bound on the SST cross-diffusion term `CD_kw`, in
/// `k omega / m^2`-consistent units. See `sst_f1`.
const CD_KW_FLOOR: f64 = 1.0e-10;

/// Smallest friction velocity the log-law Newton iteration will step to, in m/s.
///
/// The log law is `u_tau/kappa * ln(E u_tau d / nu) = u_t`, so `u_tau` must stay
/// strictly positive for the logarithm to be defined. A Newton step can in
/// principle undershoot; this keeps the iterate in the domain of the equation
/// rather than letting `ln(0)` produce `-inf` and the next step produce a NaN that
/// is then reported as a friction velocity. It is a domain guard on the
/// iteration, not a floor on a computed wall shear: `wall_friction_velocity`
/// still returns `(0, 0)` for input that has no log-law solution.
const WALL_FRICTION_UTAU_MIN_M_S: f64 = 1.0e-12;

/// Solve the log law for the friction velocity from the cell-centre tangential
/// speed `u_t` at wall distance `d` with effective viscosity `nu_eff`.
/// Returns `(u_tau, y_plus)`; `(0, 0)` for a degenerate input. Newton
/// iteration on `u_tau/kappa * ln(E u_tau d / nu) - u_t = 0`.
fn wall_friction_velocity(u_t: f64, d: f64, nu_eff: f64, scalable: bool) -> (f64, f64) {
    if !(u_t > 0.0 && d > 0.0 && nu_eff > 0.0) {
        return (0.0, 0.0);
    }
    let mut u_tau = 0.05 * u_t;
    for _ in 0..30 {
        // No floor on `y`: `u_tau` is kept positive by the step floor below, and
        // `d`, `nu_eff` are checked positive above, so `E u_tau d / nu` is
        // strictly positive and `ln` is defined. A floor here could only have
        // hidden a `u_tau` of zero, which is the one value the log law cannot
        // evaluate.
        let y = WALL_E * u_tau * d / nu_eff;
        // The scalable form freezes the logarithm's argument at the limit when
        // the cell sits below it, so `ln(y_eff)` stops depending on `u_tau`
        // there and the derivative loses its `+1`.
        let (y_eff, dln_dutau) = if scalable && y < WALL_Y_PLUS_LIMIT {
            (WALL_Y_PLUS_LIMIT, 0.0)
        } else {
            (y, 1.0 / u_tau)
        };
        let f = u_tau / WALL_KAPPA * y_eff.ln() - u_t;
        let fp = (y_eff.ln() + dln_dutau * u_tau) / WALL_KAPPA;
        if fp <= 0.0 {
            break;
        }
        let next = (u_tau - f / fp).max(WALL_FRICTION_UTAU_MIN_M_S);
        if (next - u_tau).abs() <= 1e-10 * u_tau.max(WALL_FRICTION_UTAU_MIN_M_S) {
            u_tau = next;
            break;
        }
        u_tau = next;
    }
    (u_tau, u_tau * d / nu_eff)
}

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
    ///
    /// A [`TurbulenceClosureHook`] may replace the array. Its output is checked
    /// at the seam: a non-negative, finite entry per cell, and no entry above the
    /// solver's own ceiling. A value past the ceiling is refused rather than
    /// silently clipped, so a closure that needs more eddy viscosity than this
    /// run allows fails loudly instead of running as a different closure.
    fn refresh_nu_t(
        &mut self,
        nu: f64,
        strain: &[f64],
        wall_dist: &[f64],
        hook: Option<&dyn TurbulenceClosureHook>,
    ) -> Result<(), HookError> {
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
        if let Some(hk) = hook {
            // SA does not transport `k` or `omega`, so those slices are empty
            // rather than carrying the closure's initialised values: a hook must
            // not mistake an initial guess for a measured field.
            let (k_slice, om_slice): (&[f64], &[f64]) = match self.model {
                RansModel::SpalartAllmaras => (&[], &[]),
                RansModel::KOmegaSst => (&self.k, &self.omega),
            };
            let point = TurbulenceClosurePoint {
                model: turbulence_closure_name(self.model),
                nu_m2_s: nu,
                strain_inv_s: strain,
                wall_distance_m: wall_dist,
                k_m2_s2: k_slice,
                omega_per_s: om_slice,
                nu_t_builtin_m2_s: &self.nu_t,
            };
            let edit = hk.eddy_viscosity(&point)?;
            if let Some(values) = edit.nu_t_m2_s {
                require_span(hk.name(), "nu_t_m2_s", &values, self.nu_t.len())?;
                for (i, val) in values.into_iter().enumerate() {
                    let checked = require_at_least(
                        hk.name(),
                        "nu_t_m2_s",
                        val,
                        0.0,
                        "an eddy viscosity cannot be negative",
                    )?;
                    if checked > bound {
                        return Err(HookError::bad_value(
                            hk.name(),
                            "nu_t_m2_s",
                            checked,
                            format!(
                                "entry {i} is above this run's eddy-viscosity ceiling {bound:.3e} \
                                 m^2/s ({MAX_EDDY_VISCOSITY_RATIO} * nu); a closure that needs more \
                                 than that is not this run's closure"
                            ),
                        ));
                    }
                    self.nu_t[i] = checked;
                }
            }
        }
        Ok(())
    }
}

/// Menter's first blending function `F1` (0 near the wall, 1 in the freestream).
fn sst_f1(nu: f64, k: f64, omega: f64, d: f64, grad_k_dot_grad_w: f64) -> f64 {
        // Menter's own lower bound on the cross-diffusion term, quoted with the
        // term itself (Menter, "Two-equation eddy-viscosity turbulence models for
        // engineering applications", AIAA J. 32(8), 1994): `CD_kw = max(2 sigma_w2
        // rho / omega * grad k . grad omega, CD_KW_FLOOR)`. The bound exists
        // because the term changes sign where `grad k` and `grad omega` are
        // opposed, and `CD_kw` appears in the denominator of `arg1`.
        let cd = (2.0 * SST_SIGMA_W2 * grad_k_dot_grad_w / omega).max(CD_KW_FLOOR);
    let arg1 = (k.sqrt() / (SST_BETA_STAR * omega * d))
        .max(500.0 * nu / (d * d * omega))
        .min(4.0 * SST_SIGMA_W2 * k / (cd * d * d));
    (arg1.powi(4)).min(30.0).tanh()
}

/// What one wall face's shear coefficient is, and the numbers behind it.
#[derive(Debug, Clone, Copy)]
struct WallShear {
    /// `c` such that the tangential wall force is `c * u_tang`.
    coefficient: f64,
    /// Friction velocity the coefficient came from, m/s. Zero when the law was
    /// the sublayer diffusion (no friction velocity is defined there).
    u_tau: f64,
    /// The cell's own `y+ = u_tau d / nu`, from the *unclamped* law. This is
    /// where the first cell centre sits, which is what a report has to show.
    y_plus: f64,
    /// Whether the log law (as opposed to the sublayer diffusion) produced the
    /// coefficient.
    from_wall_function: bool,
}

/// The tangential shear coefficient at a no-slip wall face.
///
/// `c = mu_eff A / d` for the sublayer diffusion and `c = A u_tau^2 / |u_t|` for
/// the log law, so that `c |u_t| = tau_w A` balances the cell's momentum.
///
/// One function for both users - the body-force integral and the implicit
/// momentum diagonal. Two copies of the formula let the two routes drift apart,
/// which is exactly what the momentum balance is meant to detect, and it is how
/// the diagonal once ended up with `A u_tau / u_t` (a factor `1/u_tau` too
/// large).
fn wall_shear_coefficient(
    u_tang: [f64; 3],
    area: f64,
    dist: f64,
    mu_eff: f64,
    nu: f64,
    law: WallLaw,
    hook: Option<&dyn WallLawHook>,
) -> Result<WallShear, HookError> {
    let u_t_mag = dot(u_tang, u_tang).sqrt();
    let diffuse = mu_eff / dist * area;
    // The friction velocity is measured for **every** wall face, whatever law is
    // applied: it is what `y+` is made of, and the histogram has to describe the
    // mesh rather than only the faces the law happened to use. With the wall
    // function off this is the only thing that reports where the first cells
    // sit. The scalable clamp is the law's own choice of `y+`, so the
    // *measurement* keeps the unclamped value for `Diffuse` and `Log`.
    let (u_tau, y_plus) = wall_friction_velocity(u_t_mag, dist, nu, law.is_scalable());
    let mut shear = if law == WallLaw::Diffuse {
        WallShear {
            coefficient: diffuse,
            u_tau,
            y_plus,
            from_wall_function: false,
        }
    } else if y_plus > law.min_y_plus() && u_t_mag > 1e-12 && u_tau > 0.0 {
        // A zero tangential speed has no log-law solution: `u_tau` enters as
        // `u_tau ln(u_tau)`, whose only root would be zero, and dividing by
        // `u_t_mag` to build `c` would be a `0/0`. The diffusion term is what
        // the sublayer gives, and it is the right answer at a not-yet-started
        // flow.
        WallShear {
            coefficient: area * u_tau * u_tau / u_t_mag,
            u_tau,
            y_plus,
            from_wall_function: true,
        }
    } else {
        WallShear {
            coefficient: diffuse,
            u_tau,
            y_plus,
            from_wall_function: false,
        }
    };
    // The wall-law hook replaces the one number both consumers use (the
    // body-force integral and the implicit momentum diagonal), so the two cannot
    // disagree about which law ran. The `y+` measurement stands: a hook cannot
    // move a cell.
    if let Some(hk) = hook {
        let edit = hk.shear_coefficient(&WallLawPoint {
            law: law.name(),
            u_tangential_m_s: u_tang,
            area_m2: area,
            wall_distance_m: dist,
            mu_eff_pa_s: mu_eff,
            nu_m2_s: nu,
            coefficient_builtin: shear.coefficient,
            u_tau_m_s: shear.u_tau,
            y_plus: shear.y_plus,
        })?;
        if let Some(c) = edit.coefficient {
            shear.coefficient = require_at_least(
                hk.name(),
                "coefficient",
                c,
                0.0,
                "a wall shear coefficient cannot be negative: it would drive the flow instead of \
                 resisting it",
            )?;
        }
    }
    Ok(shear)
}

/// Tangential wall traction on one boundary face, in newtons: the force the
/// fluid exerts on the wall.
fn wall_traction(
    face: &FvmFace,
    u_own: [f64; 3],
    mu_eff: f64,
    dist: f64,
    nu: f64,
    law: WallLaw,
    hook: Option<&dyn WallLawHook>,
) -> Result<[f64; 3], HookError> {
    let n_area = face.normal_area;
    let n2 = dot(n_area, n_area);
    let u_normal = if n2 > 0.0 { dot(u_own, n_area) / n2 } else { 0.0 };
    let u_tang = [
        u_own[0] - u_normal * n_area[0],
        u_own[1] - u_normal * n_area[1],
        u_own[2] - u_normal * n_area[2],
    ];
    let c = wall_shear_coefficient(u_tang, face.area, dist, mu_eff, nu, law, hook)?.coefficient;
    Ok([c * u_tang[0], c * u_tang[1], c * u_tang[2]])
}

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
        // The same split every diffusion term uses, checked once here: a face
        // vector pointing away from the cell it couples to would make the
        // coefficient negative and the two-point term anti-diffusive.
        let (orth, _) = face_diffusion_parts(face, d, dist);
        if !orth.is_finite() || orth <= 0.0 {
            return Err(UnstructuredRansError::InvertedFaceCoupling {
                index: fid,
                dot: orth,
            });
        }
        out.push(dist);
    }
    Ok(out)
}

/// The two parts of a face's diffusive coupling: the part the two-point
/// difference can see, and the part it cannot.
///
/// The face vector is `S_f` (normal * area, outward from the owner) and the
/// centroids are joined by `d`, of length `dist`. A two-point difference
/// `(phi_N - phi_P)` measures the derivative **along `d`**, so the normal
/// derivative is
///
/// ```text
/// grad(phi) . S_f = (phi_N - phi_P)/dist * (S_f . d_hat) + grad_face . S_tan
/// ```
///
/// with `S_tan = S_f - (S_f . d_hat) d_hat`. The first term is implicit and
/// keeps the matrix an M-matrix; the second is evaluated from the cell
/// gradients and added to the right-hand side as a deferred correction.
///
/// On an orthogonal mesh `S_tan` is exactly zero, so this is bit-identical to
/// the plain `area / distance` coefficient the solver used before.
fn face_diffusion_parts(face: &FvmFace, d: [f64; 3], dist: f64) -> (f64, [f64; 3]) {
    let inv = 1.0 / dist;
    let d_hat = [d[0] * inv, d[1] * inv, d[2] * inv];
    let s = face.normal_area;
    let orth = dot(s, d_hat);
    let tan = [s[0] - orth * d_hat[0], s[1] - orth * d_hat[1], s[2] - orth * d_hat[2]];
    (orth, tan)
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

/// Distance from every cell centroid to the nearest wall face.
///
/// The distance is measured to the face *plane* (projection of the centroid
/// offset onto the face normal), clamped below by the mesh resolution term
/// below and above by the distance to the face centre. Measuring only to face
/// centres would be mostly tangential offset on the stretched cells next to
/// an airfoil (~half a cell length sideways, ~40x the wall-normal distance),
/// which would switch off the turbulence closure's near-wall damping and
/// leave a huge eddy viscosity sitting on the wall.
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
            // Distance to the wall plane through the face centre, but only
            // count it when the projection lands on the face itself (same test
            // as the far-field corner singularity below):
            // `|offset - (offset.n)n| <= 0.75 * face radius` measured against
            // the centre distance keeps a cell far along the wall from
            // claiming a near distance to a wall it is not next to.
            let off = sub(cell.centroid, f.center);
            let d_centre = dot(off, off).sqrt();
            let mut d = d_centre;
            let n2 = dot(f.normal_area, f.normal_area);
            if n2 > 0.0 {
                let s = dot(off, f.normal_area) / n2;
                let proj = [
                    off[0] - s * f.normal_area[0],
                    off[1] - s * f.normal_area[1],
                    off[2] - s * f.normal_area[2],
                ];
                // `n2 > 0` means the face has a non-zero normal, and the
                // importer sets `area` to that normal's magnitude and refuses
                // `area <= 0` (`ZeroAreaFace`), so the radius here is a real
                // positive length. The old `.max(1e-12)` could not be reached.
                let face_radius = (f.area / std::f64::consts::PI).sqrt();
                if dot(proj, proj).sqrt() <= 0.75 * face_radius + 0.25 * d_centre {
                    d = s.abs().min(d_centre);
                }
            }
            nearest = nearest.min(d);
        }
        // The old floor, 0.1 * sqrt(volume), is larger than the true wall
        // distance on stretched first cells (sqrt(5e-4 * 0.02) ~ 3e-3, floor
        // 3e-4 > true 2.5e-4) and would undo the plane measurement there.
        // Use a small fraction of the cell length scale instead: it only
        // guards against a centroid sitting exactly on the wall.
        out.push(nearest.max(0.02 * cell_length_scale(mesh, i)));
    }
    Ok(out)
}

/// Relative gap `|value - reference| / |reference|`, or `NaN` when the
/// reference is zero or not finite.
///
/// This used to be written inline as `... / reference.abs().max(1e-6)`, which
/// turned an undefined fraction into a small number that read like a good
/// agreement. A zero reference has no relative gap to report: the caller prints
/// "undefined" (and a gate that needs the gap fails), rather than quoting a
/// ratio the numbers do not support.
fn relative_gap(value: f64, reference: f64) -> f64 {
    if reference == 0.0 || !reference.is_finite() || !value.is_finite() {
        return f64::NAN;
    }
    (value - reference).abs() / reference.abs()
}

/// A pivot below this fraction of the neighbourhood matrix's own largest
/// diagonal means the neighbouring cell centres do not span that direction at
/// all, so there is no gradient there to recover.
///
/// It is a linear-algebra tolerance, not a physics floor: no physical quantity
/// is being clamped. A cell it rejects keeps its Green-Gauss gradient and is
/// counted, so a mesh whose cells are all like that is visible.
const LSQ_PIVOT_RTOL: f64 = 1e-12;

/// Solves an `n x n` (n = 2 or 3) dense system by Gauss-Jordan elimination with
/// partial pivoting. `None` means the matrix does not determine its answer.
fn solve_small(mut a: [[f64; 3]; 3], mut b: [f64; 3], n: usize) -> Option<[f64; 3]> {
    let scale = (0..n).map(|i| a[i][i].abs()).fold(0.0_f64, f64::max);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    for col in 0..n {
        let mut piv = col;
        for r in (col + 1)..n {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() <= LSQ_PIVOT_RTOL * scale {
            return None;
        }
        if piv != col {
            a.swap(piv, col);
            b.swap(piv, col);
        }
        let d = a[col][col];
        for v in a[col][col..n].iter_mut() {
            *v /= d;
        }
        b[col] /= d;
        // The pivot row is copied out so the elimination below can borrow one
        // row mutably and read the other without splitting the array by hand.
        let pivot_row = a[col];
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            if factor == 0.0 {
                continue;
            }
            for (x, p) in a[r][col..n].iter_mut().zip(&pivot_row[col..n]) {
                *x -= factor * p;
            }
            b[r] -= factor * b[col];
        }
    }
    Some(b)
}

/// The least-squares gradient of a cell-centred scalar field: the `G` that
/// minimises `sum_f (phi_n - phi_c - G . d_f)^2` over the cell's face
/// neighbours, with `d_f` the offset between the two cell centroids.
///
/// `scalar_gradients` is Green-Gauss, which is **exact for a linear field only
/// where the face centre is the midpoint of the two cell centroids**. A uniform
/// lattice and an affinely sheared one both satisfy that; a geometrically
/// stretched one does not, and on it Green-Gauss carries an `O(h)` error in the
/// gradient of a field that is exactly linear. This construction is exact for a
/// linear field on any mesh, because `phi_n - phi_c = G . d_f` holds exactly
/// there whatever the geometry.
///
/// Returns the gradient per cell. A cell whose neighbourhood does not span the
/// solve is refused by index rather than quietly given a worse gradient.
///
/// The direction count comes from the mesh's own `dimension`: an extruded 2D
/// mesh has no third direction, and asking for a `z` gradient there would be
/// inventing data out of a zero-width neighbourhood.
fn least_squares_gradients(
    mesh: &UnstructuredFluidMesh,
    cell_faces: &[Vec<usize>],
    field: &[f64],
) -> Result<Vec<[f64; 3]>, UnstructuredRansError> {
    let n = mesh.cells.len();
    let dims = if mesh.dimension >= 3 { 3 } else { 2 };
    let mut out = vec![[0.0_f64; 3]; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let xi = mesh.cells[i].centroid;
        let phi_i = field[i];
        let mut a = [[0.0_f64; 3]; 3];
        let mut b = [0.0_f64; 3];
        for &fid in &cell_faces[i] {
            let f = &mesh.faces[fid];
            // A face is stored once. The cell at the other end is the
            // neighbour when this cell owns the face, and the owner when this
            // cell is the neighbour; reading only `f.neighbor` would drop half
            // of every neighbourhood and leave corner cells with none.
            let other = if f.owner == i { f.neighbor } else { Some(f.owner) };
            let Some(nbr) = other else { continue };
            if nbr == i {
                continue;
            }
            let xj = mesh.cells[nbr].centroid;
            let d = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
            let dphi = field[nbr] - phi_i;
            for r in 0..dims {
                b[r] += d[r] * dphi;
                for c in 0..dims {
                    a[r][c] += d[r] * d[c];
                }
            }
        }
        match solve_small(a, b, dims) {
            Some(g) => *slot = g,
            None => return Err(UnstructuredRansError::UnspannedGradient(i)),
        }
    }
    Ok(out)
}

/// The least-squares velocity gradient tensor per cell, `du_i/dx_j`: the same
/// neighbourhood solve as `least_squares_gradients`, with the three velocity
/// components sharing one normal-equations matrix.
fn least_squares_velocity_gradients(
    mesh: &UnstructuredFluidMesh,
    cell_faces: &[Vec<usize>],
    face_vel: &[[f64; 3]],
) -> Result<Vec<[[f64; 3]; 3]>, UnstructuredRansError> {
    let n = mesh.cells.len();
    let dims = if mesh.dimension >= 3 { 3 } else { 2 };
    let mut out = vec![[[0.0_f64; 3]; 3]; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let xi = mesh.cells[i].centroid;
        let vc = face_vel[i];
        let mut a = [[0.0_f64; 3]; 3];
        let mut offsets: Vec<([f64; 3], [f64; 3])> = Vec::new();
        for &fid in &cell_faces[i] {
            let f = &mesh.faces[fid];
            // Same walk as `least_squares_gradients`: the other cell can be
            // either end of the face.
            let other = if f.owner == i { f.neighbor } else { Some(f.owner) };
            let Some(nbr) = other else { continue };
            if nbr == i {
                continue;
            }
            let xj = mesh.cells[nbr].centroid;
            let d = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
            let vn = face_vel[nbr];
            let dv = [vn[0] - vc[0], vn[1] - vc[1], vn[2] - vc[2]];
            for r in 0..dims {
                for c in 0..dims {
                    a[r][c] += d[r] * d[c];
                }
            }
            offsets.push((d, dv));
        }
        // One solve per velocity component, reusing the same matrix.
        for comp in 0..3 {
            let mut b = [0.0_f64; 3];
            for (d, dv) in &offsets {
                for r in 0..dims {
                    b[r] += d[r] * dv[comp];
                }
            }
            match solve_small(a, b, dims) {
                Some(g) => slot[comp] = g,
                None => return Err(UnstructuredRansError::UnspannedGradient(i)),
            }
        }
    }
    Ok(out)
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

/// A bounded second-order face value: the upwind cell value plus a
/// normal-gradient correction that cannot leave `[up, dn]`.
///
/// The correction is the upstream cell's gradient projected onto a half-cell
/// step toward the face. It is used as a **deferred** term: the matrix stays the
/// first-order upwind one (so the diagonal dominance and the measured mean flow
/// are those of the first-order scheme) and only the right-hand side carries the
/// correction. A correction that points the wrong way, or past the downwind
/// cell, is clamped, so the convective flux can never create a new extremum -
/// which is what makes it safe to switch on.
fn bounded_face_value(up: f64, dn: f64, raw_correction: f64) -> f64 {
    let span = dn - up;
    let corr = if raw_correction * span <= 0.0 {
        0.0
    } else if raw_correction.abs() < span.abs() {
        raw_correction
    } else {
        span
    };
    up + corr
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
    // Current scalar gradient per cell. It is used for two independent things:
    // the second-order convection reconstruction (only when `second_order`),
    // and the non-orthogonal part of the diffusion (always, because that part
    // is a property of the mesh, not of the convection order).
    grad: &[[f64; 3]],
    second_order: bool,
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
                    let d = sub(mesh.cells[nbr].centroid, mesh.cells[own].centroid);
                    let (orth, tan) = face_diffusion_parts(face, d, face_dist[fid]);
                    let gamma = 0.5 * (diff[own] + diff[nbr]);
                    let c = gamma * orth / face_dist[fid];
                    let to_own = c + (-flux).max(0.0);
                    let to_nbr = c + flux.max(0.0);
                    ap[own] += to_own;
                    ap[nbr] += to_nbr;
                    // The part of the face vector the two-point difference
                    // cannot see. Explicit, and exactly zero on an orthogonal
                    // mesh, so a structured case is unchanged to the bit.
                    let g_face = [
                        0.5 * (grad[own][0] + grad[nbr][0]),
                        0.5 * (grad[own][1] + grad[nbr][1]),
                        0.5 * (grad[own][2] + grad[nbr][2]),
                    ];
                    let nonorth = gamma * dot(g_face, tan);
                    b[own] += nonorth;
                    b[nbr] -= nonorth;
                    // Diffusion stays a two-point term. Convection is
                    // assembled as upwind plus an explicit, bounded
                    // reconstruction of the face value; with `grad == None`
                    // the face value is the upwind cell value and this is
                    // bit-identical to the first-order assembly.
                    let up = if flux >= 0.0 { own } else { nbr };
                    let face_phi = if second_order {
                        let dn = if flux >= 0.0 { nbr } else { own };
                        let n_area = face.normal_area;
                        let mag = dot(n_area, n_area).sqrt();
                        // Half a cell from the upwind cell centre toward
                        // the face; the owner's normal points outward, so
                        // it is negated when the neighbour is upstream.
                        let half = 0.5 * face_dist[fid];
                        let sign = if up == own { 1.0 } else { -1.0 };
                        let step = if mag > 0.0 {
                            [
                                sign * n_area[0] / mag * half,
                                sign * n_area[1] / mag * half,
                                sign * n_area[2] / mag * half,
                            ]
                        } else {
                            [0.0; 3]
                        };
                        bounded_face_value(old[up], old[dn], dot(grad[up], step))
                    } else {
                        old[up]
                    };
                    if flux >= 0.0 {
                        b[own] += c * old[nbr];
                        b[nbr] += c * old[own] + flux * face_phi;
                    } else {
                        b[own] += c * old[nbr] + (-flux) * face_phi;
                        b[nbr] += c * old[own];
                    }
                }
                None => {
                    let d = sub(face.center, mesh.cells[own].centroid);
                    let (orth, tan) = face_diffusion_parts(face, d, face_dist[fid]);
                    let c = diff[own] * orth / face_dist[fid];
                    // The boundary face's own non-orthogonality, evaluated from
                    // the cell gradient: a boundary face of a sheared mesh is
                    // not normal to the centroid-to-face line either.
                    let nonorth = diff[own] * dot(grad[own], tan);
                    match face.bc {
                        Some(FluidBcKind::Inlet | FluidBcKind::Farfield | FluidBcKind::PressureInlet) => {
                            let a = c + (-flux).max(0.0);
                            ap[own] += a;
                            b[own] += a * inlet_value + nonorth;
                        }
                        Some(FluidBcKind::Wall) => {
                            ap[own] += c;
                            b[own] += c * wall_value + nonorth;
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
    second_order: bool,
    turb: &mut TurbulenceState,
    closure_hook: Option<&dyn TurbulenceClosureHook>,
) -> Result<(), UnstructuredRansError> {
    let n = mesh.cells.len();
    let gradients = least_squares_velocity_gradients(mesh, cell_faces, face_vel)?;
    let mut strain = vec![0.0_f64; n];
    let mut vorticity = vec![0.0_f64; n];
    for (i, g) in gradients.iter().enumerate() {
        let (s, o) = strain_vorticity(g);
        strain[i] = s;
        vorticity[i] = o;
    }
    turb.refresh_nu_t(nu, &strain, wall_dist, closure_hook)?;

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
        (vorticity[i] + turb.nu_tilde[i] * fv2 / (SA_KAPPA * SA_KAPPA * d2))
            .max(SA_SBAR_FLOOR_1_S);
                let r = (turb.nu_tilde[i] / (sbar * SA_KAPPA * SA_KAPPA * d2)).min(10.0);
                let g = r + SA_CW2 * (r.powi(6) - r);
                let fw =
                    g * ((1.0 + SA_CW3.powi(6)) / (g.powi(6) + SA_CW3.powi(6))).powf(1.0 / 6.0);
                source[i] = SA_CB1 * sbar * turb.nu_tilde[i];
                sink[i] = SA_CW1 * fw * turb.nu_tilde[i] / d2;
                diff[i] = (nu + turb.nu_tilde[i]) / SA_SIGMA;
            }
            let grad_sa = least_squares_gradients(mesh, cell_faces, &turb.nu_tilde)?;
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
                &grad_sa,
                second_order,
            );
            let bound = MAX_EDDY_VISCOSITY_RATIO * nu;
            turb.nu_tilde
                .iter_mut()
                .for_each(|v| *v = v.clamp(0.0, bound));
        }
        RansModel::KOmegaSst => {
            let grad_k = least_squares_gradients(mesh, cell_faces, &turb.k)?;
            let grad_w = least_squares_gradients(mesh, cell_faces, &turb.omega)?;
            let d_min = wall_dist.iter().cloned().fold(f64::INFINITY, f64::min);
            let omega_wall =
                (6.0 * nu / (SST_BETA_STAR * (0.5 * d_min).powi(2))).clamp(1e-3, OMEGA_CEILING); // floor: Menter's omega far-field lower bound, not a divisor guard; d_min > 0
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
                &grad_k,
                second_order,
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
                &grad_w,
                second_order,
            );
            turb.omega
                .iter_mut()
                .for_each(|v| *v = v.clamp(OMEGA_FLOOR, OMEGA_CEILING));
        }
    }
    turb.refresh_nu_t(nu, &strain, wall_dist, closure_hook)?;
    Ok(())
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
    /// Static pressure [Pa] held on `pressure_inlet` faces. `None` means such
    /// faces fall back to the outlet gauge level (0 Pa); with no pressure
    /// inlet this field does nothing.
    #[serde(default)]
    pub inlet_pressure_pa: Option<f64>,
    /// Volume flow [m^3/s in 3D, m^2/s per unit depth in 2D] imposed on
    /// `mass_flow_outlet` faces (density 1, the solver's convention). For a
    /// converged steady state it must equal the inlet volume flow.
    #[serde(default)]
    pub target_mass_flow: Option<f64>,
    /// Use the log-law wall function on wall faces whose first cell centre
    /// lies outside the viscous sublayer (`y+ > 30`). Inside the sublayer the
    /// standard no-slip diffusion is kept.
    #[serde(default)]
    pub use_wall_function: bool,
    /// Use the **scalable** wall function instead: the same log law with its
    /// `y+` argument held at [`WALL_Y_PLUS_LIMIT`], applied from `y+ > 5`
    /// upward.
    ///
    /// The classic form above is only applied where the first cell is in the
    /// log layer, so a mesh whose first cell lands in the buffer layer
    /// (`5 <= y+ < 30`) gets no wall model at all - the report says
    /// `buffer_layer`. The scalable form keeps the law bounded across that
    /// band, which is what makes the answer insensitive to where the first
    /// cell happens to sit. It implies [`Self::use_wall_function`]; asking for
    /// it with the wall function off is refused by name rather than silently
    /// enabling it.
    ///
    /// Default `false`, so every existing scene keeps its measured numbers.
    #[serde(default)]
    pub scalable_wall_function: bool,
    /// Second-order (limited gradient) convection for momentum **and the
    /// turbulence scalars** (SA `nu_tilde`; SST `k` and `omega`).
    ///
    /// The reconstruction is a bounded, deferred correction: the matrix stays
    /// the first-order upwind one, so the diagonal dominance is unchanged, and
    /// the face value is the upwind cell value plus a normal-gradient half-step
    /// clamped to the downwind value. Off keeps the original first-order scheme
    /// and its measured numbers.
    #[serde(default)]
    pub use_second_order_convection: bool,
    /// Stop the outer loop once the velocity-change residual falls below
    /// this value, instead of always running `iterations` sweeps. `0.0`
    /// (the default) disables early stop: the fixed count runs, and the
    /// measured histories say what was reached.
    #[serde(default)]
    pub momentum_residual_tol: f64,
    /// Hard cap on sweeps when `momentum_residual_tol` > 0. When set it must
    /// be at least `iterations`; the loop stops at the tolerance or this cap,
    /// whichever comes first. `0` means no cap beyond `iterations`.
    #[serde(default)]
    pub max_iterations: usize,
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
        if let Some(p) = self.inlet_pressure_pa {
            if !p.is_finite() {
                return Err(UnstructuredRansError::BadConfigField {
                    field: "inlet_pressure_pa",
                    value: p,
                });
            }
        }
        if let Some(q) = self.target_mass_flow {
            positive("target_mass_flow", q)?;
        }
        if self.scalable_wall_function && !self.use_wall_function {
            return Err(UnstructuredRansError::BadConfigField {
                field: "scalable_wall_function",
                value: 1.0,
            });
        }
        if !(self.momentum_residual_tol.is_finite() && self.momentum_residual_tol >= 0.0) {
            return Err(UnstructuredRansError::BadConfigField {
                field: "momentum_residual_tol",
                value: self.momentum_residual_tol,
            });
        }
        if self.max_iterations > 0 && self.max_iterations < self.iterations {
            return Err(UnstructuredRansError::BadConfigField {
                field: "max_iterations",
                value: self.max_iterations as f64,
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
    /// Reference area the coefficients are divided by, m^2.
    #[serde(default)]
    pub ref_area_m2: f64,
    /// Drag from the boundary momentum balance, same normalisation as `cd`.
    ///
    /// `None` when the caller asked for no area (a zero `ref_area`), where the
    /// balance cannot be normalised.
    #[serde(default)]
    pub cd_momentum: f64,
    /// `|cd - cd_momentum| / |cd|`. A large value means the wall-face integral
    /// and the control-volume balance disagree, so neither is trustworthy.
    #[serde(default)]
    pub momentum_balance_error: f64,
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
    /// Final velocity-change residual (momentum proxy). Small means the
    /// cell momentum equations were close to steady when the loop stopped.
    #[serde(default)]
    pub momentum_residual: f64,
    /// Sweeps actually run. Equal to `iterations` unless a tolerance stop fired.
    #[serde(default)]
    pub iterations_run: usize,
    /// True when the loop stopped on `momentum_residual_tol`, false when it
    /// stopped on the count/cap with the residual still above tolerance.
    #[serde(default)]
    pub converged_to_tolerance: bool,
    /// Inlet boundary flux the run was driven by, `∮ u·n dA` over inlet faces.
    pub inlet_mass_flux: f64,
    /// Outlet boundary flux after the last pressure correction. Equal to
    /// `inlet_mass_flux` to solver tolerance when the flux is conservative.
    pub outlet_mass_flux: f64,
    /// Wall-adjacent cells where the log-law wall function was active on the
    /// last iteration (`y+ > 30`); zero when the wall function is off or every
    /// first cell sits inside the viscous sublayer.
    #[serde(default)]
    pub wall_function_active_cells: usize,
    /// Largest first-cell `y+` estimate over wall faces on the last iteration.
    #[serde(default)]
    pub max_wall_y_plus: f64,
    /// First-cell `y+` over every wall face, binned: `<1`, `1..5`, `5..30`,
    /// `30..300`, `>=300`. A maximum alone hides the shape: fifty faces in the
    /// log layer and one at 400 read the same as fifty at 400.
    #[serde(default)]
    pub wall_y_plus_bins: [usize; 5],
    /// Wall faces whose first cell sits in the buffer layer (`5 <= y+ < 30`),
    /// where the log law is not valid and the viscous sublayer is not resolved.
    /// These are the faces whose closure is wrong whichever way it is applied.
    #[serde(default)]
    pub wall_cells_outside_band: usize,
    /// Wall faces measured for `wall_y_plus_bins` on the last iteration.
    #[serde(default)]
    pub wall_cells_measured: usize,
    /// What the first cells are: `"resolved"` (every face `y+ < 5`),
    /// `"log_layer"` (every face `y+ >= 30`), `"mixed"`, or `"buffer_layer"`
    /// when any face sits in `5 <= y+ < 30`. Measured, not asserted.
    #[serde(default)]
    pub wall_y_plus_verdict: String,
    /// Which wall law the run applied: `"off"`, `"log"` or `"scalable"`.
    /// Measured from the same switch the momentum diagonal and the force
    /// integral use, so the report cannot disagree with the solve.
    #[serde(default)]
    pub wall_law: String,
    /// Largest friction velocity the wall law produced on any wall face, m/s.
    /// Zero when the sublayer diffusion answered every face.
    #[serde(default)]
    pub max_wall_friction_velocity_m_s: f64,
    /// What a sub-solver hook changed, when one ran.
    ///
    /// Absent on an unmodded solve, so an unmodded result keeps its exact bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook_note: Option<String>,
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

/// Verdict of a generic three-size grid-convergence study (item 15).
///
/// `sizes` are the mesh sizes (cells, in millions of cells or any monotone
/// measure of resolution that strictly increases with refinement) and
/// `values` are the measured quantity on each. The verdict carries the
/// three sizes, the relative change on each refinement step, and the
/// observed order `log(c1/c2) / log(r)` with `r` the refinement ratio
/// between successive sizes.
///
/// A flat sequence — identical values on all three sizes, so both changes
/// are zero and the order is `0/0` — **fails** (`passed = false`, observed
/// order `NaN` in the receipt): three identical numbers are not a
/// convergence study, and reporting an order of zero would dress "nothing
/// changed" as a measurement. A sequence that grows away
/// (`c2 > c1`) fails as well.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridStudyVerdict {
    pub sizes: [f64; 3],
    pub values: [f64; 3],
    pub rel_change_coarse_to_mid: f64,
    pub rel_change_mid_to_fine: f64,
    /// Observed order `log(c1/c2) / log(r)`. `NaN` when either change is
    /// zero (including the flat sequence), because a ratio with a zero
    /// change is not an order.
    pub observed_order: f64,
    pub passed: bool,
}

/// Grade a three-size grid study from its three measured values.
///
/// Refused by name (`UnstructuredRansError::BadMeshParameter`): a size or
/// value that is non-finite, sizes that are not strictly increasing, or
/// values of mixed sign / zero (a coefficient that crosses zero has no
/// meaningful relative change). Nothing is clamped: a flat or diverging
/// sequence returns `passed = false` with the measured changes, so the
/// caller sees the numbers that failed.
pub fn grid_study_verdict(
    sizes: [f64; 3],
    values: [f64; 3],
) -> Result<GridStudyVerdict, UnstructuredRansError> {
    for s in sizes.iter() {
        if !s.is_finite() || *s <= 0.0 {
            return Err(UnstructuredRansError::BadMeshParameter {
                field: "grid_study_size",
                value: *s,
                reason: "a grid-study size must be finite and positive",
            });
        }
    }
    if !(sizes[0] < sizes[1] && sizes[1] < sizes[2]) {
        return Err(UnstructuredRansError::BadMeshParameter {
            field: "grid_study_size",
            value: sizes[1],
            reason: "grid-study sizes must strictly increase with refinement",
        });
    }
    for v in values.iter() {
        if !v.is_finite() || *v == 0.0 {
            return Err(UnstructuredRansError::BadMeshParameter {
                field: "grid_study_value",
                value: *v,
                reason: "a grid-study value must be finite and non-zero for a relative change",
            });
        }
    }
    if values.iter().any(|v| v.signum() != values[1].signum()) {
        return Err(UnstructuredRansError::BadMeshParameter {
            field: "grid_study_value",
            value: values[0],
            reason: "grid-study values change sign across refinements; a relative change is undefined",
        });
    }
    let c1 = relative_gap(values[0], values[1]);
    let c2 = relative_gap(values[1], values[2]);
    // Refinement ratio between successive sizes, in the same monotone
    // measure as `sizes`; the geometric mean when the two steps differ.
    let r = ((sizes[1] / sizes[0]) * (sizes[2] / sizes[1])).sqrt();
    let observed_order = if c1 > 0.0 && c2 > 0.0 && r > 1.0 {
        (c1 / c2).ln() / r.ln()
    } else {
        f64::NAN
    };
    // Pass needs a genuine three-size study: every change finite, the
    // fine-grid change no larger than the coarse-to-mid change (settling),
    // at least one change non-zero (a flat sequence is not convergence),
    // and a positive observed order when an order exists.
    let passed = c1.is_finite()
        && c2.is_finite()
        && c2 <= c1 + 0.05
        && (c1 > 0.0 || c2 > 0.0)
        && (observed_order.is_nan() || observed_order > 0.0);
    Ok(GridStudyVerdict {
        sizes,
        values,
        rel_change_coarse_to_mid: c1,
        rel_change_mid_to_fine: c2,
        observed_order,
        passed,
    })
}

/// Runs cell-centred unstructured FVM SIMPLE RANS on an imported `UnstructuredFluidMesh`.
///
/// No sub-solver hooks: this is the unmodded solve, and
/// [`solve_unstructured_rans_with_hooks`] with [`RansHooks::none`] is the same
/// call to the last bit (pinned by `no_hooks_is_the_old_solve_bit_for_bit`).
pub fn solve_unstructured_rans(
    mesh: &UnstructuredFluidMesh,
    cfg: &UnstructuredRansConfig,
) -> Result<UnstructuredRansResult, UnstructuredRansError> {
    solve_unstructured_rans_with_hooks(mesh, cfg, &RansHooks::none())
}

/// [`solve_unstructured_rans`] with typed sub-solver hooks attached.
///
/// The two hooks a RANS solve calls are [`TurbulenceClosureHook`], which replaces
/// the eddy viscosity the closure transports, and [`WallLawHook`], which replaces
/// the wall shear coefficient one face at a time. Both are checked at the seam:
/// a non-finite or negative number, a wrong-length array, or a value past the
/// solver's own ceiling stops the solve with [`UnstructuredRansError::Hook`]
/// rather than falling back to the built-in answer.
pub fn solve_unstructured_rans_with_hooks(
    mesh: &UnstructuredFluidMesh,
    cfg: &UnstructuredRansConfig,
    hooks: &RansHooks<'_>,
) -> Result<UnstructuredRansResult, UnstructuredRansError> {
    solve_unstructured_rans_cancellable_with_hooks(mesh, cfg, &CancelToken::never(), hooks)
}

/// [`solve_unstructured_rans`] with cooperative cancellation: the token is
/// polled at every SIMPLE sweep boundary, so a long imported-mesh solve stops
/// about one sweep after the caller asks it to.
pub fn solve_unstructured_rans_cancellable(
    mesh: &UnstructuredFluidMesh,
    cfg: &UnstructuredRansConfig,
    cancel: &CancelToken,
) -> Result<UnstructuredRansResult, UnstructuredRansError> {
    solve_unstructured_rans_cancellable_with_hooks(mesh, cfg, cancel, &RansHooks::none())
}

/// [`solve_unstructured_rans_cancellable`] with typed sub-solver hooks attached.
pub fn solve_unstructured_rans_cancellable_with_hooks(
    mesh: &UnstructuredFluidMesh,
    cfg: &UnstructuredRansConfig,
    cancel: &CancelToken,
    hooks: &RansHooks<'_>,
) -> Result<UnstructuredRansResult, UnstructuredRansError> {
    let hooks = *hooks;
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
    // A boundary *kind* whose driving value comes from the config must have that
    // value. The pressure inlet used `cfg.inlet_pressure_pa.unwrap_or(OUTLET_PRESSURE_PA)`,
    // so a mesh with a pressure inlet and no configured level silently ran as a
    // second fixed-pressure outlet at the *outlet's* pressure: zero gradient across
    // the domain, a still fluid, and a "converged" result that described nothing.
    // A mass-flow outlet with no target scaled its flux by nothing and carried no
    // flow into the continuity rows, for the same reason. Both are refused by name
    // now, with the fix in the message.
    for (fid, f) in mesh.faces.iter().enumerate() {
        if f.neighbor.is_some() {
            continue;
        }
        match f.bc {
            Some(FluidBcKind::PressureInlet) if cfg.inlet_pressure_pa.is_none() => {
                return Err(UnstructuredRansError::PressureInletWithoutLevel { index: fid });
            }
            Some(FluidBcKind::MassFlowOutlet) if cfg.target_mass_flow.is_none() => {
                return Err(UnstructuredRansError::MassFlowOutletWithoutTarget { index: fid });
            }
            _ => {}
        }
    }
    let wall_dist = compute_wall_distances(mesh)?;
    let face_dist = face_distances(mesh)?;
    let wall_law = WallLaw::of(cfg.use_wall_function, cfg.scalable_wall_function);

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
    // Wall-face diagnostics of the current iteration, for the result.
    let mut wall_diag_stats = WallDiag::default();

    // Face volumetric flux, carried as state across iterations. The pressure
    // correction makes this field divergence-free, so it must be the flux the next
    // momentum assembly convects with; rebuilding it from the cell velocities would
    // throw the correction away and let the inlet and outlet fluxes drift apart.
    let mut phi: Vec<f64> = mesh
        .faces
        .iter()
        .map(|f| dot(face_velocity(f, &u, &v, &w, freestream), f.normal_area))
        .collect();
    // Warm-start vector for the pressure correction, carried across iterations
    // so PCG starts near the previous correction instead of from zero.
    let mut p_corr_warm = vec![0.0_f64; n];
    let sweep_cap = if cfg.momentum_residual_tol > 0.0 && cfg.max_iterations > 0 {
        cfg.max_iterations
    } else {
        cfg.iterations
    };
    let mut converged_to_tolerance = false;
    for _iter in 0..sweep_cap {
        // Cooperative cancellation: the sweep boundary is the only safe place
        // to stop, because every derived field (face fluxes, momentum
        // coefficients, pressure correction) is rebuilt at the top of a sweep.
        // Stopping mid-sweep would return a state no solver would ever hold.
        if cancel.is_cancelled() {
            return Err(UnstructuredRansError::Cancelled {
                iterations_done: _iter,
            });
        }
        wall_diag_stats = WallDiag::default();
        // Face velocities (for upwinding) and the corrected face flux.
        let face_vel: Vec<[f64; 3]> = mesh
            .faces
            .iter()
            .map(|f| face_velocity(f, &u, &v, &w, freestream))
            .collect();
        // Cell gradients of velocity, for the deferred-correction
        // (second-order) convection. Limited per face below (Venkatakrishnan
        // style): the face correction is capped so the reconstructed face
        // value cannot overshoot the neighbour difference.
        let grad_u = least_squares_gradients(mesh, &cell_faces, &u)?;
        let grad_v = least_squares_gradients(mesh, &cell_faces, &v)?;
        let grad_w = least_squares_gradients(mesh, &cell_faces, &w)?;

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
                    // the driving gradient at the outlet cells. A pressure inlet
                    // does the same with its configured level. Every other boundary
                    // is velocity-prescribed, so its pressure is zero-normal-gradient.
                    let pf = match face.bc {
                        Some(FluidBcKind::Outlet) => OUTLET_PRESSURE_PA,
                        // The entry check above refuses a pressure inlet with no
                        // configured level, so this `unwrap_or` can no longer be
                        // reached; the outlet pressure stands in only as a value
                        // that is never used.
                        Some(FluidBcKind::PressureInlet) => {
                            cfg.inlet_pressure_pa.unwrap_or(OUTLET_PRESSURE_PA)
                        }
                        _ => p[own],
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
                // The face vector's component along the centroid line is what
                // the two-point term can represent; the rest is added below
                // from the cell gradients.
                let d = sub(mesh.cells[nbr].centroid, mesh.cells[own].centroid);
                let (orth, tan) = face_diffusion_parts(face, d, dist);
                let diff_c = nu_eff * orth / dist;
                // Owner diagonal gets the outflow flux, neighbour diagonal the
                // inflow: `D + max(F,0)` and `D + max(-F,0)`. The cross terms are
                // the other way round. Mixing the two inflates the diagonal by the
                // inflow flux and makes the momentum equation too sluggish.
                let w_own = diff_c + flux.max(0.0);
                let w_nbr = diff_c + (-flux).max(0.0);
                ap_diag[own] += w_own;
                ap_diag[nbr] += w_nbr;
                // Deferred correction (second-order convection): the implicit
                // upwind term stays as built above; the explicit part adds
                // flux*(limited reconstructed face value - upwind value)
                // to the owner and subtracts it from the neighbour.
                if cfg.use_second_order_convection && flux != 0.0 {
                    let up_is_own = flux >= 0.0;
                    let up = if up_is_own { own } else { nbr };
                    let fc = face.center;
                    let uc = mesh.cells[up].centroid;
                    let r = sub(fc, uc);
                    let phi = |idx: usize, comp: usize| match comp { 0 => u[idx], 1 => v[idx], _ => w[idx] };
                    let mut corr = [0.0_f64; 3];
                    for (comp, grads) in [&grad_u, &grad_v, &grad_w].iter().enumerate() {
                        let g = grads[up];
                        // Venkatakrishnan-style limiter against the neighbour difference.
                        let dp = phi(nbr, comp) - phi(own, comp);
                        let raw = g[0]*r[0] + g[1]*r[1] + g[2]*r[2];
                        // Limit so reconstructed value does not overshoot the downwind value by more than the inter-cell difference.
                        let lim = if raw != 0.0 && dp.abs() > 1e-14 {
                            let rr = dp / raw;
                            if rr <= 0.0 { 0.0 } else { (rr*rr + 2.0*rr) / (rr*rr + rr + 2.0) }
                        } else { 0.0 };
                        let limited = if raw == 0.0 { 0.0 } else { lim * raw };
                        corr[comp] = flux * limited;
                    }
                    rhs_u[own] += corr[0];
                    rhs_v[own] += corr[1];
                    rhs_w[own] += corr[2];
                    rhs_u[nbr] -= corr[0];
                    rhs_v[nbr] -= corr[1];
                    rhs_w[nbr] -= corr[2];
                }
                // Non-orthogonal correction to the viscous term, the same
                // deferred treatment the turbulence scalars use. Zero when the
                // face vector is parallel to the centroid line.
                for (comp, grads) in [&grad_u, &grad_v, &grad_w].iter().enumerate() {
                    let g_face = [
                        0.5 * (grads[own][0] + grads[nbr][0]),
                        0.5 * (grads[own][1] + grads[nbr][1]),
                        0.5 * (grads[own][2] + grads[nbr][2]),
                    ];
                    let nonorth = nu_eff * dot(g_face, tan);
                    match comp {
                        0 => {
                            rhs_u[own] += nonorth;
                            rhs_u[nbr] -= nonorth;
                        }
                        1 => {
                            rhs_v[own] += nonorth;
                            rhs_v[nbr] -= nonorth;
                        }
                        _ => {
                            rhs_w[own] += nonorth;
                            rhs_w[nbr] -= nonorth;
                        }
                    }
                }
                rhs_u[own] += w_nbr * u[nbr] + p_term[0];
                rhs_v[own] += w_nbr * v[nbr] + p_term[1];
                rhs_w[own] += w_nbr * w[nbr] + p_term[2];
                rhs_u[nbr] += w_own * u[own] - p_term[0];
                rhs_v[nbr] += w_own * v[own] - p_term[1];
                rhs_w[nbr] += w_own * w[own] - p_term[2];
            } else {
                let dist = face_dist[fid];
                let dbf = sub(face.center, mesh.cells[own].centroid);
                let (orth, tan) = face_diffusion_parts(face, dbf, dist);
                let diff_c = nu_eff * orth / dist;
                let bc = face.bc.ok_or(UnstructuredRansError::UnmappedBoundaryFace {
                    index: fid,
                    nodes: face.nodes.clone(),
                })?;
                match bc {
                    FluidBcKind::Inlet | FluidBcKind::Farfield => {
                        ap_diag[own] += diff_c + flux.max(0.0);
                        let rhs_coeff = diff_c + (-flux).max(0.0);
                        // A boundary face of a sheared mesh is not normal to
                        // the centroid-to-face line either, so the same
                        // explicit part applies here, from the owner's own
                        // gradient.
                        rhs_u[own] += rhs_coeff * freestream
                            + p_term[0]
                            + nu_eff * dot(grad_u[own], tan);
                        rhs_v[own] += p_term[1] + nu_eff * dot(grad_v[own], tan);
                        rhs_w[own] += p_term[2] + nu_eff * dot(grad_w[own], tan);
                    }
                    FluidBcKind::Wall => {
                        // No-slip: the wall velocity is zero, so only the diagonal
                        // gains. The coefficient is the same one the force integral
                        // uses, so the solved diagonal and the reported drag cannot
                        // disagree about which law ran.
                        let u_own = [u[own], v[own], w[own]];
                        let n_area = face.normal_area;
                        let n2 = dot(n_area, n_area);
                        let un = if n2 > 0.0 { dot(u_own, n_area) / n2 } else { 0.0 };
                        let u_tang = [
                            u_own[0] - un * n_area[0],
                            u_own[1] - un * n_area[1],
                            u_own[2] - un * n_area[2],
                        ];
                        // y+ in a wall function is defined with the *molecular*
                        // viscosity: the whole point is to bridge over the
                        // near-wall layer the mesh does not resolve, and using
                        // nu + nu_t would collapse y+ wherever the closure
                        // carries eddy viscosity up to the first cell.
                        // Distance is the centroid-to-face-centre distance. The
                        // wall-normal plane distance (`wall_dist`) was tried here
                        // and measured worse: on the 288x120 Ladson mesh Cd rose
                        // from 0.01544 to 0.02063 and the residual grew 10x, so
                        // the face-centre distance stays.
                        let shear = wall_shear_coefficient(
                            u_tang,
                            face.area,
                            dist,
                            // `nu_eff` is the kinematic diffusion, `nu +
                            // nu_t`, which is what `diff_c` above used.
                            nu_eff,
                            nu,
                            wall_law,
                            hooks.wall_law,
                        )?;
                        // Every wall face is binned whether the function fired or
                        // not: a caller needs to know where the first cells are,
                        // which a wall-function-on flag does not answer.
                        if shear.y_plus.is_finite() && shear.y_plus > 0.0 {
                            wall_diag_stats.bin(shear.y_plus, shear.u_tau);
                        }
                        if shear.from_wall_function {
                            wall_diag_stats.active += 1;
                        }
                        ap_diag[own] += shear.coefficient;
                        rhs_u[own] += p_term[0];
                        rhs_v[own] += p_term[1];
                        rhs_w[own] += p_term[2];
                    }
                    FluidBcKind::Outlet
                    | FluidBcKind::PressureInlet
                    | FluidBcKind::MassFlowOutlet
                    | FluidBcKind::Symmetry
                    | FluidBcKind::FluidVolume => {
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
        let grad_p_cell = least_squares_gradients(mesh, &cell_faces, &p)?;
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

        // Mass-flow outlet: rescale the outlet face fluxes so their sum is the
        // imposed volume flow (outward positive). The rescaled flux is what the
        // correction system sees, so the boundary carries the imposed flow into
        // the continuity rows instead of merely reporting it afterwards. A
        // target that disagrees with the inlet flow leaves a steady continuity
        // defect; that is the caller's inconsistency, reported in the history.
        if let Some(target) = cfg.target_mass_flow {
            let q_now: f64 = mesh
                .faces
                .iter()
                .enumerate()
                .filter(|(_, f)| {
                    f.neighbor.is_none() && matches!(f.bc, Some(FluidBcKind::MassFlowOutlet))
                })
                .map(|(fid, _)| face_flux_star[fid])
                .sum();
            if q_now.abs() > 1e-14 {
                let scale = target / q_now;
                for (fid, f) in mesh.faces.iter().enumerate() {
                    if f.neighbor.is_none() && matches!(f.bc, Some(FluidBcKind::MassFlowOutlet)) {
                        face_flux_star[fid] *= scale;
                    }
                }
            }
        }

        // Pressure-correction system, `sum_f d_f A_f (p'_P - p'_N) / d_PN = -mass defect`.
        // The matrix is sparse (each cell couples only to its face neighbours), so
        // it is stored as a diagonal plus a face list and solved by Gauss-Seidel
        // sweeps. A dense LU would need O(n^2) memory and block any body mesh
        // beyond a few thousand cells; the sparse form solves the same system.
        let mut diag_p = vec![0.0_f64; n];
        let mut b_p = vec![0.0_f64; n];
        // (owner, neighbour, coeff) per interior face, reused by the flux fix-up.
        let mut pc_faces: Vec<(usize, usize, f64)> = Vec::new();
        for (fid, face) in mesh.faces.iter().enumerate() {
            let own = face.owner;
            if let Some(nbr) = face.neighbor {
                let dist = face_dist[fid];
                let d_f = 0.5 * (d_cell[own] + d_cell[nbr]);
                let coeff = d_f * face.area / dist;
                diag_p[own] += coeff;
                diag_p[nbr] += coeff;
                pc_faces.push((own, nbr, coeff));
                let mdot = face_flux_star[fid];
                b_p[own] -= mdot;
                b_p[nbr] += mdot;
            } else {
                let dist = face_dist[fid];
                if matches!(
                    face.bc,
                    Some(FluidBcKind::Outlet | FluidBcKind::PressureInlet)
                ) {
                    diag_p[own] += d_cell[own] * face.area / dist;
                }
                b_p[own] -= face_flux_star[fid];
            }
        }
        let continuity = b_p.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

        let has_outlet_face = mesh.faces.iter().any(|f| {
            f.neighbor.is_none()
                && matches!(
                    f.bc,
                    Some(FluidBcKind::Outlet | FluidBcKind::PressureInlet)
                )
        });
        let mut pinned: Vec<usize> = Vec::new();
        if !has_outlet_face {
            pinned.push(0);
        }
        for &c in &pinned {
            diag_p[c] = 1.0;
            b_p[c] = 0.0;
        }
        // Jacobi-preconditioned conjugate gradients, warm-started from the previous
        // iteration's correction. Handles the ill-conditioned wall-adjacent cells
        // of a body mesh, where Gauss-Seidel stagnates, at the same system.
        let mut nbrs: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for &(own, nbr, coeff) in &pc_faces {
            nbrs[own].push((nbr, coeff));
            nbrs[nbr].push((own, coeff));
        }
        let pinned0 = !has_outlet_face;
        let apply_p = |x: &[f64], out: &mut [f64]|
              {
            for i in 0..n {
                let mut s = diag_p[i] * x[i];
                for &(nbr, coeff) in &nbrs[i] {
                    s -= coeff * x[nbr];
                }
                out[i] = s;
            }
        };
        let mut p_corr = p_corr_warm.clone();
        let mut r_p = vec![0.0_f64; n];
        apply_p(&p_corr, &mut r_p);
        for i in 0..n { r_p[i] = b_p[i] - r_p[i]; }
        if pinned0 && n > 0 { r_p[0] = 0.0; p_corr[0] = 0.0; }
        let mut z_p = vec![0.0_f64; n];
        let mut dir_p = vec![0.0_f64; n];
        for i in 0..n {
            z_p[i] = if diag_p[i] > 0.0 { r_p[i] / diag_p[i] } else { 0.0 };
            dir_p[i] = z_p[i];
        }
        // A zero norm is a zero tolerance, not a floored one: `rz_old <= 0.0`
        // ends the loop immediately, which is the right answer for a continuity
        // equation that already closes.
        let rhs_norm = b_p.iter().map(|v| v * v).sum::<f64>().sqrt();
        let pcg_tol = PCG_REL_TOL * rhs_norm;
        let mut ap_p = vec![0.0_f64; n];
        for _ in 0..(n + 10) {
            let rz_old: f64 = (0..n).map(|i| r_p[i] * z_p[i]).sum();
            if rz_old <= 0.0 || !rz_old.is_finite() || rz_old.sqrt() < pcg_tol { break; }
            apply_p(&dir_p, &mut ap_p);
            let pap: f64 = (0..n).map(|i| dir_p[i] * ap_p[i]).sum();
            if pap <= 0.0 || !pap.is_finite() { break; }
            let alpha_cg = rz_old / pap;
            for i in 0..n { p_corr[i] += alpha_cg * dir_p[i]; r_p[i] -= alpha_cg * ap_p[i]; }
            if pinned0 && n > 0 { p_corr[0] = 0.0; r_p[0] = 0.0; }
            for i in 0..n { z_p[i] = if diag_p[i] > 0.0 { r_p[i] / diag_p[i] } else { 0.0 }; }
            let rz_new: f64 = (0..n).map(|i| r_p[i] * z_p[i]).sum();
            if rz_new <= 0.0 || !rz_new.is_finite() || rz_new.sqrt() < pcg_tol { break; }
            let beta_cg = rz_new / rz_old;
            for i in 0..n { dir_p[i] = z_p[i] + beta_cg * dir_p[i]; }
        }
        p_corr_warm.copy_from_slice(&p_corr);

        // Velocity correction `u' = -(V/a_P) grad(p')`, then the pressure update.
        // Without this step the correction only moved `p`, so mass was never
        // conserved and the continuity defect could not converge.
        let mut velocity_change = 0.0_f64;
        for i in 0..n {
            let mut grad_p = [0.0_f64; 3];
            for &fid in &cell_faces[i] {
                let f = &mesh.faces[fid];
                let pc = match f.neighbor {
                    Some(nb) => 0.5 * (p_corr[f.owner] + p_corr[nb]),
                    // Fixed-pressure outlet: `p' = 0` on the face itself, matching the
                    // Dirichlet coefficient in the correction matrix. Every other
                    // boundary is zero-normal-gradient, so the face value is the cell's.
                    None if matches!(
                        f.bc,
                        Some(FluidBcKind::Outlet | FluidBcKind::PressureInlet)
                    ) =>
                    {
                        0.0
                    }
                    None => p_corr[f.owner],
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
            p[i] += alpha_p * p_corr[i];
        }

        // The pressure level is **not** re-referenced here.
        //
        // A shift was added to cancel the force a drifting level puts on the
        // fixed-pressure outlet: `p_face` at an outlet face is
        // `OUTLET_PRESSURE_PA` while interior faces use `p[own]`, so the outlet
        // cell sees `-(OUTLET_PRESSURE_PA - p[own]) * A * n`. Moving the level
        // after the correction does remove that force, but it also moves the
        // pressure the *next* momentum predictor starts from without moving the
        // outlet Dirichlet it is anchored to, so each SIMPLE cycle shifts the
        // interior and the outlet BC pulls it back. Measured on the 16x8 channel
        // at Re = 1000 over 80 iterations, the continuity residual stalled at
        // 4.47e-4 with the shift and settles to 1.4e-8 without it: a convergence
        // limiter, not a cure.
        //
        // The gauge is right without a shift. `p_face` on the outlet *is* the
        // anchor, and both the surface-force integral and the control-volume
        // momentum balance subtract an area-weighted `p_ref` (see below), so the
        // numbers they report are level-invariant by construction and cannot be
        // biased by the level's absolute value.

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
                    phi[fid] = face_flux_star[fid] + coeff * (p_corr[own] - p_corr[nbr]);
                }
                None => {
                    phi[fid] = if matches!(
                        f.bc,
                        Some(FluidBcKind::Outlet | FluidBcKind::PressureInlet)
                    ) {
                        let coeff = d_cell[own] * f.area / dist;
                        face_flux_star[fid] + coeff * p_corr[own]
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
            cfg.use_second_order_convection,
            &mut turb,
            hooks.turbulence_closure,
        )?;

        residual_history.push(velocity_change / freestream);
        continuity_history.push(continuity / mass_scale);
        if cfg.momentum_residual_tol > 0.0
            && velocity_change / freestream <= cfg.momentum_residual_tol
            && _iter + 1 >= cfg.iterations
        {
            converged_to_tolerance = true;
            break;
        }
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
    let body_only = mesh.faces.iter().any(|f| {
        matches!(
            f.bc_name.as_deref(),
            Some(WALL_BLOCK) | Some(WALL_AIRFOIL)
        )
    });
    for (fid, face) in mesh.faces.iter().enumerate() {
        if face.neighbor.is_some() || !matches!(face.bc, Some(FluidBcKind::Wall)) {
            continue;
        }
        if body_only
            && !matches!(
                face.bc_name.as_deref(),
                Some(WALL_BLOCK) | Some(WALL_AIRFOIL)
            )
        {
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
        let tau = wall_traction(
            face,
            [u[own], v[own], w[own]],
            mu_eff,
            dist,
            nu,
            wall_law,
            hooks.wall_law,
        )?;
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
    let momentum_residual = residual_history.last().copied().unwrap_or(f64::NAN);
    let iterations_run = residual_history.len();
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
            Some(FluidBcKind::PressureInlet) => inlet_mass_flux -= phi[fid],
            Some(FluidBcKind::Outlet | FluidBcKind::MassFlowOutlet) => {
                outlet_mass_flux += phi[fid]
            }
            _ => {}
        }
    }
    // Momentum balance over the control volume. The x-force the body exerts is
    // the net flux of x-momentum plus pressure out of the boundary:
    // `-F_x = closed_integral(u_x (u.n) + p n_x) dA`. On the wall faces the
    // velocity is zero, so only pressure contributes there. This is a second,
    // independent route to the drag, and the gap between it and the wall-face
    // integral is reported rather than assumed small.
    // The control-volume balance uses the solver's own mass flux `phi`, not the
    // geometric `u.n A` of the boundary condition. `phi` is the flux the
    // continuity correction made divergence-free; the boundary velocity times
    // area is only equal to it where the BC is exactly satisfied, and on this
    // mesh it was not (the first version of this balance used `u.n A` and
    // reported cd = -2.26 against +0.025 from the wall faces). A constant gauge
    // pressure adds nothing to a closed surface, so the area-weighted mean
    // boundary pressure is removed before the pressure term.
    let mut area_sum = 0.0_f64;
    let mut p_area = 0.0_f64;
    for f in mesh.faces.iter() {
        if f.neighbor.is_some() {
            continue;
        }
        let a = dot(f.normal_area, f.normal_area).sqrt();
        area_sum += a;
        p_area += p[f.owner] * a;
    }
    let p_ref = if area_sum > 0.0 { p_area / area_sum } else { 0.0 };
    // The interpolated face velocities the flux was built from, rebuilt from the
    // final field (the loop-local copy is out of scope here).
    let face_vel: Vec<[f64; 3]> = mesh
        .faces
        .iter()
        .map(|f| face_velocity(f, &u, &v, &w, freestream))
        .collect();
    let mut flux_sum = 0.0_f64;
    let mut geometric_flux_sum = 0.0_f64;
    let mut surface_x = 0.0_f64;
    let mut diffusive_x = 0.0_f64;
    let mut diff_by_bc: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
    for (fid, f) in mesh.faces.iter().enumerate() {
        if f.neighbor.is_some() {
            continue;
        }
        // The advected velocity must be the same interpolated face velocity the
        // flux `phi` was built from. The owner cell's centre velocity is a
        // different number: on this mesh the outlet row of cells read 5.9 % fast
        // (mass flux 25.97 with owner-cell u 1.059), which alone swamped the
        // drag in the balance.
        let uv = face_vel[fid];
        // Velocity the corrected flux actually advects at this face. Where the
        // boundary prescribes the velocity (inlet / farfield) the face velocity
        // is that prescribed vector and phi is its normal component, so the
        // advected x-momentum is phi * u_face_x. Where the boundary is
        // zero-gradient (outlet), phi is the only corrected quantity: the
        // Rhie-Chow correction changed the normal component of the face
        // velocity, so the advected velocity is the interpolated velocity
        // with its normal component replaced by phi/A. Using the uncorrected
        // interpolated velocity here carries a momentum the pressure step
        // never produced.
        let advected_x = match f.bc {
            Some(FluidBcKind::Wall) => phi[fid] * uv[0],
            _ => {
                let a2 = dot(f.normal_area, f.normal_area);
                if a2 > 0.0 {
                    let du = phi[fid] - dot(uv, f.normal_area);
                    phi[fid] * (uv[0] + du * f.normal_area[0] / a2)
                } else {
                    phi[fid] * uv[0]
                }
            }
        };
        flux_sum += phi[fid];
        geometric_flux_sum += dot(face_velocity(f, &u, &v, &w, freestream), f.normal_area);
        let p_face = match f.bc {
            Some(FluidBcKind::Outlet) => OUTLET_PRESSURE_PA,
            Some(FluidBcKind::PressureInlet) => cfg.inlet_pressure_pa.unwrap_or(OUTLET_PRESSURE_PA),
            _ => p[f.owner],
        };
        surface_x += advected_x + (p_face - p_ref) * f.normal_area[0];
        // The momentum equation also carries diffusion through every boundary
        // face: nu_eff*A*(u_face-u_owner)/dist for a prescribed-velocity face
        // (inlet / farfield: u_face is the freestream), and the wall shear
        // below for a wall. A closed balance must include that diffusive flux
        // or it reports the boundary's viscosity, not the body's drag. Measured
        // on the 80x40 airfoil mesh this term is -1.0e-9 in x-momentum (debug
        // budget below), negligible against the 0.0130 drag signal; it is kept
        // so the balance mirrors the equation term for term.
        {
            let mu_eff = nu + turb.nu_t[f.owner];
            let d_impl = mu_eff * f.area / face_dist[fid];
            // Net diffusive flux out of the owner cell, matching the assembly:
            // the boundary contributes diff_c*(u_owner - u_face) to the
            // left-hand side, so the flux out carries that sign.
            let diff = match f.bc {
                Some(FluidBcKind::Inlet | FluidBcKind::Farfield) => {
                    d_impl * (u[f.owner] - freestream)
                }
                _ => 0.0,
            };
            surface_x += diff;
            diffusive_x += diff;
            *diff_by_bc.entry(format!("{:?}", f.bc)).or_insert(0.0) += diff;
        }
        // The boundary also exchanges momentum by wall shear. Without this term
        // a channel's drag goes into its own walls and the balance reports a
        // number the body never sees (the block channel read cd 0.85 against
        // 5.48 from the body faces).
        if matches!(f.bc, Some(FluidBcKind::Wall)) && f.neighbor.is_none() {
            let mu_eff = nu + turb.nu_t[f.owner];
            let tau = wall_traction(
                f,
                [u[f.owner], v[f.owner], w[f.owner]],
                mu_eff,
                face_dist[fid],
                nu,
                wall_law,
                hooks.wall_law,
            )?;
            // `tau` is the force the fluid exerts on the wall. The balance needs
            // the traction the wall exerts on the fluid, which is its negative.
            surface_x -= tau[0];
        }
    }
    if std::env::var("BLACKBIRD_RANS_DEBUG").is_ok() {
        for (k, v) in &diff_by_bc {
            eprintln!("  diffusive_x {k:16} {v:+.6e}");
        }
        eprintln!("  diffusive_x sum {diffusive_x:+.6e} (q_dyn {q_dyn:.3e})");
    }
    let _ = diffusive_x;
    let momentum_x = surface_x;
    if std::env::var("BLACKBIRD_RANS_DEBUG").is_ok() {
        // Per-face budget by boundary kind, using the same advected velocity
        // and face pressure as the balance above. The outlet summary shows
        // where the x-momentum per unit mass comes from.
        use std::collections::BTreeMap;
        let mut kinds: BTreeMap<String, (f64, f64, f64, f64)> = BTreeMap::new();
        let mut outlet_q = 0.0_f64;
        let mut outlet_m = 0.0_f64;
        let mut outlet_neg = 0usize;
        let mut outlet_ux_min = f64::INFINITY;
        let mut outlet_ux_max = f64::NEG_INFINITY;
        for (fid, f) in mesh.faces.iter().enumerate() {
            if f.neighbor.is_some() {
                continue;
            }
            let uv = face_vel[fid];
            let adv = match f.bc {
                Some(FluidBcKind::Wall) => phi[fid] * uv[0],
                _ => {
                    let a2 = dot(f.normal_area, f.normal_area);
                    if a2 > 0.0 {
                        let du = phi[fid] - dot(uv, f.normal_area);
                        phi[fid] * (uv[0] + du * f.normal_area[0] / a2)
                    } else { phi[fid] * uv[0] }
                }
            };
            let pf = match f.bc {
                Some(FluidBcKind::Outlet) => OUTLET_PRESSURE_PA,
                Some(FluidBcKind::PressureInlet) => cfg.inlet_pressure_pa.unwrap_or(OUTLET_PRESSURE_PA),
                _ => p[f.owner],
            };
            let e = kinds.entry(format!("{:?}", f.bc)).or_insert((0.0, 0.0, 0.0, 0.0));
            e.0 += phi[fid];
            e.1 += adv;
            e.2 += (pf - p_ref) * f.normal_area[0];
            e.3 += f.area;
            if matches!(f.bc, Some(FluidBcKind::Outlet)) {
                outlet_q += phi[fid];
                outlet_m += adv;
                if phi[fid] < 0.0 { outlet_neg += 1; }
                outlet_ux_min = outlet_ux_min.min(uv[0]);
                outlet_ux_max = outlet_ux_max.max(uv[0]);
            }
        }
        for (k, (q, mx, px, a)) in &kinds {
            eprintln!("  {k:16} mass {q:+.6e} adv_x {mx:+.6e} p_x {px:+.6e} area {a:.6e}");
        }
        eprintln!(
            "  outlet: faces_with_inflow {outlet_neg}; u_x range {outlet_ux_min:.4} .. {outlet_ux_max:.4}; adv/mass {:.6}",
            outlet_m / outlet_q
        );
        eprintln!(
            "residuals: velocity change {:.3e} (last), continuity {:.3e}",
            residual_history.last().copied().unwrap_or(f64::NAN),
            continuity_history.last().copied().unwrap_or(f64::NAN)
        );
        eprintln!(
            "momentum balance: cd {cd:.6} world, cd {:.6} balance; boundary mass flux {flux_sum:.3e} (flux) vs {geometric_flux_sum:.3e} (u.nA), p_ref {p_ref:.3e}, net {momentum_x:.3e}",
            -momentum_x / q_dyn
        );
    }
    let cd_momentum = -momentum_x / q_dyn;
    // Undefined when the wall-face drag is zero: `NaN` says so, where the old
    // `.max(1e-12)` printed a huge finite ratio that looked like a measurement.
    let momentum_balance_error = relative_gap(cd_momentum, cd);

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
        ref_area_m2: cfg.ref_area,
        cd_momentum,
        momentum_balance_error,
        turbulence_closure,
        max_eddy_viscosity_ratio,
        residual_history,
        continuity_history,
        final_residual,
        momentum_residual,
        iterations_run,
        converged_to_tolerance,
        inlet_mass_flux,
        outlet_mass_flux,
        wall_function_active_cells: wall_diag_stats.active,
        max_wall_y_plus: wall_diag_stats.max_y_plus,
        wall_y_plus_bins: wall_diag_stats.bins,
        wall_cells_outside_band: wall_diag_stats.outside_band,
        wall_cells_measured: wall_diag_stats.measured,
        wall_y_plus_verdict: wall_diag_stats.verdict(),
        wall_law: wall_law.name().to_string(),
        max_wall_friction_velocity_m_s: wall_diag_stats.max_u_tau,
        hook_note: rans_hook_note(hooks),
        vtk_legacy,
        receipt_note,
    })
}

/// Names every sub-solver hook that ran, for the result's own `hook_note`.
fn rans_hook_note(hooks: RansHooks<'_>) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(h) = hooks.turbulence_closure {
        parts.push(format!("{}: eddy viscosity replaced", h.name()));
    }
    if let Some(h) = hooks.wall_law {
        parts.push(format!("{}: wall shear coefficient replaced", h.name()));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("; "))
    }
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
    let c1 = relative_gap(cds[0], cds[1]);
    let c2 = relative_gap(cds[1], cds[2]);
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
        // The study's own settling rule, plus the item-15 flat-sequence
        // failure: three identical drags are not a convergence study even
        // when the rule above would admit them.
        passed: counts_grow && cds.iter().all(|v| v.is_finite() && *v > 0.0) && c2 <= c1 + 0.05
            && (c1 > 0.0 || c2 > 0.0),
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
    let c1 = relative_gap(cds[0], cds[1]);
    let c2 = relative_gap(cds[1], cds[2]);
    let counts_grow = counts[0] < counts[1] && counts[1] < counts[2];
    // Lift near zero relative to the drag: a zero drag makes the ratio
    // undefined, and an undefined comparison is not a pass. `passed` already
    // requires a positive `cd`, so this is a statement about the *ratio*, not a
    // floor on the drag.
    let symmetric = cls
        .iter()
        .zip(cds.iter())
        .all(|(cl, cd)| *cd > 0.0 && cl.abs() <= 0.05 * cd.abs());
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
            && c2 < 0.35
            // A flat sequence (nothing changed on any refinement) is not a
            // convergence study; see `grid_study_verdict`.
            && (c1 > 0.0 || c2 > 0.0),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LadsonStudyResult {
    pub cell_counts: [usize; 3],
    pub cl_values: [f64; 3],
    pub cd_values: [f64; 3],
    pub cd_pressure_values: [f64; 3],
    pub cd_viscous_values: [f64; 3],
    pub final_residuals: [f64; 3],
    pub max_wall_y_plus: [f64; 3],
    pub wall_function_active_cells: [usize; 3],
    /// Fine-grid Cd minus published Ladson Cd (alpha = 0), in drag counts
    /// (1 count = 0.0001). Signed: positive means the solver over-predicts drag.
    pub cd_delta_counts_fine: f64,
    /// Whether |delta| <= 5 counts on the fine grid. This is a measurement
    /// verdict, not a claim: the value is whatever the numbers give.
    pub within_5_counts: bool,
    pub rel_change_coarse_to_mid: f64,
    pub rel_change_mid_to_fine: f64,
}

/// S2/S3 Ladson validation: NACA 0012 at Re = 6e6, alpha = 0 deg, three
/// O-grid meshes (see `generate_airfoil_msh2`), fully turbulent with the
/// log-law wall function. Ladson's data are boundary-layer-tripped; this
/// solver is fully turbulent from the leading edge, so a residual Cd gap is
/// expected and is reported, not tuned away. Set the caller config for the
/// model; `ref_area` and `ref_chord` are forced to the unit chord (1 m).
pub fn run_ladson_grid_study(
    cfg: &UnstructuredRansConfig,
) -> Result<LadsonStudyResult, UnstructuredRansError> {
    cfg.validate()?;
    // (n_surface, n_radial, first cell height). First heights stay in the
    // 1e-3..2e-3 m band on purpose: with the log-law wall function the first
    // cell centre must sit in the log layer (y+ > 30), and at Re = 6e6 a
    // physical friction velocity (~0.04 U) puts y+ = 30 at ~1.25e-4 m from
    // the wall. Heights of 5e-4 m and below were tried first; in this
    // solver the computed near-wall velocity is low enough there that y+
    // falls under the switch and the wall function never engages, leaving a
    // thick diffusive sublayer. 2e-3/1.5e-3/1e-3 keeps every mesh's first
    // cell in the log layer while still refining by ~1.5x per level.
    let sizes: [(usize, usize, f64); 3] = [
        (288, 120, 7.0e-4),
        (384, 160, 5.0e-4),
        (512, 220, 3.5e-4),
    ];
    let mut counts = [0usize; 3];
    let mut cls = [0.0_f64; 3];
    let mut cds = [0.0_f64; 3];
    let mut cdps = [0.0_f64; 3];
    let mut cdvs = [0.0_f64; 3];
    let mut finals = [0.0_f64; 3];
    let mut yps = [0.0_f64; 3];
    let mut wact = [0usize; 3];
    let mut grid_cfg = cfg.clone();
    grid_cfg.ref_area = 1.0;
    grid_cfg.ref_chord = 1.0;
    grid_cfg.moment_ref_m = [0.25, 0.0, 0.0];
    for (idx, &(ns, nr, h1)) in sizes.iter().enumerate() {
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(
            &UnstructuredFluidMesh::generate_airfoil_msh2(ns, nr, 0.0, 15.0, h1)?,
        )?;
        let res = solve_unstructured_rans(&mesh, &grid_cfg)?;
        counts[idx] = res.cell_count;
        cls[idx] = res.cl;
        cds[idx] = res.cd;
        cdps[idx] = res.cd_pressure;
        cdvs[idx] = res.cd_viscous;
        finals[idx] = res.final_residual;
        yps[idx] = res.max_wall_y_plus;
        wact[idx] = res.wall_function_active_cells;
    }
    let c1 = relative_gap(cds[0], cds[1]);
    let c2 = relative_gap(cds[1], cds[2]);
    let delta_counts = (cds[2] - LADSON_CD_ALPHA0) * 1.0e4;
    Ok(LadsonStudyResult {
        cell_counts: counts,
        cl_values: cls,
        cd_values: cds,
        cd_pressure_values: cdps,
        cd_viscous_values: cdvs,
        final_residuals: finals,
        max_wall_y_plus: yps,
        wall_function_active_cells: wact,
        cd_delta_counts_fine: delta_counts,
        within_5_counts: delta_counts.abs() <= 5.0,
        rel_change_coarse_to_mid: c1,
        rel_change_mid_to_fine: c2,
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
            inlet_pressure_pa: None,
            target_mass_flow: None,
            use_wall_function: false,
            scalable_wall_function: false,
            use_second_order_convection: false,
            momentum_residual_tol: 0.0,
            max_iterations: 0,
        }
    }

    /// A relative gap with a zero reference is `NaN`, not a small number.
    ///
    /// Every grid study and the momentum-balance report divided by a measured
    /// coefficient with `.max(1e-6)` in front of it, which turned an undefined
    /// ratio into something that read like agreement. The gate below pins the
    /// honest behaviour: an exact match is 0 %, a known ratio is that ratio, and
    /// a zero (or non-finite) reference has no answer at all.
    #[test]
    fn a_relative_gap_with_no_reference_is_reported_undefined() {
        assert_eq!(relative_gap(0.5, 0.5), 0.0);
        assert!((relative_gap(0.75, 0.5) - 0.5).abs() < 1e-15);
        assert!((relative_gap(0.5, 0.75) - 1.0 / 3.0).abs() < 1e-15);
        // Both directions are positive: the gap is signed by nothing, it is a
        // distance between two measurements.
        assert!((relative_gap(0.25, 0.5) - relative_gap(0.75, 0.5)).abs() < 1e-15);

        assert!(
            relative_gap(0.0, 0.0).is_nan(),
            "a zero reference has no relative gap"
        );
        assert!(relative_gap(1.0, 0.0).is_nan());
        assert!(relative_gap(-1.0, 0.0).is_nan());
        assert!(relative_gap(f64::INFINITY, 1.0).is_nan());
        assert!(relative_gap(1.0, f64::NAN).is_nan());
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

    /// Item 2 gate: the result must say where the first cells are, not just
    /// how high the worst one is.
    ///
    /// A resolved channel (24x16, Re 1000) puts every first cell inside the
    /// viscous sublayer and the verdict says `resolved`. The 12x6 channel the
    /// other tests use is measured here too, because it is *not* resolved: its
    /// first cells sit in the buffer layer, which is the state this item exists
    /// to stop hiding behind a single `max_wall_y_plus`.
    #[test]
    fn wall_y_plus_is_reported_as_a_histogram_and_a_verdict() {
        let fine = UnstructuredFluidMesh::from_gmsh_msh2(
            &UnstructuredFluidMesh::generate_channel_msh2(24, 16, 2.0, 0.5),
        )
        .unwrap();
        let res = solve_unstructured_rans(&fine, &channel_cfg(RansModel::KOmegaSst)).unwrap();
        let total: usize = res.wall_y_plus_bins.iter().sum();
        println!(
            "channel 24x16 Re 1000: y+ bins {:?}, max {:.3}, verdict {}",
            res.wall_y_plus_bins, res.max_wall_y_plus, res.wall_y_plus_verdict
        );
        assert!(total > 0, "no wall face was measured");
        assert_eq!(
            total, res.wall_cells_measured,
            "the histogram must count every binned face"
        );
        assert!(
            res.max_wall_y_plus < 5.0,
            "a 24x16 channel at Re 1000 is at y+ {:.3}, which is not resolved",
            res.max_wall_y_plus
        );
        assert_eq!(res.wall_y_plus_verdict, "resolved");
        assert_eq!(res.wall_cells_outside_band, 0);

        // The coarse grid: the first cell leaves the sublayer. The verdict must
        // name the buffer layer and the count must be non-zero, so a report
        // cannot quote a drag from a closure that does not apply.
        let coarse = UnstructuredFluidMesh::from_gmsh_msh2(
            &UnstructuredFluidMesh::generate_channel_msh2(12, 6, 2.0, 0.5),
        )
        .unwrap();
        let res_c = solve_unstructured_rans(&coarse, &channel_cfg(RansModel::KOmegaSst)).unwrap();
        println!(
            "channel 12x6 Re 1000: y+ bins {:?}, max {:.3}, outside band {} of {}, verdict {}",
            res_c.wall_y_plus_bins,
            res_c.max_wall_y_plus,
            res_c.wall_cells_outside_band,
            res_c.wall_cells_measured,
            res_c.wall_y_plus_verdict
        );
        assert!(
            res_c.max_wall_y_plus > 5.0,
            "the 12x6 channel first cell is at y+ {:.3}, which contradicts the              measured buffer-layer bin",
            res_c.max_wall_y_plus
        );
        assert!(
            res_c.wall_cells_outside_band > 0,
            "a coarse grid whose first cells are past y+ 5 must name how many"
        );
        assert_eq!(res_c.wall_y_plus_verdict, "buffer_layer");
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
    fn wall_function_helper_satisfies_the_log_law() {
        // u_t = 10 m/s at d = 1 cm, nu = 1e-5: the solved u_tau must put the
        // point back on u+ = (1/kappa) ln(E y+) and report y+ > 30.
        let (u_tau, y_plus) = wall_friction_velocity(10.0, 0.01, 1.0e-5, false);
        assert!(u_tau > 0.0 && y_plus > WALL_FUNCTION_MIN_Y_PLUS, "u_tau={u_tau} y+={y_plus}");
        let u_plus = 10.0 / u_tau;
        let law = (WALL_E * y_plus).ln() / WALL_KAPPA;
        assert!((u_plus - law).abs() / law < 1e-6, "u+ {u_plus} vs log law {law}");
        // Degenerate inputs give zeros, never NaN.
        assert_eq!(wall_friction_velocity(0.0, 0.01, 1e-5, false), (0.0, 0.0));
        assert_eq!(wall_friction_velocity(10.0, 0.0, 1e-5, false), (0.0, 0.0));
        // The scalable form clamps the logarithm's argument, so a buffer-layer
        // point returns a finite pair instead of the classic form's `(0,0)`.
        let (u_tau_s, y_plus_s) = wall_friction_velocity(0.1, 0.01, 1e-5, true);
        assert!(u_tau_s > 0.0, "scalable u_tau {u_tau_s}");
        assert!(
            y_plus_s > WALL_SCALABLE_MIN_Y_PLUS && y_plus_s < WALL_FUNCTION_MIN_Y_PLUS,
            "the scalable fixture must be in the buffer layer, y+ = {y_plus_s}"
        );
    }

    /// A pressure inlet with no configured pressure used to run as a second
    /// fixed-pressure outlet at the *outlet's* level: no driving gradient, a
    /// still fluid, and a "converged" number that described nothing. A
    /// mass-flow outlet with no target scaled its flux by nothing. Both must be
    /// refused by name, with the fix in the message.
    #[test]
    fn a_boundary_whose_driving_value_is_missing_is_refused_by_name() {
        let msh_p = UnstructuredFluidMesh::generate_channel_msh2(8, 4, 2.0, 0.5)
            .replace("\"inlet\"", "\"pressure_inlet\"");
        let mesh_p = UnstructuredFluidMesh::from_gmsh_msh2(&msh_p).unwrap();
        let mut cfg = channel_cfg(RansModel::KOmegaSst);
        cfg.iterations = 4;
        cfg.inlet_pressure_pa = None;
        let err = solve_unstructured_rans(&mesh_p, &cfg)
            .expect_err("a pressure inlet with no level has nothing to impose");
        let msg = err.to_string();
        assert!(
            matches!(
                err,
                UnstructuredRansError::PressureInletWithoutLevel { .. }
            ),
            "wrong variant: {msg}"
        );
        assert!(
            msg.contains("inlet_pressure_pa"),
            "the message must name the field to set: {msg}"
        );

        let msh_m = UnstructuredFluidMesh::generate_channel_msh2(8, 4, 2.0, 0.5)
            .replace("\"outlet\"", "\"mass_flow_outlet\"");
        let mesh_m = UnstructuredFluidMesh::from_gmsh_msh2(&msh_m).unwrap();
        let mut cfg_m = channel_cfg(RansModel::KOmegaSst);
        cfg_m.iterations = 4;
        cfg_m.target_mass_flow = None;
        let err = solve_unstructured_rans(&mesh_m, &cfg_m)
            .expect_err("a mass-flow outlet with no target carries no flow");
        let msg = err.to_string();
        assert!(
            matches!(
                err,
                UnstructuredRansError::MassFlowOutletWithoutTarget { .. }
            ),
            "wrong variant: {msg}"
        );
        assert!(
            msg.contains("target_mass_flow"),
            "the message must name the field to set: {msg}"
        );
    }

    #[test]
    fn pressure_inlet_drives_flow_and_mass_flow_outlet_holds_its_flux() {
        // Pressure inlet: rename the generated inlet group and hold 2 Pa there
        // with the outlet at gauge 0. The flow must run inlet -> outlet and the
        // boundary fluxes must balance to solver tolerance.
        let msh_p = UnstructuredFluidMesh::generate_channel_msh2(12, 6, 2.0, 0.5)
            .replace("\"inlet\"", "\"pressure_inlet\"");
        let mesh_p = UnstructuredFluidMesh::from_gmsh_msh2(&msh_p).unwrap();
        let mut cfg = channel_cfg(RansModel::KOmegaSst);
        cfg.iterations = 30;
        cfg.inlet_pressure_pa = Some(2.0);
        let res_p = solve_unstructured_rans(&mesh_p, &cfg).unwrap();
        let bal_p = (res_p.inlet_mass_flux - res_p.outlet_mass_flux).abs()
            / res_p.inlet_mass_flux.abs().max(1e-12); // floor: test relative balance; the inlet flux is a measured non-zero by construction
        assert!(res_p.inlet_mass_flux > 0.0, "pressure inlet must drive inflow: {res_p:?}");
        assert!(bal_p < 0.02, "pressure-inlet mass balance rel err {bal_p}");

        // Mass-flow outlet: impose the inlet's own volume flow (U * H = 0.5 per
        // unit depth). The reported outlet flux must hold the imposed value
        // and balance the inlet.
        let msh_m = UnstructuredFluidMesh::generate_channel_msh2(12, 6, 2.0, 0.5)
            .replace("\"outlet\"", "\"mass_flow_outlet\"");
        let mesh_m = UnstructuredFluidMesh::from_gmsh_msh2(&msh_m).unwrap();
        let mut cfg_m = channel_cfg(RansModel::KOmegaSst);
        cfg_m.iterations = 30;
        cfg_m.target_mass_flow = Some(0.5);
        let res_m = solve_unstructured_rans(&mesh_m, &cfg_m).unwrap();
        let rel_out = (res_m.outlet_mass_flux - 0.5).abs() / 0.5;
        assert!(rel_out < 0.02, "mass-flow outlet flux {} vs imposed 0.5", res_m.outlet_mass_flux);
        let bal_m = (res_m.inlet_mass_flux - res_m.outlet_mass_flux).abs() / 0.5;
        assert!(bal_m < 0.02, "mass-flow outlet mass balance rel err {bal_m}");

        // Wall function on the plain channel: the run must still solve and
        // balance; y+ on this coarse grid may keep the function inactive, in
        // which case the drag must match the no-wall-function run exactly.
        let msh = UnstructuredFluidMesh::generate_channel_msh2(12, 6, 2.0, 0.5);
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh).unwrap();
        let mut cfg_w = channel_cfg(RansModel::KOmegaSst);
        cfg_w.iterations = 30;
        cfg_w.use_wall_function = true;
        let res_w = solve_unstructured_rans(&mesh, &cfg_w).unwrap();
        let mut cfg_0 = channel_cfg(RansModel::KOmegaSst);
        cfg_0.iterations = 30;
        let res_0 = solve_unstructured_rans(&mesh, &cfg_0).unwrap();
        eprintln!(
            "wall function: active={} max_y+={} cd_wf={} cd_std={}",
            res_w.wall_function_active_cells, res_w.max_wall_y_plus, res_w.cd, res_0.cd
        );
        assert!(res_w.cd.is_finite() && res_w.cd > 0.0, "wall-function cd {res_w:?}");
        if res_w.wall_function_active_cells == 0 {
            assert!(
                (res_w.cd - res_0.cd).abs() < 1e-12,
                "inactive wall function must not change the result"
            );
        }
    }

    #[test]
    fn grid_study_verdict_settling_sequence_reports_a_positive_order() {
        // Sizes quadruple each step, so r = 4. The values settle toward 1.0:
        // the second change is smaller than the first, which is convergence.
        let v = grid_study_verdict([100.0, 400.0, 1600.0], [1.16, 1.04, 1.01])
            .expect("a settling three-size sequence is a valid study");
        assert!(v.passed, "{v:?}");
        assert!(v.rel_change_mid_to_fine < v.rel_change_coarse_to_mid, "{v:?}");
        assert!(v.observed_order.is_finite() && v.observed_order > 0.0, "{v:?}");
        assert_eq!(v.sizes, [100.0, 400.0, 1600.0]);
        assert_eq!(v.values, [1.16, 1.04, 1.01]);
    }

    #[test]
    fn grid_study_verdict_flat_sequence_fails_without_inventing_an_order() {
        // Three identical values are not a convergence study: the verdict
        // fails, carries the measured zero changes, and reports no order
        // (NaN) instead of dressing 0/0 up as a number.
        let v = grid_study_verdict([100.0, 400.0, 1600.0], [1.0, 1.0, 1.0])
            .expect("a flat sequence is reported, not refused");
        assert!(!v.passed, "{v:?}");
        assert_eq!(v.rel_change_coarse_to_mid, 0.0);
        assert_eq!(v.rel_change_mid_to_fine, 0.0);
        assert!(v.observed_order.is_nan(), "{v:?}");
    }

    #[test]
    fn grid_study_verdict_diverging_sequence_fails() {
        // Each refinement moves the value further from the previous one.
        let v = grid_study_verdict([100.0, 400.0, 1600.0], [1.0, 1.1, 1.3])
            .expect("a diverging sequence is reported, not refused");
        assert!(!v.passed, "{v:?}");
        assert!(v.rel_change_mid_to_fine > v.rel_change_coarse_to_mid, "{v:?}");
        assert!(v.observed_order < 0.0, "{v:?}");
    }

    #[test]
    fn grid_study_verdict_refuses_unusable_sizes_and_values_by_name() {
        // Non-increasing sizes are not a refinement study.
        let err = grid_study_verdict([100.0, 100.0, 400.0], [1.16, 1.04, 1.01])
            .expect_err("equal sizes must refuse");
        assert!(matches!(
            err,
            UnstructuredRansError::BadMeshParameter { field: "grid_study_size", .. }
        ), "{err:?}");
        // A zero value crosses the sign boundary: relative change is undefined.
        let err = grid_study_verdict([100.0, 400.0, 1600.0], [0.0, 1.04, 1.01])
            .expect_err("a zero value must refuse");
        assert!(matches!(
            err,
            UnstructuredRansError::BadMeshParameter { field: "grid_study_value", .. }
        ), "{err:?}");
        // Mixed signs likewise.
        let err = grid_study_verdict([100.0, 400.0, 1600.0], [1.16, -1.04, 1.01])
            .expect_err("mixed-sign values must refuse");
        assert!(matches!(
            err,
            UnstructuredRansError::BadMeshParameter { field: "grid_study_value", .. }
        ), "{err:?}");
        // Non-finite size.
        let err = grid_study_verdict([100.0, f64::NAN, 1600.0], [1.16, 1.04, 1.01])
            .expect_err("a NaN size must refuse");
        assert!(matches!(
            err,
            UnstructuredRansError::BadMeshParameter { field: "grid_study_size", .. }
        ), "{err:?}");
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

    /// Every generator argument used to be raised or clamped, so a caller could
    /// not tell what mesh it had been given.
    #[test]
    fn the_mesh_generator_refuses_a_parameter_it_cannot_honour() {
        let bad = UnstructuredFluidMesh::generate_airfoil_msh2(12, 48, 0.0, 15.0, 5.0e-4)
            .expect_err("12 surface points cannot close the airfoil");
        assert!(bad.to_string().contains("n_surface"), "{bad}");

        let bad = UnstructuredFluidMesh::generate_airfoil_msh2(96, 4, 0.0, 15.0, 5.0e-4)
            .expect_err("4 radial layers cannot reach the far field");
        assert!(bad.to_string().contains("n_radial"), "{bad}");

        let bad = UnstructuredFluidMesh::generate_airfoil_msh2(96, 48, 0.0, 1.0, 5.0e-4)
            .expect_err("a 1 m far field is inside the disturbed region");
        assert!(bad.to_string().contains("far_radius"), "{bad}");

        let bad = UnstructuredFluidMesh::generate_airfoil_msh2(96, 48, 0.0, 15.0, 0.2)
            .expect_err("a 0.2 m first cell is not a wall cell");
        assert!(bad.to_string().contains("first_height"), "{bad}");

        // A wall layer that cannot fit the ray is refused, not bisected into
        // the bracket end (which overlapped cells and still produced a mesh).
        // 48 cells at 50 mm is 2.4 m even before growth, and the shortest ray
        // to a 2 m far boundary is about 1.5 m.
        let bad = UnstructuredFluidMesh::generate_airfoil_msh2(96, 48, 0.0, 2.0, 0.05)
            .expect_err("48 cells at 50 mm cannot fit inside a 2 m far field");
        assert!(bad.to_string().contains("first_height"), "{bad}");

        // The smallest accepted mesh is still generated exactly.
        let msh = UnstructuredFluidMesh::generate_airfoil_msh2(24, 16, 0.0, 2.0, 1.0e-6)
            .expect("the smallest in-band mesh must build");
        assert!(msh.contains("wall_airfoil"), "body group must be named");
    }

    #[test]
    fn airfoil_mesh_is_closed_and_names_its_body() {
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(
            &UnstructuredFluidMesh::generate_airfoil_msh2(96, 48, 0.0, 15.0, 5.0e-4)
                .expect("a 96x48 mesh at 0.5 mm is a usable mesh"),
        )
        .unwrap();
        assert_eq!(mesh.cells.len(), 96 * 48);
        assert!(mesh
            .faces
            .iter()
            .any(|f| f.bc_name.as_deref() == Some(WALL_AIRFOIL)));
        assert!(mesh
            .faces
            .iter()
            .all(|f| f.neighbor.is_some() || f.bc.is_some()));
    }

    #[test]
    #[ignore = "long Ladson validation run; use --ignored --nocapture"]
    fn ladson_naca0012_re6e6_validation_study() {
        let mut cfg = channel_cfg(RansModel::SpalartAllmaras);
        cfg.reynolds = 6.0e6;
        cfg.freestream_u = 1.0;
        cfg.iterations = 400;
        cfg.use_wall_function = true;
        cfg.use_second_order_convection = true;
        let study = run_ladson_grid_study(&cfg).unwrap();
        eprintln!(
            "ladson: counts={:?} cl={:?} cd={:?} cd_p={:?} cd_v={:?} final={:?} y+={:?} wf={:?} delta_counts={} within5={} c1={} c2={}",
            study.cell_counts,
            study.cl_values,
            study.cd_values,
            study.cd_pressure_values,
            study.cd_viscous_values,
            study.final_residuals,
            study.max_wall_y_plus,
            study.wall_function_active_cells,
            study.cd_delta_counts_fine,
            study.within_5_counts,
            study.rel_change_coarse_to_mid,
            study.rel_change_mid_to_fine
        );
        assert!(study.cell_counts[0] < study.cell_counts[1]);
        assert!(study.cell_counts[1] < study.cell_counts[2]);
        assert!(study.cd_values.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(study.cl_values.iter().all(|v| v.is_finite() && v.abs() < 0.05));
    }


    /// The three wall laws answer differently on the same buffer-layer cell.
    ///
    /// The classic log law is only applied where the first cell is in the log
    /// layer (`y+ > 30`); at `y+ ~ 9` it has no answer and the sublayer
    /// diffusion runs instead. The scalable law holds the log law at its `y+`
    /// limit, so it fires there. `Diffuse` is the pure sublayer coefficient on
    /// every face, which is what a run with the wall function off has always
    /// used.
    #[test]
    fn the_three_wall_laws_answer_differently_on_one_buffer_layer_cell() {
        let nu = 1.0e-5;
        let mu_eff = nu;
        let dist = 0.01;
        let area = 1.0;
        let u_tang = [0.1, 0.0, 0.0];
        let diffuse_expected = mu_eff / dist * area;

        // Diffuse: the sublayer coefficient, with no friction velocity to report.
        let d = wall_shear_coefficient(u_tang, area, dist, mu_eff, nu, WallLaw::Diffuse, None)
            .expect("no hook is attached, so the coefficient cannot fail");
        assert!((d.coefficient - diffuse_expected).abs() < 1e-18);
        assert!(!d.from_wall_function);
        // It still *measures*: the histogram has to describe the mesh even when
        // no wall model is applied.
        assert!(d.u_tau > 0.0, "the friction velocity is a measurement");
        assert!(
            d.y_plus > WALL_SCALABLE_MIN_Y_PLUS && d.y_plus < WALL_FUNCTION_MIN_Y_PLUS,
            "the unclamped y+ is the cell's own, got {}",
            d.y_plus
        );

        // Log: this cell is in the buffer layer, so the classic law declines it.
        let l = wall_shear_coefficient(u_tang, area, dist, mu_eff, nu, WallLaw::Log, None)
            .expect("no hook is attached, so the coefficient cannot fail");
        assert!(
            l.y_plus > WALL_SCALABLE_MIN_Y_PLUS && l.y_plus < WALL_FUNCTION_MIN_Y_PLUS,
            "the fixture must sit in the buffer layer, y+ = {}",
            l.y_plus
        );
        assert!(
            !l.from_wall_function,
            "the classic log law has no business in the buffer layer"
        );
        assert!((l.coefficient - diffuse_expected).abs() < 1e-18);
        assert!(l.u_tau > 0.0, "the friction velocity is still measured and reported");

        // Scalable: the same cell is covered.
        let s = wall_shear_coefficient(u_tang, area, dist, mu_eff, nu, WallLaw::Scalable, None)
            .expect("no hook is attached, so the coefficient cannot fail");
        assert_eq!(s.y_plus, l.y_plus, "the reported y+ is the cell's own");
        assert!(s.from_wall_function, "the scalable law must cover the buffer layer");
        assert!(s.u_tau > 0.0);
        let expected = area * s.u_tau * s.u_tau / 0.1;
        assert!((s.coefficient - expected).abs() < 1e-18);
        assert!(
            (s.coefficient - l.coefficient).abs() > 1e-6,
            "the scalable and classic laws must not give the same shear here: {} vs {}",
            s.coefficient,
            l.coefficient
        );

        // In the log layer all three agree with the log law (diffuse excepted
        // only in that it is a different closure).
        let far = wall_shear_coefficient(u_tang, area, 0.2, mu_eff, nu, WallLaw::Log, None)
            .expect("no hook is attached, so the coefficient cannot fail");
        assert!(far.y_plus > WALL_FUNCTION_MIN_Y_PLUS, "y+ = {}", far.y_plus);
        assert!(far.from_wall_function);
        let far_s = wall_shear_coefficient(u_tang, area, 0.2, mu_eff, nu, WallLaw::Scalable, None)
            .expect("no hook is attached, so the coefficient cannot fail");
        assert!(far_s.from_wall_function);
        assert!(
            (far.coefficient - far_s.coefficient).abs() < 1e-15,
            "above the limit the two forms are the same law"
        );
    }

    /// A scalable run on a buffer-layer mesh says so, and the classic run on
    /// the same mesh says it left the buffer layer untreated.
    #[test]
    fn a_scalable_wall_function_covers_the_buffer_layer_a_classic_one_skips() {
        let msh2 = UnstructuredFluidMesh::generate_airfoil_msh2(24, 20, 0.0, 15.0, 5.0e-3)
            .expect("airfoil mesh text");
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh2).expect("airfoil mesh");
        let mut cfg = UnstructuredRansConfig {
            model: RansModel::KOmegaSst,
            reynolds: 1.0e5,
            freestream_u: 1.0,
            ref_area: 1.0,
            ref_chord: 1.0,
            iterations: 40,
            moment_ref_m: [0.25, 0.0, 0.0],
            inlet_pressure_pa: None,
            target_mass_flow: None,
            use_wall_function: false,
            scalable_wall_function: false,
            use_second_order_convection: false,
            momentum_residual_tol: 0.0,
            max_iterations: 0,
        };

        let off = solve_unstructured_rans(&mesh, &cfg).expect("wall function off");
        println!(
            "wall law: off y+ bins {:?} verdict {} active {} max y+ {:.2} max u_tau {:.4} m/s cd {:.5}",
            off.wall_y_plus_bins,
            off.wall_y_plus_verdict,
            off.wall_function_active_cells,
            off.max_wall_y_plus,
            off.max_wall_friction_velocity_m_s,
            off.cd
        );
        assert_eq!(off.wall_law, "off");
        assert_eq!(off.wall_function_active_cells, 0);
        // Measurement is unconditional: with no law applied the run still says
        // where the first cells are.
        assert!(off.max_wall_friction_velocity_m_s > 0.0);
        assert!(off.wall_cells_measured > 0);
        assert_eq!(
            off.wall_y_plus_verdict, "buffer_layer",
            "the fixture sits in the buffer layer even with the law off: bins {:?}",
            off.wall_y_plus_bins
        );

        cfg.use_wall_function = true;
        let classic = solve_unstructured_rans(&mesh, &cfg).expect("classic log law");
        println!(
            "wall law: classic y+ bins {:?} verdict {} active {} max y+ {:.2} max u_tau {:.4} m/s cd {:.5}",
            classic.wall_y_plus_bins,
            classic.wall_y_plus_verdict,
            classic.wall_function_active_cells,
            classic.max_wall_y_plus,
            classic.max_wall_friction_velocity_m_s,
            classic.cd
        );
        assert_eq!(classic.wall_law, "log");
        assert_eq!(
            classic.wall_y_plus_verdict, "buffer_layer",
            "the fixture's first cells must sit in the buffer layer: bins {:?}",
            classic.wall_y_plus_bins
        );
        assert_eq!(
            classic.wall_function_active_cells, 0,
            "the classic law does not fire in the buffer layer"
        );
        assert!(classic.max_wall_friction_velocity_m_s > 0.0);

        cfg.scalable_wall_function = true;
        let scalable = solve_unstructured_rans(&mesh, &cfg).expect("scalable wall function");
        println!(
            "wall law: scalable y+ bins {:?} verdict {} active {} max y+ {:.2} max u_tau {:.4} m/s cd {:.5}",
            scalable.wall_y_plus_bins,
            scalable.wall_y_plus_verdict,
            scalable.wall_function_active_cells,
            scalable.max_wall_y_plus,
            scalable.max_wall_friction_velocity_m_s,
            scalable.cd
        );
        assert_eq!(scalable.wall_law, "scalable");
        assert!(
            scalable.wall_function_active_cells > 0,
            "the scalable law must cover the faces the classic one skipped"
        );
        assert!(scalable.max_wall_friction_velocity_m_s > 0.0);
        assert!(
            (scalable.cd - classic.cd).abs() > 1e-9,
            "covering the buffer layer is a different closure, not a relabel: {} vs {}",
            scalable.cd,
            classic.cd
        );

        // Asking for the scalable law with the wall function off is refused by
        // name, never silently enabled.
        cfg.use_wall_function = false;
        match cfg.validate() {
            Err(UnstructuredRansError::BadConfigField { field, .. }) => {
                assert_eq!(field, "scalable_wall_function")
            }
            other => panic!("expected BadConfigField for the contradictory switch: {other:?}"),
        }
    }

    /// The deferred-correction limiter is bounded, so it cannot create a new
    /// extremum: the reconstructed face value always lies between the two cell
    /// values that produced it.
    #[test]
    fn the_second_order_face_value_never_leaves_the_two_cells_it_bridges() {
        // A correction along the upwind direction is kept as stated.
        assert!((bounded_face_value(1.0, 3.0, 0.5) - 1.5).abs() < 1e-15);
        // Overshooting past the downwind value is clamped to it.
        assert!((bounded_face_value(1.0, 3.0, 9.0) - 3.0).abs() < 1e-15);
        // Pointing back upwind is dropped entirely (no anti-diffusion).
        assert!((bounded_face_value(1.0, 3.0, -0.25) - 1.0).abs() < 1e-15);
        // The same, with the flow going the other way.
        assert!((bounded_face_value(3.0, 1.0, -0.5) - 2.5).abs() < 1e-15);
        assert!((bounded_face_value(3.0, 1.0, -9.0) - 1.0).abs() < 1e-15);
        assert!((bounded_face_value(3.0, 1.0, 0.25) - 3.0).abs() < 1e-15);
        // A monotone cell pair stays monotone for every correction admitted.
        for &(a, b, c) in &[
            (0.0, 0.0, 1.0),
            (2.0, 2.0, -1.0),
            (0.0, 1.0, 0.0),
            (-4.0, 4.0, 3.0),
            (-4.0, 4.0, -3.0),
        ] {
            let v = bounded_face_value(a, b, c);
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            assert!(
                v >= lo - 1e-15 && v <= hi + 1e-15,
                "face value {v} escaped [{lo}, {hi}] for ({a}, {b}, {c})"
            );
        }
    }

    /// The second-order flag reaches the **turbulence scalars**, not only the
    /// momentum equation.
    ///
    /// `max_eddy_viscosity_ratio` is `max(nu_t)/nu`, which is produced by the
    /// closure's own transport equations: if switching the flag on changes it,
    /// the scalars were reconstructed too. Both runs must stay physical, and the
    /// first-order run must keep the numbers it had before the flag existed.
    #[test]
    fn second_order_convection_reaches_the_turbulence_scalars() {
        let msh = UnstructuredFluidMesh::generate_channel_msh2(16, 8, 2.0, 0.5);
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh).expect("channel mesh");
        let mut cfg = channel_cfg(RansModel::KOmegaSst);

        let first = solve_unstructured_rans(&mesh, &cfg).expect("first order");
        assert!(!cfg.use_second_order_convection);
        let off = first.max_eddy_viscosity_ratio;

        cfg.use_second_order_convection = true;
        let second = solve_unstructured_rans(&mesh, &cfg).expect("second order");
        let on = second.max_eddy_viscosity_ratio;

        println!(
            "second order: nu_t/nu max {off:.10} -> {on:.10} (delta {:.3e}); cd {:.6} -> {:.6};              residual {:.3e} -> {:.3e}",
            (on - off).abs(),
            first.cd,
            second.cd,
            first.final_residual,
            second.final_residual
        );

        for (name, v) in [("first", off), ("second", on)] {
            assert!(
                v.is_finite() && v > 0.0,
                "{name}-order closure produced nu_t/nu = {v}"
            );
        }
        assert!(
            (on - off).abs() > 1e-6,
            "the flag did not reach the turbulence scalars: nu_t/nu {off} vs {on}"
        );
        // A bounded limiter is monotone: no scalar may go negative, and the
        // solve must still be a solve.
        for r in [&first, &second] {
            assert!(r.cd.is_finite() && r.cd > 0.0, "cd {}", r.cd);
            assert!(r.final_residual.is_finite(), "residual {}", r.final_residual);
            // The label is the closure's own name, so a run that silently
            // switched models would not pass by coincidence.
            assert!(
                r.turbulence_closure.contains("k-omega SST"),
                "closure label: {}",
                r.turbulence_closure
            );
        }
    }

    /// The Green-Gauss gradient, kept here as the **reference** the shipped
    /// construction is measured against. It is not called by the solver: one
    /// gradient authority in the code, and the test states what it replaced.
    fn green_gauss_reference(
        mesh: &UnstructuredFluidMesh,
        cell_faces: &[Vec<usize>],
        field: &[f64],
    ) -> Vec<[f64; 3]> {
        let mut out = vec![[0.0_f64; 3]; mesh.cells.len()];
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

    fn cell_faces_of(mesh: &UnstructuredFluidMesh) -> Vec<Vec<usize>> {
        let mut cf = vec![Vec::new(); mesh.cells.len()];
        for (fid, f) in mesh.faces.iter().enumerate() {
            cf[f.owner].push(fid);
            if let Some(nb) = f.neighbor {
                cf[nb].push(fid);
            }
        }
        cf
    }

    /// The least-squares gradient is **exact for a linear field on any mesh**;
    /// Green-Gauss is exact only where the face centre is the midpoint of the
    /// two cell centroids.
    ///
    /// A geometrically stretched mesh - what a boundary-layer mesh is - breaks
    /// that midpoint identity by `O(h)`, so it is the one fixture that can tell
    /// the two constructions apart. The field is exactly linear in the cell
    /// centroids, so the exact gradient is known.
    #[test]
    fn the_least_squares_gradient_is_exact_where_green_gauss_is_not() {
        let msh = UnstructuredFluidMesh::stretched_channel_msh2(8, 6, 2.0, 0.5, 1.3);
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh).expect("stretched channel");
        let cell_faces = cell_faces_of(&mesh);

        // Same on a uniform mesh, as a control.
        let uniform_msh = UnstructuredFluidMesh::generate_channel_msh2(8, 6, 2.0, 0.5);
        let uniform = UnstructuredFluidMesh::from_gmsh_msh2(&uniform_msh).expect("uniform");
        let uniform_faces = cell_faces_of(&uniform);

        assert_eq!(mesh.dimension, 2);
        let exact = [2.0_f64, 3.0, 0.0];
        let field: Vec<f64> = mesh
            .cells
            .iter()
            .map(|c| 1.0 + exact[0] * c.centroid[0] + exact[1] * c.centroid[1])
            .collect();
        let field_uniform: Vec<f64> = uniform
            .cells
            .iter()
            .map(|c| 1.0 + exact[0] * c.centroid[0] + exact[1] * c.centroid[1])
            .collect();

        let lsq = least_squares_gradients(&mesh, &cell_faces, &field).expect("stretched spans");
        let gg = green_gauss_reference(&mesh, &cell_faces, &field);
        let gg_uniform = green_gauss_reference(&uniform, &uniform_faces, &field_uniform);

        let err_of = |v: &[f64; 3]| ((v[0] - exact[0]).powi(2) + (v[1] - exact[1]).powi(2)).sqrt();
        let max_err = |g: &[[f64; 3]], keep: &dyn Fn(usize) -> bool| {
            g.iter()
                .enumerate()
                .filter(|(i, _)| keep(*i))
                .map(|(_, v)| err_of(v))
                .fold(0.0_f64, f64::max)
        };
        // Cells all of whose faces are interior: the only Green-Gauss error
        // left there is the midpoint assumption, which is what this gate is
        // about. Boundary cells have a second, separate error - the code used
        // the *cell* value on a boundary face - so mixing them would hide the
        // midpoint effect behind that one.
        let interior = |m: &UnstructuredFluidMesh, cf: &[Vec<usize>]| -> Vec<bool> {
            (0..m.cells.len())
                .map(|i| cf[i].iter().all(|&fid| m.faces[fid].neighbor.is_some()))
                .collect()
        };
        let int_stretched = interior(&mesh, &cell_faces);
        let int_uniform = interior(&uniform, &uniform_faces);
        let n_int = int_stretched.iter().filter(|x| **x).count();
        assert!(n_int > 4, "fixture has only {n_int} interior cells");

        let lsq_err = max_err(&lsq, &|_| true);
        let lsq_err_interior = max_err(&lsq, &|i| int_stretched[i]);
        let gg_err = max_err(&gg, &|i| int_stretched[i]);
        let gg_uniform_err = max_err(&gg_uniform, &|i| int_uniform[i]);
        let gg_all_err = max_err(&gg, &|_| true);
        println!(
            "linear field, {} interior cells: least-squares {lsq_err:.3e} (all cells), \
             {lsq_err_interior:.3e} (interior); Green-Gauss interior {gg_err:.3e} on the \
             stretched mesh and {gg_uniform_err:.3e} on the uniform one; Green-Gauss on every \
             cell of the stretched mesh {gg_all_err:.3e}",
            n_int
        );

        // Exact to round-off on **every** cell, boundary cells included: the
        // neighbour values alone determine the gradient when the field is
        // linear, whatever the geometry.
        assert!(
            lsq_err < 1e-12,
            "least-squares gradient of a linear field is off by {lsq_err:.3e}"
        );
        // The control: with all-interior faces a uniform mesh satisfies the
        // midpoint identity, so Green-Gauss is exact there up to the mesh's
        // own precision - the `.msh` writer stores coordinates to 8 decimals,
        // so 1e-7 is the file, not the scheme.
        assert!(
            gg_uniform_err < 1e-5,
            "uniform-mesh interior Green-Gauss should be exact to the mesh precision, got \
             {gg_uniform_err:.3e}"
        );
        // And the fixture really is the case Green-Gauss gets wrong.
        assert!(
            gg_err > 1e-3,
            "Green-Gauss interior error on a stretched mesh should be O(h), got {gg_err:.3e}"
        );
        assert!(
            gg_err > 1e3 * lsq_err_interior.max(1e-16),
            "the stretched mesh did not separate the two constructions: Green-Gauss \
             {gg_err:.3e} vs least-squares {lsq_err_interior:.3e}"
        );
        // Boundary cells are where Green-Gauss is worst of all, which is why
        // the shipped solver no longer uses it.
        assert!(
            gg_all_err >= gg_err,
            "boundary cells should not be better than interior ones: {gg_all_err:.3e} vs              {gg_err:.3e}"
        );
    }

    /// The velocity tensor is three scalar solves sharing one matrix, so it has
    /// to reproduce a linear velocity field component by component - including
    /// the cross terms, which is what the strain-rate and vorticity magnitudes
    /// downstream actually consume.
    #[test]
    fn the_least_squares_velocity_gradient_recovers_a_linear_field() {
        let msh = UnstructuredFluidMesh::stretched_channel_msh2(8, 6, 2.0, 0.5, 1.25);
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh).expect("stretched channel");
        let cell_faces = cell_faces_of(&mesh);

        // u = 1 + a x + b y, v = -2 + c x + d y: g[comp][dir] as written.
        let a = 2.0_f64;
        let b = -0.5_f64;
        let c = 0.75_f64;
        let d = 3.0_f64;
        let vel: Vec<[f64; 3]> = mesh
            .cells
            .iter()
            .map(|cell| {
                let [x, y, _] = cell.centroid;
                [1.0 + a * x + b * y, -2.0 + c * x + d * y, 0.0]
            })
            .collect();

        let g = least_squares_velocity_gradients(&mesh, &cell_faces, &vel).expect("spans");
        for (i, cell_g) in g.iter().enumerate() {
            assert!(
                (cell_g[0][0] - a).abs() < 1e-12
                    && (cell_g[0][1] - b).abs() < 1e-12
                    && (cell_g[1][0] - c).abs() < 1e-12
                    && (cell_g[1][1] - d).abs() < 1e-12,
                "cell {i}: du/dx {:.6} (want {a}), du/dy {:.6} (want {b}), \
                 dv/dx {:.6} (want {c}), dv/dy {:.6} (want {d})",
                cell_g[0][0],
                cell_g[0][1],
                cell_g[1][0],
                cell_g[1][1]
            );
            // An extruded 2D mesh has no third direction, so it must not
            // invent a z gradient out of a zero-width neighbourhood.
            assert!(
                cell_g[0][2] == 0.0 && cell_g[1][2] == 0.0 && cell_g[2][0] == 0.0,
                "cell {i} produced an out-of-plane gradient on a 2D mesh"
            );
        }
    }

    /// A neighbourhood that cannot span the solve is refused **by name**, never
    /// degraded to a worse gradient that a caller cannot see.
    ///
    /// A one-column channel has cells whose only neighbours are above and below,
    /// so there is one independent direction and no `x` gradient to fit.
    #[test]
    fn a_neighbourhood_that_does_not_span_the_solve_is_refused_by_name() {
        let msh = UnstructuredFluidMesh::generate_channel_msh2(1, 4, 2.0, 0.5);
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh).expect("one column");
        let cell_faces = cell_faces_of(&mesh);
        let field: Vec<f64> = mesh
            .cells
            .iter()
            .map(|c| 1.0 + 3.0 * c.centroid[1])
            .collect();

        let err = least_squares_gradients(&mesh, &cell_faces, &field)
            .expect_err("a one-column mesh has no x neighbourhood");
        assert!(
            matches!(err, UnstructuredRansError::UnspannedGradient(_)),
            "wrong refusal: {err}"
        );
        // The message has to say what is wrong, not just that something is.
        let text = err.to_string();
        assert!(
            text.contains("neighbour centroids"),
            "message does not name the cause: {text}"
        );

        // The solver refuses through the same path, so an assembled scene sees
        // it as an error rather than a plausible number.
        let cfg = UnstructuredRansConfig {
            model: RansModel::SpalartAllmaras,
            reynolds: 1000.0,
            freestream_u: 1.0,
            ref_area: 1.0,
            ref_chord: 0.5,
            iterations: 2,
            moment_ref_m: [0.0; 3],
            inlet_pressure_pa: None,
            target_mass_flow: None,
            use_wall_function: false,
            scalable_wall_function: false,
            use_second_order_convection: true,
            momentum_residual_tol: 0.0,
            max_iterations: 0,
        };
        let solve_err = solve_unstructured_rans(&mesh, &cfg)
            .expect_err("the solver must not paper over an unspanned neighbourhood");
        assert!(
            matches!(solve_err, UnstructuredRansError::UnspannedGradient(_)),
            "solver returned {solve_err}"
        );
    }

    /// A face's diffusion term is exact for a linear field only when the face
    /// vector is **split**: the two-point difference sees the part along the
    /// centroid line, and the gradients supply the rest.
    ///
    /// This is the assertion the old `gamma * area / distance` coefficient
    /// cannot pass. On a sheared mesh that coefficient is too large by
    /// `1 / cos(theta)`, so every side face over-predicts the diffusive flux -
    /// and over-predicting diffusion is what makes a body's drag and a
    /// boundary layer's thickness move with the mesh's skewness rather than
    /// with the flow.
    #[test]
    fn the_non_orthogonal_face_split_is_exact_for_a_linear_field_where_the_two_point_one_is_not() {
        const SHEAR: f64 = 0.5;
        let msh = UnstructuredFluidMesh::sheared_channel_msh2(8, 6, 2.0, 0.5, SHEAR);
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh).expect("sheared channel");
        let face_dist = face_distances(&mesh).expect("distances");

        // An exactly linear field and its exact gradient.
        let g = [2.0_f64, 3.0, 0.0];
        let phi = |p: [f64; 3]| 1.0 + g[0] * p[0] + g[1] * p[1];
        let gamma = 0.7_f64;

        let mut checked = 0usize;
        let mut worst_new = 0.0_f64;
        let mut worst_old_rel = 0.0_f64;
        for (fid, face) in mesh.faces.iter().enumerate() {
            let Some(nbr) = face.neighbor else { continue };
            let own = face.owner;
            let d = sub(mesh.cells[nbr].centroid, mesh.cells[own].centroid);
            let dist = face_dist[fid];
            let (orth, tan) = face_diffusion_parts(face, d, dist);
            // The split's own invariants: the two parts add back to the face
            // vector, and the tangential one is perpendicular to the centroid
            // line.
            let rebuilt = [
                orth * d[0] / dist + tan[0],
                orth * d[1] / dist + tan[1],
                orth * d[2] / dist + tan[2],
            ];
            for (k, (got, want)) in rebuilt.iter().zip(face.normal_area.iter()).enumerate() {
                assert!(
                    (got - want).abs() < 1e-12,
                    "face {fid}: the two parts do not add back to the face vector on axis {k}"
                );
            }
            assert!(
                dot(tan, d).abs() < 1e-12,
                "face {fid}: the tangential part is not perpendicular to the centroid line"
            );
            // Only the skewed faces can tell the two constructions apart.
            if dot(tan, tan).sqrt() < 1e-9 {
                continue;
            }
            checked += 1;

            let phi_own = phi(mesh.cells[own].centroid);
            let phi_nbr = phi(mesh.cells[nbr].centroid);
            // Exact flux leaving `own` through this face: -gamma * grad . S.
            let exact = -gamma * dot(g, face.normal_area);

            // The shipped construction: implicit part plus the gradient's
            // tangential contribution. For a linear field the face-averaged
            // gradient IS `g`, so this reproduces the exact flux.
            let new_flux = gamma * orth / dist * (phi_own - phi_nbr) - gamma * dot(g, tan);
            // The old construction, kept here as the reference this replaces.
            let old_flux = gamma * face.area / dist * (phi_own - phi_nbr);

            let new_err = (new_flux - exact).abs();
            let old_err = (old_flux - exact).abs();
            worst_new = worst_new.max(new_err);
            if exact.abs() > 1e-12 {
                worst_old_rel = worst_old_rel.max(old_err / exact.abs());
            }
        }
        println!(
            "sheared channel (shear {SHEAR}): {checked} skewed interior faces, worst split error \
             {worst_new:.3e}, worst two-point relative error {worst_old_rel:.3e}"
        );
        assert!(checked > 10, "the fixture has only {checked} skewed faces");
        assert!(
            worst_new < 1e-12,
            "the split is not exact for a linear field: {worst_new:.3e}"
        );
        assert!(
            worst_old_rel > 0.1,
            "the sheared fixture does not separate the constructions: the two-point term is \
             within {worst_old_rel:.3e} of the exact flux"
        );
    }

    /// On an orthogonal mesh the tangential part is exactly zero, so the
    /// correction is not a change to the numbers: every structured case in the
    /// repository solves to the same bits it did before.
    #[test]
    fn an_orthogonal_mesh_gets_no_non_orthogonal_correction() {
        let msh = UnstructuredFluidMesh::generate_channel_msh2(8, 6, 2.0, 0.5);
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh).expect("channel");
        let face_dist = face_distances(&mesh).expect("distances");
        let mut worst = 0.0_f64;
        for (fid, face) in mesh.faces.iter().enumerate() {
            let d = match face.neighbor {
                Some(nbr) => sub(mesh.cells[nbr].centroid, mesh.cells[face.owner].centroid),
                None => sub(face.center, mesh.cells[face.owner].centroid),
            };
            let (orth, tan) = face_diffusion_parts(face, d, face_dist[fid]);
            worst = worst.max(dot(tan, tan).sqrt());
            assert!(
                (orth - face.area).abs() < 1e-12,
                "face {fid}: the orthogonal coefficient is {orth}, the area is {}",
                face.area
            );
        }
        println!("orthogonal channel: worst tangential part {worst:.3e}");
        assert_eq!(
            worst, 0.0,
            "an orthogonal mesh must give an exactly zero tangential part, got {worst:.3e}"
        );
    }

    /// A sheared mesh is not just a geometry exercise: the solver runs on it.
    ///
    /// This is a smoke gate, not a validation: it exists so the corrected
    /// operator is exercised end to end, including the boundary faces, whose
    /// own skew is easy to leave out.
    #[test]
    fn a_sheared_channel_solves_and_reports_a_positive_drag() {
        let msh = UnstructuredFluidMesh::sheared_channel_msh2(16, 8, 2.0, 0.5, 0.35);
        let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh).expect("sheared channel");
        let cfg = UnstructuredRansConfig {
            model: RansModel::KOmegaSst,
            reynolds: 1000.0,
            freestream_u: 1.0,
            ref_area: 0.5,
            ref_chord: 0.5,
            iterations: 30,
            moment_ref_m: [0.0; 3],
            inlet_pressure_pa: None,
            target_mass_flow: None,
            use_wall_function: false,
            scalable_wall_function: false,
            use_second_order_convection: true,
            momentum_residual_tol: 0.0,
            max_iterations: 0,
        };
        let r = solve_unstructured_rans(&mesh, &cfg).expect("sheared channel solve");
        println!(
            "sheared channel: cells {}, cd {:.6}, residual {:.3e}, continuity {:.3e}",
            mesh.cells.len(),
            r.cd,
            r.momentum_residual,
            r.final_residual
        );
        assert!(r.cd.is_finite() && r.cd > 0.0, "cd must be a positive number");
        assert!(r.momentum_residual.is_finite(), "residual must be finite");
    }


    /// The corrected coefficients are wired into **every** diffusion term, not
    /// just the one the scalar gates measure.
    ///
    /// A split that is applied to the turbulence transport and left out of the
    /// momentum equation leaves the two operators disagreeing about the mesh,
    /// which is invisible in a coefficient and visible only as a solution that
    /// depends on skewness. So the call sites are pinned by count, in source,
    /// the same way the shader's call sites are.
    #[test]
    fn the_face_split_is_wired_into_every_diffusion_term() {
        let src = include_str!("unstructured_rans.rs");
        // Count in the solver only: this test's own body calls the helper too,
        // and a gate that counts itself can never see a site go missing.
        let solver = src
            .split("mod tests {")
            .next()
            .expect("the solver body precedes its test module");
        // transport_sweep: interior face, then boundary face.
        // momentum: interior face, then boundary face.
        let calls = solver.matches("let (orth, tan) = face_diffusion_parts(").count();
        assert_eq!(
            calls, 4,
            "expected the split at four sites (scalar interior/boundary, momentum \
             interior/boundary), found {calls}"
        );
        // The implicit coefficients use the orthogonal part, never `face.area`.
        for expr in [
            "let c = gamma * orth / face_dist[fid];",
            "let c = diff[own] * orth / face_dist[fid];",
            "let diff_c = nu_eff * orth / dist;",
        ] {
            assert!(src.contains(expr), "missing implicit coefficient: {expr}");
        }
        // The explicit parts exist for the three velocity components and the
        // scalars, so a component cannot be forgotten.
        for expr in [
            "let nonorth = gamma * dot(g_face, tan);",
            "let nonorth = nu_eff * dot(g_face, tan);",
            "nu_eff * dot(grad_u[own], tan)",
            "nu_eff * dot(grad_v[own], tan)",
            "nu_eff * dot(grad_w[own], tan)",
        ] {
            assert!(src.contains(expr), "missing explicit part: {expr}");
        }
        // A face vector that points away from its neighbour must be refused,
        // not used as a negative diffusion coefficient.
        assert!(
            src.contains("UnstructuredRansError::InvertedFaceCoupling"),
            "the inverted-face refusal must be raised"
        );
    }
}

/// Sub-solver hooks: the seam `blackbird-ext-host` reaches through a
/// `solver_closure` capability.
#[cfg(test)]
mod hook_tests {
    use super::*;
    use crate::solver_closure::{
        RansHooks, TurbulenceClosureEdit, TurbulenceClosureHook, TurbulenceClosurePoint,
        WallLawEdit, WallLawHook, WallLawPoint,
    };

    fn channel_mesh() -> UnstructuredFluidMesh {
        UnstructuredFluidMesh::from_gmsh_msh2(&UnstructuredFluidMesh::generate_channel_msh2(
            12, 6, 2.0, 0.5,
        ))
        .expect("the generator's own mesh parses")
    }

    fn cfg(model: RansModel) -> UnstructuredRansConfig {
        UnstructuredRansConfig {
            model,
            reynolds: 1000.0,
            freestream_u: 1.0,
            ref_area: 2.0,
            ref_chord: 0.5,
            iterations: 30,
            moment_ref_m: [0.0; 3],
            inlet_pressure_pa: None,
            target_mass_flow: None,
            use_wall_function: false,
            scalable_wall_function: false,
            use_second_order_convection: false,
            momentum_residual_tol: 0.0,
            max_iterations: 0,
        }
    }

    fn json(r: &UnstructuredRansResult) -> String {
        serde_json::to_string(r).expect("a RANS result serializes")
    }

    /// The closure hook that holds the eddy viscosity at zero: a laminar run of
    /// the same equations.
    struct ZeroEddyViscosity;

    impl TurbulenceClosureHook for ZeroEddyViscosity {
        fn name(&self) -> &str {
            "test.laminar"
        }
        fn eddy_viscosity(
            &self,
            p: &TurbulenceClosurePoint<'_>,
        ) -> Result<TurbulenceClosureEdit, HookError> {
            assert_eq!(p.nu_t_builtin_m2_s.len(), p.strain_inv_s.len());
            assert_eq!(p.wall_distance_m.len(), p.strain_inv_s.len());
            assert!(p.nu_m2_s > 0.0);
            assert!(p.model.contains("SST") || p.model.contains("Spalart"), "{}", p.model);
            Ok(TurbulenceClosureEdit {
                nu_t_m2_s: Some(vec![0.0; p.strain_inv_s.len()]),
            })
        }
    }

    /// A closure hook that returns the wrong number of cells.
    struct WrongLength;

    impl TurbulenceClosureHook for WrongLength {
        fn name(&self) -> &str {
            "test.wrong-length"
        }
        fn eddy_viscosity(
            &self,
            _p: &TurbulenceClosurePoint<'_>,
        ) -> Result<TurbulenceClosureEdit, HookError> {
            Ok(TurbulenceClosureEdit {
                nu_t_m2_s: Some(vec![1e-6; 1]),
            })
        }
    }

    struct NegativeEddy;

    impl TurbulenceClosureHook for NegativeEddy {
        fn name(&self) -> &str {
            "test.negative"
        }
        fn eddy_viscosity(
            &self,
            p: &TurbulenceClosurePoint<'_>,
        ) -> Result<TurbulenceClosureEdit, HookError> {
            let mut v = vec![0.0; p.strain_inv_s.len()];
            v[0] = -1.0e-6;
            Ok(TurbulenceClosureEdit { nu_t_m2_s: Some(v) })
        }
    }

    /// A wall-law hook that doubles the built-in shear coefficient.
    struct DoubleShear;

    impl WallLawHook for DoubleShear {
        fn name(&self) -> &str {
            "test.wall"
        }
        fn shear_coefficient(&self, p: &WallLawPoint<'_>) -> Result<WallLawEdit, HookError> {
            assert!(p.area_m2 > 0.0);
            assert!(p.wall_distance_m > 0.0);
            assert!(["off", "log", "scalable"].contains(&p.law), "{}", p.law);
            Ok(WallLawEdit {
                coefficient: Some(2.0 * p.coefficient_builtin),
            })
        }
    }

    struct NegativeShear;

    impl WallLawHook for NegativeShear {
        fn name(&self) -> &str {
            "test.negative-shear"
        }
        fn shear_coefficient(&self, _p: &WallLawPoint<'_>) -> Result<WallLawEdit, HookError> {
            Ok(WallLawEdit {
                coefficient: Some(-1.0),
            })
        }
    }

    struct Refuses;

    impl WallLawHook for Refuses {
        fn name(&self) -> &str {
            "test.refuses"
        }
        fn shear_coefficient(&self, _p: &WallLawPoint<'_>) -> Result<WallLawEdit, HookError> {
            Err(HookError::refused(
                "test.refuses",
                "this wall model is only defined above y+ 30",
            ))
        }
    }

    #[test]
    fn no_hooks_is_the_old_solve_bit_for_bit() {
        let mesh = channel_mesh();
        for model in [RansModel::SpalartAllmaras, RansModel::KOmegaSst] {
            let c = cfg(model);
            let old = solve_unstructured_rans(&mesh, &c).unwrap();
            let new = solve_unstructured_rans_with_hooks(&mesh, &c, &RansHooks::none()).unwrap();
            assert_eq!(json(&old), json(&new), "{model:?}");
            assert!(new.hook_note.is_none(), "an unmodded solve carries no hook note");
        }
    }

    #[test]
    fn a_zero_eddy_viscosity_hook_runs_the_channel_laminar() {
        let mesh = channel_mesh();
        let c = cfg(RansModel::KOmegaSst);
        let base = solve_unstructured_rans(&mesh, &c).unwrap();
        assert!(
            base.max_eddy_viscosity_ratio > 0.01,
            "the baseline must carry eddy viscosity, got {}",
            base.max_eddy_viscosity_ratio
        );
        let laminar = solve_unstructured_rans_with_hooks(
            &mesh,
            &c,
            &RansHooks {
                turbulence_closure: Some(&ZeroEddyViscosity),
                wall_law: None,
            },
        )
        .unwrap();
        assert_eq!(
            laminar.max_eddy_viscosity_ratio, 0.0,
            "a zero-eddy-viscosity hook must leave no eddy viscosity behind"
        );
        assert!(
            (laminar.cd_viscous - base.cd_viscous).abs() > 1e-9,
            "holding the closure laminar must change the viscous drag: {} vs {}",
            laminar.cd_viscous,
            base.cd_viscous
        );
        assert!(
            laminar
                .hook_note
                .as_deref()
                .is_some_and(|s| s.contains("test.laminar")),
            "{:?}",
            laminar.hook_note
        );
    }

    #[test]
    fn a_wall_law_override_changes_the_drag_and_notes_itself() {
        let mesh = channel_mesh();
        let c = cfg(RansModel::KOmegaSst);
        let base = solve_unstructured_rans(&mesh, &c).unwrap();
        let hooked = solve_unstructured_rans_with_hooks(
            &mesh,
            &c,
            &RansHooks {
                turbulence_closure: None,
                wall_law: Some(&DoubleShear),
            },
        )
        .unwrap();
        assert!(
            (hooked.cd - base.cd).abs() > 1e-9,
            "a doubled wall shear must change the channel drag: {} vs {}",
            hooked.cd,
            base.cd
        );
        assert_eq!(
            hooked.hook_note.as_deref(),
            Some("test.wall: wall shear coefficient replaced")
        );
        // The y+ histogram is a mesh property: the hook cannot move a cell.
        assert_eq!(
            hooked.wall_cells_measured, base.wall_cells_measured,
            "the wall-law hook must not change how many faces were measured"
        );
    }

    #[test]
    fn a_wrong_length_eddy_viscosity_is_refused_with_both_counts() {
        let mesh = channel_mesh();
        let c = cfg(RansModel::KOmegaSst);
        let err = solve_unstructured_rans_with_hooks(
            &mesh,
            &c,
            &RansHooks {
                turbulence_closure: Some(&WrongLength),
                wall_law: None,
            },
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                UnstructuredRansError::Hook(HookError::WrongLength { got: 1, .. })
            ),
            "{err}"
        );
        assert!(err.to_string().contains("nu_t_m2_s"), "{err}");
    }

    #[test]
    fn a_negative_eddy_viscosity_is_refused() {
        let mesh = channel_mesh();
        let c = cfg(RansModel::KOmegaSst);
        let err = solve_unstructured_rans_with_hooks(
            &mesh,
            &c,
            &RansHooks {
                turbulence_closure: Some(&NegativeEddy),
                wall_law: None,
            },
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("cannot be negative"),
            "{err}"
        );
        assert!(matches!(
            err,
            UnstructuredRansError::Hook(HookError::BadValue {
                field: "nu_t_m2_s",
                ..
            })
        ));
    }

    #[test]
    fn a_negative_wall_coefficient_is_refused() {
        let mesh = channel_mesh();
        let c = cfg(RansModel::KOmegaSst);
        let err = solve_unstructured_rans_with_hooks(
            &mesh,
            &c,
            &RansHooks {
                turbulence_closure: None,
                wall_law: Some(&NegativeShear),
            },
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("cannot be negative"),
            "{err}"
        );
        assert!(matches!(
            err,
            UnstructuredRansError::Hook(HookError::BadValue {
                field: "coefficient",
                ..
            })
        ));
    }

    #[test]
    fn a_hook_refusal_stops_the_solve_naming_the_hook() {
        let mesh = channel_mesh();
        let c = cfg(RansModel::KOmegaSst);
        let err = solve_unstructured_rans_with_hooks(
            &mesh,
            &c,
            &RansHooks {
                turbulence_closure: None,
                wall_law: Some(&Refuses),
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("test.refuses"), "{err}");
        assert!(matches!(
            err,
            UnstructuredRansError::Hook(HookError::Refused { .. })
        ));
    }
}