//! Native voxel-to-Tet4 volume meshing of a validated CAD surface.
//!
//! This replaces the need for an external Gmsh run on the CAD path: a
//! watertight surface mesh is voxelised on a regular lattice, each voxel
//! whose centre lies inside the surface becomes a cube, and each cube is
//! split into six Tet4 elements (Kuhn decomposition around a body
//! diagonal). No external process is spawned.

use std::collections::HashMap;
use std::path::Path;

use blackbird_cad::{CadError, CadUnits, ValidatedMesh};

use crate::mesh::{ElementKind, ElementRecord, MeshError, StructMesh};

/// Maximum number of lattice voxels [`generate_volume_mesh`] will scan.
/// Above this the caller should increase `h`.
const MAX_VOXEL_COUNT: usize = 2_000_000;

/// Cube corner offsets in `(dx, dy, dz)` order:
/// `a, b, c, d, e, f, g, hh` as `(0,0,0), (1,0,0), (0,1,0), (1,1,0),
/// (0,0,1), (1,0,1), (0,1,1), (1,1,1)`.
const CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0], // a
    [1, 0, 0], // b
    [0, 1, 0], // c
    [1, 1, 0], // d
    [0, 0, 1], // e
    [1, 0, 1], // f
    [0, 1, 1], // g
    [1, 1, 1], // hh
];

/// The six Kuhn tetrahedra around the body diagonal `a`–`hh`, as corner
/// indices into [`CORNERS`]: `(a,b,d,hh)`, `(a,d,c,hh)`, `(a,c,g,hh)`,
/// `(a,g,e,hh)`, `(a,e,f,hh)`, `(a,f,b,hh)`. Every tet has positive
/// signed volume (`det > 0`) under the `validate()` convention
/// `dot(cross(b - a, c - a), d - a)` for a tet `(a, b, c, d)`.
const TETS: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 3, 2, 7],
    [0, 2, 6, 7],
    [0, 6, 4, 7],
    [0, 4, 5, 7],
    [0, 5, 1, 7],
];

type Vec3 = [f64; 3];

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Returns (or creates) the node id for lattice point `(i, j, k)` whose
/// coordinates are `origin + index * h` per axis.
fn lattice_node(
    node_ids: &mut HashMap<(usize, usize, usize), usize>,
    nodes: &mut Vec<Vec3>,
    origin: Vec3,
    h: f64,
    lattice: (usize, usize, usize),
) -> usize {
    if let Some(&id) = node_ids.get(&lattice) {
        return id;
    }
    let id = nodes.len();
    nodes.push([
        origin[0] + lattice.0 as f64 * h,
        origin[1] + lattice.1 as f64 * h,
        origin[2] + lattice.2 as f64 * h,
    ]);
    node_ids.insert(lattice, id);
    id
}

/// Generates a Tet4 volume mesh from a validated CAD surface mesh.
///
/// # Assumptions
///
/// * The input is watertight and `report.valid_for_solver` (enforced:
///   a surface that is not valid for the solver is rejected). The
///   inside/outside test relies on a closed surface.
/// * A voxel is inside iff its centre is inside the surface, tested by
///   counting crossings of a ray in `+X` (with a deterministic tiny tilt
///   per voxel, to avoid edge/vertex degeneracies): odd crossings mean
///   inside. This assumes a watertight input, so parity is well defined.
/// * Boundary accuracy is staircase-shaped with error of order `h`: the
///   volume mesh is the union of whole inside voxels and does not conform
///   to the curved surface, so its volume differs from the enclosed
///   volume by roughly a boundary layer of thickness ~`h`.
///
/// Each inside voxel becomes six Tet4 elements (Kuhn split around a body
/// diagonal) tagged `physical_tag = Some("volume")`. The finished mesh
/// is run through [`StructMesh::validate`]; any validation failure is
/// returned as [`MeshError::InvalidMesh`].
pub fn generate_volume_mesh(surface: &ValidatedMesh, h: f64) -> Result<StructMesh, MeshError> {
    if !h.is_finite() || h <= 0.0 {
        return Err(MeshError::InvalidMesh(format!(
            "volume mesh spacing h must be finite and > 0, got {h}"
        )));
    }
    if !surface.report.valid_for_solver {
        return Err(MeshError::InvalidMesh(
            "CAD surface mesh is not valid_for_solver; volume meshing requires a \
             watertight, validated surface"
                .to_string(),
        ));
    }
    if surface.vertices_m.is_empty() {
        return Err(MeshError::InvalidMesh(
            "CAD surface mesh has no vertices; cannot generate a volume mesh".to_string(),
        ));
    }
    if surface.triangles.is_empty() {
        return Err(MeshError::InvalidMesh(
            "CAD surface mesh has no triangles; cannot generate a volume mesh".to_string(),
        ));
    }

    // Bounding box over the surface vertices.
    let mut bbox_min = [f64::INFINITY; 3];
    let mut bbox_max = [f64::NEG_INFINITY; 3];
    for vertex in &surface.vertices_m {
        for axis in 0..3 {
            if !vertex[axis].is_finite() {
                return Err(MeshError::InvalidMesh(format!(
                    "CAD surface vertex {vertex:?} has a non-finite coordinate"
                )));
            }
            bbox_min[axis] = bbox_min[axis].min(vertex[axis]);
            bbox_max[axis] = bbox_max[axis].max(vertex[axis]);
        }
    }

    // Pre-resolve triangle corners and edges once; the inside test below
    // revisits every triangle for every voxel centre.
    let mut tri_origins: Vec<Vec3> = Vec::with_capacity(surface.triangles.len());
    let mut tri_edge1: Vec<Vec3> = Vec::with_capacity(surface.triangles.len());
    let mut tri_edge2: Vec<Vec3> = Vec::with_capacity(surface.triangles.len());
    for triangle in &surface.triangles {
        let mut corners = [[0.0; 3]; 3];
        for (slot, &vertex_index) in triangle.iter().enumerate() {
            let Some(&vertex) = surface.vertices_m.get(vertex_index) else {
                return Err(MeshError::InvalidMesh(format!(
                    "CAD surface triangle {triangle:?} references vertex {vertex_index} \
                     outside 0..{}",
                    surface.vertices_m.len()
                )));
            };
            corners[slot] = vertex;
        }
        tri_origins.push(corners[0]);
        tri_edge1.push(sub(corners[1], corners[0]));
        tri_edge2.push(sub(corners[2], corners[0]));
    }

    // Lattice over the bounding box padded by h on every side, so the
    // surface lies strictly inside the lattice.
    let origin = [bbox_min[0] - h, bbox_min[1] - h, bbox_min[2] - h];
    let mut n = [0usize; 3];
    for axis in 0..3 {
        let padded_span = (bbox_max[axis] - bbox_min[axis]) + 2.0 * h;
        let count = (padded_span / h).ceil();
        // Any single axis above the cap already busts the voxel budget
        // (the other axes contribute a factor of at least 1).
        if !count.is_finite() || count > MAX_VOXEL_COUNT as f64 {
            return Err(voxel_cap_error(padded_span, h, axis, count));
        }
        n[axis] = (count as usize).max(1);
    }
    let mut voxel_count = 1usize;
    for &count in &n {
        voxel_count = voxel_count.checked_mul(count).ok_or_else(|| {
            MeshError::InvalidMesh(format!(
                "volume mesh grid {n:?} exceeds the {MAX_VOXEL_COUNT}-voxel limit; \
                 increase h (currently {h})"
            ))
        })?;
    }
    if voxel_count > MAX_VOXEL_COUNT {
        return Err(MeshError::InvalidMesh(format!(
            "volume mesh grid {}x{}x{} = {voxel_count} voxels exceeds the \
             {MAX_VOXEL_COUNT}-voxel limit at h = {h}; increase h and retry",
            n[0], n[1], n[2]
        )));
    }

    let mut nodes: Vec<Vec3> = Vec::new();
    let mut node_ids: HashMap<(usize, usize, usize), usize> = HashMap::new();
    let mut elements: Vec<ElementRecord> = Vec::new();

    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let center = [
                    origin[0] + (i as f64 + 0.5) * h,
                    origin[1] + (j as f64 + 0.5) * h,
                    origin[2] + (k as f64 + 0.5) * h,
                ];
                // Deterministic tiny tilt so the ray does not run exactly
                // along edges/vertices shared by neighbouring triangles.
                let raw_dir = [
                    1.0,
                    1e-7 * (12.9898 * i as f64).sin(),
                    1e-7 * (78.233 * j as f64).cos(),
                ];
                let len =
                    (raw_dir[0] * raw_dir[0] + raw_dir[1] * raw_dir[1] + raw_dir[2] * raw_dir[2])
                        .sqrt();
                let dir = [raw_dir[0] / len, raw_dir[1] / len, raw_dir[2] / len];

                if !ray_crosses_odd_times(center, dir, &tri_origins, &tri_edge1, &tri_edge2) {
                    continue;
                }

                let corner_nodes: [usize; 8] = CORNERS.map(|offset| {
                    lattice_node(
                        &mut node_ids,
                        &mut nodes,
                        origin,
                        h,
                        (i + offset[0], j + offset[1], k + offset[2]),
                    )
                });
                for tet in TETS {
                    let id = elements.len();
                    elements.push(ElementRecord {
                        id,
                        kind: ElementKind::Tet4,
                        nodes: tet.iter().map(|&corner| corner_nodes[corner]).collect(),
                        physical_tag: Some("volume".to_string()),
                    });
                }
            }
        }
    }

    let mesh = StructMesh {
        nodes,
        elements,
        node_sets: HashMap::new(),
        element_sets: HashMap::new(),
    };
    let report = mesh.validate();
    if !report.valid {
        return Err(MeshError::InvalidMesh(report.errors.join("; ")));
    }
    Ok(mesh)
}

/// Loads a CAD surface file (units explicit, never guessed), validates
/// it, and generates a Tet4 volume mesh of spacing `h` from it. This is
/// the file-based convenience wrapper around [`generate_volume_mesh`];
/// I/O failures map to [`MeshError::Io`], other CAD errors to
/// [`MeshError::InvalidMesh`] with the CAD error's [`Display`] text.
pub fn generate_volume_mesh_from_file(
    path: &Path,
    units: CadUnits,
    h: f64,
) -> Result<StructMesh, MeshError> {
    let validated =
        blackbird_cad::load_and_validate_mesh(path, units).map_err(|err| match err {
            CadError::Io {
                path: cad_path,
                source,
            } => MeshError::Io {
                path: cad_path,
                source,
            },
            other => MeshError::InvalidMesh(other.to_string()),
        })?;
    generate_volume_mesh(&validated, h)
}

/// Error for a lattice axis that by itself busts the voxel budget,
/// with guidance on the spacing that would fit.
fn voxel_cap_error(padded_span: f64, h: f64, axis: usize, count: f64) -> MeshError {
    MeshError::InvalidMesh(format!(
        "volume mesh grid needs {count:.0} voxels along axis {axis} \
         (padded span {padded_span} at h = {h}), exceeding the \
         {MAX_VOXEL_COUNT}-voxel limit; increase h so that \
         ceil(span / h) per axis multiplies to at most {MAX_VOXEL_COUNT} \
         and retry"
    ))
}

/// Möller–Trumbore parity test: counts triangles crossed by the ray
/// `origin + t * dir` with `t > 1e-12`; inside iff the count is odd.
/// Assumes `tri_edge1`/`tri_edge2`/`tri_origins` are parallel arrays.
fn ray_crosses_odd_times(
    origin: Vec3,
    dir: Vec3,
    tri_origins: &[Vec3],
    tri_edge1: &[Vec3],
    tri_edge2: &[Vec3],
) -> bool {
    let mut crossings = 0usize;
    for index in 0..tri_origins.len() {
        let edge1 = tri_edge1[index];
        let edge2 = tri_edge2[index];
        let pvec = cross(dir, edge2);
        let det = dot(edge1, pvec);
        if det.abs() < 1e-14 {
            continue;
        }
        let inv_det = 1.0 / det;
        let tvec = sub(origin, tri_origins[index]);
        let u = dot(tvec, pvec) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let qvec = cross(tvec, edge1);
        let v = dot(dir, qvec) * inv_det;
        if !(0.0..=1.0).contains(&v) || u + v > 1.0 {
            continue;
        }
        let t = dot(edge2, qvec) * inv_det;
        if t > 1e-12 {
            crossings += 1;
        }
    }
    crossings % 2 == 1
}
