//! Job 4 mesh ingestion helpers (original clean-room code).
//! STL reading reverts to the workspace `stl_io` crate (same reader the
//! CAD crate uses); geometry transforms are plain affine maps.
//!
//! The voxelizer in [`crate::external_lbm`] decides inside/outside by ray
//! parity, so it needs a *closed* mesh: every undirected edge shared by
//! exactly two triangles, both traversing it in opposite directions. The
//! analytic generators below are closed by construction, and
//! [`mesh_quality`] is the check that proves it (used by the tests and by
//! the CLI report).

use std::collections::HashMap;
use std::path::Path;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum MeshError {
    #[error("cannot read mesh file {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("not a readable STL file: {0}")]
    Parse(String),
    #[error("mesh has no triangles")]
    Empty,
    #[error("`{what}` = {value} is below the minimum {min} needed for a closed mesh")]
    BadResolution {
        what: &'static str,
        value: usize,
        min: usize,
    },
    #[error("`{what}` = {value} must be positive and finite")]
    BadExtent { what: &'static str, value: f64 },
}

/// Translate every vertex by `(dx, dy, dz)`.
pub fn translate_mesh(positions: &mut [[f64; 3]], dx: f64, dy: f64, dz: f64) {
    for p in positions.iter_mut() {
        p[0] += dx;
        p[1] += dy;
        p[2] += dz;
    }
}

/// Scale every vertex about the origin by `s` (uniform).
pub fn scale_mesh(positions: &mut [[f64; 3]], s: f64) {
    for p in positions.iter_mut() {
        p[0] *= s;
        p[1] *= s;
        p[2] *= s;
    }
}

/// Rotate every vertex about the z axis through `center` by `angle_rad`.
pub fn rotate_mesh_z(positions: &mut [[f64; 3]], center: [f64; 3], angle_rad: f64) {
    let (c, s) = (angle_rad.cos(), angle_rad.sin());
    for p in positions.iter_mut() {
        let dx = p[0] - center[0];
        let dy = p[1] - center[1];
        p[0] = center[0] + dx * c - dy * s;
        p[1] = center[1] + dx * s + dy * c;
    }
}

/// Indexed triangle mesh read from an STL file: (vertex positions, triangles).
pub type StlMesh = (Vec<[f64; 3]>, Vec<[usize; 3]>);

/// Signed volume enclosed by an indexed triangle mesh (divergence theorem).
/// Positive means the triangles wind counter-clockwise seen from outside, i.e.
/// the face normals point away from the interior. The triangle-soup form used
/// by the marching-cubes surface lives in
/// [`crate::job7_geometry::mesh_signed_volume`]; this one takes the
/// positions/triangles pair the voxelizer consumes.
pub fn mesh_signed_volume(positions: &[[f64; 3]], triangles: &[[usize; 3]]) -> f64 {
    let mut vol = 0.0_f64;
    for t in triangles {
        let a = positions[t[0]];
        let b = positions[t[1]];
        let c = positions[t[2]];
        vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))
            / 6.0;
    }
    vol
}

/// Topological report on a triangle mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MeshQuality {
    /// Undirected edges used by exactly one triangle: the mesh is open here.
    pub boundary_edges: usize,
    /// Undirected edges used by more than two triangles.
    pub non_manifold_edges: usize,
    /// Directed edges traversed twice in the same direction, which means two
    /// neighbouring faces disagree about which side is outside.
    pub inconsistent_edges: usize,
    /// Triangles with zero area (a repeated vertex, or three points on a line).
    pub degenerate_triangles: usize,
}

impl MeshQuality {
    /// Closed manifold with consistent winding: the ray-parity voxelizer and
    /// a normals-based renderer both get a well-defined inside.
    pub fn is_closed_and_oriented(&self) -> bool {
        self.boundary_edges == 0
            && self.non_manifold_edges == 0
            && self.inconsistent_edges == 0
            && self.degenerate_triangles == 0
    }
}

/// Measures [`MeshQuality`] for a triangle mesh.
pub fn mesh_quality(positions: &[[f64; 3]], triangles: &[[usize; 3]]) -> MeshQuality {
    let mut undirected: HashMap<(usize, usize), usize> = HashMap::new();
    let mut directed: HashMap<(usize, usize), usize> = HashMap::new();
    let mut degenerate = 0usize;
    for t in triangles {
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            degenerate += 1;
            continue;
        }
        if t.iter().any(|&i| i >= positions.len()) {
            degenerate += 1;
            continue;
        }
        let a = positions[t[0]];
        let b = positions[t[1]];
        let c = positions[t[2]];
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        if (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() < 1e-14 {
            degenerate += 1;
            continue;
        }
        for k in 0..3 {
            let from = t[k];
            let to = t[(k + 1) % 3];
            *undirected.entry((from.min(to), from.max(to))).or_insert(0) += 1;
            *directed.entry((from, to)).or_insert(0) += 1;
        }
    }
    MeshQuality {
        boundary_edges: undirected.values().filter(|&&c| c == 1).count(),
        non_manifold_edges: undirected.values().filter(|&&c| c > 2).count(),
        inconsistent_edges: directed.values().filter(|&&c| c > 1).count(),
        degenerate_triangles: degenerate,
    }
}

/// Load a binary or ASCII STL file into indexed positions/triangles.
/// Vertex welding is by exact coordinate match (STL stores per-face
/// vertices); welding keeps the voxelizer ray test fast. `-0.0` is folded
/// onto `+0.0` first, because plenty of exporters write `-0.000000` and a
/// bit-exact key would otherwise split every such vertex in two and make an
/// otherwise closed mesh look open.
pub fn load_stl(path: &Path) -> Result<StlMesh, MeshError> {
    let raw = std::fs::read(path).map_err(|source| MeshError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut reader = std::io::Cursor::new(&raw[..]);
    let stl = stl_io::read_stl(&mut reader)
        .map_err(|e| MeshError::Parse(format!("{}: {e}", path.display())))?;
    let mut positions: Vec<[f64; 3]> = Vec::with_capacity(stl.vertices.len());
    let mut index_of: HashMap<(u64, u64, u64), usize> = HashMap::new();
    let mut triangles: Vec<[usize; 3]> = Vec::with_capacity(stl.faces.len());
    let key = |v: [f32; 3]| {
        let norm = |x: f32| if x == 0.0 { 0.0_f32 } else { x };
        (
            norm(v[0]).to_bits() as u64,
            norm(v[1]).to_bits() as u64,
            norm(v[2]).to_bits() as u64,
        )
    };
    for face in &stl.faces {
        let mut tri = [0usize; 3];
        for (i, vi) in face.vertices.iter().enumerate() {
            let v_raw = stl.vertices[*vi];
            let v: [f32; 3] = [v_raw[0], v_raw[1], v_raw[2]];
            let k = key(v);
            let idx = *index_of.entry(k).or_insert_with(|| {
                let norm = |x: f32| if x == 0.0 { 0.0_f32 } else { x };
                positions.push([norm(v[0]) as f64, norm(v[1]) as f64, norm(v[2]) as f64]);
                positions.len() - 1
            });
            tri[i] = idx;
        }
        triangles.push(tri);
    }
    if triangles.is_empty() {
        return Err(MeshError::Empty);
    }
    Ok((positions, triangles))
}

/// Analytic UV sphere (radius `r`, centre `c`) as an indexed triangle mesh.
/// `n_lat` bands from pole to pole, `n_lon` around the equator.
///
/// The two poles are single vertices (not a duplicated ring), and the winding
/// is outward, so the result is a closed oriented manifold and
/// `mesh_signed_volume` is `+4/3 pi r^3` up to the polygonal approximation.
pub fn sphere_mesh(
    center: [f64; 3],
    r: f64,
    n_lat: usize,
    n_lon: usize,
) -> Result<StlMesh, MeshError> {
    if !r.is_finite() || r <= 0.0 {
        return Err(MeshError::BadExtent {
            what: "sphere radius",
            value: r,
        });
    }
    if n_lat < 2 {
        return Err(MeshError::BadResolution {
            what: "n_lat",
            value: n_lat,
            min: 2,
        });
    }
    if n_lon < 3 {
        return Err(MeshError::BadResolution {
            what: "n_lon",
            value: n_lon,
            min: 3,
        });
    }
    let mut pos: Vec<[f64; 3]> = Vec::with_capacity(2 + (n_lat - 1) * n_lon);
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(2 * n_lon * (n_lat - 1));
    let north = pos.len();
    pos.push([center[0], center[1] + r, center[2]]);
    for i in 1..n_lat {
        let phi = std::f64::consts::PI * (i as f64) / (n_lat as f64);
        let (sp, cp) = (phi.sin(), phi.cos());
        for j in 0..n_lon {
            let th = 2.0 * std::f64::consts::PI * (j as f64) / (n_lon as f64);
            pos.push([
                center[0] + r * sp * th.cos(),
                center[1] + r * cp,
                center[2] + r * sp * th.sin(),
            ]);
        }
    }
    let south = pos.len();
    pos.push([center[0], center[1] - r, center[2]]);
    // Ring `i` (1..=n_lat-1) starts right after the north pole.
    let ring = |i: usize, j: usize| 1 + (i - 1) * n_lon + (j % n_lon);
    // North cap: [pole, ring[1], ring[0]] winds outwards (+y at the pole).
    for j in 0..n_lon {
        tris.push([north, ring(1, j + 1), ring(1, j)]);
    }
    // Bands: quad u_j -> u_{j+1} -> l_{j+1} -> l_j, split on the u_j -> l_{j+1}
    // diagonal.
    for i in 1..n_lat - 1 {
        for j in 0..n_lon {
            let u0 = ring(i, j);
            let u1 = ring(i, j + 1);
            let l0 = ring(i + 1, j);
            let l1 = ring(i + 1, j + 1);
            tris.push([u0, u1, l1]);
            tris.push([u0, l1, l0]);
        }
    }
    // South cap: the opposite cycle order keeps the normal pointing -y.
    for j in 0..n_lon {
        tris.push([south, ring(n_lat - 1, j), ring(n_lat - 1, j + 1)]);
    }
    Ok((pos, tris))
}

/// Analytic finite cylinder along z (radius `r`, half-height `hh`, centre
/// `c`) with capped ends, as an indexed triangle mesh. Closed and outwardly
/// wound, like [`sphere_mesh`].
pub fn cylinder_mesh_z(
    center: [f64; 3],
    r: f64,
    hh: f64,
    n_side: usize,
) -> Result<StlMesh, MeshError> {
    if !r.is_finite() || r <= 0.0 {
        return Err(MeshError::BadExtent {
            what: "cylinder radius",
            value: r,
        });
    }
    if !hh.is_finite() || hh <= 0.0 {
        return Err(MeshError::BadExtent {
            what: "cylinder half-height",
            value: hh,
        });
    }
    if n_side < 3 {
        return Err(MeshError::BadResolution {
            what: "n_side",
            value: n_side,
            min: 3,
        });
    }
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for k in 0..n_side {
        let th = 2.0 * std::f64::consts::PI * (k as f64) / (n_side as f64);
        let (ct, st) = (th.cos(), th.sin());
        pos.push([center[0] + r * ct, center[1] + r * st, center[2] - hh]);
        pos.push([center[0] + r * ct, center[1] + r * st, center[2] + hh]);
    }
    for k in 0..n_side {
        let a = 2 * k;
        let b = 2 * ((k + 1) % n_side);
        tris.push([a, b, a + 1]);
        tris.push([b, b + 1, a + 1]);
    }
    let bot = pos.len();
    pos.push([center[0], center[1], center[2] - hh]);
    let top = pos.len();
    pos.push([center[0], center[1], center[2] + hh]);
    for k in 0..n_side {
        let a = 2 * k;
        let b = 2 * ((k + 1) % n_side);
        tris.push([bot, b, a]);
        tris.push([top, a + 1, b + 1]);
    }
    Ok((pos, tris))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translate_scale_rotate_round_trip() {
        let mut pos = vec![[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0]];
        translate_mesh(&mut pos, 10.0, -2.0, 0.25);
        assert!((pos[0][0] - 11.0).abs() < 1e-12);
        assert!((pos[0][2] - 3.25).abs() < 1e-12);
        scale_mesh(&mut pos, 2.0);
        assert!((pos[0][0] - 22.0).abs() < 1e-12);
        let orig = pos.clone();
        rotate_mesh_z(&mut pos, [0.0, 0.0, 0.0], std::f64::consts::PI / 2.0);
        rotate_mesh_z(&mut pos, [0.0, 0.0, 0.0], -std::f64::consts::PI / 2.0);
        for (a, b) in pos.iter().zip(orig.iter()) {
            for i in 0..3 {
                assert!((a[i] - b[i]).abs() < 1e-9, "{a:?} vs {b:?}");
            }
        }
    }

    /// The generators must produce a closed, consistently oriented manifold
    /// with the volume the analytic shape has. A pole ring of duplicate
    /// vertices leaves 4*n_lon boundary edges, and the previous triangle order
    /// gave an inward normal (negative signed volume), both of which this
    /// catches.
    #[test]
    fn analytic_shapes_are_closed_oriented_and_have_the_analytic_volume() {
        let mut sphere_ratios: Vec<f64> = Vec::new();
        for (n_lat, n_lon) in [(2usize, 3usize), (12, 16), (20, 28), (24, 32)] {
            let r = 0.08_f64;
            let (pos, tris) =
                sphere_mesh([0.35, 0.5, 0.5], r, n_lat, n_lon).expect("sphere");
            let q = mesh_quality(&pos, &tris);
            assert!(
                q.is_closed_and_oriented(),
                "sphere {n_lat}x{n_lon} is not a closed oriented mesh: {q:?}"
            );
            assert_eq!(pos.len(), 2 + (n_lat - 1) * n_lon, "poles are shared");
            assert_eq!(tris.len(), 2 * n_lon * (n_lat - 1));
            // Every vertex sits on the sphere.
            for p in &pos {
                let d = (p[0] - 0.35).powi(2) + (p[1] - 0.5).powi(2) + (p[2] - 0.5).powi(2);
                assert!((d.sqrt() - r).abs() < 1e-12, "vertex off the sphere: {d}");
            }
            let vol = mesh_signed_volume(&pos, &tris);
            let exact = 4.0 / 3.0 * std::f64::consts::PI * r * r * r;
            assert!(
                vol > 0.0,
                "signed volume {vol} is negative: normals point inward"
            );
            // An inscribed polyhedron is smaller than the sphere, and refining
            // the latitude/longitude count must close the gap monotonically.
            assert!(vol <= exact * 1.0001, "sphere volume {vol:.6e} exceeds {exact:.6e}");
            sphere_ratios.push(vol / exact);
        }
        for w in sphere_ratios.windows(2) {
            assert!(
                w[1] > w[0],
                "refining the sphere must raise its volume ratio: {sphere_ratios:?}"
            );
        }
        let finest = *sphere_ratios.last().expect("ratios");
        assert!(
            finest > 0.97,
            "24x32 sphere volume ratio {finest:.4} should be within 3% of the analytic sphere"
        );
        let mut prism_ratios: Vec<f64> = Vec::new();
        for n_side in [3usize, 12, 28, 64] {
            let (pos, tris) = cylinder_mesh_z([1.0, 2.0, 3.0], 0.5, 2.0, n_side)
                .expect("cylinder");
            let q = mesh_quality(&pos, &tris);
            assert!(
                q.is_closed_and_oriented(),
                "cylinder {n_side}-gon is not a closed oriented mesh: {q:?}"
            );
            assert_eq!(tris.len(), 4 * n_side, "side quads plus two fans");
            for p in &pos {
                let dr = ((p[0] - 1.0).powi(2) + (p[1] - 2.0).powi(2)).sqrt();
                assert!(dr <= 0.5 + 1e-12, "dr={dr}");
                assert!((p[2] - 3.0).abs() <= 2.0 + 1e-12);
            }
            let vol = mesh_signed_volume(&pos, &tris);
            // Inscribed n-gon prism: area (n/2) r^2 sin(2 pi / n) times 2 hh.
            let exact =
                0.5 * n_side as f64 * 0.25 * (2.0 * std::f64::consts::PI / n_side as f64).sin() * 4.0;
            assert!(
                (vol - exact).abs() / exact < 1e-12,
                "cylinder volume {vol:.9} vs polygon prism {exact:.9}"
            );
            prism_ratios.push(vol / (std::f64::consts::PI * 0.25 * 4.0));
        }
        for w in prism_ratios.windows(2) {
            assert!(
                w[1] > w[0],
                "more cylinder sides must raise its volume ratio: {prism_ratios:?}"
            );
        }
    }

    /// Impossible inputs are refused with the field named, never silently
    /// producing a mesh with NaN vertices or a degenerate fan.
    #[test]
    fn bad_generator_inputs_are_refused() {
        let err = sphere_mesh([0.0; 3], -1.0, 12, 16).unwrap_err();
        assert!(err.to_string().contains("sphere radius"), "{err}");
        let err = sphere_mesh([0.0; 3], 1.0, 1, 16).unwrap_err();
        assert!(err.to_string().contains("n_lat"), "{err}");
        let err = sphere_mesh([0.0; 3], 1.0, 12, 2).unwrap_err();
        assert!(err.to_string().contains("n_lon"), "{err}");
        let err = cylinder_mesh_z([0.0; 3], 0.5, 0.0, 12).unwrap_err();
        assert!(err.to_string().contains("half-height"), "{err}");
        let err = cylinder_mesh_z([0.0; 3], 0.5, 1.0, 2).unwrap_err();
        assert!(err.to_string().contains("n_side"), "{err}");
    }

    #[test]
    fn load_stl_round_trip_via_writer() {
        // Minimal ASCII STL written by hand (original test fixture).
        let dir = std::env::temp_dir();
        let path = dir.join("bb_job4_test_cube.stl");
        let text = "solid t\n\
            facet normal 0 0 1\n outer loop\n  vertex 0 0 0\n  vertex 1 0 0\n  vertex 0 1 0\n endloop\n endfacet\n\
            facet normal 0 0 1\n outer loop\n  vertex 1 0 0\n  vertex 1 1 0\n  vertex 0 1 0\n endloop\n endfacet\n\
            endsolid t\n";
        std::fs::write(&path, text).expect("write stl");
        let (pos, tris) = load_stl(&path).expect("load stl");
        let _ = std::fs::remove_file(&path);
        assert_eq!(tris.len(), 2, "two facets");
        assert_eq!(pos.len(), 4, "welded corners, got {}", pos.len());
    }

    /// `-0.0` and `+0.0` are the same point, so welding must not split them:
    /// an exporter that writes `-0.000000` on some facets would otherwise
    /// turn a closed cube into one with boundary edges.
    #[test]
    fn load_stl_welds_negative_zero() {
        let dir = std::env::temp_dir();
        let path = dir.join("bb_job4_negzero.stl");
        let text = "solid t\n\
            facet normal 0 0 1\n outer loop\n  vertex -0.0 0 0\n  vertex 1 0 0\n  vertex 0 -0.0 0\n endloop\n endfacet\n\
            facet normal 0 0 1\n outer loop\n  vertex 0 0 0\n  vertex 1 0 0\n  vertex 0 0 0\n endloop\n endfacet\n\
            endsolid t\n";
        std::fs::write(&path, text).expect("write stl");
        let (pos, _tris) = load_stl(&path).expect("load stl");
        let _ = std::fs::remove_file(&path);
        // Three corners of the fixture are the same point expressed with and
        // without a minus sign, so welding must leave two vertices. A
        // bit-exact key keeps `-0.0` and `+0.0` apart and would yield three,
        // which is what makes an exporter's `-0.000000` facets tear an
        // otherwise closed mesh.
        assert_eq!(pos.len(), 2, "negative zero welded onto zero: {pos:?}");
        assert!(
            pos.iter().all(|p| !p.iter().any(|c| *c == 0.0 && c.is_sign_negative())),
            "a stored coordinate kept the negative-zero sign: {pos:?}"
        );
    }
}
