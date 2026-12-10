//! Job 4 mesh ingestion helpers (original clean-room code).
//! STL reading reverts to the workspace `stl_io` crate (same reader the
//! CAD crate uses); geometry transforms are plain affine maps.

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
pub fn rotate_mesh_z(
    positions: &mut [[f64; 3]],
    center: [f64; 3],
    angle_rad: f64,
) {
    let (c, s) = (angle_rad.cos(), angle_rad.sin());
    for p in positions.iter_mut() {
        let dx = p[0] - center[0];
        let dy = p[1] - center[1];
        p[0] = center[0] + dx * c - dy * s;
        p[1] = center[1] + dx * s + dy * c;
    }
}

/// Load a binary or ASCII STL file into indexed positions/triangles.
/// Vertex welding is by exact coordinate match (STL stores per-face
/// vertices); welding keeps the voxelizer ray test fast.
pub fn load_stl(path: &Path) -> Result<(Vec<[f64; 3]>, Vec<[usize; 3]>), MeshError> {
    let raw = std::fs::read(path).map_err(|source| MeshError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut reader = std::io::Cursor::new(&raw[..]);
    let stl = stl_io::read_stl(&mut reader)
        .map_err(|e| MeshError::Parse(format!("{}: {e}", path.display())))?;
    let mut positions: Vec<[f64; 3]> = Vec::with_capacity(stl.vertices.len());
    let mut index_of: std::collections::HashMap<(u64, u64, u64), usize> =
        std::collections::HashMap::new();
    let mut triangles: Vec<[usize; 3]> = Vec::with_capacity(stl.faces.len());
    let key = |v: [f32; 3]| {
        (
            v[0].to_bits() as u64,
            v[1].to_bits() as u64,
            v[2].to_bits() as u64,
        )
    };
    for face in &stl.faces {
        let mut tri = [0usize; 3];
        for (i, vi) in face.vertices.iter().enumerate() {
            let v_raw = stl.vertices[*vi];
            let v: [f32; 3] = [v_raw[0], v_raw[1], v_raw[2]];
            let k = key(v);
            let idx = *index_of.entry(k).or_insert_with(|| {
                positions.push([v[0] as f64, v[1] as f64, v[2] as f64]);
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
pub fn sphere_mesh(center: [f64; 3], r: f64, n_lat: usize, n_lon: usize) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for i in 0..=n_lat {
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
    let row = |i: usize, j: usize| i * n_lon + (j % n_lon);
    for i in 0..n_lat {
        for j in 0..n_lon {
            let a = row(i, j);
            let b = row(i, j + 1);
            let c = row(i + 1, j);
            let d = row(i + 1, j + 1);
            if i > 0 {
                tris.push([a, c, b]);
            }
            if i + 1 < n_lat {
                tris.push([b, c, d]);
            }
        }
    }
    (pos, tris)
}

/// Analytic finite cylinder along z (radius `r`, half-height `hh`, centre
/// `c`) with capped ends, as an indexed triangle mesh.
pub fn cylinder_mesh_z(
    center: [f64; 3],
    r: f64,
    hh: f64,
    n_side: usize,
) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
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
    (pos, tris)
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

    #[test]
    fn sphere_cylinder_meshes_are_watertight_by_construction() {
        let (sp, st) = sphere_mesh([0.0, 0.0, 0.0], 1.0, 12, 16);
        assert!(!st.is_empty());
        for p in &sp {
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((r - 1.0).abs() < 1e-9, "r={r}");
        }
        let (cp, ct) = cylinder_mesh_z([1.0, 2.0, 3.0], 0.5, 2.0, 12);
        assert!(!ct.is_empty());
        for p in &cp {
            let dr = ((p[0] - 1.0).powi(2) + (p[1] - 2.0).powi(2)).sqrt();
            assert!(dr <= 0.5 + 1e-9, "dr={dr}");
            assert!((p[2] - 3.0).abs() <= 2.0 + 1e-9);
        }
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
}
