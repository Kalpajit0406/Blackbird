//! CAD & mesh intake with mandatory validation checks.
//! Never guesses units; every validated file produces a structured JSON report.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tracing::info;

#[derive(Debug, Error)]
pub enum CadError {
    #[error("I/O error reading '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("units must be explicitly specified (m, mm, or in); never guessed")]
    MissingUnits,
    #[error("validation failed: {0}")]
    ValidationFailed(String),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CadUnits {
    Meters,
    Millimeters,
    Inches,
}

impl CadUnits {
    pub fn from_flag(s: &str) -> Result<Self, CadError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "m" | "meter" | "meters" => Ok(Self::Meters),
            "mm" | "millimeter" | "millimeters" => Ok(Self::Millimeters),
            "in" | "inch" | "inches" => Ok(Self::Inches),
            _ => Err(CadError::MissingUnits),
        }
    }

    pub fn scale_to_meters(self) -> f64 {
        match self {
            Self::Meters => 1.0,
            Self::Millimeters => 0.001,
            Self::Inches => 0.0254,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CadValidationReport {
    pub file_path: String,
    pub sha256: String,
    pub units: CadUnits,
    pub triangle_count: usize,
    pub vertex_count: usize,
    pub degenerate_triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub watertight: bool,
    pub normals_auto_flipped: bool,
    pub volume_m3: f64,
    pub center_of_mass_m: [f64; 3],
    pub bbox_min_m: [f64; 3],
    pub bbox_max_m: [f64; 3],
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
    pub valid_for_solver: bool,
}

#[derive(Debug, Clone)]
pub struct ValidatedMesh {
    pub vertices_m: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    pub report: CadValidationReport,
}

/// Loads an STL file, enforces explicit units, runs all mandatory geometry checks,
/// and returns a `ValidatedMesh` (or an error if validation fails).
pub fn load_and_validate_stl(path: &Path, units: CadUnits) -> Result<ValidatedMesh, CadError> {
    let raw_bytes = std::fs::read(path).map_err(|source| CadError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut hasher = Sha256::new();
    hasher.update(&raw_bytes);
    let digest = hasher.finalize();
    let mut sha256 = String::with_capacity(digest.len() * 2);
    for b in digest.as_slice() {
        use std::fmt::Write;
        let _ = write!(sha256, "{b:02x}");
    }

    let file = File::open(path).map_err(|source| CadError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut reader = BufReader::new(file);
    let stl = stl_io::read_stl(&mut reader).map_err(|source| CadError::Io {
        path: path.display().to_string(),
        source,
    })?;

    let scale = units.scale_to_meters();
    let vertices_m: Vec<[f64; 3]> = stl
        .vertices
        .iter()
        .map(|v| [v[0] as f64 * scale, v[1] as f64 * scale, v[2] as f64 * scale])
        .collect();
    let mut triangles: Vec<[usize; 3]> = stl.faces.iter().map(|f| f.vertices).collect();

    let mut warnings = Vec::new();
    let mut errors = Vec::new();

    if vertices_m.is_empty() || triangles.is_empty() {
        errors.push("mesh contains zero vertices or triangles".to_string());
    }

    let mut bbox_min = [f64::INFINITY; 3];
    let mut bbox_max = [f64::NEG_INFINITY; 3];
    let mut non_finite = false;
    for v in &vertices_m {
        for k in 0..3 {
            if !v[k].is_finite() {
                non_finite = true;
            }
            bbox_min[k] = bbox_min[k].min(v[k]);
            bbox_max[k] = bbox_max[k].max(v[k]);
        }
    }
    if non_finite {
        errors.push("mesh contains non-finite vertex coordinates".to_string());
    }

    // Bounding box sanity for airborne objects (0.01 m .. 100 m)
    if !vertices_m.is_empty() {
        let max_span = (0..3)
            .map(|k| bbox_max[k] - bbox_min[k])
            .fold(0.0_f64, f64::max);
        if max_span < 0.01 || max_span > 100.0 {
            warnings.push(format!(
                "bounding box max span {max_span:.4} m is outside expected 0.01..100.0 m aircraft range"
            ));
        }
    }

    // Degenerate triangles & edge manifoldness
    let mut degenerate_triangles = 0usize;
    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
    for tri in &triangles {
        let a = vertices_m[tri[0]];
        let b = vertices_m[tri[1]];
        let c = vertices_m[tri[2]];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let area2 = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        if area2 < 1e-12 {
            degenerate_triangles += 1;
        }
        for &(u, v) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    if degenerate_triangles > 0 {
        errors.push(format!("found {degenerate_triangles} degenerate triangles"));
    }

    let boundary_edges = edge_counts.values().filter(|&&c| c == 1).count();
    let non_manifold_edges = edge_counts.values().filter(|&&c| c > 2).count();
    let watertight = boundary_edges == 0 && non_manifold_edges == 0 && !triangles.is_empty();
    if !watertight {
        errors.push(format!(
            "mesh is not watertight/manifold (boundary_edges={boundary_edges}, non_manifold_edges={non_manifold_edges})"
        ));
    }

    // Signed volume & center of mass
    let (mut signed_vol, mut com_accum) = compute_signed_volume_and_com(&vertices_m, &triangles);
    let mut normals_auto_flipped = false;
    if signed_vol < 0.0 {
        for tri in &mut triangles {
            tri.swap(1, 2);
        }
        let recomputed = compute_signed_volume_and_com(&vertices_m, &triangles);
        signed_vol = recomputed.0;
        com_accum = recomputed.1;
        normals_auto_flipped = true;
        info!(file = %path.display(), "auto-flipped inward STL normals to positive volume");
        warnings.push("inward-facing normals detected and auto-flipped".to_string());
    }

    if signed_vol <= 0.0 || !signed_vol.is_finite() {
        errors.push(format!("mesh volume must be positive and finite (got {signed_vol})"));
    }

    let center_of_mass_m = if signed_vol > 0.0 {
        [
            com_accum[0] / signed_vol,
            com_accum[1] / signed_vol,
            com_accum[2] / signed_vol,
        ]
    } else {
        [0.0, 0.0, 0.0]
    };

    if center_of_mass_m.iter().any(|x| !x.is_finite()) {
        errors.push("centre of mass is non-finite".to_string());
    }

    let valid_for_solver = errors.is_empty();
    let report = CadValidationReport {
        file_path: path.display().to_string(),
        sha256,
        units,
        triangle_count: triangles.len(),
        vertex_count: vertices_m.len(),
        degenerate_triangles,
        boundary_edges,
        non_manifold_edges,
        watertight,
        normals_auto_flipped,
        volume_m3: signed_vol,
        center_of_mass_m,
        bbox_min_m: bbox_min,
        bbox_max_m: bbox_max,
        warnings,
        errors,
        valid_for_solver,
    };

    Ok(ValidatedMesh {
        vertices_m,
        triangles,
        report,
    })
}

fn compute_signed_volume_and_com(vertices: &[[f64; 3]], triangles: &[[usize; 3]]) -> (f64, [f64; 3]) {
    let mut vol6 = 0.0_f64;
    let mut com_num = [0.0_f64; 3];
    for tri in triangles {
        let a = vertices[tri[0]];
        let b = vertices[tri[1]];
        let c = vertices[tri[2]];
        let cross = [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ];
        let v6 = a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2];
        vol6 += v6;
        for k in 0..3 {
            com_num[k] += v6 * 0.25 * (a[k] + b[k] + c[k]);
        }
    }
    (vol6 / 6.0, [com_num[0] / 6.0, com_num[1] / 6.0, com_num[2] / 6.0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use stl_io::{Triangle, Vertex};

    #[test]
    fn validates_closed_unit_cube_stl_and_flips_inverted_normals() {
        let dir = std::env::temp_dir();
        let path = dir.join("blackbird_test_cube.stl");
        let v = [
            Vertex::new([0.0, 0.0, 0.0]),
            Vertex::new([1.0, 0.0, 0.0]),
            Vertex::new([1.0, 1.0, 0.0]),
            Vertex::new([0.0, 1.0, 0.0]),
            Vertex::new([0.0, 0.0, 1.0]),
            Vertex::new([1.0, 0.0, 1.0]),
            Vertex::new([1.0, 1.0, 1.0]),
            Vertex::new([0.0, 1.0, 1.0]),
        ];
        // Intentionally inward-facing winding
        let idx = [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 5, 1], [0, 4, 5],
            [2, 7, 3], [2, 6, 7],
            [0, 3, 7], [0, 7, 4],
            [1, 5, 6], [1, 6, 2],
        ];
        let tris: Vec<Triangle> = idx
            .iter()
            .map(|t| Triangle {
                normal: Vertex::new([0.0, 0.0, 0.0]),
                vertices: [v[t[0]], v[t[1]], v[t[2]]],
            })
            .collect();
        let mut f = File::create(&path).unwrap();
        stl_io::write_stl(&mut f, tris.iter()).unwrap();

        let res = load_and_validate_stl(&path, CadUnits::Meters).unwrap();
        assert!(res.report.valid_for_solver);
        assert!(res.report.watertight);
        assert!(res.report.normals_auto_flipped);
        assert!((res.report.volume_m3 - 1.0).abs() < 1e-6);
        let _ = std::fs::remove_file(&path);
    }
}
