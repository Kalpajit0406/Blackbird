//! FEA mesh types, Route A in-code generators, Route B external Gmsh `.msh`
//! intake, CAD surface conversion, and mandatory mesh validation.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

use blackbird_cad::ValidatedMesh;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MeshError {
    #[error("I/O error on mesh '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("Gmsh CLI ('gmsh') is not installed or failed to launch: {0}. Install Gmsh and ensure 'gmsh' is on PATH.")]
    GmshUnavailable(String),
    #[error("Gmsh exited with status {code}: {stderr}")]
    GmshFailed { code: i32, stderr: String },
    #[error("Gmsh .msh parse error: {0}")]
    MshParse(String),
    #[error("mesh validation failed: {0}")]
    InvalidMesh(String),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ElementKind {
    Bar2,
    Beam2,
    Tri3,
    Quad4,
    Tet4,
    Hex8,
}

impl ElementKind {
    pub fn expected_node_count(self) -> usize {
        match self {
            Self::Bar2 | Self::Beam2 => 2,
            Self::Tri3 => 3,
            Self::Quad4 | Self::Tet4 => 4,
            Self::Hex8 => 8,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ElementRecord {
    pub id: usize,
    pub kind: ElementKind,
    pub nodes: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physical_tag: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct StructMesh {
    pub nodes: Vec<[f64; 3]>,
    pub elements: Vec<ElementRecord>,
    #[serde(default)]
    pub node_sets: HashMap<String, Vec<usize>>,
    #[serde(default)]
    pub element_sets: HashMap<String, Vec<usize>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MeshValidationReport {
    pub valid: bool,
    pub node_count: usize,
    pub element_count: usize,
    pub min_jacobian_or_measure: f64,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

impl StructMesh {
    pub fn from_cad_surface(cad: &ValidatedMesh) -> Result<Self, MeshError> {
        if !cad.report.valid_for_solver {
            return Err(MeshError::InvalidMesh(
                "CAD surface mesh is not valid_for_solver".to_string(),
            ));
        }
        let nodes = cad.vertices_m.clone();
        let elements = cad
            .triangles
            .iter()
            .enumerate()
            .map(|(id, &[a, b, c])| ElementRecord {
                id,
                kind: ElementKind::Tri3,
                nodes: vec![a, b, c],
                physical_tag: Some("surface".to_string()),
            })
            .collect();
        let mesh = Self {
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

    pub fn validate(&self) -> MeshValidationReport {
        let mut errors = Vec::new();
        let warnings = Vec::new();
        let mut min_measure = f64::INFINITY;

        if self.nodes.is_empty() {
            errors.push("mesh has 0 nodes".to_string());
        }
        if self.elements.is_empty() {
            errors.push("mesh has 0 elements".to_string());
        }

        for (i, n) in self.nodes.iter().enumerate() {
            if !n.iter().all(|v| v.is_finite()) {
                errors.push(format!("node {i} has non-finite coordinates"));
                break;
            }
        }

        for el in &self.elements {
            let expected = el.kind.expected_node_count();
            if el.nodes.len() != expected {
                errors.push(format!(
                    "element {} ({:?}) has {} nodes, expected {expected}",
                    el.id,
                    el.kind,
                    el.nodes.len()
                ));
                continue;
            }
            if el.nodes.iter().any(|&nid| nid >= self.nodes.len()) {
                errors.push(format!("element {} references out-of-range node", el.id));
                continue;
            }
            let measure = match el.kind {
                ElementKind::Bar2 | ElementKind::Beam2 => {
                    let a = self.nodes[el.nodes[0]];
                    let b = self.nodes[el.nodes[1]];
                    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt()
                }
                ElementKind::Tri3 => {
                    let a = self.nodes[el.nodes[0]];
                    let b = self.nodes[el.nodes[1]];
                    let c = self.nodes[el.nodes[2]];
                    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                    let cr = [
                        ab[1] * ac[2] - ab[2] * ac[1],
                        ab[2] * ac[0] - ab[0] * ac[2],
                        ab[0] * ac[1] - ab[1] * ac[0],
                    ];
                    0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt()
                }
                ElementKind::Quad4 => {
                    let p: Vec<[f64; 3]> = el.nodes.iter().map(|&i| self.nodes[i]).collect();
                    let d1 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
                    let d2 = [p[3][0] - p[1][0], p[3][1] - p[1][1], p[3][2] - p[1][2]];
                    let cr = [
                        d1[1] * d2[2] - d1[2] * d2[1],
                        d1[2] * d2[0] - d1[0] * d2[2],
                        d1[0] * d2[1] - d1[1] * d2[0],
                    ];
                    0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt()
                }
                ElementKind::Tet4 => {
                    let a = self.nodes[el.nodes[0]];
                    let b = self.nodes[el.nodes[1]];
                    let c = self.nodes[el.nodes[2]];
                    let d = self.nodes[el.nodes[3]];
                    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                    let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
                    let cr = [
                        ab[1] * ac[2] - ab[2] * ac[1],
                        ab[2] * ac[0] - ab[0] * ac[2],
                        ab[0] * ac[1] - ab[1] * ac[0],
                    ];
                    (cr[0] * ad[0] + cr[1] * ad[1] + cr[2] * ad[2]) / 6.0
                }
                ElementKind::Hex8 => hex8_approx_volume(&self.nodes, &el.nodes),
            };
            if !measure.is_finite() || measure <= 1e-15 {
                errors.push(format!(
                    "element {} ({:?}) is degenerate or inverted (measure={measure:.3e})",
                    el.id, el.kind
                ));
            }
            if measure < min_measure {
                min_measure = measure;
            }
        }

        if min_measure == f64::INFINITY {
            min_measure = 0.0;
        }

        MeshValidationReport {
            valid: errors.is_empty(),
            node_count: self.nodes.len(),
            element_count: self.elements.len(),
            min_jacobian_or_measure: min_measure,
            errors,
            warnings,
        }
    }
}

fn hex8_approx_volume(nodes: &[[f64; 3]], idx: &[usize]) -> f64 {
    // Sum 5-tet decomposition signed volumes for positive Jacobian check.
    let tets = [
        [0, 1, 3, 4],
        [1, 2, 3, 6],
        [1, 4, 5, 6],
        [3, 4, 6, 7],
        [1, 3, 4, 6],
    ];
    let mut vol = 0.0;
    for t in tets {
        let a = nodes[idx[t[0]]];
        let b = nodes[idx[t[1]]];
        let c = nodes[idx[t[2]]];
        let d = nodes[idx[t[3]]];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let cr = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        vol += (cr[0] * ad[0] + cr[1] * ad[1] + cr[2] * ad[2]) / 6.0;
    }
    vol
}

/// Generates a structured 3D Hex8 box mesh `[0, lx] x [0, ly] x [0, lz]`.
pub fn generate_hex8_box(
    lx: f64,
    ly: f64,
    lz: f64,
    nx: usize,
    ny: usize,
    nz: usize,
) -> Result<StructMesh, MeshError> {
    if nx == 0 || ny == 0 || nz == 0 || lx <= 0.0 || ly <= 0.0 || lz <= 0.0 {
        return Err(MeshError::InvalidMesh(
            "box dimensions and subdivisions must be positive".to_string(),
        ));
    }
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    let mut node_sets: HashMap<String, Vec<usize>> = HashMap::new();
    let idx = |i: usize, j: usize, k: usize| -> usize { (k * (ny + 1) + j) * (nx + 1) + i };

    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                let nid = nodes.len();
                nodes.push([
                    lx * (i as f64) / (nx as f64),
                    ly * (j as f64) / (ny as f64),
                    lz * (k as f64) / (nz as f64),
                ]);
                if i == 0 {
                    node_sets.entry("x_min".to_string()).or_default().push(nid);
                }
                if i == nx {
                    node_sets.entry("x_max".to_string()).or_default().push(nid);
                }
            }
        }
    }

    let mut elements = Vec::with_capacity(nx * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let n0 = idx(i, j, k);
                let n1 = idx(i + 1, j, k);
                let n2 = idx(i + 1, j + 1, k);
                let n3 = idx(i, j + 1, k);
                let n4 = idx(i, j, k + 1);
                let n5 = idx(i + 1, j, k + 1);
                let n6 = idx(i + 1, j + 1, k + 1);
                let n7 = idx(i, j + 1, k + 1);
                elements.push(ElementRecord {
                    id: elements.len(),
                    kind: ElementKind::Hex8,
                    nodes: vec![n0, n1, n2, n3, n4, n5, n6, n7],
                    physical_tag: Some("solid".to_string()),
                });
            }
        }
    }

    Ok(StructMesh {
        nodes,
        elements,
        node_sets,
        element_sets: HashMap::new(),
    })
}

/// Runs external Gmsh (`gmsh <geo> -3 -format msh2 -o <out.msh>`), never linked.
pub fn run_gmsh_external(geo_path: &Path, out_msh: &Path, dim: u8) -> Result<(), MeshError> {
    let dim_flag = match dim {
        1 => "-1",
        2 => "-2",
        _ => "-3",
    };
    let output = Command::new("gmsh")
        .arg(geo_path)
        .arg(dim_flag)
        .arg("-format")
        .arg("msh2")
        .arg("-o")
        .arg(out_msh)
        .output()
        .map_err(|e| MeshError::GmshUnavailable(e.to_string()))?;

    if !output.status.success() {
        return Err(MeshError::GmshFailed {
            code: output.status.code().unwrap_or(-1),
            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        });
    }
    Ok(())
}

/// Parses an ASCII Gmsh `.msh` (v2.2) file and validates it.
pub fn parse_gmsh_msh2(raw: &str) -> Result<StructMesh, MeshError> {
    let mut lines = raw.lines().map(str::trim);
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut node_id_map: HashMap<usize, usize> = HashMap::new();
    let mut elements: Vec<ElementRecord> = Vec::new();
    let mut phys_names: HashMap<usize, String> = HashMap::new();

    while let Some(line) = lines.next() {
        match line {
            "$PhysicalNames" => {
                let count: usize = lines
                    .next()
                    .ok_or_else(|| MeshError::MshParse("missing $PhysicalNames count".into()))?
                    .parse()
                    .map_err(|_| MeshError::MshParse("invalid $PhysicalNames count".into()))?;
                for _ in 0..count {
                    let row = lines
                        .next()
                        .ok_or_else(|| MeshError::MshParse("truncated $PhysicalNames".into()))?;
                    let parts: Vec<&str> = row.split_whitespace().collect();
                    if parts.len() >= 3 {
                        if let Ok(tag) = parts[1].parse::<usize>() {
                            phys_names.insert(tag, parts[2].trim_matches('"').to_string());
                        }
                    }
                }
            }
            "$Nodes" => {
                let count: usize = lines
                    .next()
                    .ok_or_else(|| MeshError::MshParse("missing $Nodes count".into()))?
                    .parse()
                    .map_err(|_| MeshError::MshParse("invalid $Nodes count".into()))?;
                for _ in 0..count {
                    let row = lines
                        .next()
                        .ok_or_else(|| MeshError::MshParse("truncated $Nodes".into()))?;
                    let p: Vec<&str> = row.split_whitespace().collect();
                    if p.len() < 4 {
                        return Err(MeshError::MshParse(format!("bad node line: {row}")));
                    }
                    let gid: usize = p[0]
                        .parse()
                        .map_err(|_| MeshError::MshParse("bad node id".into()))?;
                    let x: f64 = p[1].parse().map_err(|_| MeshError::MshParse("bad x".into()))?;
                    let y: f64 = p[2].parse().map_err(|_| MeshError::MshParse("bad y".into()))?;
                    let z: f64 = p[3].parse().map_err(|_| MeshError::MshParse("bad z".into()))?;
                    node_id_map.insert(gid, nodes.len());
                    nodes.push([x, y, z]);
                }
            }
            "$Elements" => {
                let count: usize = lines
                    .next()
                    .ok_or_else(|| MeshError::MshParse("missing $Elements count".into()))?
                    .parse()
                    .map_err(|_| MeshError::MshParse("invalid $Elements count".into()))?;
                for _ in 0..count {
                    let row = lines
                        .next()
                        .ok_or_else(|| MeshError::MshParse("truncated $Elements".into()))?;
                    let nums: Vec<usize> = row
                        .split_whitespace()
                        .map(|s| s.parse::<usize>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| MeshError::MshParse(format!("bad element line: {row}")))?;
                    if nums.len() < 4 {
                        return Err(MeshError::MshParse(format!("short element line: {row}")));
                    }
                    let el_type = nums[1];
                    let n_tags = nums[2];
                    let phys_tag = if n_tags > 0 && nums.len() > 3 {
                        phys_names.get(&nums[3]).cloned()
                    } else {
                        None
                    };
                    let conn_start = 3 + n_tags;
                    let kind = match el_type {
                        1 => ElementKind::Bar2,
                        2 => ElementKind::Tri3,
                        3 => ElementKind::Quad4,
                        4 => ElementKind::Tet4,
                        5 => ElementKind::Hex8,
                        15 => continue, // point node marker
                        other => {
                            return Err(MeshError::MshParse(format!(
                                "unsupported Gmsh element type {other}"
                            )));
                        }
                    };
                    let mapped: Vec<usize> = nums[conn_start..]
                        .iter()
                        .map(|gid| {
                            node_id_map
                                .get(gid)
                                .copied()
                                .ok_or_else(|| MeshError::MshParse(format!("unknown node {gid}")))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    elements.push(ElementRecord {
                        id: elements.len(),
                        kind,
                        nodes: mapped,
                        physical_tag: phys_tag,
                    });
                }
            }
            _ => {}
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

pub fn load_gmsh_msh2(path: &Path) -> Result<StructMesh, MeshError> {
    let raw = std::fs::read_to_string(path).map_err(|source| MeshError::Io {
        path: path.display().to_string(),
        source,
    })?;
    parse_gmsh_msh2(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_and_validates_hex8_box() {
        let mesh = generate_hex8_box(1.0, 0.2, 0.2, 4, 2, 2).unwrap();
        let rep = mesh.validate();
        assert!(rep.valid, "errors: {:?}", rep.errors);
        assert_eq!(rep.element_count, 16);
    }

    #[test]
    fn parses_gmsh_msh2_ascii() {
        let sample = "\
$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
1
2 10 \"plate\"
$EndPhysicalNames
$Nodes
4
1 0.0 0.0 0.0
2 1.0 0.0 0.0
3 1.0 1.0 0.0
4 0.0 1.0 0.0
$EndNodes
$Elements
2
1 2 2 10 1 1 2 3
2 2 2 10 1 1 3 4
$EndElements
";
        let mesh = parse_gmsh_msh2(sample).unwrap();
        assert_eq!(mesh.nodes.len(), 4);
        assert_eq!(mesh.elements.len(), 2);
        assert_eq!(mesh.elements[0].physical_tag.as_deref(), Some("plate"));
    }
}
