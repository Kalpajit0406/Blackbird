//! FEA mesh types, Route A in-code generators, Route B external Gmsh `.msh`
//! intake, CAD surface conversion, and mandatory mesh validation.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

use blackbird_cad::{CadUnits, ValidatedMesh};
use blackbird_core::scene::{MeshPhysicalGroup, MeshSpec};
use blackbird_core::{MaterialAssignment, NamedSelection, SelectionTarget};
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
#[serde(deny_unknown_fields)]
pub struct ElementRecord {
    pub id: usize,
    pub kind: ElementKind,
    pub nodes: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physical_tag: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(deny_unknown_fields)]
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

    /// Loads a CAD surface file (STL/PLY/OBJ/3MF, units given explicitly
    /// and never guessed), validates it via `blackbird-cad`, and converts
    /// the validated surface to a triangle `StructMesh`.
    ///
    /// I/O failures from `blackbird-cad` map to [`MeshError::Io`]; every
    /// other CAD error (parse, unsupported format, unknown units) maps to
    /// [`MeshError::InvalidMesh`] carrying the CAD error's [`Display`]
    /// text, so no new error variant is needed.
    pub fn from_cad_file(path: &Path, units: CadUnits) -> Result<Self, MeshError> {
        let validated =
            blackbird_cad::load_and_validate_mesh(path, units).map_err(|err| match err {
                blackbird_cad::CadError::Io {
                    path: cad_path,
                    source,
                } => MeshError::Io {
                    path: cad_path,
                    source,
                },
                other => MeshError::InvalidMesh(other.to_string()),
            })?;
        Self::from_cad_surface(&validated)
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

        // Loads and results name elements by `id`, so a duplicated id makes
        // a load's target (and a result row) ambiguous.
        let mut seen_ids = std::collections::HashSet::new();
        for el in &self.elements {
            if !seen_ids.insert(el.id) {
                errors.push(format!(
                    "element id {} appears more than once; element ids must be unique",
                    el.id
                ));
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
            "$MeshFormat" => {
                // The header line is "<version> <file-type> <data-size>".
                // We only parse ASCII v2.x; a v4 file has a different
                // section layout and must be rejected here rather than
                // silently producing an empty mesh.
                let row = lines
                    .next()
                    .ok_or_else(|| MeshError::MshParse("missing $MeshFormat body".into()))?;
                let parts: Vec<&str> = row.split_whitespace().collect();
                if parts.is_empty() {
                    return Err(MeshError::MshParse("empty $MeshFormat body".into()));
                }
                let version = parts[0];
                let major = version
                    .split('.')
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .ok_or_else(|| {
                        MeshError::MshParse(format!("bad $MeshFormat version: {version}"))
                    })?;
                if major != 2 {
                    return Err(MeshError::MshParse(format!(
                        "unsupported Gmsh file format {version}: only ASCII v2.x is \
                         supported (regenerate with `gmsh -format msh2`)"
                    )));
                }
                if parts.len() >= 2 && parts[1] != "0" {
                    return Err(MeshError::MshParse(
                        "only ASCII Gmsh files are supported (binary file type given)".into(),
                    ));
                }
                // Consume to $EndMeshFormat.
                for row in lines.by_ref() {
                    if row == "$EndMeshFormat" {
                        break;
                    }
                }
            }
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

/// Gmsh version verified on the Linux VM; a different installed version
/// is a warning, never a failure.
pub const GMSH_PINNED_VERSION: &str = "4.12.1";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MeshReceipt {
    /// Exact argv run (including "gmsh" as argv[0]).
    pub gmsh_argv: Vec<String>,
    /// `gmsh --version` output as actually run.
    pub gmsh_runtime_version: String,
    /// Always `GMSH_PINNED_VERSION`.
    pub gmsh_pinned_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version_mismatch_warning: Option<String>,
    pub geo_path: String,
    pub msh_path: String,
    /// Always `"msh2"`.
    pub format: String,
    pub node_count: usize,
    pub element_count: usize,
    /// Sorted, deduplicated physical groups found in the mesh.
    pub physical_groups: Vec<String>,
    /// Material assignments whose selections target a physical group in
    /// this mesh, as recorded (selection → material). A record, not a
    /// solve: Gmsh does not consume materials. The material name is
    /// recorded verbatim; it is not validated against the materials
    /// library here (structures has no materials-DB access).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub material_assignments: Vec<(String, String)>,
}

/// Runs `gmsh --version` via the external Gmsh process.
pub fn gmsh_version() -> Result<String, MeshError> {
    let output = Command::new("gmsh")
        .arg("--version")
        .output()
        .map_err(|e| MeshError::GmshUnavailable(e.to_string()))?;

    if !output.status.success() {
        return Err(MeshError::GmshFailed {
            code: output.status.code().unwrap_or(-1),
            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        });
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let trimmed = stdout.trim();
    if !trimmed.is_empty() {
        return Ok(trimmed.to_string());
    }
    Ok(String::from_utf8_lossy(&output.stderr).trim().to_string())
}

/// Rejects physical-group names that would break the generated `.geo`.
///
/// Names are interpolated into a double-quoted Gmsh string literal
/// (`Physical Volume("<name>") = {1};`), so a `"` or a backslash would
/// escape out of the literal and a control character (newline, carriage
/// return, tab, ...) would split the line. An empty name is useless.
/// Gmsh would fail loudly on the broken file, never silently corrupt —
/// this check only fails earlier, with the name and the reason.
fn validate_geo_group_name(name: &str) -> Result<(), MeshError> {
    if name.is_empty() {
        return Err(MeshError::InvalidMesh(
            "physical group name must not be empty".to_string(),
        ));
    }
    if let Some(bad) = name.chars().find(|c| *c == '"' || *c == '\\' || c.is_control()) {
        return Err(MeshError::InvalidMesh(format!(
            "physical group name {name:?} contains character {bad:?}, which cannot appear in a .geo string literal"
        )));
    }
    Ok(())
}

/// Generates the `.geo` text for a unit box from the scene mesh spec.
pub fn generate_box_geo(spec: &MeshSpec) -> Result<String, MeshError> {
    use blackbird_core::scene::MeshSizeField;

    let (h_max, h_min) = match &spec.size_field {
        MeshSizeField::Uniform { h_max, h_min } => (*h_max, *h_min),
    };

    if !h_max.is_finite() || h_max <= 0.0 {
        return Err(MeshError::InvalidMesh(format!(
            "invalid h_max {h_max}: must be finite and > 0"
        )));
    }
    if let Some(h_min_value) = h_min {
        if !h_min_value.is_finite() || h_min_value <= 0.0 || h_min_value > h_max {
            return Err(MeshError::InvalidMesh(format!(
                "invalid h_min {h_min_value}: must be finite, > 0, and <= h_max {h_max}"
            )));
        }
    }
    for group in &spec.physical_groups {
        if group.dimension != 3 {
            return Err(MeshError::InvalidMesh(format!(
                "physical group {:?} has dimension {}: only dimension-3 physical groups are supported by the box generator",
                group.name, group.dimension
            )));
        }
        validate_geo_group_name(&group.name)?;
    }

    let mut geo = String::new();
    geo.push_str("SetFactory(\"OpenCASCADE\");\n");
    geo.push_str("Box(1) = {0, 0, 0, 1, 1, 1};\n");
    for group in &spec.physical_groups {
        geo.push_str(&format!("Physical Volume(\"{}\") = {{1}};\n", group.name));
    }
    geo.push_str(&format!("Mesh.CharacteristicLengthMax = {h_max};\n"));
    if let Some(h_min_value) = h_min {
        geo.push_str(&format!("Mesh.CharacteristicLengthMin = {h_min_value};\n"));
    }
    Ok(geo)
}

/// Returns the sorted, deduplicated `physical_tag` values present on any element.
pub fn physical_groups_of(mesh: &StructMesh) -> Vec<String> {
    let mut groups: Vec<String> = Vec::new();
    for element in &mesh.elements {
        if let Some(tag) = &element.physical_tag {
            if !groups.contains(tag) {
                groups.push(tag.clone());
            }
        }
    }
    groups.sort();
    groups.dedup();
    groups
}

/// Checks that every declared physical group appears in the mesh.
pub fn verify_physical_groups(
    mesh: &StructMesh,
    declared: &[MeshPhysicalGroup],
) -> Result<(), MeshError> {
    let found = physical_groups_of(mesh);
    for group in declared {
        if !found.iter().any(|name| name == &group.name) {
            return Err(MeshError::InvalidMesh(format!(
                "declared physical group {:?} (dimension {}) not found in mesh; groups actually found: {:?}",
                group.name, group.dimension, found
            )));
        }
    }
    Ok(())
}

/// End-to-end mesh contract: writes the box `.geo`, runs external Gmsh,
/// parses the `.msh2` output back, verifies physical groups, and returns
/// the mesh together with a receipt recording how it was produced.
///
/// `named_selections` / `material_assignments` are the scene's F12
/// fields: assignments whose selection targets a physical group declared
/// in `spec` are echoed in the receipt as (selection, material) pairs.
/// Assignments targeting aircraft components are not mesh data and are
/// never echoed here.
pub fn generate_mesh(
    spec: &MeshSpec,
    geo_path: &Path,
    out_msh: &Path,
    named_selections: &[NamedSelection],
    material_assignments: &[MaterialAssignment],
) -> Result<(StructMesh, MeshReceipt), MeshError> {
    let geo_text = generate_box_geo(spec)?;
    std::fs::write(geo_path, &geo_text).map_err(|source| MeshError::Io {
        path: geo_path.display().to_string(),
        source,
    })?;

    let gmsh_runtime_version = gmsh_version()?;

    let gmsh_argv = vec![
        "gmsh".to_string(),
        geo_path.display().to_string(),
        "-3".to_string(),
        "-format".to_string(),
        "msh2".to_string(),
        "-o".to_string(),
        out_msh.display().to_string(),
    ];
    run_gmsh_external(geo_path, out_msh, 3)?;

    let mesh = load_gmsh_msh2(out_msh)?;
    verify_physical_groups(&mesh, &spec.physical_groups)?;

    let version_mismatch_warning = if gmsh_runtime_version != GMSH_PINNED_VERSION {
        Some(format!(
            "gmsh runtime version '{gmsh_runtime_version}' does not match pinned version '{GMSH_PINNED_VERSION}'"
        ))
    } else {
        None
    };

    let receipt = MeshReceipt {
        gmsh_argv,
        gmsh_runtime_version,
        gmsh_pinned_version: GMSH_PINNED_VERSION.to_string(),
        version_mismatch_warning,
        geo_path: geo_path.display().to_string(),
        msh_path: out_msh.display().to_string(),
        format: "msh2".to_string(),
        node_count: mesh.nodes.len(),
        element_count: mesh.elements.len(),
        physical_groups: physical_groups_of(&mesh),
        material_assignments: group_material_assignments(
            spec,
            named_selections,
            material_assignments,
        ),
    };

    Ok((mesh, receipt))
}

/// Material assignments whose selections target a physical group
/// declared in `spec`, as (selection, material) pairs in scene order.
/// Component-targeted assignments and assignments naming a selection
/// that does not exist are not mesh data and are skipped.
fn group_material_assignments(
    spec: &MeshSpec,
    named_selections: &[NamedSelection],
    material_assignments: &[MaterialAssignment],
) -> Vec<(String, String)> {
    material_assignments
        .iter()
        .filter_map(|assignment| {
            let selection = named_selections
                .iter()
                .find(|sel| sel.name == assignment.selection)?;
            let SelectionTarget::PhysicalGroup { group } = &selection.target else {
                return None;
            };
            if !spec
                .physical_groups
                .iter()
                .any(|declared| &declared.name == group)
            {
                return None;
            }
            Some((assignment.selection.clone(), assignment.material.clone()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use blackbird_core::scene::MeshSizeField;

    #[test]
    fn duplicate_element_ids_are_invalid() {
        // Loads and results name elements by id; a duplicate makes the
        // target of a load (and the meaning of a result row) ambiguous.
        let mesh = StructMesh {
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            elements: vec![
                ElementRecord {
                    id: 7,
                    kind: ElementKind::Beam2,
                    nodes: vec![0, 1],
                    physical_tag: None,
                },
                ElementRecord {
                    id: 7,
                    kind: ElementKind::Beam2,
                    nodes: vec![1, 2],
                    physical_tag: None,
                },
            ],
            node_sets: Default::default(),
            element_sets: Default::default(),
        };
        let rep = mesh.validate();
        assert!(!rep.valid);
        assert!(
            rep.errors.iter().any(|e| e.contains("element id 7")),
            "{:?}",
            rep.errors
        );
    }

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

    #[test]
    fn rejects_gmsh_v4_format_loudly() {
        // A v4 file has a different section layout; before the version
        // check it parsed to an empty mesh and validated as "valid".
        let sample = "\
$MeshFormat
4.1 0 8
$EndMeshFormat
$Nodes
1 4 1 4
1 1 0
4
1 0.0 0.0 0.0
2 1.0 0.0 0.0
3 1.0 1.0 0.0
4 0.0 1.0 0.0
$EndNodes
";
        let err = parse_gmsh_msh2(sample).expect_err("v4 must fail");
        let msg = err.to_string();
        assert!(msg.contains("4.1"), "error should name the version: {msg}");
    }

    #[test]
    fn rejects_binary_gmsh_format_loudly() {
        let sample = "$MeshFormat\n2.2 1 8\n$EndMeshFormat\n";
        let err = parse_gmsh_msh2(sample).expect_err("binary must fail");
        assert!(err.to_string().contains("ASCII"), "got: {err}");
    }

    #[test]
    fn box_geo_contains_h_max_and_physical_lines() {
        let spec = MeshSpec {
            size_field: MeshSizeField::Uniform {
                h_max: 0.5,
                h_min: None,
            },
            physical_groups: vec![MeshPhysicalGroup {
                name: "solid".to_string(),
                dimension: 3,
            }],
        };
        let geo = generate_box_geo(&spec).unwrap();
        assert!(geo.contains("Box(1) = {0, 0, 0, 1, 1, 1}"));
        assert!(geo.contains("Physical Volume(\"solid\") = {1}"));
        assert!(geo.contains("Mesh.CharacteristicLengthMax = 0.5"));
    }

    #[test]
    fn box_geo_rejects_non_volume_group() {
        let spec = MeshSpec {
            size_field: MeshSizeField::Uniform {
                h_max: 0.5,
                h_min: None,
            },
            physical_groups: vec![MeshPhysicalGroup {
                name: "wall".to_string(),
                dimension: 2,
            }],
        };
        let err = generate_box_geo(&spec).unwrap_err();
        assert!(err.to_string().contains("wall"));
    }

    #[test]
    fn box_geo_rejects_group_name_with_quote() {
        let spec = MeshSpec {
            size_field: MeshSizeField::Uniform {
                h_max: 0.5,
                h_min: None,
            },
            physical_groups: vec![MeshPhysicalGroup {
                name: "so\"lid".to_string(),
                dimension: 3,
            }],
        };
        let err = generate_box_geo(&spec).unwrap_err();
        // The name is Debug-formatted in the message, so the quote is
        // escaped there; assert on the stable wording instead.
        assert!(err.to_string().contains("cannot appear in a .geo string literal"));
        assert!(err.to_string().contains("so"));
    }

    #[test]
    fn box_geo_rejects_group_name_with_newline_and_backslash() {
        for bad in ["so\nlid", "so\rlid", "so\\lid"] {
            let spec = MeshSpec {
                size_field: MeshSizeField::Uniform {
                    h_max: 0.5,
                    h_min: None,
                },
                physical_groups: vec![MeshPhysicalGroup {
                    name: bad.to_string(),
                    dimension: 3,
                }],
            };
            assert!(generate_box_geo(&spec).is_err(), "name {bad:?}");
        }
    }

    #[test]
    fn box_geo_rejects_empty_group_name() {
        let spec = MeshSpec {
            size_field: MeshSizeField::Uniform {
                h_max: 0.5,
                h_min: None,
            },
            physical_groups: vec![MeshPhysicalGroup {
                name: String::new(),
                dimension: 3,
            }],
        };
        let err = generate_box_geo(&spec).unwrap_err();
        assert!(err.to_string().contains("must not be empty"));
    }

    #[test]
    fn box_geo_rejects_nonpositive_h_max() {
        let spec = MeshSpec {
            size_field: MeshSizeField::Uniform {
                h_max: 0.0,
                h_min: None,
            },
            physical_groups: vec![MeshPhysicalGroup {
                name: "solid".to_string(),
                dimension: 3,
            }],
        };
        assert!(generate_box_geo(&spec).is_err());
    }

    #[test]
    fn mesh_receipt_serializes_with_argv_and_version() {
        let receipt = MeshReceipt {
            gmsh_argv: vec![
                "gmsh".to_string(),
                "case.geo".to_string(),
                "-3".to_string(),
                "-format".to_string(),
                "msh2".to_string(),
                "-o".to_string(),
                "case.msh".to_string(),
            ],
            gmsh_runtime_version: "4.12.1".to_string(),
            gmsh_pinned_version: "4.12.1".to_string(),
            version_mismatch_warning: None,
            geo_path: "case.geo".to_string(),
            msh_path: "case.msh".to_string(),
            format: "msh2".to_string(),
            node_count: 341,
            element_count: 1140,
            physical_groups: vec!["solid".to_string()],
            material_assignments: vec![("solid".to_string(), "Ti-6Al-4V".to_string())],
        };
        let json = serde_json::to_string_pretty(&receipt).unwrap();
        assert!(json.contains("\"gmsh\""));
        assert!(json.contains("\"4.12.1\""));
        assert!(json.contains("\"msh2\""));
        assert!(json.contains("341"));
        assert!(json.contains("Ti-6Al-4V"));
    }

    #[test]
    fn verify_physical_groups_reports_missing_group_by_name() {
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
        let declared = vec![MeshPhysicalGroup {
            name: "solid".to_string(),
            dimension: 3,
        }];
        let err = verify_physical_groups(&mesh, &declared).unwrap_err();
        assert!(err.to_string().contains("solid"));
    }

    #[test]
    fn generate_mesh_box_end_to_end_with_real_gmsh() {
        match std::process::Command::new("gmsh").arg("--version").output() {
            Ok(_) => {}
            Err(_) => {
                eprintln!("skipping generate_mesh integration test: gmsh not installed");
                return;
            }
        }
        let spec = MeshSpec {
            size_field: MeshSizeField::Uniform {
                h_max: 0.5,
                h_min: None,
            },
            physical_groups: vec![MeshPhysicalGroup {
                name: "solid".to_string(),
                dimension: 3,
            }],
        };
        let dir = std::env::temp_dir()
            .join(format!("blackbird_mesh_contract_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (mesh, receipt) = generate_mesh(
            &spec,
            &dir.join("case.geo"),
            &dir.join("case.msh"),
            &[],
            &[],
        )
        .unwrap();
        assert!(!mesh.nodes.is_empty());
        assert!(!mesh.elements.is_empty());
        assert!(receipt.physical_groups.contains(&"solid".to_string()));
        assert_eq!(receipt.gmsh_pinned_version.as_str(), GMSH_PINNED_VERSION);
        assert!(!receipt.gmsh_runtime_version.is_empty());
        assert_eq!(receipt.format.as_str(), "msh2");
        assert!(receipt.material_assignments.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn generate_mesh_echoes_group_material_assignments() {
        match std::process::Command::new("gmsh").arg("--version").output() {
            Ok(_) => {}
            Err(_) => {
                eprintln!("skipping generate_mesh integration test: gmsh not installed");
                return;
            }
        }
        let spec = MeshSpec {
            size_field: MeshSizeField::Uniform {
                h_max: 0.5,
                h_min: None,
            },
            physical_groups: vec![MeshPhysicalGroup {
                name: "solid".to_string(),
                dimension: 3,
            }],
        };
        let selections = vec![
            NamedSelection {
                name: "solid_sel".to_string(),
                target: SelectionTarget::PhysicalGroup {
                    group: "solid".to_string(),
                },
            },
            // Component-targeted assignments are not mesh data: this
            // one must NOT appear in the receipt.
            NamedSelection {
                name: "wing_sel".to_string(),
                target: SelectionTarget::AircraftComponent {
                    component: "main_wing".to_string(),
                },
            },
        ];
        let assignments = vec![
            MaterialAssignment {
                selection: "solid_sel".to_string(),
                material: "Ti-6Al-4V".to_string(),
            },
            MaterialAssignment {
                selection: "wing_sel".to_string(),
                material: "Al 7075-T6".to_string(),
            },
        ];
        let dir = std::env::temp_dir().join(format!("blackbird_mesh_f12_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (_mesh, receipt) = generate_mesh(
            &spec,
            &dir.join("case.geo"),
            &dir.join("case.msh"),
            &selections,
            &assignments,
        )
        .unwrap();
        // The measured box receipt must not change: same counts.
        assert_eq!(receipt.node_count, 341);
        assert_eq!(receipt.element_count, 1140);
        assert_eq!(
            receipt.material_assignments,
            vec![("solid_sel".to_string(), "Ti-6Al-4V".to_string())]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}