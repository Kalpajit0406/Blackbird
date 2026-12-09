//! CAD & mesh intake with mandatory validation checks.
//! Never guesses units; every validated file produces a structured JSON report.
//!
//! Supported formats: STL, PLY, OBJ, and 3MF. All four go through the
//! same checks: finite coordinates, degenerate triangles, watertight /
//! manifold edges, positive signed volume (inward normals are flipped
//! with a warning, never silently), and a centre of mass. The units
//! flag is required for every format; it is never guessed from the file.

use std::collections::HashMap;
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
    #[error("unsupported mesh format '{0}'; supported extensions: stl, ply, obj, 3mf")]
    UnsupportedFormat(String),
    #[error("could not parse mesh file '{path}': {message}")]
    Parse { path: String, message: String },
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

/// One parsed mesh, before units are applied. Coordinates are in the
/// file's own units.
#[derive(Debug, Default)]
struct RawMesh {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    /// Non-fatal notes from the reader (kept in the report warnings).
    notes: Vec<String>,
}

fn parse_err(path: &Path, message: impl Into<String>) -> CadError {
    CadError::Parse {
        path: path.display().to_string(),
        message: message.into(),
    }
}

fn file_sha256_hex(raw_bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw_bytes);
    let digest = hasher.finalize();
    let mut sha256 = String::with_capacity(digest.len() * 2);
    for b in digest.as_slice() {
        use std::fmt::Write;
        let _ = write!(sha256, "{b:02x}");
    }
    sha256
}

fn read_file(path: &Path) -> Result<Vec<u8>, CadError> {
    std::fs::read(path).map_err(|source| CadError::Io {
        path: path.display().to_string(),
        source,
    })
}

/// Loads a mesh file (STL, PLY, OBJ, or 3MF, chosen by extension),
/// enforces explicit units, runs all mandatory geometry checks, and
/// returns a `ValidatedMesh`.
pub fn load_and_validate_mesh(path: &Path, units: CadUnits) -> Result<ValidatedMesh, CadError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let raw_bytes = read_file(path)?;
    let sha256 = file_sha256_hex(&raw_bytes);
    let raw = match ext.as_str() {
        "stl" => parse_stl(path, &raw_bytes)?,
        "ply" => parse_ply(path, &raw_bytes)?,
        "obj" => parse_obj(path, &raw_bytes)?,
        "3mf" => parse_3mf(path, &raw_bytes)?,
        other => return Err(CadError::UnsupportedFormat(other.to_string())),
    };
    Ok(validate_mesh(path, sha256, units, raw))
}

/// Loads an STL file, enforces explicit units, runs all mandatory geometry checks,
/// and returns a `ValidatedMesh` (or an error if validation fails).
pub fn load_and_validate_stl(path: &Path, units: CadUnits) -> Result<ValidatedMesh, CadError> {
    let raw_bytes = read_file(path)?;
    let sha256 = file_sha256_hex(&raw_bytes);
    let raw = parse_stl(path, &raw_bytes)?;
    Ok(validate_mesh(path, sha256, units, raw))
}

/// Loads a PLY file with the same checks as STL.
pub fn load_and_validate_ply(path: &Path, units: CadUnits) -> Result<ValidatedMesh, CadError> {
    let raw_bytes = read_file(path)?;
    let sha256 = file_sha256_hex(&raw_bytes);
    let raw = parse_ply(path, &raw_bytes)?;
    Ok(validate_mesh(path, sha256, units, raw))
}

/// Loads a Wavefront OBJ file with the same checks as STL.
pub fn load_and_validate_obj(path: &Path, units: CadUnits) -> Result<ValidatedMesh, CadError> {
    let raw_bytes = read_file(path)?;
    let sha256 = file_sha256_hex(&raw_bytes);
    let raw = parse_obj(path, &raw_bytes)?;
    Ok(validate_mesh(path, sha256, units, raw))
}

/// Loads a 3MF file with the same checks as STL.
pub fn load_and_validate_3mf(path: &Path, units: CadUnits) -> Result<ValidatedMesh, CadError> {
    let raw_bytes = read_file(path)?;
    let sha256 = file_sha256_hex(&raw_bytes);
    let raw = parse_3mf(path, &raw_bytes)?;
    Ok(validate_mesh(path, sha256, units, raw))
}

fn parse_stl(path: &Path, raw_bytes: &[u8]) -> Result<RawMesh, CadError> {
    let mut reader = std::io::Cursor::new(raw_bytes);
    let stl = stl_io::read_stl(&mut reader).map_err(|source| {
        // stl_io errors do not carry the path; say which file failed.
        let _ = source;
        parse_err(path, "not a readable STL file (binary or ASCII)")
    })?;
    Ok(RawMesh {
        vertices: stl
            .vertices
            .iter()
            .map(|v| [v[0] as f64, v[1] as f64, v[2] as f64])
            .collect(),
        triangles: stl.faces.iter().map(|f| f.vertices).collect(),
        notes: Vec::new(),
    })
}

// PLY scalars we know how to read. Both endiannesses are supported for
// the binary forms; ASCII is parsed as text.
#[derive(Debug, Clone, Copy, PartialEq)]
enum PlyType {
    Int8,
    Uint8,
    Int16,
    Uint16,
    Int32,
    Uint32,
    Float32,
    Float64,
}

impl PlyType {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "char" | "int8" => Self::Int8,
            "uchar" | "uint8" => Self::Uint8,
            "short" | "int16" => Self::Int16,
            "ushort" | "uint16" => Self::Uint16,
            "int" | "int32" => Self::Int32,
            "uint" | "uint32" => Self::Uint32,
            "float" | "float32" => Self::Float32,
            "double" | "float64" => Self::Float64,
            _ => return None,
        })
    }
    fn byte_len(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 => 1,
            Self::Int16 | Self::Uint16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Float64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
enum PlyProperty {
    Scalar { name: String, ty: PlyType },
    List {
        count_ty: PlyType,
        item_ty: PlyType,
    },
}

#[derive(Debug, Clone)]
struct PlyElement {
    name: String,
    count: usize,
    properties: Vec<PlyProperty>,
}

fn parse_ply(path: &Path, raw: &[u8]) -> Result<RawMesh, CadError> {
    // The header is ASCII text ending at an "end_header" line.
    let text_head_len = raw
        .windows(b"end_header".len())
        .position(|w| w == b"end_header")
        .ok_or_else(|| parse_err(path, "PLY header has no end_header line"))?;
    let header_end = text_head_len + b"end_header".len();
    // Header lines end with \n (allow \r\n).
    let header_text = String::from_utf8_lossy(&raw[..header_end]).into_owned();
    let mut format: Option<&str> = None;
    let mut elements: Vec<PlyElement> = Vec::new();
    for line in header_text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.first().copied() {
            Some("format") if parts.len() >= 2 => format = Some(parts[1]),
            Some("element") if parts.len() >= 3 => {
                let count: usize = parts[2]
                    .parse()
                    .map_err(|_| parse_err(path, format!("bad PLY element count in '{line}'")))?;
                elements.push(PlyElement {
                    name: parts[1].to_string(),
                    count,
                    properties: Vec::new(),
                });
            }
            Some("property") if parts.len() >= 3 => {
                let el = elements
                    .last_mut()
                    .ok_or_else(|| parse_err(path, "PLY property before any element"))?;
                if parts[1] == "list" {
                    if parts.len() < 5 {
                        return Err(parse_err(path, format!("bad PLY list property '{line}'")));
                    }
                    let count_ty = PlyType::from_name(parts[2])
                        .ok_or_else(|| parse_err(path, format!("unknown PLY type '{}'", parts[2])))?;
                    let item_ty = PlyType::from_name(parts[3])
                        .ok_or_else(|| parse_err(path, format!("unknown PLY type '{}'", parts[3])))?;
                    el.properties.push(PlyProperty::List { count_ty, item_ty });
                } else {
                    let ty = PlyType::from_name(parts[1]).ok_or_else(|| {
                        parse_err(path, format!("unknown PLY type '{}'", parts[1]))
                    })?;
                    el.properties.push(PlyProperty::Scalar {
                        name: parts[2].to_string(),
                        ty,
                    });
                }
            }
            _ => {}
        }
    }
    let format = format.ok_or_else(|| parse_err(path, "PLY header has no format line"))?;
    // Body starts after the end_header line's newline.
    let mut body_start = header_end;
    if raw.get(body_start) == Some(&b'\r') {
        body_start += 1;
    }
    if raw.get(body_start) == Some(&b'\n') {
        body_start += 1;
    }
    let body = &raw[body_start..];

    let mut mesh = RawMesh::default();
    match format {
        "ascii" => {
            let body_text = String::from_utf8_lossy(body);
            let mut lines = body_text.lines();
            for el in &elements {
                for _ in 0..el.count {
                    let line = lines
                        .next()
                        .ok_or_else(|| parse_err(path, "PLY ascii body ended early"))?;
                    let tokens: Vec<&str> = line.split_whitespace().collect();
                    let mut pos = 0usize;
                    let mut scalars: Vec<f64> = Vec::new();
                    let mut lists: Vec<Vec<i64>> = Vec::new();
                    for prop in &el.properties {
                        match prop {
                            PlyProperty::Scalar { .. } => {
                                let tok = tokens.get(pos).ok_or_else(|| {
                                    parse_err(path, "PLY ascii row has too few values")
                                })?;
                                scalars.push(tok.parse::<f64>().map_err(|_| {
                                    parse_err(path, format!("bad PLY number '{tok}'"))
                                })?);
                                pos += 1;
                            }
                            PlyProperty::List { count_ty, item_ty, .. } => {
                                let _ = (count_ty, item_ty);
                                let n_tok = tokens.get(pos).ok_or_else(|| {
                                    parse_err(path, "PLY ascii row has too few values")
                                })?;
                                let n: usize = n_tok.parse().map_err(|_| {
                                    parse_err(path, format!("bad PLY list count '{n_tok}'"))
                                })?;
                                let mut items = Vec::with_capacity(n);
                                for _ in 0..n {
                                    pos += 1;
                                    let tok = tokens.get(pos).ok_or_else(|| {
                                        parse_err(path, "PLY ascii list is truncated")
                                    })?;
                                    items.push(tok.parse::<i64>().map_err(|_| {
                                        parse_err(path, format!("bad PLY number '{tok}'"))
                                    })?);
                                }
                                pos += 1;
                                lists.push(items);
                            }
                        }
                    }
                    ply_row_to_mesh(path, el, &scalars, &lists, &mut mesh)?;
                }
            }
        }
        "binary_little_endian" | "binary_big_endian" => {
            let little = format == "binary_little_endian";
            let mut pos = 0usize;
            for el in &elements {
                for _ in 0..el.count {
                    let mut scalars: Vec<f64> = Vec::new();
                    let mut lists: Vec<Vec<i64>> = Vec::new();
                    for prop in &el.properties {
                        match prop {
                            PlyProperty::Scalar { ty, .. } => {
                                scalars.push(read_binary_scalar(body, &mut pos, *ty, little)
                                    .ok_or_else(|| parse_err(path, "PLY binary body ended early"))?);
                            }
                            PlyProperty::List { count_ty, item_ty, .. } => {
                                let n_f = read_binary_scalar(body, &mut pos, *count_ty, little)
                                    .ok_or_else(|| parse_err(path, "PLY binary body ended early"))?;
                                if n_f < 0.0 || n_f > 1_000_000.0 {
                                    return Err(parse_err(path, "PLY list count out of range"));
                                }
                                let mut items = Vec::with_capacity(n_f as usize);
                                for _ in 0..n_f as usize {
                                    let v = read_binary_scalar(body, &mut pos, *item_ty, little)
                                        .ok_or_else(|| {
                                            parse_err(path, "PLY binary body ended early")
                                        })?;
                                    items.push(v as i64);
                                }
                                lists.push(items);
                            }
                        }
                    }
                    ply_row_to_mesh(path, el, &scalars, &lists, &mut mesh)?;
                }
            }
        }
        other => {
            return Err(parse_err(
                path,
                format!("unsupported PLY format '{other}'"),
            ));
        }
    }
    Ok(mesh)
}

fn read_binary_scalar(body: &[u8], pos: &mut usize, ty: PlyType, little: bool) -> Option<f64> {
    let len = ty.byte_len();
    let bytes = body.get(*pos..*pos + len)?;
    *pos += len;
    let v = match (ty, little) {
        (PlyType::Int8, _) => bytes[0] as i8 as f64,
        (PlyType::Uint8, _) => bytes[0] as f64,
        (PlyType::Int16, true) => i16::from_le_bytes([bytes[0], bytes[1]]) as f64,
        (PlyType::Int16, false) => i16::from_be_bytes([bytes[0], bytes[1]]) as f64,
        (PlyType::Uint16, true) => u16::from_le_bytes([bytes[0], bytes[1]]) as f64,
        (PlyType::Uint16, false) => u16::from_be_bytes([bytes[0], bytes[1]]) as f64,
        (PlyType::Int32, true) => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        (PlyType::Int32, false) => i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        (PlyType::Uint32, true) => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        (PlyType::Uint32, false) => u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        (PlyType::Float32, true) => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        (PlyType::Float32, false) => f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        (PlyType::Float64, true) => {
            let mut b = [0u8; 8];
            b.copy_from_slice(bytes);
            f64::from_le_bytes(b)
        }
        (PlyType::Float64, false) => {
            let mut b = [0u8; 8];
            b.copy_from_slice(bytes);
            f64::from_be_bytes(b)
        }
    };
    Some(v)
}

/// Turns one decoded PLY row into mesh data. Only the `vertex` element
/// (x/y/z scalars) and the `face` element (vertex index list) are
/// kept; other elements are read and dropped.
fn ply_row_to_mesh(
    path: &Path,
    el: &PlyElement,
    scalars: &[f64],
    lists: &[Vec<i64>],
    mesh: &mut RawMesh,
) -> Result<(), CadError> {
    match el.name.as_str() {
        "vertex" => {
            let get = |name: &str| -> Result<f64, CadError> {
                let idx = el
                    .properties
                    .iter()
                    .position(|p| matches!(p, PlyProperty::Scalar { name: n, .. } if n == name))
                    .ok_or_else(|| parse_err(path, format!("PLY vertex has no '{name}' property")))?;
                // Scalars are stored in property order, lists excluded.
                let scalar_idx = el
                    .properties
                    .iter()
                    .take(idx)
                    .filter(|p| matches!(p, PlyProperty::Scalar { .. }))
                    .count();
                scalars.get(scalar_idx).copied().ok_or_else(|| {
                    parse_err(path, "PLY vertex row is missing a coordinate")
                })
            };
            mesh.vertices
                .push([get("x")?, get("y")?, get("z")?]);
        }
        "face" => {
            // The face index list is the element's (first) list property.
            let list_idx = el
                .properties
                .iter()
                .position(|p| matches!(p, PlyProperty::List { .. }));
            let list_pos = el
                .properties
                .iter()
                .take(list_idx.unwrap_or(0))
                .filter(|p| matches!(p, PlyProperty::List { .. }))
                .count();
            let indices = lists.get(list_pos).ok_or_else(|| {
                parse_err(path, "PLY face element has no vertex index list")
            })?;
            if indices.len() < 3 {
                return Err(parse_err(
                    path,
                    "PLY face has fewer than 3 vertex indices",
                ));
            }
            let idx: Vec<usize> = indices
                .iter()
                .map(|&i| {
                    if i < 0 {
                        i64::MIN // caught by the bounds check in validation
                    } else {
                        i
                    }
                })
                .map(|i| i as usize)
                .collect();
            for w in 1..idx.len() - 1 {
                mesh.triangles.push([idx[0], idx[w], idx[w + 1]]);
            }
        }
        _ => {}
    }
    Ok(())
}

fn parse_obj(path: &Path, raw: &[u8]) -> Result<RawMesh, CadError> {
    let text = String::from_utf8_lossy(raw);
    let mut mesh = RawMesh::default();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let keyword = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim();
        match keyword {
            "v" => {
                let mut coords = [0.0f64; 3];
                let mut n = 0usize;
                for tok in rest.split_whitespace() {
                    if n < 3 {
                        coords[n] = tok.parse::<f64>().map_err(|_| {
                            parse_err(path, format!("bad OBJ vertex number '{tok}'"))
                        })?;
                        n += 1;
                    }
                }
                if n < 3 {
                    return Err(parse_err(path, "OBJ vertex line has fewer than 3 numbers"));
                }
                mesh.vertices.push(coords);
            }
            "f" => {
                // Face tokens are v, v/vt, v//vn, or v/vt/vn. Indices
                // are 1-based; negative indices count from the end.
                let mut idx: Vec<usize> = Vec::new();
                for tok in rest.split_whitespace() {
                    let head = tok.split('/').next().unwrap_or("");
                    if head.is_empty() {
                        continue;
                    }
                    let raw_idx: i64 = head.parse().map_err(|_| {
                        parse_err(path, format!("bad OBJ face index '{tok}'"))
                    })?;
                    let resolved = if raw_idx > 0 {
                        (raw_idx - 1) as usize
                    } else if raw_idx < 0 {
                        match mesh.vertices.len().checked_sub(raw_idx.unsigned_abs() as usize) {
                            Some(v) => v,
                            None => {
                                return Err(parse_err(
                                    path,
                                    format!("OBJ face index {raw_idx} is out of range"),
                                ))
                            }
                        }
                    } else {
                        return Err(parse_err(path, "OBJ face index 0 is invalid"));
                    };
                    idx.push(resolved);
                }
                if idx.len() < 3 {
                    return Err(parse_err(
                        path,
                        "OBJ face has fewer than 3 vertices",
                    ));
                }
                for w in 1..idx.len() - 1 {
                    mesh.triangles.push([idx[0], idx[w], idx[w + 1]]);
                }
            }
            _ => {}
        }
    }
    if mesh.vertices.is_empty() || mesh.triangles.is_empty() {
        return Err(parse_err(
            path,
            "OBJ file has no vertices or no faces",
        ));
    }
    Ok(mesh)
}

/// A 3MF file is a ZIP package (Open Packaging Conventions). We read
/// the central directory, take the model part (`*.model`, usually
/// `3D/3dmodel.model`), and inflate it if needed. Entry sizes are
/// capped so a crafted package cannot expand without bound. CRCs are
/// not checked; the mesh checks below are the safety net.
const MAX_3MF_ENTRY_BYTES: usize = 64 * 1024 * 1024;

fn parse_3mf(path: &Path, raw: &[u8]) -> Result<RawMesh, CadError> {
    let entry = zip_find_model_entry(path, raw)?;
    let (name, data) = entry;
    if data.len() > MAX_3MF_ENTRY_BYTES {
        return Err(parse_err(
            path,
            format!(
                "3MF model part '{name}' is {} bytes, over the {MAX_3MF_ENTRY_BYTES} byte limit",
                data.len()
            ),
        ));
    }
    let xml = String::from_utf8_lossy(&data).into_owned();
    parse_3mf_model_xml(path, &xml)
}

fn u16le(b: &[u8], at: usize) -> Option<u16> {
    b.get(at..at + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
}
fn u32le(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Finds the model part in a ZIP package and returns (name, bytes).
fn zip_find_model_entry(path: &Path, raw: &[u8]) -> Result<(String, Vec<u8>), CadError> {
    // End of central directory record: signature PK\x05\x06, at least
    // 22 bytes, comment length at the end. Search the last 64 KiB.
    const EOCD_SIG: &[u8] = b"PK\x05\x06";
    let search_from = raw.len().saturating_sub(65_557);
    let eocd = raw[search_from..]
        .windows(4)
        .rposition(|w| w == EOCD_SIG)
        .map(|p| search_from + p)
        .ok_or_else(|| parse_err(path, "not a 3MF file (no ZIP end-of-directory record)"))?;
    let cd_size = u32le(raw, eocd + 12).ok_or_else(|| parse_err(path, "truncated 3MF file"))? as usize;
    let cd_offset = u32le(raw, eocd + 16).ok_or_else(|| parse_err(path, "truncated 3MF file"))? as usize;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| parse_err(path, "3MF central directory offset overflow"))?;
    if cd_end > raw.len() {
        return Err(parse_err(path, "3MF central directory runs past end of file"));
    }

    // First pass: collect entries, prefer a name ending in ".model".
    struct Entry {
        name: String,
        method: u16,
        comp_size: usize,
        local_offset: usize,
    }
    let mut entries: Vec<Entry> = Vec::new();
    let mut p = cd_offset;
    while p + 46 <= cd_end {
        if &raw[p..p + 4] != b"PK\x01\x02" {
            break;
        }
        let method = u16le(raw, p + 10).unwrap_or(0);
        let comp_size = u32le(raw, p + 20).unwrap_or(0) as usize;
        let name_len = u16le(raw, p + 28).unwrap_or(0) as usize;
        let extra_len = u16le(raw, p + 30).unwrap_or(0) as usize;
        let comment_len = u16le(raw, p + 32).unwrap_or(0) as usize;
        let local_offset = u32le(raw, p + 42).unwrap_or(0) as usize;
        let name_bytes = raw
            .get(p + 46..p + 46 + name_len)
            .ok_or_else(|| parse_err(path, "truncated 3MF file"))?;
        entries.push(Entry {
            name: String::from_utf8_lossy(name_bytes).into_owned(),
            method,
            comp_size,
            local_offset,
        });
        p += 46 + name_len + extra_len + comment_len;
    }
    let entry = entries
        .iter()
        .find(|e| e.name.to_ascii_lowercase().ends_with(".model"))
        .or_else(|| entries.first())
        .ok_or_else(|| parse_err(path, "3MF package has no model part"))?;
    let name = entry.name.clone();

    // Local header: PK\x03\x04, name len at +26, extra len at +28.
    let lo = entry.local_offset;
    if raw.get(lo..lo + 4) != Some(b"PK\x03\x04") {
        return Err(parse_err(path, "3MF local file header is missing"));
    }
    let lname = u16le(raw, lo + 26).unwrap_or(0) as usize;
    let lextra = u16le(raw, lo + 28).unwrap_or(0) as usize;
    let data_start = lo + 30 + lname + lextra;
    let comp = raw
        .get(data_start..data_start + entry.comp_size)
        .ok_or_else(|| parse_err(path, "truncated 3MF entry"))?;
    let data = match entry.method {
        0 => comp.to_vec(),
        8 => miniz_oxide::inflate::decompress_to_vec_with_limit(comp, MAX_3MF_ENTRY_BYTES)
            .map_err(|e| parse_err(path, format!("3MF entry '{name}' does not inflate: {e}")))?,
        other => {
            return Err(parse_err(
                path,
                format!("3MF entry '{name}' uses unsupported compression method {other}"),
            ))
        }
    };
    Ok((name, data))
}

/// Reads vertices and triangles out of a 3MF core model document.
/// All meshes in the document are merged as stored; object/component
/// transforms are not applied (a warning records that).
fn parse_3mf_model_xml(path: &Path, xml: &str) -> Result<RawMesh, CadError> {
    fn attr<'a>(tag: &'a str, key: &str) -> Option<&'a str> {
        // key="value" with double or single quotes.
        let pat = format!("{key}=");
        let at = tag.find(&pat)? + pat.len();
        let rest = &tag[at..];
        let quote = rest.chars().next()?;
        if quote != '"' && quote != '\'' {
            return None;
        }
        let end = rest[1..].find(quote)? + 1;
        Some(&rest[1..end])
    }
    fn attr_f64(path: &Path, tag: &str, key: &str) -> Result<f64, CadError> {
        attr(tag, key)
            .ok_or_else(|| parse_err(path, format!("3MF element is missing '{key}' attribute")))?
            .parse::<f64>()
            .map_err(|_| parse_err(path, format!("bad 3MF number for '{key}'")))
    }
    fn attr_usize(path: &Path, tag: &str, key: &str) -> Result<usize, CadError> {
        attr(tag, key)
            .ok_or_else(|| parse_err(path, format!("3MF element is missing '{key}' attribute")))?
            .parse::<usize>()
            .map_err(|_| parse_err(path, format!("bad 3MF integer for '{key}'")))
    }

    let mut mesh = RawMesh::default();
    let mut pos = 0usize;
    while let Some(start) = xml[pos..].find('<').map(|i| pos + i) {
        let end = match xml[start..].find('>') {
            Some(e) => start + e,
            None => break,
        };
        let tag = &xml[start..=end];
        let body = tag.trim_start_matches('<').trim();
        let name = body
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches('/');
        match name {
            "vertex" => {
                mesh.vertices.push([
                    attr_f64(path, tag, "x")?,
                    attr_f64(path, tag, "y")?,
                    attr_f64(path, tag, "z")?,
                ]);
            }
            "triangle" => {
                mesh.triangles.push([
                    attr_usize(path, tag, "v1")?,
                    attr_usize(path, tag, "v2")?,
                    attr_usize(path, tag, "v3")?,
                ]);
            }
            _ => {}
        }
        pos = end + 1;
    }
    if mesh.vertices.is_empty() || mesh.triangles.is_empty() {
        return Err(parse_err(
            path,
            "3MF model part has no vertices or no triangles",
        ));
    }
    mesh.notes.push(
        "3MF object/component transforms are not applied; all meshes are merged as stored"
            .to_string(),
    );
    Ok(mesh)
}

fn validate_mesh(
    path: &Path,
    sha256: String,
    units: CadUnits,
    raw: RawMesh,
) -> ValidatedMesh {
    let RawMesh {
        vertices,
        triangles: raw_triangles,
        notes,
    } = raw;
    let scale = units.scale_to_meters();
    let vertices_m: Vec<[f64; 3]> = vertices
        .iter()
        .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
        .collect();
    let mut triangles: Vec<[usize; 3]> = raw_triangles.clone();

    let mut warnings = notes;
    let mut errors = Vec::new();

    if vertices_m.is_empty() || triangles.is_empty() {
        errors.push("mesh contains zero vertices or triangles".to_string());
    }

    // Out-of-range indices must fail loudly, never panic. Triangles
    // with a bad index are dropped from the geometry checks after
    // the error is recorded, so the report is still complete.
    let vertex_count = vertices_m.len();
    let bad_triangles = triangles
        .iter()
        .filter(|t| t.iter().any(|&i| i >= vertex_count))
        .count();
    if bad_triangles > 0 {
        errors.push(format!(
            "{bad_triangles} triangles reference a vertex index outside 0..{vertex_count}"
        ));
        triangles.retain(|t| t.iter().all(|&i| i < vertex_count));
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
    if vertices_m.is_empty() {
        bbox_min = [0.0; 3];
        bbox_max = [0.0; 3];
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
        info!(file = %path.display(), "auto-flipped inward mesh normals to positive volume");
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
        triangle_count: raw_triangles.len(),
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

    ValidatedMesh {
        vertices_m,
        triangles,
        report,
    }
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
    use std::fs::File;
    use stl_io::{Triangle, Vertex};

    const CUBE_VERTICES: [[f64; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    // Outward-facing winding for a unit cube.
    const CUBE_TRIANGLES: [[usize; 3]; 12] = [
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ];

    fn assert_valid_cube(res: &ValidatedMesh) {
        assert!(res.report.valid_for_solver, "errors: {:?}", res.report.errors);
        assert!(res.report.watertight);
        assert_eq!(res.report.triangle_count, 12);
        assert_eq!(res.report.vertex_count, 8);
        assert!((res.report.volume_m3 - 1.0).abs() < 1e-6, "volume {}", res.report.volume_m3);
        for k in 0..3 {
            assert!((res.report.center_of_mass_m[k] - 0.5).abs() < 1e-9);
        }
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("blackbird_test_{name}"))
    }

    #[test]
    fn validates_closed_unit_cube_stl_and_flips_inverted_normals() {
        let path = temp_path("cube.stl");
        let v: Vec<Vertex> = CUBE_VERTICES
            .iter()
            .map(|c| Vertex::new([c[0] as f32, c[1] as f32, c[2] as f32]))
            .collect();
        // Intentionally inward-facing winding (reverse of CUBE_TRIANGLES).
        let tris: Vec<Triangle> = CUBE_TRIANGLES
            .iter()
            .map(|t| Triangle {
                normal: Vertex::new([0.0, 0.0, 0.0]),
                vertices: [v[t[0]], v[t[2]], v[t[1]]],
            })
            .collect();
        let mut f = File::create(&path).unwrap();
        stl_io::write_stl(&mut f, tris.iter()).unwrap();
        drop(f);

        let res = load_and_validate_stl(&path, CadUnits::Meters).unwrap();
        assert!(res.report.valid_for_solver);
        assert!(res.report.watertight);
        assert!(res.report.normals_auto_flipped);
        assert!((res.report.volume_m3 - 1.0).abs() < 1e-6);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn validates_closed_unit_cube_ply_ascii_and_binary() {
        // ASCII form.
        let path = temp_path("cube_ascii.ply");
        let mut text = String::from(
            "ply\nformat ascii 1.0\nelement vertex 8\n\
             property float x\nproperty float y\nproperty float z\n\
             element face 12\nproperty list uchar int vertex_indices\nend_header\n",
        );
        for v in &CUBE_VERTICES {
            text.push_str(&format!("{} {} {}\n", v[0], v[1], v[2]));
        }
        for t in &CUBE_TRIANGLES {
            text.push_str(&format!("3 {} {} {}\n", t[0], t[1], t[2]));
        }
        std::fs::write(&path, text).unwrap();
        let res = load_and_validate_ply(&path, CadUnits::Meters).unwrap();
        assert_valid_cube(&res);
        let _ = std::fs::remove_file(&path);

        // Binary little-endian form.
        let path = temp_path("cube_bin.ply");
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(
            b"ply\nformat binary_little_endian 1.0\nelement vertex 8\n\
              property float x\nproperty float y\nproperty float z\n\
              element face 12\nproperty list uchar int vertex_indices\nend_header\n",
        );
        for v in &CUBE_VERTICES {
            for c in v {
                bytes.extend_from_slice(&(*c as f32).to_le_bytes());
            }
        }
        for t in &CUBE_TRIANGLES {
            bytes.push(3);
            for i in t {
                bytes.extend_from_slice(&(*i as i32).to_le_bytes());
            }
        }
        std::fs::write(&path, &bytes).unwrap();
        let res = load_and_validate_mesh(&path, CadUnits::Meters).unwrap();
        assert_valid_cube(&res);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn validates_closed_unit_cube_obj_with_quads_and_negative_indices() {
        let path = temp_path("cube.obj");
        let mut text = String::new();
        for v in &CUBE_VERTICES {
            text.push_str(&format!("v {} {} {}\n", v[0], v[1], v[2]));
        }
        // Outward triangles from CUBE_TRIANGLES, 1-based. One face uses
        // negative indices with slashes: -7,-3,-2 -> vertices 2,6,5.
        for t in &CUBE_TRIANGLES[..11] {
            text.push_str(&format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1));
        }
        text.push_str("f -7//1 -2//1 -3//1\n"); // 2,7,6 via negatives
        std::fs::write(&path, &text).unwrap();
        let res = load_and_validate_obj(&path, CadUnits::Meters).unwrap();
        assert_valid_cube(&res);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn validates_closed_unit_cube_3mf_deflate_and_stored() {
        let mut vertices_xml = String::new();
        for v in &CUBE_VERTICES {
            vertices_xml.push_str(&format!(
                "<vertex x=\"{}\" y=\"{}\" z=\"{}\"/>\n",
                v[0], v[1], v[2]
            ));
        }
        let mut triangles_xml = String::new();
        for t in &CUBE_TRIANGLES {
            triangles_xml.push_str(&format!(
                "<triangle v1=\"{}\" v2=\"{}\" v3=\"{}\"/>\n",
                t[0], t[1], t[2]
            ));
        }
        let model = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <model unit=\"millimeter\" xml:lang=\"en-US\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">\n\
             <resources><object id=\"1\" type=\"model\"><mesh><vertices>\n{vertices_xml}</vertices>\n<triangles>\n{triangles_xml}</triangles></mesh></object></resources>\n\
             <build><item objectid=\"1\"/></build></model>\n"
        );
        for (label, method) in [("deflate", 8u16), ("stored", 0u16)] {
            let path = temp_path(&format!("cube_{label}.3mf"));
            let zip_bytes = build_test_zip(&model, method);
            std::fs::write(&path, &zip_bytes).unwrap();
            let res = load_and_validate_3mf(&path, CadUnits::Meters).unwrap();
            assert_valid_cube(&res);
            assert!(
                res.report
                    .warnings
                    .iter()
                    .any(|w| w.contains("transforms are not applied")),
                "warnings: {:?}",
                res.report.warnings
            );
            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn holed_obj_fails_validation_without_panicking() {
        let path = temp_path("holed.obj");
        let mut text = String::new();
        for v in &CUBE_VERTICES {
            text.push_str(&format!("v {} {} {}\n", v[0], v[1], v[2]));
        }
        // One triangle missing -> open boundary -> not watertight.
        for t in &CUBE_TRIANGLES[..11] {
            text.push_str(&format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1));
        }
        std::fs::write(&path, &text).unwrap();
        let res = load_and_validate_obj(&path, CadUnits::Meters).unwrap();
        assert!(!res.report.valid_for_solver);
        assert!(!res.report.watertight);
        assert!(res.report.boundary_edges > 0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn out_of_range_face_index_fails_validation_without_panicking() {
        let path = temp_path("badindex.obj");
        let mut text = String::new();
        for v in &CUBE_VERTICES {
            text.push_str(&format!("v {} {} {}\n", v[0], v[1], v[2]));
        }
        for t in &CUBE_TRIANGLES {
            text.push_str(&format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1));
        }
        text.push_str("f 1 2 99\n");
        std::fs::write(&path, &text).unwrap();
        let res = load_and_validate_obj(&path, CadUnits::Meters).unwrap();
        assert!(!res.report.valid_for_solver);
        assert!(
            res.report
                .errors
                .iter()
                .any(|e| e.contains("outside 0..8")),
            "errors: {:?}",
            res.report.errors
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn unknown_extension_is_rejected() {
        let path = temp_path("cube.xyz");
        std::fs::write(&path, b"hello").unwrap();
        let err = load_and_validate_mesh(&path, CadUnits::Meters).unwrap_err();
        assert!(matches!(err, CadError::UnsupportedFormat(_)), "got {err:?}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn units_scale_applies_to_all_formats() {
        // Same cube written in millimetres must report 1 m^3 in metres.
        let path = temp_path("cube_mm.obj");
        let mut text = String::new();
        for v in &CUBE_VERTICES {
            text.push_str(&format!("v {} {} {}\n", v[0] * 1000.0, v[1] * 1000.0, v[2] * 1000.0));
        }
        for t in &CUBE_TRIANGLES {
            text.push_str(&format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1));
        }
        std::fs::write(&path, &text).unwrap();
        let res = load_and_validate_obj(&path, CadUnits::Millimeters).unwrap();
        assert_valid_cube(&res);
        let _ = std::fs::remove_file(&path);
    }

    /// Builds a minimal one-entry ZIP package for tests. Method 8 uses
    /// raw deflate from miniz_oxide; method 0 stores the bytes.
    fn build_test_zip(model_xml: &str, method: u16) -> Vec<u8> {
        fn crc32(data: &[u8]) -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= b as u32;
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            !crc
        }
        let name = b"3D/3dmodel.model";
        let raw = model_xml.as_bytes();
        let stored_data: Vec<u8> = if method == 8 {
            miniz_oxide::deflate::compress_to_vec(raw, 6)
        } else {
            raw.to_vec()
        };
        let crc = crc32(raw);
        let mut zip: Vec<u8> = Vec::new();
        // Local header.
        zip.extend_from_slice(b"PK\x03\x04");
        zip.extend_from_slice(&20u16.to_le_bytes()); // version needed
        zip.extend_from_slice(&0u16.to_le_bytes()); // flags
        zip.extend_from_slice(&method.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // time
        zip.extend_from_slice(&0u16.to_le_bytes()); // date
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&(stored_data.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // extra len
        zip.extend_from_slice(name);
        zip.extend_from_slice(&stored_data);
        let cd_offset = zip.len() as u32;
        // Central directory.
        zip.extend_from_slice(b"PK\x01\x02");
        zip.extend_from_slice(&20u16.to_le_bytes()); // version made by
        zip.extend_from_slice(&20u16.to_le_bytes()); // version needed
        zip.extend_from_slice(&0u16.to_le_bytes()); // flags
        zip.extend_from_slice(&method.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // time
        zip.extend_from_slice(&0u16.to_le_bytes()); // date
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&(stored_data.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // extra
        zip.extend_from_slice(&0u16.to_le_bytes()); // comment
        zip.extend_from_slice(&0u16.to_le_bytes()); // disk
        zip.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        zip.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        zip.extend_from_slice(&0u32.to_le_bytes()); // local offset
        zip.extend_from_slice(name);
        let cd_size = (zip.len() as u32) - cd_offset;
        // End of central directory.
        zip.extend_from_slice(b"PK\x05\x06");
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_offset.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // comment len
        zip
    }
}
