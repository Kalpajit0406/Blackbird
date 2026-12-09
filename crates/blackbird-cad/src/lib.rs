//! CAD & mesh intake with mandatory validation checks.
//! Never guesses units; every validated file produces a structured JSON report.
//!
//! Supported formats: STL, PLY, OBJ, and 3MF. All four go through the
//! same checks: finite coordinates, degenerate triangles, watertight /
//! manifold edges, positive signed volume (inward normals are flipped
//! with a warning, never silently), and a centre of mass. The units
//! flag is required for every format; it is never guessed from the file.
//!
//! The default load only validates. Callers who ask for repair get
//! small fixes (duplicate points, degenerate faces, flipped faces,
//! small holes) applied in memory, each with a line in
//! `report.repairs`. No fix is ever silent, and validation always
//! runs last on the final mesh.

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
    /// One line per repair that was applied. Empty when repair is off
    /// or when nothing needed fixing. The inward-normal flip is
    /// reported here as well as in `normals_auto_flipped`.
    #[serde(default)]
    pub repairs: Vec<String>,
    pub errors: Vec<String>,
    pub valid_for_solver: bool,
}

/// Small, opt-in mesh fixes. All off by default; validation alone
/// never changes the mesh apart from the long-standing inward-normal
/// flip, which is also reported in `repairs`.
#[derive(Debug, Clone, Copy)]
pub struct RepairOptions {
    /// Merge points that are exactly equal, and rebuild the vertex list.
    pub merge_duplicate_vertices: bool,
    /// Drop triangles with a repeated point or zero area.
    pub drop_degenerate_triangles: bool,
    /// Flip a face whose winding disagrees with its neighbours.
    pub fix_orientation: bool,
    /// Fan-fill boundary loops of at most this many edges. 0 disables.
    pub max_hole_edges: usize,
}

impl Default for RepairOptions {
    fn default() -> Self {
        Self {
            merge_duplicate_vertices: false,
            drop_degenerate_triangles: false,
            fix_orientation: false,
            max_hole_edges: 0,
        }
    }
}

impl RepairOptions {
    /// All small fixes on, holes up to 8 edges.
    pub fn small_fixes() -> Self {
        Self {
            merge_duplicate_vertices: true,
            drop_degenerate_triangles: true,
            fix_orientation: true,
            max_hole_edges: 8,
        }
    }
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
/// returns a `ValidatedMesh`. No repair is applied.
pub fn load_and_validate_mesh(path: &Path, units: CadUnits) -> Result<ValidatedMesh, CadError> {
    load_and_repair_mesh(path, units, RepairOptions::default())
}

/// Loads a mesh file, applies the requested small repairs (each one
/// recorded in `report.repairs`), then runs the same checks as a
/// plain load. A repair that cannot make the mesh valid leaves the
/// validation errors in the report; nothing is hidden.
pub fn load_and_repair_mesh(
    path: &Path,
    units: CadUnits,
    repair: RepairOptions,
) -> Result<ValidatedMesh, CadError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let parse: fn(&Path, &[u8]) -> Result<RawMesh, CadError> = match ext.as_str() {
        "stl" => parse_stl,
        "ply" => parse_ply,
        "obj" => parse_obj,
        "3mf" => parse_3mf,
        other => return Err(CadError::UnsupportedFormat(other.to_string())),
    };
    let raw_bytes = read_file(path)?;
    let sha256 = file_sha256_hex(&raw_bytes);
    Ok(validate_mesh(
        path,
        sha256,
        units,
        parse(path, &raw_bytes)?,
        repair,
    ))
}

/// Loads an STL file with the same checks. The extension dispatch in
/// `load_and_validate_mesh` is the preferred entry point.
pub fn load_and_validate_stl(path: &Path, units: CadUnits) -> Result<ValidatedMesh, CadError> {
    let raw_bytes = read_file(path)?;
    let sha256 = file_sha256_hex(&raw_bytes);
    Ok(validate_mesh(
        path,
        sha256,
        units,
        parse_stl(path, &raw_bytes)?,
        RepairOptions::default(),
    ))
}

fn parse_stl(path: &Path, raw_bytes: &[u8]) -> Result<RawMesh, CadError> {
    let mut reader = std::io::Cursor::new(raw_bytes);
    let stl = stl_io::read_stl(&mut reader)
        .map_err(|_| parse_err(path, "not a readable STL file (binary or ASCII)"))?;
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
#[derive(Debug, Clone, Copy)]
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

enum PlyProperty {
    Scalar { name: String, ty: PlyType },
    List {
        count_ty: PlyType,
        item_ty: PlyType,
    },
}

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
            ply_rows(path, &elements, &mut mesh, |el| {
                let line = lines
                    .next()
                    .ok_or_else(|| parse_err(path, "PLY ascii body ended early"))?;
                let tokens: Vec<&str> = line.split_whitespace().collect();
                let mut pos = 0usize;
                let mut scalars = Vec::new();
                let mut lists = Vec::new();
                for prop in &el.properties {
                    match prop {
                        PlyProperty::Scalar { .. } => {
                            let tok = tokens
                                .get(pos)
                                .ok_or_else(|| parse_err(path, "PLY ascii row has too few values"))?;
                            scalars.push(tok.parse::<f64>().map_err(|_| {
                                parse_err(path, format!("bad PLY number '{tok}'"))
                            })?);
                            pos += 1;
                        }
                        PlyProperty::List { .. } => {
                            let tok = tokens
                                .get(pos)
                                .ok_or_else(|| parse_err(path, "PLY ascii row has too few values"))?;
                            let n: usize = tok.parse().map_err(|_| {
                                parse_err(path, format!("bad PLY list count '{tok}'"))
                            })?;
                            let mut items = Vec::with_capacity(n);
                            for _ in 0..n {
                                pos += 1;
                                let tok = tokens
                                    .get(pos)
                                    .ok_or_else(|| parse_err(path, "PLY ascii list is truncated"))?;
                                items.push(tok.parse::<i64>().map_err(|_| {
                                    parse_err(path, format!("bad PLY number '{tok}'"))
                                })?);
                            }
                            pos += 1;
                            lists.push(items);
                        }
                    }
                }
                Ok((scalars, lists))
            })?;
        }
        "binary_little_endian" | "binary_big_endian" => {
            let little = format == "binary_little_endian";
            let mut pos = 0usize;
            ply_rows(path, &elements, &mut mesh, |el| {
                let mut scalars = Vec::new();
                let mut lists = Vec::new();
                for prop in &el.properties {
                    match prop {
                        PlyProperty::Scalar { ty, .. } => scalars.push(
                            read_binary_scalar(body, &mut pos, *ty, little)
                                .ok_or_else(|| parse_err(path, "PLY binary body ended early"))?,
                        ),
                        PlyProperty::List { count_ty, item_ty } => {
                            let n = read_binary_scalar(body, &mut pos, *count_ty, little)
                                .ok_or_else(|| parse_err(path, "PLY binary body ended early"))?;
                            if n < 0.0 || n > 1_000_000.0 {
                                return Err(parse_err(path, "PLY list count out of range"));
                            }
                            let mut items = Vec::with_capacity(n as usize);
                            for _ in 0..n as usize {
                                let v = read_binary_scalar(body, &mut pos, *item_ty, little)
                                    .ok_or_else(|| parse_err(path, "PLY binary body ended early"))?;
                                items.push(v as i64);
                            }
                            lists.push(items);
                        }
                    }
                }
                Ok((scalars, lists))
            })?;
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

/// Calls `read_row` for every element row and converts vertex/face rows.
fn ply_rows(
    path: &Path,
    elements: &[PlyElement],
    mesh: &mut RawMesh,
    mut read_row: impl FnMut(&PlyElement) -> Result<(Vec<f64>, Vec<Vec<i64>>), CadError>,
) -> Result<(), CadError> {
    for el in elements {
        for _ in 0..el.count {
            let (scalars, lists) = read_row(el)?;
            ply_row_to_mesh(path, el, &scalars, &lists, mesh)?;
        }
    }
    Ok(())
}

fn read_binary_scalar(body: &[u8], pos: &mut usize, ty: PlyType, little: bool) -> Option<f64> {
    let len = ty.byte_len();
    let bytes = body.get(*pos..*pos + len)?;
    *pos += len;
    // Rebuild the integer bit pattern, then reinterpret it per type.
    let mut bits: u64 = 0;
    for (i, &b) in bytes.iter().enumerate() {
        let shift = if little { i * 8 } else { (len - 1 - i) * 8 };
        bits |= u64::from(b) << shift;
    }
    Some(match ty {
        PlyType::Int8 => bits as u8 as i8 as f64,
        PlyType::Uint8 => bits as u8 as f64,
        PlyType::Int16 => bits as u16 as i16 as f64,
        PlyType::Uint16 => bits as u16 as f64,
        PlyType::Int32 => bits as u32 as i32 as f64,
        PlyType::Uint32 => bits as u32 as f64,
        PlyType::Float32 => f32::from_bits(bits as u32) as f64,
        PlyType::Float64 => f64::from_bits(bits),
    })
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
            let mut point = [0.0f64; 3];
            let mut found = [false; 3];
            let names = el.properties.iter().filter_map(|p| match p {
                PlyProperty::Scalar { name, .. } => Some(name.as_str()),
                PlyProperty::List { .. } => None,
            });
            for (name, value) in names.zip(scalars.iter()) {
                let slot = match name {
                    "x" => 0,
                    "y" => 1,
                    "z" => 2,
                    _ => continue,
                };
                point[slot] = *value;
                found[slot] = true;
            }
            if !found.iter().all(|&f| f) {
                return Err(parse_err(
                    path,
                    "PLY vertex element needs x, y and z properties",
                ));
            }
            mesh.vertices.push(point);
        }
        "face" => {
            let indices = lists
                .first()
                .ok_or_else(|| parse_err(path, "PLY face element has no vertex index list"))?;
            if indices.len() < 3 {
                return Err(parse_err(path, "PLY face has fewer than 3 vertex indices"));
            }
            // Negative indices become usize::MAX; validation rejects them.
            let idx: Vec<usize> = indices
                .iter()
                .map(|&i| usize::try_from(i).unwrap_or(usize::MAX))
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
                for tok in rest.split_whitespace().take(3) {
                    coords[n] = tok.parse::<f64>().map_err(|_| {
                        parse_err(path, format!("bad OBJ vertex number '{tok}'"))
                    })?;
                    n += 1;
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
                        return Err(parse_err(path, format!("bad OBJ face index '{tok}'")));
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
    Ok(mesh)
}

/// A 3MF file is a ZIP package (Open Packaging Conventions). We read
/// the central directory, take the model part (`*.model`, usually
/// `3D/3dmodel.model`), and inflate it if needed. Entry sizes are
/// capped so a crafted package cannot expand without bound. CRCs are
/// not checked; the mesh checks below are the safety net.
const MAX_3MF_ENTRY_BYTES: usize = 64 * 1024 * 1024;

fn parse_3mf(path: &Path, raw: &[u8]) -> Result<RawMesh, CadError> {
    let (_name, data) = zip_model_entry(path, raw)?;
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

/// Finds the model part (`*.model`) in a ZIP package and returns its bytes.
fn zip_model_entry(path: &Path, raw: &[u8]) -> Result<(String, Vec<u8>), CadError> {
    fn need<T>(value: Option<T>, path: &Path) -> Result<T, CadError> {
        value.ok_or_else(|| parse_err(path, "truncated 3MF file"))
    }
    // End of central directory record: signature PK\x05\x06. Search the last 64 KiB.
    let search_from = raw.len().saturating_sub(65_557);
    let eocd = raw[search_from..]
        .windows(4)
        .rposition(|w| w == b"PK\x05\x06")
        .map(|p| search_from + p)
        .ok_or_else(|| parse_err(path, "not a 3MF file (no ZIP end-of-directory record)"))?;
    let cd_size = need(u32le(raw, eocd + 12), path)? as usize;
    let cd_offset = need(u32le(raw, eocd + 16), path)? as usize;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| parse_err(path, "3MF central directory offset overflow"))?;
    if cd_end > raw.len() {
        return Err(parse_err(path, "3MF central directory runs past end of file"));
    }

    // Walk the central directory; the first name ending in ".model" wins.
    let mut p = cd_offset;
    let entry = loop {
        if p + 46 > cd_end || &raw[p..p + 4] != b"PK\x01\x02" {
            break None;
        }
        let method = need(u16le(raw, p + 10), path)?;
        let comp_size = need(u32le(raw, p + 20), path)? as usize;
        let name_len = need(u16le(raw, p + 28), path)? as usize;
        let extra_len = need(u16le(raw, p + 30), path)? as usize;
        let comment_len = need(u16le(raw, p + 32), path)? as usize;
        let local_offset = need(u32le(raw, p + 42), path)? as usize;
        let name_bytes = need(raw.get(p + 46..p + 46 + name_len), path)?;
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        p += 46 + name_len + extra_len + comment_len;
        if name.to_ascii_lowercase().ends_with(".model") {
            break Some((name, method, comp_size, local_offset));
        }
    };
    let (name, method, comp_size, local_offset) = entry
        .ok_or_else(|| parse_err(path, "3MF package has no model part"))?;

    // Local header: PK\x03\x04, name len at +26, extra len at +28.
    if raw.get(local_offset..local_offset + 4) != Some(b"PK\x03\x04") {
        return Err(parse_err(path, "3MF local file header is missing"));
    }
    let data_start = local_offset
        + 30
        + need(u16le(raw, local_offset + 26), path)? as usize
        + need(u16le(raw, local_offset + 28), path)? as usize;
    let comp = need(raw.get(data_start..data_start + comp_size), path)?;
    let data = match method {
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
        // Attributes are whitespace-separated tokens: key="value".
        let pat = format!("{key}=");
        tag.split_whitespace()
            .find_map(|tok| tok.strip_prefix(&pat))
            .map(|v| {
                v.trim_start_matches(['"', '\''])
                    .trim_end_matches(['"', '\'', '/', '>'])
            })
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
    mesh.notes.push(
        "3MF object/component transforms are not applied; all meshes are merged as stored"
            .to_string(),
    );
    Ok(mesh)
}

/// Applies the requested small repairs to a parsed mesh. Every change
/// adds one line to `repairs`. Order matters: merge points first (it
/// can create degenerate faces), then drop those faces, then fix
/// winding, then fill small holes. Bad indices are left for
/// validation to report; repair never guesses a point.
fn repair_mesh(
    vertices: &mut Vec<[f64; 3]>,
    triangles: &mut Vec<[usize; 3]>,
    options: RepairOptions,
    repairs: &mut Vec<String>,
) {
    if options.merge_duplicate_vertices {
        let mut seen: HashMap<[u64; 3], usize> = HashMap::new();
        let mut remap: Vec<usize> = Vec::with_capacity(vertices.len());
        let mut kept: Vec<[f64; 3]> = Vec::new();
        for v in vertices.iter() {
            // Exact bits: equal points merge, near points do not.
            let key = [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()];
            match seen.get(&key) {
                Some(&first) => remap.push(first),
                None => {
                    let id = kept.len();
                    seen.insert(key, id);
                    kept.push(*v);
                    remap.push(id);
                }
            }
        }
        let merged = vertices.len() - kept.len();
        if merged > 0 {
            for tri in triangles.iter_mut() {
                for slot in tri.iter_mut() {
                    // Repair only touches in-range indices.
                    if let Some(&mapped) = remap.get(*slot) {
                        *slot = mapped;
                    }
                }
            }
            *vertices = kept;
            repairs.push(format!(
                "merged {merged} duplicate vertices ({} -> {} vertices)",
                remap.len(),
                vertices.len()
            ));
        }
    }

    if options.drop_degenerate_triangles {
        let mut kept: Vec<[usize; 3]> = Vec::with_capacity(triangles.len());
        let mut dropped = 0usize;
        for tri in triangles.iter() {
            let degenerate = tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0];
            let zero_area = !degenerate
                && tri.iter().all(|&i| i < vertices.len())
                && triangle_area2(vertices, *tri) < 1e-12;
            if degenerate || zero_area {
                dropped += 1;
            } else {
                kept.push(*tri);
            }
        }
        if dropped > 0 {
            repairs.push(format!("dropped {dropped} degenerate triangles"));
            *triangles = kept;
        }
    }

    if options.fix_orientation {
        fix_orientation(triangles, repairs);
    }

    if options.max_hole_edges > 0 {
        fill_small_holes(triangles, options.max_hole_edges, repairs);
    }
}

/// Makes face winding agree across shared edges. The first face keeps
/// its winding; each neighbour that disagrees is flipped. Faces in a
/// separate island keep their own first-face winding. A fully inward
/// mesh stays inward here; validation flips it and reports that.
fn fix_orientation(triangles: &mut Vec<[usize; 3]>, repairs: &mut Vec<String>) {
    let mut visited = vec![false; triangles.len()];
    let mut flipped = 0usize;
    for start in 0..triangles.len() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut stack = vec![start];
        while let Some(cur) = stack.pop() {
            // Neighbours by shared undirected edge.
            let mut neighbours: Vec<usize> = Vec::new();
            for (i, tri) in triangles.iter().enumerate() {
                if i == cur || visited[i] {
                    continue;
                }
                let shared = [0, 1, 2].iter().any(|&k| {
                    let (u, v) = (triangles[cur][k], triangles[cur][(k + 1) % 3]);
                    tri.contains(&u) && tri.contains(&v)
                });
                if shared {
                    neighbours.push(i);
                }
            }
            for next in neighbours {
                if visited[next] {
                    continue;
                }
                visited[next] = true;
                // Find the shared edge in both faces.
                for k in 0..3 {
                    let (u, v) = (triangles[cur][k], triangles[cur][(k + 1) % 3]);
                    let ntri = triangles[next];
                    let same_dir = (0..3).any(|m| ntri[m] == u && ntri[(m + 1) % 3] == v);
                    let opp_dir = (0..3).any(|m| ntri[m] == v && ntri[(m + 1) % 3] == u);
                    if same_dir && !opp_dir {
                        triangles[next].swap(1, 2);
                        flipped += 1;
                    }
                    if same_dir || opp_dir {
                        break;
                    }
                }
                stack.push(next);
            }
        }
    }
    if flipped > 0 {
        repairs.push(format!("flipped {flipped} triangles to match neighbour winding"));
    }
}

/// Fan-fills each boundary loop of at most `max_edges` edges from the
/// loop's first point. Larger loops are left open and reported by
/// validation.
fn fill_small_holes(
    triangles: &mut Vec<[usize; 3]>,
    max_edges: usize,
    repairs: &mut Vec<String>,
) {
    let counts = undirected_edge_counts(triangles);
    let mut next: HashMap<usize, Vec<usize>> = HashMap::new();
    for tri in triangles.iter() {
        for k in 0..3 {
            let (u, v) = (tri[k], tri[(k + 1) % 3]);
            if counts.get(&edge_key(u, v)) == Some(&1) {
                next.entry(u).or_default().push(v);
            }
        }
    }
    let mut used: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for &start in next.keys() {
        if used.contains(&start) {
            continue;
        }
        // Walk the loop by following unique boundary edges.
        let mut loop_pts = vec![start];
        let mut cur = start;
        let mut ok = true;
        loop {
            // A boundary point may have no outgoing boundary edge
            // (branching boundary). That loop cannot be filled.
            let Some(outs) = next.get(&cur) else {
                ok = false;
                break;
            };
            if outs.len() != 1 {
                ok = false;
                break;
            }
            let nxt = outs[0];
            if nxt == start {
                break;
            }
            if loop_pts.contains(&nxt) || loop_pts.len() > max_edges {
                ok = false;
                break;
            }
            loop_pts.push(nxt);
            cur = nxt;
        }
        for &p in &loop_pts {
            used.insert(p);
        }
        if !ok || loop_pts.len() < 3 || loop_pts.len() > max_edges {
            continue;
        }
        // Fan from the first point of the loop. The boundary edges
        // point round the hole in the order walked; the fill faces
        // must traverse them in the opposite direction to agree with
        // the faces that own the boundary edges, so reverse the loop.
        let rev: Vec<usize> = loop_pts.iter().rev().copied().collect();
        let mut added = 0usize;
        for w in 1..rev.len() - 1 {
            triangles.push([rev[0], rev[w], rev[w + 1]]);
            added += 1;
        }
        if added > 0 {
            repairs.push(format!(
                "closed a hole of {} boundary edges with {added} triangles",
                loop_pts.len()
            ));
        }
    }
}

fn triangle_area2(vertices: &[[f64; 3]], tri: [usize; 3]) -> f64 {
    let a = vertices[tri[0]];
    let b = vertices[tri[1]];
    let c = vertices[tri[2]];
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt()
}

fn validate_mesh(
    path: &Path,
    sha256: String,
    units: CadUnits,
    raw: RawMesh,
    repair: RepairOptions,
) -> ValidatedMesh {
    let RawMesh {
        vertices,
        mut triangles,
        notes,
    } = raw;
    let scale = units.scale_to_meters();
    let mut vertices_m: Vec<[f64; 3]> = vertices
        .iter()
        .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
        .collect();

    let mut repairs: Vec<String> = Vec::new();
    repair_mesh(&mut vertices_m, &mut triangles, repair, &mut repairs);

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
    let degenerate_triangles = triangles
        .iter()
        .filter(|tri| triangle_area2(&vertices_m, **tri) < 1e-12)
        .count();
    let edge_counts = undirected_edge_counts(&triangles);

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
        repairs.push("flipped all triangles (inward normals) to positive volume".to_string());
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

    let triangle_count = triangles.len();
    let valid_for_solver = errors.is_empty();
    let report = CadValidationReport {
        file_path: path.display().to_string(),
        sha256,
        units,
        triangle_count,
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
        repairs,
        errors,
        valid_for_solver,
    };

    ValidatedMesh {
        vertices_m,
        triangles,
        report,
    }
}

fn edge_key(u: usize, v: usize) -> (usize, usize) {
    if u < v { (u, v) } else { (v, u) }
}

/// Undirected edge use counts, for boundary and manifold checks.
fn undirected_edge_counts(triangles: &[[usize; 3]]) -> HashMap<(usize, usize), usize> {
    let mut map: HashMap<(usize, usize), usize> = HashMap::new();
    for tri in triangles {
        for k in 0..3 {
            *map.entry(edge_key(tri[k], tri[(k + 1) % 3]))
                .or_insert(0) += 1;
        }
    }
    map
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
        let res = load_and_validate_mesh(&path, CadUnits::Meters).unwrap();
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
        // Bottom face as a quad (fan-triangulated by the reader); the
        // rest as outward triangles from CUBE_TRIANGLES, 1-based. The
        // last face uses negative indices with slashes: -7,-2,-3 is
        // vertices 2,7,6.
        text.push_str("f 1 4 3 2\n");
        for t in &CUBE_TRIANGLES[2..11] {
            text.push_str(&format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1));
        }
        text.push_str("f -7//1 -2//1 -3//1\n");
        std::fs::write(&path, &text).unwrap();
        let res = load_and_validate_mesh(&path, CadUnits::Meters).unwrap();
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
            let res = load_and_validate_mesh(&path, CadUnits::Meters).unwrap();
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

    fn write_cube_obj(name: &str, vertices: &[[f64; 3]], faces: &[String]) -> std::path::PathBuf {
        let path = temp_path(name);
        let mut text = String::new();
        for v in vertices {
            text.push_str(&format!("v {} {} {}\n", v[0], v[1], v[2]));
        }
        for f in faces {
            text.push_str(f);
            text.push('\n');
        }
        std::fs::write(&path, text).unwrap();
        path
    }

    #[test]
    fn repair_closes_small_hole_merges_duplicates_and_fixes_winding() {
        // Closed cube + duplicate point + top pair dropped (4-edge
        // hole) + one side face flipped. The last face uses the
        // duplicate point (9, 1-based).
        let mut vertices: Vec<[f64; 3]> = CUBE_VERTICES.to_vec();
        vertices.push(CUBE_VERTICES[6]);
        let mut faces: Vec<String> = CUBE_TRIANGLES
            .iter()
            .enumerate()
            .filter(|(i, _)| !matches!(*i, 2 | 3))
            .map(|(_, t)| format!("f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1))
            .collect();
        if let Some(f) = faces.iter_mut().find(|f| f.as_str() == "f 1 6 5") {
            *f = "f 1 5 6".to_string();
        }
        if let Some(f) = faces.iter_mut().rev().find(|f| f.as_str() == "f 2 6 5") {
            *f = "f 2 9 5".to_string();
        }
        let path = write_cube_obj("repair.obj", &vertices, &faces);

        // Without repair the mesh stays invalid (hole, flipped face).
        let plain = load_and_validate_mesh(&path, CadUnits::Meters).unwrap();
        assert!(!plain.report.valid_for_solver);
        assert!(plain.report.repairs.is_empty());

        let fixed = load_and_repair_mesh(&path, CadUnits::Meters, RepairOptions::small_fixes())
            .unwrap();
        assert_valid_cube(&fixed);
        assert!(
            fixed.report.repairs.iter().any(|r| r.contains("duplicate")),
            "repairs: {:?}",
            fixed.report.repairs
        );
        assert!(
            fixed.report.repairs.iter().any(|r| r.contains("hole")),
            "repairs: {:?}",
            fixed.report.repairs
        );
        assert!(
            fixed.report.repairs.iter().any(|r| r.contains("flipped")),
            "repairs: {:?}",
            fixed.report.repairs
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn repair_leaves_large_hole_open_and_reports_it() {
        // Drop the top pair, both front faces, and both right faces.
        // The boundary loop has 6 edges; with a 4-edge repair limit
        // it stays open, so validation must still fail.
        let faces: Vec<String> = CUBE_TRIANGLES
            .iter()
            .enumerate()
            .filter(|(i, _)| !matches!(*i, 2 | 3 | 4 | 5 | 10 | 11))
            .map(|(_, t)| format!("f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1))
            .collect();
        let path = write_cube_obj("bighole.obj", &CUBE_VERTICES, &faces);
        let options = RepairOptions {
            max_hole_edges: 4,
            ..RepairOptions::small_fixes()
        };
        let res = load_and_repair_mesh(&path, CadUnits::Meters, options).unwrap();
        assert!(!res.report.valid_for_solver);
        assert!(res.report.boundary_edges > 4);
        let _ = std::fs::remove_file(&path);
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
        let res = load_and_validate_mesh(&path, CadUnits::Meters).unwrap();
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
        let res = load_and_validate_mesh(&path, CadUnits::Meters).unwrap();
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
        let res = load_and_validate_mesh(&path, CadUnits::Millimeters).unwrap();
        assert_valid_cube(&res);
        let _ = std::fs::remove_file(&path);
    }

    /// Builds a minimal one-entry ZIP package for tests. Method 8 uses
    /// raw deflate from miniz_oxide; method 0 stores the bytes.
    fn build_test_zip(model_xml: &str, method: u16) -> Vec<u8> {
        let name = b"3D/3dmodel.model";
        let raw = model_xml.as_bytes();
        let stored_data: Vec<u8> = if method == 8 {
            miniz_oxide::deflate::compress_to_vec(raw, 6)
        } else {
            raw.to_vec()
        };
        let crc: u32 = 0; // the reader ignores CRC values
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
