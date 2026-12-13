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
//!
//! The crate also builds simple closed bodies from numbers
//! (C4): a wing, a fuselage tube, and a nacelle. Each builder
//! returns a mesh in metres and runs the same validation as a
//! loaded file, so a generated body is never trusted unchecked.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tracing::info;

pub mod assembly;
pub mod feature_tree;
pub mod mates;
pub mod sketch;
pub mod step_brep;
pub mod vehicles;
pub use assembly::{AircraftBuildReport, AircraftComponentReport, build_aircraft};
pub use step_brep::{
    BrepEditOp, StepConverter, build_brep_edit_script, edit_brep_external, import_step_external,
    validate_step_header,
};
pub use vehicles::{
    AirplaneParams, DroneParams, RotorParams, VehiclePart, build_airplane, build_drone,
    build_rotor_blades, mass_by_material, vehicle_report, write_parts_stl_and_reload,
    write_vehicle_glb, write_vehicle_output, PartMassRow, VehicleReport, BboxRow,
};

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
    #[error("invalid parametric body: {0}")]
    InvalidBody(String),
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
#[derive(Debug, Clone, Copy, Default)]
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
            // A PLY index is unsigned; a negative value means the file is
            // corrupt. It used to be mapped to `usize::MAX`, so validation
            // reported an out-of-range index of 18446744073709551615 instead of
            // the file's actual `-3`. Refuse it here with the real number.
            let mut idx: Vec<usize> = Vec::with_capacity(indices.len());
            for &i in indices.iter() {
                match usize::try_from(i) {
                    Ok(v) => idx.push(v),
                    Err(_) => {
                        return Err(parse_err(
                            path,
  format!("PLY face has a negative vertex index ({i}); PLY indices are unsigned"),
                        ))
                    }
                }
            }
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
fn fix_orientation(triangles: &mut [[usize; 3]], repairs: &mut Vec<String>) {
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

// ---------------------------------------------------------------------
// Parametric bodies (C4)
//
// Three closed bodies built from numbers. All dimensions are in
// metres. Each builder ends with the same `validate_mesh` checks as
// a loaded file, so a generated mesh must pass watertight, manifold,
// degenerate-triangle, volume, and centre-of-mass checks before it
// can be written or used. Builders fail with `CadError::InvalidBody`
// on impossible numbers; they never guess a missing value.

/// Numbers for a wing: a straight tapered wing with a symmetric
/// NACA 00XX section. Span runs along Y, chord along X from the
/// leading edge (x = 0) to the trailing edge (x = chord), and
/// thickness along Z.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WingParams {
    /// Total span along Y, in metres. Must be positive.
    pub span_m: f64,
    /// Chord at the centre, in metres. Must be positive.
    pub root_chord_m: f64,
    /// Chord at each tip, in metres. Must be positive and no more
    /// than the root chord.
    pub tip_chord_m: f64,
    /// Thickness ratio, for example 0.12 for NACA 0012. Must be
    /// between 0.02 and 0.40.
    pub thickness_ratio: f64,
    /// Spanwise stations. Must be at least 2.
    pub span_stations: usize,
    /// Chordwise points in each surface half (upper and lower).
    /// Must be at least 4.
    pub chord_points: usize,
    /// Leading-edge sweep in degrees. Positive sweeps the tip aft (`+x`).
    ///
    /// The leading edge is placed at `x = |y| * tan(sweep)`, the **same**
    /// convention as `blackbird_solvers::vlm::stations_from_planform`, so the
    /// body the CAD builder lofts and the lattice the VLM solves describe one
    /// wing instead of two. A shear of the whole span (both tips go aft), not
    /// the signed `y * tan(sweep)` form that drew one tip forward.
    ///
    /// Not written when zero, so an unswept wing hashes and lofts exactly as
    /// it did before this field existed.
    #[serde(default, skip_serializing_if = "is_zero_planform_angle")]
    pub sweep_deg: f64,
    /// Dihedral in degrees. Positive raises each tip above the centreline.
    ///
    /// Placed at `z = |y| * tan(dihedral)`, matching the VLM station list. Not
    /// written when zero (see [`Self::sweep_deg`]).
    #[serde(default, skip_serializing_if = "is_zero_planform_angle")]
    pub dihedral_deg: f64,
}

/// Serde skip for a planform angle that is exactly zero: an unswept, flat wing
/// must keep the hash it had before these fields existed.
fn is_zero_planform_angle(v: &f64) -> bool {
    *v == 0.0
}

/// The band over which `build_wing` will loft a swept or dihedral wing.
///
/// Past this, the planform is not the shear the VLM models: the solver has its
/// own, narrower band (`VLM_SWEEP_BAND_DEG` = (-45, 45), `VLM_DIHEDRAL_BAND_DEG`
/// = (-20, 20)) because lift past those is no longer the Kutta-Joukowski force
/// on the vortex line. `blackbird-cad` is standalone and does not link the
/// solver, so it refuses only a planform it cannot loft; preflight names the
/// solve band on top of that.
pub const WING_DIHEDRAL_LOFT_BAND_DEG: (f64, f64) = (-89.0, 89.0);
/// See [`WING_DIHEDRAL_LOFT_BAND_DEG`].
pub const WING_SWEEP_LOFT_BAND_DEG: (f64, f64) = (-89.0, 89.0);

/// Numbers for a fuselage tube. Length runs along X from the nose
/// (x = 0) to the tail (x = length). Each ring is a circle in the
/// YZ plane.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FuselageParams {
    /// Total length along X, in metres. Must be positive.
    pub length_m: f64,
    /// Largest radius, in metres. Must be positive.
    pub max_radius_m: f64,
    /// Axial stations. Must be at least 4.
    pub axial_stations: usize,
    /// Points around each ring. Must be at least 6.
    pub radial_points: usize,
}

/// Numbers for a nacelle. Length runs along X. The body is a closed
/// revolved ring: an outer skin, a flat back face, an inner skin,
/// and a rounded lip at the front. It is a solid ring, not an open
/// duct, so the mesh stays watertight with no extra caps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NacelleParams {
    /// Total length along X, in metres. Must be positive.
    pub length_m: f64,
    /// Outer radius, in metres. Must be positive.
    pub outer_radius_m: f64,
    /// Inner radius, in metres. Must be positive and smaller than
    /// the outer radius.
    pub inner_radius_m: f64,
    /// Axial stations per skin. Must be at least 2.
    pub axial_stations: usize,
    /// Points around each ring. Must be at least 6.
    pub radial_points: usize,
}

impl Default for WingParams {
    fn default() -> Self {
        Self {
            span_m: 10.0,
            root_chord_m: 1.5,
            tip_chord_m: 1.0,
            thickness_ratio: 0.12,
            span_stations: 9,
            chord_points: 24,
            sweep_deg: 0.0,
            dihedral_deg: 0.0,
        }
    }
}

impl Default for FuselageParams {
    fn default() -> Self {
        Self {
            length_m: 6.0,
            max_radius_m: 0.8,
            axial_stations: 13,
            radial_points: 24,
        }
    }
}

impl Default for NacelleParams {
    fn default() -> Self {
        Self {
            length_m: 2.0,
            outer_radius_m: 0.6,
            inner_radius_m: 0.45,
            axial_stations: 6,
            radial_points: 24,
        }
    }
}

fn need_finite_positive(name: &str, value: f64) -> Result<(), CadError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(CadError::InvalidBody(format!(
            "{name} must be finite and positive (got {value})"
        )));
    }
    Ok(())
}

impl WingParams {
    fn validate(&self) -> Result<(), CadError> {
        need_finite_positive("span_m", self.span_m)?;
        need_finite_positive("root_chord_m", self.root_chord_m)?;
        need_finite_positive("tip_chord_m", self.tip_chord_m)?;
        if self.tip_chord_m > self.root_chord_m {
            return Err(CadError::InvalidBody(format!(
                "tip_chord_m ({}) must not exceed root_chord_m ({})",
                self.tip_chord_m, self.root_chord_m
            )));
        }
        if !(0.02..=0.40).contains(&self.thickness_ratio) {
            return Err(CadError::InvalidBody(format!(
                "thickness_ratio must be between 0.02 and 0.40 (got {})",
                self.thickness_ratio
            )));
        }
        if self.span_stations < 2 {
            return Err(CadError::InvalidBody(format!(
                "span_stations must be at least 2 (got {})",
                self.span_stations
            )));
        }
        if self.chord_points < 4 {
            return Err(CadError::InvalidBody(format!(
                "chord_points must be at least 4 (got {})",
                self.chord_points
            )));
        }
        // A planform angle is a loft input: a non-finite one would shear every
        // station by NaN, and one at +-90 deg makes `tan` infinite so the tip
        // is at an unbounded `x`. Both are refused by name, never clamped.
        if !self.sweep_deg.is_finite() {
            return Err(CadError::InvalidBody(format!(
                "sweep_deg must be finite (got {})",
                self.sweep_deg
            )));
        }
        if !self.dihedral_deg.is_finite() {
            return Err(CadError::InvalidBody(format!(
                "dihedral_deg must be finite (got {})",
                self.dihedral_deg
            )));
        }
        let (s_lo, s_hi) = WING_SWEEP_LOFT_BAND_DEG;
        if !(s_lo..=s_hi).contains(&self.sweep_deg) {
            return Err(CadError::InvalidBody(format!(
                "sweep_deg {} is outside the loft band ({s_lo}, {s_hi}) deg; past it the                  leading edge is no longer a shear of the span",
                self.sweep_deg
            )));
        }
        let (d_lo, d_hi) = WING_DIHEDRAL_LOFT_BAND_DEG;
        if !(d_lo..=d_hi).contains(&self.dihedral_deg) {
            return Err(CadError::InvalidBody(format!(
                "dihedral_deg {} is outside the loft band ({d_lo}, {d_hi}) deg",
                self.dihedral_deg
            )));
        }
        Ok(())
    }
}

impl FuselageParams {
    fn validate(&self) -> Result<(), CadError> {
        need_finite_positive("length_m", self.length_m)?;
        need_finite_positive("max_radius_m", self.max_radius_m)?;
        if self.axial_stations < 4 {
            return Err(CadError::InvalidBody(format!(
                "axial_stations must be at least 4 (got {})",
                self.axial_stations
            )));
        }
        if self.radial_points < 6 {
            return Err(CadError::InvalidBody(format!(
                "radial_points must be at least 6 (got {})",
                self.radial_points
            )));
        }
        Ok(())
    }
}

impl NacelleParams {
    fn validate(&self) -> Result<(), CadError> {
        need_finite_positive("length_m", self.length_m)?;
        need_finite_positive("outer_radius_m", self.outer_radius_m)?;
        need_finite_positive("inner_radius_m", self.inner_radius_m)?;
        if self.inner_radius_m >= self.outer_radius_m {
            return Err(CadError::InvalidBody(format!(
                "inner_radius_m ({}) must be smaller than outer_radius_m ({})",
                self.inner_radius_m, self.outer_radius_m
            )));
        }
        if self.axial_stations < 2 {
            return Err(CadError::InvalidBody(format!(
                "axial_stations must be at least 2 (got {})",
                self.axial_stations
            )));
        }
        if self.radial_points < 6 {
            return Err(CadError::InvalidBody(format!(
                "radial_points must be at least 6 (got {})",
                self.radial_points
            )));
        }
        Ok(())
    }
}

/// NACA 00XX half-thickness at chord fraction `x` (0 at the leading
/// edge, 1 at the trailing edge), returned as a fraction of chord.
fn naca00_half_thickness(x: f64, thickness_ratio: f64) -> f64 {
    5.0 * thickness_ratio
        * (0.2969 * x.sqrt() - 0.1260 * x - 0.3516 * x * x + 0.2843 * x.powi(3)
            - 0.1036 * x.powi(4))
}

/// End treatments for a lofted ring body.
#[derive(Clone, Copy)]
enum EndCap {
    /// Fan the end ring from its first point (used for wing tips).
    Fan,
    /// Cone the end ring to a centre point (used for fuselage ends).
    Apex([f64; 3]),
    /// Leave the end open. The caller closes the loop some other way
    /// (used for the nacelle profile, which wraps around).
    Open,
}

/// Builds vertices and triangles by lofting equal-size point rings.
/// Every ring must have the same point count. Side faces join ring
/// `i` to ring `i + 1`; the two end caps follow `start` and `end`.
fn loft(rings: &[Vec<[f64; 3]>], start: EndCap, end: EndCap) -> RawMesh {
    // The ring length comes from the first ring, and every ring is indexed by
    // that same count. A ring of a different length therefore read the next
    // ring's vertices instead of its own: the triangles stayed in range, so
    // the validation could not see it, and the body came out skewed. Ring
    // counts are constant within a builder, so a mismatch is a builder bug —
    // returned as an empty mesh with the reason in `notes`, which validation
    // reports as "zero vertices or triangles" plus that note.
    let n = rings.first().map(|r| r.len()).unwrap_or(0);
    for (i, ring) in rings.iter().enumerate() {
        if ring.len() != n {
            return RawMesh {
                vertices: Vec::new(),
                triangles: Vec::new(),
                notes: vec![format!(
   "loft refused: ring {i} has {} points but ring 0 has {n}; every ring of a loft must share one section count",
                    ring.len()
                )],
            };
        }
    }
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut ring_start: Vec<usize> = Vec::with_capacity(rings.len());
    for ring in rings {
        ring_start.push(vertices.len());
        vertices.extend_from_slice(ring);
    }
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    for i in 0..rings.len().saturating_sub(1) {
        let (a0, b0) = (ring_start[i], ring_start[i + 1]);
        for j in 0..n {
            let j1 = (j + 1) % n;
            let (a, b, c, d) = (a0 + j, a0 + j1, b0 + j1, b0 + j);
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    match start {
        EndCap::Fan => {
            let r0 = ring_start[0];
            for j in 1..n.saturating_sub(1) {
                triangles.push([r0, r0 + j + 1, r0 + j]);
            }
        }
        EndCap::Apex(centre) => {
            let ci = vertices.len();
            vertices.push(centre);
            let r0 = ring_start[0];
            for j in 0..n {
                triangles.push([ci, r0 + (j + 1) % n, r0 + j]);
            }
        }
        EndCap::Open => {}
    }
    match end {
        EndCap::Fan => {
            let r0 = *ring_start.last().unwrap_or(&0);
            for j in 1..n.saturating_sub(1) {
                triangles.push([r0, r0 + j, r0 + j + 1]);
            }
        }
        EndCap::Apex(centre) => {
            let ci = vertices.len();
            vertices.push(centre);
            let r0 = *ring_start.last().unwrap_or(&0);
            for j in 0..n {
                triangles.push([ci, r0 + j, r0 + (j + 1) % n]);
            }
        }
        EndCap::Open => {}
    }
    RawMesh {
        vertices,
        triangles,
        notes: Vec::new(),
    }
}

/// Builds a closed wing mesh and validates it with the same checks
/// as a loaded file. The report path is `parametric://wing` and the
/// hash covers the parameter values, so two runs with the same
/// numbers give the same report.
pub fn build_wing(params: &WingParams) -> Result<ValidatedMesh, CadError> {
    params.validate()?;
    let m = params.chord_points;
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::with_capacity(params.span_stations);
    for i in 0..params.span_stations {
        let s = if params.span_stations == 1 {
            0.0
        } else {
            i as f64 / (params.span_stations - 1) as f64
        };
        let y = -0.5 * params.span_m + params.span_m * s;
        // Root chord at the centre, tip chord at both ends.
        let taper = (2.0 * s - 1.0).abs();
        let chord = params.root_chord_m + (params.tip_chord_m - params.root_chord_m) * taper;
        // The planform shear, the same `|y| * tan(angle)` the VLM station list
        // places its leading edges with. Zero angles give exactly 0.0, so an
        // unswept wing lofts to the same points it did before these fields
        // existed.
        let x_le = y.abs() * params.sweep_deg.to_radians().tan();
        let z_le = y.abs() * params.dihedral_deg.to_radians().tan();
        let mut ring: Vec<[f64; 3]> = Vec::with_capacity(2 * m - 2);
        // Upper surface, leading edge to trailing edge.
        for k in 0..m {
            let x = 0.5 * (1.0 + (std::f64::consts::PI * k as f64 / (m - 1) as f64).cos());
            ring.push([
                x_le + x * chord,
                y,
                z_le + naca00_half_thickness(x, params.thickness_ratio) * chord,
            ]);
        }
        // Lower surface, just behind the leading edge back to the
        // trailing edge. The leading-edge point is shared, so the
        // ring closes with no duplicate point.
        for k in (1..m - 1).rev() {
            let x = 0.5 * (1.0 + (std::f64::consts::PI * k as f64 / (m - 1) as f64).cos());
            ring.push([
                x_le + x * chord,
                y,
                z_le - naca00_half_thickness(x, params.thickness_ratio) * chord,
            ]);
        }
        rings.push(ring);
    }
    let raw = loft(&rings, EndCap::Fan, EndCap::Fan);
    validate_generated("wing", params, raw)
}

/// The nose ring of a parametric fuselage is drawn at this fraction of
/// `max_radius_m` rather than at the zero radius the profile has at the tip.
/// A ring of radius 0 is every point on the axis, so the loft would emit
/// degenerate faces; the apex point sits just ahead of the first ring and
/// closes the remaining nose. 2 % is a display choice, named here because it
/// changes the drawn shape (the same rule as the vehicle bodies).
const NOSE_RING_MIN_RADIUS_FRACTION: f64 = 0.02;

/// Builds a closed fuselage tube and validates it. The nose is a
/// rounded point, the middle is a cylinder, and the tail tapers to
/// 35% of the largest radius.
pub fn build_fuselage(params: &FuselageParams) -> Result<ValidatedMesh, CadError> {
    params.validate()?;
    let n = params.axial_stations;
    let nr = params.radial_points;
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n);
    let mut nose_x = 0.0_f64;
    let mut tail_x = params.length_m;
    for i in 0..n {
        let u = i as f64 / (n - 1) as f64;
        let x = u * params.length_m;
        let radius = if u < 0.2 {
            let v = (0.2 - u) / 0.2;
            // `v in [0, 1]` so `1 - v*v` is exactly non-negative: no clamp.
            params.max_radius_m * (1.0 - v * v).sqrt()
        } else if u > 0.75 {
            params.max_radius_m * (1.0 - 0.65 * (u - 0.75) / 0.25)
        } else {
            params.max_radius_m
        };
        // Keep the first ring off zero radius so no face degenerates;
        // the apex point sits just ahead of it.
        let radius = radius.max(NOSE_RING_MIN_RADIUS_FRACTION * params.max_radius_m);
        if i == 0 {
            nose_x = x;
        }
        if i == n - 1 {
            tail_x = x;
        }
        let mut ring: Vec<[f64; 3]> = Vec::with_capacity(nr);
        for j in 0..nr {
            let a = 2.0 * std::f64::consts::PI * j as f64 / nr as f64;
            ring.push([x, radius * a.cos(), radius * a.sin()]);
        }
        rings.push(ring);
    }
    let raw = loft(
        &rings,
        EndCap::Apex([nose_x - 0.3 * params.length_m / 6.0, 0.0, 0.0]),
        EndCap::Apex([tail_x + 0.2 * params.length_m / 6.0, 0.0, 0.0]),
    );
    validate_generated("fuselage", params, raw)
}

/// Builds a closed nacelle ring and validates it. The profile runs
/// along the outer skin, across the flat back, back along the inner
/// skin, and round a semicircular lip at the front.
pub fn build_nacelle(params: &NacelleParams) -> Result<ValidatedMesh, CadError> {
    params.validate()?;
    let na = params.axial_stations;
    let nr = params.radial_points;
    let mut profile: Vec<(f64, f64)> = Vec::new();
    for i in 0..na {
        profile.push((
            params.length_m * i as f64 / (na - 1) as f64,
            params.outer_radius_m,
        ));
    }
    for i in 0..na {
        profile.push((
            params.length_m * (1.0 - i as f64 / (na - 1) as f64),
            params.inner_radius_m,
        ));
    }
    let r_mid = 0.5 * (params.outer_radius_m + params.inner_radius_m);
    let half_gap = 0.5 * (params.outer_radius_m - params.inner_radius_m);
    for k in 1..4 {
        let phi = -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * k as f64 / 4.0;
        profile.push((
            -half_gap * phi.cos(),
            r_mid + half_gap * phi.sin(),
        ));
    }
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::with_capacity(profile.len());
    for &(x, r) in &profile {
        let mut ring: Vec<[f64; 3]> = Vec::with_capacity(nr);
        for j in 0..nr {
            let a = 2.0 * std::f64::consts::PI * j as f64 / nr as f64;
            ring.push([x, r * a.cos(), r * a.sin()]);
        }
        rings.push(ring);
    }
    let mut raw = loft(&rings, EndCap::Open, EndCap::Open);
    // Close the profile loop: join the last ring (end of the lip)
    // back to the first ring (start of the outer skin).
    let last = (rings.len() - 1) * nr;
    for j in 0..nr {
        let j1 = (j + 1) % nr;
        let (a, b, c, d) = (j, j1, last + j1, last + j);
        raw.triangles.push([a, b, c]);
        raw.triangles.push([a, c, d]);
    }
    validate_generated("nacelle", params, raw)
}

/// Hashes the body kind plus the JSON form of its numbers. The same
/// numbers give the same hash. Different numbers give a different
/// hash (up to a SHA-256 collision).
fn generated_hash<P: Serialize>(kind: &str, params: &P) -> Result<String, CadError> {
    let params_json = serde_json::to_vec(params).map_err(|e| {
        CadError::InvalidBody(format!("could not read {kind} parameters for the hash: {e}"))
    })?;
    let mut hasher = Sha256::new();
    hasher.update(kind.as_bytes());
    hasher.update(b"\n");
    hasher.update(&params_json);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest.as_slice() {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    Ok(out)
}

fn validate_generated<P: Serialize>(
    kind: &str,
    params: &P,
    raw: RawMesh,
) -> Result<ValidatedMesh, CadError> {
    let path_string = format!("parametric://{kind}");
    let path = Path::new(&path_string);
    let sha256 = generated_hash(kind, params)?;
    Ok(validate_mesh(
        path,
        sha256,
        CadUnits::Meters,
        raw,
        RepairOptions::default(),
    ))
}

/// Writes a validated mesh as a binary STL file. The mesh must have
/// passed validation first; an invalid mesh is refused.
pub fn write_stl(path: &Path, mesh: &ValidatedMesh) -> Result<(), CadError> {
    if !mesh.report.valid_for_solver {
        return Err(CadError::InvalidBody(format!(
            "refusing to write invalid mesh {}: {:?}",
            path.display(),
            mesh.report.errors
        )));
    }
    let triangles: Vec<stl_io::Triangle> = mesh
        .triangles
        .iter()
        .map(|t| {
            let p = |i: usize| {
                stl_io::Vertex::new([
                    mesh.vertices_m[i][0] as f32,
                    mesh.vertices_m[i][1] as f32,
                    mesh.vertices_m[i][2] as f32,
                ])
            };
            stl_io::Triangle {
                normal: stl_io::Vertex::new([0.0, 0.0, 0.0]),
                vertices: [p(t[0]), p(t[1]), p(t[2])],
            }
        })
        .collect();
    let mut file = std::fs::File::create(path).map_err(|source| CadError::Io {
        path: path.display().to_string(),
        source,
    })?;
    stl_io::write_stl(&mut file, triangles.iter()).map_err(|e| {
        CadError::Io {
            path: path.display().to_string(),
            source: std::io::Error::other(e.to_string()),
        }
    })
}

/// Builds a wing, fuselage, or nacelle from its numbers, validates
/// it, writes it as a binary STL file, and writes the validation
/// report next to it as `<name>.validation.json`. The report is
/// written through the same validation path as a loaded file, so
/// the exported file and its report always agree.
pub fn build_and_write_body(
    kind: &str,
    params: &serde_json::Value,
    out_path: &Path,
) -> Result<ValidatedMesh, CadError> {
    let bad = |what: &str, e: serde_json::Error| {
        CadError::InvalidBody(format!("bad {what} parameters: {e}"))
    };
    let built = match kind {
        "wing" => {
            let p: WingParams =
                serde_json::from_value(params.clone()).map_err(|e| bad("wing", e))?;
            build_wing(&p)?
        }
        "fuselage" => {
            let p: FuselageParams =
                serde_json::from_value(params.clone()).map_err(|e| bad("fuselage", e))?;
            build_fuselage(&p)?
        }
        "nacelle" => {
            let p: NacelleParams =
                serde_json::from_value(params.clone()).map_err(|e| bad("nacelle", e))?;
            build_nacelle(&p)?
        }
        other => {
            return Err(CadError::InvalidBody(format!(
                "unknown body kind '{other}'; use wing, fuselage, or nacelle"
            )))
        }
    };
    write_stl(out_path, &built)?;
    let report_path = out_path.with_extension("validation.json");
    let json = serde_json::to_string_pretty(&built.report)
        .map_err(|e| CadError::InvalidBody(format!("could not serialise report: {e}")))?;
    std::fs::write(&report_path, json).map_err(|source| CadError::Io {
        path: report_path.display().to_string(),
        source,
    })?;
    Ok(built)
}


/// Signed volume of a validated mesh (test helper for transform
/// checks). Positive means outward winding is preserved.
#[cfg(test)]
pub(crate) fn signed_volume_for_test(mesh: &ValidatedMesh) -> f64 {
    compute_signed_volume_and_com(&mesh.vertices_m, &mesh.triangles).0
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

    #[test]
    fn a_loft_of_mismatched_rings_is_refused_instead_of_welded() {
        // Two rings with different section counts cannot be lofted: the second
        // is indexed by the first ring's length, so its "missing" points were
        // read from the ring start that follows, and the resulting triangles
        // were in range but connected the wrong vertices. The loft now returns
        // an empty mesh with the reason, which validation refuses.
        let ring_a = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let ring_b = vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]];
        let raw = loft(&[ring_a.clone(), ring_b], EndCap::Fan, EndCap::Fan);
        assert!(raw.vertices.is_empty(), "a mismatched loft must build nothing");
        assert!(raw.triangles.is_empty());
        assert_eq!(raw.notes.len(), 1, "{:?}", raw.notes);
        assert!(raw.notes[0].contains("ring 1 has 3 points"), "{}", raw.notes[0]);
        assert!(raw.notes[0].contains("ring 0 has 4"), "{}", raw.notes[0]);

        // Equal rings still loft, and give 4 quad strips per gap plus the caps.
        let raw = loft(&[ring_a.clone(), ring_a], EndCap::Fan, EndCap::Fan);
        assert_eq!(raw.vertices.len(), 8);
        assert_eq!(raw.triangles.len(), 4 * 2 + 2 + 2);
    }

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


    /// The CAD wing lofts the same planform the VLM solves.
    ///
    /// `build_wing` placed every station at `x = 0`, so a swept wing was built
    /// as an unswept slab and the body the assembly exported did not describe
    /// the lattice `stations_from_planform` solved. The shear is
    /// `x = |y| * tan(sweep)` with **both** tips aft; a single-tip assertion
    /// passes for a chevron, so this checks both ends and that they are level.
    #[test]
    fn a_swept_wing_lofts_both_tips_aft_and_a_dihedral_wing_raises_them() {
        let mut params = WingParams::default();
        params.sweep_deg = 30.0;

        // The leading-edge x of the ring at span station `y`: the ring's first
        // point is the shared leading-edge point of the section.
        let le_at = |mesh: &ValidatedMesh, y_target: f64| -> ([f64; 3], [f64; 3]) {
            let m = params.chord_points;
            let ring_len = 2 * m - 2;
            let mut best = ([f64::NAN; 3], [f64::NAN; 3]);
            let mut best_dy = f64::INFINITY;
            for ring in 0..params.span_stations {
                let p = mesh.vertices_m[ring * ring_len];
                let dy = (p[1] - y_target).abs();
                if dy < best_dy - 1e-9 {
                    best_dy = dy;
                    // The ring runs trailing edge first (the loop starts at
                    // x = chord) and ends at the shared leading-edge point, so
                    // index m - 1 is the LE and index 0 the TE of this
                    // station.
                    let q = mesh.vertices_m[ring * ring_len + m - 1];
                    best = (q, p);
                }
            }
            best
        };

        let half = params.span_m * 0.5;
        let swept = build_wing(&params).unwrap();
        assert!(swept.report.valid_for_solver, "errors: {:?}", swept.report.errors);
        let (root_le, root_te) = le_at(&swept, 0.0);
        let (left_le, left_te) = le_at(&swept, -half);
        let (right_le, right_te) = le_at(&swept, half);

        let expected = half * params.sweep_deg.to_radians().tan();
        assert!(root_le[0].abs() < 1e-9, "root LE x = {}", root_le[0]);
        assert!(
            (left_le[0] - expected).abs() < 1e-6,
            "left tip LE x = {}, expected {expected}",
            left_le[0]
        );
        assert!(
            (right_le[0] - expected).abs() < 1e-6,
            "right tip LE x = {}, expected {expected}",
            right_le[0]
        );
        // The chord is carried, not sheared apart: LE and TE move together.
        assert!((root_te[0] - params.root_chord_m).abs() < 1e-9);
        assert!(
            (left_te[0] - (expected + params.tip_chord_m)).abs() < 1e-6,
            "left TE x = {}",
            left_te[0]
        );
        assert!(
            (right_te[0] - (expected + params.tip_chord_m)).abs() < 1e-6,
            "right TE x = {}",
            right_te[0]
        );
        // Level: sweep does not raise a tip.
        assert!(left_le[2].abs() < 1e-12 && right_le[2].abs() < 1e-12);

        // Dihedral raises both tips by the same amount.
        let mut d = WingParams::default();
        d.dihedral_deg = 5.0;
        let raised = build_wing(&d).unwrap();
        assert!(raised.report.valid_for_solver, "errors: {:?}", raised.report.errors);
        let expected_z = half * d.dihedral_deg.to_radians().tan();
        let z_at = |mesh: &ValidatedMesh, y_target: f64| -> f64 {
            let ring_len = 2 * d.chord_points - 2;
            let mut best = f64::NAN;
            let mut best_dy = f64::INFINITY;
            for ring in 0..d.span_stations {
                // The LE point (index chord_points - 1) is the lowest index in
                // the ring that is on the chord line, so it carries the shear
                // without the airfoil thickness.
                let p = mesh.vertices_m[ring * ring_len + d.chord_points - 1];
                let dy = (p[1] - y_target).abs();
                if dy < best_dy - 1e-9 {
                    best_dy = dy;
                    best = p[2];
                }
            }
            best
        };
        assert!(z_at(&raised, 0.0).abs() < 1e-12, "root must stay on the datum");
        assert!(
            (z_at(&raised, half) - expected_z).abs() < 1e-6,
            "right tip z = {}, expected {expected_z}",
            z_at(&raised, half)
        );
        assert!(
            (z_at(&raised, -half) - expected_z).abs() < 1e-6,
            "left tip z = {}, expected {expected_z}",
            z_at(&raised, -half)
        );

        // An unswept wing is bit-for-bit where it was: the new terms are
        // exactly 0.0, so nothing about the old geometry moved.
        let flat = build_wing(&WingParams::default()).unwrap();
        let ring_len = 2 * WingParams::default().chord_points - 2;
        for ring in 0..WingParams::default().span_stations {
            let p = flat.vertices_m[ring * ring_len + WingParams::default().chord_points - 1];
            assert!(p[0].abs() < 1e-12 && p[2].abs() < 1e-12);
        }

        // A planform that cannot be lofted is refused by name.
        let mut bad = WingParams::default();
        bad.sweep_deg = f64::NAN;
        let err = build_wing(&bad).expect_err("a NaN sweep is not a wing");
        assert!(format!("{err}").contains("sweep_deg"), "{err}");
        let mut bad = WingParams::default();
        bad.dihedral_deg = 95.0;
        let err = build_wing(&bad).expect_err("a 95 deg dihedral is not a loft");
        assert!(format!("{err}").contains("dihedral_deg"), "{err}");
    }

    #[test]
    fn generated_wing_validates_with_no_hand_editing() {
        let params = WingParams::default();
        let res = build_wing(&params).unwrap();
        assert!(res.report.valid_for_solver, "errors: {:?}", res.report.errors);
        assert!(res.report.watertight);
        assert_eq!(res.report.non_manifold_edges, 0);
        assert_eq!(res.report.boundary_edges, 0);
        assert_eq!(res.report.degenerate_triangles, 0);
        // Wing volume from the NACA thickness integral:
        // area fraction 0.685879 * thickness * chord^2 per station,
        // integrated over the taper.
        let area_fraction = 0.685879;
        let t = params.thickness_ratio;
        let cr = params.root_chord_m;
        let ct = params.tip_chord_m;
        let expected = area_fraction
            * t
            * params.span_m
            * (cr * cr + cr * ct + ct * ct)
            / 3.0;
        assert!(
            (res.report.volume_m3 - expected).abs() / expected < 0.03,
            "wing volume {} vs expected {}",
            res.report.volume_m3,
            expected
        );
        // Span along Y must match the parameter.
        assert!((res.report.bbox_max_m[1] - res.report.bbox_min_m[1] - params.span_m).abs() < 1e-9);
        // Centre of mass sits at mid-span, inside the chord.
        assert!(res.report.center_of_mass_m[1].abs() < 1e-9);
        assert!(res.report.center_of_mass_m[0] > 0.0 && res.report.center_of_mass_m[0] < cr);
    }

    #[test]
    fn generated_fuselage_and_nacelle_validate() {
        let fuse = build_fuselage(&FuselageParams::default()).unwrap();
        assert!(fuse.report.valid_for_solver, "errors: {:?}", fuse.report.errors);
        assert!(fuse.report.watertight);
        assert_eq!(fuse.report.boundary_edges, 0);
        assert_eq!(fuse.report.non_manifold_edges, 0);
        assert_eq!(fuse.report.degenerate_triangles, 0);
        assert!(fuse.report.volume_m3 > 0.0 && fuse.report.volume_m3.is_finite());
        assert!((fuse.report.bbox_max_m[0] - fuse.report.bbox_min_m[0] - 6.0).abs() < 0.6);

        let nac = build_nacelle(&NacelleParams::default()).unwrap();
        assert!(nac.report.valid_for_solver, "errors: {:?}", nac.report.errors);
        assert!(nac.report.watertight);
        assert_eq!(nac.report.boundary_edges, 0);
        assert_eq!(nac.report.non_manifold_edges, 0);
        assert_eq!(nac.report.degenerate_triangles, 0);
        // Annulus volume pi*(Ro^2-Ri^2)*L, within 10% for the lip.
        let annulus = std::f64::consts::PI * (0.6f64 * 0.6 - 0.45f64 * 0.45) * 2.0;
        assert!(
            (nac.report.volume_m3 - annulus).abs() / annulus < 0.10,
            "nacelle volume {} vs annulus {}",
            nac.report.volume_m3,
            annulus
        );
    }

    #[test]
    fn generated_hash_covers_parameter_values() {
        let wing_a = build_wing(&WingParams::default()).unwrap();
        let wing_a2 = build_wing(&WingParams::default()).unwrap();
        let wing_params = WingParams {
            span_m: 12.0,
            ..Default::default()
        };
        let wing_b = build_wing(&wing_params).unwrap();
        assert_eq!(wing_a.report.sha256, wing_a2.report.sha256);
        assert_ne!(wing_a.report.sha256, wing_b.report.sha256, "wing hash ignores span");

        let fuse_a = build_fuselage(&FuselageParams::default()).unwrap();
        let fuse_params = FuselageParams {
            max_radius_m: 1.0,
            ..Default::default()
        };
        let fuse_b = build_fuselage(&fuse_params).unwrap();
        assert_ne!(fuse_a.report.sha256, fuse_b.report.sha256, "fuselage hash ignores radius");

        let nac_a = build_nacelle(&NacelleParams::default()).unwrap();
        let nac_params = NacelleParams {
            inner_radius_m: 0.3,
            ..Default::default()
        };
        let nac_b = build_nacelle(&nac_params).unwrap();
        assert_ne!(nac_a.report.sha256, nac_b.report.sha256, "nacelle hash ignores inner radius");

        // Different kinds with default numbers also differ.
        assert_ne!(wing_a.report.sha256, fuse_a.report.sha256);
        assert_ne!(fuse_a.report.sha256, nac_a.report.sha256);
    }

    #[test]
    fn generated_body_exports_stl_that_revalidates() {
        let params = WingParams::default();
        let built = build_wing(&params).unwrap();
        let path = temp_path("wing_gen.stl");
        write_stl(&path, &built).unwrap();
        let reloaded = load_and_validate_mesh(&path, CadUnits::Meters).unwrap();
        assert!(reloaded.report.valid_for_solver, "errors: {:?}", reloaded.report.errors);
        assert!(reloaded.report.watertight);
        assert!(
            (reloaded.report.volume_m3 - built.report.volume_m3).abs()
                / built.report.volume_m3
                < 0.01,
            "revalidated volume {} vs built {}",
            reloaded.report.volume_m3,
            built.report.volume_m3
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn build_and_write_body_writes_report_next_to_stl() {
        let path = temp_path("nac_gen.stl");
        let res = build_and_write_body("nacelle", &serde_json::to_value(NacelleParams::default()).unwrap(), &path).unwrap();
        assert!(res.report.valid_for_solver);
        let report_path = path.with_extension("validation.json");
        assert!(report_path.exists(), "report missing at {}", report_path.display());
        let text = std::fs::read_to_string(&report_path).unwrap();
        let parsed: CadValidationReport = serde_json::from_str(&text).unwrap();
        assert!(parsed.valid_for_solver);
        assert_eq!(parsed.triangle_count, res.report.triangle_count);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&report_path);
    }

    #[test]
    fn invalid_body_numbers_are_rejected() {
        let mut bad = WingParams::default();
        bad.tip_chord_m = bad.root_chord_m * 2.0;
        assert!(matches!(build_wing(&bad), Err(CadError::InvalidBody(_))));

        let bad = FuselageParams {
            max_radius_m: -1.0,
            ..Default::default()
        };
        assert!(matches!(build_fuselage(&bad), Err(CadError::InvalidBody(_))));

        let mut bad = NacelleParams::default();
        bad.inner_radius_m = bad.outer_radius_m;
        assert!(matches!(build_nacelle(&bad), Err(CadError::InvalidBody(_))));

        for kind in ["wing", "fuselage", "nacelle"] {
            let p = temp_path("should_not_exist.stl");
            let _ = std::fs::remove_file(&p);
            assert!(build_and_write_body(kind, &serde_json::json!({"span_m": -1.0}), &p).is_err());
            assert!(!p.exists());
        }
        assert!(build_and_write_body("rocket", &serde_json::to_value(WingParams::default()).unwrap(), &temp_path("x.stl")).is_err());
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
    fn a_ply_negative_index_names_the_value_instead_of_mapping_it_to_usize_max() {
        // PLY indices are unsigned. A negative one used to become `usize::MAX`,
        // so the failure surfaced from validation as "index
        // 18446744073709551615 is out of range" and never mentioned the file's
        // actual `-3`.
  let path = temp_path("cube_neg.ply");
        let mut text = String::from(
   "ply\nformat ascii 1.0\nelement vertex 8\n\
             property float x\nproperty float y\nproperty float z\n\
  element face 1\nproperty list uchar int vertex_indices\nend_header\n",
        );
        for v in &CUBE_VERTICES {
  text.push_str(&format!("{} {} {}\n", v[0], v[1], v[2]));
        }
  text.push_str("3 -3 1 2\n");
        std::fs::write(&path, text).unwrap();
        let err = load_and_validate_mesh(&path, CadUnits::Meters)
  .expect_err("a negative PLY index must be refused");
        let msg = err.to_string();
  assert!(msg.contains("-3"), "message must name the value: {msg}");
        assert!(
  !msg.contains("18446744073709551615"),
   "message must not report the synthetic usize::MAX: {msg}"
        );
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
