//! Native STEP AP214 (`AUTOMOTIVE_DESIGN`) writer and reader.
//!
//! The writer mirrors the shape of a classic Open CASCADE AP214
//! solid-BREP file (see `tests/fixtures/unit_box.step`): one
//! `ADVANCED_FACE` per triangle over a `PLANE`, straight `LINE`
//! edges shared between faces, one `MANIFOLD_SOLID_BREP` /
//! `CLOSED_SHELL` per part under a single product and a single
//! `ADVANCED_BREP_SHAPE_REPRESENTATION`, and lengths declared in
//! millimetres.
//!
//! The reader is a small ISO-10303-21 (Part 21) lexer/parser plus
//! a BREP resolver. It triangulates `PLANE` faces as fans and
//! tessellates `CYLINDRICAL_SURFACE` faces by subdividing circular
//! edges (at most 15 degrees per step). Any other surface type is
//! rejected with a clear [`CadError::Parse`] instead of silently
//! producing wrong geometry. Length units are read from the file
//! (`LENGTH_UNIT` / `SI_UNIT` / `CONVERSION_BASED_UNIT`) and
//! coordinates are converted to metres inside the reader.
//!
//! Units contract: for `.step` / `.stp` files the length unit
//! declared in the file is authoritative. `load_and_repair_mesh`
//! special-cases STEP and validates it as metres, so callers
//! should pass `CadUnits::Meters` and STEP coordinates are never
//! scaled twice. See the crate-root load functions.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{CadError, RawMesh, ValidatedMesh};

// ---------------------------------------------------------------------
// Small vector helpers shared by writer and reader.
// ---------------------------------------------------------------------

fn vsub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn vadd(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn vscale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn vdot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn vcross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn vlen(a: [f64; 3]) -> f64 {
    vdot(a, a).sqrt()
}

fn vnormalize(a: [f64; 3]) -> Option<[f64; 3]> {
    let len = vlen(a);
    if len > 0.0 && len.is_finite() {
        Some(vscale(a, 1.0 / len))
    } else {
        None
    }
}

fn canon_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn perr(path: &Path, message: impl Into<String>) -> CadError {
    CadError::Parse {
        path: path.display().to_string(),
        message: message.into(),
    }
}

// ---------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------

/// Format an `f64` as a STEP real. STEP requires a `.` or an
/// exponent; Rust's `Debug` can emit exponent form without a dot
/// (`1e2`), so both cases are normalised here. Negative zero
/// becomes `0.`.
fn fmt_real(x: f64) -> String {
    if x == 0.0 || !x.is_finite() {
        return "0.".to_string();
    }
    let s = format!("{x:?}");
    if let Some(pos) = s.find(['e', 'E']) {
        let (mantissa, exponent) = s.split_at(pos);
        let exponent_digits = &exponent[1..];
        if mantissa.contains('.') {
            format!("{mantissa}E{exponent_digits}")
        } else {
            format!("{mantissa}.E{exponent_digits}")
        }
    } else if s.contains('.') {
        s
    } else {
        format!("{s}.")
    }
}

/// Escape a string for a STEP single-quoted literal.
fn step_quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        match ch {
            '\'' => out.push_str("''"),
            '\\' => out.push('/'),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('\'');
    out
}

/// Current UTC time as an ISO-8601 string for `FILE_NAME`.
fn utc_timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let (hh, mm, ss) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    format!("{year:04}-{month:02}-{day:02}T{hh:02}:{mm:02}:{ss:02}")
}

struct EntityWriter {
    lines: Vec<String>,
}

impl EntityWriter {
    fn new() -> Self {
        Self { lines: vec![String::new()] }
    }
    fn reserve(&mut self) -> usize {
        self.lines.push(String::new());
        self.lines.len() - 1
    }
    fn set(&mut self, id: usize, body: String) {
        self.lines[id] = format!("#{id} = {body};");
    }
    fn emit(&mut self, body: String) -> usize {
        let id = self.reserve();
        self.set(id, body);
        id
    }
}

type DirectionCache = HashMap<(u64, u64, u64), usize>;

fn direction_id(w: &mut EntityWriter, cache: &mut DirectionCache, v: [f64; 3]) -> usize {
    let v = [canon_zero(v[0]), canon_zero(v[1]), canon_zero(v[2])];
    let key = (v[0].to_bits(), v[1].to_bits(), v[2].to_bits());
    if let Some(&id) = cache.get(&key) {
        return id;
    }
    let id = w.emit(format!(
        "DIRECTION('',({},{},{}))",
        fmt_real(v[0]), fmt_real(v[1]), fmt_real(v[2])
    ));
    cache.insert(key, id);
    id
}

/// Parenthesised `#id` list wrapped over several lines so a
/// `CLOSED_SHELL` with thousands of faces is not one huge line.
fn wrap_ref_list(ids: &[usize]) -> String {
    let mut out = String::from("(");
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            if i % 12 == 0 {
                out.push_str(",\n    ");
            } else {
                out.push_str(", ");
            }
        }
        out.push_str(&format!("#{id}"));
    }
    out.push(')');
    out
}

/// One part prepared for writing: its solid-BREP name plus the
/// millimetre geometry (per-part vertex indices stay local to the
/// part, so coincident points in different solids never merge).
struct PreparedPart {
    name: String,
    verts_mm: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    tri_geom: Vec<([f64; 3], [f64; 3])>,
    edges: BTreeMap<(usize, usize), ()>,
}

/// Writes a validated mesh (in metres) as a STEP AP214 solid BREP
/// in millimetres. One planar `ADVANCED_FACE` is emitted per
/// triangle, mirroring the entity-graph shape of an Open CASCADE
/// AP214 export. The mesh must have passed validation; invalid
/// meshes are refused, like [`crate::write_stl`].
pub fn write_step_ap214(
    path: &Path,
    mesh: &ValidatedMesh,
    product_name: &str,
) -> Result<(), CadError> {
    write_step_ap214_parts(path, &[(product_name.to_string(), mesh)])
}

/// Writes several validated meshes (in metres) as ONE STEP AP214
/// file in millimetres: a single product whose single
/// `ADVANCED_BREP_SHAPE_REPRESENTATION` lists one
/// `MANIFOLD_SOLID_BREP` (each with its own `CLOSED_SHELL`) per
/// part, named by the part's name. Every part must have passed
/// validation; an empty part list or any invalid part is refused
/// before a file is created. The native reader concatenates all
/// solids back into one mesh.
pub fn write_step_ap214_parts(
    path: &Path,
    parts: &[(String, &ValidatedMesh)],
) -> Result<(), CadError> {
    let refuse = |msg: String| {
        CadError::InvalidBody(format!("refusing to write STEP '{}': {msg}", path.display()))
    };
    if parts.is_empty() {
        return Err(refuse(
            "no parts supplied (at least one solid is required)".to_string(),
        ));
    }
    let mut prepared: Vec<PreparedPart> = Vec::with_capacity(parts.len());
    for (index, (part_name, mesh)) in parts.iter().enumerate() {
        let label = if part_name.trim().is_empty() {
            format!("part {}", index + 1)
        } else {
            part_name.clone()
        };
        if !mesh.report.valid_for_solver {
            return Err(refuse(format!(
                "part '{label}': mesh is not valid for solver: {:?}",
                mesh.report.errors
            )));
        }
        if mesh.vertices_m.is_empty() || mesh.triangles.is_empty() {
            return Err(refuse(format!(
                "part '{label}': mesh contains zero vertices or triangles"
            )));
        }
        let mut verts_mm: Vec<[f64; 3]> = Vec::with_capacity(mesh.vertices_m.len());
        for v in &mesh.vertices_m {
            if v.iter().any(|x| !x.is_finite()) {
                return Err(refuse(format!(
                    "part '{label}': mesh contains non-finite coordinates"
                )));
            }
            verts_mm.push([v[0] * 1000.0, v[1] * 1000.0, v[2] * 1000.0]);
        }
        let mut tri_geom: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(mesh.triangles.len());
        let mut edges: BTreeMap<(usize, usize), ()> = BTreeMap::new();
        for tri in &mesh.triangles {
            for &idx in tri {
                if idx >= verts_mm.len() {
                    return Err(refuse(format!(
                        "part '{label}': triangle references vertex index {idx} outside 0..{}",
                        verts_mm.len()
                    )));
                }
            }
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                return Err(refuse(format!("part '{label}': degenerate triangle {tri:?}")));
            }
            let (a, b, c) = (verts_mm[tri[0]], verts_mm[tri[1]], verts_mm[tri[2]]);
            let normal = vnormalize(vcross(vsub(b, a), vsub(c, a)))
                .ok_or_else(|| refuse(format!("part '{label}': degenerate triangle {tri:?}")))?;
            let xdir = vnormalize(vsub(b, a))
                .ok_or_else(|| refuse(format!("part '{label}': degenerate triangle {tri:?}")))?;
            tri_geom.push((normal, xdir));
            for k in 0..3 {
                let (u, v) = (tri[k], tri[(k + 1) % 3]);
                edges.insert((u.min(v), u.max(v)), ());
            }
        }
        prepared.push(PreparedPart {
            name: label,
            verts_mm,
            triangles: mesh.triangles.clone(),
            tri_geom,
            edges,
        });
    }
    // One product for the whole file: a single part names it (the
    // historical `write_step_ap214` behaviour); several parts share
    // the generic product name and keep their own names on their
    // `MANIFOLD_SOLID_BREP` entities.
    let product = if parts.len() == 1 && !parts[0].0.trim().is_empty() {
        parts[0].0.clone()
    } else {
        "blackbird-cad product".to_string()
    };
    let quoted_product = step_quoted(&product);

    let mut w = EntityWriter::new();
    let id_app_protocol = w.reserve();
    let id_app_context = w.reserve();
    let id_shape_def_rep = w.reserve();
    let id_prod_def_shape = w.reserve();
    let id_product_definition = w.reserve();
    let id_prod_def_formation = w.reserve();
    let id_product = w.reserve();
    let id_product_context = w.reserve();
    let id_prod_def_context = w.reserve();
    let id_brep_repr = w.reserve();
    let id_global_axis = w.reserve();
    let id_origin_point = w.reserve();
    let id_dir_z_global = w.reserve();
    let id_dir_x_global = w.reserve();
    let id_manifolds: Vec<usize> = (0..prepared.len()).map(|_| w.reserve()).collect();
    let id_closed_shells: Vec<usize> = (0..prepared.len()).map(|_| w.reserve()).collect();

    let mut dir_cache: DirectionCache = HashMap::new();
    dir_cache.insert((0.0f64.to_bits(), 0.0f64.to_bits(), 1.0f64.to_bits()), id_dir_z_global);
    dir_cache.insert((1.0f64.to_bits(), 0.0f64.to_bits(), 0.0f64.to_bits()), id_dir_x_global);
    w.set(id_origin_point, "CARTESIAN_POINT('',(0.,0.,0.))".to_string());
    w.set(id_dir_z_global, "DIRECTION('',(0.,0.,1.))".to_string());
    w.set(id_dir_x_global, "DIRECTION('',(1.,0.,0.))".to_string());
    w.set(
        id_global_axis,
        format!("AXIS2_PLACEMENT_3D('',#{id_origin_point},#{id_dir_z_global},#{id_dir_x_global})"),
    );

    // Geometry is emitted per part: each part keeps its own
    // cartesian points, vertex points, edge curves and faces, and
    // collects the face ids for its own CLOSED_SHELL. Only the
    // direction cache (exact direction vectors) is shared.
    let mut shell_face_ids: Vec<Vec<usize>> = Vec::with_capacity(prepared.len());
    for part in &prepared {
        let verts_mm = &part.verts_mm;
        let mut cart_ids: Vec<usize> = Vec::with_capacity(verts_mm.len());
        let mut vertex_point_ids: Vec<usize> = Vec::with_capacity(verts_mm.len());
        for v in verts_mm {
            let cart = w.emit(format!(
                "CARTESIAN_POINT('',({},{},{}))",
                fmt_real(v[0]), fmt_real(v[1]), fmt_real(v[2])
            ));
            let vp = w.emit(format!("VERTEX_POINT('',#{cart})"));
            cart_ids.push(cart);
            vertex_point_ids.push(vp);
        }

        let mut edge_curve_ids: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for &(a, b) in part.edges.keys() {
            let unit = vnormalize(vsub(verts_mm[b], verts_mm[a])).ok_or_else(|| {
                refuse(format!("part '{}': edge {a}-{b} has zero length", part.name))
            })?;
            let dir = direction_id(&mut w, &mut dir_cache, unit);
            let vector = w.emit(format!("VECTOR('',#{dir},1.)"));
            let line = w.emit(format!("LINE('',#{},#{vector})", cart_ids[a]));
            let curve = w.emit(format!(
                "EDGE_CURVE('',#{},#{},#{line},.T.)",
                vertex_point_ids[a], vertex_point_ids[b]
            ));
            edge_curve_ids.insert((a, b), curve);
        }

        let mut face_ids: Vec<usize> = Vec::with_capacity(part.triangles.len());
        for (tri, &(normal, xdir)) in part.triangles.iter().zip(&part.tri_geom) {
            let dz = direction_id(&mut w, &mut dir_cache, normal);
            let dx = direction_id(&mut w, &mut dir_cache, xdir);
            let axis = w.emit(format!(
                "AXIS2_PLACEMENT_3D('',#{},#{dz},#{dx})",
                cart_ids[tri[0]]
            ));
            let plane = w.emit(format!("PLANE('',#{axis})"));
            let mut oriented_ids: Vec<usize> = Vec::with_capacity(3);
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                let key = (a.min(b), a.max(b));
                let edge_curve = edge_curve_ids[&key];
                let sense = if a == key.0 { ".T." } else { ".F." };
                oriented_ids.push(w.emit(format!("ORIENTED_EDGE('',*,*,#{edge_curve},{sense})")));
            }
            let loop_id = w.emit(format!("EDGE_LOOP('',{})", wrap_ref_list(&oriented_ids)));
            let bound = w.emit(format!("FACE_OUTER_BOUND('',#{loop_id},.T.)"));
            let face = w.emit(format!("ADVANCED_FACE('',(#{bound}),#{plane},.T.)"));
            face_ids.push(face);
        }
        shell_face_ids.push(face_ids);
    }

    let id_context = w.reserve();
    let id_length_unit = w.reserve();
    let id_angle_unit = w.reserve();
    let id_solid_angle_unit = w.reserve();
    let id_uncertainty = w.reserve();
    w.set(
        id_length_unit,
        "( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )".to_string(),
    );
    w.set(
        id_angle_unit,
        "( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )".to_string(),
    );
    w.set(
        id_solid_angle_unit,
        "( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )".to_string(),
    );
    w.set(
        id_uncertainty,
        format!(
            "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#{id_length_unit},'distance_accuracy_value','confusion accuracy')"
        ),
    );
    w.set(
        id_context,
        format!(
            "( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{id_uncertainty})) GLOBAL_UNIT_ASSIGNED_CONTEXT((#{id_length_unit},#{id_angle_unit},#{id_solid_angle_unit})) REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY') )"
        ),
    );

    w.set(
        id_app_protocol,
        format!(
            "APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{id_app_context})"
        ),
    );
    w.set(
        id_app_context,
        "APPLICATION_CONTEXT('core data for automotive mechanical design processes')".to_string(),
    );
    w.set(
        id_shape_def_rep,
        format!("SHAPE_DEFINITION_REPRESENTATION(#{id_prod_def_shape},#{id_brep_repr})"),
    );
    w.set(
        id_prod_def_shape,
        format!("PRODUCT_DEFINITION_SHAPE('','',#{id_product_definition})"),
    );
    w.set(
        id_product_definition,
        format!("PRODUCT_DEFINITION('design','',#{id_prod_def_formation},#{id_prod_def_context})"),
    );
    w.set(
        id_prod_def_formation,
        format!("PRODUCT_DEFINITION_FORMATION('','',#{id_product})"),
    );
    w.set(
        id_product,
        format!("PRODUCT({quoted_product},{quoted_product},'',(#{id_product_context}))"),
    );
    w.set(
        id_product_context,
        format!("PRODUCT_CONTEXT('',#{id_app_context},'mechanical')"),
    );
    w.set(
        id_prod_def_context,
        format!("PRODUCT_DEFINITION_CONTEXT('part definition',#{id_app_context},'design')"),
    );
    let mut brep_items = format!("#{id_global_axis}");
    for id in &id_manifolds {
        brep_items.push_str(&format!(",#{id}"));
    }
    w.set(
        id_brep_repr,
        format!("ADVANCED_BREP_SHAPE_REPRESENTATION('',({brep_items}),#{id_context})"),
    );
    for (index, part) in prepared.iter().enumerate() {
        w.set(
            id_manifolds[index],
            format!(
                "MANIFOLD_SOLID_BREP({},#{})",
                step_quoted(&part.name),
                id_closed_shells[index]
            ),
        );
        w.set(
            id_closed_shells[index],
            format!("CLOSED_SHELL('',{})", wrap_ref_list(&shell_face_ids[index])),
        );
    }

    let mut out = String::new();
    out.push_str("ISO-10303-21;\nHEADER;\n");
    out.push_str(&format!(
        "FILE_NAME({quoted_product},{ts},('blackbird-cad'),('blackbird-cad'),'blackbird-cad STEP AP214 writer','blackbird-cad','');\n",
        ts = step_quoted(&utc_timestamp())
    ));
    out.push_str("FILE_DESCRIPTION(('blackbird-cad Model'),'2;1');\n");
    out.push_str("FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n");
    out.push_str("ENDSEC;\nDATA;\n");
    for line in w.lines.iter().skip(1) {
        out.push_str(line);
        out.push('\n');
    }
    out.push_str("ENDSEC;\nEND-ISO-10303-21;\n");

    std::fs::write(path, out).map_err(|source| CadError::Io {
        path: path.display().to_string(),
        source,
    })
}

// ---------------------------------------------------------------------
// Reader: Part 21 lexer
// ---------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Semi,
    Comma,
    LParen,
    RParen,
    Eq,
    Star,
    Dollar,
    Hash(usize),
    Int(i64),
    Real(f64),
    Str(String),
    Enum(String),
    Ident(String),
}

#[derive(Debug, Clone, PartialEq)]
enum Value {
    Ref(usize),
    Int(i64),
    Real(f64),
    Str(String),
    Enum(String),
    Typed(String, Vec<Value>),
    List(Vec<Value>),
    Omitted,
    Star,
}

fn parse_number_token(chars: &[char], pos: &mut usize, path: &Path) -> Result<Token, CadError> {
    let start = *pos;
    if chars[*pos] == '-' || chars[*pos] == '+' {
        *pos += 1;
    }
    while *pos < chars.len() && chars[*pos].is_ascii_digit() {
        *pos += 1;
    }
    let mut is_real = false;
    if *pos < chars.len() && chars[*pos] == '.' {
        is_real = true;
        *pos += 1;
        while *pos < chars.len() && chars[*pos].is_ascii_digit() {
            *pos += 1;
        }
    }
    if *pos < chars.len() && matches!(chars[*pos], 'e' | 'E' | 'd' | 'D') {
        is_real = true;
        *pos += 1;
        if *pos < chars.len() && (chars[*pos] == '-' || chars[*pos] == '+') {
            *pos += 1;
        }
        let exp_start = *pos;
        while *pos < chars.len() && chars[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos == exp_start {
            return Err(perr(path, "malformed number: exponent with no digits"));
        }
    }
    let text: String = chars[start..*pos]
        .iter()
        .map(|&c| if c == 'd' || c == 'D' { 'E' } else { c })
        .collect();
    if is_real {
        text.parse::<f64>()
            .map(Token::Real)
            .map_err(|_| perr(path, format!("malformed real number '{text}' in STEP file")))
    } else {
        match text.parse::<i64>() {
            Ok(v) => Ok(Token::Int(v)),
            Err(_) => text
                .parse::<f64>()
                .map(Token::Real)
                .map_err(|_| perr(path, format!("malformed integer '{text}' in STEP file"))),
        }
    }
}

fn tokenize_step(text: &str, path: &Path) -> Result<Vec<Token>, CadError> {
    let chars: Vec<char> = text.chars().collect();
    let mut tokens: Vec<Token> = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '/' {
            if i + 1 < chars.len() && chars[i + 1] == '*' {
                i += 2;
                let mut closed = false;
                while i + 1 < chars.len() {
                    if chars[i] == '*' && chars[i + 1] == '/' {
                        i += 2;
                        closed = true;
                        break;
                    }
                    i += 1;
                }
                if !closed {
                    return Err(perr(path, "unterminated /* comment in STEP file"));
                }
                continue;
            }
            return Err(perr(path, "unexpected '/' in STEP file"));
        }
        match c {
            ';' => { tokens.push(Token::Semi); i += 1; }
            ',' => { tokens.push(Token::Comma); i += 1; }
            '(' => { tokens.push(Token::LParen); i += 1; }
            ')' => { tokens.push(Token::RParen); i += 1; }
            '=' => { tokens.push(Token::Eq); i += 1; }
            '*' => { tokens.push(Token::Star); i += 1; }
            '$' => { tokens.push(Token::Dollar); i += 1; }
            '#' => {
                i += 1;
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if i == start {
                    return Err(perr(path, "'#' in STEP file is not followed by an entity id"));
                }
                let digits: String = chars[start..i].iter().collect();
                let id = digits.parse::<usize>()
                    .map_err(|_| perr(path, format!("bad entity id '#{digits}' in STEP file")))?;
                tokens.push(Token::Hash(id));
            }
            '\'' => {
                i += 1;
                let mut s = String::new();
                loop {
                    if i >= chars.len() {
                        return Err(perr(path, "unterminated string literal in STEP file"));
                    }
                    if chars[i] == '\'' {
                        if i + 1 < chars.len() && chars[i + 1] == '\'' {
                            s.push('\'');
                            i += 2;
                        } else {
                            i += 1;
                            break;
                        }
                    } else {
                        s.push(chars[i]);
                        i += 1;
                    }
                }
                tokens.push(Token::Str(s));
            }
            '.' => {
                let next_is_digit = i + 1 < chars.len() && chars[i + 1].is_ascii_digit();
                if next_is_digit {
                    tokens.push(parse_number_token(&chars, &mut i, path)?);
                } else {
                    i += 1;
                    let start = i;
                    while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                        i += 1;
                    }
                    if i == start || i >= chars.len() || chars[i] != '.' {
                        return Err(perr(path, "malformed enumeration literal in STEP file"));
                    }
                    let name: String = chars[start..i].iter().collect::<String>().to_ascii_uppercase();
                    i += 1;
                    tokens.push(Token::Enum(name));
                }
            }
            '-' | '+' => {
                let is_number = (i + 1 < chars.len() && chars[i + 1].is_ascii_digit())
                    || (i + 2 < chars.len() && chars[i + 1] == '.' && chars[i + 2].is_ascii_digit());
                if is_number {
                    tokens.push(parse_number_token(&chars, &mut i, path)?);
                } else {
                    return Err(perr(path, format!("unexpected '{c}' outside an identifier in STEP file")));
                }
            }
            c if c.is_ascii_digit() => {
                tokens.push(parse_number_token(&chars, &mut i, path)?);
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '-') {
                    i += 1;
                }
                let ident: String = chars[start..i].iter().collect::<String>().to_ascii_uppercase();
                tokens.push(Token::Ident(ident));
            }
            other => {
                return Err(perr(path, format!("unexpected character '{other}' in STEP file")));
            }
        }
    }
    Ok(tokens)
}

// ---------------------------------------------------------------------
// Reader: Part 21 instance parser
// ---------------------------------------------------------------------

struct ParsedFile {
    entities: HashMap<usize, Vec<(String, Vec<Value>)>>,
    order: Vec<usize>,
}

impl ParsedFile {
    fn subs(&self, id: usize) -> Option<&Vec<(String, Vec<Value>)>> {
        self.entities.get(&id)
    }
    fn has(&self, id: usize, type_name: &str) -> bool {
        self.subs(id).is_some_and(|subs| subs.iter().any(|(name, _)| name == type_name))
    }
    fn first_type(&self, id: usize) -> Option<String> {
        self.subs(id).and_then(|subs| subs.first()).map(|(name, _)| name.clone())
    }
}

fn find_sub<'a>(parsed: &'a ParsedFile, id: usize, type_name: &str) -> Option<&'a Vec<Value>> {
    parsed.subs(id)?.iter().find(|(name, _)| name == type_name).map(|(_, args)| args)
}

struct TokenParser {
    tokens: Vec<Token>,
    pos: usize,
}

impl TokenParser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }
    fn bump(&mut self) -> Option<Token> {
        let tok = self.tokens.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }
    fn expect_ident(&mut self, path: &Path, what: &str) -> Result<String, CadError> {
        match self.bump() {
            Some(Token::Ident(name)) => Ok(name),
            other => Err(perr(path, format!("expected {what} in STEP file, found {other:?}"))),
        }
    }
    fn expect_token(&mut self, expected: &Token, path: &Path, what: &str) -> Result<(), CadError> {
        match self.bump() {
            Some(ref tok) if tok == expected => Ok(()),
            other => Err(perr(path, format!("expected {what} ({expected:?}) in STEP file, found {other:?}"))),
        }
    }
    fn parse_sequence(&mut self, path: &Path) -> Result<Vec<Value>, CadError> {
        let mut values = Vec::new();
        if matches!(self.peek(), Some(Token::RParen)) {
            self.bump();
            return Ok(values);
        }
        loop {
            values.push(self.parse_value(path)?);
            match self.bump() {
                Some(Token::Comma) => {}
                Some(Token::RParen) => break,
                other => {
                    return Err(perr(path, format!("expected ',' or ')' in STEP value list, found {other:?}")));
                }
            }
        }
        Ok(values)
    }
    fn parse_value(&mut self, path: &Path) -> Result<Value, CadError> {
        match self.bump() {
            Some(Token::Hash(id)) => Ok(Value::Ref(id)),
            Some(Token::Int(v)) => Ok(Value::Int(v)),
            Some(Token::Real(v)) => Ok(Value::Real(v)),
            Some(Token::Str(s)) => Ok(Value::Str(s)),
            Some(Token::Enum(s)) => Ok(Value::Enum(s)),
            Some(Token::Star) => Ok(Value::Star),
            Some(Token::Dollar) => Ok(Value::Omitted),
            Some(Token::LParen) => Ok(Value::List(self.parse_sequence(path)?)),
            Some(Token::Ident(name)) => {
                self.expect_token(&Token::LParen, path, &format!("'(' after typed value {name}"))?;
                let args = self.parse_sequence(path)?;
                Ok(Value::Typed(name, args))
            }
            other => Err(perr(path, format!("unexpected token {other:?} where a STEP value was expected"))),
        }
    }
    fn parse_instances(&mut self, path: &Path) -> Result<ParsedFile, CadError> {
        let mut parsed = ParsedFile { entities: HashMap::new(), order: Vec::new() };
        loop {
            let mut found_data = false;
            while self.pos < self.tokens.len() {
                if matches!(self.peek(), Some(Token::Ident(name)) if name == "DATA") {
                    self.bump();
                    found_data = true;
                    break;
                }
                self.pos += 1;
            }
            if !found_data {
                break;
            }
            if matches!(self.peek(), Some(Token::Semi)) {
                self.bump();
            }
            loop {
                match self.peek() {
                    None => return Err(perr(path, "STEP file ends inside DATA section (no ENDSEC)")),
                    Some(Token::Ident(name)) if name == "ENDSEC" => {
                        self.bump();
                        break;
                    }
                    Some(Token::Hash(_)) => {}
                    other => {
                        return Err(perr(path, format!("expected '#id' or ENDSEC in DATA section, found {other:?}")));
                    }
                }
                let id = match self.bump() {
                    Some(Token::Hash(id)) => id,
                    _ => unreachable!("peek checked Hash"),
                };
                self.expect_token(&Token::Eq, path, &format!("'=' after #{id}"))?;
                let mut subs: Vec<(String, Vec<Value>)> = Vec::new();
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.bump();
                    while !matches!(self.peek(), Some(Token::RParen)) {
                        if self.peek().is_none() {
                            return Err(perr(path, format!("unterminated complex instance #{id} in STEP file")));
                        }
                        let type_name = self.expect_ident(path, &format!("entity type in complex instance #{id}"))?;
                        self.expect_token(&Token::LParen, path, &format!("'(' after {type_name}"))?;
                        let args = self.parse_sequence(path)?;
                        subs.push((type_name, args));
                    }
                    self.bump();
                } else {
                    let type_name = self.expect_ident(path, &format!("entity type for #{id}"))?;
                    self.expect_token(&Token::LParen, path, &format!("'(' after {type_name}"))?;
                    let args = self.parse_sequence(path)?;
                    subs.push((type_name, args));
                }
                self.expect_token(&Token::Semi, path, &format!("';' after instance #{id}"))?;
                if parsed.entities.insert(id, subs).is_some() {
                    return Err(perr(path, format!("duplicate entity id #{id} in STEP file")));
                }
                parsed.order.push(id);
            }
        }
        Ok(parsed)
    }
}

// ---------------------------------------------------------------------
// Reader: value helpers
// ---------------------------------------------------------------------

fn numeric_value(v: &Value) -> Option<f64> {
    match v {
        Value::Int(i) => Some(*i as f64),
        Value::Real(r) => Some(*r),
        Value::Typed(_, args) => args.first().and_then(numeric_value),
        _ => None,
    }
}

fn ref_at(args: &[Value], idx: usize) -> Option<usize> {
    match args.get(idx) {
        Some(Value::Ref(id)) => Some(*id),
        _ => None,
    }
}

fn numeric_at(args: &[Value], idx: usize) -> Option<f64> {
    args.get(idx).and_then(numeric_value)
}

fn bool_at(args: &[Value], idx: usize, default: bool) -> bool {
    match args.get(idx) {
        Some(Value::Enum(s)) if s == "T" => true,
        Some(Value::Enum(s)) if s == "F" => false,
        Some(Value::Int(i)) => *i != 0,
        _ => default,
    }
}

fn list_refs_at(args: &[Value], idx: usize) -> Vec<usize> {
    match args.get(idx) {
        Some(Value::List(items)) => items.iter().filter_map(|item| match item {
            Value::Ref(id) => Some(*id),
            _ => None,
        }).collect(),
        _ => Vec::new(),
    }
}

fn cartesian_point(parsed: &ParsedFile, id: usize, path: &Path) -> Result<[f64; 3], CadError> {
    let args = find_sub(parsed, id, "CARTESIAN_POINT")
        .ok_or_else(|| perr(path, format!("entity #{id} is not a CARTESIAN_POINT in STEP file")))?;
    let coords = match args.get(1) {
        Some(Value::List(items)) => items,
        _ => return Err(perr(path, format!("CARTESIAN_POINT #{id} has no coordinate list"))),
    };
    if coords.len() < 2 || coords.len() > 3 {
        return Err(perr(path, format!("CARTESIAN_POINT #{id} has {} coordinates (expected 2 or 3)", coords.len())));
    }
    let mut out = [0.0; 3];
    for (slot, item) in out.iter_mut().zip(coords.iter()) {
        *slot = numeric_value(item).ok_or_else(|| perr(path, format!("CARTESIAN_POINT #{id} has a non-numeric coordinate")))?;
    }
    Ok(out)
}

fn direction_vec(parsed: &ParsedFile, id: usize, path: &Path) -> Result<[f64; 3], CadError> {
    let args = find_sub(parsed, id, "DIRECTION")
        .ok_or_else(|| perr(path, format!("entity #{id} is not a DIRECTION in STEP file")))?;
    let coords = match args.get(1) {
        Some(Value::List(items)) => items,
        _ => return Err(perr(path, format!("DIRECTION #{id} has no coordinate list"))),
    };
    let mut out = [0.0; 3];
    for (slot, item) in out.iter_mut().zip(coords.iter()) {
        *slot = numeric_value(item).ok_or_else(|| perr(path, format!("DIRECTION #{id} has a non-numeric component")))?;
    }
    vnormalize(out).ok_or_else(|| perr(path, format!("DIRECTION #{id} is a zero vector")))
}

fn arbitrary_perpendicular(z: [f64; 3]) -> [f64; 3] {
    let seed = if z[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    vnormalize(vsub(seed, vscale(z, vdot(seed, z)))).unwrap_or([0.0, 0.0, 1.0])
}

#[derive(Debug, Clone, Copy)]
struct Axis2 {
    origin: [f64; 3],
    z: [f64; 3],
    x: [f64; 3],
    y: [f64; 3],
}

fn axis2_placement(parsed: &ParsedFile, id: usize, path: &Path) -> Result<Axis2, CadError> {
    let args = find_sub(parsed, id, "AXIS2_PLACEMENT_3D")
        .or_else(|| find_sub(parsed, id, "AXIS2_PLACEMENT_2D"))
        .ok_or_else(|| perr(path, format!("entity #{id} is not an AXIS2_PLACEMENT_3D in STEP file")))?;
    let origin = match ref_at(args, 1) {
        Some(point_id) => cartesian_point(parsed, point_id, path)?,
        None => [0.0; 3],
    };
    let z = match ref_at(args, 2) {
        Some(dir_id) => direction_vec(parsed, dir_id, path)?,
        None => [0.0, 0.0, 1.0],
    };
    let x = match ref_at(args, 3) {
        Some(dir_id) => {
            let raw = direction_vec(parsed, dir_id, path)?;
            let projected = vsub(raw, vscale(z, vdot(raw, z)));
            vnormalize(projected).unwrap_or_else(|| arbitrary_perpendicular(z))
        }
        None => arbitrary_perpendicular(z),
    };
    let y = vcross(z, x);
    Ok(Axis2 { origin, z, x, y })
}

fn vertex_coord(parsed: &ParsedFile, vertex_id: usize, path: &Path) -> Result<[f64; 3], CadError> {
    if let Some(subs) = parsed.subs(vertex_id) {
        for (_, args) in subs {
            for arg in args {
                if let Value::Ref(target) = arg {
                    if parsed.has(*target, "CARTESIAN_POINT") {
                        return cartesian_point(parsed, *target, path);
                    }
                }
            }
        }
    }
    Err(perr(path, format!("vertex #{vertex_id} in STEP file has no CARTESIAN_POINT")))
}

// ---------------------------------------------------------------------
// Reader: length units
// ---------------------------------------------------------------------

fn si_prefix_factor(name: &str) -> Option<f64> {
    Some(match name {
        "YOTTA" => 1e24,
        "ZETTA" => 1e21,
        "EXA" => 1e18,
        "PETA" => 1e15,
        "TERA" => 1e12,
        "GIGA" => 1e9,
        "MEGA" => 1e6,
        "KILO" => 1e3,
        "HECTO" => 1e2,
        "DECA" => 1e1,
        "DECI" => 1e-1,
        "CENTI" => 1e-2,
        "MILLI" => 1e-3,
        "MICRO" => 1e-6,
        "NANO" => 1e-9,
        "PICO" => 1e-12,
        "FEMTO" => 1e-15,
        "ATTO" => 1e-18,
        "ZEPTO" => 1e-21,
        "YOCTO" => 1e-24,
        _ => return None,
    })
}

fn length_unit_scale(
    parsed: &ParsedFile,
    id: usize,
    path: &Path,
    depth: usize,
    visited: &mut HashSet<usize>,
) -> Result<f64, CadError> {
    if depth > 8 || !visited.insert(id) {
        return Err(perr(path, format!("cyclic or overly deep LENGTH_UNIT definition at #{id}")));
    }
    if let Some(args) = find_sub(parsed, id, "SI_UNIT") {
        let unit_name = match args.get(1) {
            Some(Value::Enum(s)) => s.clone(),
            Some(Value::Str(s)) => s.to_ascii_uppercase(),
            _ => return Err(perr(path, format!("SI_UNIT #{id} has no unit name in STEP file"))),
        };
        if unit_name != "METRE" {
            return Err(perr(path, format!("unsupported STEP length unit '{unit_name}' (#{id}); only METRE-based units are supported")));
        }
        return Ok(match args.first() {
            None | Some(Value::Omitted) | Some(Value::Star) => 1.0,
            Some(Value::Enum(prefix)) => si_prefix_factor(prefix)
                .ok_or_else(|| perr(path, format!("unsupported SI prefix '{prefix}' on LENGTH_UNIT #{id}")))?,
            Some(Value::Str(s)) if s.is_empty() => 1.0,
            other => return Err(perr(path, format!("unsupported SI prefix {other:?} on LENGTH_UNIT #{id}"))),
        });
    }
    if let Some(args) = find_sub(parsed, id, "CONVERSION_BASED_UNIT") {
        let measure_id = ref_at(args, 2)
            .ok_or_else(|| perr(path, format!("CONVERSION_BASED_UNIT #{id} has no conversion factor reference")))?;
        let measure_args = find_sub(parsed, measure_id, "MEASURE_WITH_UNIT")
            .or_else(|| find_sub(parsed, measure_id, "UNCERTAINTY_MEASURE_WITH_UNIT"))
            .ok_or_else(|| perr(path, format!("conversion factor #{measure_id} is not a MEASURE_WITH_UNIT")))?;
        let value = numeric_at(measure_args, 0)
            .ok_or_else(|| perr(path, format!("MEASURE_WITH_UNIT #{measure_id} has no numeric value")))?;
        let base_id = ref_at(measure_args, 1)
            .ok_or_else(|| perr(path, format!("MEASURE_WITH_UNIT #{measure_id} has no unit reference")))?;
        let base = length_unit_scale(parsed, base_id, path, depth + 1, visited)?;
        return Ok(value * base);
    }
    Err(perr(
        path,
        format!(
            "unsupported LENGTH_UNIT form at #{id} (entity types: {:?}); expected SI_UNIT or CONVERSION_BASED_UNIT",
            parsed.subs(id).map(|subs| subs.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>())
        ),
    ))
}

fn resolve_length_scale(parsed: &ParsedFile, path: &Path) -> Result<f64, CadError> {
    let mut candidates: Vec<usize> = Vec::new();
    for &id in &parsed.order {
        if let Some(args) = find_sub(parsed, id, "ADVANCED_BREP_SHAPE_REPRESENTATION") {
            if let Some(context_id) = ref_at(args, 2) {
                if let Some(unit_args) = find_sub(parsed, context_id, "GLOBAL_UNIT_ASSIGNED_CONTEXT") {
                    for unit_id in list_refs_at(unit_args, 0) {
                        if parsed.has(unit_id, "LENGTH_UNIT") {
                            candidates.push(unit_id);
                        }
                    }
                }
            }
        }
    }
    if candidates.is_empty() {
        for &id in &parsed.order {
            if parsed.has(id, "LENGTH_UNIT") {
                candidates.push(id);
            }
        }
    }
    let first = candidates.first().copied().ok_or_else(|| {
        perr(path, "STEP file declares no LENGTH_UNIT; units are never guessed, so the file cannot be loaded")
    })?;
    length_unit_scale(parsed, first, path, 0, &mut HashSet::new())
}

// ---------------------------------------------------------------------
// Reader: vertex pool with tolerance merging
// ---------------------------------------------------------------------

struct VertexPool {
    vertices: Vec<[f64; 3]>,
    grid: HashMap<(i64, i64, i64), Vec<usize>>,
    scale: f64,
    eps: f64,
}

impl VertexPool {
    fn new(scale: f64) -> Self {
        Self { vertices: Vec::new(), grid: HashMap::new(), scale, eps: 1e-7 }
    }
    fn cell_of(&self, p: [f64; 3]) -> (i64, i64, i64) {
        (
            (p[0] / self.eps).floor() as i64,
            (p[1] / self.eps).floor() as i64,
            (p[2] / self.eps).floor() as i64,
        )
    }
    fn insert_file(&mut self, p_file: [f64; 3]) -> usize {
        self.insert_m([
            canon_zero(p_file[0] * self.scale),
            canon_zero(p_file[1] * self.scale),
            canon_zero(p_file[2] * self.scale),
        ])
    }
    fn insert_m(&mut self, p: [f64; 3]) -> usize {
        let cell = self.cell_of(p);
        let mut best: Option<usize> = None;
        let mut best_d2 = self.eps * self.eps;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = (cell.0 + dx, cell.1 + dy, cell.2 + dz);
                    if let Some(indices) = self.grid.get(&key) {
                        for &idx in indices {
                            let d = vsub(self.vertices[idx], p);
                            let d2 = vdot(d, d);
                            if d2 <= best_d2 {
                                best_d2 = d2;
                                best = Some(idx);
                            }
                        }
                    }
                }
            }
        }
        if let Some(idx) = best {
            return idx;
        }
        let idx = self.vertices.len();
        self.vertices.push(p);
        self.grid.entry(cell).or_default().push(idx);
        idx
    }
}

// ---------------------------------------------------------------------
// Reader: edges and curves
// ---------------------------------------------------------------------

#[derive(Debug, Clone)]
enum CurveKind {
    Line,
    Circle { axis: Axis2, radius: f64, sign: f64 },
    Ellipse { axis: Axis2, semi_major: f64, semi_minor: f64, sign: f64 },
}

fn resolve_curve_inner(
    parsed: &ParsedFile,
    id: usize,
    sign: f64,
    path: &Path,
    depth: usize,
) -> Result<CurveKind, CadError> {
    if depth > 16 {
        return Err(perr(path, format!("edge curve definition at #{id} is nested too deeply in STEP file")));
    }
    if let Some(args) = find_sub(parsed, id, "SURFACE_CURVE") {
        let master = ref_at(args, 1).ok_or_else(|| perr(path, format!("SURFACE_CURVE #{id} has no master curve")))?;
        return resolve_curve_inner(parsed, master, sign, path, depth + 1);
    }
    if let Some(args) = find_sub(parsed, id, "ORIENTED_CURVE") {
        let curve = ref_at(args, 1).ok_or_else(|| perr(path, format!("ORIENTED_CURVE #{id} has no curve reference")))?;
        let flip = if bool_at(args, 2, true) { 1.0 } else { -1.0 };
        return resolve_curve_inner(parsed, curve, sign * flip, path, depth + 1);
    }
    if let Some(args) = find_sub(parsed, id, "TRIMMED_CURVE") {
        let basis = ref_at(args, 1).ok_or_else(|| perr(path, format!("TRIMMED_CURVE #{id} has no basis curve")))?;
        return resolve_curve_inner(parsed, basis, sign, path, depth + 1);
    }
    if parsed.has(id, "LINE") {
        return Ok(CurveKind::Line);
    }
    if let Some(args) = find_sub(parsed, id, "CIRCLE") {
        let axis_id = ref_at(args, 1).ok_or_else(|| perr(path, format!("CIRCLE #{id} has no AXIS2_PLACEMENT_3D")))?;
        let radius = numeric_at(args, 2).ok_or_else(|| perr(path, format!("CIRCLE #{id} has no radius")))?;
        if radius <= 0.0 || !radius.is_finite() {
            return Err(perr(path, format!("CIRCLE #{id} has invalid radius {radius}")));
        }
        return Ok(CurveKind::Circle { axis: axis2_placement(parsed, axis_id, path)?, radius, sign });
    }
    if let Some(args) = find_sub(parsed, id, "ELLIPSE") {
        let axis_id = ref_at(args, 1).ok_or_else(|| perr(path, format!("ELLIPSE #{id} has no AXIS2_PLACEMENT_3D")))?;
        let semi_major = numeric_at(args, 2).ok_or_else(|| perr(path, format!("ELLIPSE #{id} has no semi-axis 1")))?;
        let semi_minor = numeric_at(args, 3).ok_or_else(|| perr(path, format!("ELLIPSE #{id} has no semi-axis 2")))?;
        if semi_major <= 0.0 || semi_minor <= 0.0 {
            return Err(perr(path, format!("ELLIPSE #{id} has invalid semi-axes")));
        }
        return Ok(CurveKind::Ellipse { axis: axis2_placement(parsed, axis_id, path)?, semi_major, semi_minor, sign });
    }
    let type_name = parsed.first_type(id).unwrap_or_else(|| "<missing>".to_string());
    Err(perr(
        path,
        format!(
            "unsupported STEP edge curve {type_name} (#{id}); supported edge curves are LINE, CIRCLE and ELLIPSE (optionally wrapped in SURFACE_CURVE, ORIENTED_CURVE or TRIMMED_CURVE)"
        ),
    ))
}

fn signed_sweep(theta_start: f64, theta_end: f64, sign: f64, closed: bool) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    let delta = if sign >= 0.0 {
        (theta_end - theta_start).rem_euclid(two_pi)
    } else {
        -(theta_start - theta_end).rem_euclid(two_pi)
    };
    if delta.abs() < 1e-12 && closed {
        sign * two_pi
    } else {
        delta
    }
}

fn expand_edge(
    parsed: &ParsedFile,
    oriented_edge_id: usize,
    path: &Path,
) -> Result<Vec<[f64; 3]>, CadError> {
    let oe_args = find_sub(parsed, oriented_edge_id, "ORIENTED_EDGE")
        .ok_or_else(|| perr(path, format!("entity #{oriented_edge_id} is not an ORIENTED_EDGE in STEP file")))?;
    let edge_id = ref_at(oe_args, 3)
        .ok_or_else(|| perr(path, format!("ORIENTED_EDGE #{oriented_edge_id} has no EDGE_CURVE reference")))?;
    let oriented_forward = bool_at(oe_args, 4, true);
    let edge_args = find_sub(parsed, edge_id, "EDGE_CURVE").ok_or_else(|| {
        perr(
            path,
            format!(
                "entity #{edge_id} referenced by ORIENTED_EDGE #{oriented_edge_id} is not an EDGE_CURVE (type: {:?})",
                parsed.first_type(edge_id)
            ),
        )
    })?;
    let start_vertex = ref_at(edge_args, 1).ok_or_else(|| perr(path, format!("EDGE_CURVE #{edge_id} has no start vertex")))?;
    let end_vertex = ref_at(edge_args, 2).ok_or_else(|| perr(path, format!("EDGE_CURVE #{edge_id} has no end vertex")))?;
    let geom_id = ref_at(edge_args, 3).ok_or_else(|| perr(path, format!("EDGE_CURVE #{edge_id} has no geometry")))?;
    let same_sense = bool_at(edge_args, 4, true);

    let start_coord = vertex_coord(parsed, start_vertex, path)?;
    let end_coord = vertex_coord(parsed, end_vertex, path)?;
    let (trav_start, trav_end) = if oriented_forward {
        (start_coord, end_coord)
    } else {
        (end_coord, start_coord)
    };

    // Direction of travel along the underlying curve: the edge's
    // sense against its curve, flipped again when this oriented
    // edge traverses the edge backwards. This matters for arcs:
    // a reversed arc must be swept the short way back along the
    // same portion of the circle, not the long way around.
    let travel_sign = (if same_sense { 1.0 } else { -1.0 })
        * (if oriented_forward { 1.0 } else { -1.0 });
    let curve = resolve_curve_inner(parsed, geom_id, travel_sign, path, 0)?;
    match curve {
        CurveKind::Line => Ok(vec![trav_start, trav_end]),
        CurveKind::Circle { axis, radius, sign } => {
            let theta_of = |p: [f64; 3]| {
                let d = vsub(p, axis.origin);
                f64::atan2(vdot(d, axis.y), vdot(d, axis.x))
            };
            let closed = vlen(vsub(trav_start, trav_end)) < 1e-9;
            let theta_start = theta_of(trav_start);
            let sweep = signed_sweep(theta_start, theta_of(trav_end), sign, closed);
            let max_step = std::f64::consts::PI / 12.0;
            let steps = ((sweep.abs() / max_step).ceil() as usize).max(1);
            let mut points = Vec::with_capacity(steps + 1);
            for k in 0..=steps {
                if k == 0 {
                    points.push(trav_start);
                } else if k == steps {
                    points.push(trav_end);
                } else {
                    let theta = theta_start + sweep * (k as f64) / (steps as f64);
                    let radial = vadd(vscale(axis.x, theta.cos()), vscale(axis.y, theta.sin()));
                    points.push(vadd(axis.origin, vscale(radial, radius)));
                }
            }
            Ok(points)
        }
        CurveKind::Ellipse { axis, semi_major, semi_minor, sign } => {
            let theta_of = |p: [f64; 3]| {
                let d = vsub(p, axis.origin);
                f64::atan2(vdot(d, axis.y) / semi_minor, vdot(d, axis.x) / semi_major)
            };
            let closed = vlen(vsub(trav_start, trav_end)) < 1e-9;
            let theta_start = theta_of(trav_start);
            let sweep = signed_sweep(theta_start, theta_of(trav_end), sign, closed);
            let max_step = std::f64::consts::PI / 12.0;
            let steps = ((sweep.abs() / max_step).ceil() as usize).max(1);
            let mut points = Vec::with_capacity(steps + 1);
            for k in 0..=steps {
                if k == 0 {
                    points.push(trav_start);
                } else if k == steps {
                    points.push(trav_end);
                } else {
                    let theta = theta_start + sweep * (k as f64) / (steps as f64);
                    let offset = vadd(
                        vscale(axis.x, semi_major * theta.cos()),
                        vscale(axis.y, semi_minor * theta.sin()),
                    );
                    points.push(vadd(axis.origin, offset));
                }
            }
            Ok(points)
        }
    }
}

fn loop_points(parsed: &ParsedFile, loop_id: usize, path: &Path) -> Result<Vec<[f64; 3]>, CadError> {
    let args = find_sub(parsed, loop_id, "EDGE_LOOP")
        .ok_or_else(|| perr(path, format!("entity #{loop_id} is not an EDGE_LOOP in STEP file")))?;
    let oriented_edges = list_refs_at(args, 1);
    if oriented_edges.is_empty() {
        return Err(perr(path, format!("EDGE_LOOP #{loop_id} has no oriented edges")));
    }
    let mut points: Vec<[f64; 3]> = Vec::new();
    for &oe_id in &oriented_edges {
        let expanded = expand_edge(parsed, oe_id, path)?;
        for &p in expanded[..expanded.len().saturating_sub(1)].iter() {
            let duplicate = points.last().is_some_and(|last: &[f64; 3]| vlen(vsub(*last, p)) < 1e-12);
            if !duplicate {
                points.push(p);
            }
        }
    }
    Ok(points)
}

// ---------------------------------------------------------------------
// Reader: faces
// ---------------------------------------------------------------------

struct BoundInfo {
    loop_id: usize,
    orientation: bool,
    is_outer: bool,
}

fn bound_info(parsed: &ParsedFile, bound_id: usize, path: &Path) -> Result<BoundInfo, CadError> {
    for (type_name, is_outer) in [("FACE_OUTER_BOUND", true), ("FACE_BOUND", false)] {
        if let Some(args) = find_sub(parsed, bound_id, type_name) {
            let loop_id = ref_at(args, 1)
                .ok_or_else(|| perr(path, format!("{type_name} #{bound_id} has no EDGE_LOOP reference")))?;
            return Ok(BoundInfo { loop_id, orientation: bool_at(args, 2, true), is_outer });
        }
    }
    Err(perr(
        path,
        format!(
            "entity #{bound_id} is not a FACE_BOUND/FACE_OUTER_BOUND in STEP file (type: {:?})",
            parsed.first_type(bound_id)
        ),
    ))
}

fn polygon_normal(coords: &[[f64; 3]]) -> [f64; 3] {
    let mut n = [0.0; 3];
    if coords.is_empty() {
        return n;
    }
    for i in 0..coords.len() {
        let a = coords[i];
        let b = coords[(i + 1) % coords.len()];
        n = vadd(n, vcross(a, b));
    }
    n
}

/// Triangulate a cylindrical face whose loop is a rectangle in
/// (angle, axial) parameter space as a quad strip between its two
/// arc chains. This is exact (up to the 15-degree arc chords) for
/// partial patches and for full tubes, where a fan would create
/// degenerate seam triangles. Returns `None` for any other loop
/// shape, leaving the caller to fall back to a fan.
fn cylindrical_strip_triangles(
    loop_file_points: &[[f64; 3]],
    pool: &mut VertexPool,
    axis: &Axis2,
    radius: f64,
) -> Option<Vec<[usize; 3]>> {
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut params: Vec<(f64, f64, usize)> = Vec::new();
    let mut prev_raw: Option<f64> = None;
    let mut theta = 0.0;
    for &p in loop_file_points {
        let rel = vsub(p, axis.origin);
        let radial_sq = vdot(rel, axis.x).powi(2) + vdot(rel, axis.y).powi(2);
        if radial_sq < 1e-24 || !radial_sq.is_finite() {
            return None;
        }
        let raw = f64::atan2(vdot(rel, axis.y), vdot(rel, axis.x));
        theta = match prev_raw {
            None => raw,
            Some(prev) => {
                let delta = (raw - prev + std::f64::consts::PI).rem_euclid(two_pi)
                    - std::f64::consts::PI;
                theta + delta
            }
        };
        prev_raw = Some(raw);
        let idx = pool.insert_file(p);
        if params.last().is_some_and(|&(_, _, last_idx)| last_idx == idx) {
            continue;
        }
        params.push((theta, vdot(rel, axis.z), idx));
    }
    if params.len() < 4 {
        return None;
    }
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for &(_, t, _) in &params {
        t_min = t_min.min(t);
        t_max = t_max.max(t);
    }
    let t_range = t_max - t_min;
    if t_range <= 0.0 || !t_range.is_finite() {
        return None;
    }
    let tol_t = 1e-6 * t_range.max(radius).max(1.0);
    let mut bottom: Vec<(f64, usize)> = Vec::new();
    let mut top: Vec<(f64, usize)> = Vec::new();
    for &(theta, t, idx) in &params {
        if (t - t_min).abs() <= tol_t {
            bottom.push((theta, idx));
        } else if (t_max - t).abs() <= tol_t {
            top.push((theta, idx));
        } else {
            return None;
        }
    }
    if bottom.len() < 2 || top.len() < 2 {
        return None;
    }
    let by_theta = |a: &(f64, usize), b: &(f64, usize)| {
        a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
    };
    bottom.sort_by(by_theta);
    top.sort_by(by_theta);
    for chain in [&bottom, &top] {
        for pair in chain.windows(2) {
            if (pair[1].0 - pair[0].0).abs() < 1e-9 {
                return None;
            }
        }
    }
    let (b_lo, b_hi) = (bottom[0].0, bottom[bottom.len() - 1].0);
    let (t_lo, t_hi) = (top[0].0, top[top.len() - 1].0);
    let width_b = b_hi - b_lo;
    let width_t = t_hi - t_lo;
    if width_b < 1e-9 || width_t < 1e-9 || width_b > two_pi + 1e-6 || width_t > two_pi + 1e-6 {
        return None;
    }
    let overlap = t_hi.min(b_hi) - t_lo.max(b_lo);
    if overlap < 0.5 * width_b.min(width_t) {
        return None;
    }
    // Orientation from the signed area in (theta, t) parameter space.
    let mut area2 = 0.0;
    for i in 0..params.len() {
        let (x1, y1, _) = params[i];
        let (x2, y2, _) = params[(i + 1) % params.len()];
        area2 += x1 * y2 - x2 * y1;
    }
    if area2.abs() < 1e-12 * width_b * t_range {
        return None;
    }
    let ccw = area2 > 0.0;
    let mut triangles = Vec::with_capacity(bottom.len() + top.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i + 1 < bottom.len() || j + 1 < top.len() {
        let advance_bottom = if j + 1 >= top.len() {
            true
        } else if i + 1 >= bottom.len() {
            false
        } else {
            bottom[i + 1].0 <= top[j + 1].0
        };
        let tri = if advance_bottom {
            i += 1;
            if ccw {
                [bottom[i - 1].1, bottom[i].1, top[j].1]
            } else {
                [bottom[i - 1].1, top[j].1, bottom[i].1]
            }
        } else {
            j += 1;
            if ccw {
                [bottom[i].1, top[j].1, top[j - 1].1]
            } else {
                [bottom[i].1, top[j - 1].1, top[j].1]
            }
        };
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
            return None;
        }
        triangles.push(tri);
    }
    if triangles.is_empty() {
        None
    } else {
        Some(triangles)
    }
}

fn process_face(
    parsed: &ParsedFile,
    face_id: usize,
    path: &Path,
    pool: &mut VertexPool,
    triangles: &mut Vec<[usize; 3]>,
) -> Result<(), CadError> {
    let face_args = find_sub(parsed, face_id, "ADVANCED_FACE")
        .or_else(|| find_sub(parsed, face_id, "FACE_SURFACE"))
        .or_else(|| find_sub(parsed, face_id, "FACE"))
        .ok_or_else(|| {
            perr(
                path,
                format!(
                    "unsupported STEP face entity #{face_id} (type: {:?}); only ADVANCED_FACE is supported",
                    parsed.first_type(face_id)
                ),
            )
        })?;
    let bound_ids = list_refs_at(face_args, 1);
    if bound_ids.is_empty() {
        return Err(perr(path, format!("ADVANCED_FACE #{face_id} has no bounds")));
    }
    let surface_id = ref_at(face_args, 2)
        .ok_or_else(|| perr(path, format!("ADVANCED_FACE #{face_id} has no surface reference")))?;
    let face_same_sense = bool_at(face_args, 3, true);
    let surface_type = parsed.first_type(surface_id).unwrap_or_else(|| "<missing>".to_string());

    if surface_type != "PLANE" && surface_type != "CYLINDRICAL_SURFACE" {
        return Err(perr(
            path,
            format!(
                "unsupported STEP surface {surface_type} on ADVANCED_FACE #{face_id}; only PLANE and CYLINDRICAL_SURFACE faces are supported"
            ),
        ));
    }

    let mut bound_infos: Vec<BoundInfo> = Vec::new();
    for &bound_id in &bound_ids {
        bound_infos.push(bound_info(parsed, bound_id, path)?);
    }
    if bound_infos.len() > 1 {
        return Err(perr(
            path,
            format!(
                "unsupported STEP ADVANCED_FACE #{face_id} with {} bounds (inner/hole bounds are not supported; only a single outer loop is supported)",
                bound_infos.len()
            ),
        ));
    }
    let bound = bound_infos.iter().find(|b| b.is_outer).unwrap_or(&bound_infos[0]);

    let mut loop_file_points = loop_points(parsed, bound.loop_id, path)?;
    if !bound.orientation {
        loop_file_points.reverse();
    }

    let mut loop_indices: Vec<usize> = Vec::new();
    for &p in &loop_file_points {
        let idx = pool.insert_file(p);
        if loop_indices.last() != Some(&idx) {
            loop_indices.push(idx);
        }
    }
    if loop_indices.len() > 1 && loop_indices.first() == loop_indices.last() {
        loop_indices.pop();
    }
    if loop_indices.len() < 3 {
        return Err(perr(
            path,
            format!("ADVANCED_FACE #{face_id} loop has fewer than 3 distinct vertices after STEP tessellation"),
        ));
    }

    let surface_args = parsed
        .subs(surface_id)
        .and_then(|subs| subs.iter().find(|(name, _)| name == &surface_type))
        .map(|(_, args)| args.clone())
        .ok_or_else(|| perr(path, format!("surface #{surface_id} ({surface_type}) has no arguments")))?;
    let axis_id = ref_at(&surface_args, 1)
        .ok_or_else(|| perr(path, format!("{surface_type} #{surface_id} has no AXIS2_PLACEMENT_3D")))?;
    let axis = axis2_placement(parsed, axis_id, path)?;

    if surface_type == "PLANE" {
        let coords: Vec<[f64; 3]> = loop_indices.iter().map(|&i| pool.vertices[i]).collect();
        let face_normal = vscale(axis.z, if face_same_sense { 1.0 } else { -1.0 });
        if vdot(polygon_normal(&coords), face_normal) < 0.0 {
            loop_indices.reverse();
        }
        for i in 1..loop_indices.len() - 1 {
            triangles.push([loop_indices[0], loop_indices[i], loop_indices[i + 1]]);
        }
        return Ok(());
    }

    // CYLINDRICAL_SURFACE: arc edges have already been subdivided
    // to <= 15 degrees by expand_edge. Rectangle-like patches
    // (including full tubes) are triangulated as a quad strip
    // between their arc chains; anything else falls back to a fan
    // from a point on the surface at the loop's mean angle.
    let radius = numeric_at(&surface_args, 2)
        .ok_or_else(|| perr(path, format!("CYLINDRICAL_SURFACE #{surface_id} has no radius")))?;
    if radius <= 0.0 || !radius.is_finite() {
        return Err(perr(path, format!("CYLINDRICAL_SURFACE #{surface_id} has invalid radius {radius}")));
    }
    if let Some(strip) = cylindrical_strip_triangles(&loop_file_points, pool, &axis, radius) {
        triangles.extend(strip);
        return Ok(());
    }
    let n = loop_file_points.len() as f64;
    let mut axial_sum = 0.0;
    let mut radial_sum = [0.0; 3];
    for &p in &loop_file_points {
        let rel = vsub(p, axis.origin);
        let t = vdot(rel, axis.z);
        axial_sum += t;
        radial_sum = vadd(radial_sum, vsub(rel, vscale(axis.z, t)));
    }
    let radial_mean = vscale(radial_sum, 1.0 / n);
    let centre_file = vnormalize(radial_mean).map(|radial_dir| {
        vadd(
            vadd(axis.origin, vscale(axis.z, axial_sum / n)),
            vscale(radial_dir, radius),
        )
    });
    let fan_centre = centre_file.map(|c| pool.insert_file(c));
    match fan_centre {
        Some(centre_idx) if !loop_indices.contains(&centre_idx) => {
            for i in 0..loop_indices.len() {
                let a = loop_indices[i];
                let b = loop_indices[(i + 1) % loop_indices.len()];
                triangles.push([centre_idx, a, b]);
            }
        }
        _ => {
            for i in 1..loop_indices.len() - 1 {
                triangles.push([loop_indices[0], loop_indices[i], loop_indices[i + 1]]);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Reader: entry point
// ---------------------------------------------------------------------

/// Parses a STEP file into a `RawMesh` already converted to
/// metres using the file's declared `LENGTH_UNIT`.
///
/// Dispatched by `load_and_repair_mesh` for `.step` / `.stp`.
/// The returned coordinates are in metres, and
/// `load_and_repair_mesh` special-cases STEP files to validate
/// them as `CadUnits::Meters` so the caller's units are not
/// re-applied (no double-scaling); callers should pass
/// `CadUnits::Meters` for STEP files (the declared file units
/// are authoritative and are never guessed).
pub(crate) fn parse_step(path: &Path, raw_bytes: &[u8]) -> Result<RawMesh, CadError> {
    let text_owned = String::from_utf8_lossy(raw_bytes).into_owned();
    let text = text_owned.strip_prefix('\u{feff}').unwrap_or(&text_owned);
    if text.trim().is_empty() {
        return Err(perr(path, "STEP file is empty"));
    }
    let tokens = tokenize_step(text, path)?;
    let mut token_parser = TokenParser { tokens, pos: 0 };
    let parsed = token_parser.parse_instances(path)?;

    let scale = resolve_length_scale(&parsed, path)?;

    let manifold_ids: Vec<usize> = parsed
        .order
        .iter()
        .copied()
        .filter(|&id| parsed.has(id, "MANIFOLD_SOLID_BREP"))
        .collect();
    if manifold_ids.is_empty() {
        return Err(perr(
            path,
            "unsupported STEP file: no MANIFOLD_SOLID_BREP found (only solid BREP models are supported)",
        ));
    }

    let mut pool = VertexPool::new(scale);
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    let mut face_count = 0usize;
    for &manifold_id in &manifold_ids {
        let shell_id = find_sub(&parsed, manifold_id, "MANIFOLD_SOLID_BREP")
            .and_then(|args| ref_at(args, 1))
            .ok_or_else(|| perr(path, format!("MANIFOLD_SOLID_BREP #{manifold_id} has no CLOSED_SHELL reference")))?;
        let face_ids = find_sub(&parsed, shell_id, "CLOSED_SHELL")
            .map(|args| list_refs_at(args, 1))
            .ok_or_else(|| perr(path, format!("entity #{shell_id} is not a CLOSED_SHELL in STEP file")))?;
        if face_ids.is_empty() {
            return Err(perr(path, format!("CLOSED_SHELL #{shell_id} has no faces")));
        }
        for &face_id in &face_ids {
            process_face(&parsed, face_id, path, &mut pool, &mut triangles)?;
            face_count += 1;
        }
    }

    if triangles.is_empty() {
        return Err(perr(path, "STEP file produced no triangles (no tessellatable ADVANCED_FACE found)"));
    }

    Ok(RawMesh {
        vertices: pool.vertices,
        triangles,
        notes: vec![
            format!(
                "STEP: declared LENGTH_UNIT scale {scale} m per file unit applied by the reader (declared units are authoritative; caller CadUnits is not re-applied)"
            ),
            format!(
                "STEP: tessellated {face_count} ADVANCED_FACE(s) from {} MANIFOLD_SOLID_BREP(s)",
                manifold_ids.len()
            ),
        ],
    })
}
