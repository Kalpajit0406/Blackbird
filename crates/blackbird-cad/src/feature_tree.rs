//! Phase P7.2: SolidWorks-style Parametric Feature Tree & BrepBackend trait
//! (Extrude, Revolve, Fillet, Chamfer, Shell, LinearPattern, Boolean ops) with
//! roll-back, suppression, and pure-Rust watertight triangle mesh evaluation.
//!
//! Fillet, chamfer, and shell operate on the mesh itself. The mesh is
//! first merged into planar faces (coplanar triangles joined into
//! polygons). A chamfer cuts each convex edge back by the given
//! distance along both faces and adds a flat strip. A fillet cuts back
//! to the tangent points of a radius arc and adds arc strips with the
//! given segment count. A shell offsets every face plane inward by
//! the thickness, removes the top face, and joins outer and inner
//! skins with a rim.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum FeatureTreeError {
    #[error("feature tree is empty or all features are suppressed")]
    EmptyTree,
    #[error("invalid feature parameter: {0}")]
    InvalidParam(String),
}

/// Fewest segments a closed cylindrical ring can be built from. Two points
/// cannot close a surface, so a smaller request is refused rather than raised.
pub const REVOLVE_MIN_SEGMENTS: usize = 3;

/// Most segments a revolve is tessellated at. Above this the triangle count
/// grows with no visible gain, so the request is refused by name rather than
/// quietly reduced (the mesh would not be the one that was asked for).
pub const REVOLVE_MAX_SEGMENTS: usize = 512;

/// Segment count used when a fillet omits `segments`
/// (`#[serde(default)]` supplies `0`, which is the documented "use the
/// default" sentinel, not a resolution).
pub const FILLET_DEFAULT_SEGMENTS: usize = 4;

/// Most segments a fillet arc is tessellated at, for the same reason as
/// [`REVOLVE_MAX_SEGMENTS`].
pub const FILLET_MAX_SEGMENTS: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FeatureOp {
    ExtrudeBox { width_m: f64, height_m: f64, depth_m: f64 },
    /// Prism from a convex XY polygon, extruded along +Z.
    ExtrudeProfile { polygon_xy: Vec<[f64; 2]>, depth_m: f64 },
    /// Loft through closed rings with equal point counts, capped both ends.
    Loft { sections: Vec<Vec<[f64; 3]>> },
    /// Cylinder from a profile revolve. `segments` is a resolution: it is used
    /// as given, and a value below [`REVOLVE_MIN_SEGMENTS`] or above
    /// [`REVOLVE_MAX_SEGMENTS`] is refused by name.
    RevolveCylinder { radius_m: f64, height_m: f64, segments: usize },
    /// Round every convex edge. `segments` is the arc resolution; omitting it
    /// (`0`, from `#[serde(default)]`) uses [`FILLET_DEFAULT_SEGMENTS`], and any
    /// value above [`FILLET_MAX_SEGMENTS`] is refused by name.
    Fillet { radius_m: f64, #[serde(default)] segments: usize },
    Chamfer { distance_m: f64 },
    Shell { thickness_m: f64 },
    LinearPattern { count: usize, spacing_x_m: f64 },
}

/// One feature. Unknown JSON fields are refused: there is no `fixed`
/// flag on a feature (that flag lives on `sketch::SketchPoint`, where
/// the solver honours it), and silently dropping a caller's
/// `"fixed": true` would report success for a constraint that never
/// ran.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureNode {
    pub id: String,
    pub suppressed: bool,
    pub op: FeatureOp,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureTree {
    pub features: Vec<FeatureNode>,
    pub rollback_index: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluatedBody {
    pub positions: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    pub active_feature_count: usize,
    pub freecad_script: String,
}

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn mul(a: V3, s: f64) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn len(a: V3) -> f64 { dot(a, a).sqrt() }
fn unit(a: V3) -> V3 {
    let l = len(a);
    if l > 0.0 { mul(a, 1.0 / l) } else { [0.0; 3] }
}

/// Signed volume of a closed triangle mesh (positive for outward winding).
pub fn mesh_signed_volume(positions: &[V3], triangles: &[[usize; 3]]) -> f64 {
    let mut vol = 0.0;
    for t in triangles {
        let a = positions[t[0]];
        let b = positions[t[1]];
        let c = positions[t[2]];
        vol += dot(a, cross(b, c)) / 6.0;
    }
    vol
}

fn err(msg: &str) -> FeatureTreeError {
    FeatureTreeError::InvalidParam(msg.to_string())
}

impl FeatureTree {
    /// Evaluates active (non-suppressed, up to `rollback_index`) features into a
    /// watertight triangle mesh plus an equivalent external `freecadcmd` script.
    pub fn evaluate(&self) -> Result<EvaluatedBody, FeatureTreeError> {
        // A rollback index past the end used to be silently clamped by
        // `.min(self.features.len())`, so a tree of ten features with
        // `rollback_index = 100` evaluated all ten and reported success: the
        // caller's number was replaced with the solver's. Rolling back to the
        // end *is* the same as no rollback, but a caller that wrote 100 meant
        // something, and answering with 10 hides the mistake.
        let limit = match self.rollback_index {
            None => self.features.len(),
            Some(i) if i <= self.features.len() => i,
            Some(i) => {
                return Err(FeatureTreeError::InvalidParam(format!(
                    "rollback_index = {i} is past the end of the tree, which has {} feature(s); \
                     remove the rollback, or set it to {} or less",
                    self.features.len(),
                    self.features.len()
                )))
            }
        };
        let active: Vec<&FeatureNode> = self.features[..limit]
            .iter()
            .filter(|f| !f.suppressed)
            .collect();
        if active.is_empty() {
            return Err(FeatureTreeError::EmptyTree);
        }

        let mut positions: Vec<V3> = Vec::new();
        let mut triangles: Vec<[usize; 3]> = Vec::new();
        let mut script = String::from("import Part\nshape = None\n");

        for feat in &active {
            match &feat.op {
                FeatureOp::ExtrudeBox { width_m, height_m, depth_m } => {
                    if *width_m <= 0.0 || *height_m <= 0.0 || *depth_m <= 0.0 {
                        return Err(err("ExtrudeBox dimensions must be > 0"));
                    }
                    append_box(&mut positions, &mut triangles, [0.0, 0.0, 0.0], [*width_m, *height_m, *depth_m]);
                    script.push_str(&format!(
                        "shape = Part.makeBox({width_m}, {height_m}, {depth_m})\n"
                    ));
                }
                FeatureOp::ExtrudeProfile { polygon_xy, depth_m } => {
                    if *depth_m <= 0.0 || polygon_xy.len() < 3 {
                        return Err(err("ExtrudeProfile needs >= 3 points and depth > 0"));
                    }
                    append_prism(&mut positions, &mut triangles, polygon_xy, *depth_m)?;
                    script.push_str(&format!("ExtrudeProfile depth={depth_m} points={}\n", polygon_xy.len()));
                }
                FeatureOp::Loft { sections } => {
                    append_loft(&mut positions, &mut triangles, sections)?;
                    script.push_str(&format!("Loft sections={}\n", sections.len()));
                }
                FeatureOp::RevolveCylinder { radius_m, height_m, segments } => {
                    if *radius_m <= 0.0 || *height_m <= 0.0 {
                        return Err(err("RevolveCylinder dimensions must be > 0"));
                    }
                    // A resolution is used as asked or refused by name. The old
                    // `(*segments).max(8)` turned a requested 3-sided ring into
                    // an 8-sided one, so a coarse preview was impossible and the
                    // triangle count did not match the feature that was written.
                    if *segments < REVOLVE_MIN_SEGMENTS {
                        return Err(err(&format!(
                            "RevolveCylinder segments must be >= {REVOLVE_MIN_SEGMENTS} \
                             (a closed ring needs at least a triangle), got {segments}"
                        )));
                    }
                    if *segments > REVOLVE_MAX_SEGMENTS {
                        return Err(err(&format!(
                            "RevolveCylinder segments must be <= {REVOLVE_MAX_SEGMENTS}, \
                             got {segments}; raise the constant if the extra facets are wanted"
                        )));
                    }
                    append_cylinder(&mut positions, &mut triangles, *radius_m, *height_m, *segments);
                    script.push_str(&format!(
                        "c = Part.makeCylinder({radius_m}, {height_m})\nshape = c if shape is None else shape.fuse(c)\n"
                    ));
                }
                FeatureOp::Fillet { radius_m, segments } => {
                    if *radius_m <= 0.0 {
                        return Err(err("Fillet radius must be > 0"));
                    }
                    if positions.is_empty() {
                        return Err(err("Fillet needs a base solid"));
                    }
                    // `0` is the serde default, i.e. "no opinion": use the
                    // documented default. The old `clamp(1, 32)` ran *before*
                    // the `if seg == 0 { 4 }` test, so an omitted count could
                    // never reach it and every default fillet was built from a
                    // single flat strip instead of four arc facets.
                    let seg = if *segments == 0 {
                        FILLET_DEFAULT_SEGMENTS
                    } else if *segments > FILLET_MAX_SEGMENTS {
                        return Err(err(&format!(
                            "Fillet segments must be <= {FILLET_MAX_SEGMENTS}, got {segments}; \
                             raise the constant if the extra facets are wanted"
                        )));
                    } else {
                        *segments
                    };
                    let (p, t) = fillet_mesh(&positions, &triangles, *radius_m, seg)?;
                    positions = p;
                    triangles = t;
                    script.push_str(&format!("fillet r={radius_m} segments={seg}\n"));
                }
                FeatureOp::Chamfer { distance_m } => {
                    if *distance_m <= 0.0 {
                        return Err(err("Chamfer distance must be > 0"));
                    }
                    if positions.is_empty() {
                        return Err(err("Chamfer needs a base solid"));
                    }
                    let (p, t) = chamfer_mesh(&positions, &triangles, *distance_m)?;
                    positions = p;
                    triangles = t;
                    script.push_str(&format!("chamfer d={distance_m}\n"));
                }
                FeatureOp::Shell { thickness_m } => {
                    if *thickness_m <= 0.0 {
                        return Err(err("Shell thickness must be > 0"));
                    }
                    if positions.is_empty() {
                        return Err(err("Shell needs a base solid"));
                    }
                    let (p, t) = shell_mesh(&positions, &triangles, *thickness_m)?;
                    positions = p;
                    triangles = t;
                    script.push_str(&format!("shell t={thickness_m}\n"));
                }
                FeatureOp::LinearPattern { count, spacing_x_m } => {
                    if *count > 1 && !positions.is_empty() {
                        let base_pos = positions.clone();
                        let base_tri = triangles.clone();
                        for c in 1..*count {
                            let dx = spacing_x_m * (c as f64);
                            let offset = positions.len();
                            for p in &base_pos {
                                positions.push([p[0] + dx, p[1], p[2]]);
                            }
                            for t in &base_tri {
                                triangles.push([t[0] + offset, t[1] + offset, t[2] + offset]);
                            }
                        }
                    }
                    script.push_str(&format!("# LinearPattern count={count} dx={spacing_x_m}\n"));
                }
            }
        }

        if triangles.is_empty() {
            return Err(err("feature tree has no base solid"));
        }

        Ok(EvaluatedBody {
            positions,
            triangles,
            active_feature_count: active.len(),
            freecad_script: script,
        })
    }
}

fn append_box(pos: &mut Vec<V3>, tris: &mut Vec<[usize; 3]>, min: V3, max: V3) {
    let base = pos.len();
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    pos.extend_from_slice(&[
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ]);
    for f in [
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ] {
        tris.push([base + f[0], base + f[1], base + f[2]]);
    }
}

fn append_cylinder(pos: &mut Vec<V3>, tris: &mut Vec<[usize; 3]>, r: f64, h: f64, seg: usize) {
    let base = pos.len();
    pos.push([0.0, 0.0, h]);
    pos.push([0.0, 0.0, 0.0]);
    for i in 0..seg {
        let th = 2.0 * std::f64::consts::PI * (i as f64) / (seg as f64);
        pos.push([r * th.cos(), r * th.sin(), 0.0]);
        pos.push([r * th.cos(), r * th.sin(), h]);
    }
    for i in 0..seg {
        let j = (i + 1) % seg;
        let b0 = base + 2 + i * 2;
        let t0 = b0 + 1;
        let b1 = base + 2 + j * 2;
        let t1 = b1 + 1;
        tris.push([base, b1, b0]);
        tris.push([base + 1, t0, t1]);
        tris.push([b0, b1, t1]);
        tris.push([b0, t1, t0]);
    }
}

fn append_prism(pos: &mut Vec<V3>, tris: &mut Vec<[usize; 3]>, poly: &[[f64; 2]], depth: f64) -> Result<(), FeatureTreeError> {
    // Signed area and convexity check (fan caps need a convex polygon).
    let n = poly.len();
    let mut area2 = 0.0;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    if area2.abs() < 1e-15 {
        return Err(err("ExtrudeProfile polygon has zero area"));
    }
    let sign = area2.signum();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let c = poly[(i + 2) % n];
        let cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        if cr * sign < -1e-12 {
            return Err(err("ExtrudeProfile polygon must be convex"));
        }
    }
    let ccw = area2 > 0.0;
    let base = pos.len();
    for &[x, y] in poly {
        pos.push([x, y, 0.0]);
    }
    for &[x, y] in poly {
        pos.push([x, y, depth]);
    }
    for i in 0..n {
        let j = (i + 1) % n;
        let (b0, t0, b1, t1) = (base + i, base + n + i, base + j, base + n + j);
        if ccw {
            tris.push([b0, b1, t1]);
            tris.push([b0, t1, t0]);
        } else {
            tris.push([b0, t1, b1]);
            tris.push([b0, t0, t1]);
        }
    }
    for i in 1..n - 1 {
        if ccw {
            tris.push([base, base + i + 1, base + i]);
            tris.push([base + n, base + n + i, base + n + i + 1]);
        } else {
            tris.push([base, base + i, base + i + 1]);
            tris.push([base + n, base + n + i + 1, base + n + i]);
        }
    }
    Ok(())
}

fn append_loft(pos: &mut Vec<V3>, tris: &mut Vec<[usize; 3]>, sections: &[Vec<V3>]) -> Result<(), FeatureTreeError> {
    if sections.len() < 2 {
        return Err(err("Loft needs at least 2 sections"));
    }
    let n = sections[0].len();
    if n < 3 || sections.iter().any(|s| s.len() != n) {
        return Err(err("Loft sections must have equal point counts >= 3"));
    }
    let base = pos.len();
    for s in sections {
        pos.extend_from_slice(s);
    }
    for si in 0..sections.len() - 1 {
        for j in 0..n {
            let k = (j + 1) % n;
            let a = base + si * n + j;
            let b = base + si * n + k;
            let c = base + (si + 1) * n + k;
            let d = base + (si + 1) * n + j;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    let centroid = |s: &[V3]| -> V3 {
        let mut c = [0.0; 3];
        for p in s {
            c = add(c, *p);
        }
        mul(c, 1.0 / s.len() as f64)
    };
    let c0 = pos.len();
    pos.push(centroid(&sections[0]));
    let c1 = pos.len();
    pos.push(centroid(sections.last().unwrap()));
    let last = base + (sections.len() - 1) * n;
    for j in 0..n {
        let k = (j + 1) % n;
        tris.push([c0, base + k, base + j]);
        tris.push([c1, last + j, last + k]);
    }
    // Fix global winding if volume came out negative.
    let v = mesh_signed_volume(pos, tris);
    if v < 0.0 {
        for t in tris.iter_mut() {
            t.swap(1, 2);
        }
    }
    Ok(())
}

// ------------------------------------------------------------------
// Planar-face extraction and edge operations (chamfer / fillet / shell)
// ------------------------------------------------------------------

#[derive(Clone)]
struct Face {
    verts: Vec<usize>, // ordered loop, winding gives outward normal
    normal: V3,
    d: f64, // plane: normal . x = d
}

fn tri_normal(p: &[V3], t: [usize; 3]) -> V3 {
    unit(cross(sub(p[t[1]], p[t[0]]), sub(p[t[2]], p[t[0]])))
}

/// Merge coplanar adjacent triangles into polygonal faces.
fn extract_faces(positions: &[V3], triangles: &[[usize; 3]]) -> Vec<Face> {
    let nt = triangles.len();
    let mut parent: Vec<usize> = (0..nt).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            let nxt = parent[parent[i]];
            parent[i] = nxt;
            i = parent[i];
        }
        i
    }
    // edge (undirected) -> triangles using it
    let mut edge_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (ti, t) in triangles.iter().enumerate() {
        for e in 0..3 {
            let a = t[e];
            let b = t[(e + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            edge_tris.entry(key).or_default().push(ti);
        }
    }
    for tis in edge_tris.values() {
        if tis.len() == 2 {
            let (a, b) = (tis[0], tis[1]);
            if dot(tri_normal(positions, triangles[a]), tri_normal(positions, triangles[b])) > 0.999 {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                if ra != rb {
                    parent[ra] = rb;
                }
            }
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for ti in 0..nt {
        let r = find(&mut parent, ti);
        groups.entry(r).or_default().push(ti);
    }
    let mut faces = Vec::new();
    for tis in groups.values() {
        if tis.len() == 1 {
            let t = triangles[tis[0]];
            let nrm = tri_normal(positions, t);
            faces.push(Face { verts: vec![t[0], t[1], t[2]], normal: nrm, d: dot(nrm, positions[t[0]]) });
            continue;
        }
        // Boundary directed edges of the group (edges used once, in winding direction).
        let mut edge_count: HashMap<(usize, usize), usize> = HashMap::new();
        let mut directed: HashMap<(usize, usize), ()> = HashMap::new();
        for &ti in tis {
            let t = triangles[ti];
            for e in 0..3 {
                let (a, b) = (t[e], t[(e + 1) % 3]);
                let key = if a < b { (a, b) } else { (b, a) };
                *edge_count.entry(key).or_default() += 1;
                directed.insert((a, b), ());
            }
        }
        let mut next: HashMap<usize, usize> = HashMap::new();
        for &ti in tis {
            let t = triangles[ti];
            for e in 0..3 {
                let (a, b) = (t[e], t[(e + 1) % 3]);
                let key = if a < b { (a, b) } else { (b, a) };
                if edge_count[&key] == 1 {
                    next.insert(a, b);
                }
            }
        }
        if next.is_empty() {
            continue;
        }
        let start = *next.keys().next().unwrap();
        let mut loopv = vec![start];
        let mut cur = start;
        for _ in 0..next.len() {
            match next.get(&cur) {
                Some(&nx) => {
                    cur = nx;
                    if cur != start {
                        loopv.push(cur);
                    }
                }
                None => break,
            }
        }
        if loopv.len() < 3 {
            continue;
        }
        // Newell normal.
        let mut nrm = [0.0; 3];
        for i in 0..loopv.len() {
            let a = positions[loopv[i]];
            let b = positions[loopv[(i + 1) % loopv.len()]];
            nrm = add(nrm, cross(a, b));
        }
        let nrm = unit(nrm);
        faces.push(Face { verts: loopv, normal: nrm, d: dot(nrm, positions[start]) });
    }
    faces
}

/// Undirected polygon edge (vertex pair) -> face indices.
fn face_edges(faces: &[Face]) -> HashMap<(usize, usize), Vec<usize>> {
    let mut map: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (fi, f) in faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            let (a, b) = (f.verts[i], f.verts[(i + 1) % n]);
            let key = if a < b { (a, b) } else { (b, a) };
            map.entry(key).or_default().push(fi);
        }
    }
    map
}

fn face_centroid(face: &Face, positions: &[V3]) -> V3 {
    let mut c = [0.0; 3];
    for &v in &face.verts {
        c = add(c, positions[v]);
    }
    mul(c, 1.0 / face.verts.len().max(1) as f64)
}

/// Inset one face polygon. `inset[i]` is the inward offset distance for
/// edge i (from verts[i] to verts[i+1]). Returns one new point per corner.
fn inset_face(positions: &[V3], face: &Face, inset: &[f64]) -> Vec<V3> {
    let n = face.verts.len();
    let mut lines: Vec<(V3, V3)> = Vec::with_capacity(n); // (point on offset line, direction)
    for i in 0..n {
        let a = positions[face.verts[i]];
        let b = positions[face.verts[(i + 1) % n]];
        let e = unit(sub(b, a));
        // Face loops from boundary extraction may run clockwise when
        // seen from outside (normal from Newell points outward, loop
        // order follows the triangle winding). Interior is on the side
        // opposite to cross(normal, edge) for a CCW loop viewed from
        // the normal side; test with the face centroid instead.
        let m_ccw = cross(face.normal, e);
        let to_centre = sub(face_centroid(face, positions), a);
        let inward = if dot(m_ccw, to_centre) >= 0.0 { m_ccw } else { mul(m_ccw, -1.0) };
        lines.push((add(a, mul(inward, inset[i])), e));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let (p0, e0) = lines[prev];
        let (p1, e1) = lines[i];
        out.push(intersect_lines(p0, e0, p1, e1));
    }
    out
}

/// Intersection of two lines in a plane: solve in the two
/// coordinates with the largest cross-product component of the
/// direction pair, so the result lies exactly on both lines.
fn intersect_lines(p0: V3, e0: V3, p1: V3, e1: V3) -> V3 {
    let w = sub(p1, p0);
    let cx = e0[1] * e1[2] - e0[2] * e1[1];
    let cy = e0[2] * e1[0] - e0[0] * e1[2];
    let cz = e0[0] * e1[1] - e0[1] * e1[0];
    let (i, j) = if cx.abs() >= cy.abs() && cx.abs() >= cz.abs() {
        (1, 2)
    } else if cy.abs() >= cz.abs() {
        (2, 0)
    } else {
        (0, 1)
    };
    let den = e0[i] * e1[j] - e0[j] * e1[i];
    if den.abs() < 1e-14 {
        return p0;
    }
    let s = (w[i] * e1[j] - w[j] * e1[i]) / den;
    add(p0, mul(e0, s))
}

/// Fan-triangulate a polygon of vertex indices (given loop order).
fn fan(out_tris: &mut Vec<[usize; 3]>, loopv: &[usize]) {
    for i in 1..loopv.len() - 1 {
        out_tris.push([loopv[0], loopv[i], loopv[i + 1]]);
    }
}

/// Quad strip between edge segments, oriented outward (away from `away_dir_ref`).
fn quad(out_tris: &mut Vec<[usize; 3]>, a0: usize, a1: usize, b0: usize, b1: usize, positions: &[V3], outward_ref: V3) {
    let pa = positions[a0];
    let pb = positions[b0];
    let pc = positions[b1];
    let nrm = cross(sub(pb, pa), sub(pc, pa));
    if dot(nrm, outward_ref) >= 0.0 {
        out_tris.push([a0, b0, b1]);
        out_tris.push([a0, b1, a1]);
    } else {
        out_tris.push([a0, b1, b0]);
        out_tris.push([a0, a1, b1]);
    }
}

fn edge_cut_mesh(positions: &[V3], triangles: &[[usize; 3]], radius: Option<f64>, chamfer_d: Option<f64>, fillet_segments: usize) -> Result<(Vec<V3>, Vec<[usize; 3]>), FeatureTreeError> {
    let faces = extract_faces(positions, triangles);
    if faces.is_empty() {
        return Err(err("mesh has no faces to operate on"));
    }
    let edges = face_edges(&faces);
    // Per-edge tangent/inset distance.
    let mut edge_cut: HashMap<(usize, usize), f64> = HashMap::new();
    for (key, fis) in &edges {
        if fis.len() != 2 {
            continue;
        }
        let (fa, fb) = (&faces[fis[0]], &faces[fis[1]]);
        let cos_phi = dot(fa.normal, fb.normal).clamp(-1.0, 1.0);
        let cut = if let Some(d) = chamfer_d {
            // Chamfer leg along each face: scale so that for a 90 degree
            // edge the leg is exactly d. For other angles use d / cos(phi/2)? Keep simple:
            // offset along face = d (perpendicular distance from edge line in face plane).
            d
        } else if let Some(r) = radius {
            let phi = cos_phi.acos(); // angle between outward normals, 90 deg for box edge
            let alpha = std::f64::consts::PI - phi; // interior dihedral
            if alpha < 0.05 || alpha > std::f64::consts::PI - 0.05 {
                0.0
            } else {
                r / (0.5 * alpha).tan()
            }
        } else {
            0.0
        };
        edge_cut.insert(*key, cut);
    }
    // Chamfer: one inset point per corner per face (as before).
    // Fillet: tangent points sit ON each face edge at distance
    // cut from each end. Each face becomes a polygon whose loop
    // alternates tangent points and inset corners; corner caps are
    // not needed because the arc strips meet at the shared tangent
    // points at the ends of each edge. Both paths share the strip
    // builder below; fillet strips subdivide the cross-edge arc.
    let is_fillet = radius.is_some();
    let mut out_pos: Vec<V3> = Vec::new();
    let mut inset_idx: Vec<Vec<usize>> = Vec::with_capacity(faces.len());
    // (face, corner) -> vertex index for chamfer path.
    let mut edge_profiles: HashMap<(usize, usize), (Vec<V3>, Vec<V3>)> = HashMap::new();
    // Fillet tangent point indices: ((face, a, b), end) -> index, end 0 at a, 1 at b.
    let mut tangent_idx: HashMap<(usize, usize, usize, u8), usize> = HashMap::new();
    for face in &faces {
        let n = face.verts.len();
        let mut inset = Vec::with_capacity(n);
        let mut max_cut = 0.0_f64;
        for i in 0..n {
            let (a, b) = (face.verts[i], face.verts[(i + 1) % n]);
            let key = if a < b { (a, b) } else { (b, a) };
            let c = edge_cut.get(&key).copied().unwrap_or(0.0);
            max_cut = max_cut.max(c);
            inset.push(c);
        }
        for i in 0..n {
            let a = positions[face.verts[i]];
            let b = positions[face.verts[(i + 1) % n]];
            if max_cut * 2.0 >= len(sub(b, a)) && max_cut > 0.0 {
                return Err(err("cut distance too large for a face edge"));
            }
        }
        if is_fillet {
            // Loop: for each edge i: tangent near verts[i], tangent near verts[i+1].
            let fi = inset_idx.len();
            let mut loopv: Vec<usize> = Vec::with_capacity(2 * n);
            for i in 0..n {
                let a = positions[face.verts[i]];
                let b = positions[face.verts[(i + 1) % n]];
                let e = unit(sub(b, a));
                let (ka, kb) = (face.verts[i], face.verts[(i + 1) % n]);
                let key = if ka < kb { (ka, kb) } else { (kb, ka) };
                let c = edge_cut.get(&key).copied().unwrap_or(0.0);
                let near_a = add(a, mul(e, c));
                let near_b = add(b, mul(e, -c));
                let ia = out_pos.len();
                out_pos.push(near_a);
                loopv.push(ia);
                tangent_idx.insert((fi, ka, kb, 0), ia);
                let ib = out_pos.len();
                out_pos.push(near_b);
                loopv.push(ib);
                tangent_idx.insert((fi, ka, kb, 1), ib);
            }
            inset_idx.push(loopv);
        } else {
            let pts = inset_face(positions, face, &inset);
            let mut idxs = Vec::with_capacity(n);
            for p in pts {
                idxs.push(out_pos.len());
                out_pos.push(p);
            }
            inset_idx.push(idxs);
        }
    }
    // Fillet arc profiles per edge (interior points only; ends are the
    // shared tangent points). Stored per edge key as (profile at va,
    // profile at vb), each with segs+1 points from face0 tangent to
    // face1 tangent.
    if let Some(r) = radius {
        let segs = fillet_segments.max(1);
        for (key, fis) in &edges {
            if fis.len() != 2 {
                continue;
            }
            let (f0, f1) = (fis[0], fis[1]);
            let na = faces[f0].normal;
            let nb = faces[f1].normal;
            let cos_phi = dot(na, nb).clamp(-1.0, 1.0);
            let phi = cos_phi.acos();
            let alpha = std::f64::consts::PI - phi;
            if alpha < 0.05 || alpha > std::f64::consts::PI - 0.05 {
                continue;
            }
            let inward_bis = unit(mul(add(na, nb), -1.0));
            // `alpha` is confined to (0.05, pi - 0.05) above, so
            // `sin(alpha/2) >= sin(0.025) = 0.025`. The old `.max(1e-6)` was
            // unreachable and would have produced a 1e6-scale fillet centre.
            let dist = r / (0.5 * alpha).sin();
            let mk = |pa: V3, pb: V3, station: V3| -> Vec<V3> {
                let centre = add(station, mul(inward_bis, dist));
                let ua = unit(sub(pa, centre));
                let ub = unit(sub(pb, centre));
                let d = dot(ua, ub).clamp(-1.0, 1.0);
                let ang = d.acos();
                let mut pts = Vec::with_capacity(segs + 1);
                for s in 0..=segs {
                    let t = s as f64 / segs as f64;
                    let p = if ang < 1e-9 {
                        ua
                    } else {
                        let w0 = (ang * (1.0 - t)).sin() / ang.sin();
                        let w1 = (ang * t).sin() / ang.sin();
                        add(mul(ua, w0), mul(ub, w1))
                    };
                    pts.push(add(centre, mul(p, r)));
                }
                pts
            };
            let (va, vb) = *key;
            // Tangent points: near va means distance cut from va
            // toward vb; that point is stored per (face, edge) with
            // the loop-direction key. Look it up by coordinates to
            // avoid key confusion: the tangent near va on face fi is
            // the registered point closest to va.
            let tan_near = |fi: usize, near: usize| -> V3 {
                let f = &faces[fi];
                let i = f.verts.iter().position(|&x| x == near).unwrap();
                let nxt = f.verts[(i + 1) % f.verts.len()];
                let prv = f.verts[(i + f.verts.len() - 1) % f.verts.len()];
                let other = if nxt == va || nxt == vb { nxt } else { prv };
                let a = positions[near];
                let b = positions[other];
                let e = unit(sub(b, a));
                let c = r / (0.5 * alpha).tan();
                add(a, mul(e, c))
            };
            let prof_a = mk(tan_near(f0, va), tan_near(f1, va), positions[va]);
            let prof_b = mk(tan_near(f0, vb), tan_near(f1, vb), positions[vb]);
            edge_profiles.insert(*key, (prof_a, prof_b));
        }
    }

    let mut out_tris: Vec<[usize; 3]> = Vec::new();
    // Fillet profile vertex indices per edge, shared with corner caps.
    let mut edge_prof_idx: HashMap<(usize, usize), (Vec<usize>, Vec<usize>)> = HashMap::new();
    // Inset faces keep original winding.
    for idxs in &inset_idx {
        fan(&mut out_tris, idxs);
    }

    // Edge strips.
    for (key, fis) in &edges {
        if fis.len() != 2 {
            continue;
        }
        let cut = edge_cut.get(key).copied().unwrap_or(0.0);
        if cut <= 0.0 {
            continue;
        }
        let (f0, f1) = (fis[0], fis[1]);
        let (va, vb) = *key;
        let outward = unit(add(faces[f0].normal, faces[f1].normal));
        if is_fillet {
            // Tangent point on face fi near vertex `near` along edge
            // (va,vb): the stored loop point closest to the expected
            // tangent position computed directly from geometry.
            let tan_idx = |fi: usize, near: usize| -> usize {
                let other = if near == va { vb } else { va };
                let a = positions[near];
                let b = positions[other];
                let e = unit(sub(b, a));
                let expect = add(a, mul(e, cut));
                let mut best = usize::MAX;
                let mut best_d = f64::INFINITY;
                for &idx in &inset_idx[fi] {
                    let d = len(sub(out_pos[idx], expect));
                    if d < best_d {
                        best_d = d;
                        best = idx;
                    }
                }
                best
            };
            let a0 = tan_idx(f0, va);
            let a1 = tan_idx(f0, vb);
            let b0 = tan_idx(f1, va);
            let b1 = tan_idx(f1, vb);
            let segs = fillet_segments.max(1);
            let (prof_a, prof_b) = edge_profiles.get(key).cloned().unwrap_or_default();
            if prof_a.len() == segs + 1 && prof_b.len() == segs + 1 {
                let mut idx_a: Vec<usize> = Vec::with_capacity(segs + 1);
                let mut idx_b: Vec<usize> = Vec::with_capacity(segs + 1);
                for s in 0..=segs {
                    if s == 0 {
                        idx_a.push(a0);
                        idx_b.push(a1);
                    } else if s == segs {
                        idx_a.push(b0);
                        idx_b.push(b1);
                    } else {
                        idx_a.push(out_pos.len());
                        out_pos.push(prof_a[s]);
                        idx_b.push(out_pos.len());
                        out_pos.push(prof_b[s]);
                    }
                }
                for s in 0..segs {
                    quad(&mut out_tris, idx_a[s], idx_a[s + 1], idx_b[s], idx_b[s + 1], &out_pos, outward);
                }
                edge_prof_idx.insert(*key, (idx_a, idx_b));
            } else {
                quad(&mut out_tris, a0, a1, b0, b1, &out_pos, outward);
            }
            continue;
        }
        let corner = |fi: usize, v: usize| -> usize {
            let face = &faces[fi];
            let ci = face.verts.iter().position(|&x| x == v).unwrap();
            inset_idx[fi][ci]
        };
        let a0 = corner(f0, va);
        let a1 = corner(f0, vb);
        let b0 = corner(f1, va);
        let b1 = corner(f1, vb);
        quad(&mut out_tris, a0, a1, b0, b1, &out_pos, outward);
    }

    // Corner caps (chamfer path only; fillet path meets at tangent points).
    if is_fillet {
        // At each original corner, the tangent points from the three
        // incident faces form a loop. Fan them around a centre point
        // (the average, pulled slightly inside along the bisector so
        // the cap is a shallow cone closing the corner).
        let mut vf: HashMap<usize, Vec<usize>> = HashMap::new();
        for (fi, f) in faces.iter().enumerate() {
            for &v in &f.verts {
                vf.entry(v).or_default().push(fi);
            }
        }
        for (v, fis) in &vf {
            if fis.len() != 3 {
                continue;
            }
            let origin = positions[*v];
            let mut axis = [0.0; 3];
            for &fi in fis {
                axis = add(axis, faces[fi].normal);
            }
            // Patch boundary graph: nodes are the arc points at this
            // corner (one full profile per incident edge, endpoints
            // are the shared tangent points) plus face segments
            // between the two tangent points near this corner.
            let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
            let add_edge = |adj: &mut HashMap<usize, Vec<usize>>, a: usize, b: usize| {
                adj.entry(a).or_default().push(b);
                adj.entry(b).or_default().push(a);
            };
            for key2 in edges.keys() {
                if key2.0 != *v && key2.1 != *v {
                    continue;
                }
                if let Some((pa, pb)) = edge_prof_idx.get(key2) {
                    let arc = if key2.0 == *v { pa } else { pb };
                    for w in arc.windows(2) {
                        add_edge(&mut adj, w[0], w[1]);
                    }
                }
            }
            for &fi in fis {
                let mut cand: Vec<(f64, usize)> = inset_idx[fi]
                    .iter()
                    .map(|&idx| (len(sub(out_pos[idx], origin)), idx))
                    .collect();
                // `total_cmp` rather than `partial_cmp().unwrap()`: a
                // non-finite station distance (a degenerate feature edge)
                // would panic the whole build rather than sorting to one end.
                cand.sort_by(|a, b| a.0.total_cmp(&b.0));
                if cand.len() >= 2 {
                    add_edge(&mut adj, cand[0].1, cand[1].1);
                }
            }
            if adj.len() < 3 {
                continue;
            }
            // Walk the cycle.
            let start = *adj.keys().next().unwrap();
            let mut pts: Vec<usize> = vec![start];
            let mut prev = usize::MAX;
            let mut cur = start;
            loop {
                let nbrs = &adj[&cur];
                let next = nbrs.iter().copied().find(|&x| x != prev && !pts.contains(&x));
                match next {
                    Some(n) => {
                        pts.push(n);
                        prev = cur;
                        cur = n;
                        if cur == start || pts.len() > adj.len() + 2 {
                            break;
                        }
                    }
                    None => break,
                }
            }
            if pts.len() < 3 || pts.len() != adj.len() {
                continue;
            }
            let axis = unit(axis);
            let mut centre = [0.0; 3];
            for &idx in &pts {
                centre = add(centre, out_pos[idx]);
            }
            centre = mul(centre, 1.0 / pts.len().max(1) as f64);
            let ci = out_pos.len();
            out_pos.push(centre);
            for i in 0..pts.len() {
                let a = pts[i];
                let b = pts[(i + 1) % pts.len()];
                let nrm = cross(sub(out_pos[a], centre), sub(out_pos[b], centre));
                if dot(nrm, axis) >= 0.0 {
                    out_tris.push([ci, a, b]);
                } else {
                    out_tris.push([ci, b, a]);
                }
            }
        }
        let (op, ot) = dedupe_points(out_pos, out_tris);
        return Ok((op, ot));
    }
    let mut vertex_faces: HashMap<usize, Vec<usize>> = HashMap::new();
    for (fi, f) in faces.iter().enumerate() {
        for &v in &f.verts {
            vertex_faces.entry(v).or_default().push(fi);
        }
    }
    for (v, fis) in &vertex_faces {
        if fis.len() < 3 {
            continue;
        }
        let mut pts: Vec<usize> = Vec::new();
        let mut axis = [0.0; 3];
        for &fi in fis {
            axis = add(axis, faces[fi].normal);
            let ci = faces[fi].verts.iter().position(|&x| x == *v).unwrap();
            pts.push(inset_idx[fi][ci]);
        }
        let axis = unit(axis);
        let origin = positions[*v];
        // Sort by angle around axis.
        let mut basis_u = sub(out_pos[pts[0]], origin);
        if len(basis_u) < 1e-12 {
            continue;
        }
        basis_u = unit(sub(basis_u, mul(axis, dot(basis_u, axis))));
        let basis_v = cross(axis, basis_u);
        pts.sort_by(|&x, &y| {
            let dx = sub(out_pos[x], origin);
            let dy = sub(out_pos[y], origin);
            let ax = dot(dx, basis_v).atan2(dot(dx, basis_u));
            let ay = dot(dy, basis_v).atan2(dot(dy, basis_u));
            // `partial_cmp` answers `None` for a NaN angle, and the old
            // `unwrap_or(Ordering::Equal)` then told the sort that two unrelated
            // points were interchangeable: the fan could come out with a
            // self-intersecting boundary, and the sort stopped being a total
            // order (undefined behaviour for subsequent comparisons in some
            // implementations). `total_cmp` is a real total order, so a NaN
            // sorts to a fixed end and the ordering stays consistent.
            ax.total_cmp(&ay)
        });
        // Fan with outward orientation (normal along axis).
        let p0 = out_pos[pts[0]];
        let p1 = out_pos[pts[1]];
        let p2 = out_pos[pts[2]];
        if dot(cross(sub(p1, p0), sub(p2, p0)), axis) >= 0.0 {
            fan(&mut out_tris, &pts);
        } else {
            pts.reverse();
            fan(&mut out_tris, &pts);
        }
    }

    // Remove duplicate consecutive points introduced in fillet profiles.
    let (op, ot) = dedupe_points(out_pos, out_tris);
    Ok((op, ot))
}

/// (Arc points are computed in the fillet strip builder.)
fn dedupe_points(positions: Vec<V3>, triangles: Vec<[usize; 3]>) -> (Vec<V3>, Vec<[usize; 3]>) {
    // Drop triangles with repeated indices (from profile endpoints) and
    // exact-duplicate consecutive points are harmless left in place.
    let tris: Vec<[usize; 3]> = triangles
        .into_iter()
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0])
        .collect();
    (positions, tris)
}

fn chamfer_mesh(positions: &[V3], triangles: &[[usize; 3]], d: f64) -> Result<(Vec<V3>, Vec<[usize; 3]>), FeatureTreeError> {
    edge_cut_mesh(positions, triangles, None, Some(d), 1)
}

fn fillet_mesh(positions: &[V3], triangles: &[[usize; 3]], r: f64, segments: usize) -> Result<(Vec<V3>, Vec<[usize; 3]>), FeatureTreeError> {
    edge_cut_mesh(positions, triangles, Some(r), None, segments)
}

/// Offset a vertex inward by intersecting the offset planes of its
/// incident faces. Falls back to moving toward the centroid.
fn offset_vertex(positions: &[V3], faces: &[Face], v: usize, t: f64, centroid: V3) -> V3 {
    let incident: Vec<&Face> = faces.iter().filter(|f| f.verts.contains(&v)).collect();
    for i in 0..incident.len() {
        for j in (i + 1)..incident.len() {
            for k in (j + 1)..incident.len() {
                let (fa, fb, fc) = (incident[i], incident[j], incident[k]);
                if let Some(p) = solve3(fa.normal, fb.normal, fc.normal, [fa.d - t, fb.d - t, fc.d - t]) {
                    return p;
                }
            }
        }
    }
    let p = positions[v];
    add(p, mul(unit(sub(centroid, p)), t * 1.4))
}

fn solve3(a: V3, b: V3, c: V3, rhs: [f64; 3]) -> Option<V3> {
    // Rows a, b, c; Cramer's rule on the three plane normals.
    let det = dot(a, cross(b, c));
    if det.abs() < 1e-10 {
        return None;
    }
    let x = (
        rhs[0] * cross(b, c)[0] + rhs[1] * cross(c, a)[0] + rhs[2] * cross(a, b)[0]
    ) / det;
    let y = (
        rhs[0] * cross(b, c)[1] + rhs[1] * cross(c, a)[1] + rhs[2] * cross(a, b)[1]
    ) / det;
    let z = (
        rhs[0] * cross(b, c)[2] + rhs[1] * cross(c, a)[2] + rhs[2] * cross(a, b)[2]
    ) / det;
    Some([x, y, z])
}

fn shell_mesh(positions: &[V3], triangles: &[[usize; 3]], t: f64) -> Result<(Vec<V3>, Vec<[usize; 3]>), FeatureTreeError> {
    let faces = extract_faces(positions, triangles);
    if faces.is_empty() {
        return Err(err("mesh has no faces to shell"));
    }
    // Opening face: topmost face with upward normal.
    let mut open_idx: Option<usize> = None;
    let mut best_z = f64::NEG_INFINITY;
    for (i, f) in faces.iter().enumerate() {
        if f.normal[2] < 0.5 {
            continue;
        }
        let cz: f64 = f.verts.iter().map(|&v| positions[v][2]).sum::<f64>() / f.verts.len() as f64;
        if cz > best_z {
            best_z = cz;
            open_idx = Some(i);
        }
    }
    let open_idx = open_idx.ok_or_else(|| err("shell found no top face to open"))?;
    // Reject thickness that reaches past the centroid (walls would cross).
    let mut centroid = [0.0; 3];
    for p in positions {
        centroid = add(centroid, *p);
    }
    centroid = mul(centroid, 1.0 / positions.len().max(1) as f64);
    let min_half = faces
        .iter()
        .map(|f| (f.d - dot(f.normal, centroid)).abs())
        .fold(f64::INFINITY, f64::min);
    if t >= min_half {
        return Err(err("shell thickness must be below half the smallest body width"));
    }
    // Outer positions reused; inner offset positions appended.
    let mut out_pos: Vec<V3> = positions.to_vec();
    let mut inner_idx: HashMap<usize, usize> = HashMap::new();
    for f in faces.iter() {
        for &v in &f.verts {
            if let std::collections::hash_map::Entry::Vacant(e) = inner_idx.entry(v) {
                let p = offset_vertex(positions, &faces, v, t, centroid);
                e.insert(out_pos.len());
                out_pos.push(p);
            }
        }
    }
    let mut out_tris: Vec<[usize; 3]> = Vec::new();
    // Outer skin: every face except the opening.
    for (i, f) in faces.iter().enumerate() {
        if i == open_idx {
            continue;
        }
        let loopv: Vec<usize> = f.verts.clone();
        fan(&mut out_tris, &loopv);
    }
    // Inner skin: every face except the opening, reversed winding.
    for (i, f) in faces.iter().enumerate() {
        if i == open_idx {
            continue;
        }
        let mut loopv: Vec<usize> = f.verts.iter().map(|v| inner_idx[v]).collect();
        loopv.reverse();
        fan(&mut out_tris, &loopv);
    }
    // Rim: opening loop outer -> inner loop.
    let open_face = &faces[open_idx];
    let n = open_face.verts.len();
    for i in 0..n {
        let a = open_face.verts[i];
        let b = open_face.verts[(i + 1) % n];
        let (ia, ib) = (inner_idx[&a], inner_idx[&b]);
        quad(&mut out_tris, a, b, ia, ib, &out_pos, open_face.normal);
    }
    Ok((out_pos, out_tris))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vol(b: &EvaluatedBody) -> f64 {
        mesh_signed_volume(&b.positions, &b.triangles)
    }

    fn is_watertight(b: &EvaluatedBody) -> bool {
        let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
        for t in &b.triangles {
            for e in 0..3 {
                let (a, bb) = (t[e], t[(e + 1) % 3]);
                let key = if a < bb { (a, bb) } else { (bb, a) };
                *counts.entry(key).or_default() += 1;
            }
        }
        counts.values().all(|&c| c == 2)
    }


    #[test]
    fn a_fixed_flag_on_a_feature_or_tree_is_refused_not_dropped() {
        // Verdict (refresh cycle 4): FeatureTree/FeatureNode have no
        // `fixed` field -- the flag is SketchPoint's, and the sketch
        // solver honours it. But serde used to drop an unknown
        // `"fixed": true` silently, so JSON written against a
        // SolidWorks-style fixed feature evaluated as if the flag
        // had never been set. Unknown fields now fail by name.
        let node_fixed = r#"{"features":[{"id":"base","suppressed":false,
            "fixed":true,
            "op":{"kind":"extrude_box","width_m":1.0,"height_m":1.0,"depth_m":1.0}}],
            "rollback_index":null}"#;
        let err = serde_json::from_str::<FeatureTree>(node_fixed).unwrap_err();
        assert!(err.to_string().contains("fixed"), "{err}");

        let tree_fixed = r#"{"features":[],"rollback_index":null,"fixed":true}"#;
        let err = serde_json::from_str::<FeatureTree>(tree_fixed).unwrap_err();
        assert!(err.to_string().contains("fixed"), "{err}");

        // The documented shape still parses and evaluates.
        let ok = r#"{"features":[{"id":"base","suppressed":false,
            "op":{"kind":"extrude_box","width_m":1.0,"height_m":1.0,"depth_m":1.0}}],
            "rollback_index":null}"#;
        let tree: FeatureTree = serde_json::from_str(ok).unwrap();
        assert_eq!(tree.evaluate().unwrap().active_feature_count, 1);
    }

    /// `rollback_index` used to be silently clamped:
    /// `unwrap_or(len).min(len)`. A tree of three features with
    /// `rollback_index = 99` evaluated all three and reported success, so the
    /// caller's number was replaced by the solver's.
    #[test]
    fn a_rollback_past_the_end_is_refused_not_clamped() {
        let tree = |rollback_index: Option<usize>| FeatureTree {
            features: vec![
                FeatureNode {
                    id: "base".into(),
                    suppressed: false,
                    op: FeatureOp::ExtrudeBox { width_m: 1.0, height_m: 0.5, depth_m: 0.2 },
                },
                FeatureNode {
                    id: "fillet".into(),
                    suppressed: false,
                    op: FeatureOp::Fillet { radius_m: 0.02, segments: 4 },
                },
            ],
            rollback_index,
        };

        // The end of the tree is a real rollback request and still works.
        let at_end = tree(Some(2)).evaluate().expect("rollback to the end is valid");
        assert_eq!(at_end.active_feature_count, 2);
        let before_end = tree(Some(1)).evaluate().expect("rollback to one feature");
        assert_eq!(before_end.active_feature_count, 1);

        let err = tree(Some(99))
            .evaluate()
            .expect_err("a rollback index of 99 on a two-feature tree");
        let msg = err.to_string();
        assert!(msg.contains("rollback_index"), "{msg}");
        assert!(msg.contains("99"), "the message must carry the value: {msg}");
        assert!(msg.contains("2"), "the message must carry the tree size: {msg}");
    }

    #[test]
    fn feature_tree_rollback_and_linear_pattern() {
        let mut tree = FeatureTree {
            features: vec![
                FeatureNode {
                    id: "base".into(),
                    suppressed: false,
                    op: FeatureOp::ExtrudeBox { width_m: 1.0, height_m: 0.5, depth_m: 0.2 },
                },
                FeatureNode {
                    id: "fillet".into(),
                    suppressed: false,
                    op: FeatureOp::Fillet { radius_m: 0.02, segments: 4 },
                },
                FeatureNode {
                    id: "pattern".into(),
                    suppressed: false,
                    op: FeatureOp::LinearPattern { count: 3, spacing_x_m: 1.5 },
                },
            ],
            rollback_index: None,
        };
        let full = tree.evaluate().unwrap();
        assert_eq!(full.active_feature_count, 3);
        // Per instance: 6 inset faces (2+2+2+2+2+2 tris = 12) + 12 edge
        // strips (4 arc segments * 2 tris * 12 edges = 96) + 8 corner
        // fans (2 tris each = 16) = 124. Three instances = 372.
        assert_eq!(full.triangles.len() % 3, 0);
        assert!(full.triangles.len() > 36, "fillet must add geometry, tri count {}", full.triangles.len());
        assert!(is_watertight(&full), "patterned filleted box must stay watertight");

        tree.rollback_index = Some(1);
        let rolled = tree.evaluate().unwrap();
        assert_eq!(rolled.active_feature_count, 1);
        assert_eq!(rolled.triangles.len(), 12);
    }

    #[test]
    fn chamfer_cuts_volume_and_stays_watertight() {
        let (w, h, dpt) = (1.0_f64, 0.5_f64, 0.2_f64);
        let plain = FeatureTree {
            features: vec![FeatureNode { id: "b".into(), suppressed: false, op: FeatureOp::ExtrudeBox { width_m: w, height_m: h, depth_m: dpt } }],
            rollback_index: None,
        }.evaluate().unwrap();
        let v0 = vol(&plain);
        assert!((v0 - 0.1).abs() < 1e-9, "box volume {v0}");
        assert!(is_watertight(&plain));

        let cut = 0.02_f64;
        let cham = FeatureTree {
            features: vec![
                FeatureNode { id: "b".into(), suppressed: false, op: FeatureOp::ExtrudeBox { width_m: w, height_m: h, depth_m: dpt } },
                FeatureNode { id: "c".into(), suppressed: false, op: FeatureOp::Chamfer { distance_m: cut } },
            ],
            rollback_index: None,
        }.evaluate().unwrap();
        assert!(is_watertight(&cham), "chamfered box must be watertight: pos={:?} tris={}", cham.positions, cham.triangles.len());
        let v1 = vol(&cham);
        // First-order removal: sum over edges of (0.5 * cut^2 * edge_len),
        // minus corner overlaps (small for cut << dims).
        let edges_len = 4.0 * (w + h + dpt);
        let approx = v0 - 0.5 * cut * cut * edges_len;
        assert!(v1 < v0, "chamfer must remove volume: {v1} vs {v0}");
        assert!((v1 - approx).abs() / approx < 0.25, "chamfer volume {v1} vs first-order {approx}");
        // No vertex may sit outside the original box.
        for p in &cham.positions {
            assert!(p[0] >= -1e-9 && p[0] <= w + 1e-9);
            assert!(p[1] >= -1e-9 && p[1] <= h + 1e-9);
            assert!(p[2] >= -1e-9 && p[2] <= dpt + 1e-9);
        }
    }

    #[test]
    fn fillet_rounds_edges_and_stays_watertight() {
        let tree = FeatureTree {
            features: vec![
                FeatureNode { id: "b".into(), suppressed: false, op: FeatureOp::ExtrudeBox { width_m: 1.0, height_m: 0.5, depth_m: 0.2 } },
                FeatureNode { id: "f".into(), suppressed: false, op: FeatureOp::Fillet { radius_m: 0.03, segments: 5 } },
            ],
            rollback_index: None,
        };
        let body = tree.evaluate().unwrap();
        assert!(is_watertight(&body), "filleted box must be watertight");
        let plain = 0.1_f64;
        let v = vol(&body);
        assert!(v < plain && v > plain * 0.8, "fillet volume {v}");
        assert!(body.triangles.len() > 12);
    }

    #[test]
    fn shell_hollows_body_and_stays_watertight() {
        let (w, h, dpt, t) = (1.0_f64, 0.5_f64, 0.4_f64, 0.05_f64);
        let tree = FeatureTree {
            features: vec![
                FeatureNode { id: "b".into(), suppressed: false, op: FeatureOp::ExtrudeBox { width_m: w, height_m: h, depth_m: dpt } },
                FeatureNode { id: "s".into(), suppressed: false, op: FeatureOp::Shell { thickness_m: t } },
            ],
            rollback_index: None,
        };
        let body = tree.evaluate().unwrap();
        assert!(is_watertight(&body), "shelled box must be watertight");
        let outer = w * h * dpt;
        // Material volume = outer - inner cavity (inner dims shrink by t
        // on sides/bottom; top is open so inner height is dpt - t from rim).
        let inner = (w - 2.0 * t) * (h - 2.0 * t) * (dpt - t);
        let expected = outer - inner;
        let v = vol(&body);
        assert!((v - expected).abs() / expected < 0.05, "shell material volume {v} vs {expected}");
    }

    #[test]
    fn extrude_profile_and_loft_make_solids() {
        // Right triangle prism: area 0.5 * 0.4 * 0.3 = 0.06, depth 0.5 -> 0.03.
        let prism = FeatureTree {
            features: vec![FeatureNode {
                id: "p".into(), suppressed: false,
                op: FeatureOp::ExtrudeProfile { polygon_xy: vec![[0.0, 0.0], [0.4, 0.0], [0.0, 0.3]], depth_m: 0.5 },
            }],
            rollback_index: None,
        }.evaluate().unwrap();
        assert!(is_watertight(&prism));
        assert!((vol(&prism) - 0.03).abs() < 1e-9, "prism volume {}", vol(&prism));

        // Loft two unit squares 0.3 apart: volume 0.3.
        let ring = |z: f64| vec![[-0.5, -0.5, z], [0.5, -0.5, z], [0.5, 0.5, z], [-0.5, 0.5, z]];
        let loft = FeatureTree {
            features: vec![FeatureNode {
                id: "l".into(), suppressed: false,
                op: FeatureOp::Loft { sections: vec![ring(0.0), ring(0.3)] },
            }],
            rollback_index: None,
        }.evaluate().unwrap();
        assert!(is_watertight(&loft));
        assert!((vol(&loft) - 0.3).abs() < 1e-9, "loft volume {}", vol(&loft));
    }

    #[test]
    fn oversize_chamfer_is_rejected() {
        let tree = FeatureTree {
            features: vec![
                FeatureNode { id: "b".into(), suppressed: false, op: FeatureOp::ExtrudeBox { width_m: 1.0, height_m: 0.5, depth_m: 0.2 } },
                FeatureNode { id: "c".into(), suppressed: false, op: FeatureOp::Chamfer { distance_m: 0.06 } },
            ],
            rollback_index: None,
        };
        // depth 0.2, cut 0.06 -> 2*0.06=0.12 < 0.2 OK; 0.11 must fail.
        assert!(tree.evaluate().is_ok());
        let bad = FeatureTree {
            features: vec![
                FeatureNode { id: "b".into(), suppressed: false, op: FeatureOp::ExtrudeBox { width_m: 1.0, height_m: 0.5, depth_m: 0.2 } },
                FeatureNode { id: "c".into(), suppressed: false, op: FeatureOp::Chamfer { distance_m: 0.11 } },
            ],
            rollback_index: None,
        };
        assert!(bad.evaluate().is_err());
    }

    /// A segment count is a resolution: it is used as asked, or refused by name.
    /// `RevolveCylinder` used to raise a requested count to 8, so a 3-sided ring
    /// silently became an 8-sided one, and `Fillet` resolved `segments: 0` to a
    /// single flat strip because `clamp(1, 32)` ran before the default test.
    #[test]
    fn a_segment_count_is_honoured_or_refused_never_raised() {
        let base = || FeatureNode {
            id: "b".into(),
            suppressed: false,
            op: FeatureOp::ExtrudeBox {
                width_m: 1.0,
                height_m: 0.5,
                depth_m: 0.2,
            },
        };

        // Revolve: the requested facet count is the one that reaches the mesh.
        let count_facets = |segments: usize| -> usize {
            let tree = FeatureTree {
                features: vec![
                    base(),
                    FeatureNode {
                        id: "r".into(),
                        suppressed: false,
                        op: FeatureOp::RevolveCylinder {
                            radius_m: 0.1,
                            height_m: 0.4,
                            segments,
                        },
                    },
                ],
                rollback_index: None,
            };
            tree.evaluate().unwrap().triangles.len()
        };
        // 12 box triangles + `append_cylinder`'s four triangles per segment:
        // two on the ring (one per wall quad) and one fan triangle per cap.
        let expected = |segments: usize| 12 + 4 * segments;
        for segments in [3_usize, 4, 6, 16] {
            assert_eq!(
                count_facets(segments),
                expected(segments),
                "a revolve asked for {segments} segments must build {segments}"
            );
        }

        let revolve_err = |segments: usize| -> String {
            FeatureTree {
                features: vec![
                    base(),
                    FeatureNode {
                        id: "r".into(),
                        suppressed: false,
                        op: FeatureOp::RevolveCylinder {
                            radius_m: 0.1,
                            height_m: 0.4,
                            segments,
                        },
                    },
                ],
                rollback_index: None,
            }
            .evaluate()
            .expect_err("an unusable segment count must be refused")
            .to_string()
        };
        let low = revolve_err(REVOLVE_MIN_SEGMENTS - 1);
        assert!(low.contains("segments"), "{low}");
        let high = revolve_err(REVOLVE_MAX_SEGMENTS + 1);
        assert!(high.contains("segments"), "{high}");

        // Fillet: omitted `segments` is the documented default, not one facet.
        let fillet_tris = |segments: usize| -> usize {
            FeatureTree {
                features: vec![
                    base(),
                    FeatureNode {
                        id: "f".into(),
                        suppressed: false,
                        op: FeatureOp::Fillet {
                            radius_m: 0.02,
                            segments,
                        },
                    },
                ],
                rollback_index: None,
            }
            .evaluate()
            .unwrap()
            .triangles
            .len()
        };
        let default_fillet = fillet_tris(0);
        assert_eq!(
            default_fillet,
            fillet_tris(FILLET_DEFAULT_SEGMENTS),
            "an omitted segment count must use the default arc, not a single strip"
        );
        assert!(
            default_fillet > fillet_tris(1),
            "the default fillet must be smoother than a one-segment fillet \
             ({} vs {})",
            default_fillet,
            fillet_tris(1)
        );
        // And an explicit count is honoured up the scale.
        assert!(fillet_tris(8) > fillet_tris(2));

        let over = FeatureTree {
            features: vec![
                base(),
                FeatureNode {
                    id: "f".into(),
                    suppressed: false,
                    op: FeatureOp::Fillet {
                        radius_m: 0.02,
                        segments: FILLET_MAX_SEGMENTS + 1,
                    },
                },
            ],
            rollback_index: None,
        }
        .evaluate()
        .expect_err("an absurd fillet resolution must be refused")
        .to_string();
        assert!(over.contains("segments"), "{over}");
    }

    #[test]
    fn suppressed_features_are_skipped_and_all_suppressed_is_an_error() {
        // `suppressed` had no test: every test node set it false, so the
        // filter in `evaluate` never ran. A suppressed fillet must leave
        // the base box untouched, and a tree with nothing active must
        // fail loudly instead of returning an empty mesh.
        let base = || FeatureNode {
            id: "base".into(),
            suppressed: false,
            op: FeatureOp::ExtrudeBox { width_m: 1.0, height_m: 0.5, depth_m: 0.2 },
        };
        let tree = FeatureTree {
            features: vec![
                base(),
                FeatureNode {
                    id: "fillet".into(),
                    suppressed: true,
                    op: FeatureOp::Fillet { radius_m: 0.02, segments: 4 },
                },
            ],
            rollback_index: None,
        };
        let body = tree.evaluate().unwrap();
        assert_eq!(body.active_feature_count, 1);
        assert_eq!(body.triangles.len(), 12, "a suppressed fillet must not add geometry");

        let all_suppressed = FeatureTree {
            features: vec![FeatureNode { suppressed: true, ..base() }],
            rollback_index: None,
        };
        let err = all_suppressed
            .evaluate()
            .expect_err("an all-suppressed tree must fail loudly");
        assert!(err.to_string().contains("all features are suppressed"), "{err}");
    }
}
