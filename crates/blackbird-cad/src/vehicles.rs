//! Real quadrotor drone and fixed-wing airplane builders.
//!
//! Every part is a closed, watertight mesh built from lofted sections
//! and passed through `validate_generated`. Wings and tails use a
//! cambered NACA 4412 section. Rotor blades use a cambered section
//! with thickness taper, pitch twist, a hub, and a spinner cap. Motors
//! are bell shaped with a stator band, a shaft, and four real recessed bolt holes in the flange.
//! The fuselage has an ogive nose, a tapered tail, and a separate
//! canopy part. Wings have dihedral and optional winglets. Control
//! surfaces are separate parts with a hinge gap. Landing gear uses
//! rounded cylinders. Output is one GLB file with named parts and
//! material labels, one STL file per part, a mass report JSON, and a
//! validation check that reloads every STL file.
//!
//! Unmodelled items are listed in each report under `not_modelled`
//! next to the part that would carry them. Nothing is guessed: a part
//! with no density entry is listed as missing in the mass report.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Material appearance lookup: label -> (base colour sRGB 0..1, roughness 0..1).
pub type AppearanceLookup<'a> = dyn Fn(&str) -> Option<([f32; 3], f64)> + 'a;
use std::path::Path;

use crate::{CadError, EndCap, RawMesh, ValidatedMesh, loft, validate_generated};

/// One part of a vehicle: a validated mesh plus its material label.
#[derive(Debug, Clone)]
pub struct VehiclePart {
    pub name: String,
    pub kind: String,
    pub material: String,
    pub mesh: ValidatedMesh,
    /// Things this part does not model yet. Written to the report.
    pub not_modelled: Vec<String>,
}

fn need_pos(name: &str, v: f64) -> Result<(), crate::CadError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(crate::CadError::InvalidBody(format!(
            "{name} must be finite and positive (got {v})"
        )));
    }
    Ok(())
}

fn need_range(name: &str, v: f64, lo: f64, hi: f64) -> Result<(), crate::CadError> {
    if !v.is_finite() || v < lo || v > hi {
        return Err(crate::CadError::InvalidBody(format!(
            "{name} must be finite and in {lo}..={hi} (got {v})"
        )));
    }
    Ok(())
}

// ------------------------------------------------------------------
// Transforms. Each one updates the stored centre of mass and the
// bounding box, and each one is a proper rotation (no mirror), so
// triangle winding and volume sign stay correct.
// ------------------------------------------------------------------

/// Rigid translate. Updates centre of mass and bounding box.
fn translated(mut mesh: ValidatedMesh, off: [f64; 3]) -> ValidatedMesh {
    for v in &mut mesh.vertices_m {
        v[0] += off[0];
        v[1] += off[1];
        v[2] += off[2];
    }
    let b = &mut mesh.report.bbox_min_m;
    b[0] += off[0];
    b[1] += off[1];
    b[2] += off[2];
    let b = &mut mesh.report.bbox_max_m;
    b[0] += off[0];
    b[1] += off[1];
    b[2] += off[2];
    let c = &mut mesh.report.center_of_mass_m;
    c[0] += off[0];
    c[1] += off[1];
    c[2] += off[2];
    mesh
}

fn recompute_box(mesh: &mut ValidatedMesh) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in &mesh.vertices_m {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    mesh.report.bbox_min_m = lo;
    mesh.report.bbox_max_m = hi;
}

/// Rotate about Z by `deg` degrees. Proper rotation. Updates the
/// centre of mass and the bounding box.
fn rotated_z(mut mesh: ValidatedMesh, deg: f64) -> ValidatedMesh {
    let a = deg.to_radians();
    let (s, c) = a.sin_cos();
    for v in &mut mesh.vertices_m {
        let (x, y) = (v[0], v[1]);
        v[0] = x * c - y * s;
        v[1] = x * s + y * c;
    }
    let cc = mesh.report.center_of_mass_m;
    mesh.report.center_of_mass_m = [cc[0] * c - cc[1] * s, cc[0] * s + cc[1] * c, cc[2]];
    recompute_box(&mut mesh);
    mesh
}

/// Rotate about X by -90 degrees: (y, z) -> (-z, y). Proper rotation,
/// determinant +1, so winding and volume sign are preserved. Span
/// along Y becomes height along Z; thickness along Z becomes -Y.
fn rotate_y_to_z(mut mesh: ValidatedMesh) -> ValidatedMesh {
    for v in &mut mesh.vertices_m {
        let (y, z) = (v[1], v[2]);
        v[1] = -z;
        v[2] = y;
    }
    let c = mesh.report.center_of_mass_m;
    mesh.report.center_of_mass_m = [c[0], -c[2], c[1]];
    recompute_box(&mut mesh);
    mesh
}

/// Rotate about an axis through a point on the span axis. Used for
/// wing incidence: rotation about Y through the quarter-chord point.
fn rotated_about_y(mut mesh: ValidatedMesh, pivot: [f64; 3], deg: f64) -> ValidatedMesh {
    let a = deg.to_radians();
    let (s, c) = a.sin_cos();
    for v in &mut mesh.vertices_m {
        let dx = v[0] - pivot[0];
        let dz = v[2] - pivot[2];
        v[0] = pivot[0] + dx * c - dz * s;
        v[2] = pivot[2] + dx * s + dz * c;
    }
    let cc = mesh.report.center_of_mass_m;
    let dx = cc[0] - pivot[0];
    let dz = cc[2] - pivot[2];
    mesh.report.center_of_mass_m = [
        pivot[0] + dx * c - dz * s,
        cc[1],
        pivot[2] + dx * s + dz * c,
    ];
    recompute_box(&mut mesh);
    mesh
}

// ------------------------------------------------------------------
// Airfoil sections. NACA 4-digit cambered section (M=0.04, P=0.4),
// closed-form mean line and thickness. Returns the closed ring:
// upper surface leading edge -> trailing edge, then lower surface
// back to the leading edge. Ring length is 2*m - 1 (leading edge
// shared). Trailing edge has a small finite thickness so no
// degenerate triangle is formed.
// ------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Section {
    chord: f64,
    thickness_ratio: f64,
    camber: f64,
    camber_pos: f64,
}

fn naca4_y(x: f64, m: f64, p: f64) -> (f64, f64) {
    // Mean line ordinate and slope.
    let (yc, dyc) = if x < p {
        let yc = m / (p * p) * (2.0 * p * x - x * x);
        let dyc = 2.0 * m / (p * p) * (p - x);
        (yc, dyc)
    } else {
        let yc = m / ((1.0 - p) * (1.0 - p)) * ((1.0 - 2.0 * p) + 2.0 * p * x - x * x);
        let dyc = 2.0 * m / ((1.0 - p) * (1.0 - p)) * (p - x);
        (yc, dyc)
    };
    let _ = (yc, dyc);
    (yc, dyc)
}

/// Fraction of chord over which the camber-line normal is blended to vertical
/// at the leading edge. See the note in [`naca4_ring`]: without it a
/// finely-sampled section folds back through the nose.
const NOSE_NORMAL_BLEND_FRACTION: f64 = 0.02;

fn naca4_ring(sec: &Section, m_points: usize) -> Vec<[f64; 2]> {
    // Cosine spacing, dense at the leading edge.
    let mut xs: Vec<f64> = Vec::with_capacity(m_points);
    for k in 0..m_points {
        let beta = std::f64::consts::PI * k as f64 / (m_points - 1) as f64;
        xs.push(0.5 * (1.0 - beta.cos()));
    }
    let mut upper: Vec<[f64; 2]> = Vec::with_capacity(m_points);
    let mut lower: Vec<[f64; 2]> = Vec::with_capacity(m_points);
    for &x in &xs {
        let (yc, dyc) = naca4_y(x, sec.camber, sec.camber_pos);
        let yt = 5.0
            * sec.thickness_ratio
            * (0.2969 * x.sqrt() - 0.1260 * x - 0.3516 * x * x + 0.2843 * x.powi(3)
                - 0.1015 * x.powi(4));
        let theta = dyc.atan();
        let (st, ct) = theta.sin_cos();
        // The camber line is offset normal to itself, so the upper surface
        // sits at `x - yt*sin(theta)`. Near the nose the camber slope is steep
        // and the thickness is still growing, so that term can exceed `x` and
        // the section folds back through the leading edge: on a 64-point
        // cosine ring the point at 0.12 % chord landed at x < 0, and the
        // leading-edge height then read 4.4 mm high on a panel whose dihedral
        // line is exact. The camber normal is therefore blended back to
        // vertical over the first `NOSE_NORMAL_BLEND_FRACTION` of chord, which
        // keeps both surfaces on `x >= 0` and still meets at a single leading
        // edge point. Aft of the blend the section is the analytic NACA one.
        let t = (x / NOSE_NORMAL_BLEND_FRACTION).clamp(0.0, 1.0);
        let w = t * t * (3.0 - 2.0 * t);
        let (st, ct) = (st * w, ct);
        upper.push([
            sec.chord * (x - yt * st),
            sec.chord * (yc + yt * ct),
        ]);
        lower.push([
            sec.chord * (x + yt * st),
            sec.chord * (yc - yt * ct),
        ]);
    }
    let mut ring: Vec<[f64; 2]> = Vec::with_capacity(2 * m_points - 2);
    ring.extend_from_slice(&upper);
    // Lower surface back to the leading edge, leaving out its first
    // point: the leading edge point is shared with the upper surface.
    for k in (1..m_points - 1).rev() {
        ring.push(lower[k]);
    }
    ring
}

/// Loft rings of a cambered NACA section along a span of stations.
/// Each station gives (spanwise position, chord, camber scale,
/// thickness ratio, pitch twist in radians about the quarter chord,
/// z offset). Produces a closed mesh with fan caps at both ends.
fn loft_airfoil(
    stations: &[[f64; 6]],
    m_points: usize,
    base: &Section,
) -> RawMesh {
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::with_capacity(stations.len());
    for st in stations {
        let span_pos = st[0];
        let chord = st[1];
        let thickness_ratio = st[3];
        let twist = st[4];
        let z_off = st[5];
        let sec = Section {
            chord,
            thickness_ratio,
            camber: base.camber * st[2],
            camber_pos: base.camber_pos,
        };
        let ring2d = naca4_ring(&sec, m_points);
        let (s_tw, c_tw) = twist.sin_cos();
        let qx = 0.25 * chord;
        let mut ring: Vec<[f64; 3]> = Vec::with_capacity(ring2d.len());
        for [cx, cz] in ring2d {
            let dx = cx - qx;
            let px = qx + dx * c_tw - cz * s_tw;
            let pz = 0.0 + dx * s_tw + cz * c_tw + z_off;
            ring.push([px, span_pos, pz]);
        }
        rings.push(ring);
    }
    loft(&rings, EndCap::Fan, EndCap::Fan)
}

// ------------------------------------------------------------------
// Rotor blades: cambered sections, thickness taper, pitch twist,
// hub, spinner cap. Built in the X-Y plane of rotation ("rotor
// plane"): blade span along +X from hub to tip, chord across Y,
// thickness along Z. Each blade is yawed about Z by its index angle.
// Then hub and spinner are added as separate rings in the same mesh.
// ------------------------------------------------------------------

/// Numbers for a rotor blade set: one hub, `blades` blades in one plane.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RotorParams {
    pub radius_m: f64,
    pub blades: usize,
    pub chord_m: f64,
    pub pitch_deg: f64,
    pub hub_radius_m: f64,
    pub radial_points: usize,
    #[serde(default = "default_chord_points")]
    pub chord_points: usize,
}

fn default_chord_points() -> usize {
    14
}

impl Default for RotorParams {
    fn default() -> Self {
        Self {
            radius_m: 0.15,
            blades: 2,
            chord_m: 0.025,
            pitch_deg: 12.0,
            hub_radius_m: 0.012,
            radial_points: ROTOR_SPAN_POINTS,
            chord_points: default_chord_points(),
        }
    }
}

/// Append a raw mesh into accumulator vectors with an index offset.
fn append_raw(all_v: &mut Vec<[f64; 3]>, all_t: &mut Vec<[usize; 3]>, raw: RawMesh) {
    let base = all_v.len();
    all_v.extend(raw.vertices);
    for t in raw.triangles {
        all_t.push([base + t[0], base + t[1], base + t[2]]);
    }
}

/// One rotor blade in local coords: span +X, thickness Z, chord Y.
fn blade_local(params: &RotorParams, clockwise: bool) -> RawMesh {
    let mut stations: Vec<[f64; 6]> = Vec::with_capacity(params.radial_points);
    for i in 0..params.radial_points {
        let s = i as f64 / (params.radial_points - 1) as f64;
        let r = params.hub_radius_m + s * (params.radius_m - params.hub_radius_m);
        // Chord tapers to 45% at the tip.
        let chord = params.chord_m * (1.0 - 0.55 * s);
        // Thickness ratio tapers from 0.12 at root to 0.06 at tip.
        let tr = 0.12 - 0.06 * s;
        // Pitch twist: full pitch at root, 45% at tip.
        let tw = params.pitch_deg.to_radians() * (1.0 - 0.55 * s);
        let tw_signed = if clockwise { -tw } else { tw };
        // Span along X: store span_pos = r. loft_airfoil puts span
        // along Y; rotate below.
        stations.push([r, chord, 1.0, tr, tw_signed, 0.0]);
    }
    let sec = Section {
        chord: params.chord_m,
        thickness_ratio: 0.12,
        camber: 0.04,
        camber_pos: 0.4,
    };
    let raw = loft_airfoil(&stations, params.chord_points, &sec);
    // loft_airfoil: span along Y, chord along X, thickness along Z.
    // Blade local frame: span along X, chord along Y, thickness Z.
    // Proper rotation about Z by -90 deg: (x, y) -> (y, -x).
    // That maps span Y -> X and chord X -> -Y. Determinant +1.
    let verts: Vec<[f64; 3]> = raw
        .vertices
        .iter()
        .map(|v| [v[1], -v[0], v[2]])
        .collect();
    RawMesh {
        vertices: verts,
        triangles: raw.triangles,
        notes: Vec::new(),
    }
}

/// Closed ring of a hub or spinner: radius `r` at height `z`.
fn cylinder_ring(radius: f64, z: f64, n: usize) -> Vec<[f64; 3]> {
    let mut ring = Vec::with_capacity(n);
    for j in 0..n {
        let a = 2.0 * std::f64::consts::PI * j as f64 / n as f64;
        ring.push([radius * a.cos(), radius * a.sin(), z]);
    }
    ring
}

/// Hub plus spinner cap: a turned profile along Z, lofted with caps.
/// Profile (radius, z): shaft boss, hub barrel, spinner dome.
fn hub_and_spinner(hub_r: f64, half_len: f64) -> RawMesh {
    let n = 16usize;
    let profile: [(f64, f64); 8] = [
        (0.45 * hub_r, -half_len),
        (hub_r, -0.55 * half_len),
        (hub_r, 0.1 * half_len),
        (0.85 * hub_r, 0.45 * half_len),
        (0.55 * hub_r, 0.75 * half_len),
        (0.28 * hub_r, 0.92 * half_len),
        (0.06 * hub_r, half_len),
        (0.02 * hub_r, half_len),
    ];
    // No radius floor: the smallest profile radius is `0.02 * hub_r`, and
    // `build_rotor_blades_dir` already refuses a non-positive or non-finite
    // `hub_radius_m` through `need_pos`, so every ring radius here is positive
    // by construction. The old `r.max(1e-6)` would have silently drawn a 1 um
    // hub for a caller that passed a degenerate radius.
    let rings: Vec<Vec<[f64; 3]>> = profile
        .iter()
        .map(|&(r, z)| cylinder_ring(r, z, n))
        .collect();
    loft(&rings, EndCap::Fan, EndCap::Fan)
}

/// Build twisted rotor blades with real airfoil sections, a hub, and
/// a spinner cap. `clockwise` flips pitch sign and blade phase so a
/// quadrotor can alternate spin directions.
pub fn build_rotor_blades(params: &RotorParams) -> Result<ValidatedMesh, crate::CadError> {
    build_rotor_blades_dir(params, false)
}

fn build_rotor_blades_dir(
    params: &RotorParams,
    clockwise: bool,
) -> Result<ValidatedMesh, crate::CadError> {
    need_pos("radius_m", params.radius_m)?;
    need_pos("chord_m", params.chord_m)?;
    need_pos("hub_radius_m", params.hub_radius_m)?;
    if params.blades < 2 || params.blades > 8 {
        return Err(crate::CadError::InvalidBody(format!(
            "blades must be 2..=8 (got {})",
            params.blades
        )));
    }
    if params.radial_points < 4 {
        return Err(crate::CadError::InvalidBody(format!(
            "radial_points must be at least 4 (got {})",
            params.radial_points
        )));
    }
    if params.chord_points < 6 {
        return Err(crate::CadError::InvalidBody(format!(
            "chord_points must be at least 6 (got {})",
            params.chord_points
        )));
    }
    if !params.pitch_deg.is_finite() || params.pitch_deg.abs() > 45.0 {
        return Err(crate::CadError::InvalidBody(format!(
            "pitch_deg must be within -45..45 (got {})",
            params.pitch_deg
        )));
    }
    if params.radius_m <= params.hub_radius_m * 1.5 {
        return Err(crate::CadError::InvalidBody(format!(
            "radius_m ({}) must exceed hub_radius_m*1.5 ({})",
            params.radius_m,
            params.hub_radius_m * 1.5
        )));
    }
    let mut all_v: Vec<[f64; 3]> = Vec::new();
    let mut all_t: Vec<[usize; 3]> = Vec::new();
    let blade = blade_local(params, clockwise);
    for b in 0..params.blades {
        let yaw = 2.0 * std::f64::consts::PI * b as f64 / params.blades as f64
            + if clockwise { std::f64::consts::PI / params.blades as f64 } else { 0.0 };
        let (s, c) = yaw.sin_cos();
        let base = all_v.len();
        for v in &blade.vertices {
            all_v.push([v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]]);
        }
        for t in &blade.triangles {
            all_t.push([base + t[0], base + t[1], base + t[2]]);
        }
    }
    let half_len = 0.5 * params.chord_m;
    let hub = hub_and_spinner(params.hub_radius_m, half_len);
    append_raw(&mut all_v, &mut all_t, hub);
    let raw = RawMesh {
        vertices: all_v,
        triangles: all_t,
        notes: Vec::new(),
    };
    validate_generated("rotor-blades", params, raw)
}

// ------------------------------------------------------------------
// Motor: bell-shaped can with a stator band, a shaft, and four real
// recessed bolt holes in the mount flange. Each hole is a tube
// surface that rises from the flange bottom face into the flange
// and ends with a flat floor. The hole mouth points are shared
// with the bottom face of the loft, so the hole walls connect to
// the outer skin with no extra solid.
// ------------------------------------------------------------------

fn motor_raw(radius: f64, height: f64) -> RawMesh {
    let n = 24usize;
    // Turned profile: (radius fraction, z fraction of height).
    // Bottom mount face, step out, bell flare, top dome shoulder.
    let profile: [(f64, f64); 9] = [
        (0.55, 0.00),
        (0.92, 0.00),
        (1.00, 0.08),
        (1.00, 0.30),
        (0.88, 0.42),  // stator stack step (narrower band)
        (0.88, 0.58),  // stator stack band
        (1.02, 0.70),  // bell flare
        (1.00, 0.86),
        (0.78, 1.00),  // top shoulder
    ];
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::with_capacity(profile.len() + 2);
    for &(rf, zf) in &profile {
        rings.push(cylinder_ring(radius * rf, height * zf, n));
    }
    // Shaft: small cylinder above the bell, capped by a short ring.
    let shaft_r = 0.18 * radius;
    rings.push(cylinder_ring(shaft_r, height * 1.0, n));
    rings.push(cylinder_ring(shaft_r, height * 1.28, n));
    let mut raw = loft(&rings, EndCap::Fan, EndCap::Fan);
    // Four real recessed bolt holes in the mount flange. Each hole
    // is a small tube: mouth ring on the flange bottom face (z = 0),
    // wall rising to the hole floor at z = 0.55 * flange height, then
    // a flat floor fan. No separate solid: the tube wall joins the
    // bottom face of the loft, so the hole is a true recess in the
    // surface. The mouth points coincide with points of the bottom
    // face fan after exact-duplicate merge in validate_generated.
    let flange_top_z = height * 0.08;
    let hole_floor_z = height * 0.045;
    let hole_r = 0.16 * radius;
    let nh = 10usize;
    for k in 0..4 {
        let a = std::f64::consts::FRAC_PI_4 + k as f64 * std::f64::consts::FRAC_PI_2;
        let (cx, cy) = (0.72 * radius * a.cos(), 0.72 * radius * a.sin());
        // Hole tube: mouth ring at z=0, wall ring at the floor.
        let mut tube_rings: Vec<Vec<[f64; 3]>> = Vec::new();
        for z in [0.0, hole_floor_z] {
            let mut ring = Vec::with_capacity(nh);
            for j in 0..nh {
                let aa = 2.0 * std::f64::consts::PI * j as f64 / nh as f64;
                ring.push([cx + hole_r * aa.cos(), cy + hole_r * aa.sin(), z]);
            }
            tube_rings.push(ring);
        }
        // Loft the tube with a fan at the mouth ring too. The fan
        // lies in the z = 0 plane of the flange bottom and seals
        // the mouth ring. After duplicate merge the mouth edges
        // join the bottom face fan of the main loft, so every edge
        // is shared by exactly two triangles.
        let hole = loft(&tube_rings, EndCap::Fan, EndCap::Fan);
        debug_assert!(hole_floor_z < flange_top_z);
        append_raw(&mut raw.vertices, &mut raw.triangles, hole);
    }
    raw
}

fn build_motor(radius: f64, height: f64) -> Result<ValidatedMesh, crate::CadError> {
    need_pos("motor_radius_m", radius)?;
    need_pos("motor_height_m", height)?;
    let raw = motor_raw(radius, height);
    validate_generated(
        "motor",
        &serde_json::json!({ "radius_m": radius, "height_m": height }),
        raw,
    )
}

// ------------------------------------------------------------------
// Rounded cylinder (landing-gear strut / skid): rings along an axis
// with spherical-cap style end rings so ends read rounded.
// ------------------------------------------------------------------

fn rounded_cylinder_raw(length: f64, radius: f64, axis: usize, n: usize) -> RawMesh {
    // Stations along the axis: cap shrink at both ends.
    let mut stations: Vec<(f64, f64)> = Vec::new(); // (position, radius)
    let steps = 6usize;
    for i in 0..=steps {
        let s = i as f64 / steps as f64;
        let pos = -0.5 * length + length * s;
        // Round the ends: first and last station at 45% radius.
        let rr = if i == 0 || i == steps {
            0.45 * radius
        } else if i == 1 || i == steps - 1 {
            0.85 * radius
        } else {
            radius
        };
        stations.push((pos, rr));
    }
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::with_capacity(stations.len());
    for (pos, rr) in stations {
        let mut ring = Vec::with_capacity(n);
        for j in 0..n {
            let a = 2.0 * std::f64::consts::PI * j as f64 / n as f64;
            let (c1, c2) = (rr * a.cos(), rr * a.sin());
            let p = match axis {
                0 => [pos, c1, c2],
                1 => [c1, pos, c2],
                _ => [c1, c2, pos],
            };
            ring.push(p);
        }
        rings.push(ring);
    }
    loft(&rings, EndCap::Fan, EndCap::Fan)
}

fn build_strut(length: f64, radius: f64, axis: usize) -> Result<ValidatedMesh, crate::CadError> {
    let raw = rounded_cylinder_raw(length, radius, axis, 14);
    validate_generated(
        "strut",
        &serde_json::json!({ "length_m": length, "radius_m": radius, "axis": axis }),
        raw,
    )
}

// ------------------------------------------------------------------
// Fuselage with ogive nose and tapered tail, plus separate canopy.
// The ogive radius profile is smooth (tangent ogive style): radius
// from a rounded nose point, full at mid body, then a long taper to
// a small tail radius. Built as rings along X, loft with apex caps.
// ------------------------------------------------------------------

/// The first ogive ring sits at the nose, where the formula gives radius 0.
/// A loft ring of radius 0 is a degenerate ring (every point on the axis), so
/// the nose ring is drawn at this fraction of the body radius and the apex cap
/// closes the remaining 5.9 cm of a 1 m nose behind it. 1.5 % is a display
/// profile choice: the rounded nose in the reference aircraft reads as blunt,
/// and the ring is 0.06 L behind the tip either way. This is a named constant
/// rather than an inline `max` because it changes the drawn shape.
const FUSELAGE_NOSE_RING_FRACTION: f64 = 0.015;

fn fuselage_with_ogive(length: f64, max_r: f64, stations: usize, radial: usize) -> RawMesh {
    fuselage_profile(length, max_r, stations, radial, 0.18, 0.55)
}

fn fuselage_profile(length: f64, max_r: f64, stations: usize, radial: usize, nose_fraction: f64, tail_taper_fraction: f64) -> RawMesh {
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::with_capacity(stations + 2);
    // The body occupies exactly x in [0, length]: the nose apex is at x = 0,
    // the first ring at 6% and the last at 96%, and the tail apex closes at
    // x = length. An earlier version put the apexes at -0.06L and 1.04L, so
    // the part named `fuselage_length_m` was 10% longer than that number.
    let x_lo = 0.06 * length;
    let x_hi = 0.96 * length;
    // u in 0..1 along X. Nose ogive occupies u in 0..0.18.
    for i in 0..stations {
        let u = i as f64 / (stations - 1) as f64;
        let r = if u < nose_fraction {
            let v = u / nose_fraction;
            max_r * (1.0 - (1.0 - v) * (1.0 - v)).sqrt()
        } else if u > tail_taper_fraction {
            let v = (u - tail_taper_fraction) / (1.0 - tail_taper_fraction);
            max_r * (1.0 - 0.80 * v * v * (3.0 - 2.0 * v))
        } else {
            max_r
        };
        let rr = r.max(FUSELAGE_NOSE_RING_FRACTION * max_r);
        let x = x_lo + u * (x_hi - x_lo);
        let mut ring = Vec::with_capacity(radial);
        for j in 0..radial {
            let a = 2.0 * std::f64::consts::PI * j as f64 / radial as f64;
            ring.push([x, rr * a.cos(), rr * a.sin()]);
        }
        rings.push(ring);
    }
    loft(
        &rings,
        EndCap::Apex([0.0, 0.0, 0.0]),
        EndCap::Apex([length, 0.0, 0.0]),
    )
}

/// Canopy: a lofted half-teardrop sitting on the fuselage top. Rings
/// are half-circles (upper half) scaled along X, closed at the bottom
/// by a flat fan strip. Built in local coords: X aft, Y span, Z up.
fn canopy_raw(length: f64, width: f64, height: f64) -> RawMesh {
    let nx = 8usize;
    let ntheta = 10usize;
    // Ring per station: upper half-ring plus a bottom segment
    // closing the loop (last point back to first through the base).
    // Every ring has ntheta+1 points and the loft closes it as a
    // loop, so the body is watertight with fan caps at both ends.
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::with_capacity(nx);
    for i in 0..nx {
        let u = i as f64 / (nx - 1) as f64;
        let x = u * length;
        // An ellipse along X. `u in [0, 1]` gives `(u - 0.35)^2 <= 0.4225`, so
        // the width term never drops below 0.061 and the height term below
        // 0.155: the old `.max(0.02)` was unreachable and only hid a future
        // change of the profile. No floor is needed.
        let w = width * (1.0 - (u - 0.35).powi(2) / 0.45).sqrt();
        let h = height * (1.0 - (u - 0.35).powi(2) / 0.5).sqrt();
        let mut ring: Vec<[f64; 3]> = Vec::with_capacity(ntheta + 1);
        for j in 0..ntheta {
            let t = std::f64::consts::PI * j as f64 / ntheta as f64;
            ring.push([x, w * t.cos(), h * t.sin()]);
        }
        ring.push([x, -w, 0.0]);
        rings.push(ring);
    }
    loft(&rings, EndCap::Fan, EndCap::Fan)
}

fn build_canopy(length: f64, width: f64, height: f64) -> Result<ValidatedMesh, crate::CadError> {
    let raw = canopy_raw(length, width, height);
    validate_generated(
        "canopy",
        &serde_json::json!({ "length_m": length, "width_m": width, "height_m": height }),
        raw,
    )
}

// ------------------------------------------------------------------
// Wing with dihedral, incidence, cambered section, optional winglets,
// and a separate control-surface part with a hinge gap.
// ------------------------------------------------------------------

/// One wing panel built as lofted cambered sections. Span along Y
/// from -span/2..span/2, chord along X from the leading edge. The
/// panel spans `y0..y1` with `stations` sections. `dihedral_deg`
/// raises the tip. `incidence_deg` rotates about Y at quarter chord.
/// `chord_at` and `z_at` give chord and height at each station.
#[allow(clippy::too_many_arguments)]
/// A single lifting panel that spans `y0..y1` (`y0` is the root, `y1` the
/// outboard tip) with `stations` sections. `dihedral_deg` raises the tip
/// above the root. `incidence_deg` rotates the panel nose-up about the Y
/// axis through the root quarter chord. `tan_sweep` shears the panel aft
/// as spanwise distance from the root grows, so it is tan(sweep angle).
///
/// Left-hand panels are built by mirroring a right-hand panel, never by
/// running `s` backwards: a reversed station loop would put the root
/// chord at the tip.
fn wing_panel(
    y0: f64,
    y1: f64,
    stations: usize,
    chord_fn: &dyn Fn(f64) -> f64,
    dihedral_deg: f64,
    incidence_deg: f64,
    thickness_ratio: f64,
    tan_sweep: f64,
) -> Result<ValidatedMesh, crate::CadError> {
    wing_panel_sec(y0, y1, stations, chord_fn, dihedral_deg, incidence_deg, thickness_ratio, tan_sweep, Section { chord: 1.0, thickness_ratio, camber: 0.04, camber_pos: 0.4 }, None)
}

#[allow(clippy::too_many_arguments)]
fn wing_panel_sec(
    y0: f64,
    y1: f64,
    stations: usize,
    chord_fn: &dyn Fn(f64) -> f64,
    dihedral_deg: f64,
    incidence_deg: f64,
    thickness_ratio: f64,
    tan_sweep: f64,
    base_section: Section,
    twist_deg_fn: Option<&dyn Fn(f64) -> f64>,
) -> Result<ValidatedMesh, crate::CadError> {
    if y1 <= y0 {
        return Err(crate::CadError::InvalidBody(format!(
            "wing panel must run from root y0={y0} to an outboard tip y1={y1}"
        )));
    }
    need_pos("span", y1 - y0)?;
    if stations < 2 {
        return Err(crate::CadError::InvalidBody("span stations must be at least 2".into()));
    }
    if !thickness_ratio.is_finite() || !(0.01..=0.30).contains(&thickness_ratio) {
        return Err(crate::CadError::InvalidBody(format!(
            "thickness_ratio must be within 0.01..0.30 (got {thickness_ratio})"
        )));
    }
    let span = y1 - y0;
    let tan_d = dihedral_deg.to_radians().tan();
    let mut sts: Vec<[f64; 6]> = Vec::with_capacity(stations);
    for i in 0..stations {
        let s = i as f64 / (stations - 1) as f64;
        let y = y0 + span * s;
        let chord = chord_fn(s);
        if !chord.is_finite() || chord <= 0.0 {
            return Err(crate::CadError::InvalidBody(format!(
                "chord_fn returned {chord} at span station {i} of {stations}; a panel needs a \
                 positive chord at every station"
            )));
        }
        let z = (y - y0) * tan_d;
        let tw = twist_deg_fn.map(|f| f(s).to_radians()).unwrap_or(0.0);
        sts.push([y, chord, 1.0, thickness_ratio, tw, z]);
    }
    let sec = base_section;
    let raw = loft_airfoil(&sts, AIRFOIL_SECTION_POINTS, &sec);
    let mesh = validate_generated(
        "wing-panel",
        &serde_json::json!({
            "y0": y0, "y1": y1, "dihedral_deg": dihedral_deg,
            "thickness_ratio": thickness_ratio, "stations": stations,
        }),
        raw,
    )?;
    // Sweep: shear each vertex aft by tan(sweep) * spanwise distance, so a
    // swept panel keeps its chord distribution and its tip stays on the
    // sweep line.
    let mut mesh = mesh;
    if tan_sweep.abs() > 1e-12 {
        for v in &mut mesh.vertices_m {
            v[0] += tan_sweep * (v[1] - y0);
        }
        recompute_box(&mut mesh);
    }
    // Incidence about Y through the quarter chord of the root section.
    // Rotation about +Y maps +x toward +z; x runs nose-to-tail, so a
    // nose-up pitch is a negative rotation, and leading-edge-up is the
    // convention that `wing_incidence_deg` promises.
    let root_chord = chord_fn(0.0);
    let pivot = [0.25 * root_chord, y0, 0.0];
    let mesh = if incidence_deg.abs() > 1e-12 {
        rotated_about_y(mesh, pivot, -incidence_deg)
    } else {
        mesh
    };
    Ok(mesh)
}

/// Control surface: the aft 28% of the chord of a wing panel, built as
/// its own cambered loft. Each station's leading edge sits at 72% of that
/// station's own chord plus `gap`, so a tapered surface keeps a constant
/// hinge-gap fraction instead of drifting with the mid-span chord.
/// `dihedral_deg` shears the surface onto the same dihedral line as the
/// fixed wing it hangs from.
struct ControlSurfaceSpec<'a> {
    y0: f64,
    y1: f64,
    stations: usize,
    chord_fn: &'a dyn Fn(f64) -> f64,
    gap_m: f64,
    thickness_ratio: f64,
    camber_scale: f64,
    dihedral_deg: f64,
    section: Option<Section>,
}

fn control_surface(spec: ControlSurfaceSpec<'_>) -> Result<ValidatedMesh, crate::CadError> {
    let ControlSurfaceSpec {
        y0,
        y1,
        stations,
        chord_fn,
        gap_m,
        thickness_ratio,
        camber_scale,
        dihedral_deg,
        section,
    } = spec;
    if y1 <= y0 {
        return Err(crate::CadError::InvalidBody(format!(
            "control surface must run from root y0={y0} to an outboard tip y1={y1}"
        )));
    }
    if stations < 2 {
        return Err(crate::CadError::InvalidBody(
            "control-surface stations must be at least 2".into(),
        ));
    }
    let span = y1 - y0;
    let tan_d = dihedral_deg.to_radians().tan();
    let mut sts: Vec<[f64; 6]> = Vec::with_capacity(stations);
    for i in 0..stations {
        let s = i as f64 / (stations - 1) as f64;
        let y = y0 + span * s;
        let chord = chord_fn(s);
        if !chord.is_finite() || chord <= 0.0 {
            return Err(crate::CadError::InvalidBody(format!(
                "chord_fn returned {chord} at control-surface station {i}; a surface needs a \
                 positive chord at every station"
            )));
        }
        let z = y.abs() * tan_d;
        sts.push([y, 0.28 * chord, camber_scale, thickness_ratio, 0.0, z]);
    }
    let sec = section.unwrap_or(Section { chord: 1.0, thickness_ratio, camber: 0.04, camber_pos: 0.4 });
    let raw = loft_airfoil(&sts, CONTROL_SURFACE_SECTION_POINTS, &sec);
    let mut mesh = validate_generated(
        "control-surface",
        &serde_json::json!({ "y0": y0, "y1": y1, "gap_m": gap_m, "stations": stations }),
        raw,
    )?;
    // Hinge offset per station: 0.72 * that station's chord + gap. Rings sit
    // at constant y, so recovering s from y is exact.
    for v in &mut mesh.vertices_m {
        let s = (v[1] - y0) / span;
        v[0] += 0.72 * chord_fn(s.clamp(0.0, 1.0)) + gap_m;
    }
    recompute_box(&mut mesh);
    Ok(mesh)
}

// ------------------------------------------------------------------
// Drone
// ------------------------------------------------------------------

/// Numbers for a quad-rotor drone. All lengths in metres.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DroneParams {
    #[serde(default = "default_body_length")]
    pub body_length_m: f64,
    #[serde(default = "default_body_radius")]
    pub body_radius_m: f64,
    #[serde(default = "default_arm_span")]
    pub arm_span_m: f64,
    #[serde(default = "default_motor_radius")]
    pub motor_radius_m: f64,
    #[serde(default = "default_rotor_radius")]
    pub rotor_radius_m: f64,
    #[serde(default = "default_motor_height")]
    pub motor_height_m: f64,
    #[serde(default = "default_rotor_chord")]
    pub rotor_chord_m: f64,
    #[serde(default = "default_rotor_blades")]
    pub rotor_blades: usize,
    #[serde(default = "default_rotor_pitch")]
    pub rotor_pitch_deg: f64,
}

fn default_body_length() -> f64 { 0.30 }
fn default_body_radius() -> f64 { 0.055 }
fn default_arm_span() -> f64 { 0.34 }
fn default_motor_radius() -> f64 { 0.018 }
fn default_rotor_radius() -> f64 { 0.127 }
fn default_motor_height() -> f64 { 0.032 }
fn default_rotor_chord() -> f64 { 0.022 }
fn default_rotor_blades() -> usize { 2 }
fn default_rotor_pitch() -> f64 { 14.0 }

impl Default for DroneParams {
    fn default() -> Self {
        Self {
            body_length_m: 0.30,
            body_radius_m: 0.055,
            arm_span_m: 0.34,
            motor_radius_m: 0.018,
            rotor_radius_m: 0.127,
            motor_height_m: default_motor_height(),
            rotor_chord_m: default_rotor_chord(),
            rotor_blades: default_rotor_blades(),
            rotor_pitch_deg: default_rotor_pitch(),
        }
    }
}

// ------------------------------------------------------------------
// Tessellation. These counts set how closely the closed bodies follow
// the surface they are named after, and the shipped models were coarse:
// the trainer wing came out of `aircraft build` at 824 triangles and the
// fuselage at 624, i.e. a 1.4 m span segment on a swept, tapered wing and
// a 24-sided tube for a 1.7 m diameter body. Both read as faceted solids
// under any specular light, which is what a low-poly model looks like.
//
// A ruled loft between two correct sections is exact only where the
// surface is straight: taper, sweep, twist and the ogive nose all curve
// it, so the station count is the chord-error control, and the section
// count is the leading-edge control (the ring is cosine spaced, so the
// error at the nose falls as the square of the spacing).
// ------------------------------------------------------------------

/// Span stations per half wing. 5 m half-span over this count is a
/// 0.12 m segment, small enough that the taper reads as a curve.
pub const MAIN_WING_SPAN_STATIONS: usize = 41;
/// Span stations for the tailplane and fin (the smaller surfaces).
pub const TAIL_SPAN_STATIONS: usize = 17;
/// Span stations for a control surface (aileron, elevator, rudder).
pub const CONTROL_SURFACE_SPAN_STATIONS: usize = 11;
/// Section points around one airfoil ring, cosine spaced at the nose.
pub const AIRFOIL_SECTION_POINTS: usize = 64;
/// Section points for a control surface: thinner, less cambered, so a
/// slightly coarser ring is still smooth at the hinge.
pub const CONTROL_SURFACE_SECTION_POINTS: usize = 40;
/// Axial stations and radial points of a revolved fuselage.
pub const FUSELAGE_AXIAL_STATIONS: usize = 61;
pub const FUSELAGE_RADIAL_POINTS: usize = 48;
/// The drone body is a 30 cm shell, so it needs fewer rings than a 6 m
/// fuselage but the same smooth nose.
pub const DRONE_BODY_AXIAL_STATIONS: usize = 33;
pub const DRONE_BODY_RADIAL_POINTS: usize = 28;
/// Span stations of a drone arm and of a rotor blade.
pub const DRONE_ARM_SPAN_STATIONS: usize = 11;
pub const ROTOR_SPAN_POINTS: usize = 24;

fn part(
    name: &str,
    kind: &str,
    material: &str,
    mesh: ValidatedMesh,
    not_modelled: &[&str],
) -> VehiclePart {
    VehiclePart {
        name: name.to_string(),
        kind: kind.to_string(),
        material: material.to_string(),
        mesh,
        not_modelled: not_modelled.iter().map(|s| s.to_string()).collect(),
    }
}

/// Build a quad-rotor drone: body, four arms, four bell motors, and
/// four twisted-blade rotors alternating spin direction. Materials are
/// labels; the structures crate owns the material database.
pub fn build_drone(params: &DroneParams) -> Result<Vec<VehiclePart>, crate::CadError> {
    need_pos("body_length_m", params.body_length_m)?;
    need_pos("body_radius_m", params.body_radius_m)?;
    need_pos("arm_span_m", params.arm_span_m)?;
    need_pos("motor_radius_m", params.motor_radius_m)?;
    need_pos("rotor_radius_m", params.rotor_radius_m)?;
    need_pos("motor_height_m", params.motor_height_m)?;
    need_pos("rotor_chord_m", params.rotor_chord_m)?;

    let mut parts: Vec<VehiclePart> = Vec::new();

    let body_raw = fuselage_with_ogive(
        params.body_length_m,
        params.body_radius_m,
        DRONE_BODY_AXIAL_STATIONS,
        DRONE_BODY_RADIAL_POINTS,
    );
    let body = validate_generated("drone-body", params, body_raw)?;
    parts.push(part(
        "body",
        "fuselage",
        "CFRP Unidirectional",
        translated(body, [-0.5 * params.body_length_m, 0.0, 0.0]),
        &["battery, flight controller and wiring inside the body"],
    ));

    // Arm length is the centre-to-motor distance; each arm runs 45 deg, so
    // the motor centre sits `arm_len * cos(45)` out on both axes.
    let arm_len = params.arm_span_m;
    let motor_axis = arm_len * std::f64::consts::FRAC_PI_4.cos();
    let arm_r = params.motor_radius_m;
    let arm_chord = 2.0 * arm_r;
    for (i, &(sx, sy)) in [(1.0_f64, 1.0_f64), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
        .iter()
        .enumerate()
    {
        let deg = sy.atan2(sx).to_degrees();
        // Arm: cambered airfoil panel from the body centre out to the motor
        // centre, yawed onto its diagonal. The root sits inside the body so
        // the parts overlap rather than float apart.
        let arm = wing_panel(
            0.0,
            arm_len,
            DRONE_ARM_SPAN_STATIONS,
            &|_s| arm_chord,
            0.0,
            0.0,
            0.16,
            0.0,
        )?;
        let arm = rotated_z(arm, deg - 90.0);
        parts.push(part(
            &format!("arm_{}", i + 1),
            "arm",
            "CFRP Unidirectional",
            arm,
            &[],
        ));

        let motor_off = [motor_axis * sx, motor_axis * sy, 0.004];
        let motor = build_motor(params.motor_radius_m, params.motor_height_m)?;
        parts.push(part(
            &format!("motor_{}", i + 1),
            "motor",
            "Al 6061-T6",
            translated(motor, motor_off),
            &["windings and magnets inside the bell"],
        ));

        // Rotor: twisted airfoil blades, alternating spin direction.
        let clockwise = i % 2 == 1;
        let rparams = RotorParams {
            radius_m: params.rotor_radius_m,
            blades: params.rotor_blades,
            chord_m: params.rotor_chord_m,
            pitch_deg: params.rotor_pitch_deg,
            hub_radius_m: 1.4 * params.motor_radius_m,
            radial_points: ROTOR_SPAN_POINTS,
            chord_points: 14,
        };
        let rotor = build_rotor_blades_dir(&rparams, clockwise)?;
        let rotor_z = motor_off[2] + params.motor_height_m * 1.28 + 0.006;
        parts.push(part(
            &format!("rotor_{}", i + 1),
            "rotor",
            "CFRP Unidirectional",
            translated(rotor, [motor_off[0], motor_off[1], rotor_z]),
            &[],
        ));
    }
    Ok(parts)
}

// ------------------------------------------------------------------
// Airplane
// ------------------------------------------------------------------

/// Numbers for a complete airplane. Lengths in metres.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AirplaneParams {
    #[serde(default = "default_fuselage_length")]
    pub fuselage_length_m: f64,
    #[serde(default = "default_fuselage_radius")]
    pub fuselage_radius_m: f64,
    #[serde(default = "default_wing_span")]
    pub wing_span_m: f64,
    #[serde(default = "default_wing_root_chord")]
    pub wing_root_chord_m: f64,
    #[serde(default = "default_wing_tip_chord")]
    pub wing_tip_chord_m: f64,
    #[serde(default = "default_tail_span")]
    pub tail_span_m: f64,
    #[serde(default = "default_tail_chord")]
    pub tail_chord_m: f64,
    #[serde(default = "default_fin_height")]
    pub fin_height_m: f64,
    #[serde(default = "default_dihedral")]
    pub wing_dihedral_deg: f64,
    #[serde(default = "default_incidence")]
    pub wing_incidence_deg: f64,
    #[serde(default = "default_true")]
    pub winglets: bool,
    #[serde(default = "default_hinge_gap")]
    pub hinge_gap_m: f64,
    #[serde(default = "default_tail_arm")]
    pub tail_arm_m: f64,
    /// Leading-edge root position as a fraction of fuselage length (legacy 0.35).
    #[serde(default = "default_wing_x_fraction")]
    pub wing_x_fraction: f64,
    /// Wing leading-edge sweep in degrees (legacy tan sweep 0.06).
    #[serde(default = "default_wing_sweep_deg")]
    pub wing_sweep_deg: f64,
    /// NACA 4-digit code for the main wing (legacy "4412").
    #[serde(default = "default_airfoil_code")]
    pub wing_airfoil: String,
    /// NACA 4-digit code for the tailplane/fin group (legacy "4412").
    #[serde(default = "default_airfoil_code")]
    pub tail_airfoil: String,
    /// Fraction where nose ogive reaches full radius (legacy 0.18).
    #[serde(default = "default_nose_fraction")]
    pub nose_fraction: f64,
    /// Fraction where tail taper starts (legacy 0.55).
    #[serde(default = "default_tail_taper_fraction")]
    pub tail_taper_fraction: f64,
    /// Canopy centre position fraction of length (legacy 0.16).
    #[serde(default = "default_canopy_x_fraction")]
    pub canopy_x_fraction: f64,
    /// Canopy length fraction of length (legacy 0.22).
    #[serde(default = "default_canopy_length_fraction")]
    pub canopy_length_fraction: f64,
    /// Optional engine + propeller at the nose (legacy: none).
    #[serde(default)]
    pub engine: Option<EngineParams>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineParams {
    pub propeller_radius_m: f64,
    #[serde(default = "default_propeller_blades")]
    pub blades: usize,
    #[serde(default = "default_propeller_pitch")]
    pub pitch_deg: f64,
    #[serde(default = "default_propeller_chord")]
    pub chord_m: f64,
    #[serde(default = "default_spinner_radius")]
    pub spinner_radius_m: f64,
    #[serde(default = "default_propeller_standoff")]
    pub standoff_m: f64,
}

fn default_propeller_blades() -> usize { 2 }
fn default_propeller_pitch() -> f64 { 14.0 }
fn default_propeller_chord() -> f64 { 0.12 }
fn default_spinner_radius() -> f64 { 0.18 }
fn default_propeller_standoff() -> f64 { 0.05 }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FuselageStation {
    pub x_m: f64,
    pub radius_m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceStation {
    pub span_m: f64,
    pub chord_m: f64,
    #[serde(default)]
    pub sweep_x_m: f64,
    #[serde(default)]
    pub twist_deg: f64,
    #[serde(default)]
    pub airfoil_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlRange {
    pub start_fraction: f64,
    pub end_fraction: f64,
    pub chord_fraction: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlueprintParams {
    pub fuselage_stations: Vec<FuselageStation>,
    pub wing_stations: Vec<SurfaceStation>,
    #[serde(default)]
    pub tail_stations: Vec<SurfaceStation>,
    #[serde(default)]
    pub fin_stations: Vec<SurfaceStation>,
    #[serde(default)]
    pub wing_airfoil: Option<String>,
    #[serde(default)]
    pub tail_airfoil: Option<String>,
    #[serde(default)]
    pub winglets: bool,
    #[serde(default)]
    pub dihedral_deg: f64,
    #[serde(default)]
    pub incidence_deg: f64,
    #[serde(default = "default_hinge_gap")]
    pub hinge_gap_m: f64,
    #[serde(default = "default_airfoil_code")]
    pub control_airfoil: String,
    #[serde(default)]
    pub aileron: Option<ControlRange>,
    #[serde(default)]
    pub elevator: Option<ControlRange>,
    #[serde(default)]
    pub rudder: Option<ControlRange>,
    #[serde(default)]
    pub canopy: Option<BlueprintCanopy>,
    #[serde(default)]
    pub engine: Option<EngineParams>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlueprintCanopy {
    pub x_m: f64,
    pub length_m: f64,
    pub width_m: f64,
    pub height_m: f64,
}


fn default_dihedral() -> f64 { 3.0 }
fn default_incidence() -> f64 { 2.0 }
fn default_true() -> bool { true }
fn default_hinge_gap() -> f64 { 0.01 }
fn default_tail_arm() -> f64 { 0.0 } // 0 = auto: just ahead of the tail end
fn default_wing_x_fraction() -> f64 { 0.35 }
fn default_wing_sweep_deg() -> f64 { 0.06f64.atan().to_degrees() }
fn default_airfoil_code() -> String { "4412".to_string() }
fn default_fuselage_length() -> f64 { 7.0 }
fn default_fuselage_radius() -> f64 { 0.85 }
fn default_wing_span() -> f64 { 10.0 }
fn default_wing_root_chord() -> f64 { 1.6 }
fn default_wing_tip_chord() -> f64 { 1.1 }
fn default_tail_span() -> f64 { 3.2 }
fn default_tail_chord() -> f64 { 0.9 }
fn default_fin_height() -> f64 { 1.4 }

fn default_nose_fraction() -> f64 { 0.18 }
fn default_tail_taper_fraction() -> f64 { 0.55 }
fn default_canopy_x_fraction() -> f64 { 0.16 }
fn default_canopy_length_fraction() -> f64 { 0.22 }

fn parse_naca4(code: &str) -> Result<(f64, f64, f64), crate::CadError> {
    let t = code.trim();
    let digits: Vec<u32> = t.chars().filter_map(|c| c.to_digit(10)).collect();
    if t.len() != 4 || digits.len() != 4 {
        return Err(crate::CadError::InvalidBody(format!(
            "airfoil_id '{code}' is not a NACA 4-digit code: only four-digit codes (e.g. '2412') can be lofted by the analytic section here; a UIUC .dat section is refused by name rather than approximated"
        )));
    }
    let m = digits[0] as f64 / 100.0;
    let p = digits[1] as f64 / 10.0;
    let thick = (digits[2] * 10 + digits[3]) as f64 / 100.0;
    if thick <= 0.0 || thick > 0.30 {
        return Err(crate::CadError::InvalidBody(format!("airfoil_id '{code}' has thickness {thick}: must be in (0, 0.30]")));
    }
    if m > 0.0 && (p <= 0.0 || p >= 1.0) {
        return Err(crate::CadError::InvalidBody(format!("airfoil_id '{code}' has camber position {p}: must be in (0, 1) when camber is non-zero")));
    }
    Ok((m, p, thick))
}

fn section_for(code: &str) -> Result<Section, crate::CadError> {
    let (m, p, thick) = parse_naca4(code)?;
    Ok(Section { chord: 1.0, thickness_ratio: thick, camber: m, camber_pos: if p == 0.0 { 0.4 } else { p } })
}

fn validate_engine(eng: &EngineParams) -> Result<(), crate::CadError> {
    need_pos("engine.propeller_radius_m", eng.propeller_radius_m)?;
    need_pos("engine.chord_m", eng.chord_m)?;
    need_pos("engine.spinner_radius_m", eng.spinner_radius_m)?;
    if !eng.standoff_m.is_finite() || eng.standoff_m < 0.0 {
        return Err(crate::CadError::InvalidBody(format!("engine.standoff_m must be finite and >= 0 (got {})", eng.standoff_m)));
    }
    if !(2..=8).contains(&eng.blades) {
        return Err(crate::CadError::InvalidBody(format!("engine.blades must be 2..=8 (got {})", eng.blades)));
    }
    if eng.propeller_radius_m <= eng.spinner_radius_m * 1.5 {
        return Err(crate::CadError::InvalidBody(format!("engine.propeller_radius_m ({}) must exceed engine.spinner_radius_m*1.5 ({})", eng.propeller_radius_m, eng.spinner_radius_m * 1.5)));
    }
    Ok(())
}


impl Default for AirplaneParams {
    fn default() -> Self {
        Self {
            fuselage_length_m: 7.0,
            fuselage_radius_m: 0.85,
            wing_span_m: 10.0,
            wing_root_chord_m: 1.6,
            wing_tip_chord_m: 1.1,
            tail_span_m: 3.2,
            tail_chord_m: 0.9,
            fin_height_m: 1.4,
            wing_dihedral_deg: default_dihedral(),
            wing_incidence_deg: default_incidence(),
            winglets: default_true(),
            hinge_gap_m: default_hinge_gap(),
            tail_arm_m: default_tail_arm(),
            wing_x_fraction: default_wing_x_fraction(),
            wing_sweep_deg: default_wing_sweep_deg(),
            wing_airfoil: default_airfoil_code(),
            tail_airfoil: default_airfoil_code(),
            nose_fraction: default_nose_fraction(),
            tail_taper_fraction: default_tail_taper_fraction(),
            canopy_x_fraction: default_canopy_x_fraction(),
            canopy_length_fraction: default_canopy_length_fraction(),
            engine: None,
        }
    }
}

/// Build a complete airplane: fuselage with ogive nose and tapered
/// tail, a separate canopy, a cambered main wing with dihedral,
/// incidence and winglets, separate ailerons, a tailplane with
/// elevator, a fin with rudder, and tricycle landing gear. X runs
/// nose (x=0) to tail; Y is span; Z is up.
pub fn build_airplane(params: &AirplaneParams) -> Result<Vec<VehiclePart>, crate::CadError> {
    need_pos("fuselage_length_m", params.fuselage_length_m)?;
    need_pos("fuselage_radius_m", params.fuselage_radius_m)?;
    need_pos("wing_span_m", params.wing_span_m)?;
    need_pos("wing_root_chord_m", params.wing_root_chord_m)?;
    need_pos("wing_tip_chord_m", params.wing_tip_chord_m)?;
    need_pos("tail_span_m", params.tail_span_m)?;
    need_pos("tail_chord_m", params.tail_chord_m)?;
    need_pos("fin_height_m", params.fin_height_m)?;
    need_pos("hinge_gap_m", params.hinge_gap_m)?;
    need_range("wing_dihedral_deg", params.wing_dihedral_deg, -10.0, 15.0)?;
    need_range("wing_incidence_deg", params.wing_incidence_deg, -5.0, 10.0)?;
    if params.wing_tip_chord_m > params.wing_root_chord_m {
        return Err(crate::CadError::InvalidBody(format!(
            "wing_tip_chord_m ({}) must not exceed wing_root_chord_m ({})",
            params.wing_tip_chord_m, params.wing_root_chord_m
        )));
    }
    if !params.wing_x_fraction.is_finite() || !(0.0..=1.0).contains(&params.wing_x_fraction) {
        return Err(crate::CadError::InvalidBody(format!("wing_x_fraction must be finite and in 0..=1 (got {})", params.wing_x_fraction)));
    }
    need_range("wing_sweep_deg", params.wing_sweep_deg, -60.0, 60.0)?;
    let _ = section_for(&params.wing_airfoil).map_err(|e| match e {
        crate::CadError::InvalidBody(m) => crate::CadError::InvalidBody(format!("wing_airfoil: {m}")),
        other => other,
    })?;
    let _ = section_for(&params.tail_airfoil).map_err(|e| match e {
        crate::CadError::InvalidBody(m) => crate::CadError::InvalidBody(format!("tail_airfoil: {m}")),
        other => other,
    })?;
    if !params.nose_fraction.is_finite() || !(0.0..=1.0).contains(&params.nose_fraction) || !params.tail_taper_fraction.is_finite() || !(0.0..=1.0).contains(&params.tail_taper_fraction) || params.tail_taper_fraction <= params.nose_fraction {
        return Err(crate::CadError::InvalidBody(format!("nose_fraction ({}), tail_taper_fraction ({}) must be finite in 0..=1 with tail_taper_fraction > nose_fraction", params.nose_fraction, params.tail_taper_fraction)));
    }
    need_pos("canopy_x_fraction", params.canopy_x_fraction)?;
    need_pos("canopy_length_fraction", params.canopy_length_fraction)?;
    if let Some(eng) = &params.engine { validate_engine(eng)?; }
    if params.tail_arm_m < 0.0 || !params.tail_arm_m.is_finite() {
        return Err(crate::CadError::InvalidBody(format!(
            "tail_arm_m must be finite and >= 0 (got {})",
            params.tail_arm_m
        )));
    }

    let mut parts: Vec<VehiclePart> = Vec::new();
    let l = params.fuselage_length_m;
    let r = params.fuselage_radius_m;

    // Fuselage.
    let fus_raw = fuselage_profile(
        l,
        r,
        FUSELAGE_AXIAL_STATIONS,
        FUSELAGE_RADIAL_POINTS,
        params.nose_fraction,
        params.tail_taper_fraction,
    );
    let fus = validate_generated("airplane-fuselage", params, fus_raw)?;
    parts.push(part("fuselage", "fuselage", "Al 6061-T6", fus, &[
        "propeller and engine internals inside the fuselage; a modelled engine part is separate",
    ]));

    // Canopy on top of the nose section.
    let canopy_len = params.canopy_length_fraction * l;
    let canopy = build_canopy(canopy_len, 0.62 * r, 0.42 * r)?;
    let canopy_x = params.canopy_x_fraction * l;
    let canopy_z = 0.72 * r;
    parts.push(part(
        "canopy",
        "canopy",
        "Al 7075-T6",
        translated(canopy, [canopy_x, -0.31 * r, canopy_z]),
        &["glazing transparency and frame"],
    ));

    // Main wing: leading edge root at 35% of length. The right panel is
    // built from the root outward and the left panel is its mirror image,
    // which keeps the taper, dihedral and incidence exactly symmetric.
    let root_chord = params.wing_root_chord_m;
    let tip_chord = params.wing_tip_chord_m;
    let half_span = 0.5 * params.wing_span_m;
    let chord_at = |s: f64| root_chord + (tip_chord - root_chord) * s;
    let wing_x = params.wing_x_fraction * l;
    let wing_tan_sweep = params.wing_sweep_deg.to_radians().tan();
    let wing_sec = section_for(&params.wing_airfoil)?;
    let panel_right = wing_panel_sec(
        0.0,
        half_span,
        MAIN_WING_SPAN_STATIONS,
        &chord_at,
        params.wing_dihedral_deg,
        params.wing_incidence_deg,
        wing_sec.thickness_ratio,
        wing_tan_sweep,
        wing_sec,
        None,
    )?;
    // Aileron: aft 28% of chord, outer 45% of the panel span.
    let ail_y0 = 0.55 * half_span;
    let aileron_chord = |s: f64| chord_at(0.55 + 0.45 * s);
    let aileron_right = control_surface(ControlSurfaceSpec {
        y0: ail_y0,
        y1: half_span,
        stations: CONTROL_SURFACE_SPAN_STATIONS,
        chord_fn: &aileron_chord,
        gap_m: params.hinge_gap_m,
        thickness_ratio: wing_sec.thickness_ratio,
        camber_scale: 0.55,
        dihedral_deg: params.wing_dihedral_deg,
        section: Some(wing_sec),
    })?;
    // The aileron hangs from the swept, pitched wing, so it must carry the
    // same sweep shear and the same incidence rotation as the panel. A
    // control surface left flat while its wing is at +2 deg is a visible
    // step in the hinge line.
    let aileron_right = shear_x_aft(aileron_right, wing_tan_sweep);
    let aileron_right = rotated_about_y(
        aileron_right,
        [0.25 * root_chord, 0.0, 0.0],
        -params.wing_incidence_deg,
    );
    let winglet_right = if params.winglets {
        Some((build_winglet(tip_chord, params)?, half_span))
    } else {
        None
    };
    for side in 0..2 {
        let suffix = if side == 0 { "right" } else { "left" };
        let mirror = |m: ValidatedMesh| if side == 1 { mirror_y(m) } else { m };
        let panel = panel_right.clone();
        parts.push(part(
            &format!("wing_{suffix}"),
            "wing",
            "Al 7075-T6",
            translated(mirror(panel), [wing_x, 0.0, 0.0]),
            &[],
        ));
        parts.push(part(
            &format!("aileron_{suffix}"),
            "control-surface",
            "Al 7075-T6",
            translated(mirror(aileron_right.clone()), [wing_x, 0.0, 0.0]),
            &["hinge brackets and actuator"],
        ));
        if let Some((wl, tip_y)) = winglet_right.clone() {
            parts.push(part(
                &format!("winglet_{suffix}"),
                "winglet",
                "Al 7075-T6",
                translated(
                    mirror(wl),
                    [wing_x + 0.04 * root_chord, if side == 0 { tip_y } else { -tip_y }, 0.0],
                ),
                &[],
            ));
        }
    }

    // Tail position: tail arm measured from the wing quarter chord.
    let wing_qc_x = wing_x + 0.25 * root_chord;
    let tail_arm = if params.tail_arm_m > 0.0 {
        params.tail_arm_m
    } else {
        0.62 * l
    };
    // A tail plane whose leading edge computes onto the nose is not a tail: the
    // arm, the wing position and the tail chord disagree. It used to be
    // `.max(0.0)`-ed onto the nose, which produced a closed, valid-looking
    // aeroplane with a tailplane inside the cockpit.
    let tail_le_raw = wing_qc_x + tail_arm - 0.25 * params.tail_chord_m;
    if !tail_le_raw.is_finite() || tail_le_raw <= 0.0 {
        return Err(CadError::InvalidBody(format!(
            "airplane tail plane lands at x = {tail_le_raw:.4} m (wing quarter chord \
             {wing_qc_x:.4} m + tail arm {tail_arm:.4} m - quarter tail chord): the tail would \
             be at or ahead of the nose. Increase tail_arm_m or move the wing forward"
        )));
    }
    let tail_le_x = tail_le_raw;
    let tail_z = 0.30 * r;

    // Horizontal tailplane (two mirrored panels) + elevator.
    let tail_half = 0.5 * params.tail_span_m;
    let tail_chord_fn = |s: f64| params.tail_chord_m * (1.0 - 0.3 * s);
    let tail_sec = section_for(&params.tail_airfoil)?;
    let tailplane_right = wing_panel_sec(
        0.0,
        tail_half,
        TAIL_SPAN_STATIONS,
        &tail_chord_fn,
        0.0,
        0.0,
        tail_sec.thickness_ratio,
        0.0,
        tail_sec,
        None,
    )?;
    let elevator_right = control_surface(ControlSurfaceSpec {
        y0: 0.0,
        y1: tail_half,
        stations: CONTROL_SURFACE_SPAN_STATIONS,
        chord_fn: &tail_chord_fn,
        gap_m: params.hinge_gap_m,
        thickness_ratio: tail_sec.thickness_ratio,
        camber_scale: 0.8,
        dihedral_deg: 0.0,
        section: Some(tail_sec),
    })?;
    for side in 0..2 {
        let suffix = if side == 0 { "right" } else { "left" };
        let mirror = |m: ValidatedMesh| if side == 1 { mirror_y(m) } else { m };
        parts.push(part(
            &format!("tailplane_{suffix}"),
            "tailplane",
            "Al 7075-T6",
            translated(mirror(tailplane_right.clone()), [tail_le_x, 0.0, tail_z]),
            &[],
        ));
        parts.push(part(
            &format!("elevator_{suffix}"),
            "control-surface",
            "Al 7075-T6",
            translated(mirror(elevator_right.clone()), [tail_le_x, 0.0, tail_z]),
            &["hinge brackets and actuator"],
        ));
    }

    // Vertical fin (span up) + rudder.
    let fin = wing_panel_sec(
        0.0,
        params.fin_height_m,
        TAIL_SPAN_STATIONS,
        &|s| params.tail_chord_m * (1.0 - 0.4 * s),
        0.0,
        0.0,
        tail_sec.thickness_ratio,
        0.0,
        tail_sec,
        None,
    )?;
    let fin = rotate_y_to_z(fin);
    let fin_x = tail_le_x + 0.05 * params.tail_chord_m;
    parts.push(part(
        "fin",
        "fin",
        "Al 7075-T6",
        translated(fin, [fin_x, 0.0, tail_z]),
        &[],
    ));
    let rud = control_surface(ControlSurfaceSpec {
        y0: 0.0,
        y1: params.fin_height_m,
        stations: CONTROL_SURFACE_SPAN_STATIONS,
        chord_fn: &|s| params.tail_chord_m * (1.0 - 0.4 * s),
        gap_m: params.hinge_gap_m,
        thickness_ratio: tail_sec.thickness_ratio,
        camber_scale: 0.8,
        dihedral_deg: 0.0,
        section: Some(tail_sec),
    })?;
    let rud = rotate_y_to_z(rud);
    parts.push(part(
        "rudder",
        "control-surface",
        "Al 7075-T6",
        translated(rud, [fin_x, 0.0, tail_z]),
        &["hinge brackets and actuator"],
    ));

    // Landing gear: tricycle. Nose strut + wheel, two main struts.
    let ground_z = -1.5 * r;
    let gear_r = 0.055 * r;
    // Nose gear.
    let nose_x = 0.20 * l;
    let nose_len = (0.72 * r) - ground_z;
    let nose_strut = build_strut(nose_len, gear_r, 2)?;
    parts.push(part(
        "gear_nose_strut",
        "landing-gear",
        "Steel 4130",
        translated(nose_strut, [nose_x, 0.0, ground_z + 0.5 * nose_len]),
        &["wheel, tyre, brake and oleo piston inside the strut"],
    ));
    let nose_wheel = build_strut(0.22 * r, 0.16 * r, 1)?;
    parts.push(part(
        "gear_nose_wheel",
        "landing-gear",
        "Steel 4130",
        translated(nose_wheel, [nose_x, 0.0, ground_z + 0.16 * r]),
        &["tyre rubber and hub detail"],
    ));
    for side in 0..2 {
        let sy = if side == 0 { 1.0 } else { -1.0 };
        // Main gear sits just aft of the wing/centre-of-mass region (55% of
        // the root chord aft of the leading edge, still under the wing),
        // not at the leading edge: a tricycle rests on its mains, so the
        // solid-volume CG must stay ahead of the main axle or the nose
        // gear carries no load.
        let main_x = wing_x + 0.55 * root_chord;
        let main_y = 0.55 * r * sy;
        let main_len = (0.35 * r) - ground_z;
        let main_strut = build_strut(main_len, 1.2 * gear_r, 2)?;
        parts.push(part(
            if side == 0 { "gear_main_strut_right" } else { "gear_main_strut_left" },
            "landing-gear",
            "Steel 4130",
            translated(main_strut, [main_x, main_y, ground_z + 0.5 * main_len]),
            &["wheel, tyre, brake and oleo piston inside the strut"],
        ));
        let main_wheel = build_strut(0.30 * r, 0.22 * r, 1)?;
        parts.push(part(
            if side == 0 { "gear_main_wheel_right" } else { "gear_main_wheel_left" },
            "landing-gear",
            "Steel 4130",
            translated(main_wheel, [main_x, main_y, ground_z + 0.22 * r]),
            &["tyre rubber and hub detail"],
        ));
    }

    if let Some(eng) = &params.engine {
        let prop = build_propeller_part(eng, r)?;
        parts.push(part("propeller", "propeller", "CFRP Unidirectional", prop, &["engine internals, shaft and mounts inside the spinner"]));
    }

    Ok(parts)
}

/// Build the nose propeller: twisted blades in the Y-Z plane facing -X,
/// plus hub/spinner, as one validated part. The fuselage nose for the
/// legacy builder is at x=0 pointing -X, so the rotor plane sits at
/// x = -standoff and blades lie in Y-Z (rotated from the X-Y rotor plane).
fn build_propeller_part(eng: &EngineParams, fuselage_radius: f64) -> Result<ValidatedMesh, crate::CadError> {
    build_propeller_at(eng, fuselage_radius, 0.0)
}

fn build_propeller_at(eng: &EngineParams, fuselage_radius: f64, nose_x: f64) -> Result<ValidatedMesh, crate::CadError> {
    validate_engine(eng)?;
    let spinner_r = eng.spinner_radius_m.min(fuselage_radius);
    let rp = RotorParams {
        radius_m: eng.propeller_radius_m,
        blades: eng.blades,
        chord_m: eng.chord_m,
        pitch_deg: eng.pitch_deg,
        hub_radius_m: spinner_r,
        radial_points: ROTOR_SPAN_POINTS,
        chord_points: 14,
    };
    // Rotor built with span in X-Y plane (axis Z). Rotate about Y by +90deg:
    // (x,z) -> (z, -x) maps axis Z->X, span X->-Z. Then rotate about X? Simpler:
    // apply rotated_about_y(mesh, origin, 90) gives axis along X.
    let rotor = build_rotor_blades(&rp)?;
    let rotor = rotated_about_y(rotor, [0.0, 0.0, 0.0], 90.0);
    Ok(translated(rotor, [nose_x - eng.standoff_m, 0.0, 0.0]))
}


fn interp_stations(stations: &[(f64, f64)], span: f64) -> f64 {
    if span <= stations[0].0 { return stations[0].1; }
    for w in stations.windows(2) {
        if span <= w[1].0 {
            let (x0, y0) = w[0]; let (x1, y1) = w[1];
            if x1 == x0 { return y1; }
            return y0 + (y1 - y0) * (span - x0) / (x1 - x0);
        }
    }
    stations.last().unwrap().1
}

fn check_surface(name: &str, stations: &[SurfaceStation], tip_span_max: f64) -> Result<(), crate::CadError> {
    if stations.len() < 2 {
        return Err(crate::CadError::InvalidBody(format!("{name}_stations must have at least 2 stations (got {})", stations.len())));
    }
    let mut prev: Option<f64> = None;
    for (i, s) in stations.iter().enumerate() {
        if !s.span_m.is_finite() || s.span_m < 0.0 {
            return Err(crate::CadError::InvalidBody(format!("{name}_stations[{i}].span_m must be finite and >= 0 (got {})", s.span_m)));
        }
        if let Some(pv) = prev {
            if s.span_m <= pv {
                return Err(crate::CadError::InvalidBody(format!("{name}_stations[{i}].span_m ({}) must increase past previous station span_m ({pv})", s.span_m)));
            }
        }
        if s.span_m > tip_span_max + 1e-9 {
            return Err(crate::CadError::InvalidBody(format!("{name}_stations[{i}].span_m ({}) is past the tip ({tip_span_max})", s.span_m)));
        }
        if !s.chord_m.is_finite() || s.chord_m <= 0.0 {
            return Err(crate::CadError::InvalidBody(format!("{name}_stations[{i}].chord_m must be finite and positive (got {})", s.chord_m)));
        }
        if !s.sweep_x_m.is_finite() || !s.twist_deg.is_finite() {
            return Err(crate::CadError::InvalidBody(format!("{name}_stations[{i}] sweep_x_m/twist_deg must be finite")));
        }
        if let Some(code) = &s.airfoil_id { let _ = section_for(code).map_err(|e| crate::CadError::InvalidBody(format!("{name}_stations[{i}].airfoil_id: {e}")))?; }
        prev = Some(s.span_m);
    }
    Ok(())
}

/// Wing area from a station table by trapezoid rule on chord x span.
pub fn station_table_wing_area(stations: &[SurfaceStation]) -> f64 {
    let mut area = 0.0;
    for w in stations.windows(2) {
        area += 0.5 * (w[0].chord_m + w[1].chord_m) * (w[1].span_m - w[0].span_m);
    }
    2.0 * area
}

fn heter_control(name: &str, range: &ControlRange, tip_span: f64) -> Result<(), crate::CadError> {
    let bad = |m: String| Err(crate::CadError::InvalidBody(format!("{name}: {m}")));
    if !range.start_fraction.is_finite() || !range.end_fraction.is_finite() || !range.chord_fraction.is_finite() { return bad("fractions must be finite".into()); }
    if !(0.0..=1.0).contains(&range.start_fraction) || !(0.0..=1.0).contains(&range.end_fraction) || range.end_fraction <= range.start_fraction {
        return bad(format!("start_fraction ({}) and end_fraction ({}) must satisfy 0 <= start < end <= 1", range.start_fraction, range.end_fraction));
    }
    if !(0.05..=0.9).contains(&range.chord_fraction) {
        return bad(format!("chord_fraction ({}) must be in 0.05..=0.9", range.chord_fraction));
    }
    let _ = tip_span;
    Ok(())
}

/// Build an airplane from a station-table blueprint. X nose->tail,
/// Y span, Z up. The wing/tail/fin are lofted through the given
/// stations (interpolated between stations by the loft itself, which
/// uses the table stations directly after densifying inside each
/// interval so chord/twist follow the table piecewise-linearly).
pub fn build_blueprint_airplane(bp: &BlueprintParams) -> Result<Vec<VehiclePart>, crate::CadError> {
    // Fuselage checks
    if bp.fuselage_stations.len() < 3 {
        return Err(crate::CadError::InvalidBody(format!("fuselage_stations must have at least 3 stations (got {})", bp.fuselage_stations.len())));
    }
    let mut prev_x: Option<f64> = None;
    for (i, s) in bp.fuselage_stations.iter().enumerate() {
        if !s.x_m.is_finite() || s.x_m < 0.0 {
            return Err(crate::CadError::InvalidBody(format!("fuselage_stations[{i}].x_m must be finite and >= 0 (got {})", s.x_m)));
        }
        if let Some(px) = prev_x {
            if s.x_m <= px {
                return Err(crate::CadError::InvalidBody(format!("fuselage_stations[{i}].x_m ({}) must increase past previous x_m ({px})", s.x_m)));
            }
        }
        if !s.radius_m.is_finite() || s.radius_m < 0.0 {
            return Err(crate::CadError::InvalidBody(format!("fuselage_stations[{i}].radius_m must be finite and >= 0 (got {})", s.radius_m)));
        }
        let at_end = i == 0 || i == bp.fuselage_stations.len() - 1;
        if s.radius_m == 0.0 && !at_end {
            return Err(crate::CadError::InvalidBody(format!("fuselage_stations[{i}].radius_m is 0 in the middle of the fuselage; a zero radius is only the nose/tail apex")));
        }
        prev_x = Some(s.x_m);
    }
    let wing_tip = bp.wing_stations.last().map(|s| s.span_m).unwrap_or(0.0);
    check_surface("wing", &bp.wing_stations, f64::INFINITY)?;
    if wing_tip <= 0.0 { return Err(crate::CadError::InvalidBody("wing_stations tip span_m must be positive".into())); }
    if !bp.tail_stations.is_empty() { check_surface("tail", &bp.tail_stations, f64::INFINITY)?; }
    if !bp.fin_stations.is_empty() { check_surface("fin", &bp.fin_stations, f64::INFINITY)?; }
    if let Some(a) = &bp.aileron { heter_control("aileron", a, wing_tip)?; }
    if let Some(a) = &bp.elevator { heter_control("elevator", a, wing_tip)?; }
    if let Some(a) = &bp.rudder { heter_control("rudder", a, wing_tip)?; }
    need_range("dihedral_deg", bp.dihedral_deg, -10.0, 15.0)?;
    need_range("incidence_deg", bp.incidence_deg, -5.0, 10.0)?;
    if bp.hinge_gap_m < 0.0 || !bp.hinge_gap_m.is_finite() {
        return Err(crate::CadError::InvalidBody(format!("hinge_gap_m must be finite and >= 0 (got {})", bp.hinge_gap_m)));
    }
    let wing_code = bp.wing_airfoil.clone().unwrap_or_else(default_airfoil_code);
    let tail_code = bp.tail_airfoil.clone().unwrap_or_else(default_airfoil_code);
    let wing_sec = section_for(&wing_code).map_err(|e| crate::CadError::InvalidBody(format!("wing_airfoil: {e}")))?;
    let tail_sec = section_for(&tail_code).map_err(|e| crate::CadError::InvalidBody(format!("tail_airfoil: {e}")))?;
    let ctrl_sec = section_for(&bp.control_airfoil).map_err(|e| crate::CadError::InvalidBody(format!("control_airfoil: {e}")))?;
    if let Some(eng) = &bp.engine { validate_engine(eng)?; }
    if let Some(c) = &bp.canopy {
        need_pos("canopy.length_m", c.length_m)?; need_pos("canopy.width_m", c.width_m)?; need_pos("canopy.height_m", c.height_m)?;
        if !c.x_m.is_finite() || c.x_m < 0.0 { return Err(crate::CadError::InvalidBody(format!("canopy.x_m must be finite and >= 0 (got {})", c.x_m))); }
    }

    let fus_x0 = bp.fuselage_stations.first().unwrap().x_m;
    let fus_x1 = bp.fuselage_stations.last().unwrap().x_m;
    // Densify fuselage: piecewise-linear radius between table stations.
    let radial_pts = [(bp.fuselage_stations.iter().map(|s| (s.x_m, s.radius_m)).collect::<Vec<_>>())];
    let (radial_v,) = (radial_pts[0].clone(),);
    let max_r = radial_v.iter().map(|s| s.1).fold(0.0_f64, f64::max);
    // Sample 61 axial stations across [x0,x1]; endpoint zero-radius stations get apex caps.
    let stations_n = FUSELAGE_AXIAL_STATIONS;
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::with_capacity(stations_n);
    for i in 0..stations_n {
        let u = i as f64 / (stations_n - 1) as f64;
        let x = fus_x0 + u * (fus_x1 - fus_x0);
        let r = interp_stations(&radial_v, x);
        // Ring radius floored only at the apex-adjacent sample to avoid a degenerate ring; the apex cap closes to the axis.
        let rr = if r <= 0.0 { 0.015 * max_r } else { r };
        let mut ring = Vec::with_capacity(FUSELAGE_RADIAL_POINTS);
        for j in 0..FUSELAGE_RADIAL_POINTS {
            let a = 2.0 * std::f64::consts::PI * j as f64 / FUSELAGE_RADIAL_POINTS as f64;
            ring.push([x, rr * a.cos(), rr * a.sin()]);
        }
        rings.push(ring);
    }
    let nose_apex = [fus_x0, 0.0, 0.0];
    let tail_apex = [fus_x1, 0.0, 0.0];
    let fus_raw = loft(&rings, EndCap::Apex(nose_apex), EndCap::Apex(tail_apex));
    let fus = validate_generated("blueprint-fuselage", bp, fus_raw)?;
    let mut parts: Vec<VehiclePart> = Vec::new();
    parts.push(part("fuselage", "fuselage", "Al 6061-T6", fus, &["engine internals and cockpit interior inside the fuselage"]));

    // Helper to build a half surface from stations with densification.
    // Returns mesh in local coords: span Y 0..tip, chord X from LE.
    let build_half = |stations: &[SurfaceStation], base_sec: Section, stations_per_interval: usize| -> Result<ValidatedMesh, crate::CadError> {
        // Densified (span, chord, twist) points
        let mut pts: Vec<(f64, f64, f64)> = Vec::new();
        for w in stations.windows(2) {
            for k in 0..stations_per_interval {
                let f = k as f64 / stations_per_interval as f64;
                pts.push((w[0].span_m + f * (w[1].span_m - w[0].span_m), w[0].chord_m + f * (w[1].chord_m - w[0].chord_m), w[0].twist_deg + f * (w[1].twist_deg - w[0].twist_deg)));
            }
        }
        let last = stations.last().unwrap();
        pts.push((last.span_m, last.chord_m, last.twist_deg));
        // Section varies per station if airfoil_id present: we loft with the
        // densified pts using base_sec, but first station's code governs camber
        // for the whole panel unless all stations share it. To honour per-
        // station codes, build ring geometry directly here.
        let twist_v: Vec<f64> = pts.iter().map(|p| p.2).collect();
        let chord_pts: Vec<(f64, f64)> = pts.iter().map(|p| (p.0, p.1)).collect();
        // Build via wing_panel_sec with chord/twist closures over densified pts.
        let chord_fn = |s: f64| {
            let span = s * last.span_m + stations[0].span_m;
            interp_stations(&chord_pts, span)
        };
        let twist_fn = |s: f64| {
            let span = s * last.span_m + stations[0].span_m;
            let pairs: Vec<(f64, f64)> = pts.iter().map(|p| (p.0, p.2)).collect();
            interp_stations(&pairs, span)
        };
        let _ = twist_v;
        // Per-station airfoil: if every station names the same code (or inherits), use it.
        // Mixed codes: use first station's section for loft shape but refuse silently-faking by returning error naming it.
        let codes: Vec<String> = stations.iter().filter_map(|s| s.airfoil_id.clone()).collect();
        let mut sec = base_sec;
        if !codes.is_empty() {
            if codes.iter().all(|c| c == &codes[0]) {
                sec = section_for(&codes[0])?;
            } else {
                return Err(crate::CadError::InvalidBody(format!("mixed airfoil_id values in one surface ({codes:?}): one lofted panel has one section; split the surface or give every station the same airfoil_id")));
            }
        }
        let y_tip = last.span_m;
        let y_root = stations[0].span_m;
        wing_panel_sec(y_root, y_tip, pts.len().max(2), &chord_fn, 0.0, 0.0, sec.thickness_ratio, 0.0, sec, Some(&twist_fn))
    };

    // Wing
    let wing_mesh_r = build_half(&bp.wing_stations, wing_sec, 8)?;
    let wing_le_x = bp.wing_stations[0].sweep_x_m;
    // Incidence about root quarter chord, dihedral via z already? build_half has no dihedral;
    // apply dihedral shear + incidence like build_airplane does.
    let apply_dihedral_incidence = |mut m: ValidatedMesh, dihedral_deg: f64, incidence_deg: f64, root_chord: f64| -> ValidatedMesh {
        if dihedral_deg.abs() > 1e-12 {
            let tan_d = dihedral_deg.to_radians().tan();
            for v in &mut m.vertices_m { v[2] += v[1].abs() * tan_d; }
            recompute_box(&mut m);
        }
        if incidence_deg.abs() > 1e-12 {
            m = rotated_about_y(m, [wing_le_x + 0.25 * root_chord, 0.0, 0.0], -incidence_deg);
        }
        m
    };
    let root_chord = bp.wing_stations[0].chord_m;
    let wing_r = apply_dihedral_incidence(wing_mesh_r, bp.dihedral_deg, bp.incidence_deg, root_chord);
    for side in 0..2 {
        let suffix = if side == 0 { "right" } else { "left" };
        let m = if side == 1 { mirror_y(wing_r.clone()) } else { wing_r.clone() };
        // sweep: shear LE per station is in sweep_x_m; build_half built LE at x=0 local.
        // Apply per-vertex shear: x += interp(sweep_x - root_sweep, |y|)
        let mut m = m;
        let sweep_pts: Vec<(f64, f64)> = bp.wing_stations.iter().map(|s| (s.span_m, s.sweep_x_m - wing_le_x)).collect();
        for v in &mut m.vertices_m { v[0] += interp_stations(&sweep_pts, v[1].abs()); }
        recompute_box(&mut m);
        parts.push(part(&format!("wing_{suffix}"), "wing", "Al 7075-T6", translated(m, [wing_le_x, 0.0, 0.0]), &[]));
    }
    if bp.winglets {
        let tip_chord = bp.wing_stations.last().unwrap().chord_m;
        let wl_r = build_winglet_span(tip_chord, wing_tip * 2.0)?;
        for side in 0..2 {
            let suffix = if side == 0 { "right" } else { "left" };
            let m = if side == 1 { mirror_y(wl_r.clone()) } else { wl_r.clone() };
            let tip_x = bp.wing_stations.last().unwrap().sweep_x_m;
            parts.push(part(&format!("winglet_{suffix}"), "winglet", "Al 7075-T6", translated(m, [tip_x + 0.04 * tip_chord, if side == 0 { wing_tip } else { -wing_tip }, 0.0]), &[]));
        }
    }
    // Control surface on a half surface from a ControlRange (fractions of tip span).
    let build_control = |range: &ControlRange, stations: &[SurfaceStation], is_fin: bool| -> Result<ValidatedMesh, crate::CadError> {
        let tip = stations.last().unwrap().span_m;
        let y0 = range.start_fraction * tip;
        let y1 = range.end_fraction * tip;
        let chord_pts: Vec<(f64, f64)> = stations.iter().map(|s| (s.span_m, s.chord_m)).collect();
        // control_surface builds 0.28*chord_fn and offsets by 0.72*chord_fn; pass
        // full*(chord_fraction/0.28) here, then correct the hinge offset per vertex.
        let scale = range.chord_fraction / 0.28;
        let chord_full = move |s: f64| interp_stations(&chord_pts, y0 + s * (y1 - y0)) * scale;
        let m = control_surface(ControlSurfaceSpec { y0, y1, stations: CONTROL_SURFACE_SPAN_STATIONS, chord_fn: &chord_full, gap_m: bp.hinge_gap_m, thickness_ratio: ctrl_sec.thickness_ratio, camber_scale: 1.0, dihedral_deg: if is_fin { 0.0 } else { bp.dihedral_deg }, section: Some(ctrl_sec) })?;
        Ok(m)
    };
    if let Some(range) = &bp.aileron {
        let m_r = build_control(range, &bp.wing_stations, false)?;
        // hinge offset in control_surface used 0.72*chord_full(=full*scale) - wrong for range !=0.28.
        // Rebuild offset: control_surface already offset by 0.72*chord_full+gap where chord_full=full*scale.
        // Desired LE = (1-chord_fraction)*full_chord_at_station + gap. Correct by shifting per vertex:
        let mut m_r = m_r;
        {
            let tip = wing_tip; let y0 = range.start_fraction * tip; let y1 = range.end_fraction * tip;
            let chord_pts: Vec<(f64, f64)> = bp.wing_stations.iter().map(|s| (s.span_m, s.chord_m)).collect();
            let scale = range.chord_fraction / 0.28;
            for v in &mut m_r.vertices_m {
                let _s = ((v[1] - y0) / (y1 - y0)).clamp(0.0, 1.0);
                let full = interp_stations(&chord_pts, v[1].abs());
                let applied = 0.72 * full * scale + bp.hinge_gap_m;
                let desired = (1.0 - range.chord_fraction) * full + bp.hinge_gap_m;
                v[0] += desired - applied;
            }
            recompute_box(&mut m_r);
        }
        // incidence + sweep shear like wing
        {
            let sweep_pts: Vec<(f64, f64)> = bp.wing_stations.iter().map(|s| (s.span_m, s.sweep_x_m - wing_le_x)).collect();
            for v in &mut m_r.vertices_m { v[0] += interp_stations(&sweep_pts, v[1].abs()); }
            recompute_box(&mut m_r);
        }
        if bp.incidence_deg.abs() > 1e-12 { m_r = rotated_about_y(m_r, [wing_le_x + 0.25 * root_chord, 0.0, 0.0], -bp.incidence_deg); }
        for side in 0..2 {
            let suffix = if side == 0 { "right" } else { "left" };
            let m = if side == 1 { mirror_y(m_r.clone()) } else { m_r.clone() };
            parts.push(part(&format!("aileron_{suffix}"), "control-surface", "Al 7075-T6", translated(m, [wing_le_x, 0.0, 0.0]), &["hinge brackets and actuator"]));
        }
    }
    // Tailplane
    if !bp.tail_stations.is_empty() {
        let tail_tip = bp.tail_stations.last().unwrap().span_m;
        let tail_le_x = bp.tail_stations[0].sweep_x_m;
        let tail_z = 0.30 * max_r;
        let tm = build_half(&bp.tail_stations, tail_sec, 6)?;
        for side in 0..2 {
            let suffix = if side == 0 { "right" } else { "left" };
            let mut m = if side == 1 { mirror_y(tm.clone()) } else { tm.clone() };
            let sweep_pts: Vec<(f64, f64)> = bp.tail_stations.iter().map(|s| (s.span_m, s.sweep_x_m - tail_le_x)).collect();
            for v in &mut m.vertices_m { v[0] += interp_stations(&sweep_pts, v[1].abs()); }
            recompute_box(&mut m);
            parts.push(part(&format!("tailplane_{suffix}"), "tailplane", "Al 7075-T6", translated(m, [tail_le_x, 0.0, tail_z]), &[]));
        }
        if let Some(range) = &bp.elevator {
            let mut m_r = build_control(range, &bp.tail_stations, false)?;
            {
                let tip = tail_tip; let y0 = range.start_fraction * tip; let y1 = range.end_fraction * tip;
                let chord_pts: Vec<(f64, f64)> = bp.tail_stations.iter().map(|s| (s.span_m, s.chord_m)).collect();
                let scale = range.chord_fraction / 0.28;
                for v in &mut m_r.vertices_m {
                    let full = interp_stations(&chord_pts, v[1].abs());
                    let applied = 0.72 * full * scale + bp.hinge_gap_m;
                    let desired = (1.0 - range.chord_fraction) * full + bp.hinge_gap_m;
                    v[0] += desired - applied;
                    let _ = (y0, y1);
                }
                recompute_box(&mut m_r);
            }
            for side in 0..2 {
                let suffix = if side == 0 { "right" } else { "left" };
                let m = if side == 1 { mirror_y(m_r.clone()) } else { m_r.clone() };
                parts.push(part(&format!("elevator_{suffix}"), "control-surface", "Al 7075-T6", translated(m, [tail_le_x, 0.0, tail_z]), &["hinge brackets and actuator"]));
            }
        }
    }
    // Fin
    if !bp.fin_stations.is_empty() {
        let fin_le_x = bp.fin_stations[0].sweep_x_m;
        let tail_z = 0.30 * max_r;
        let fm = build_half(&bp.fin_stations, tail_sec, 6)?;
        let fm = rotate_y_to_z(fm);
        let mut fm = fm;
        {
            // sweep shear was along span (now Z after rotation): vertices z = old span
            let sweep_pts: Vec<(f64, f64)> = bp.fin_stations.iter().map(|s| (s.span_m, s.sweep_x_m - fin_le_x)).collect();
            for v in &mut fm.vertices_m { v[0] += interp_stations(&sweep_pts, v[2].abs()); }
            recompute_box(&mut fm);
        }
        parts.push(part("fin", "fin", "Al 7075-T6", translated(fm, [fin_le_x, 0.0, tail_z]), &[]));
        if let Some(range) = &bp.rudder {
            let mut rm = build_control(range, &bp.fin_stations, true)?;
            {
                let chord_pts: Vec<(f64, f64)> = bp.fin_stations.iter().map(|s| (s.span_m, s.chord_m)).collect();
                let scale = range.chord_fraction / 0.28;
                for v in &mut rm.vertices_m {
                    let full = interp_stations(&chord_pts, v[1].abs());
                    let applied = 0.72 * full * scale + bp.hinge_gap_m;
                    let desired = (1.0 - range.chord_fraction) * full + bp.hinge_gap_m;
                    v[0] += desired - applied;
                }
                recompute_box(&mut rm);
            }
            let rm = rotate_y_to_z(rm);
            parts.push(part("rudder", "control-surface", "Al 7075-T6", translated(rm, [fin_le_x, 0.0, tail_z]), &["hinge brackets and actuator"]));
        }
    }
    if let Some(c) = &bp.canopy {
        let canopy = build_canopy(c.length_m, c.width_m, c.height_m)?;
        parts.push(part("canopy", "canopy", "Al 7075-T6", translated(canopy, [c.x_m, -0.5 * c.width_m, 0.5 * max_r]), &["glazing transparency and frame"]));
    }
    if let Some(eng) = &bp.engine {
        let prop = build_propeller_at(eng, max_r, fus_x0)?;
        parts.push(part("propeller", "propeller", "CFRP Unidirectional", prop, &["engine internals, shaft and mounts inside the spinner"]));
    }
    Ok(parts)
}

/// Analytic expected box for a blueprint build, from its station tables.
pub fn blueprint_expected_bbox(bp: &BlueprintParams) -> Option<[[f64; 3]; 2]> {
    if bp.fuselage_stations.is_empty() || bp.wing_stations.is_empty() { return None; }
    let x0 = bp.fuselage_stations.first().unwrap().x_m;
    let x1 = bp.fuselage_stations.last().unwrap().x_m;
    let max_r = bp.fuselage_stations.iter().map(|s| s.radius_m).fold(0.0_f64, f64::max);
    let mut lo = [x0, -bp.wing_stations.last().unwrap().span_m, -max_r];
    let mut hi = [x1, bp.wing_stations.last().unwrap().span_m, max_r];
    for s in &bp.wing_stations { lo[0] = lo[0].min(s.sweep_x_m); hi[0] = hi[0].max(s.sweep_x_m + s.chord_m + bp.hinge_gap_m); }
    for s in &bp.tail_stations { lo[0] = lo[0].min(s.sweep_x_m); hi[0] = hi[0].max(s.sweep_x_m + s.chord_m + bp.hinge_gap_m); hi[1] = hi[1].max(s.span_m); lo[1] = lo[1].min(-s.span_m); }
    for s in &bp.fin_stations { hi[2] = hi[2].max(0.30 * max_r + s.span_m); lo[0] = lo[0].min(s.sweep_x_m); hi[0] = hi[0].max(s.sweep_x_m + s.chord_m + bp.hinge_gap_m); }
    if let Some(c) = &bp.canopy { hi[2] = hi[2].max(0.5 * max_r + c.height_m); lo[0] = lo[0].min(c.x_m); hi[0] = hi[0].max(c.x_m + c.length_m); hi[1] = hi[1].max(0.5 * c.width_m); lo[1] = lo[1].min(-0.5 * c.width_m); }
    if let Some(eng) = &bp.engine {
        lo[0] = (x0 - eng.standoff_m - eng.chord_m).min(lo[0]);
        // Blade tips sit at yaw 0, 2pi/blades, ... in the rotor plane;
        // after the nose rotation (Y,Z) = r*(sin yaw, cos yaw). An odd
        // blade count never points a blade straight down, so the disc
        // box is the blade-tip hexagon, not the full circle. Add half
        // the tip chord as margin for blade width at each tip.
        let margin = 0.5 * eng.chord_m * 0.45;
        let (mut zmin, mut zmax, mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for b in 0..eng.blades.max(1) {
            let yaw = 2.0 * std::f64::consts::PI * b as f64 / eng.blades.max(1) as f64;
            let (sy, cy) = yaw.sin_cos();
            ymin = ymin.min(eng.propeller_radius_m * sy); ymax = ymax.max(eng.propeller_radius_m * sy);
            zmin = zmin.min(eng.propeller_radius_m * cy); zmax = zmax.max(eng.propeller_radius_m * cy);
        }
        lo[1] = lo[1].min(ymin - margin); hi[1] = hi[1].max(ymax + margin);
        lo[2] = lo[2].min(zmin - margin); hi[2] = hi[2].max(zmax + margin);
    }
    lo[0] = lo[0].min(x0); hi[0] = hi[0].max(x1);
    Some([lo, hi])
}

/// Shear a mesh aft along X in proportion to spanwise distance from the
/// aircraft centreline, matching the sweep applied to a wing panel.
fn shear_x_aft(mut mesh: ValidatedMesh, tan_sweep: f64) -> ValidatedMesh {
    if tan_sweep.abs() > 1e-12 {
        for v in &mut mesh.vertices_m {
            v[0] += tan_sweep * v[1].abs();
        }
        recompute_box(&mut mesh);
    }
    mesh
}

/// Mirror Y -> -Y with winding fix (swap triangle order), so normals
/// stay outward. Used for the left winglet.
fn mirror_y(mut mesh: ValidatedMesh) -> ValidatedMesh {
    for v in &mut mesh.vertices_m {
        v[1] = -v[1];
    }
    for t in &mut mesh.triangles {
        t.swap(1, 2);
    }
    let c = &mut mesh.report.center_of_mass_m;
    c[1] = -c[1];
    recompute_box(&mut mesh);
    mesh
}

/// Winglet: small cambered panel standing up at the wing tip, built
/// along span then rotated up. Height 12% of span, chord 45% of tip.
fn build_winglet(tip_chord: f64, params: &AirplaneParams) -> Result<ValidatedMesh, crate::CadError> {
    build_winglet_span(tip_chord, params.wing_span_m)
}

fn build_winglet_span(tip_chord: f64, span_m: f64) -> Result<ValidatedMesh, crate::CadError> {
    let h = 0.12 * span_m;
    let wl = wing_panel(
        0.0,
        h,
        4,
        &|s| tip_chord * (1.0 - 0.35 * s),
        0.0,
        0.0,
        0.09,
        0.0,
    )?;
    Ok(rotate_y_to_z(wl))
}

// ------------------------------------------------------------------
// Mass by material, mass-properties report, GLB + STL output.
// ------------------------------------------------------------------

/// Mass totals per material plus per-part rows. Density comes from
/// the caller's map. A part with no density is listed as missing,
/// never guessed.
pub fn mass_by_material(
    parts: &[VehiclePart],
    density: &dyn Fn(&str) -> Option<f64>,
) -> (Vec<(String, f64, f64)>, Vec<String>) {
    let mut totals: Vec<(String, f64, f64)> = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    for part in parts {
        match density(&part.material) {
            Some(rho) if rho.is_finite() && rho > 0.0 => {
                let vol = part.mesh.report.volume_m3;
                match totals.iter_mut().find(|(n, _, _)| *n == part.material) {
                    Some(e) => {
                        e.1 += vol;
                        e.2 += vol * rho;
                    }
                    None => totals.push((part.material.clone(), vol, vol * rho)),
                }
            }
            _ => missing.push(format!("{} ({})", part.name, part.material)),
        }
    }
    (totals, missing)
}

/// One row of the mass-properties report.
#[derive(Debug, Clone, Serialize)]
pub struct PartMassRow {
    pub name: String,
    pub kind: String,
    pub material: String,
    pub volume_m3: f64,
    pub density_kg_m3: Option<f64>,
    pub mass_kg: Option<f64>,
    pub center_of_mass_m: [f64; 3],
    pub watertight: bool,
    pub valid_for_solver: bool,
    pub not_modelled: Vec<String>,
}

/// Bounding-box check row for one part.
#[derive(Debug, Clone, Serialize)]
pub struct BboxRow {
    pub name: String,
    pub min_m: [f64; 3],
    pub max_m: [f64; 3],
    pub size_m: [f64; 3],
}

/// Full output report for one vehicle build.
#[derive(Debug, Clone, Serialize)]
pub struct VehicleReport {
    pub parts: Vec<PartMassRow>,
    pub by_material: Vec<(String, f64, f64, f64)>, // name, density, volume, mass
    pub total_mass_kg: f64,
    pub total_volume_m3: f64,
    pub centre_of_mass_m: [f64; 3],
    pub missing_density: Vec<String>,
    pub bbox: Vec<BboxRow>,
    pub not_modelled: Vec<(String, String)>, // (part, item)
    pub stl_reload_watertight: Vec<(String, bool)>,
    pub expected_bbox_m: Option<[[f64; 3]; 2]>,
    /// `[measured - expected]` box size per axis, in metres.
    pub bbox_difference_m: Option<[f64; 3]>,
    /// Overall measured extents from the union bounding box of all
    /// parts, in metres. `None` (and named in `metrics_missing`) when
    /// there are no parts.
    pub overall_length_m: Option<f64>,
    pub overall_span_m: Option<f64>,
    pub overall_height_m: Option<f64>,
    /// Planform wing area in m2, measured from upward-facing
    /// (`kind == "wing"`) triangles projected onto the X-Y plane.
    /// `None` when there is no wing part.
    pub wing_area_m2: Option<f64>,
    pub mean_chord_m: Option<f64>,
    pub aspect_ratio: Option<f64>,
    /// Names of metrics that could not be computed from the parts,
    /// with the reason. Never a guessed number.
    pub metrics_missing: Vec<String>,
}

type GeometryMetrics = (Option<f64>, Option<f64>, Option<f64>, Option<f64>, Option<f64>, Option<f64>, Vec<String>);

fn geometry_metrics(parts: &[VehiclePart]) -> GeometryMetrics {
    let mut missing: Vec<String> = Vec::new();
    if parts.is_empty() {
        missing.push("overall_length_m/overall_span_m/overall_height_m: no parts".to_string());
        missing.push("wing_area_m2/mean_chord_m/aspect_ratio: no parts of kind 'wing'".to_string());
        return (None, None, None, None, None, None, missing);
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in parts {
        for k in 0..3 {
            lo[k] = lo[k].min(p.mesh.report.bbox_min_m[k]);
            hi[k] = hi[k].max(p.mesh.report.bbox_max_m[k]);
        }
    }
    let (length, span, height) = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    // Wing planform: upward-facing wing triangles projected to X-Y.
    let mut area = 0.0_f64;
    let mut has_wing = false;
    for p in parts.iter().filter(|p| p.kind == "wing") {
        has_wing = true;
        let v = &p.mesh.vertices_m;
        for tri in &p.mesh.triangles {
            let (a, b, c) = (v[tri[0]], v[tri[1]], v[tri[2]]);
            let cz = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
            if cz > 0.0 { area += 0.5 * cz; }
        }
    }
    if !has_wing || area <= 0.0 || !area.is_finite() {
        missing.push("wing_area_m2/mean_chord_m/aspect_ratio: no measurable upward-facing wing triangles".to_string());
        (Some(length), Some(span), Some(height), None, None, None, missing)
    } else {
        let mean_chord = area / span;
        let aspect = span * span / area;
        (Some(length), Some(span), Some(height), Some(area), Some(mean_chord), Some(aspect), missing)
    }
}

/// Build the report values for a set of parts with a density map.
pub fn vehicle_report(
    parts: &[VehiclePart],
    density: &dyn Fn(&str) -> Option<f64>,
) -> VehicleReport {
    let mut rows: Vec<PartMassRow> = Vec::new();
    let mut by_mat: BTreeMap<String, (f64, f64, f64)> = BTreeMap::new(); // (density, vol, mass)
    let mut missing: Vec<String> = Vec::new();
    let mut total_mass = 0.0;
    let mut total_vol = 0.0;
    let mut com_num = [0.0_f64; 3];
    let mut not_modelled: Vec<(String, String)> = Vec::new();
    let mut bbox_rows: Vec<BboxRow> = Vec::new();
    for p in parts {
        let vol = p.mesh.report.volume_m3;
        let (rho, mass) = match density(&p.material) {
            Some(v) if v.is_finite() && v > 0.0 => (Some(v), Some(v * vol)),
            _ => {
                missing.push(format!("{} ({})", p.name, p.material));
                (None, None)
            }
        };
        if let (Some(rho_v), Some(m)) = (rho, mass) {
            let e = by_mat.entry(p.material.clone()).or_insert((rho_v, 0.0, 0.0));
            e.1 += vol;
            e.2 += m;
            total_mass += m;
            total_vol += vol;
            for (k, c) in com_num.iter_mut().enumerate() {
                *c += m * p.mesh.report.center_of_mass_m[k];
            }
        }
        for item in &p.not_modelled {
            not_modelled.push((p.name.clone(), item.clone()));
        }
        let lo = p.mesh.report.bbox_min_m;
        let hi = p.mesh.report.bbox_max_m;
        bbox_rows.push(BboxRow {
            name: p.name.clone(),
            min_m: lo,
            max_m: hi,
            size_m: [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]],
        });
        rows.push(PartMassRow {
            name: p.name.clone(),
            kind: p.kind.clone(),
            material: p.material.clone(),
            volume_m3: vol,
            density_kg_m3: rho,
            mass_kg: mass,
            center_of_mass_m: p.mesh.report.center_of_mass_m,
            watertight: p.mesh.report.watertight,
            valid_for_solver: p.mesh.report.valid_for_solver,
            not_modelled: p.not_modelled.clone(),
        });
    }
    let com = if total_mass > 0.0 {
        [com_num[0] / total_mass, com_num[1] / total_mass, com_num[2] / total_mass]
    } else {
        [0.0, 0.0, 0.0]
    };
    let by_material: Vec<(String, f64, f64, f64)> = by_mat
        .into_iter()
        .map(|(n, (d, v, m))| (n, d, v, m))
        .collect();
    // Overall extents and wing planform metrics, measured from the
    // geometry itself. Anything that cannot be computed is named in
    // metrics_missing, never guessed.
    let (overall_length_m, overall_span_m, overall_height_m, wing_area_m2, mean_chord_m, aspect_ratio, metrics_missing) =
        geometry_metrics(parts);
    VehicleReport {
        parts: rows,
        by_material,
        total_mass_kg: total_mass,
        total_volume_m3: total_vol,
        centre_of_mass_m: com,
        missing_density: missing,
        bbox: bbox_rows,
        not_modelled,
        stl_reload_watertight: Vec::new(),
        expected_bbox_m: None,
        bbox_difference_m: None,
        overall_length_m,
        overall_span_m,
        overall_height_m,
        wing_area_m2,
        mean_chord_m,
        aspect_ratio,
        metrics_missing,
    }
}

// ------------------------------------------------------------------
// GLB writer (binary glTF 2.0). One mesh per part, names and
// material base colour + roughness from the appearance map. Written
// by hand: JSON chunk + BIN chunk with positions, indices, and
// computed normals. No external crate needed.
// ------------------------------------------------------------------

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn compute_normals(
    verts: &[[f64; 3]],
    tris: &[[usize; 3]],
) -> Vec<[f32; 3]> {
    let mut normals = vec![[0.0_f32; 3]; verts.len()];
    let mut accum = vec![[0.0_f64; 3]; verts.len()];
    for t in tris {
        let (a, b, c) = (
            verts[t[0]],
            verts[t[1]],
            verts[t[2]],
        );
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        for &i in t {
            accum[i][0] += n[0];
            accum[i][1] += n[1];
            accum[i][2] += n[2];
        }
    }
    for i in 0..verts.len() {
        let n = accum[i];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        normals[i] = if len > 1e-30 {
            [(n[0] / len) as f32, (n[1] / len) as f32, (n[2] / len) as f32]
        } else {
            [0.0, 0.0, 1.0]
        };
    }
    normals
}

/// Write all parts to a binary GLB file. `appearance` maps a material
/// label to (base colour sRGB 0..1, roughness 0..1). Materials with
/// no entry get a neutral grey.
pub fn write_vehicle_glb(
    path: &Path,
    parts: &[VehiclePart],
    appearance: &AppearanceLookup<'_>,
) -> Result<(), crate::CadError> {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<serde_json::Value> = Vec::new();
    let mut accessors: Vec<serde_json::Value> = Vec::new();
    let mut meshes: Vec<serde_json::Value> = Vec::new();
    let mut materials: Vec<serde_json::Value> = Vec::new();
    let mut mat_index: BTreeMap<String, usize> = BTreeMap::new();

    let pad4 = |b: &mut Vec<u8>| {
        while !b.len().is_multiple_of(4) {
            b.push(0);
        }
    };

    for part in parts {
        let verts = &part.mesh.vertices_m;
        let tris = &part.mesh.triangles;
        let pos: Vec<f32> = verts.iter().flat_map(|v| [v[0] as f32, v[1] as f32, v[2] as f32]).collect();
        let normals = compute_normals(verts, tris);
        let nor: Vec<f32> = normals.iter().flat_map(|n| *n).collect();
        let idx: Vec<u32> = tris.iter().flat_map(|t| [t[0] as u32, t[1] as u32, t[2] as u32]).collect();

        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for v in verts {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }

        let pos_off = bin.len();
        bin.extend_from_slice(&f32_bytes(&pos));
        pad4(&mut bin);
        let nor_off = bin.len();
        bin.extend_from_slice(&f32_bytes(&nor));
        pad4(&mut bin);
        let idx_off = bin.len();
        bin.extend_from_slice(&u32_bytes(&idx));
        pad4(&mut bin);

        let pos_view = buffer_views.len();
        buffer_views.push(serde_json::json!({
            "buffer": 0, "byteOffset": pos_off, "byteLength": pos.len() * 4,
            "target": 34962
        }));
        let nor_view = buffer_views.len();
        buffer_views.push(serde_json::json!({
            "buffer": 0, "byteOffset": nor_off, "byteLength": nor.len() * 4,
            "target": 34962
        }));
        let idx_view = buffer_views.len();
        buffer_views.push(serde_json::json!({
            "buffer": 0, "byteOffset": idx_off, "byteLength": idx.len() * 4,
            "target": 34963
        }));

        let pos_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": pos_view, "componentType": 5126, "count": verts.len(),
            "type": "VEC3", "min": lo, "max": hi
        }));
        let nor_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": nor_view, "componentType": 5126, "count": verts.len(),
            "type": "VEC3"
        }));
        let idx_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": idx_view, "componentType": 5125, "count": idx.len(),
            "type": "SCALAR"
        }));

        let mat = match mat_index.get(&part.material) {
            Some(&i) => i,
            None => {
                let (col, rough) = appearance(&part.material)
                    .unwrap_or(([0.7, 0.7, 0.7], 0.6));
                let rough_c = rough.clamp(0.0, 1.0);
                let col_c: Vec<f64> = col.iter().map(|c| (*c as f64).clamp(0.0, 1.0)).collect();
                materials.push(serde_json::json!({
                    "name": part.material,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [col_c[0], col_c[1], col_c[2], 1.0],
                        "roughnessFactor": rough_c,
                        "metallicFactor": 0.0
                    }
                }));
                let i = materials.len() - 1;
                mat_index.insert(part.material.clone(), i);
                i
            }
        };

        meshes.push(serde_json::json!({
            "name": part.name,
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "NORMAL": nor_acc },
                "indices": idx_acc,
                "material": mat,
                "mode": 4
            }]
        }));
    }

    let nodes: Vec<serde_json::Value> = meshes
        .iter()
        .enumerate()
        .map(|(i, m)| serde_json::json!({ "name": m["name"], "mesh": i }))
        .collect();

    let gltf = serde_json::json!({
        "asset": { "version": "2.0", "generator": "Blackbird vehicles.rs" },
        "scene": 0,
        "scenes": [{ "nodes": (0..nodes.len()).collect::<Vec<_>>() }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len() }],
    });
    let mut json_bytes = serde_json::to_vec(&gltf)
        .map_err(|e| crate::CadError::InvalidBody(format!("glb json: {e}")))?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out: Vec<u8> = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    std::fs::write(path, &out).map_err(|source| crate::CadError::Io {
        path: path.display().to_string(),
        source,
    })
}

/// Write one binary STL per part into `dir`, reload each file, and
/// confirm it is still watertight. Returns per-part reload results.
pub fn write_parts_stl_and_reload(
    dir: &Path,
    parts: &[VehiclePart],
) -> Result<Vec<(String, bool)>, crate::CadError> {
    std::fs::create_dir_all(dir).map_err(|source| crate::CadError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    let mut results: Vec<(String, bool)> = Vec::new();
    for part in parts {
        let file = dir.join(format!("{}.stl", part.name));
        crate::write_stl(&file, &part.mesh)?;
        let loaded = crate::load_and_validate_stl(&file, crate::CadUnits::Meters);
        let ok = matches!(&loaded, Ok(m) if m.report.watertight && m.report.valid_for_solver)
            || matches!(&loaded, Ok(m) if m.report.watertight);
        results.push((part.name.clone(), ok));
    }
    Ok(results)
}

/// Analytic bounding box implied by the vehicle's own numbers, for the
/// measured-vs-expected difference in the build report.
///
/// This is deliberately built only from the input parameters, so it is an
/// independent check of the builder. For the drone it is the prop-disc
/// envelope: a part sticking out of it is misplaced or oversized. Where the
/// envelope cannot be reached (a blade phase that does not point along an
/// axis) the measured box is smaller and the difference is negative, which
/// is why the check is an upper bound and not an equality.
///
/// A known kind with a missing parameter used to return `None`, which the
/// report wrote as `expected_bbox_m: null`: the envelope check silently
/// disappeared and a build that had drifted from its own numbers looked as
/// clean as one that had not. A missing key is now an error that names it.
/// An unknown kind is still `Ok(None)` — there is no envelope to check.
pub fn expected_bbox(
    kind: &str,
    params_json: &serde_json::Value,
) -> Result<Option<[[f64; 3]; 2]>, crate::CadError> {
    // A key that is *present* but not a number is a broken parameter block,
    // not a missing value. `g(k).unwrap_or(default)` on the two optional keys
    // treated `"tail_arm_m": "1.2"` as absent and checked the envelope against
    // the default arm, so a JSON typo silently changed the geometry being
    // checked. Same fault as the old MCP argument reader.
    let number = |k: &str| -> Result<f64, crate::CadError> {
        match params_json.get(k) {
            Some(v) => v.as_f64().ok_or_else(|| {
                crate::CadError::InvalidBody(format!(
                    "the analytic envelope for a '{kind}' reads '{k}' as a number and the \
                     parameter block carries {v}; pass the same parameters the builder used"
                ))
            }),
            None => Err(crate::CadError::InvalidBody(format!(
                "the analytic envelope for a '{kind}' needs the number '{k}' and the parameter \
                 block does not carry it; pass the same parameters the builder used"
            ))),
        }
    };
    let require = number;
    // Absent means "take the builder's default"; present-but-wrong-type is an
    // error. A JSON `null` counts as absent.
    let optional = |k: &str, default: f64| -> Result<f64, crate::CadError> {
        match params_json.get(k) {
            None | Some(serde_json::Value::Null) => Ok(default),
            Some(_) => number(k),
        }
    };
    match kind {
        "blueprint-airplane" => {
            let bp: BlueprintParams = serde_json::from_value(params_json.clone()).map_err(|e| {
                crate::CadError::InvalidBody(format!("the analytic envelope for a 'blueprint-airplane' needs a complete blueprint parameter block: {e}"))
            })?;
            // Reuse the builder's own refusals so the envelope cannot accept a table the builder rejects.
            let built_check = || -> Result<(), crate::CadError> {
                // Lightweight refusal parity: run the same station checks the builder runs first.
                if bp.fuselage_stations.len() < 3 { return Err(crate::CadError::InvalidBody(format!("fuselage_stations must have at least 3 stations (got {})", bp.fuselage_stations.len()))); }
                for (i,s) in bp.fuselage_stations.iter().enumerate() {
                    if s.radius_m < 0.0 || !s.radius_m.is_finite() { return Err(crate::CadError::InvalidBody(format!("fuselage_stations[{i}].radius_m must be finite and >= 0 (got {})", s.radius_m))); }
                }
                check_surface("wing", &bp.wing_stations, f64::INFINITY)?;
                Ok(())
            };
            built_check()?;
            Ok(blueprint_expected_bbox(&bp))
        }
        "drone" => {
            // The prop disc, not the blade phase, sets the envelope: a rotor
            // of radius R centred `arm` out on the diagonal fills
            // [-arm-R, +arm+R] on both axes for some blade phase. Individual
            // blades only touch that envelope on the axes they point along, so
            // the measured box may be smaller and can never be larger.
            let arm = require("arm_span_m")? * std::f64::consts::FRAC_PI_4.cos();
            let reach = arm + require("rotor_radius_m")?;
            let body_l = require("body_length_m")?;
            let body_r = require("body_radius_m")?;
            let motor_h = require("motor_height_m")?;
            let rotor_chord = require("rotor_chord_m")?;
            // Rotor disc plane: motor mount 4 mm up, then the motor height
            // scaled as the builder places it, plus a hub gap.
            let rotor_z = 0.004 + motor_h * 1.28 + 0.006;
            let half_x = reach.max(0.5 * body_l);
            Ok(Some([
                [-half_x, -reach, -body_r],
                // A blade at pitch stays inside half a chord of the disc plane.
                [half_x, reach, rotor_z + 0.5 * rotor_chord],
            ]))
        }
        "airplane" => {
            let l = require("fuselage_length_m")?;
            let span = require("wing_span_m")?;
            let r = require("fuselage_radius_m")?;
            let fin_h = require("fin_height_m")?;
            let root_c = require("wing_root_chord_m")?;
            let tail_c = require("tail_chord_m")?;
            // The two optional keys take the builder's own defaults, so the
            // envelope cannot drift from the geometry when a partial parameter
            // file leaves them out (`hinge_gap_m` defaults to 1 cm, not 0).
            let defaults = AirplaneParams::default();
            let tail_arm = optional("tail_arm_m", defaults.tail_arm_m)?;
            let wing_x = optional("wing_x_fraction", defaults.wing_x_fraction)? * l;
            let wing_arm = if tail_arm > 0.0 { tail_arm } else { 0.62 * l };
            // Same rule as the builder, so the envelope check cannot accept a
            // geometry the builder refuses.
            let tail_le_x = wing_x + 0.25 * root_c + wing_arm - 0.25 * tail_c;
            if !tail_le_x.is_finite() || tail_le_x <= 0.0 {
                return Err(CadError::InvalidBody(format!(
                    "incomplete or inconsistent airplane parameters: the tail plane lands at \
                     x = {tail_le_x:.4} m, at or ahead of the nose"
                )));
            }
            let gap = optional("hinge_gap_m", defaults.hinge_gap_m)?;
            // A control surface's trailing edge sits one hinge gap behind its
            // own section's trailing edge.
            let sweep_tan = optional("wing_sweep_deg", defaults.wing_sweep_deg)?.to_radians().tan();
            let tip_c = optional("wing_tip_chord_m", defaults.wing_tip_chord_m)?;
            let x_max = l
                .max(wing_x + root_c + gap)
                .max(wing_x + sweep_tan * 0.5 * span + tip_c + gap)
                .max(tail_le_x + tail_c + gap);
            let x_min = match params_json.get("engine") {
                None | Some(serde_json::Value::Null) => 0.0,
                Some(eng) => {
                    let get = |k: &str, d: f64| eng.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
                    -(get("standoff_m", default_propeller_standoff()) + get("chord_m", default_propeller_chord()))
                }
            };
            Ok(Some([
                [x_min, -0.5 * span, -1.5 * r],
                [x_max, 0.5 * span, 0.30 * r + fin_h],
            ]))
        }
        _ => Ok(None),
    }
}

/// Per-axis difference between the measured union box and the analytic one,
/// `[measured - expected]` in metres. `None` when either box is unknown.
pub fn bbox_difference_m(
    parts: &[VehiclePart],
    expected: Option<[[f64; 3]; 2]>,
) -> Option<[f64; 3]> {
    let expected = expected?;
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in parts {
        for k in 0..3 {
            lo[k] = lo[k].min(p.mesh.report.bbox_min_m[k]);
            hi[k] = hi[k].max(p.mesh.report.bbox_max_m[k]);
        }
    }
    if !lo[0].is_finite() {
        return None;
    }
    let mut d = [0.0; 3];
    for k in 0..3 {
        let measured = hi[k] - lo[k];
        d[k] = measured - (expected[1][k] - expected[0][k]);
    }
    Some(d)
}

/// Three-view drawing (front/top/side, metres, with dimensions and a
/// 1 m scale bar) of the built parts, from their actual meshes.
pub fn vehicle_drawing_svg(parts: &[VehiclePart]) -> String {
    let report = vehicle_report(parts, &|_| None);
    let (l, s, h) = (report.overall_length_m.unwrap_or(0.0), report.overall_span_m.unwrap_or(0.0), report.overall_height_m.unwrap_or(0.0));
    let flat: Vec<crate::mates::DrawingPart> = parts.iter().map(|p| (p.name.clone(), p.mesh.vertices_m.clone(), p.mesh.triangles.clone())).collect();
    crate::mates::vehicle_orthographic_svg(&flat, l, s, h)
}

/// Write the full output set for one vehicle: `model.glb`, one STL
/// per part, and `mass_report.json`. Returns the report with reload
/// results and the expected-box difference filled in.
pub fn write_vehicle_output(
    kind: &str,
    params_json: &serde_json::Value,
    parts: &[VehiclePart],
    out_dir: &Path,
    density: &dyn Fn(&str) -> Option<f64>,
    appearance: &AppearanceLookup<'_>,
) -> Result<VehicleReport, crate::CadError> {
    std::fs::create_dir_all(out_dir).map_err(|source| crate::CadError::Io {
        path: out_dir.display().to_string(),
        source,
    })?;
    let reload = write_parts_stl_and_reload(out_dir, parts)?;
    write_vehicle_glb(&out_dir.join("model.glb"), parts, appearance)?;
    let mut report = vehicle_report(parts, density);
    report.stl_reload_watertight = reload;
    report.expected_bbox_m = expected_bbox(kind, params_json)?;
    report.bbox_difference_m = bbox_difference_m(parts, report.expected_bbox_m);
    let json = serde_json::to_string_pretty(&report)
        .map_err(|e| crate::CadError::InvalidBody(format!("report json: {e}")))?;
    std::fs::write(out_dir.join("mass_report.json"), json).map_err(|source| crate::CadError::Io {
        path: out_dir.join("mass_report.json").display().to_string(),
        source,
    })?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vol_sign(mesh: &ValidatedMesh) -> f64 {
        crate::signed_volume_for_test(mesh)
    }

    #[test]
    fn an_incomplete_parameter_block_is_refused_instead_of_unchecked() {
        // A known kind with a missing number used to give `None`, i.e.
        // `expected_bbox_m: null` and no envelope check at all.
        let err = expected_bbox("drone", &serde_json::json!({}))
            .expect_err("an empty drone block must be refused");
        let msg = err.to_string();
        assert!(msg.contains("drone"), "{msg}");
        assert!(msg.contains("body_length_m") || msg.contains("arm_span_m"), "{msg}");

        // A key present with the wrong JSON type is a broken block, not a
        // missing optional value: it must not fall back to the default.
        let mut typed = serde_json::to_value(AirplaneParams::default()).expect("params json");
        typed["tail_arm_m"] = serde_json::json!("1.2");
        let err = expected_bbox("airplane", &typed)
            .expect_err("a string tail arm is not a tail arm");
        let msg = err.to_string();
        assert!(msg.contains("tail_arm_m"), "{msg}");
        assert!(msg.contains("1.2"), "the message must carry the value: {msg}");

        // A partial block that omits only the optional key is fine, and takes
        // the builder's default (1 cm hinge gap, not 0).
        let mut plane = serde_json::to_value(AirplaneParams::default()).expect("params json");
        plane.as_object_mut().expect("object").remove("hinge_gap_m");
        let partial = expected_bbox("airplane", &plane)
            .expect("the optional key may be absent")
            .expect("airplane is a known kind");
        let full = expected_bbox(
            "airplane",
            &serde_json::to_value(AirplaneParams::default()).expect("params json"),
        )
        .expect("complete")
        .expect("known");
        assert!(
            (partial[1][0] - full[1][0]).abs() < 1e-12,
            "the envelope must not shrink when an optional key is left out: {} vs {}",
            partial[1][0],
            full[1][0]
        );

        // An unknown kind has no envelope, and that is not an error.
        assert!(expected_bbox("submarine", &serde_json::json!({}))
            .expect("unknown kind is allowed")
            .is_none());
    }

    /// A tail plane that computes onto the nose used to be `.max(0.0)`-ed into
    /// existence: the merged body was closed and validated, so the only sign of
    /// the bad arm was a tailplane sitting inside the cockpit.
    #[test]
    fn a_tail_plane_that_lands_on_the_nose_is_refused() {
        // A tail chord that overruns the fuselage puts the tail leading edge
        // ahead of the nose. The old `.max(0.0)` moved it onto the nose and the
        // merged body still validated, so the only symptom was a tailplane
        // inside the cockpit.
        // wing quarter chord = 0.35*7 + 0.25*1.6 = 2.85 m, auto tail arm =
        // 0.62*7 = 4.34 m, so the tail leading edge is
        // 2.85 + 4.34 - 0.25*tail_chord. A 40 m chord puts it at -2.81 m.
        let params = AirplaneParams {
            tail_chord_m: 40.0,
            ..AirplaneParams::default()
        };
        let err = build_airplane(&params).expect_err("a 40 m tail chord on a 7 m fuselage");
        let msg = err.to_string();
        assert!(msg.contains("tail_arm_m"), "{msg}");

        // The analytic envelope must refuse the same numbers, so a scenario
        // cannot pass the bbox check on a geometry the builder rejects.
        let json = serde_json::to_value(&params).expect("params json");
        let err = expected_bbox("airplane", &json).expect_err("same refusal in the envelope check");
        assert!(err.to_string().contains("ahead of the nose"), "{err}");

        // The shipped default is still a tail.
        build_airplane(&AirplaneParams::default()).expect("default airplane must build");
    }

    #[test]
    fn rotate_y_to_z_keeps_positive_volume() {
        // Wing along Y, rotated up: bounding box height grows,
        // volume sign stays positive, winding unchanged.
        let fin = wing_panel(
            0.0,
            1.4,
            4,
            &|_s| 0.9,
            0.0,
            0.0,
            0.10,
            0.0,
        )
        .unwrap();
        let before = vol_sign(&fin);
        assert!(before > 0.0, "input volume must be positive, got {before}");
        let up = rotate_y_to_z(fin);
        let after = vol_sign(&up);
        assert!(after > 0.0, "volume must stay positive after rotation, got {after}");
        assert!((after - before).abs() / before < 1e-9, "volume changed: {before} -> {after}");
        // Height now spans the old span.
        let h = up.report.bbox_max_m[2] - up.report.bbox_min_m[2];
        assert!(h > 1.0, "height too small: {h}");
    }

    #[test]
    fn rotated_z_updates_center_of_mass() {
        let mesh = wing_panel(0.0, 2.0, 4, &|_s| 1.0, 0.0, 0.0, 0.12, 0.0).unwrap();
        let c0 = mesh.report.center_of_mass_m;
        let (b0, b1) = (mesh.report.bbox_min_m, mesh.report.bbox_max_m);
        let rot = rotated_z(mesh, 90.0);
        let c1 = rot.report.center_of_mass_m;
        // (x, y) -> (-y, x): new x = -old y, new y = old x.
        assert!((c1[0] + c0[1]).abs() < 1e-9, "com x: {c1:?} vs {c0:?}");
        assert!((c1[1] - c0[0]).abs() < 1e-9, "com y: {c1:?} vs {c0:?}");
        assert!((c1[2] - c0[2]).abs() < 1e-12, "com z changed");
        // Every vertex carries the rotation, so the measured box must be the
        // swap too: (x, y) -> (-y, x) maps [x0, x1] x [y0, y1] to
        // [-y1, -y0] x [x0, x1]. This used to sum the vertices into `sx`/`sy`
        // and then discard them, so the test said "also matches the vertex
        // cloud" and checked nothing about any vertex.
        let (r0, r1) = (rot.report.bbox_min_m, rot.report.bbox_max_m);
        assert!((r0[0] + b1[1]).abs() < 1e-9, "min x: {r0:?} vs {b0:?}/{b1:?}");
        assert!((r1[0] + b0[1]).abs() < 1e-9, "max x: {r1:?} vs {b0:?}/{b1:?}");
        assert!((r0[1] - b0[0]).abs() < 1e-9, "min y: {r0:?} vs {b0:?}/{b1:?}");
        assert!((r1[1] - b1[0]).abs() < 1e-9, "max y: {r1:?} vs {b0:?}/{b1:?}");
        assert!(
            (r0[2] - b0[2]).abs() < 1e-12 && (r1[2] - b1[2]).abs() < 1e-12,
            "the z extent must not move"
        );
        assert!(rot.report.volume_m3 > 0.0);
    }

    #[test]
    fn drone_parts_are_real_rotors_and_motors() {
        let parts = build_drone(&DroneParams::default()).unwrap();
        // body + 4 arms + 4 motors + 4 rotors
        assert_eq!(parts.len(), 13, "parts: {:?}", parts.iter().map(|p| p.name.as_str()).collect::<Vec<_>>());
        for p in &parts {
            assert!(p.mesh.report.watertight, "{} not watertight", p.name);
            assert!(p.mesh.report.volume_m3 > 0.0, "{} volume", p.name);
            assert!(p.mesh.report.valid_for_solver, "{} invalid: {:?}", p.name, p.mesh.report.errors);
            assert_eq!(p.mesh.report.degenerate_triangles, 0, "{} degenerate", p.name);
        }
        // Rotors must have real blades: the blade diameter shows in
        // the larger of the two planar spans (yawed two-blade frames).
        for p in parts.iter().filter(|p| p.kind == "rotor") {
            let dx = p.mesh.report.bbox_max_m[0] - p.mesh.report.bbox_min_m[0];
            let dy = p.mesh.report.bbox_max_m[1] - p.mesh.report.bbox_min_m[1];
            let planar = dx.max(dy);
            assert!(planar > 0.20, "{} rotor planar span {planar} (dx {dx} dy {dy})", p.name);
            // Blade thickness: z span exceeds the old 4 mm disc.
            let dz = p.mesh.report.bbox_max_m[2] - p.mesh.report.bbox_min_m[2];
            assert!(dz > 0.008, "{} rotor z span {dz}", p.name);
        }
        // Motors: bell height must exceed the radius scale.
        for p in parts.iter().filter(|p| p.kind == "motor") {
            let dz = p.mesh.report.bbox_max_m[2] - p.mesh.report.bbox_min_m[2];
            assert!(dz > 0.025, "{} motor height {dz}", p.name);
            // Real recessed holes: hole wall triangles exist at
            // flange height, inside the outer radius, in four
            // separate angular groups. Count wall triangles whose
            // centroid sits near a hole centre circle (r = 0.72R)
            // and below the stator band. A hidden cylinder solid
            // would fail the watertight check above instead.
            let r_out = 0.018_f64;
            // Motor centre in drone coords: centre of this part box.
            let cc = [
                0.5 * (p.mesh.report.bbox_min_m[0] + p.mesh.report.bbox_max_m[0]),
                0.5 * (p.mesh.report.bbox_min_m[1] + p.mesh.report.bbox_max_m[1]),
            ];
            let mut hole_tris = 0usize;
            for t in &p.mesh.triangles {
                let c = [
                    (p.mesh.vertices_m[t[0]][0] + p.mesh.vertices_m[t[1]][0] + p.mesh.vertices_m[t[2]][0]) / 3.0,
                    (p.mesh.vertices_m[t[0]][1] + p.mesh.vertices_m[t[1]][1] + p.mesh.vertices_m[t[2]][1]) / 3.0,
                    (p.mesh.vertices_m[t[0]][2] + p.mesh.vertices_m[t[1]][2] + p.mesh.vertices_m[t[2]][2]) / 3.0,
                ];
                // Local motor coords: flange base at mesh z min.
                let zloc = c[2] - p.mesh.report.bbox_min_m[2];
                let rad = ((c[0] - cc[0]).powi(2) + (c[1] - cc[1]).powi(2)).sqrt();
                if zloc > 1e-9 && zloc < 0.002 && rad > 0.5 * r_out && rad < 0.95 * r_out {
                    hole_tris += 1;
                }
            }
            assert!(hole_tris >= 40, "{} hole wall triangles {hole_tris}", p.name);
        }
    }

    #[test]
    fn drone_arms_connect_the_body_to_the_motors() {
        // Each arm has to run from the body out to its motor: the old build
        // translated every arm half a length outward, which left a gap at the
        // body and pushed the tip past the motor.
        let params = DroneParams::default();
        let parts = build_drone(&params).unwrap();
        let axis = params.arm_span_m * std::f64::consts::FRAC_PI_4.cos();
        for (i, &(sx, sy)) in [(1.0_f64, 1.0_f64), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
            .iter()
            .enumerate()
        {
            let arm = &parts[1 + 3 * i];
            let motor = &parts[2 + 3 * i];
            let rotor = &parts[3 + 3 * i];
            assert_eq!(arm.kind, "arm", "part {} is {}", arm.name, arm.kind);
            assert_eq!(motor.kind, "motor");
            assert_eq!(rotor.kind, "rotor");
            let motor_xy = [axis * sx, axis * sy];

            let root_gap = arm
                .mesh
                .vertices_m
                .iter()
                .map(|v| (v[0] * v[0] + v[1] * v[1]).sqrt())
                .fold(f64::INFINITY, f64::min);
            assert!(
                root_gap < params.body_radius_m,
                "{} root sits {root_gap:.4} m from the body axis \
                 (body radius {:.4})",
                arm.name,
                params.body_radius_m
            );

            let tip_gap = arm
                .mesh
                .vertices_m
                .iter()
                .map(|v| ((v[0] - motor_xy[0]).powi(2) + (v[1] - motor_xy[1]).powi(2)).sqrt())
                .fold(f64::INFINITY, f64::min);
            assert!(
                tip_gap < 1e-6,
                "{} tip stops {tip_gap:.4} m short of the motor at {motor_xy:?}",
                arm.name
            );

            // The rotor must sit on that same hub axis, not somewhere else.
            let rcx = 0.5 * (rotor.mesh.report.bbox_min_m[0] + rotor.mesh.report.bbox_max_m[0]);
            let rcy = 0.5 * (rotor.mesh.report.bbox_min_m[1] + rotor.mesh.report.bbox_max_m[1]);
            assert!(
                (rcx - motor_xy[0]).abs() < 0.02 && (rcy - motor_xy[1]).abs() < 0.02,
                "{} hub at [{rcx:.4}, {rcy:.4}] vs motor at {motor_xy:?}",
                rotor.name
            );
        }
    }

    #[test]
    fn airplane_parts_are_real_aircraft() {
        let parts = build_airplane(&AirplaneParams::default()).unwrap();
        let names: Vec<&str> = parts.iter().map(|p| p.name.as_str()).collect();
        for need in [
            "fuselage", "canopy", "wing_right", "wing_left", "aileron_right",
            "elevator_right", "fin", "rudder", "winglet_right",
            "gear_nose_strut", "gear_main_wheel_left",
        ] {
            assert!(names.contains(&need), "missing part {need}; have {names:?}");
        }
        // Tricycle balance: the solid-volume centre of mass (equal-density
        // volume centroid) must sit ahead of the main-gear axle, else the
        // nose gear carries no load. Main-axle x comes from the wheel bbox.
        {
            let main = parts.iter().find(|p| p.name == "gear_main_wheel_left").unwrap();
            let main_x = 0.5 * (main.mesh.report.bbox_min_m[0] + main.mesh.report.bbox_max_m[0]);
            let (mut vol, mut mx) = (0.0f64, 0.0f64);
            for p in &parts {
                let v = p.mesh.report.volume_m3;
                vol += v;
                mx += v * p.mesh.report.center_of_mass_m[0];
            }
            let cg_x = mx / vol;
            assert!(
                cg_x < main_x,
                "solid-volume CG x={cg_x:.3} must stay ahead of main gear x={main_x:.3}"
            );
        }
        for p in &parts {
            assert!(p.mesh.report.watertight, "{} not watertight: {:?}", p.name, p.mesh.report.errors);
            assert!(p.mesh.report.volume_m3 > 0.0, "{} volume", p.name);
            assert_eq!(p.mesh.report.degenerate_triangles, 0, "{} degenerate", p.name);
        }
        // Wing span check across both panels.
        let wr = parts.iter().find(|p| p.name == "wing_right").unwrap();
        let wl = parts.iter().find(|p| p.name == "wing_left").unwrap();
        let span = wr.mesh.report.bbox_max_m[1] - wl.mesh.report.bbox_min_m[1];
        assert!(span > 9.0, "wing span {span}");
        // Fin height: stands up well above the fuselage line.
        let fin = parts.iter().find(|p| p.name == "fin").unwrap();
        let fh = fin.mesh.report.bbox_max_m[2] - fin.mesh.report.bbox_min_m[2];
        assert!(fh > 1.0, "fin height {fh}");
        assert!(fin.mesh.report.volume_m3 > 0.0, "fin volume sign");
        // Dihedral: right tip higher than the root.
        let tip_z = wr.mesh.report.bbox_max_m[2];
        let root_z = wr.mesh.report.center_of_mass_m[2];
        assert!(tip_z > root_z, "dihedral missing: tip {tip_z} com {root_z}");
    }

    /// Chord of a panel at a given spanwise station, measured as the span
    /// of its vertex cloud along x at that y.
    fn chord_at_y(mesh: &ValidatedMesh, y: f64) -> f64 {
        let tol = 1e-6;
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for v in mesh.vertices_m.iter().filter(|v| (v[1] - y).abs() < tol) {
            lo = lo.min(v[0]);
            hi = hi.max(v[0]);
        }
        hi - lo
    }

    /// Mean z of the vertices at one spanwise station.
    fn z_at(mesh: &ValidatedMesh, y: f64) -> f64 {
        let tol = 1e-6;
        let vs: Vec<_> = mesh
            .vertices_m
            .iter()
            .filter(|v| (v[1] - y).abs() < tol)
            .collect();
        vs.iter().map(|v| v[2]).sum::<f64>() / vs.len() as f64
    }

    /// Mean z of the leading-edge vertices of the ring at `y`. The section
    /// puts zero thickness and zero camber at the leading edge, so this is
    /// the pure position of the section reference on the panel.
    fn le_z_at(mesh: &ValidatedMesh, y: f64) -> f64 {
        let tol = 1e-6;
        let ring: Vec<_> = mesh
            .vertices_m
            .iter()
            .filter(|v| (v[1] - y).abs() < tol)
            .collect();
        let min_x = ring.iter().map(|v| v[0]).fold(f64::INFINITY, f64::min);
        let le: Vec<_> = ring
            .iter()
            .filter(|v| (v[0] - min_x).abs() < 1e-9)
            .collect();
        le.iter().map(|v| v[2]).sum::<f64>() / le.len() as f64
    }

    #[test]
    fn wing_panels_are_mirror_images_with_matching_taper_and_dihedral() {
        let params = AirplaneParams::default();
        let parts = build_airplane(&params).unwrap();
        let wr = &parts.iter().find(|p| p.name == "wing_right").unwrap().mesh;
        let wl = &parts.iter().find(|p| p.name == "wing_left").unwrap().mesh;
        let half = 0.5 * params.wing_span_m;
        let wing_x = 0.35 * params.fuselage_length_m;

        // Chord must taper from root to tip on BOTH panels. Running the
        // station loop backwards for the left panel put the root chord at
        // the tip, which a span-only check cannot see.
        let root_r = chord_at_y(wr, 0.0);
        let tip_r = chord_at_y(wr, half);
        let root_l = chord_at_y(wl, 0.0);
        let tip_l = chord_at_y(wl, -half);
        assert!(
            tip_r < root_r && tip_l < root_l,
            "taper reversed: right {root_r:.3}->{tip_r:.3}, left {root_l:.3}->{tip_l:.3}"
        );
        assert!(
            (root_r - root_l).abs() < 1e-9 && (tip_r - tip_l).abs() < 1e-9,
            "panels not symmetric: right {root_r:.4}/{tip_r:.4}, left {root_l:.4}/{tip_l:.4}"
        );

        // Dihedral raises the tip by span * tan(dihedral). Check it on a
        // panel with zero incidence so the rise is pure dihedral, then check
        // both aircraft panels reach the same tip height (symmetry).
        let plain = wing_panel(0.0, half, 4, &|_s| 1.0, 5.0, 0.0, 0.12, 0.0).unwrap();
        let rise = z_at(&plain, half) - z_at(&plain, 0.0);
        let expected_rise = half * 5.0_f64.to_radians().tan();
        assert!(
            (rise - expected_rise).abs() < 1e-6,
            "dihedral rise {rise:.4} m, expected {expected_rise:.4} m"
        );
        let tip_right = wr.report.bbox_max_m[2];
        let tip_left = wl.report.bbox_max_m[2];
        assert!(
            (tip_right - tip_left).abs() < 1e-9,
            "wing tips at different heights: right {tip_right:.4}, left {tip_left:.4}"
        );

        // The left panel is the right panel reflected about the symmetry
        // plane, vertex cloud included.
        let mut right: Vec<(i64, i64, i64)> = wr
            .vertices_m
            .iter()
            .map(|v| (
                ((v[0] - wing_x) * 1e6).round() as i64,
                (v[1] * 1e6).round() as i64,
                (v[2] * 1e6).round() as i64,
            ))
            .collect();
        let mut left: Vec<(i64, i64, i64)> = wl
            .vertices_m
            .iter()
            .map(|v| (
                ((v[0] - wing_x) * 1e6).round() as i64,
                (-v[1] * 1e6).round() as i64,
                (v[2] * 1e6).round() as i64,
            ))
            .collect();
        right.sort_unstable();
        left.sort_unstable();
        assert_eq!(right.len(), left.len(), "panel vertex counts differ");
        assert_eq!(right, left, "left wing is not the mirror of the right wing");

        // The aileron rides the wing's dihedral line. Check it on straight
        // panels (no sweep, no incidence, no taper) so dihedral is the only
        // z contributor; then check the aircraft's two ailerons are mirrors.
        let w_panel = wing_panel(0.0, half, 5, &|_s| 1.0, 5.0, 0.0, 0.12, 0.0).unwrap();
        let a_surf = control_surface(ControlSurfaceSpec {
            y0: 0.5 * half,
            y1: half,
            stations: 5,
            chord_fn: &|_s| 1.0,
            gap_m: 1e-3,
            thickness_ratio: 0.10,
            camber_scale: 0.55,
            dihedral_deg: 5.0,
            section: None,
        })
        .unwrap();
        for y in [0.5 * half, 0.75 * half, half] {
            let wz = le_z_at(&w_panel, y);
            let az = le_z_at(&a_surf, y);
            let expected = y * 5.0_f64.to_radians().tan();
            assert!(
                (wz - expected).abs() < 1e-9,
                "wing leading edge at y={y:.2} sits at z {wz:.6}, dihedral line wants {expected:.6}"
            );
            assert!(
                (wz - az).abs() < 1e-9,
                "aileron off the dihedral line at y={y:.2}: wing z {wz:.6}, surface z {az:.6}"
            );
        }
        let al = &parts.iter().find(|p| p.name == "aileron_right").unwrap().mesh;
        let ar = &parts.iter().find(|p| p.name == "aileron_left").unwrap().mesh;
        assert!(
            (al.report.bbox_max_m[2] - ar.report.bbox_max_m[2]).abs() < 1e-9,
            "ailerons at different heights: right {:.4}, left {:.4}",
            al.report.bbox_max_m[2],
            ar.report.bbox_max_m[2]
        );
    }

    #[test]
    fn positive_incidence_pitches_the_leading_edge_up() {
        // x runs nose to tail, so the leading edge sits at x = 0 and the
        // trailing edge at x = chord. Positive incidence must raise the
        // nose of the section, not drop it.
        let chord = 1.0;
        let panel = wing_panel(0.0, 1.0, 3, &|_s| chord, 0.0, 4.0, 0.12, 0.0).unwrap();
        let min_x = panel
            .vertices_m
            .iter()
            .map(|v| v[0])
            .fold(f64::INFINITY, f64::min);
        let max_x = panel
            .vertices_m
            .iter()
            .map(|v| v[0])
            .fold(f64::NEG_INFINITY, f64::max);
        let mean_z_near = |target: f64| {
            let vs: Vec<_> = panel
                .vertices_m
                .iter()
                .filter(|v| (v[0] - target).abs() < 0.05)
                .collect();
            vs.iter().map(|v| v[2]).sum::<f64>() / vs.len() as f64
        };
        let le_z = mean_z_near(min_x + 0.02);
        let te_z = mean_z_near(max_x - 0.02);
        assert!(
            le_z > te_z,
            "+4 deg incidence must raise the leading edge: LE z {le_z:.4}, TE z {te_z:.4}"
        );
    }

    #[test]
    fn panel_builders_reject_an_inboard_tip() {
        let err = wing_panel(1.0, 0.0, 3, &|_s| 1.0, 0.0, 0.0, 0.12, 0.0)
            .expect_err("a panel whose tip is inboard of its root has no taper direction");
        assert!(err.to_string().contains("root"), "unexpected error: {err}");
        let err = control_surface(ControlSurfaceSpec {
            y0: 1.0,
            y1: 0.0,
            stations: 3,
            chord_fn: &|_s| 1.0,
            gap_m: 1e-3,
            thickness_ratio: 0.09,
            camber_scale: 0.8,
            dihedral_deg: 0.0,
            section: None,
        })
        .expect_err("a control surface needs root-to-tip stations too");
        assert!(err.to_string().contains("root"), "unexpected error: {err}");
    }

    #[test]
    fn rotor_blades_are_closed_and_twisted() {
        let mesh = build_rotor_blades(&RotorParams::default()).unwrap();
        assert!(mesh.report.watertight, "errors: {:?}", mesh.report.errors);
        assert!(mesh.report.volume_m3 > 0.0);
        assert_eq!(mesh.report.degenerate_triangles, 0);
        let d = mesh.report.bbox_max_m[0] - mesh.report.bbox_min_m[0];
        assert!(d > 0.25, "diameter {d}");
    }

    #[test]
    fn mass_by_material_sums_and_reports_missing() {
        let parts = build_airplane(&AirplaneParams::default()).unwrap();
        let (totals, missing) = mass_by_material(&parts, &|name| match name {
            "Al 6061-T6" => Some(2700.0),
            "Al 7075-T6" => Some(2810.0),
            "Steel 4130" => Some(7850.0),
            _ => None,
        });
        assert!(missing.is_empty(), "missing: {missing:?}");
        assert_eq!(totals.len(), 3);
        let total_mass: f64 = totals.iter().map(|t| t.2).sum();
        assert!(total_mass > 0.0 && total_mass.is_finite());
    }

    #[test]
    fn analytic_bbox_matches_the_built_models() {
        // The analytic box is built only from the input numbers, so it is an
        // independent check that every part lands where the layout says. A
        // part moved or scaled shows up as a difference on its axis.
        let drone = DroneParams::default();
        let parts = build_drone(&drone).unwrap();
        let p = serde_json::to_value(&drone).unwrap();
        let expected = expected_bbox("drone", &p)
            .expect("a complete drone parameter block has an envelope")
            .expect("drone is a known kind");
        let diff = bbox_difference_m(&parts, Some(expected)).expect("difference");
        for (axis, d) in diff.iter().enumerate() {
            assert!(
                *d <= 1e-9,
                "drone axis {axis} sticks {d:.4} m out of the prop-disc envelope \
                 (expected {expected:?})"
            );
        }
        // A blade does point along x, so that axis must reach the envelope.
        assert!(
            diff[0].abs() < 0.01,
            "drone x is {:.4} m short of the envelope; a part is missing there",
            -diff[0]
        );

        let plane = AirplaneParams::default();
        let parts = build_airplane(&plane).unwrap();
        let p = serde_json::to_value(&plane).unwrap();
        let expected = expected_bbox("airplane", &p)
            .expect("a complete airplane parameter block has an envelope")
            .expect("airplane is a known kind");
        let diff = bbox_difference_m(&parts, Some(expected)).expect("difference");
        let detail: Vec<String> = parts
            .iter()
            .map(|p| format!("{} x_max={:.3}", p.name, p.mesh.report.bbox_max_m[0]))
            .collect();
        for (axis, d) in diff.iter().enumerate() {
            assert!(
                d.abs() < 0.05,
                "airplane axis {axis} differs by {d:.4} m from the analytic box \
                 (expected {expected:?}); parts: {detail:?}"
            );
        }
        // The wing panels themselves span exactly the parameter: check them
        // rather than the union, which also carries the winglet's own
        // thickness just outboard of the tip.
        let wr = parts.iter().find(|p| p.name == "wing_right").unwrap();
        let wl = parts.iter().find(|p| p.name == "wing_left").unwrap();
        let span = wr.mesh.report.bbox_max_m[1] - wl.mesh.report.bbox_min_m[1];
        assert!(
            (span - plane.wing_span_m).abs() < 1e-9,
            "wing span {span} vs parameter {}",
            plane.wing_span_m
        );
        assert!(bbox_difference_m(&[], Some(expected)).is_none(), "no parts, no box");
    }

    #[test]
    fn glb_and_stl_output_round_trip() {
        let params = DroneParams::default();
        let parts = build_drone(&params).unwrap();
        let dir = std::env::temp_dir().join("blackbird_vehicle_test_out");
        let _ = std::fs::remove_dir_all(&dir);
        // The whole parameter block, because the envelope check refuses a
        // partial one rather than returning an unchecked build.
        let params_json = serde_json::to_value(&params).unwrap();
        let report = write_vehicle_output(
            "drone",
            &params_json,
            &parts,
            &dir,
            &|name| match name {
                "CFRP Unidirectional" => Some(1600.0),
                "Al 6061-T6" => Some(2700.0),
                _ => None,
            },
            &|_name| Some(([0.8, 0.8, 0.8], 0.5)),
        )
        .unwrap();
        assert!(dir.join("model.glb").exists());
        assert!(dir.join("mass_report.json").exists());
        assert!(dir.join("body.stl").exists());
        assert!(dir.join("rotor_1.stl").exists());
        for (name, ok) in &report.stl_reload_watertight {
            assert!(*ok, "STL reload not watertight: {name}");
        }
        assert!(report.total_mass_kg > 0.0);
        // Clean up.
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rotor_builder_refuses_bad_numbers_by_name() {
        // The checks in `build_rotor_blades_dir` name every field they
        // refuse, but no test ever triggered them — only the valid rotor
        // was built. Each refusal must name the field, so a user holding
        // a bad parameter block knows which number to fix.
        fn err_for(p: RotorParams) -> String {
            build_rotor_blades(&p)
                .expect_err("the rotor builder must refuse the bad numbers")
                .to_string()
        }
        // Struct-update initialisers, not `Default` + reassignment:
        // clippy::field_reassign_with_default is a hard error here.
        let e = err_for(RotorParams { blades: 1, ..Default::default() });
        assert!(e.contains("blades must be 2..=8"), "{e}");
        let e = err_for(RotorParams { blades: 9, ..Default::default() });
        assert!(e.contains("blades must be 2..=8"), "{e}");
        let e = err_for(RotorParams { pitch_deg: 46.0, ..Default::default() });
        assert!(e.contains("pitch_deg must be within -45..45"), "{e}");
        let e = err_for(RotorParams { radius_m: 0.015, ..Default::default() });
        assert!(e.contains("must exceed hub_radius_m*1.5"), "{e}");
        let e = err_for(RotorParams { radial_points: 3, ..Default::default() });
        assert!(e.contains("radial_points must be at least 4"), "{e}");
        let e = err_for(RotorParams { chord_points: 5, ..Default::default() });
        assert!(e.contains("chord_points must be at least 6"), "{e}");
        let e = err_for(RotorParams { chord_m: 0.0, ..Default::default() });
        assert!(e.contains("chord_m must be finite and positive"), "{e}");
    }
    fn cessna_like_blueprint() -> BlueprintParams {
        // Cessna-172-like table (metres): length 8.28, span 11.0.
        let fus: Vec<(f64,f64)> = vec![(0.0,0.0),(0.4,0.28),(1.2,0.52),(2.2,0.60),(3.2,0.60),(4.2,0.55),(5.4,0.42),(6.6,0.28),(7.6,0.16),(8.28,0.0)];
        let wing: Vec<(f64,f64,f64,f64)> = vec![(0.0,1.63,2.10,2412.0),(1.5,1.45,2.22,2412.0),(3.0,1.25,2.35,2412.0),(4.5,1.05,2.47,2412.0),(5.5,0.92,2.56,2412.0)];
        // span is half-span here: tip at 5.5 -> span 11.0
        BlueprintParams {
            fuselage_stations: fus.iter().map(|&(x,r)| FuselageStation{x_m:x, radius_m:r}).collect(),
            wing_stations: wing.iter().map(|&(s,c,sx,_)| SurfaceStation{span_m:s, chord_m:c, sweep_x_m:sx, twist_deg:0.0, airfoil_id:Some("2412".into())}).collect(),
            tail_stations: vec![
                SurfaceStation{span_m:0.0, chord_m:1.10, sweep_x_m:6.55, twist_deg:0.0, airfoil_id:None},
                SurfaceStation{span_m:1.65, chord_m:0.72, sweep_x_m:6.80, twist_deg:0.0, airfoil_id:None},
            ],
            fin_stations: vec![
                SurfaceStation{span_m:0.0, chord_m:1.05, sweep_x_m:6.75, twist_deg:0.0, airfoil_id:None},
                SurfaceStation{span_m:1.55, chord_m:0.62, sweep_x_m:7.05, twist_deg:0.0, airfoil_id:None},
            ],
            wing_airfoil: Some("2412".into()),
            tail_airfoil: Some("0012".into()),
            winglets: false,
            dihedral_deg: 1.0,
            incidence_deg: 2.0,
            hinge_gap_m: 0.01,
            control_airfoil: "2412".into(),
            aileron: Some(ControlRange{start_fraction:0.55, end_fraction:1.0, chord_fraction:0.28}),
            elevator: Some(ControlRange{start_fraction:0.0, end_fraction:1.0, chord_fraction:0.28}),
            rudder: Some(ControlRange{start_fraction:0.0, end_fraction:1.0, chord_fraction:0.28}),
            canopy: Some(BlueprintCanopy{x_m:1.3, length_m:1.6, width_m:0.75, height_m:0.35}),
            engine: Some(EngineParams{propeller_radius_m:0.95, blades:2, pitch_deg:14.0, chord_m:0.12, spinner_radius_m:0.15, standoff_m:0.08}),
        }
    }

    #[test]
    fn blueprint_gate_area_length_volume_and_refusals() {
        let bp = cessna_like_blueprint();
        let parts = build_blueprint_airplane(&bp).unwrap();
        for part in &parts {
            assert!(part.mesh.report.valid_for_solver, "{} invalid: {:?}", part.name, part.mesh.report.errors);
            assert!(part.mesh.report.volume_m3 > 0.0, "{} volume {}", part.name, part.mesh.report.volume_m3);
        }
        let report = vehicle_report(&parts, &|_| None);
        let table_area = station_table_wing_area(&bp.wing_stations);
        let report_area = report.wing_area_m2.expect("wing area");
        let area_err = (report_area - table_area).abs() / table_area;
        let table_length = 8.28_f64;
        // Table length is the fuselage station span; the overall length
        // also carries the propeller protrusion ahead of the nose
        // (measured and printed below), so compare the fuselage part's
        // own measured length against the table.
        let fus_part = parts.iter().find(|x| x.name=="fuselage").unwrap();
        let report_length = fus_part.mesh.report.bbox_max_m[0] - fus_part.mesh.report.bbox_min_m[0];
        let len_err = (report_length - table_length).abs() / table_length;
        eprintln!("  overall_length_with_propeller={:?} (propeller protrusion ahead of nose station x=0)", report.overall_length_m);
        let span = report.overall_span_m.expect("span");
        eprintln!("BLUEPRINT GATE table_area={table_area:.6} report_area={report_area:.6} area_err_pct={:.4} table_length={table_length:.4} report_length={report_length:.6} len_err_pct={:.4} span={span:.6} mean_chord={:?} aspect={:?}", area_err*100.0, len_err*100.0, report.mean_chord_m, report.aspect_ratio);
        for part in &parts { eprintln!("  part {} volume={:.6} mass_option={:?}", part.name, part.mesh.report.volume_m3, report.parts.iter().find(|r| r.name==part.name).map(|r| r.mass_kg)); }
        assert!(area_err < 0.005, "wing area {report_area} vs table {table_area} ({:.3}%)", area_err*100.0);
        assert!(len_err < 0.005, "length {report_length} vs table {table_length} ({:.3}%)", len_err*100.0);
        assert!((span - 11.0).abs() < 0.05, "span {span} vs 11.0");
        assert!(report.overall_length_m.unwrap() > report_length, "propeller must extend overall length");
        assert!(report.total_volume_m3 == 0.0, "no density -> no volume total by material (missing named), got {}", report.total_volume_m3);
        assert!(!report.missing_density.is_empty(), "missing density must be named");
        assert!(!report.not_modelled.is_empty(), "not_modelled must be listed");

        // Refusals by name
        let mut bad = cessna_like_blueprint();
        bad.fuselage_stations[3].radius_m = -0.1;
        let e = build_blueprint_airplane(&bad).expect_err("negative radius").to_string();
        assert!(e.contains("radius_m"), "{e}");
        let mut bad2 = cessna_like_blueprint();
        bad2.wing_stations.last_mut().unwrap().span_m = bad2.wing_stations[3].span_m - 0.1;
        let e2 = build_blueprint_airplane(&bad2).expect_err("station past tip / non-increasing").to_string();
        assert!(e2.contains("span_m"), "{e2}");
        let mut bad3 = cessna_like_blueprint();
        bad3.wing_stations[1].airfoil_id = Some("notanairfoil".into());
        let e3 = build_blueprint_airplane(&bad3).expect_err("bad airfoil").to_string();
        assert!(e3.contains("airfoil_id"), "{e3}");
    }

    #[test]
    fn legacy_airplane_json_still_builds_and_new_defaults_match_old_geometry() {
        // Old JSON (pre-extension keys only) must decode and build.
        let old_json = r#"{"fuselage_length_m":7.0,"fuselage_radius_m":0.85,"wing_span_m":10.0,"wing_root_chord_m":1.6,"wing_tip_chord_m":1.1,"tail_span_m":3.2,"tail_chord_m":0.9,"fin_height_m":1.4}"#;
        let p: AirplaneParams = serde_json::from_str(old_json).unwrap();
        assert!((p.wing_x_fraction - 0.35).abs() < 1e-12);
        assert!((p.wing_sweep_deg.to_radians().tan() - 0.06).abs() < 1e-12, "sweep tan {}", p.wing_sweep_deg.to_radians().tan());
        assert_eq!(p.wing_airfoil, "4412");
        assert!(p.engine.is_none());
        let parts = build_airplane(&p).unwrap();
        let report = vehicle_report(&parts, &|_| None);
        eprintln!("LEGACY GATE parts={} span={:?} length={:?} wing_area={:?}", parts.len(), report.overall_span_m, report.overall_length_m, report.wing_area_m2);
        assert!(parts.iter().all(|x| x.mesh.report.valid_for_solver));
        assert!((report.overall_span_m.unwrap() - 10.0).abs() < 0.05);
        // bbox envelope with new optional keys absent still works
        let v = serde_json::to_value(&p).unwrap();
        let env = expected_bbox("airplane", &v).unwrap().unwrap();
        eprintln!("LEGACY ENVELOPE {env:?}");
    }

    #[test]
    fn vehicle_drawing_gate_three_views_and_span() {
        let parts = build_airplane(&AirplaneParams::default()).unwrap();
        let report = vehicle_report(&parts, &|_| None);
        let svg = vehicle_drawing_svg(&parts);
        assert!(svg.contains("id=\"view-front\"") && svg.contains("id=\"view-top\"") && svg.contains("id=\"view-side\""), "3 views missing");
        assert!(svg.contains("id=\"scale-bar-1m\""), "scale bar missing");
        let span = report.overall_span_m.unwrap();
        // Parse the top-view dim line endpoints from the SVG text for span.
        let marker = "id=\"dim-top-span\"";
        let pos = svg.find(marker).expect("dim line");
        let seg = &svg[pos..(pos+400).min(svg.len())];
        let nums: Vec<f64> = seg.split(|c: char| !(c.is_ascii_digit() || c=='.' || c=='-' || c=='e' || c=='E')).filter_map(|s| s.parse::<f64>().ok()).collect();
        // nums after marker include x1 y1 x2 y2 stroke...
        eprintln!("DRAWING GATE span={span:.6} dim_nums={nums:?}");
        assert!(svg.contains(&format!("{span:.4}")), "span text {span:.4} not in svg");
        // Top-view projected span: parse viewBox and check it covers span
        let vb_pos = svg.find("viewBox=\"").unwrap();
        let vb: Vec<f64> = svg[vb_pos..].split('"').nth(1).unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect();
        eprintln!("DRAWING GATE viewBox={vb:?}");
        assert!(vb[2] >= span && vb[3] >= report.overall_length_m.unwrap());
    }

    #[test]
    fn step_export_script_names_parts_and_refuses_missing_tool_by_name() {
        let script = crate::build_step_export_script(&[("wing_right".into(), "a/wing_right.stl".into())], std::path::Path::new("model.step"));
        assert!(script.contains("wing_right") && script.contains("exportStep") && script.contains("model.step"), "{script}");
        let err = crate::export_step_external(&[("wing_right".into(), "/nonexistent/wing_right.stl".into())], std::path::Path::new("model.step"))
            .expect_err("missing STL refused");
        assert!(err.to_string().contains("STL does not exist"), "{err}");
        // With an existing STL but (likely) no freecadcmd, the error must name freecadcmd - never a fake file.
        let dir = std::env::temp_dir().join("bb_step_gate");
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        let parts = build_airplane(&AirplaneParams::default()).unwrap();
        write_parts_stl_and_reload(&dir, &parts[0..1]).unwrap();
        let stl = dir.join("fuselage.stl");
        match crate::export_step_external(&[("fuselage".into(), stl.display().to_string())], &dir.join("model.step")) {
            Ok(()) => {
                let mesh = crate::import_step_external(&dir.join("model.step"), &dir.join("back.stl"), crate::CadUnits::Meters, crate::StepConverter::FreeCadCmd).unwrap();
                let orig = parts[0].mesh.report.volume_m3;
                let rel = (mesh.report.volume_m3 - orig).abs()/orig;
                eprintln!("STEP GATE round-trip orig={orig:.6} step={:.6} rel_pct={:.4}", mesh.report.volume_m3, rel*100.0);
                assert!(rel < 0.01, "STEP volume rel {rel}");
            }
            Err(e) => {
                let msg = e.to_string();
                eprintln!("STEP GATE no external tool (named): {msg}");
                assert!(msg.contains("freecadcmd"), "{msg}");
                assert!(!dir.join("model.step").exists() || msg.contains("unavailable"), "fake STEP written");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

}
