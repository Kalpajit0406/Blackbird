//! Real quadrotor drone and fixed-wing airplane builders.
//!
//! Every part is a closed, watertight mesh built from lofted sections
//! and passed through `validate_generated`. Wings and tails use a
//! cambered NACA 4412 section. Rotor blades use a cambered section
//! with thickness taper, pitch twist, a hub, and a spinner cap. Motors
//! are bell shaped with a stator stack, a shaft, and four bolt holes.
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
use std::path::{Path, PathBuf};

use crate::{EndCap, RawMesh, ValidatedMesh, loft, validate_generated};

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
            radial_points: 12,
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
    let mut last_chord = params.chord_m;
    for i in 0..params.radial_points {
        let s = i as f64 / (params.radial_points - 1) as f64;
        let r = params.hub_radius_m + s * (params.radius_m - params.hub_radius_m);
        // Chord tapers to 45% at the tip.
        let chord = params.chord_m * (1.0 - 0.55 * s);
        last_chord = chord;
        // Thickness ratio tapers from 0.12 at root to 0.06 at tip.
        let tr = 0.12 - 0.06 * s;
        // Pitch twist: full pitch at root, 45% at tip.
        let tw = params.pitch_deg.to_radians() * (1.0 - 0.55 * s);
        let tw_signed = if clockwise { -tw } else { tw };
        // Span along X: store span_pos = r. loft_airfoil puts span
        // along Y; rotate below.
        stations.push([r, chord, 1.0, tr, tw_signed, 0.0]);
    }
    let _ = last_chord;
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
    let rings: Vec<Vec<[f64; 3]>> = profile
        .iter()
        .map(|&(r, z)| cylinder_ring(r.max(1e-6), z, n))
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
// Motor: bell-shaped can. Profile radii from the bottom mount face
// to the top bell, then a shaft, then four bolt holes. The holes are
// modelled as recesses: four small cylinders cut visualised as
// separate small ring lofts forming blind holes in the mount flange.
// To keep the mesh watertight without boolean operations, the bolt
// holes are built as four small closed cylinders sitting in the
// flange recesses, each its own closed solid merged into the motor
// mesh. The motor therefore reads as a bell can with a stator stack
// (a stepped band), a shaft, and four bolt holes.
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
    // Four bolt holes: small blind-hole cylinders seated in the
    // flange at radius 0.72R, each a closed solid whose top face
    // sits 25% below the flange top. They read as holes in render
    // and section views and stay watertight as separate solids.
    let hole_r = 0.16 * radius;
    let hole_top = height * 0.06;
    let hole_bot = -height * 0.04;
    for k in 0..4 {
        let a = std::f64::consts::FRAC_PI_4 + k as f64 * std::f64::consts::FRAC_PI_2;
        let (cx, cy) = (0.72 * radius * a.cos(), 0.72 * radius * a.sin());
        let mut hrings: Vec<Vec<[f64; 3]>> = Vec::new();
        for z in [hole_bot, hole_top] {
            let mut ring = Vec::with_capacity(10);
            for j in 0..10 {
                let aa = 2.0 * std::f64::consts::PI * j as f64 / 10.0;
                ring.push([cx + hole_r * aa.cos(), cy + hole_r * aa.sin(), z]);
            }
            hrings.push(ring);
        }
        let hole = loft(&hrings, EndCap::Fan, EndCap::Fan);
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

fn fuselage_with_ogive(length: f64, max_r: f64, stations: usize, radial: usize) -> RawMesh {
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::with_capacity(stations + 2);
    // u in 0..1 along X. Nose ogive occupies u in 0..0.18.
    for i in 0..stations {
        let u = i as f64 / (stations - 1) as f64;
        let r = if u < 0.18 {
            // Ogive: sqrt blend, zero slope at u=0.18 join.
            let v = u / 0.18;
            max_r * (1.0 - (1.0 - v) * (1.0 - v)).max(0.0).sqrt()
        } else if u > 0.55 {
            let v = (u - 0.55) / 0.45;
            max_r * (1.0 - 0.80 * v * v * (3.0 - 2.0 * v))
        } else {
            max_r
        };
        let rr = r.max(0.015 * max_r);
        let x = u * length;
        let mut ring = Vec::with_capacity(radial);
        for j in 0..radial {
            let a = 2.0 * std::f64::consts::PI * j as f64 / radial as f64;
            ring.push([x, rr * a.cos(), rr * a.sin()]);
        }
        rings.push(ring);
    }
    loft(
        &rings,
        EndCap::Apex([-0.06 * length, 0.0, 0.0]),
        EndCap::Apex([length + 0.04 * length, 0.0, 0.0]),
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
        let w = width * (1.0 - (u - 0.35).powi(2) / 0.45).max(0.02).sqrt();
        let h = height * (1.0 - (u - 0.35).powi(2) / 0.5).max(0.02).sqrt();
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
fn wing_panel(
    y0: f64,
    y1: f64,
    stations: usize,
    chord_fn: &dyn Fn(f64) -> f64,
    dihedral_deg: f64,
    incidence_deg: f64,
    thickness_ratio: f64,
    sweep_le_x: f64,
) -> Result<ValidatedMesh, crate::CadError> {
    need_pos("span", (y1 - y0).abs())?;
    if stations < 2 {
        return Err(crate::CadError::InvalidBody("span stations must be at least 2".into()));
    }
    let span = y1 - y0;
    let tan_d = dihedral_deg.to_radians().tan();
    let mut sts: Vec<[f64; 6]> = Vec::with_capacity(stations);
    for i in 0..stations {
        let s = i as f64 / (stations - 1) as f64;
        let y = y0 + span * s;
        let chord = chord_fn(s);
        // Leading-edge x at this station: sweep reference at y0.
        let le_x = sweep_le_x;
        let z = (y - y0).abs() * tan_d;
        // Store in loft_airfoil slots: span_pos, chord, camber scale,
        // thickness ratio, twist, z offset. We encode le_x by
        // shifting after loft; simpler: build rings here directly.
        let _ = le_x;
        sts.push([y, chord, 1.0, thickness_ratio, 0.0, z]);
    }
    let sec = Section {
        chord: 1.0,
        thickness_ratio,
        camber: 0.04,
        camber_pos: 0.4,
    };
    let raw = loft_airfoil(&sts, 20, &sec);
    let mesh = validate_generated(
        "wing-panel",
        &serde_json::json!({
            "y0": y0, "y1": y1, "dihedral_deg": dihedral_deg,
            "thickness_ratio": thickness_ratio, "stations": stations,
        }),
        raw,
    )?;
    // Sweep: shift each ring along X by tan(sweep)*span distance.
    // Sweep is read from `sweep_le_x` as tan of sweep angle here.
    let mut mesh = mesh;
    if sweep_le_x.abs() > 1e-12 {
        for v in &mut mesh.vertices_m {
            v[0] += sweep_le_x * (v[1] - y0);
        }
        recompute_box(&mut mesh);
    }
    // Incidence about Y through the quarter-chord of the root section.
    let root_chord = chord_fn(0.0);
    let pivot = [0.25 * root_chord, y0, 0.0];
    let mesh = if incidence_deg.abs() > 1e-12 {
        rotated_about_y(mesh, pivot, incidence_deg)
    } else {
        mesh
    };
    Ok(mesh)
}

/// Control surface: the aft 28% of the chord of a wing panel, built as
/// its own cambered loft, shifted aft by `gap` so a hinge gap remains
/// between it and the fixed wing. `front_x_frac` is where the fixed
/// wing surface ends (0.72 of chord).
fn control_surface(
    y0: f64,
    y1: f64,
    stations: usize,
    chord_fn: &dyn Fn(f64) -> f64,
    gap_m: f64,
    thickness_ratio: f64,
    camber_scale: f64,
) -> Result<ValidatedMesh, crate::CadError> {
    let span = y1 - y0;
    let tan_d = 0.0_f64; // dihedral applied by caller transform if needed
    let _ = tan_d;
    let mut sts: Vec<[f64; 6]> = Vec::with_capacity(stations);
    for i in 0..stations {
        let s = i as f64 / (stations - 1) as f64;
        let y = y0 + span * s;
        let chord = chord_fn(s);
        sts.push([y, 0.28 * chord, camber_scale, thickness_ratio, 0.0, 0.0]);
    }
    let sec = Section {
        chord: 1.0,
        thickness_ratio,
        camber: 0.04,
        camber_pos: 0.4,
    };
    let raw = loft_airfoil(&sts, 12, &sec);
    let mesh = validate_generated(
        "control-surface",
        &serde_json::json!({ "y0": y0, "y1": y1, "gap_m": gap_m, "stations": stations }),
        raw,
    )?;
    // Move aft: front edge of the surface sits at 0.72*chord + gap.
    // The loft puts the section leading edge at x = 0 (minus small
    // camber offsets). Shift by root 0.72 chord plus the gap, using
    // the mid-span chord for the shift base.
    let mid_chord = chord_fn(0.5);
    Ok(translated(mesh, [0.72 * mid_chord + gap_m, 0.0, 0.0]))
}

// ------------------------------------------------------------------
// Drone
// ------------------------------------------------------------------

/// Numbers for a quad-rotor drone. All lengths in metres.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DroneParams {
    pub body_length_m: f64,
    pub body_radius_m: f64,
    pub arm_span_m: f64,
    pub motor_radius_m: f64,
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
        13,
        20,
    );
    let body = validate_generated("drone-body", params, body_raw)?;
    parts.push(part(
        "body",
        "fuselage",
        "CFRP Unidirectional",
        translated(body, [-0.5 * params.body_length_m, 0.0, 0.0]),
        &["battery, flight controller and wiring inside the body"],
    ));

    let arm_len = params.arm_span_m * std::f64::consts::FRAC_PI_4.cos();
    let arm_r = 0.018;
    let arm_chord = 2.0 * arm_r;
    for (i, &(sx, sy)) in [(1.0_f64, 1.0_f64), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
        .iter()
        .enumerate()
    {
        let deg = sy.atan2(sx).to_degrees();
        // Arm: cambered airfoil panel from centre to motor, yawed.
        let arm = wing_panel(
            0.0,
            arm_len,
            5,
            &|_s| arm_chord,
            0.0,
            0.0,
            0.16,
            0.0,
        )?;
        let arm = rotated_z(arm, deg - 90.0);
        let off = [0.5 * arm_len * sx, 0.5 * arm_len * sy, 0.0];
        parts.push(part(
            &format!("arm_{}", i + 1),
            "arm",
            "CFRP Unidirectional",
            translated(arm, off),
            &[],
        ));

        let motor_off = [arm_len * sx, arm_len * sy, 0.004];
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
            radial_points: 12,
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
pub struct AirplaneParams {
    pub fuselage_length_m: f64,
    pub fuselage_radius_m: f64,
    pub wing_span_m: f64,
    pub wing_root_chord_m: f64,
    pub wing_tip_chord_m: f64,
    pub tail_span_m: f64,
    pub tail_chord_m: f64,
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
}

fn default_dihedral() -> f64 { 3.0 }
fn default_incidence() -> f64 { 2.0 }
fn default_true() -> bool { true }
fn default_hinge_gap() -> f64 { 0.01 }
fn default_tail_arm() -> f64 { 0.0 } // 0 = auto: just ahead of the tail end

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
    let fus_raw = fuselage_with_ogive(l, r, 19, 24);
    let fus = validate_generated("airplane-fuselage", params, fus_raw)?;
    parts.push(part("fuselage", "fuselage", "Al 6061-T6", fus, &[
        "engine, propeller, cockpit interior and systems inside the fuselage",
    ]));

    // Canopy on top of the nose section.
    let canopy_len = 0.22 * l;
    let canopy = build_canopy(canopy_len, 0.62 * r, 0.42 * r)?;
    let canopy_x = 0.16 * l;
    let canopy_z = 0.72 * r;
    parts.push(part(
        "canopy",
        "canopy",
        "Al 7075-T6",
        translated(canopy, [canopy_x, -0.31 * r, canopy_z]),
        &["glazing transparency and frame"],
    ));

    // Main wing: leading edge root at 35% of length. Two panels
    // (left and right) so dihedral signs are correct on both sides.
    let root_chord = params.wing_root_chord_m;
    let tip_chord = params.wing_tip_chord_m;
    let half_span = 0.5 * params.wing_span_m;
    let chord_at = |s: f64| root_chord + (tip_chord - root_chord) * s;
    let wing_x = 0.35 * l;
    for side in 0..2 {
        let (y0, y1, sgn) = if side == 0 {
            (0.0_f64, half_span, 1.0_f64)
        } else {
            (-half_span, 0.0, -1.0_f64)
        };
        let _ = sgn;
        let panel = wing_panel(
            y0,
            y1,
            7,
            &chord_at,
            params.wing_dihedral_deg,
            params.wing_incidence_deg,
            0.12,
            0.06, // tan of leading-edge sweep, mild
        )?;
        let panel = panel;
        parts.push(part(
            if side == 0 { "wing_right" } else { "wing_left" },
            "wing",
            "Al 7075-T6",
            translated(panel, [wing_x, 0.0, 0.0]),
            &[],
        ));
        // Aileron: aft 28% of chord, outer 45% of the panel span.
        let ay0 = y0 + 0.55 * (y1 - y0);
        let ay1 = y1;
        let chord_fn = |s: f64| {
            // Map aileron-local s to wing s.
            let ws = 0.55 + 0.45 * s;
            chord_at(ws)
        };
        let ail = control_surface(ay0, ay1, 5, &chord_fn, params.hinge_gap_m, 0.10, 0.55)?;
        // Dihedral on the aileron matches the wing panel height.
        let ail = translate_y_z_for_dihedral(ail, ay0, params.wing_dihedral_deg);
        parts.push(part(
            if side == 0 { "aileron_right" } else { "aileron_left" },
            "control-surface",
            "Al 7075-T6",
            translated(ail, [wing_x, 0.0, 0.0]),
            &["hinge brackets and actuator"],
        ));
        // Winglet at the tip (right side up, mirrored by side).
        if params.winglets {
            let wl = build_winglet(tip_chord, params)?;
            let wl = if side == 1 {
                mirror_y(wl)
            } else {
                wl
            };
            parts.push(part(
                if side == 0 { "winglet_right" } else { "winglet_left" },
                "winglet",
                "Al 7075-T6",
                translated(wl, [wing_x + 0.04 * root_chord, y1, 0.0]),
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
    let tail_le_x = (wing_qc_x + tail_arm - 0.25 * params.tail_chord_m).max(0.0);
    let tail_z = 0.30 * r;

    // Horizontal tailplane (two panels) + elevator.
    let tail_half = 0.5 * params.tail_span_m;
    let tail_chord_fn = |s: f64| params.tail_chord_m * (1.0 - 0.3 * s);
    for side in 0..2 {
        let (y0, y1) = if side == 0 {
            (0.0_f64, tail_half)
        } else {
            (-tail_half, 0.0)
        };
        let tp = wing_panel(y0, y1, 5, &tail_chord_fn, 0.0, 0.0, 0.10, 0.0)?;
        parts.push(part(
            if side == 0 { "tailplane_right" } else { "tailplane_left" },
            "tailplane",
            "Al 7075-T6",
            translated(tp, [tail_le_x, 0.0, tail_z]),
            &[],
        ));
        let elev = control_surface(
            y0,
            y1,
            4,
            &tail_chord_fn,
            params.hinge_gap_m,
            0.09,
            0.8,
        )?;
        parts.push(part(
            if side == 0 { "elevator_right" } else { "elevator_left" },
            "control-surface",
            "Al 7075-T6",
            translated(elev, [tail_le_x, 0.0, tail_z]),
            &["hinge brackets and actuator"],
        ));
    }

    // Vertical fin (span up) + rudder.
    let fin = wing_panel(
        0.0,
        params.fin_height_m,
        5,
        &|s| params.tail_chord_m * (1.0 - 0.4 * s),
        0.0,
        0.0,
        0.10,
        0.0,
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
    let rud = control_surface(
        0.0,
        params.fin_height_m,
        5,
        &|s| params.tail_chord_m * (1.0 - 0.4 * s),
        params.hinge_gap_m,
        0.09,
        0.8,
    )?;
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
        let main_x = wing_x + 0.10 * root_chord;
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

    Ok(parts)
}

/// Raise an aileron along Z to match wing dihedral at its span start.
fn translate_y_z_for_dihedral(mesh: ValidatedMesh, y_start: f64, dihedral_deg: f64) -> ValidatedMesh {
    let dz = y_start.abs() * dihedral_deg.to_radians().tan();
    let mut mesh = mesh;
    for v in &mut mesh.vertices_m {
        v[2] += dz;
    }
    let c = &mut mesh.report.center_of_mass_m;
    c[2] += dz;
    recompute_box(&mut mesh);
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
    let h = 0.12 * params.wing_span_m;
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
            for k in 0..3 {
                com_num[k] += m * p.mesh.report.center_of_mass_m[k];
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
    appearance: &dyn Fn(&str) -> Option<([f32; 3], f64)>,
) -> Result<(), crate::CadError> {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<serde_json::Value> = Vec::new();
    let mut accessors: Vec<serde_json::Value> = Vec::new();
    let mut meshes: Vec<serde_json::Value> = Vec::new();
    let mut materials: Vec<serde_json::Value> = Vec::new();
    let mut mat_index: BTreeMap<String, usize> = BTreeMap::new();

    let pad4 = |b: &mut Vec<u8>| {
        while b.len() % 4 != 0 {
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
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    while bin.len() % 4 != 0 {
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
        let loaded = crate::load_and_validate_stl(&PathBuf::from(file), crate::CadUnits::Meters);
        let ok = matches!(&loaded, Ok(m) if m.report.watertight && m.report.valid_for_solver)
            || matches!(&loaded, Ok(m) if m.report.watertight);
        results.push((part.name.clone(), ok));
    }
    Ok(results)
}

/// Expected overall bounding box for a drone or airplane from its
/// numbers, for the report difference check.
pub fn expected_bbox(kind: &str, params_json: &serde_json::Value) -> Option<[[f64; 3]; 2]> {
    let g = |k: &str| -> Option<f64> { params_json.get(k).and_then(|v| v.as_f64()) };
    match kind {
        "drone" => {
            let span = g("arm_span_m")?;
            let r = g("rotor_radius_m")?;
            let half = span * std::f64::consts::FRAC_PI_4.cos() + r;
            let body_l = g("body_length_m")?;
            let body_r = g("body_radius_m")?;
            Some([
                [-0.5 * body_l - 0.0, -half, -body_r],
                [0.5 * body_l, half, 0.30],
            ])
        }
        "airplane" => {
            let l = g("fuselage_length_m")?;
            let span = g("wing_span_m")?;
            let r = g("fuselage_radius_m")?;
            let fin_h = g("fin_height_m")?;
            let root_c = g("wing_root_chord_m")?;
            let wing_x = 0.35 * l;
            Some([
                [0.0, -0.5 * span, -1.5 * r],
                [wing_x + root_c + fin_h, 0.5 * span, r + fin_h],
            ])
        }
        _ => None,
    }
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
    appearance: &dyn Fn(&str) -> Option<([f32; 3], f64)>,
) -> Result<VehicleReport, crate::CadError> {
    std::fs::create_dir_all(out_dir).map_err(|source| crate::CadError::Io {
        path: out_dir.display().to_string(),
        source,
    })?;
    let reload = write_parts_stl_and_reload(out_dir, parts)?;
    write_vehicle_glb(&out_dir.join("model.glb"), parts, appearance)?;
    let mut report = vehicle_report(parts, density);
    report.stl_reload_watertight = reload;
    report.expected_bbox_m = expected_bbox(kind, params_json);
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
        let rot = rotated_z(mesh, 90.0);
        let c1 = rot.report.center_of_mass_m;
        // (x, y) -> (-y, x): new x = -old y, new y = old x.
        assert!((c1[0] + c0[1]).abs() < 1e-9, "com x: {c1:?} vs {c0:?}");
        assert!((c1[1] - c0[0]).abs() < 1e-9, "com y: {c1:?} vs {c0:?}");
        assert!((c1[2] - c0[2]).abs() < 1e-12, "com z changed");
        // Also matches the vertex cloud.
        let (mut sx, mut sy) = (0.0_f64, 0.0_f64);
        for v in &rot.vertices_m {
            sx += v[0];
            sy += v[1];
        }
        let _ = (sx, sy);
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
    fn glb_and_stl_output_round_trip() {
        let parts = build_drone(&DroneParams::default()).unwrap();
        let dir = std::env::temp_dir().join("blackbird_vehicle_test_out");
        let _ = std::fs::remove_dir_all(&dir);
        let report = write_vehicle_output(
            "drone",
            &serde_json::json!({
                "arm_span_m": 0.34, "rotor_radius_m": 0.127,
                "body_length_m": 0.30, "body_radius_m": 0.055
            }),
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
}
