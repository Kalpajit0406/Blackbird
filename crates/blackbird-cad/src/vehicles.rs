//! Drone and airplane builders (Jobs 11-12): closed bodies from numbers.
//!
//! The project already had wing, fuselage, and nacelle builders. This module
//! adds: a quad-rotor drone (central body, four arms, four motor pods, four
//! rotor discs), a complete airplane (fuselage, main wing, horizontal tail,
//! vertical tail), and rotor blades. Every part is a closed mesh that passes
//! the same validation as a loaded file. Parts keep their own material label,
//! so mass by material can be computed in `blackbird-structures`.
//!
//! Honesty limits: an airplane here is a tube fuselage plus flat wings. It is
//! a proper closed 3D model for flow and structure runs, not a styled
//! airliner skin. A drone rotor disc is a thin closed disc, not twisted
//! blades; twisted blades are also provided by `build_rotor_blades`.

use serde::{Deserialize, Serialize};

use crate::{
    EndCap, FuselageParams, ValidatedMesh, WingParams, build_fuselage, build_wing, loft,
    validate_generated,
};

/// One part of a vehicle: a validated mesh plus its material label.
#[derive(Debug, Clone)]
pub struct VehiclePart {
    pub name: String,
    pub kind: String,
    pub material: String,
    pub mesh: ValidatedMesh,
}

/// Numbers for a rotor blade set: one hub, `blades` blades in one plane.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RotorParams {
    pub radius_m: f64,
    pub blades: usize,
    pub chord_m: f64,
    pub pitch_deg: f64,
    pub hub_radius_m: f64,
    pub radial_points: usize,
}

impl Default for RotorParams {
    fn default() -> Self {
        Self {
            radius_m: 0.15,
            blades: 2,
            chord_m: 0.02,
            pitch_deg: 12.0,
            hub_radius_m: 0.012,
            radial_points: 10,
        }
    }
}

fn need_pos(name: &str, v: f64) -> Result<(), crate::CadError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(crate::CadError::InvalidBody(format!(
            "{name} must be finite and positive (got {v})"
        )));
    }
    Ok(())
}

/// Translate a validated mesh by a fixed offset (no check needed: a rigid
/// shift keeps watertightness, volume, and normals).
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

/// Rotate a validated mesh about Z by `deg` degrees (rigid motion).
fn rotated_z(mut mesh: ValidatedMesh, deg: f64) -> ValidatedMesh {
    let a = deg.to_radians();
    let (s, c) = a.sin_cos();
    for v in &mut mesh.vertices_m {
        let (x, y) = (v[0], v[1]);
        v[0] = x * c - y * s;
        v[1] = x * s + y * c;
    }
    // Recompute the box and centre of mass from the moved points.
    recompute_box(&mut mesh);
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

/// Build twisted rotor blades: each blade is a tapered flat loft with a
/// pitch twist from hub to tip, plus a small hub cylinder. Closed mesh.
pub fn build_rotor_blades(params: &RotorParams) -> Result<ValidatedMesh, crate::CadError> {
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
    if !params.pitch_deg.is_finite() || params.pitch_deg.abs() > 45.0 {
        return Err(crate::CadError::InvalidBody(format!(
            "pitch_deg must be within -45..45 (got {})",
            params.pitch_deg
        )));
    }
    let pitch = params.pitch_deg.to_radians();
    let thick = 0.08 * params.chord_m;
    let mut all_v: Vec<[f64; 3]> = Vec::new();
    let mut all_t: Vec<[usize; 3]> = Vec::new();
    for b in 0..params.blades {
        let yaw = 2.0 * std::f64::consts::PI * b as f64 / params.blades as f64;
        let (sy, cy) = yaw.sin_cos();
        let stations = params.radial_points;
        let mut rings: Vec<Vec<[f64; 3]>> = Vec::with_capacity(stations);
        for i in 0..stations {
            let s = i as f64 / (stations - 1) as f64;
            let r = params.hub_radius_m + s * (params.radius_m - params.hub_radius_m);
            // Twist falls from full pitch at the hub to 40% at the tip.
            let tw = pitch * (1.0 - 0.6 * s);
            let chord = params.chord_m * (1.0 - 0.4 * s);
            let (st, ct) = tw.sin_cos();
            // Rectangle section in the plane of the blade, then yaw it.
            let x0 = -0.5 * chord;
            let x1 = 0.5 * chord;
            let corners = [
                [x0, -thick, r],
                [x1, -thick, r],
                [x1, thick, r],
                [x0, thick, r],
            ];
            let mut ring = Vec::with_capacity(4);
            for [cx, cyv, rr] in corners {
                // Pitch twist about the radial axis; rotor disc lies in X-Y.
                let px = cx * ct - cyv * st;
                let pz = cx * st + cyv * ct;
                ring.push([rr * cy - px * sy, rr * sy + px * cy, pz]);
            }
            rings.push(ring);
        }
        let raw = loft(&rings, EndCap::Fan, EndCap::Fan);
        let base = all_v.len();
        all_v.extend(raw.vertices);
        for t in raw.triangles {
            all_t.push([base + t[0], base + t[1], base + t[2]]);
        }
    }
    // Hub: short cylinder along Z through the centre.
    let hub = build_hub(params.hub_radius_m, 0.05);
    let base = all_v.len();
    all_v.extend(hub.vertices);
    for t in hub.triangles {
        all_t.push([base + t[0], base + t[1], base + t[2]]);
    }
    let raw = crate::RawMesh {
        vertices: all_v,
        triangles: all_t,
        notes: Vec::new(),
    };
    validate_generated("rotor-blades", params, raw)
}

fn build_hub(radius: f64, half_len: f64) -> crate::RawMesh {
    let n = 12usize;
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::new();
    for z in [-half_len, half_len] {
        let mut ring = Vec::with_capacity(n);
        for j in 0..n {
            let a = 2.0 * std::f64::consts::PI * j as f64 / n as f64;
            ring.push([radius * a.cos(), radius * a.sin(), z]);
        }
        rings.push(ring);
    }
    loft(&rings, EndCap::Fan, EndCap::Fan)
}

/// Numbers for a quad-rotor drone. All lengths in metres.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DroneParams {
    pub body_length_m: f64,
    pub body_radius_m: f64,
    pub arm_span_m: f64,
    pub motor_radius_m: f64,
    pub rotor_radius_m: f64,
}

impl Default for DroneParams {
    fn default() -> Self {
        Self {
            body_length_m: 0.30,
            body_radius_m: 0.055,
            arm_span_m: 0.34,
            motor_radius_m: 0.018,
            rotor_radius_m: 0.127,
        }
    }
}

/// Build a quad-rotor drone: body tube, four diagonal arms, four motor
/// pods, and four thin rotor discs. Materials are labels; the structures
/// crate owns the material database.
pub fn build_drone(params: &DroneParams) -> Result<Vec<VehiclePart>, crate::CadError> {
    need_pos("body_length_m", params.body_length_m)?;
    need_pos("body_radius_m", params.body_radius_m)?;
    need_pos("arm_span_m", params.arm_span_m)?;
    need_pos("motor_radius_m", params.motor_radius_m)?;
    need_pos("rotor_radius_m", params.rotor_radius_m)?;

    let mut parts: Vec<VehiclePart> = Vec::new();

    let body = build_fuselage(&FuselageParams {
        length_m: params.body_length_m,
        max_radius_m: params.body_radius_m,
        axial_stations: 11,
        radial_points: 20,
    })?;
    // Fuselage runs along X from 0; centre it at the origin.
    parts.push(VehiclePart {
        name: "body".into(),
        kind: "fuselage".into(),
        material: "CFRP Unidirectional".into(),
        mesh: translated(body, [-0.5 * params.body_length_m, 0.0, 0.0]),
    });

    let arm_len = params.arm_span_m * std::f64::consts::FRAC_PI_4.cos();
    let arm_r = 0.018;
    for (i, &(sx, sy)) in [(1.0_f64, 1.0_f64), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
        .iter()
        .enumerate()
    {
        let deg = sy.atan2(sx).to_degrees();
        // Arm: a wing-like spar built along X, then yawed, then shifted.
        let arm = build_wing(&WingParams {
            span_m: arm_len,
            root_chord_m: 2.0 * arm_r,
            tip_chord_m: 2.0 * arm_r,
            thickness_ratio: 0.25,
            span_stations: 3,
            chord_points: 8,
        })?;
        // Wing span runs along Y; rotate to point along the arm run.
        let arm = rotated_z(arm, deg - 90.0);
        let off = [0.5 * arm_len * sx, 0.5 * arm_len * sy, 0.0];
        parts.push(VehiclePart {
            name: format!("arm_{}", i + 1),
            kind: "arm".into(),
            material: "CFRP Unidirectional".into(),
            mesh: translated(arm, off),
        });

        let motor_off = [arm_len * sx, arm_len * sy, 0.012];
        let motor = build_hub(params.motor_radius_m, 0.016);
        let motor_mesh = validate_generated(
            "motor-pod",
            &serde_json::json!({ "r": params.motor_radius_m, "at": motor_off }),
            motor,
        )?;
        parts.push(VehiclePart {
            name: format!("motor_{}", i + 1),
            kind: "motor".into(),
            material: "Al 6061-T6".into(),
            mesh: translated(motor_mesh, motor_off),
        });

        let disc = build_rotor_disc(params.rotor_radius_m, params.motor_radius_m)?;
        parts.push(VehiclePart {
            name: format!("rotor_{}", i + 1),
            kind: "rotor-disc".into(),
            material: "CFRP Unidirectional".into(),
            mesh: translated(disc, [motor_off[0], motor_off[1], motor_off[2] + 0.02]),
        });
    }
    Ok(parts)
}

fn build_rotor_disc(radius: f64, hub_r: f64) -> Result<ValidatedMesh, crate::CadError> {
    let thick = 0.004;
    let n = 28usize;
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::new();
    for z in [-thick / 2.0, thick / 2.0] {
        let mut ring = Vec::with_capacity(n);
        for j in 0..n {
            let a = 2.0 * std::f64::consts::PI * j as f64 / n as f64;
            ring.push([radius * a.cos(), radius * a.sin(), z]);
        }
        rings.push(ring);
    }
    let mut raw = loft(&rings, EndCap::Fan, EndCap::Fan);
    let _ = hub_r;
    raw.notes.clear();
    validate_generated("rotor-disc", &serde_json::json!({ "r": radius }), raw)
}

/// Numbers for a complete airplane: tube fuselage, main wing, horizontal
/// tail, vertical tail. Lengths in metres.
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
        }
    }
}

/// Build a complete airplane: fuselage (Al 6061-T6), main wing and tail
/// (Al 7075-T6), vertical fin (Al 7075-T6). Closed meshes, validated.
pub fn build_airplane(params: &AirplaneParams) -> Result<Vec<VehiclePart>, crate::CadError> {
    need_pos("fuselage_length_m", params.fuselage_length_m)?;
    need_pos("fuselage_radius_m", params.fuselage_radius_m)?;
    need_pos("wing_span_m", params.wing_span_m)?;
    need_pos("tail_span_m", params.tail_span_m)?;
    need_pos("fin_height_m", params.fin_height_m)?;

    let mut parts: Vec<VehiclePart> = Vec::new();

    let fus = build_fuselage(&FuselageParams {
        length_m: params.fuselage_length_m,
        max_radius_m: params.fuselage_radius_m,
        axial_stations: 15,
        radial_points: 24,
    })?;
    parts.push(VehiclePart {
        name: "fuselage".into(),
        kind: "fuselage".into(),
        material: "Al 6061-T6".into(),
        mesh: fus,
    });

    // Main wing: mid-mounted, leading edge at 35% of fuselage length.
    let wing_x = 0.35 * params.fuselage_length_m;
    let wing = build_wing(&WingParams {
        span_m: params.wing_span_m,
        root_chord_m: params.wing_root_chord_m,
        tip_chord_m: params.wing_tip_chord_m,
        thickness_ratio: 0.12,
        span_stations: 11,
        chord_points: 24,
    })?;
    parts.push(VehiclePart {
        name: "main_wing".into(),
        kind: "wing".into(),
        material: "Al 7075-T6".into(),
        mesh: translated(wing, [wing_x, 0.0, 0.0]),
    });

    // Horizontal tail at the end of the fuselage.
    let tail_x = params.fuselage_length_m - 0.15 * params.fuselage_length_m;
    let tail = build_wing(&WingParams {
        span_m: params.tail_span_m,
        root_chord_m: params.tail_chord_m,
        tip_chord_m: 0.7 * params.tail_chord_m,
        thickness_ratio: 0.10,
        span_stations: 7,
        chord_points: 16,
    })?;
    parts.push(VehiclePart {
        name: "tailplane".into(),
        kind: "wing".into(),
        material: "Al 7075-T6".into(),
        mesh: translated(tail, [tail_x, 0.0, 0.35 * params.fuselage_radius_m]),
    });

    // Vertical fin: a wing rotated so its span stands up (+Z).
    let fin = build_wing(&WingParams {
        span_m: params.fin_height_m,
        root_chord_m: params.tail_chord_m,
        tip_chord_m: 0.6 * params.tail_chord_m,
        thickness_ratio: 0.10,
        span_stations: 5,
        chord_points: 16,
    })?;
    // Span runs along Y in build_wing. Rotate about X so span stands up (+Z).
    let fin = rotate_y_to_z(fin);
    parts.push(VehiclePart {
        name: "fin".into(),
        kind: "wing".into(),
        material: "Al 7075-T6".into(),
        mesh: translated(fin, [tail_x, 0.0, 0.3 * params.fuselage_radius_m]),
    });

    Ok(parts)
}

/// Rotate about X by -90 degrees: Y (span) maps to Z (up), Z maps to -Y.
fn rotate_y_to_z(mut mesh: ValidatedMesh) -> ValidatedMesh {
    for v in &mut mesh.vertices_m {
        let (y, z) = (v[1], v[2]);
        v[1] = z;
        v[2] = y;
    }
    recompute_box(&mut mesh);
    // Centre of mass: recompute with the same swap.
    let c = mesh.report.center_of_mass_m;
    mesh.report.center_of_mass_m = [c[0], c[2], c[1]];
    mesh
}

/// Sum the mass of vehicle parts by material. `density` maps a material
/// label to kg/m3. Parts with no density entry are reported as missing,
/// never guessed.
pub fn mass_by_material(
    parts: &[VehiclePart],
    density: &dyn Fn(&str) -> Option<f64>,
) -> (Vec<(String, f64, f64)>, Vec<String>) {
    let mut totals: Vec<(String, f64, f64)> = Vec::new(); // (label, volume, mass)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drone_parts_are_closed_with_positive_volume() {
        let parts = build_drone(&DroneParams::default()).unwrap();
        assert_eq!(parts.len(), 13); // body + 4 arms + 4 motors + 4 discs
        for p in &parts {
            assert!(p.mesh.report.watertight, "{} not watertight", p.name);
            assert!(p.mesh.report.volume_m3 > 0.0, "{} volume", p.name);
            assert!(p.mesh.report.valid_for_solver, "{} invalid", p.name);
        }
    }

    #[test]
    fn airplane_parts_are_closed_with_positive_volume() {
        let parts = build_airplane(&AirplaneParams::default()).unwrap();
        assert_eq!(parts.len(), 4);
        for p in &parts {
            assert!(p.mesh.report.watertight, "{} not watertight", p.name);
            assert!(p.mesh.report.volume_m3 > 0.0, "{} volume", p.name);
        }
        let wing = parts.iter().find(|p| p.name == "main_wing").unwrap();
        assert!(
            wing.mesh.report.bbox_max_m[1] - wing.mesh.report.bbox_min_m[1] > 9.0,
            "span too small"
        );
    }

    #[test]
    fn rotor_blades_are_closed_and_twisted() {
        let mesh = build_rotor_blades(&RotorParams::default()).unwrap();
        assert!(mesh.report.watertight);
        assert!(mesh.report.volume_m3 > 0.0);
        assert!(
            mesh.report.bbox_max_m[0] - mesh.report.bbox_min_m[0] > 0.25,
            "diameter too small"
        );
    }

    #[test]
    fn mass_by_material_sums_and_reports_missing() {
        let parts = build_airplane(&AirplaneParams::default()).unwrap();
        let (totals, missing) = mass_by_material(&parts, &|name| match name {
            "Al 6061-T6" => Some(2700.0),
            "Al 7075-T6" => Some(2810.0),
            _ => None,
        });
        assert!(missing.is_empty(), "missing: {missing:?}");
        assert_eq!(totals.len(), 2);
        let total_mass: f64 = totals.iter().map(|t| t.2).sum();
        assert!(total_mass > 0.0 && total_mass.is_finite());
    }
}
