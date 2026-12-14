use crate::{
    build_fuselage, build_nacelle, build_wing, loft, validate_generated, write_stl, CadError,
    EndCap, FuselageParams, NacelleParams, ValidatedMesh, WingParams,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::f64::consts::PI;
use std::path::Path;

/// One built component in the report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AircraftComponentReport {
    /// Component name as given in the assembly.
    pub name: String,
    /// Component kind: "wing", "fuselage", "nacelle", or "engine".
    pub kind: String,
    /// Material label recorded in the assembly, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<String>,
    /// File name written into out_dir, e.g. "main_wing.stl".
    pub mesh_file: String,
    /// File name written into out_dir, e.g. "main_wing.validation.json".
    pub validation_file: String,
    /// Volume from the validation report, in cubic metres.
    pub volume_m3: f64,
    /// "body" for wing/fuselage/nacelle, "housing" for a jet engine,
    /// "housing+actuator-disk" for a propeller engine.
    pub representation: String,
    /// Present only for propeller engines: the thin actuator-disk mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actuator_disk: Option<ActuatorDiskReport>,
    /// Placement the assembly declared for this component, when it declared
    /// one (engines do): the housing centre in aircraft coords
    /// `[x_fwd, y_span, z_up]`, origin at the wing root quarter-chord
    /// (see `ComponentParams::Engine::position` in blackbird-core).
    /// The written housing mesh is in its own local frame (inlet ring
    /// at local x = 0, back face at local x = housing length, axis
    /// along local x), so placing it means landing the local point
    /// `(length/2, 0, 0)` on this centre, with local +x pointing aft
    /// (aircraft -x_fwd); the actuator disk's local centre (x = 0) is
    /// the inlet plane, `length/2` ahead of this centre. It is not a
    /// bare translation of the local origin: that would put the inlet
    /// where the centre belongs, half a housing length out.
    /// `None` for wing/fuselage/nacelle, which are also written in local
    /// frame but carry no declared placement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_m: Option<[f64; 3]>,
    /// How the written body was tessellated, when it differs from the counts
    /// the assembly declared. The declared counts drive the solve
    /// (`span_stations` is the VLM's `n_span`), so a coarse solve must not also
    /// mean a faceted body; this records what was actually lofted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_note: Option<String>,
}

/// Report for the actuator-disk mesh of a propeller engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActuatorDiskReport {
    /// File name written into out_dir, e.g. "engine_left.disk.stl".
    pub mesh_file: String,
    /// File name written into out_dir, e.g. "engine_left.disk.validation.json".
    pub validation_file: String,
    /// Volume from the validation report, in cubic metres.
    pub volume_m3: f64,
    /// Always "actuator-disk".
    pub representation: String,
}

/// Report for a whole aircraft assembly build.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AircraftBuildReport {
    /// Assembly name as given in the assembly JSON.
    pub assembly: String,
    /// One report per built component, in assembly order.
    pub components: Vec<AircraftComponentReport>,
}

/// Component as parsed from the assembly JSON.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ComponentInput {
    name: String,
    kind: String,
    #[serde(default)]
    material: Option<String>,
    #[serde(default)]
    params: serde_json::Value,
}

/// Propeller parameters as parsed from a component's params. The disk
/// mesh uses only `radius_m`; the other fields are the core
/// `PropellerNumbers` shape, modelled here so a typo in any of them is
/// refused instead of dropped (they used to vanish on this re-parse).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PropellerDiskParams {
    radius_m: f64,
    #[serde(default)]
    hub_radius_m: Option<f64>,
    #[serde(default)]
    num_blades: Option<usize>,
    #[serde(default)]
    rpm: Option<f64>,
    #[serde(default)]
    pitch_deg_at_75pct: Option<f64>,
    #[serde(default)]
    chord_m: Option<f64>,
}

/// Jet parameters (core `JetNumbers` shape): recorded data, no jet
/// solver, but modelled so a typo is refused rather than dropped. The
/// old untyped `Value` accepted any shape, including the wrong field
/// names entirely.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct JetParams {
    thrust_n: f64,
    exhaust_velocity_m_s: f64,
}

/// Engine parameters as parsed from a component's params.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EngineParams {
    engine_kind: String,
    housing: NacelleParams,
    position: [f64; 3],
    #[serde(default)]
    propeller: Option<PropellerDiskParams>,
    #[serde(default)]
    jet: Option<JetParams>,
}

/// Component params with the internally-tagged `kind` removed after
/// checking it agrees with the component's own `kind`.
///
/// The assembly JSON carries `kind` twice (component and params tag,
/// from core `ComponentParams`). The CAD parameter structs now refuse
/// unknown fields, so the tag must be consumed here — and a tag that
/// disagrees with the component kind is a named refusal, not a silent
/// build of the component kind with the other kind's numbers.
fn params_without_kind(component: &ComponentInput) -> Result<serde_json::Value, CadError> {
    let mut params = component.params.clone();
    if let Some(obj) = params.as_object_mut() {
        if let Some(tag) = obj.remove("kind") {
            if tag.as_str() != Some(component.kind.as_str()) {
                return Err(CadError::InvalidBody(format!(
                    "component '{}': params kind {tag} does not match component kind '{}'",
                    component.name, component.kind
                )));
            }
        }
    }
    Ok(params)
}

/// Actuator-disk parameters recorded for the validation hash.
#[derive(Debug, Serialize)]
struct ActuatorDiskParams {
    radius_m: f64,
    thickness_m: f64,
    center_m: [f64; 3],
}

/// Write a mesh and its validation report beside it.
fn write_mesh_and_validation(mesh: &ValidatedMesh, mesh_path: &Path) -> Result<(), CadError> {
    write_stl(mesh_path, mesh)?;
    let validation_path = mesh_path.with_extension("validation.json");
    let json = serde_json::to_string_pretty(&mesh.report).map_err(|e| {
        CadError::InvalidBody(format!(
            "could not serialize validation report for '{}': {}",
            validation_path.display(),
            e
        ))
    })?;
    std::fs::write(&validation_path, json).map_err(|source| CadError::Io {
        path: validation_path.display().to_string(),
        source,
    })?;
    Ok(())
}

// ------------------------------------------------------------------
// Display tessellation of an assembled body.
//
// The counts in an assembly (`span_stations`, `chord_points`,
// `axial_stations`, `radial_points`) are the numbers the mesh builder is
// given, and `span_stations` is also the VLM `n_span` (`solvers/aircraft.rs`).
// A coarse VLM panel count is a legitimate choice, and the shipped trainer
// uses 9 — which produced a 10 m wing of 824 triangles, 1.4 m per span
// segment, and a 24-sided tube for a 1.7 m fuselage. That is what a faceted
// solid looks like under a specular highlight.
//
// The assembly therefore lofts its bodies at a density taken from their
// physical size, never below what the assembly declared, and reports the
// counts it used. The solve is untouched: it reads the assembly numbers, not
// these. `cad build wing` still lofts exactly the count it is given.
// ------------------------------------------------------------------

/// Spanwise segment length the assembled bodies aim for, in metres.
pub const ASSEMBLY_SPAN_SEGMENT_M: f64 = 0.08;
/// Axial segment length for a revolved body, in metres.
pub const ASSEMBLY_AXIAL_SEGMENT_M: f64 = 0.10;
/// Section points around an airfoil ring of an assembled wing.
pub const ASSEMBLY_CHORD_POINTS: usize = 64;
/// Points around a revolved ring (fuselage, nacelle).
pub const ASSEMBLY_RADIAL_POINTS: usize = 48;
/// Caps, so an absurd assembly cannot ask for unbounded work here.
pub const ASSEMBLY_MAX_STATIONS: usize = 400;
pub const ASSEMBLY_MAX_RADIAL: usize = 256;

/// Station count for a body of `length_m` at `segment_m` per station.
///
/// Returns the count **and whether it had to be capped**, because the cap is
/// silent otherwise: the note text used to say "one station per 0.08 m of span"
/// for every body, so a 100 m wing that asked for 1,250 stations and got the
/// `ASSEMBLY_MAX_STATIONS` 400 was described as four times denser than it is.
/// The realised spacing is `length_m / count`; the caller reports that.
fn stations_for(length_m: f64, segment_m: f64, floor: usize) -> (usize, bool) {
    let n = (length_m / segment_m).ceil();
    let n = if n.is_finite() && n > 0.0 { n as usize } else { floor };
    let capped = n > ASSEMBLY_MAX_STATIONS;
    (n.clamp(floor, ASSEMBLY_MAX_STATIONS), capped)
}

/// `one station per 0.080 m` as realised, plus a clause naming the cap when it
/// acted. The declared spacing is a *target*; this is the number the mesh has.
fn station_density(length_m: f64, count: usize, segment_m: f64, capped: bool) -> String {
    let realised = if count > 0 {
        length_m / count as f64
    } else {
        segment_m
    };
    if capped {
        format!(
            "one station per {realised:.3} m (capped at {ASSEMBLY_MAX_STATIONS} stations, \
             not the {segment_m} m target)"
        )
    } else {
        format!("one station per {realised:.3} m")
    }
}

/// `at N ring points`, naming whichever end of the clamp acted.
///
/// `clamp(min, max)` moves a request in both directions, and both were silent:
/// a declared 8 ring points became 48, and a declared 4096 became 256, each
/// reported as if the declared number had been used.
fn radial_note(declared: usize, used: usize) -> String {
    match used.cmp(&declared) {
        std::cmp::Ordering::Greater => format!(
            "at {used} ring points (raised from the declared {declared}; the minimum is {ASSEMBLY_RADIAL_POINTS})"
        ),
        std::cmp::Ordering::Less => format!(
            "at {used} ring points (capped from the declared {declared}; the maximum is {ASSEMBLY_MAX_RADIAL})"
        ),
        std::cmp::Ordering::Equal => format!("at {used} ring points"),
    }
}

/// `at N section points` / `at N ring points`, with a clause when the declared
/// count was raised to the assembly minimum. A declared 16 chord points used to
/// be reported as if it had been used.
fn point_count_note(kind: &str, declared: usize, used: usize, minimum: usize) -> String {
    if used > declared {
        format!("at {used} {kind} (raised from the declared {declared}; the minimum is {minimum})")
    } else {
        format!("at {used} {kind}")
    }
}

/// Wing build numbers with the display density applied, plus the note text.
fn display_wing_params(p: &WingParams) -> (WingParams, String) {
    let (span_stations, capped) = stations_for(p.span_m, ASSEMBLY_SPAN_SEGMENT_M, p.span_stations);
    let chord_points = p.chord_points.max(ASSEMBLY_CHORD_POINTS);
    let mut out = p.clone();
    out.span_stations = span_stations;
    out.chord_points = chord_points;
    let note = format!(
        "lofted at {span_stations} span stations {} and {} ({}); the assembly declares {} / {}. \
         The declared span count is the VLM n_span, so it sets the solve, not the body",
        station_density(p.span_m, span_stations, ASSEMBLY_SPAN_SEGMENT_M, capped),
        point_count_note("section points", p.chord_points, chord_points, ASSEMBLY_CHORD_POINTS),
        if capped { "span cap reached" } else { "within the span cap of 400 stations" },
        p.span_stations,
        p.chord_points
    );
    (out, note)
}

fn display_fuselage_params(p: &FuselageParams) -> (FuselageParams, String) {
    let (axial_stations, capped) = stations_for(p.length_m, ASSEMBLY_AXIAL_SEGMENT_M, p.axial_stations);
    let radial_points = p.radial_points.clamp(ASSEMBLY_RADIAL_POINTS, ASSEMBLY_MAX_RADIAL);
    let mut out = p.clone();
    out.axial_stations = axial_stations;
    out.radial_points = radial_points;
    let note = format!(
        "lofted at {axial_stations} axial stations {} and {}; the assembly declares {} / {}",
        station_density(p.length_m, axial_stations, ASSEMBLY_AXIAL_SEGMENT_M, capped),
        radial_note(p.radial_points, radial_points),
        p.axial_stations,
        p.radial_points
    );
    (out, note)
}

fn display_nacelle_params(p: &NacelleParams) -> (NacelleParams, String) {
    let (axial_stations, capped) = stations_for(p.length_m, ASSEMBLY_AXIAL_SEGMENT_M, p.axial_stations);
    let radial_points = p.radial_points.clamp(ASSEMBLY_RADIAL_POINTS, ASSEMBLY_MAX_RADIAL);
    let mut out = p.clone();
    out.axial_stations = axial_stations;
    out.radial_points = radial_points;
    let note = format!(
        "lofted at {axial_stations} axial stations per skin {} and {}; the assembly declares {} / {}",
        station_density(p.length_m, axial_stations, ASSEMBLY_AXIAL_SEGMENT_M, capped),
        radial_note(p.radial_points, radial_points),
        p.axial_stations,
        p.radial_points
    );
    (out, note)
}

/// Build the flat actuator-disk mesh for a propeller engine.
///
/// This is a display/geometry proxy for the swept area of the propeller, not a
/// blade mesh: a solid disc of `thickness_m` 0.02 m whose radius is the
/// propeller radius. The run path takes its propwash numbers from the BEMT
/// solver, never from this mesh.
///
/// The disc is built in the housing's own local frame (axis `x`, inlet plane at
/// `x = 0`), because the housing mesh is written there too; an earlier version
/// put the disc at the assembly's absolute engine `position`, so the two files
/// of one component sat metres apart. The declared placement is reported as
/// `position_m` for whoever assembles the parts.
fn build_actuator_disk(radius_m: f64, axial_center_m: f64) -> Result<ValidatedMesh, CadError> {
    if !radius_m.is_finite() || radius_m <= 0.0 {
        return Err(CadError::InvalidBody(format!(
            "propeller.radius_m ({radius_m}) must be positive and finite; the actuator disk has \
             no area to sweep otherwise"
        )));
    }
    if !axial_center_m.is_finite() {
        return Err(CadError::InvalidBody(format!(
            "actuator disk axial centre ({axial_center_m}) must be finite"
        )));
    }
    let position = [axial_center_m, 0.0, 0.0];
    let thickness_m = 0.02;
    let half_thickness_m = thickness_m / 2.0;
    let ring_points = 24usize;
    let mut rings = Vec::with_capacity(2);
    for x in [
        position[0] - half_thickness_m,
        position[0] + half_thickness_m,
    ] {
        let mut ring = Vec::with_capacity(ring_points);
        for i in 0..ring_points {
            let theta = 2.0 * PI * i as f64 / ring_points as f64;
            ring.push([
                x,
                position[1] + radius_m * theta.cos(),
                position[2] + radius_m * theta.sin(),
            ]);
        }
        rings.push(ring);
    }
    let disk_params = ActuatorDiskParams {
        radius_m,
        thickness_m,
        center_m: position,
    };
    let raw = loft(&rings, EndCap::Fan, EndCap::Fan);
    validate_generated("actuator-disk", &disk_params, raw)
}

/// Build every component of an aircraft assembly into `out_dir`.
pub fn build_aircraft(
    assembly: &serde_json::Value,
    out_dir: &Path,
) -> Result<AircraftBuildReport, CadError> {
    std::fs::create_dir_all(out_dir).map_err(|source| CadError::Io {
        path: out_dir.display().to_string(),
        source,
    })?;

    // Unknown top-level fields are refused, not dropped: a typo'd
    // `componentz` beside `components` used to build the assembly as if
    // the extra block had never been written.
    if let Some(obj) = assembly.as_object() {
        for key in obj.keys() {
            if key != "name" && key != "components" {
                return Err(CadError::InvalidBody(format!(
                    "assembly has unknown field '{key}'; expected 'name' and 'components'"
                )));
            }
        }
    }
    let assembly_name = match assembly.get("name").and_then(serde_json::Value::as_str) {
        Some(name) if !name.is_empty() => name.to_string(),
        _ => {
            return Err(CadError::InvalidBody(
                "assembly 'name' must be a non-empty string".to_string(),
            ));
        }
    };
    let component_values = match assembly
        .get("components")
        .and_then(serde_json::Value::as_array)
    {
        Some(components) => components,
        _ => {
            return Err(CadError::InvalidBody(
                "assembly 'components' must be an array".to_string(),
            ));
        }
    };
    if component_values.is_empty() {
        return Err(CadError::InvalidBody(format!(
            "aircraft assembly '{}' has no components",
            assembly_name
        )));
    }

    let mut seen = HashSet::new();
    let mut inputs = Vec::with_capacity(component_values.len());
    for (index, component_value) in component_values.iter().enumerate() {
        let fallback_name = component_value
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        let component: ComponentInput =
            serde_json::from_value(component_value.clone()).map_err(|e| {
                if fallback_name.is_empty() {
                    CadError::InvalidBody(format!(
                        "component at index {}: invalid component: {}",
                        index, e
                    ))
                } else {
                    CadError::InvalidBody(format!(
                        "component '{}': invalid component: {}",
                        fallback_name, e
                    ))
                }
            })?;
        if component.name.is_empty() {
            return Err(CadError::InvalidBody(
                "component name must be a non-empty string".to_string(),
            ));
        }
        if component.name.contains('/') || component.name.contains('\\') {
            return Err(CadError::InvalidBody(format!(
                "component '{}': name must not contain '/' or '\\'",
                component.name
            )));
        }
        if !seen.insert(component.name.clone()) {
            return Err(CadError::InvalidBody(format!(
                "duplicate component name '{}' in aircraft assembly '{}'",
                component.name, assembly_name
            )));
        }
        inputs.push(component);
    }

    let mut reports = Vec::with_capacity(inputs.len());
    for component in inputs {
        let built: ValidatedMesh;
        let representation: String;
        let mut disk_mesh: Option<ValidatedMesh> = None;
        // Only an engine declares a placement; every other part is written in
        // its own local frame, as before.
        let mut declared_position: Option<[f64; 3]> = None;
        // Every component kind assigns this, so it is declared without an
        // initial value: `None` here was dead and the compiler said so.
        let mesh_note: Option<String>;

        match component.kind.as_str() {
            "wing" => {
                let params: WingParams =
                    serde_json::from_value(params_without_kind(&component)?).map_err(|e| {
                        CadError::InvalidBody(format!(
                            "component '{}': bad wing parameters: {}",
                            component.name, e
                        ))
                    })?;
                let (mesh_params, note) = display_wing_params(&params);
                built = build_wing(&mesh_params).map_err(|e| {
                    CadError::InvalidBody(format!("component '{}': {}", component.name, e))
                })?;
                mesh_note = Some(note);
                representation = "body".to_string();
            }
            "fuselage" => {
                let params: FuselageParams =
                    serde_json::from_value(params_without_kind(&component)?).map_err(|e| {
                        CadError::InvalidBody(format!(
                            "component '{}': bad fuselage parameters: {}",
                            component.name, e
                        ))
                    })?;
                let (mesh_params, note) = display_fuselage_params(&params);
                built = build_fuselage(&mesh_params).map_err(|e| {
                    CadError::InvalidBody(format!("component '{}': {}", component.name, e))
                })?;
                mesh_note = Some(note);
                representation = "body".to_string();
            }
            "nacelle" => {
                let params: NacelleParams =
                    serde_json::from_value(params_without_kind(&component)?).map_err(|e| {
                        CadError::InvalidBody(format!(
                            "component '{}': bad nacelle parameters: {}",
                            component.name, e
                        ))
                    })?;
                let (mesh_params, note) = display_nacelle_params(&params);
                built = build_nacelle(&mesh_params).map_err(|e| {
                    CadError::InvalidBody(format!("component '{}': {}", component.name, e))
                })?;
                mesh_note = Some(note);
                representation = "body".to_string();
            }
            "engine" => {
                let params: EngineParams =
                    serde_json::from_value(params_without_kind(&component)?).map_err(|e| {
                        CadError::InvalidBody(format!(
                            "component '{}': bad engine parameters: {}",
                            component.name, e
                        ))
                    })?;
                let engine_kind = params.engine_kind;
                let housing = params.housing;
                let position = params.position;
                let propeller = params.propeller;
                if let Some(jet) = &params.jet {
                    for (field, value) in [
                        ("jet.thrust_n", jet.thrust_n),
                        ("jet.exhaust_velocity_m_s", jet.exhaust_velocity_m_s),
                    ] {
                        if !value.is_finite() || value < 0.0 {
                            return Err(CadError::InvalidBody(format!(
                                "component '{}': {field} ({value}) must be finite and non-negative",
                                component.name
                            )));
                        }
                    }
                }
                if let Some(prop) = &propeller {
                    for (field, value) in [
                        ("propeller.hub_radius_m", prop.hub_radius_m),
                        ("propeller.rpm", prop.rpm),
                        ("propeller.pitch_deg_at_75pct", prop.pitch_deg_at_75pct),
                        ("propeller.chord_m", prop.chord_m),
                    ] {
                        if let Some(value) = value {
                            if !value.is_finite() || value < 0.0 {
                                return Err(CadError::InvalidBody(format!(
                                    "component '{}': {field} ({value}) must be finite and non-negative",
                                    component.name
                                )));
                            }
                        }
                    }
                    if prop.num_blades == Some(0) {
                        return Err(CadError::InvalidBody(format!(
                            "component '{}': propeller.num_blades (0) must be at least 1",
                            component.name
                        )));
                    }
                }
                if !position.iter().all(|c| c.is_finite()) {
                    return Err(CadError::InvalidBody(format!(
                        "component '{}': engine position {position:?} must be finite",
                        component.name
                    )));
                }
                declared_position = Some(position);
                let (housing_mesh_params, note) = display_nacelle_params(&housing);
                built = build_nacelle(&housing_mesh_params).map_err(|e| {
                    CadError::InvalidBody(format!("component '{}': {}", component.name, e))
                })?;
                mesh_note = Some(note);
                match engine_kind.as_str() {
                    "propeller" => {
                        let propeller = propeller.ok_or_else(|| {
                            CadError::InvalidBody(format!(
                                "component '{}': propeller engine requires a 'propeller' block",
                                component.name
                            ))
                        })?;
                        if propeller.radius_m > housing.outer_radius_m {
                            return Err(CadError::InvalidBody(format!(
                                "component '{}': propeller.radius_m ({}) sweeps a larger disc than \
                                 the housing outer_radius_m ({}); shrink the propeller or widen the \
                                 housing, the two cannot both be true",
                                component.name, propeller.radius_m, housing.outer_radius_m
                            )));
                        }
                        // The disc sits on the housing's inlet plane in the
                        // housing's own frame, so the pair of written meshes
                        // line up.
                        disk_mesh = Some(
                            build_actuator_disk(propeller.radius_m, 0.0).map_err(|e| {
                                CadError::InvalidBody(format!(
                                    "component '{}': {}",
                                    component.name, e
                                ))
                            })?,
                        );
                        representation = "housing+actuator-disk".to_string();
                    }
                    "jet" => {
                        representation = "housing".to_string();
                    }
                    other => {
                        return Err(CadError::InvalidBody(format!(
                            "component '{}': unknown engine_kind '{}'; use propeller or jet",
                            component.name, other
                        )));
                    }
                }
            }
            other => {
                return Err(CadError::InvalidBody(format!(
                    "component '{}': unknown kind '{}'; use wing, fuselage, nacelle, or engine",
                    component.name, other
                )));
            }
        }

        let mesh_file = format!("{}.stl", component.name);
        let validation_file = format!("{}.validation.json", component.name);
        write_mesh_and_validation(&built, &out_dir.join(&mesh_file))?;

        let actuator_disk = match disk_mesh {
            Some(disk) => {
                let disk_mesh_file = format!("{}.disk.stl", component.name);
                let disk_validation_file = format!("{}.disk.validation.json", component.name);
                write_mesh_and_validation(&disk, &out_dir.join(&disk_mesh_file))?;
                Some(ActuatorDiskReport {
                    mesh_file: disk_mesh_file,
                    validation_file: disk_validation_file,
                    volume_m3: disk.report.volume_m3,
                    representation: "actuator-disk".to_string(),
                })
            }
            None => None,
        };

        reports.push(AircraftComponentReport {
            name: component.name,
            kind: component.kind,
            material: component.material,
            mesh_file,
            validation_file,
            volume_m3: built.report.volume_m3,
            representation,
            actuator_disk,
            position_m: declared_position,
            mesh_note,
        });
    }

    let report = AircraftBuildReport {
        assembly: assembly_name,
        components: reports,
    };
    let report_path = out_dir.join("aircraft.build.json");
    let json = serde_json::to_string_pretty(&report).map_err(|e| {
        CadError::InvalidBody(format!(
            "could not serialize aircraft build report: {}",
            e
        ))
    })?;
    std::fs::write(&report_path, json).map_err(|source| CadError::Io {
        path: report_path.display().to_string(),
        source,
    })?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("blackbird_cad_aircraft_{}", name));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn wing_params() -> serde_json::Value {
        json!({
            "span_m": 10.0,
            "root_chord_m": 1.5,
            "tip_chord_m": 1.0,
            "thickness_ratio": 0.12,
            "span_stations": 9,
            "chord_points": 24
        })
    }

    fn housing_params() -> serde_json::Value {
        json!({
            "length_m": 2.0,
            "outer_radius_m": 0.6,
            "inner_radius_m": 0.45,
            "axial_stations": 6,
            "radial_points": 24
        })
    }

    #[test]
    fn build_trainer_aircraft_writes_watertight_meshes() {
        let dir = temp_dir("trainer");
        let assembly = json!({
            "name": "trainer",
            "components": [
                {
                    "name": "main_wing",
                    "kind": "wing",
                    "material": "Al 7075-T6",
                    "params": wing_params()
                },
                {
                    "name": "fuselage",
                    "kind": "fuselage",
                    "material": "Al 6061-T6",
                    "params": {
                        "length_m": 6.0,
                        "max_radius_m": 0.8,
                        "axial_stations": 13,
                        "radial_points": 24
                    }
                },
                {
                    "name": "nacelle_left",
                    "kind": "nacelle",
                    "params": housing_params()
                },
                {
                    "name": "engine_left",
                    "kind": "engine",
                    "material": "Ti-6Al-4V",
                    "params": {
                        "engine_kind": "propeller",
                        "housing": housing_params(),
                        "position": [0.5, -2.5, 0.0],
                        "propeller": { "radius_m": 0.45 }
                    }
                },
                {
                    "name": "engine_right",
                    "kind": "engine",
                    "params": {
                        "engine_kind": "jet",
                        "housing": housing_params(),
                        "position": [0.5, 2.5, 0.0],
                        "jet": { "thrust_n": 5000.0, "exhaust_velocity_m_s": 300.0 }
                    }
                }
            ]
        });

        let report = build_aircraft(&assembly, &dir).unwrap();
        assert_eq!(report.assembly, "trainer");
        assert_eq!(report.components.len(), 5);

        for component in &report.components {
            assert!(
                dir.join(&component.mesh_file).exists(),
                "missing mesh {}",
                component.mesh_file
            );
            assert!(
                dir.join(&component.validation_file).exists(),
                "missing validation {}",
                component.validation_file
            );
            let validation_text =
                std::fs::read_to_string(dir.join(&component.validation_file)).unwrap();
            let validation: serde_json::Value =
                serde_json::from_str(&validation_text).unwrap();
            assert_eq!(validation["watertight"].as_bool(), Some(true));
            assert_eq!(validation["valid_for_solver"].as_bool(), Some(true));
            let volume = validation["volume_m3"]
                .as_f64()
                .unwrap_or_else(|| {
                    panic!("validation report for {} has no volume_m3", component.name)
                });
            assert!(volume > 0.0, "{} has zero volume", component.name);
            assert!(component.volume_m3 > 0.0);
        }

        let propeller_engine = report
            .components
            .iter()
            .find(|component| component.name == "engine_left")
            .unwrap();
        assert_eq!(propeller_engine.representation, "housing+actuator-disk");
        let disk = propeller_engine.actuator_disk.as_ref().unwrap();
        assert_eq!(disk.representation, "actuator-disk");
        assert!(disk.volume_m3 > 0.0);
        assert!(dir.join(&disk.mesh_file).exists());
        let disk_validation_text =
            std::fs::read_to_string(dir.join(&disk.validation_file)).unwrap();
        let disk_validation: serde_json::Value =
            serde_json::from_str(&disk_validation_text).unwrap();
        assert_eq!(
            disk_validation["normals_auto_flipped"].as_bool(),
            Some(false)
        );

        let jet_engine = report
            .components
            .iter()
            .find(|component| component.name == "engine_right")
            .unwrap();
        assert!(jet_engine.actuator_disk.is_none());
        assert_eq!(jet_engine.representation, "housing");
        assert_eq!(jet_engine.position_m, Some([0.5, 2.5, 0.0]));
        assert_eq!(propeller_engine.position_m, Some([0.5, -2.5, 0.0]));
        assert!(report.components[0].position_m.is_none(), "a wing has no declared placement");

        let build_path = dir.join("aircraft.build.json");
        assert!(build_path.exists());
        let build_text = std::fs::read_to_string(build_path).unwrap();
        let build_value: serde_json::Value = serde_json::from_str(&build_text).unwrap();
        assert_eq!(build_value["assembly"].as_str(), Some("trainer"));
    }

    /// The disc and its housing are two files of one component, so they must
    /// share a frame: the disc sits on the housing's inlet plane and reaches
    /// the declared propeller radius. An earlier version built the disc at the
    /// assembly's absolute engine `position` while the housing stayed at the
    /// origin, putting the two files metres apart.
    #[test]
    fn actuator_disk_sits_in_the_housing_frame() {
        let housing = NacelleParams {
            length_m: 2.0,
            outer_radius_m: 0.6,
            inner_radius_m: 0.45,
            axial_stations: 6,
            radial_points: 24,
        };
        let nacelle = build_nacelle(&housing).expect("housing");
        let disk = build_actuator_disk(0.45, 0.0).expect("disk");
        let extent = |mesh: &ValidatedMesh| {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for p in &mesh.vertices_m {
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
            (lo, hi)
        };
        let (disk_lo, disk_hi) = extent(&disk);
        let (hous_lo, hous_hi) = extent(&nacelle);
        // The disc straddles the housing inlet (x = 0) and is thin.
        assert!(disk_lo[0] < 0.0 && disk_hi[0] > 0.0, "disc x {disk_lo:?}..{disk_hi:?}");
        assert!(
            disk_hi[0] - disk_lo[0] < 0.05,
            "disc thickness {} m is not thin",
            disk_hi[0] - disk_lo[0]
        );
        assert!(
            disk_lo[0] >= hous_lo[0] - 1e-9 && disk_hi[0] <= hous_hi[0] + 1e-9,
            "disc x {}..{} is outside housing x {}..{}",
            disk_lo[0],
            disk_hi[0],
            hous_lo[0],
            hous_hi[0]
        );
        // Radially it fills the housing throat: propeller radius 0.45 m
        // against inner radius 0.45 m.
        let disk_radius = disk_hi[1].max(disk_hi[2]).max(-disk_lo[1]).max(-disk_lo[2]);
        assert!(
            (disk_radius - 0.45).abs() < 1e-9,
            "disc radius {disk_radius} vs propeller radius 0.45"
        );
        assert!(
            disk_radius <= housing.outer_radius_m + 1e-9,
            "disc radius {disk_radius} exceeds the housing outer radius"
        );
        // Impossible radii are refused, not built as a degenerate fan.
        let err = build_actuator_disk(0.0, 0.0).unwrap_err();
        assert!(err.to_string().contains("radius_m"), "{err}");
        let err = build_actuator_disk(-0.2, 0.0).unwrap_err();
        assert!(err.to_string().contains("radius_m"), "{err}");
    }

    #[test]
    fn build_aircraft_rejects_duplicate_names() {
        let dir = temp_dir("duplicate");
        let assembly = json!({
            "name": "trainer",
            "components": [
                { "name": "wing", "kind": "wing", "params": wing_params() },
                { "name": "wing", "kind": "wing", "params": wing_params() }
            ]
        });
        let err = build_aircraft(&assembly, &dir).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("wing"), "error was: {}", message);
        assert!(message.contains("duplicate"), "error was: {}", message);
    }

    #[test]
    fn build_aircraft_rejects_unknown_kind() {
        let dir = temp_dir("unknown_kind");
        let assembly = json!({
            "name": "trainer",
            "components": [
                { "name": "main_rotor", "kind": "rotor", "params": {} }
            ]
        });
        let err = build_aircraft(&assembly, &dir).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("rotor"), "error was: {}", message);
        assert!(
            message.contains("unknown kind"),
            "error was: {}",
            message
        );
    }

    #[test]
    fn build_aircraft_rejects_empty_components() {
        let dir = temp_dir("empty");
        let assembly = json!({
            "name": "trainer",
            "components": []
        });
        let err = build_aircraft(&assembly, &dir).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("no components"),
            "error was: {}",
            message
        );
    }

    #[test]
    fn build_aircraft_rejects_bad_engine() {
        let dir = temp_dir("bad_engine_propeller");
        let assembly = json!({
            "name": "trainer",
            "components": [
                {
                    "name": "engine_left",
                    "kind": "engine",
                    "params": {
                        "engine_kind": "propeller",
                        "housing": housing_params(),
                        "position": [0.5, -2.5, 0.0]
                    }
                }
            ]
        });
        let err = build_aircraft(&assembly, &dir).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("engine_left"),
            "error was: {}",
            message
        );

        let dir = temp_dir("bad_engine_rocket");
        let assembly = json!({
            "name": "trainer",
            "components": [
                {
                    "name": "bad_engine",
                    "kind": "engine",
                    "params": {
                        "engine_kind": "rocket",
                        "housing": housing_params(),
                        "position": [0.5, 2.5, 0.0]
                    }
                }
            ]
        });
        let err = build_aircraft(&assembly, &dir).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("rocket"), "error was: {}", message);
    }

    /// The mesh note must describe the mesh that was built.
    ///
    /// It used to claim "one station per 0.08 m of span" for every wing, so a
    /// body the `ASSEMBLY_MAX_STATIONS` cap cut short was described as denser
    /// than it is, and a declared chord count below the minimum was reported as
    /// if it had been used. A density that is not the one asked for has to say
    /// so, or the report is the wrong description of its own output.
    #[test]
    fn the_mesh_note_reports_the_density_that_was_actually_built() {
        // A 10 m wing: 125 stations at the 0.08 m target, under the 400 cap.
        let (out, note) = display_wing_params(&WingParams {
            span_m: 10.0,
            root_chord_m: 1.5,
            tip_chord_m: 1.0,
            thickness_ratio: 0.12,
            span_stations: 9,
            chord_points: 24,
            ..Default::default()
        });
        let expected = 10.0 / ASSEMBLY_SPAN_SEGMENT_M;
        let expected = expected.ceil();
        assert_eq!(out.span_stations, expected as usize, "{note}");
        // 10 / 125 = 0.080 m exactly, and the note must state 0.080.
        assert!(note.contains("one station per 0.080 m"), "{note}");
        assert!(!note.contains("capped"), "the cap did not act: {note}");
        // 24 declared chord points are below the minimum of 64 and must be
        // reported as raised, not silently used.
        assert_eq!(out.chord_points, ASSEMBLY_CHORD_POINTS);
        assert!(note.contains("raised from the declared 24"), "{note}");

        // A 100 m wing wants 1,250 stations and gets the cap. The note must say
        // so and give the spacing the mesh really has.
        let (out, note) = display_wing_params(&WingParams {
            span_m: 100.0,
            root_chord_m: 4.0,
            tip_chord_m: 2.0,
            thickness_ratio: 0.12,
            span_stations: 9,
            chord_points: 64,
            ..Default::default()
        });
        assert_eq!(out.span_stations, ASSEMBLY_MAX_STATIONS, "{note}");
        assert!(note.contains("capped at 400 stations"), "{note}");
        // 100 / 400 = 0.25 m, not 0.08 m.
        assert!(note.contains("one station per 0.250 m"), "{note}");
        // And a chord count already at the minimum is not called raised.
        assert_eq!(out.chord_points, 64);
        assert!(!note.contains("raised from the declared"), "{note}");
    }

    /// The ring count is clamped in both directions, and both used to be silent.
    #[test]
    fn a_ring_count_outside_the_band_says_which_end_clamped_it() {
        let low = FuselageParams {
            length_m: 2.0,
            max_radius_m: 0.6,
            axial_stations: 6,
            radial_points: 8,
        };
        let (out, note) = display_fuselage_params(&low);
        assert_eq!(out.radial_points, ASSEMBLY_RADIAL_POINTS);
        assert!(note.contains("raised from the declared 8"), "{note}");

        let high = FuselageParams {
            radial_points: 4_096,
            ..low
        };
        let (out, note) = display_fuselage_params(&high);
        assert_eq!(out.radial_points, ASSEMBLY_MAX_RADIAL);
        assert!(note.contains("capped from the declared 4096"), "{note}");

        // A count inside the band is reported plainly, with no clause.
        let inside = FuselageParams {
            radial_points: 96,
            ..high
        };
        let (out, note) = display_fuselage_params(&inside);
        assert_eq!(out.radial_points, 96);
        assert_eq!(
            radial_note(96, out.radial_points),
            "at 96 ring points",
            "a count inside the band needs no clause"
        );
        assert!(note.contains("at 96 ring points"), "{note}");
        assert!(!note.contains("raised") && !note.contains("capped"), "{note}");
    }

    #[test]
    fn build_aircraft_rejects_impossible_wing_numbers() {
        let dir = temp_dir("impossible_wing");
        let mut params = wing_params();
        params["span_m"] = json!(-1.0);
        let assembly = json!({
            "name": "trainer",
            "components": [
                { "name": "main_wing", "kind": "wing", "params": params }
            ]
        });
        let err = build_aircraft(&assembly, &dir).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("main_wing"),
            "error was: {}",
            message
        );
        assert!(matches!(err, CadError::InvalidBody(_)));
    }
    /// Cycle 7: assembly JSON refuses typo'd fields at every level
    /// (top, component, params, propeller, jet) naming the field, a
    /// params `kind` tag that disagrees with the component kind is
    /// refused, and a swept wing's params build a swept body.
    #[test]
    fn build_aircraft_refuses_typo_fields_and_kind_mismatch() {
        let cases: Vec<(serde_json::Value, &str)> = vec![
            (
                json!({"name": "t", "componentz": [], "components": [
                    {"name": "w", "kind": "wing", "params": wing_params()}]}),
                "componentz",
            ),
            (
                json!({"name": "t", "components": [
                    {"name": "w", "kind": "wing", "materiel": "Al", "params": wing_params()}]}),
                "materiel",
            ),
            (
                json!({"name": "t", "components": [
                    {"name": "w", "kind": "wing", "params": {
                        "kind": "wing", "span_m": 10.0, "span_mm": 10.0,
                        "root_chord_m": 1.5, "tip_chord_m": 1.0,
                        "thickness_ratio": 0.12, "span_stations": 9,
                        "chord_points": 24}}]}),
                "span_mm",
            ),
            (
                json!({"name": "t", "components": [
                    {"name": "w", "kind": "wing", "params": {
                        "kind": "fuselage", "span_m": 10.0,
                        "root_chord_m": 1.5, "tip_chord_m": 1.0,
                        "thickness_ratio": 0.12, "span_stations": 9,
                        "chord_points": 24}}]}),
                "does not match",
            ),
            (
                json!({"name": "t", "components": [
                    {"name": "e", "kind": "engine", "params": {
                        "kind": "engine", "engine_kind": "propeller",
                        "housing": housing_params(), "position": [0.5, -2.5, 0.0],
                        "propeller": {"radius_m": 0.45, "num_bladez": 2}}}]}),
                "num_bladez",
            ),
            (
                json!({"name": "t", "components": [
                    {"name": "e", "kind": "engine", "params": {
                        "kind": "engine", "engine_kind": "jet",
                        "housing": housing_params(), "position": [0.5, 2.5, 0.0],
                        "jet": {"thrust": 5000.0, "exhaust": 300.0}}}]}),
                "thrust",
            ),
        ];
        for (i, (assembly, needle)) in cases.into_iter().enumerate() {
            let dir = temp_dir(&format!("typo_{i}"));
            let err = build_aircraft(&assembly, &dir).expect_err("typo must refuse");
            assert!(
                err.to_string().contains(needle),
                "case {i} needle {needle}: {err}"
            );
        }

        // Swept wing params (core shape, with kind tag) build a body
        // whose bbox reaches the swept tip, not the unswept one.
        let dir = temp_dir("swept_wing");
        let mut params = wing_params();
        params["kind"] = json!("wing");
        params["sweep_deg"] = json!(25.0);
        params["dihedral_deg"] = json!(7.0);
        let assembly = json!({"name": "t", "components": [
            {"name": "w", "kind": "wing", "params": params}]});
        let report = build_aircraft(&assembly, &dir).unwrap();
        let validation: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join(&report.components[0].validation_file)).unwrap(),
        )
        .unwrap();
        let bbox_max = validation["bbox_max_m"].as_array().unwrap();
        let expected_x = 5.0 * 25.0_f64.to_radians().tan() + 1.0;
        assert!(
            (bbox_max[0].as_f64().unwrap() - expected_x).abs() < 0.05,
            "swept bbox_max {bbox_max:?} vs x {expected_x}"
        );
    }
}
