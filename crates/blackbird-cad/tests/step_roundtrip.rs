//! STEP AP214 native reader/writer round-trip tests.
//!
//! The Open CASCADE fixture `unit_box.step` is a 1 x 1 x 1 box in
//! file coordinates with a `.MILLI. METRE` length unit, i.e. a
//! 1 mm cube (0.001 m per side, volume 1e-9 m^3) once the declared
//! units are applied.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use blackbird_cad::{CadError, CadUnits, load_and_validate_mesh, write_step_ap214};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "blackbird-step-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create temp dir for STEP test");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: got {actual}, expected {expected} (tol {tol})"
    );
}

#[test]
fn reads_opencascade_unit_box_step() {
    let path = fixture("unit_box.step");
    let mesh = load_and_validate_mesh(&path, CadUnits::Meters)
        .expect("Open CASCADE AP214 unit_box.step must load with CadUnits::Meters");

    assert!(
        mesh.report.valid_for_solver,
        "unit_box.step must be valid for solver, errors: {:?}",
        mesh.report.errors
    );
    assert!(mesh.report.watertight, "unit_box.step must be watertight");
    assert_eq!(mesh.report.boundary_edges, 0);
    assert_eq!(mesh.report.non_manifold_edges, 0);
    assert_eq!(mesh.report.degenerate_triangles, 0);

    // The fixture declares MILLI METRE and spans 1.0 file units per
    // axis, so the box is 0.001 m per side with a 1e-9 m^3 volume.
    for k in 0..3 {
        assert_close(mesh.report.bbox_min_m[k], 0.0, 1e-12, "bbox min");
        assert_close(mesh.report.bbox_max_m[k], 0.001, 1e-12, "bbox max");
    }
    assert_close(mesh.report.volume_m3, 1e-9, 1e-15, "volume");
    // Six square faces, each fan-triangulated into two triangles,
    // with the eight box corners shared between faces.
    assert_eq!(mesh.report.triangle_count, 12);
    assert_eq!(mesh.report.vertex_count, 8);
}

#[test]
fn step_roundtrip_preserves_mesh() {
    // Source STL: a fixture STL if one has been added under
    // tests/fixtures, otherwise the A320 fuselage case (read-only).
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fixtures_dir = manifest.join("tests").join("fixtures");
    let mut stl_fixture: Option<PathBuf> = None;
    if let Ok(entries) = std::fs::read_dir(&fixtures_dir) {
        let mut candidates: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("stl"))
            })
            .collect();
        candidates.sort();
        stl_fixture = candidates.into_iter().next();
    }
    let stl_path = stl_fixture.unwrap_or_else(|| {
        manifest
            .join("..")
            .join("..")
            .join("cases")
            .join("a320")
            .join("fuselage.stl")
    });
    assert!(stl_path.is_file(), "STL source not found at {}", stl_path.display());

    let original = load_and_validate_mesh(&stl_path, CadUnits::Meters)
        .expect("source STL must load");
    assert!(
        original.report.valid_for_solver,
        "source STL must be valid, errors: {:?}",
        original.report.errors
    );

    let dir = TempDir::new("roundtrip");
    let step_path = dir.path.join("roundtrip.step");
    write_step_ap214(&step_path, &original, "blackbird-step-roundtrip")
        .expect("writing STEP AP214 must succeed");

    let written = std::fs::read_to_string(&step_path).expect("read written STEP back");
    assert!(
        written.contains("MANIFOLD_SOLID_BREP"),
        "written STEP must contain MANIFOLD_SOLID_BREP"
    );
    assert!(
        written.contains("AUTOMOTIVE_DESIGN"),
        "written STEP must be AP214 (AUTOMOTIVE_DESIGN schema)"
    );
    assert!(
        written.contains("SI_UNIT(.MILLI.,.METRE.)"),
        "written STEP must declare millimetre length units"
    );

    let reloaded = load_and_validate_mesh(&step_path, CadUnits::Meters)
        .expect("written STEP must load back");
    assert!(
        reloaded.report.valid_for_solver,
        "reloaded STEP must be valid for solver, errors: {:?}",
        reloaded.report.errors
    );
    assert!(reloaded.report.watertight, "reloaded STEP must be watertight");
    assert_eq!(
        reloaded.report.triangle_count, original.report.triangle_count,
        "triangle count must survive the STEP round-trip"
    );
    for k in 0..3 {
        assert_close(
            reloaded.report.bbox_min_m[k],
            original.report.bbox_min_m[k],
            1e-6,
            "bbox min round-trip",
        );
        assert_close(
            reloaded.report.bbox_max_m[k],
            original.report.bbox_max_m[k],
            1e-6,
            "bbox max round-trip",
        );
    }
    let rel = (reloaded.report.volume_m3 - original.report.volume_m3).abs()
        / original.report.volume_m3.abs().max(1e-30);
    assert!(
        rel <= 1e-6,
        "signed volume must survive within 1e-6 relative: got {} vs {}",
        reloaded.report.volume_m3,
        original.report.volume_m3
    );
}

#[test]
fn writer_marks_file_as_ap214_manifold_solid() {
    let path = fixture("unit_box.step");
    let mesh = load_and_validate_mesh(&path, CadUnits::Meters).expect("load fixture");
    let dir = TempDir::new("ap214");
    let out_path = dir.path.join("box.step");
    write_step_ap214(&out_path, &mesh, "unit box").expect("write STEP");
    let text = std::fs::read_to_string(&out_path).expect("read written STEP");
    assert!(text.contains("MANIFOLD_SOLID_BREP"));
    assert!(text.contains("AUTOMOTIVE_DESIGN"));
    assert!(text.contains("APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000"));
    assert!(text.contains("ADVANCED_BREP_SHAPE_REPRESENTATION"));
    assert!(text.contains("CLOSED_SHELL"));
}

#[test]
fn unsupported_step_surface_is_a_clear_parse_error() {
    // Turn the fixture's first PLANE into a CONICAL_SURFACE; the
    // reader must refuse it loudly rather than guess geometry.
    let text = std::fs::read_to_string(fixture("unit_box.step")).expect("read fixture");
    let mutated = text.replacen(
        "PLANE('',#33)",
        "CONICAL_SURFACE('',#33,1.,0.5)",
        1,
    );
    assert_ne!(mutated, text, "fixture mutation must apply");

    let dir = TempDir::new("conical");
    let path = dir.path.join("conical.step");
    std::fs::write(&path, mutated).expect("write mutated STEP");

    match load_and_validate_mesh(&path, CadUnits::Meters) {
        Err(CadError::Parse { message, .. }) => {
            assert!(
                message.contains("unsupported STEP surface CONICAL_SURFACE"),
                "unexpected parse message: {message}"
            );
        }
        other => panic!(
            "expected Parse error for CONICAL_SURFACE, got {}",
            match &other {
                Ok(mesh) => format!("Ok(valid={})", mesh.report.valid_for_solver),
                Err(e) => format!("Err({e})"),
            }
        ),
    }
}

#[test]
fn reads_metre_and_inch_declared_units() {
    let fixture_text =
        std::fs::read_to_string(fixture("unit_box.step")).expect("read fixture");
    let dir = TempDir::new("units");

    // Bare SI metre: the 1.0-unit fixture box becomes 1 m per side.
    let metre_text = fixture_text.replacen("SI_UNIT(.MILLI.,.METRE.)", "SI_UNIT($,.METRE.)", 1);
    assert_ne!(metre_text, fixture_text, "metre mutation must apply");
    let metre_path = dir.path.join("metre.step");
    std::fs::write(&metre_path, metre_text).expect("write metre STEP");
    let metre_mesh = load_and_validate_mesh(&metre_path, CadUnits::Meters)
        .expect("metre STEP must load");
    assert!(metre_mesh.report.valid_for_solver);
    for k in 0..3 {
        assert_close(metre_mesh.report.bbox_max_m[k], 1.0, 1e-12, "metre bbox max");
    }
    assert_close(metre_mesh.report.volume_m3, 1.0, 1e-12, "metre volume");

    // Inch via CONVERSION_BASED_UNIT (25.4 mm): 0.0254 m per side.
    let inch_text = fixture_text
        .replacen(
            "#346 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );",
            "#346 = ( CONVERSION_BASED_UNIT('INCH','LENGTH',#417) LENGTH_UNIT() NAMED_UNIT(*) );",
            1,
        )
        .replacen(
            "ENDSEC;\nEND-ISO-10303-21;",
            "#417 = MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#418);\n#418 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );\nENDSEC;\nEND-ISO-10303-21;",
            1,
        );
    assert!(inch_text.contains("CONVERSION_BASED_UNIT"), "inch mutation must apply");
    let inch_path = dir.path.join("inch.step");
    std::fs::write(&inch_path, inch_text).expect("write inch STEP");
    let inch_mesh =
        load_and_validate_mesh(&inch_path, CadUnits::Meters).expect("inch STEP must load");
    assert!(inch_mesh.report.valid_for_solver);
    for k in 0..3 {
        assert_close(inch_mesh.report.bbox_max_m[k], 0.0254, 1e-12, "inch bbox max");
    }
    assert_close(
        inch_mesh.report.volume_m3,
        0.0254_f64.powi(3),
        1e-15,
        "inch volume",
    );
}

#[test]
fn writer_refuses_invalid_mesh() {
    let path = fixture("unit_box.step");
    let mut mesh = load_and_validate_mesh(&path, CadUnits::Meters).expect("load fixture");
    mesh.report.valid_for_solver = false;
    let dir = TempDir::new("invalid");
    let out_path = dir.path.join("invalid.step");
    let result = write_step_ap214(&out_path, &mesh, "invalid");
    assert!(
        matches!(result, Err(CadError::InvalidBody(_))),
        "writer must refuse an invalid mesh, got {result:?}"
    );
    assert!(!out_path.exists(), "refused write must not create a file");
}

fn push_ent(lines: &mut Vec<String>, body: String) -> usize {
    lines.push(body);
    lines.len()
}

/// Builds a minimal OCC-shaped STEP solid for a closed cylinder
/// (two planar disc faces plus one `CYLINDRICAL_SURFACE` lateral
/// face with a seam), in millimetres.
fn cylinder_step_text(radius_mm: i64, height_mm: i64) -> String {
    let mut lines: Vec<String> = Vec::new();
    let p_bottom_centre = push_ent(&mut lines, "CARTESIAN_POINT('',(0.,0.,0.))".to_string());
    let p_top_centre = push_ent(
        &mut lines,
        format!("CARTESIAN_POINT('',(0.,0.,{height_mm}.))"),
    );
    let p_seam_bottom = push_ent(
        &mut lines,
        format!("CARTESIAN_POINT('',({radius_mm}.,0.,0.))"),
    );
    let p_seam_top = push_ent(
        &mut lines,
        format!("CARTESIAN_POINT('',({radius_mm}.,0.,{height_mm}.))"),
    );
    let d_z = push_ent(&mut lines, "DIRECTION('',(0.,0.,1.))".to_string());
    let d_x = push_ent(&mut lines, "DIRECTION('',(1.,0.,0.))".to_string());
    let d_minus_z = push_ent(&mut lines, "DIRECTION('',(0.,0.,-1.))".to_string());
    let axis_origin = push_ent(
        &mut lines,
        format!("AXIS2_PLACEMENT_3D('',#{p_bottom_centre},#{d_z},#{d_x})"),
    );
    let axis_bottom_circle = push_ent(
        &mut lines,
        format!("AXIS2_PLACEMENT_3D('',#{p_bottom_centre},#{d_z},#{d_x})"),
    );
    let axis_top_circle = push_ent(
        &mut lines,
        format!("AXIS2_PLACEMENT_3D('',#{p_top_centre},#{d_z},#{d_x})"),
    );
    let axis_bottom_plane = push_ent(
        &mut lines,
        format!("AXIS2_PLACEMENT_3D('',#{p_bottom_centre},#{d_minus_z},#{d_x})"),
    );
    let axis_top_plane = push_ent(
        &mut lines,
        format!("AXIS2_PLACEMENT_3D('',#{p_top_centre},#{d_z},#{d_x})"),
    );
    let circle_bottom = push_ent(
        &mut lines,
        format!("CIRCLE('',#{axis_bottom_circle},{radius_mm}.)"),
    );
    let circle_top = push_ent(
        &mut lines,
        format!("CIRCLE('',#{axis_top_circle},{radius_mm}.)"),
    );
    let vector_up = push_ent(&mut lines, format!("VECTOR('',#{d_z},1.)"));
    let line_seam = push_ent(
        &mut lines,
        format!("LINE('',#{p_seam_bottom},#{vector_up})"),
    );
    let v_bottom = push_ent(&mut lines, format!("VERTEX_POINT('',#{p_seam_bottom})"));
    let v_top = push_ent(&mut lines, format!("VERTEX_POINT('',#{p_seam_top})"));
    let edge_bottom_circle = push_ent(
        &mut lines,
        format!("EDGE_CURVE('',#{v_bottom},#{v_bottom},#{circle_bottom},.T.)"),
    );
    let edge_top_circle = push_ent(
        &mut lines,
        format!("EDGE_CURVE('',#{v_top},#{v_top},#{circle_top},.T.)"),
    );
    let edge_seam = push_ent(
        &mut lines,
        format!("EDGE_CURVE('',#{v_bottom},#{v_top},#{line_seam},.T.)"),
    );
    let plane_bottom = push_ent(&mut lines, format!("PLANE('',#{axis_bottom_plane})"));
    let plane_top = push_ent(&mut lines, format!("PLANE('',#{axis_top_plane})"));
    let surface_cyl = push_ent(
        &mut lines,
        format!("CYLINDRICAL_SURFACE('',#{axis_bottom_circle},{radius_mm}.)"),
    );
    let oe_bottom_disc = push_ent(
        &mut lines,
        format!("ORIENTED_EDGE('',*,*,#{edge_bottom_circle},.F.)"),
    );
    let oe_top_disc = push_ent(
        &mut lines,
        format!("ORIENTED_EDGE('',*,*,#{edge_top_circle},.T.)"),
    );
    let oe_bottom_lat = push_ent(
        &mut lines,
        format!("ORIENTED_EDGE('',*,*,#{edge_bottom_circle},.T.)"),
    );
    let oe_seam_up = push_ent(
        &mut lines,
        format!("ORIENTED_EDGE('',*,*,#{edge_seam},.T.)"),
    );
    let oe_top_lat = push_ent(
        &mut lines,
        format!("ORIENTED_EDGE('',*,*,#{edge_top_circle},.F.)"),
    );
    let oe_seam_down = push_ent(
        &mut lines,
        format!("ORIENTED_EDGE('',*,*,#{edge_seam},.F.)"),
    );
    let loop_bottom = push_ent(&mut lines, format!("EDGE_LOOP('',(#{oe_bottom_disc}))"));
    let loop_top = push_ent(&mut lines, format!("EDGE_LOOP('',(#{oe_top_disc}))"));
    let loop_lat = push_ent(
        &mut lines,
        format!(
            "EDGE_LOOP('',(#{oe_bottom_lat},#{oe_seam_up},#{oe_top_lat},#{oe_seam_down}))"
        ),
    );
    let bound_bottom = push_ent(
        &mut lines,
        format!("FACE_OUTER_BOUND('',#{loop_bottom},.T.)"),
    );
    let bound_top = push_ent(&mut lines, format!("FACE_OUTER_BOUND('',#{loop_top},.T.)"));
    let bound_lat = push_ent(&mut lines, format!("FACE_OUTER_BOUND('',#{loop_lat},.T.)"));
    let face_bottom = push_ent(
        &mut lines,
        format!("ADVANCED_FACE('',(#{bound_bottom}),#{plane_bottom},.T.)"),
    );
    let face_top = push_ent(
        &mut lines,
        format!("ADVANCED_FACE('',(#{bound_top}),#{plane_top},.T.)"),
    );
    let face_lat = push_ent(
        &mut lines,
        format!("ADVANCED_FACE('',(#{bound_lat}),#{surface_cyl},.T.)"),
    );
    let shell = push_ent(
        &mut lines,
        format!("CLOSED_SHELL('',(#{face_bottom},#{face_top},#{face_lat}))"),
    );
    let manifold = push_ent(&mut lines, format!("MANIFOLD_SOLID_BREP('',#{shell})"));
    let len_unit = push_ent(
        &mut lines,
        "( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )".to_string(),
    );
    let ang_unit = push_ent(
        &mut lines,
        "( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )".to_string(),
    );
    let sol_unit = push_ent(
        &mut lines,
        "( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )".to_string(),
    );
    let uncertainty = push_ent(
        &mut lines,
        format!(
            "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#{len_unit},'distance_accuracy_value','confusion accuracy')"
        ),
    );
    let context = push_ent(
        &mut lines,
        format!(
            "( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{uncertainty})) GLOBAL_UNIT_ASSIGNED_CONTEXT((#{len_unit},#{ang_unit},#{sol_unit})) REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY') )"
        ),
    );
    push_ent(
        &mut lines,
        format!(
            "ADVANCED_BREP_SHAPE_REPRESENTATION('',(#{axis_origin},#{manifold}),#{context})"
        ),
    );

    let mut out = String::from(
        "ISO-10303-21;\nHEADER;\nFILE_NAME('cylinder','2026-01-01T00:00:00',('test'),('test'),'test','test','');\nFILE_DESCRIPTION(('cylinder'),'2;1');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n",
    );
    for (i, body) in lines.iter().enumerate() {
        out.push_str(&format!("#{} = {body};\n", i + 1));
    }
    out.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    out
}

#[test]
fn reads_cylinder_with_cylindrical_surface() {
    // Radius 500 mm, height 1000 mm: 0.5 m radius, 1 m tall, in
    // metres once the declared millimetre unit is applied.
    let dir = TempDir::new("cylinder");
    let path = dir.path.join("cylinder.step");
    std::fs::write(&path, cylinder_step_text(500, 1000)).expect("write cylinder STEP");

    let mesh = load_and_validate_mesh(&path, CadUnits::Meters)
        .expect("cylinder STEP with CYLINDRICAL_SURFACE must load");
    assert!(
        mesh.report.valid_for_solver,
        "cylinder must be valid for solver, errors: {:?}",
        mesh.report.errors
    );
    assert!(mesh.report.watertight, "cylinder must be watertight");
    for k in 0..3 {
        let expected_min = [-0.5, -0.5, 0.0][k];
        let expected_max = [0.5, 0.5, 1.0][k];
        assert_close(mesh.report.bbox_min_m[k], expected_min, 1e-9, "cylinder bbox min");
        assert_close(mesh.report.bbox_max_m[k], expected_max, 1e-9, "cylinder bbox max");
    }
    // 24 arc steps at 15 degrees: the solid is a 24-gon prism, so
    // the volume is within about 1.2% of the true cylinder volume.
    let expected_volume = std::f64::consts::PI * 0.5 * 0.5 * 1.0;
    let rel = (mesh.report.volume_m3 - expected_volume).abs() / expected_volume;
    assert!(
        rel < 0.02,
        "cylinder volume {} must be within 2% of {expected_volume}",
        mesh.report.volume_m3
    );
    // Lateral strip: 48 triangles; each disc fan: 22. Vertices are
    // the 24 bottom + 24 top rim points.
    assert_eq!(mesh.report.triangle_count, 92);
    assert_eq!(mesh.report.vertex_count, 48);
}

#[test]
fn multi_solid_step_roundtrip_concatenates_all_solids() {
    // Two copies of the 1 mm unit box, the second translated 10 m
    // in x: one .step file, two MANIFOLD_SOLID_BREPs, and the
    // reader must concatenate both solids into one valid mesh.
    let path = fixture("unit_box.step");
    let first = load_and_validate_mesh(&path, CadUnits::Meters).expect("load fixture");
    let single_volume = first.report.volume_m3;
    let single_span_x = first.report.bbox_max_m[0] - first.report.bbox_min_m[0];
    let mut second = first.clone();
    for v in &mut second.vertices_m {
        v[0] += 10.0;
    }
    second.report.bbox_min_m[0] += 10.0;
    second.report.bbox_max_m[0] += 10.0;
    second.report.center_of_mass_m[0] += 10.0;

    let dir = TempDir::new("multi");
    let out_path = dir.path.join("two_boxes.step");
    blackbird_cad::write_step_ap214_parts(
        &out_path,
        &[
            ("box_one".to_string(), &first),
            ("box_two".to_string(), &second),
        ],
    )
    .expect("write two-solid STEP");

    let text = std::fs::read_to_string(&out_path).expect("read written STEP");
    assert_eq!(
        text.matches("MANIFOLD_SOLID_BREP(").count(),
        2,
        "one MANIFOLD_SOLID_BREP per part"
    );
    assert_eq!(
        text.matches("ADVANCED_BREP_SHAPE_REPRESENTATION(").count(),
        1,
        "a single shape representation lists both solids"
    );
    assert_eq!(text.matches("CLOSED_SHELL(").count(), 2);

    let reloaded = load_and_validate_mesh(&out_path, CadUnits::Meters)
        .expect("two-solid STEP must load back");
    assert!(
        reloaded.report.valid_for_solver,
        "reloaded two-solid STEP must be valid, errors: {:?}",
        reloaded.report.errors
    );
    let expected_volume = 2.0 * single_volume;
    let rel = (reloaded.report.volume_m3 - expected_volume).abs() / expected_volume.abs();
    assert!(
        rel <= 1e-6,
        "volume must be 2x single ({}), got {} (rel {rel})",
        expected_volume,
        reloaded.report.volume_m3
    );
    let span_x = reloaded.report.bbox_max_m[0] - reloaded.report.bbox_min_m[0];
    assert_close(span_x, single_span_x + 10.0, 1e-6, "bbox x-span over both boxes");
    assert_eq!(reloaded.report.triangle_count, 24);
}
