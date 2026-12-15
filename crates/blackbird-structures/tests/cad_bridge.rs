//! CAD bridge tests: `StructMesh::from_cad_file` over a real watertight
//! STL fixture, and the native voxel→Tet4 volume mesher checked against
//! enclosed volumes. No external mesher is invoked anywhere here.

use std::path::{Path, PathBuf};

use blackbird_cad::{CadUnits, CadValidationReport, ValidatedMesh};
use blackbird_structures::{
    generate_volume_mesh, generate_volume_mesh_from_file, ElementKind, StructMesh,
};

fn fuselage_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cases/a320/fuselage.stl")
}

/// Sum of `|det| / 6` over all Tet4 elements of `mesh`.
fn tet_volume_sum(mesh: &StructMesh) -> f64 {
    mesh.elements
        .iter()
        .map(|element| {
            let p: Vec<[f64; 3]> = element.nodes.iter().map(|&node| mesh.nodes[node]).collect();
            let ab = sub(p[1], p[0]);
            let ac = sub(p[2], p[0]);
            let ad = sub(p[3], p[0]);
            dot(ab, cross(ac, ad)).abs() / 6.0
        })
        .sum()
}

/// Enclosed volume of a validated surface via the divergence theorem:
/// `V = Σ dot(v0, cross(v1, v2)) / 6` over surface triangles.
fn enclosed_volume(surface: &ValidatedMesh) -> f64 {
    surface
        .triangles
        .iter()
        .map(|triangle| {
            let v0 = surface.vertices_m[triangle[0]];
            let v1 = surface.vertices_m[triangle[1]];
            let v2 = surface.vertices_m[triangle[2]];
            dot(v0, cross(v1, v2)) / 6.0
        })
        .sum::<f64>()
        .abs()
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A unit cube `[0, 1]^3` as a hand-built validated surface (12 outward
/// triangles over 8 corners). `CadValidationReport`/`ValidatedMesh`
/// fields are public, so this is directly constructible.
fn unit_cube_surface() -> ValidatedMesh {
    let vertices_m = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2], // bottom (-z)
        [4, 5, 6],
        [4, 6, 7], // top (+z)
        [0, 1, 5],
        [0, 5, 4], // front (-y)
        [3, 7, 6],
        [3, 6, 2], // back (+y)
        [0, 4, 7],
        [0, 7, 3], // left (-x)
        [1, 2, 6],
        [1, 6, 5], // right (+x)
    ];
    ValidatedMesh {
        vertices_m,
        triangles,
        report: CadValidationReport {
            file_path: "unit_cube".to_string(),
            sha256: String::new(),
            units: CadUnits::Meters,
            triangle_count: 12,
            vertex_count: 8,
            degenerate_triangles: 0,
            boundary_edges: 0,
            non_manifold_edges: 0,
            watertight: true,
            normals_auto_flipped: false,
            volume_m3: 1.0,
            center_of_mass_m: [0.5, 0.5, 0.5],
            bbox_min_m: [0.0, 0.0, 0.0],
            bbox_max_m: [1.0, 1.0, 1.0],
            warnings: Vec::new(),
            repairs: Vec::new(),
            errors: Vec::new(),
            valid_for_solver: true,
        },
    }
}

#[test]
fn from_cad_file_loads_fuselage_surface() {
    let path = fuselage_path();
    let validated =
        blackbird_cad::load_and_validate_mesh(&path, CadUnits::Meters).expect("fuselage loads");
    assert!(
        validated.report.valid_for_solver,
        "fixture must be valid_for_solver, errors: {:?}",
        validated.report.errors
    );

    let mesh = StructMesh::from_cad_file(&path, CadUnits::Meters).expect("from_cad_file");
    let report = mesh.validate();
    assert!(report.valid, "errors: {:?}", report.errors);
    assert!(
        mesh.elements.iter().all(|e| e.kind == ElementKind::Tri3),
        "every element must be Tri3"
    );
    assert_eq!(mesh.elements.len(), validated.triangles.len());
    assert_eq!(mesh.nodes.len(), validated.vertices_m.len());
    eprintln!(
        "fuselage surface: {} nodes, {} triangles",
        mesh.nodes.len(),
        mesh.elements.len()
    );
}

#[test]
fn volume_mesh_of_fuselage_matches_enclosed_volume() {
    let path = fuselage_path();
    let surface =
        blackbird_cad::load_and_validate_mesh(&path, CadUnits::Meters).expect("fuselage loads");
    let enclosed = enclosed_volume(&surface);
    assert!(enclosed > 0.0, "enclosed volume must be positive");

    let mesh = generate_volume_mesh(&surface, 0.5).expect("volume mesh at h=0.5");
    assert!(
        mesh.elements.iter().all(|e| e.kind == ElementKind::Tet4),
        "every element must be Tet4"
    );
    let report = mesh.validate();
    assert!(report.valid, "errors: {:?}", report.errors);
    assert!(
        report.min_jacobian_or_measure > 0.0,
        "min tet measure must be positive, got {}",
        report.min_jacobian_or_measure
    );

    let tet_volume = tet_volume_sum(&mesh);
    let rel_err = (tet_volume - enclosed).abs() / enclosed;
    eprintln!(
        "fuselage volume mesh (h=0.5): {} nodes, {} tets, tet volume {:.3} m^3, \
         enclosed volume {:.3} m^3, relative error {:.3}%",
        mesh.nodes.len(),
        mesh.elements.len(),
        tet_volume,
        enclosed,
        rel_err * 100.0
    );
    assert!(
        rel_err <= 0.15,
        "tet volume {tet_volume} vs enclosed {enclosed}: relative error {rel_err} > 15%"
    );

    // The from-file convenience wrapper must agree with the in-memory path.
    let from_file =
        generate_volume_mesh_from_file(&path, CadUnits::Meters, 0.5).expect("from-file volume");
    assert_eq!(from_file.nodes.len(), mesh.nodes.len());
    assert_eq!(from_file.elements.len(), mesh.elements.len());
}

#[test]
fn volume_mesh_of_unit_box_at_h_point_one() {
    let cube = unit_cube_surface();
    let mesh = generate_volume_mesh(&cube, 0.1).expect("unit cube volume mesh");
    assert!(mesh.elements.iter().all(|e| e.kind == ElementKind::Tet4));
    let report = mesh.validate();
    assert!(report.valid, "errors: {:?}", report.errors);

    let tet_volume = tet_volume_sum(&mesh);
    let rel_err = (tet_volume - 1.0).abs();
    eprintln!(
        "unit cube volume mesh (h=0.1): {} nodes, {} tets, tet volume {tet_volume:.6}",
        mesh.nodes.len(),
        mesh.elements.len()
    );
    assert!(
        rel_err <= 0.05,
        "tet volume {tet_volume} vs 1.0: error {rel_err} > 5%"
    );
}

#[test]
fn volume_mesh_rejects_bad_spacing_and_invalid_surface() {
    let cube = unit_cube_surface();
    for bad_h in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        let err = generate_volume_mesh(&cube, bad_h).expect_err("bad h must fail");
        assert!(
            err.to_string().contains("h must be finite"),
            "h={bad_h} error should explain the spacing rule: {err}"
        );
    }

    let mut invalid = unit_cube_surface();
    invalid.report.valid_for_solver = false;
    let err = generate_volume_mesh(&invalid, 0.1).expect_err("invalid surface must fail");
    assert!(
        err.to_string().contains("valid_for_solver"),
        "error should name valid_for_solver: {err}"
    );

    // A spacing so fine the voxel cap trips must fail with guidance,
    // not attempt the allocation.
    let err = generate_volume_mesh(&cube, 1e-6).expect_err("tiny h must fail");
    assert!(
        err.to_string().contains("increase h"),
        "cap error should advise increasing h: {err}"
    );
}
