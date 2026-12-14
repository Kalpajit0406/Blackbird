//! Structures preflight checker: stops invalid meshes, unknown materials,
//! missing sections, unsupported elements, contradictory boundary conditions,
//! or unconstrained rigid-body modes before any solve runs.

use std::collections::HashMap;
use std::path::Path;

use blackbird_core::{PreflightIssue, PreflightReport};

use crate::assemble::{
    ConstraintPreset, element_by_id, expand_constraint_presets, mesh_dof_per_node,
};
use crate::material::load_material;
use crate::mesh::ElementKind;
use crate::recover::StructScene;

/// Rank tolerance for the rigid-body-mode matrix (columns are normalised to a
/// peak of 1 first, so this is a relative tolerance).
const RANK_TOL: f64 = 1e-9;

/// Rank of a `rows x 6` matrix by Gaussian elimination with partial pivoting.
fn rigid_mode_rank(rows: &[[f64; 6]]) -> usize {
    let mut m: Vec<[f64; 6]> = rows.to_vec();
    let n_rows = m.len();
    let mut rank = 0;
    for col in 0..6 {
        if rank >= n_rows {
            break;
        }
        let (pivot, best) = (rank..n_rows)
            .map(|r| (r, m[r][col].abs()))
            .fold((rank, 0.0_f64), |acc, item| if item.1 > acc.1 { item } else { acc });
        if best <= RANK_TOL {
            continue;
        }
        m.swap(rank, pivot);
        let pv = m[rank][col];
        let pivot_row = m[rank];
        for row in m.iter_mut().skip(rank + 1) {
            let f = row[col] / pv;
            if f != 0.0 {
                for (dst, src) in row.iter_mut().zip(pivot_row.iter()).skip(col) {
                    *dst -= f * src;
                }
            }
        }
        rank += 1;
    }
    rank
}

/// Nodal values of the six rigid-body modes (three translations, then rotations
/// about x, y and z) about the mesh centroid. A row is one nodal DOF; a column
/// is one rigid-body mode. Collinear or planar meshes make some columns zero,
/// so the number of *representable* rigid modes is `rigid_mode_rank(all_rows)`,
/// not always 6.
fn rigid_mode_matrix(nodes: &[[f64; 3]], dof_per_node: usize) -> Vec<[f64; 6]> {
    let n = nodes.len().max(1) as f64;
    let c = [
        nodes.iter().map(|p| p[0]).sum::<f64>() / n,
        nodes.iter().map(|p| p[1]).sum::<f64>() / n,
        nodes.iter().map(|p| p[2]).sum::<f64>() / n,
    ];
    let mut a = vec![[0.0_f64; 6]; nodes.len() * dof_per_node];
    for (i, node) in nodes.iter().enumerate() {
        let r = [node[0] - c[0], node[1] - c[1], node[2] - c[2]];
        for d in 0..dof_per_node {
            let row = i * dof_per_node + d;
            if d < 3 {
                a[row][d] = 1.0;
                // Rotation about x: e_x x r = (0, -r_z, r_y); about y: (r_z, 0, -r_x);
                // about z: (-r_y, r_x, 0). Column 3+k is rotation about axis k.
                match d {
                    0 => {
                        a[row][4] = r[2];
                        a[row][5] = -r[1];
                    }
                    1 => {
                        a[row][3] = -r[2];
                        a[row][5] = r[0];
                    }
                    _ => {
                        a[row][3] = r[1];
                        a[row][4] = -r[0];
                    }
                }
            } else if d < 6 {
                a[row][d] = 1.0;
            }
        }
    }
    // Normalise each mode so the rank test is independent of mesh size.
    for k in 0..6 {
        let peak = a.iter().map(|row| row[k].abs()).fold(0.0_f64, f64::max);
        if peak > 0.0 {
            for row in &mut a {
                row[k] /= peak;
            }
        }
    }
    a
}

pub fn preflight_struct_scene(
    scene: &StructScene,
    materials_dir: Option<&Path>,
) -> PreflightReport {
    let mut blockers = Vec::new();
    let warnings = Vec::new();

    let mesh_rep = scene.mesh.validate();
    if !mesh_rep.valid {
        blockers.push(PreflightIssue {
            code: "invalid_mesh".to_string(),
            message: format!(
                "mesh validation failed ({}); fix or regenerate the mesh before running",
                mesh_rep.errors.join("; ")
            ),
        });
    }

    match load_material(&scene.material, materials_dir) {
        Ok(mat) => {
            if let Err(err) = mat.require_isotropic_elastic() {
                blockers.push(PreflightIssue {
                    code: "missing_material_property".to_string(),
                    message: format!("{err}; provide an isotropic elastic material"),
                });
            }
        }
        Err(err) => {
            blockers.push(PreflightIssue {
                code: "missing_material".to_string(),
                message: format!("{err}; choose a valid material from materials/"),
            });
        }
    }

    let dof_per_node = mesh_dof_per_node(&scene.mesh);

    if scene.mesh.elements.iter().any(|e| e.kind == ElementKind::Quad4) {
        blockers.push(PreflightIssue {
            code: "unsupported_element".to_string(),
            message: "Quad4 elements are not assembled; use Tri3 shells, Tet4 or Hex8 solids"
                .to_string(),
        });
    }

    // Boundary-condition indices and preset axes must make sense before assembly.
    for (idx, bc) in scene.dirichlet_bcs.iter().enumerate() {
        if bc.node >= scene.mesh.nodes.len() {
            blockers.push(PreflightIssue {
                code: "bc_node_out_of_range".to_string(),
                message: format!(
                    "dirichlet_bcs[{idx}] references node {} but the mesh has {} nodes; fix the node index",
                    bc.node,
                    scene.mesh.nodes.len()
                ),
            });
        } else if bc.dof >= dof_per_node {
            blockers.push(PreflightIssue {
                code: "bc_dof_out_of_range".to_string(),
                message: format!(
                    "dirichlet_bcs[{idx}] uses local DOF {} but this mesh has {dof_per_node} DOFs per node; use 0..={}",
                    bc.dof,
                    dof_per_node - 1
                ),
            });
        }
        if !bc.value.is_finite() {
            blockers.push(PreflightIssue {
                code: "bc_value_not_finite".to_string(),
                message: format!("dirichlet_bcs[{idx}].value = {} is not finite", bc.value),
            });
        }
    }
    for (idx, preset) in scene.constraint_presets.iter().enumerate() {
        if let ConstraintPreset::Symmetry { nodes, axis } = preset {
            if *axis > 2 {
                blockers.push(PreflightIssue {
                    code: "bad_symmetry_axis".to_string(),
                    message: format!(
                        "constraint_presets[{idx}] symmetry axis = {axis}; use 0 (x), 1 (y) or 2 (z)"
                    ),
                });
            }
            if let Some(&bad) = nodes.iter().find(|&&n| n >= scene.mesh.nodes.len()) {
                blockers.push(PreflightIssue {
                    code: "bc_node_out_of_range".to_string(),
                    message: format!(
                        "constraint_presets[{idx}] references node {bad} but the mesh has {} nodes",
                        scene.mesh.nodes.len()
                    ),
                });
            }
        } else if let ConstraintPreset::Fixed { nodes } | ConstraintPreset::Pinned { nodes } = preset
        {
            if let Some(&bad) = nodes.iter().find(|&&n| n >= scene.mesh.nodes.len()) {
                blockers.push(PreflightIssue {
                    code: "bc_node_out_of_range".to_string(),
                    message: format!(
                        "constraint_presets[{idx}] references node {bad} but the mesh has {} nodes",
                        scene.mesh.nodes.len()
                    ),
                });
            }
        }
    }

    let mut all_bcs = scene.dirichlet_bcs.clone();
    all_bcs.extend(expand_constraint_presets(&scene.constraint_presets, dof_per_node));

    // Two conditions on the same (node, DOF) with different values are
    // contradictory; the solver would apply them in arbitrary order.
    let mut prescribed: HashMap<(usize, usize), f64> = HashMap::new();
    let mut conflict = None;
    for bc in &all_bcs {
        if bc.node >= scene.mesh.nodes.len() || bc.dof >= dof_per_node {
            continue;
        }
        match prescribed.get(&(bc.node, bc.dof)) {
            Some(&prev) if prev != bc.value => {
                conflict = Some((bc.node, bc.dof, prev, bc.value));
                break;
            }
            Some(_) => {}
            None => {
                prescribed.insert((bc.node, bc.dof), bc.value);
            }
        }
    }
    if let Some((node, dof, first, second)) = conflict {
        blockers.push(PreflightIssue {
            code: "conflicting_bc".to_string(),
            message: format!(
                "node {node} DOF {dof} is prescribed both {first} and {second}; keep one value"
            ),
        });
    }

    if all_bcs.is_empty() {
        blockers.push(PreflightIssue {
            code: "unconstrained_structure".to_string(),
            message: "no Dirichlet boundary conditions or constraint presets specified; constrain rigid-body modes before solving".to_string(),
        });
    } else {
        // Rigid-body check: build the six rigid-body mode shapes on the mesh
        // DOFs, project them onto the constrained DOFs, and compare ranks.
        // rank(constrained) == rank(all) means every rigid-body motion the
        // mesh can represent is restrained; a lower constrained rank leaves a
        // free mode.
        let modes = rigid_mode_matrix(&scene.mesh.nodes, dof_per_node);
        let rank_all = rigid_mode_rank(&modes);
        let constrained_rows: Vec<[f64; 6]> = all_bcs
            .iter()
            .filter(|bc| bc.node < scene.mesh.nodes.len() && bc.dof < dof_per_node)
            .map(|bc| modes[bc.node * dof_per_node + bc.dof])
            .collect();
        let rank_constrained = rigid_mode_rank(&constrained_rows);
        if rank_constrained < rank_all {
            blockers.push(PreflightIssue {
                code: "insufficient_constraints".to_string(),
                message: format!(
                    "the constraints restrain {rank_constrained} of the {rank_all} rigid-body \
                     modes this mesh can represent, so a rigid-body motion is still free; \
                     add supports (fixed/pinned) until every translation and rotation is held"
                ),
            });
        }
    }

    // Load targets and values must make sense before assembly, so that
    // `struct validate` and `struct run` agree: every check below mirrors a
    // refusal (or a former silent drop) in assemble_static_system.
    for (idx, load) in scene.point_loads.iter().enumerate() {
        if load.node >= scene.mesh.nodes.len() {
            blockers.push(PreflightIssue {
                code: "load_node_out_of_range".to_string(),
                message: format!(
                    "point_loads[{idx}] references node {} but the mesh has {} nodes; fix the node index",
                    load.node,
                    scene.mesh.nodes.len()
                ),
            });
        }
        if !load.force.iter().chain(load.moment.iter()).all(|v| v.is_finite()) {
            blockers.push(PreflightIssue {
                code: "load_not_finite".to_string(),
                message: format!(
                    "point_loads[{idx}] force {:?} moment {:?} must be finite",
                    load.force, load.moment
                ),
            });
        }
        if dof_per_node != 6 && load.moment.iter().any(|m| *m != 0.0) {
            blockers.push(PreflightIssue {
                code: "load_moment_without_rotational_dofs".to_string(),
                message: format!(
                    "point_loads[{idx}] carries moment {:?} but this mesh has {dof_per_node} \
                     DOFs per node (no rotational DOFs); use Beam2/Tri3 elements or drop the moment",
                    load.moment
                ),
            });
        }
    }
    for (idx, bl) in scene.beam_loads.iter().enumerate() {
        match element_by_id(&scene.mesh, bl.element_id) {
            Err(_) => blockers.push(PreflightIssue {
                code: "load_element_unknown".to_string(),
                message: format!(
                    "beam_loads[{idx}] names element id {} but no element has that id \
                     (loads name elements by id, not by position)",
                    bl.element_id
                ),
            }),
            Ok(elem) if elem.kind != ElementKind::Beam2 => blockers.push(PreflightIssue {
                code: "load_on_wrong_element".to_string(),
                message: format!(
                    "beam_loads[{idx}] targets element {}, which is {:?}, not a Beam2 element",
                    bl.element_id, elem.kind
                ),
            }),
            Ok(_) => {}
        }
        if !bl.force_per_m.iter().all(|v| v.is_finite()) {
            blockers.push(PreflightIssue {
                code: "load_not_finite".to_string(),
                message: format!(
                    "beam_loads[{idx}].force_per_m {:?} must be finite",
                    bl.force_per_m
                ),
            });
        }
    }
    for (idx, fp) in scene.face_pressures.iter().enumerate() {
        match element_by_id(&scene.mesh, fp.element_id) {
            Err(_) => blockers.push(PreflightIssue {
                code: "load_element_unknown".to_string(),
                message: format!(
                    "face_pressures[{idx}] names element id {} but no element has that id \
                     (loads name elements by id, not by position)",
                    fp.element_id
                ),
            }),
            Ok(elem) if elem.kind != ElementKind::Tri3 => blockers.push(PreflightIssue {
                code: "load_on_wrong_element".to_string(),
                message: format!(
                    "face_pressures[{idx}] targets element {}, which is {:?}, not a Tri3 element; \
                     the pressure would be dropped",
                    fp.element_id, elem.kind
                ),
            }),
            Ok(_) => {}
        }
        if !fp.pressure_pa.is_finite() {
            blockers.push(PreflightIssue {
                code: "load_not_finite".to_string(),
                message: format!(
                    "face_pressures[{idx}].pressure_pa = {} must be finite",
                    fp.pressure_pa
                ),
            });
        }
    }
    if let Some(g) = scene.gravity_mps2 {
        if !g.iter().all(|v| v.is_finite()) {
            blockers.push(PreflightIssue {
                code: "load_not_finite".to_string(),
                message: format!("gravity_mps2 {g:?} must be finite"),
            });
        }
    }
    if let Some(cent) = &scene.centrifugal {
        if !cent
            .omega_rad_s
            .iter()
            .chain(cent.origin_m.iter())
            .all(|v| v.is_finite())
        {
            blockers.push(PreflightIssue {
                code: "load_not_finite".to_string(),
                message: format!(
                    "centrifugal omega_rad_s {:?} origin_m {:?} must be finite",
                    cent.omega_rad_s, cent.origin_m
                ),
            });
        }
    }
    if let Some(aero) = &scene.aero_field {
        if aero.points.is_empty() {
            blockers.push(PreflightIssue {
                code: "aero_field_empty".to_string(),
                message: "aero_field is present but carries no points, so it would apply zero \
                          pressure to every shell; drop the field or supply its mapped pressures"
                    .to_string(),
            });
        } else if let Some(bad) = aero.points.iter().position(|pt| {
            !pt.pressure_pa.is_finite() || !pt.position_m.iter().all(|c| c.is_finite())
        }) {
            blockers.push(PreflightIssue {
                code: "load_not_finite".to_string(),
                message: format!(
                    "aero_field point {bad} is not finite (position {:?}, pressure {} Pa)",
                    aero.points[bad].position_m, aero.points[bad].pressure_pa
                ),
            });
        }
        if !scene.mesh.elements.iter().any(|e| e.kind == ElementKind::Tri3) {
            blockers.push(PreflightIssue {
                code: "aero_field_no_shells".to_string(),
                message: format!(
                    "aero_field maps onto Tri3 shell elements, but this mesh has no Tri3 \
                     elements ({} element(s) of other kinds); the pressure would be dropped",
                    scene.mesh.elements.len()
                ),
            });
        }
    }

    // Presence is not a load: a zero force, zero gravity or zero pressure
    // used to satisfy this check and produce a completed all-zero result.
    let has_effective_load = scene
        .point_loads
        .iter()
        .any(|l| l.force.iter().chain(l.moment.iter()).any(|v| *v != 0.0))
        || scene
            .beam_loads
            .iter()
            .any(|l| l.force_per_m.iter().any(|v| *v != 0.0))
        || scene.face_pressures.iter().any(|l| l.pressure_pa != 0.0)
        || scene
            .aero_field
            .as_ref()
            .is_some_and(|a| a.points.iter().any(|pt| pt.pressure_pa != 0.0))
        || scene.gravity_mps2.is_some_and(|g| g.iter().any(|v| *v != 0.0))
        || scene
            .centrifugal
            .as_ref()
            .is_some_and(|c| c.omega_rad_s.iter().any(|v| *v != 0.0));
    if !has_effective_load && all_bcs.iter().all(|b| b.value == 0.0) {
        blockers.push(PreflightIssue {
            code: "no_loads_or_prescribed_displacements".to_string(),
            message: "scene has no non-zero load and no non-zero prescribed displacement; \
                      add a load or prescribed BC (a zero force/gravity/pressure is not a load)"
                .to_string(),
        });
    }

    let sec = scene.effective_sections();
    if scene.mesh.elements.iter().any(|e| e.kind == ElementKind::Bar2)
        && sec.bar_area_m2.map(|a| !a.is_finite() || a <= 0.0).unwrap_or(true)
    {
        blockers.push(PreflightIssue {
            code: "invalid_section".to_string(),
            message: "bar_area_m2 must be finite and positive for Bar2 elements".to_string(),
        });
    }
    if scene.mesh.elements.iter().any(|e| e.kind == ElementKind::Beam2) {
        match &sec.beam_section {
            None => blockers.push(PreflightIssue {
                code: "missing_beam_section".to_string(),
                message: "sections.beam_section must be provided for Beam2 elements".to_string(),
            }),
            // Presence alone used to pass: iy_m4 = 0 validated clean and
            // failed only inside the solve, and cz_m < 0 never failed at
            // all — it silently shrank the reported peak stress.
            Some(beam_section) => {
                if let Err(err) = beam_section.validate() {
                    blockers.push(PreflightIssue {
                        code: "invalid_beam_section".to_string(),
                        message: format!("sections.beam_section: {err}"),
                    });
                }
            }
        }
    }
    if scene.mesh.elements.iter().any(|e| e.kind == ElementKind::Tri3)
        && sec
            .shell_thickness_m
            .map(|t| !t.is_finite() || t <= 0.0)
            .unwrap_or(true)
    {
        blockers.push(PreflightIssue {
            code: "missing_shell_thickness".to_string(),
            message: "sections.shell_thickness_m must be finite and positive for Tri3 shell elements".to_string(),
        });
    }

    let ok = blockers.is_empty();
    let summary = if ok {
        format!("structures scene '{}' passed preflight", scene.case_name)
    } else {
        format!(
            "structures scene '{}' blocked by {} issue(s)",
            scene.case_name,
            blockers.len()
        )
    };

    PreflightReport {
        ok,
        blockers,
        warnings,
        summary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assemble::{ConstraintPreset, DirichletBc, SectionConfig};
    use crate::mesh::{ElementRecord, StructMesh};

    fn materials_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("materials")
    }

    fn scene_with(
        nodes: Vec<[f64; 3]>,
        elements: Vec<ElementRecord>,
        bcs: Vec<DirichletBc>,
        presets: Vec<ConstraintPreset>,
        sections: SectionConfig,
    ) -> StructScene {
        StructScene {
            schema_version: blackbird_core::scene::CURRENT_SCHEMA_VERSION.to_string(),
            case_name: "preflight_test".to_string(),
            seed: 0,
            analysis: crate::recover::StructAnalysisKind::LinearStatic,
            material: "Steel 4340".to_string(),
            bar_area_m2: 1.0e-4,
            sections,
            mesh: StructMesh {
                nodes,
                elements,
                node_sets: HashMap::new(),
                element_sets: HashMap::new(),
            },
            dirichlet_bcs: bcs,
            constraint_presets: presets,
            point_loads: vec![crate::assemble::PointLoad {
                node: 1,
                force: [0.0, -1.0, 0.0],
                moment: [0.0; 3],
            }],
            beam_loads: Vec::new(),
            face_pressures: Vec::new(),
            aero_field: None,
            gravity_mps2: None,
            centrifugal: None,
        }
    }

    fn beam_mesh(n: usize) -> (Vec<[f64; 3]>, Vec<ElementRecord>) {
        let nodes = (0..=n).map(|i| [i as f64 / n as f64, 0.0, 0.0]).collect();
        let elements = (0..n)
            .map(|i| ElementRecord {
                id: i,
                kind: ElementKind::Beam2,
                nodes: vec![i, i + 1],
                physical_tag: None,
            })
            .collect();
        (nodes, elements)
    }

    fn beam_sections() -> SectionConfig {
        SectionConfig {
            bar_area_m2: None,
            beam_section: Some(crate::element::BeamSection::rectangular(0.1, 0.1)),
            shell_thickness_m: None,
        }
    }

    fn codes(report: &PreflightReport) -> Vec<&str> {
        report.blockers.iter().map(|b| b.code.as_str()).collect()
    }

    #[test]
    fn full_fix_is_accepted_and_a_single_node_fix_is_rejected() {
        let (nodes, elements) = beam_mesh(4);
        let fixed = scene_with(
            nodes.clone(),
            elements.clone(),
            (0..6).map(|dof| DirichletBc { node: 0, dof, value: 0.0 }).collect(),
            Vec::new(),
            beam_sections(),
        );
        let report = preflight_struct_scene(&fixed, Some(&materials_dir()));
        assert!(report.ok, "fully fixed cantilever blocked: {:?}", codes(&report));

        // Constraining only one node's three translations leaves free rotations.
        let pinned = scene_with(
            nodes,
            elements,
            (0..3).map(|dof| DirichletBc { node: 0, dof, value: 0.0 }).collect(),
            Vec::new(),
            beam_sections(),
        );
        let report = preflight_struct_scene(&pinned, Some(&materials_dir()));
        assert!(codes(&report).contains(&"insufficient_constraints"), "{:?}", codes(&report));
    }

    #[test]
    fn a_collinear_bar_needs_five_not_six_constraints() {
        // Rotation about the bar axis produces no nodal displacement, so it is
        // not a representable rigid-body mode and must not be demanded.
        let nodes = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let elements = vec![ElementRecord {
            id: 0,
            kind: ElementKind::Bar2,
            nodes: vec![0, 1],
            physical_tag: None,
        }];
        let bcs = vec![
            DirichletBc { node: 0, dof: 0, value: 0.0 },
            DirichletBc { node: 0, dof: 1, value: 0.0 },
            DirichletBc { node: 0, dof: 2, value: 0.0 },
            DirichletBc { node: 1, dof: 1, value: 0.0 },
            DirichletBc { node: 1, dof: 2, value: 0.0 },
        ];
        let scene = scene_with(nodes, elements, bcs, Vec::new(), SectionConfig::default());
        let report = preflight_struct_scene(&scene, Some(&materials_dir()));
        assert!(report.ok, "free bar blocked: {:?}", codes(&report));
    }

    #[test]
    fn conflicting_and_out_of_range_bcs_are_blocked() {
        let (nodes, elements) = beam_mesh(2);
        let conflicting = scene_with(
            nodes.clone(),
            elements.clone(),
            vec![
                DirichletBc { node: 0, dof: 0, value: 0.0 },
                DirichletBc { node: 0, dof: 0, value: 1e-3 },
                DirichletBc { node: 0, dof: 1, value: 0.0 },
                DirichletBc { node: 0, dof: 2, value: 0.0 },
                DirichletBc { node: 0, dof: 3, value: 0.0 },
                DirichletBc { node: 0, dof: 4, value: 0.0 },
                DirichletBc { node: 0, dof: 5, value: 0.0 },
            ],
            Vec::new(),
            beam_sections(),
        );
        let report = preflight_struct_scene(&conflicting, Some(&materials_dir()));
        assert!(codes(&report).contains(&"conflicting_bc"), "{:?}", codes(&report));

        let oob = scene_with(
            nodes,
            elements,
            vec![DirichletBc { node: 99, dof: 0, value: 0.0 }],
            Vec::new(),
            beam_sections(),
        );
        let report = preflight_struct_scene(&oob, Some(&materials_dir()));
        assert!(codes(&report).contains(&"bc_node_out_of_range"), "{:?}", codes(&report));
    }

    #[test]
    fn symmetry_axis_and_quad4_are_blocked() {
        let (nodes, elements) = beam_mesh(2);
        let bad_axis = scene_with(
            nodes.clone(),
            elements.clone(),
            Vec::new(),
            vec![ConstraintPreset::Symmetry { nodes: vec![0], axis: 7 }],
            beam_sections(),
        );
        let report = preflight_struct_scene(&bad_axis, Some(&materials_dir()));
        assert!(codes(&report).contains(&"bad_symmetry_axis"), "{:?}", codes(&report));

        let quad = scene_with(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            vec![ElementRecord {
                id: 0,
                kind: ElementKind::Quad4,
                nodes: vec![0, 1, 2, 3],
                physical_tag: None,
            }],
            Vec::new(),
            Vec::new(),
            SectionConfig::default(),
        );
        let report = preflight_struct_scene(&quad, Some(&materials_dir()));
        assert!(codes(&report).contains(&"unsupported_element"), "{:?}", codes(&report));
    }

    #[test]
    fn rank_check_counts_distinct_dofs_not_bc_entries() {
        // Three entries all prescribing the same (node, DOF) restrain one mode,
        // not three; the old entry-count heuristic accepted this.
        let (nodes, elements) = beam_mesh(2);
        let scene = scene_with(
            nodes,
            elements,
            vec![
                DirichletBc { node: 0, dof: 0, value: 0.0 },
                DirichletBc { node: 0, dof: 0, value: 0.0 },
                DirichletBc { node: 0, dof: 0, value: 0.0 },
            ],
            Vec::new(),
            beam_sections(),
        );
        let report = preflight_struct_scene(&scene, Some(&materials_dir()));
        assert!(codes(&report).contains(&"insufficient_constraints"), "{:?}", codes(&report));
    }

    fn fixed_cantilever() -> StructScene {
        let (nodes, elements) = beam_mesh(2);
        scene_with(
            nodes,
            elements,
            Vec::new(),
            vec![ConstraintPreset::Fixed { nodes: vec![0] }],
            beam_sections(),
        )
    }

    #[test]
    fn invalid_beam_section_values_are_blocked_by_field_name() {
        // iy_m4 = 0 used to validate clean and fail only inside the solve;
        // cz_m < 0 never failed at all and shrank the reported stress.
        for mutate in [
            (|s: &mut crate::element::BeamSection| s.iy_m4 = 0.0) as fn(&mut _),
            |s: &mut crate::element::BeamSection| s.cz_m = -0.05,
            |s: &mut crate::element::BeamSection| s.area_m2 = f64::NAN,
        ] {
            let mut scene = fixed_cantilever();
            mutate(scene.sections.beam_section.as_mut().unwrap());
            let report = preflight_struct_scene(&scene, Some(&materials_dir()));
            assert!(
                codes(&report).contains(&"invalid_beam_section"),
                "{:?}",
                codes(&report)
            );
        }
        let report = preflight_struct_scene(&fixed_cantilever(), Some(&materials_dir()));
        assert!(report.ok, "valid cantilever blocked: {:?}", codes(&report));
    }

    #[test]
    fn bad_load_targets_are_blocked_before_solving() {
        // Point load on a node that does not exist.
        let mut scene = fixed_cantilever();
        scene.point_loads[0].node = 99;
        let report = preflight_struct_scene(&scene, Some(&materials_dir()));
        assert!(codes(&report).contains(&"load_node_out_of_range"), "{:?}", codes(&report));

        // Face pressure on a Beam2: used to be dropped silently, run
        // completing with an all-zero result.
        let mut scene = fixed_cantilever();
        scene.point_loads.clear();
        scene.face_pressures = vec![crate::assemble::FacePressureLoad {
            element_id: 0,
            pressure_pa: 1000.0,
        }];
        let report = preflight_struct_scene(&scene, Some(&materials_dir()));
        assert!(codes(&report).contains(&"load_on_wrong_element"), "{:?}", codes(&report));

        // Beam load naming an id no element has.
        let mut scene = fixed_cantilever();
        scene.point_loads.clear();
        scene.beam_loads = vec![crate::assemble::DistributedBeamLoad {
            element_id: 105,
            force_per_m: [0.0, 0.0, -100.0],
        }];
        let report = preflight_struct_scene(&scene, Some(&materials_dir()));
        assert!(codes(&report).contains(&"load_element_unknown"), "{:?}", codes(&report));

        // Moment on a translational (Bar2) mesh has no rotational DOF.
        let mut scene = scene_with(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            vec![ElementRecord {
                id: 0,
                kind: ElementKind::Bar2,
                nodes: vec![0, 1],
                physical_tag: None,
            }],
            vec![
                DirichletBc { node: 0, dof: 0, value: 0.0 },
                DirichletBc { node: 0, dof: 1, value: 0.0 },
                DirichletBc { node: 0, dof: 2, value: 0.0 },
                DirichletBc { node: 1, dof: 1, value: 0.0 },
                DirichletBc { node: 1, dof: 2, value: 0.0 },
            ],
            Vec::new(),
            SectionConfig::default(),
        );
        scene.point_loads[0].moment = [0.0, 0.0, 10.0];
        let report = preflight_struct_scene(&scene, Some(&materials_dir()));
        assert!(
            codes(&report).contains(&"load_moment_without_rotational_dofs"),
            "{:?}",
            codes(&report)
        );
    }

    #[test]
    fn a_zero_load_is_not_a_load() {
        // Presence used to satisfy the load check: a zero force (or zero
        // gravity) produced a completed all-zero result.
        let mut scene = fixed_cantilever();
        scene.point_loads[0].force = [0.0; 3];
        let report = preflight_struct_scene(&scene, Some(&materials_dir()));
        assert!(
            codes(&report).contains(&"no_loads_or_prescribed_displacements"),
            "{:?}",
            codes(&report)
        );

        let mut scene = fixed_cantilever();
        scene.point_loads.clear();
        scene.gravity_mps2 = Some([0.0, 0.0, 0.0]);
        let report = preflight_struct_scene(&scene, Some(&materials_dir()));
        assert!(
            codes(&report).contains(&"no_loads_or_prescribed_displacements"),
            "{:?}",
            codes(&report)
        );
    }
}
