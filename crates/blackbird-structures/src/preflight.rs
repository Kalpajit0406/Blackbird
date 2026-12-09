//! Structures preflight checker: stops invalid meshes, unknown materials,
//! missing sections, or unconstrained rigid-body modes before any solve runs.

use std::path::Path;

use blackbird_core::{PreflightIssue, PreflightReport};

use crate::assemble::{expand_constraint_presets, mesh_dof_per_node};
use crate::material::load_material;
use crate::mesh::ElementKind;
use crate::recover::StructScene;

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
    let mut all_bcs = scene.dirichlet_bcs.clone();
    all_bcs.extend(expand_constraint_presets(&scene.constraint_presets, dof_per_node));

    if all_bcs.is_empty() {
        blockers.push(PreflightIssue {
            code: "unconstrained_structure".to_string(),
            message: "no Dirichlet boundary conditions or constraint presets specified; constrain rigid-body modes before solving".to_string(),
        });
    } else if all_bcs.len() < 3 {
        blockers.push(PreflightIssue {
            code: "insufficient_constraints".to_string(),
            message: "fewer than 3 constrained DOFs leaves rigid-body motion unconstrained; add fixed/pinned/symmetry BCs".to_string(),
        });
    }

    let has_loads = !scene.point_loads.is_empty()
        || !scene.beam_loads.is_empty()
        || !scene.face_pressures.is_empty()
        || scene.aero_field.is_some()
        || scene.gravity_mps2.is_some()
        || scene.centrifugal.is_some();
    if !has_loads && all_bcs.iter().all(|b| b.value == 0.0) {
        blockers.push(PreflightIssue {
            code: "no_loads_or_prescribed_displacements".to_string(),
            message: "scene has zero loads and zero non-zero prescribed displacements; add a load or prescribed BC".to_string(),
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
    if scene.mesh.elements.iter().any(|e| e.kind == ElementKind::Beam2) && sec.beam_section.is_none()
    {
        blockers.push(PreflightIssue {
            code: "missing_beam_section".to_string(),
            message: "sections.beam_section must be provided for Beam2 elements".to_string(),
        });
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
