//! Structures preflight checker: stops invalid meshes, unknown materials,
//! or unconstrained models before any solve runs.

use std::path::Path;

use blackbird_core::{PreflightIssue, PreflightReport};

use crate::material::load_material;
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

    if scene.dirichlet_bcs.is_empty() {
        blockers.push(PreflightIssue {
            code: "unconstrained_structure".to_string(),
            message: "no Dirichlet boundary conditions specified; constrain rigid-body modes before solving".to_string(),
        });
    }

    if !scene.bar_area_m2.is_finite() || scene.bar_area_m2 <= 0.0 {
        blockers.push(PreflightIssue {
            code: "invalid_section".to_string(),
            message: "bar_area_m2 must be finite and positive".to_string(),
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
