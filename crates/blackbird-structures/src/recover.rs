//! Structures scene contract, preflight-checked run driver, stress/strain
//! recovery, and deterministic SHA-256 receipts.

use std::path::Path;

use blackbird_core::scene::{CURRENT_SCHEMA_VERSION, sha256_hex};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assemble::{AssembleError, DirichletBc, PointLoad, assemble_truss_system};
use crate::element::{ElementError, bar2_recover_axial};
use crate::material::{MaterialError, load_material};
use crate::mesh::{ElementKind, MeshError, StructMesh};
use crate::preflight::preflight_struct_scene;
use crate::solve::{SolveError, solve_linear_system};

#[derive(Debug, Error)]
pub enum RecoverError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported scene schema_version '{0}' (max supported '{CURRENT_SCHEMA_VERSION}')")]
    UnsupportedSchemaVersion(String),
    #[error("preflight blocker {code}: {message}")]
    Preflight { code: String, message: String },
    #[error(transparent)]
    Material(#[from] MaterialError),
    #[error(transparent)]
    Mesh(#[from] MeshError),
    #[error(transparent)]
    Assemble(#[from] AssembleError),
    #[error(transparent)]
    Element(#[from] ElementError),
    #[error(transparent)]
    Solve(#[from] SolveError),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum StructAnalysisKind {
    #[default]
    TrussLinearStatic,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StructScene {
    pub schema_version: String,
    pub case_name: String,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub analysis: StructAnalysisKind,
    pub material: String,
    #[serde(default = "default_bar_area")]
    pub bar_area_m2: f64,
    pub mesh: StructMesh,
    #[serde(default)]
    pub dirichlet_bcs: Vec<DirichletBc>,
    #[serde(default)]
    pub point_loads: Vec<PointLoad>,
}

fn default_bar_area() -> f64 {
    1.0e-4
}

impl StructScene {
    pub fn from_json_str(raw: &str) -> Result<Self, RecoverError> {
        let scene: Self = serde_json::from_str(raw)?;
        if scene.schema_version != CURRENT_SCHEMA_VERSION {
            return Err(RecoverError::UnsupportedSchemaVersion(scene.schema_version));
        }
        Ok(scene)
    }

    pub fn canonical_hash(&self) -> Result<String, RecoverError> {
        let bytes = serde_json::to_vec(self)?;
        Ok(sha256_hex(&bytes))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ElementStressResult {
    pub element_id: usize,
    pub axial_strain: f64,
    pub axial_stress_pa: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StructResults {
    pub max_displacement_m: f64,
    pub max_abs_axial_stress_pa: f64,
    pub min_safety_factor_yield: Option<f64>,
    pub reaction_sum_n: [f64; 3],
    pub applied_load_sum_n: [f64; 3],
    pub nodal_displacements_m: Vec<[f64; 3]>,
    pub element_stresses: Vec<ElementStressResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StructReceipt {
    pub run_id: String,
    pub scene_hash: String,
    pub solver: String,
    pub solver_version: String,
    pub seed: u64,
    pub status: String,
    pub results_hash: String,
    pub max_displacement_m: f64,
    pub max_abs_axial_stress_pa: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StructRunOutput {
    pub receipt: StructReceipt,
    pub results: StructResults,
}

pub fn run_struct_scene(
    scene: &StructScene,
    materials_dir: Option<&Path>,
) -> Result<StructRunOutput, RecoverError> {
    let report = preflight_struct_scene(scene, materials_dir);
    if let Some(first) = report.blockers.first() {
        return Err(RecoverError::Preflight {
            code: first.code.clone(),
            message: first.message.clone(),
        });
    }

    let mat = load_material(&scene.material, materials_dir)?;
    let el = mat.require_isotropic_elastic()?;
    let sys = assemble_truss_system(
        &scene.mesh,
        &mat,
        scene.bar_area_m2,
        &scene.dirichlet_bcs,
        &scene.point_loads,
    )?;
    let sol = solve_linear_system(&sys)?;

    let mut nodal_displacements_m = Vec::with_capacity(scene.mesh.nodes.len());
    let mut max_displacement_m = 0.0_f64;
    for i in 0..scene.mesh.nodes.len() {
        let u = [
            sol.displacements[i * 3],
            sol.displacements[i * 3 + 1],
            sol.displacements[i * 3 + 2],
        ];
        let mag = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        max_displacement_m = max_displacement_m.max(mag);
        nodal_displacements_m.push(u);
    }

    let mut element_stresses = Vec::with_capacity(scene.mesh.elements.len());
    let mut max_abs_axial_stress_pa = 0.0_f64;
    for elem in &scene.mesh.elements {
        if elem.kind == ElementKind::Bar2 {
            let n0 = elem.nodes[0];
            let n1 = elem.nodes[1];
            let (strain, stress) = bar2_recover_axial(
                scene.mesh.nodes[n0],
                scene.mesh.nodes[n1],
                nodal_displacements_m[n0],
                nodal_displacements_m[n1],
                el.e_pa,
            )?;
            max_abs_axial_stress_pa = max_abs_axial_stress_pa.max(stress.abs());
            element_stresses.push(ElementStressResult {
                element_id: elem.id,
                axial_strain: strain,
                axial_stress_pa: stress,
            });
        }
    }

    let mut reaction_sum_n = [0.0_f64; 3];
    for i in 0..scene.mesh.nodes.len() {
        reaction_sum_n[0] += sol.reactions[i * 3];
        reaction_sum_n[1] += sol.reactions[i * 3 + 1];
        reaction_sum_n[2] += sol.reactions[i * 3 + 2];
    }

    let mut applied_load_sum_n = [0.0_f64; 3];
    for load in &scene.point_loads {
        applied_load_sum_n[0] += load.force[0];
        applied_load_sum_n[1] += load.force[1];
        applied_load_sum_n[2] += load.force[2];
    }

    let min_safety_factor_yield = mat.strength.and_then(|s| {
        if max_abs_axial_stress_pa > 0.0 {
            Some(s.yield_pa / max_abs_axial_stress_pa)
        } else {
            None
        }
    });

    let results = StructResults {
        max_displacement_m,
        max_abs_axial_stress_pa,
        min_safety_factor_yield,
        reaction_sum_n,
        applied_load_sum_n,
        nodal_displacements_m,
        element_stresses,
    };

    let scene_hash = scene.canonical_hash()?;
    let results_hash = sha256_hex(&serde_json::to_vec(&results)?);
    let run_id = format!("struct-{}", &scene_hash[..12]);
    let receipt = StructReceipt {
        run_id,
        scene_hash,
        solver: "truss_linear_static".to_string(),
        solver_version: env!("CARGO_PKG_VERSION").to_string(),
        seed: scene.seed,
        status: "completed".to_string(),
        results_hash,
        max_displacement_m,
        max_abs_axial_stress_pa,
    };

    Ok(StructRunOutput { receipt, results })
}
