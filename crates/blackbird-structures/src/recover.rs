//! Structures scene contract, preflight-checked run driver, stress/strain
//! recovery (von Mises, principal stresses, Tresca, FoS, load-path summary),
//! and deterministic SHA-256 receipts.

use std::path::Path;

use blackbird_core::scene::{CURRENT_SCHEMA_VERSION, sha256_hex};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assemble::{
    AeroPressureField, AssembleError, CentrifugalLoad, ConstraintPreset, DirichletBc,
    DistributedBeamLoad, FacePressureLoad, PointLoad, SectionConfig, assemble_static_system,
    mesh_dof_per_node,
};
use crate::element::{
    ElementError, bar2_recover_axial, beam2_recover_max_stress, hex8_recover_center_stress,
    stress_invariants, tet4_recover_stress, tri3_shell_recover_stress,
};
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
    LinearStatic,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
// Unknown fields are refused, not dropped: a typo'd key beside the
// correct one used to parse and solve as if it had never been written.
#[serde(deny_unknown_fields)]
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
    #[serde(default)]
    pub sections: SectionConfig,
    pub mesh: StructMesh,
    #[serde(default)]
    pub dirichlet_bcs: Vec<DirichletBc>,
    #[serde(default)]
    pub constraint_presets: Vec<ConstraintPreset>,
    #[serde(default)]
    pub point_loads: Vec<PointLoad>,
    #[serde(default)]
    pub beam_loads: Vec<DistributedBeamLoad>,
    #[serde(default)]
    pub face_pressures: Vec<FacePressureLoad>,
    #[serde(default)]
    pub aero_field: Option<AeroPressureField>,
    #[serde(default)]
    pub gravity_mps2: Option<[f64; 3]>,
    #[serde(default)]
    pub centrifugal: Option<CentrifugalLoad>,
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

    pub fn effective_sections(&self) -> SectionConfig {
        let mut s = self.sections.clone();
        if s.bar_area_m2.is_none() {
            s.bar_area_m2 = Some(self.bar_area_m2);
        }
        s
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ElementStressResult {
    pub element_id: usize,
    pub axial_strain: f64,
    pub axial_stress_pa: f64,
    pub von_mises_pa: f64,
    pub principal_stresses_pa: [f64; 3],
    pub tresca_pa: f64,
    pub voigt_stress_pa: [f64; 6],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoadPathSummary {
    pub top_element_ids: Vec<usize>,
    pub peak_von_mises_pa: f64,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StructResults {
    pub max_displacement_m: f64,
    pub max_abs_axial_stress_pa: f64,
    pub max_von_mises_pa: f64,
    pub min_safety_factor_yield: Option<f64>,
    pub reaction_sum_n: [f64; 3],
    pub applied_load_sum_n: [f64; 3],
    pub nodal_displacements_m: Vec<[f64; 3]>,
    pub element_stresses: Vec<ElementStressResult>,
    pub load_path: LoadPathSummary,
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
    pub max_von_mises_pa: f64,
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
    let sec = scene.effective_sections();
    let dof_per_node = mesh_dof_per_node(&scene.mesh);

    let sys = assemble_static_system(
        &scene.mesh,
        &mat,
        &sec,
        &scene.dirichlet_bcs,
        &scene.constraint_presets,
        &scene.point_loads,
        &scene.beam_loads,
        &scene.face_pressures,
        scene.aero_field.as_ref(),
        scene.gravity_mps2,
        scene.centrifugal.as_ref(),
    )?;
    let sol = solve_linear_system(&sys)?;

    let mut nodal_displacements_m = Vec::with_capacity(scene.mesh.nodes.len());
    let mut max_displacement_m = 0.0_f64;
    for i in 0..scene.mesh.nodes.len() {
        let u = [
            sol.displacements[i * dof_per_node],
            sol.displacements[i * dof_per_node + 1],
            sol.displacements[i * dof_per_node + 2],
        ];
        let mag = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        max_displacement_m = max_displacement_m.max(mag);
        nodal_displacements_m.push(u);
    }

    let mut element_stresses = Vec::with_capacity(scene.mesh.elements.len());
    let mut max_abs_axial_stress_pa = 0.0_f64;
    let mut max_von_mises_pa = 0.0_f64;

    for elem in &scene.mesh.elements {
        match elem.kind {
            ElementKind::Bar2 => {
                let n0 = elem.nodes[0];
                let n1 = elem.nodes[1];
                let (strain, stress) = bar2_recover_axial(
                    scene.mesh.nodes[n0],
                    scene.mesh.nodes[n1],
                    nodal_displacements_m[n0],
                    nodal_displacements_m[n1],
                    el.e_pa,
                )?;
                let voigt = [stress, 0.0, 0.0, 0.0, 0.0, 0.0];
                let (vm, prin, tresca) = stress_invariants(voigt);
                max_abs_axial_stress_pa = max_abs_axial_stress_pa.max(stress.abs());
                max_von_mises_pa = max_von_mises_pa.max(vm);
                element_stresses.push(ElementStressResult {
                    element_id: elem.id,
                    axial_strain: strain,
                    axial_stress_pa: stress,
                    von_mises_pa: vm,
                    principal_stresses_pa: prin,
                    tresca_pa: tresca,
                    voigt_stress_pa: voigt,
                });
            }
            ElementKind::Beam2 => {
                let bsec = sec
                    .beam_section
                    .ok_or(AssembleError::MissingSection("beam_section"))?;
                let n0 = elem.nodes[0];
                let n1 = elem.nodes[1];
                let mut u12 = [0.0_f64; 12];
                for d in 0..6 {
                    u12[d] = sol.displacements[n0 * 6 + d];
                    u12[6 + d] = sol.displacements[n1 * 6 + d];
                }
                let sigma = beam2_recover_max_stress(
                    scene.mesh.nodes[n0],
                    scene.mesh.nodes[n1],
                    u12,
                    el.e_pa,
                    bsec,
                )?;
                let voigt = [sigma, 0.0, 0.0, 0.0, 0.0, 0.0];
                let (vm, prin, tresca) = stress_invariants(voigt);
                max_abs_axial_stress_pa = max_abs_axial_stress_pa.max(sigma.abs());
                max_von_mises_pa = max_von_mises_pa.max(vm);
                element_stresses.push(ElementStressResult {
                    element_id: elem.id,
                    axial_strain: sigma / el.e_pa,
                    axial_stress_pa: sigma,
                    von_mises_pa: vm,
                    principal_stresses_pa: prin,
                    tresca_pa: tresca,
                    voigt_stress_pa: voigt,
                });
            }
            ElementKind::Tet4 => {
                let pts = [
                    scene.mesh.nodes[elem.nodes[0]],
                    scene.mesh.nodes[elem.nodes[1]],
                    scene.mesh.nodes[elem.nodes[2]],
                    scene.mesh.nodes[elem.nodes[3]],
                ];
                let mut u12 = [0.0_f64; 12];
                for (a, &nid) in elem.nodes.iter().enumerate() {
                    for d in 0..3 {
                        u12[a * 3 + d] = sol.displacements[nid * dof_per_node + d];
                    }
                }
                let voigt = tet4_recover_stress(pts, u12, el.e_pa, el.nu)?;
                let (vm, prin, tresca) = stress_invariants(voigt);
                max_abs_axial_stress_pa = max_abs_axial_stress_pa.max(voigt[0].abs());
                max_von_mises_pa = max_von_mises_pa.max(vm);
                element_stresses.push(ElementStressResult {
                    element_id: elem.id,
                    axial_strain: voigt[0] / el.e_pa,
                    axial_stress_pa: voigt[0],
                    von_mises_pa: vm,
                    principal_stresses_pa: prin,
                    tresca_pa: tresca,
                    voigt_stress_pa: voigt,
                });
            }
            ElementKind::Hex8 => {
                let mut pts = [[0.0_f64; 3]; 8];
                let mut u24 = [0.0_f64; 24];
                for (a, &nid) in elem.nodes.iter().enumerate() {
                    pts[a] = scene.mesh.nodes[nid];
                    for d in 0..3 {
                        u24[a * 3 + d] = sol.displacements[nid * dof_per_node + d];
                    }
                }
                let voigt = hex8_recover_center_stress(pts, u24, el.e_pa, el.nu)?;
                let (vm, prin, tresca) = stress_invariants(voigt);
                max_abs_axial_stress_pa = max_abs_axial_stress_pa.max(voigt[0].abs());
                max_von_mises_pa = max_von_mises_pa.max(vm);
                element_stresses.push(ElementStressResult {
                    element_id: elem.id,
                    axial_strain: voigt[0] / el.e_pa,
                    axial_stress_pa: voigt[0],
                    von_mises_pa: vm,
                    principal_stresses_pa: prin,
                    tresca_pa: tresca,
                    voigt_stress_pa: voigt,
                });
            }
            ElementKind::Tri3 => {
                let thickness = sec
                    .shell_thickness_m
                    .ok_or(AssembleError::MissingSection("shell_thickness_m"))?;
                let n0 = elem.nodes[0];
                let n1 = elem.nodes[1];
                let n2 = elem.nodes[2];
                let mut u18 = [0.0_f64; 18];
                for (a, nid) in [n0, n1, n2].iter().enumerate() {
                    for d in 0..6 {
                        u18[a * 6 + d] = sol.displacements[nid * dof_per_node + d];
                    }
                }
                let (voigt, eps_axial) = tri3_shell_recover_stress(
                    scene.mesh.nodes[n0],
                    scene.mesh.nodes[n1],
                    scene.mesh.nodes[n2],
                    u18,
                    el.e_pa,
                    el.nu,
                    thickness,
                )?;
                let (vm, prin, tresca) = stress_invariants(voigt);
                max_abs_axial_stress_pa = max_abs_axial_stress_pa.max(voigt[0].abs());
                max_von_mises_pa = max_von_mises_pa.max(vm);
                element_stresses.push(ElementStressResult {
                    element_id: elem.id,
                    axial_strain: eps_axial,
                    axial_stress_pa: voigt[0],
                    von_mises_pa: vm,
                    principal_stresses_pa: prin,
                    tresca_pa: tresca,
                    voigt_stress_pa: voigt,
                });
            }
            ElementKind::Quad4 => {
                // Quad4 is rejected by the assembler; recovering a stress for an
                // element that was never assembled would be a fabricated number.
                return Err(RecoverError::Assemble(AssembleError::UnsupportedElement(
                    ElementKind::Quad4,
                )));
            }
        }
    }

    let mut reaction_sum_n = [0.0_f64; 3];
    for i in 0..scene.mesh.nodes.len() {
        reaction_sum_n[0] += sol.reactions[i * dof_per_node];
        reaction_sum_n[1] += sol.reactions[i * dof_per_node + 1];
        reaction_sum_n[2] += sol.reactions[i * dof_per_node + 2];
    }

    let mut applied_load_sum_n = [0.0_f64; 3];
    for i in 0..scene.mesh.nodes.len() {
        applied_load_sum_n[0] += sys.f_global[i * dof_per_node];
        applied_load_sum_n[1] += sys.f_global[i * dof_per_node + 1];
        applied_load_sum_n[2] += sys.f_global[i * dof_per_node + 2];
    }

    let peak_stress = max_von_mises_pa.max(max_abs_axial_stress_pa);
    let min_safety_factor_yield = mat.strength.as_ref().and_then(|s| {
        if peak_stress > 0.0 {
            Some(s.yield_pa / peak_stress)
        } else {
            None
        }
    });

    let mut ranked: Vec<(usize, f64)> = element_stresses
        .iter()
        .map(|e| (e.element_id, e.von_mises_pa))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top_element_ids: Vec<usize> = ranked.iter().take(5).map(|x| x.0).collect();
    let load_path = LoadPathSummary {
        top_element_ids: top_element_ids.clone(),
        peak_von_mises_pa: max_von_mises_pa,
        summary: format!(
            "peak von Mises {:.3} MPa; primary load path carried by elements {:?}",
            max_von_mises_pa * 1e-6,
            top_element_ids
        ),
    };

    let results = StructResults {
        max_displacement_m,
        max_abs_axial_stress_pa,
        max_von_mises_pa,
        min_safety_factor_yield,
        reaction_sum_n,
        applied_load_sum_n,
        nodal_displacements_m,
        element_stresses,
        load_path,
    };

    let scene_hash = scene.canonical_hash()?;
    let results_hash = sha256_hex(&serde_json::to_vec(&results)?);
    let run_id = format!("struct-{}", &scene_hash[..12]);
    let solver_name = match scene.analysis {
        StructAnalysisKind::TrussLinearStatic => "truss_linear_static",
        StructAnalysisKind::LinearStatic => "linear_static",
    };
    let receipt = StructReceipt {
        run_id,
        scene_hash,
        solver: solver_name.to_string(),
        solver_version: env!("CARGO_PKG_VERSION").to_string(),
        seed: scene.seed,
        status: "completed".to_string(),
        results_hash,
        max_displacement_m,
        max_abs_axial_stress_pa,
        max_von_mises_pa,
    };

    Ok(StructRunOutput { receipt, results })
}

/// Exports structural mesh, nodal displacements, and element von Mises stress
/// to an ASCII Legacy VTK (`UNSTRUCTURED_GRID`) file for ParaView.
pub fn export_struct_vtk_legacy(
    mesh: &StructMesh,
    results: &StructResults,
    title: &str,
) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let _ = writeln!(out, "# vtk DataFile Version 3.0");
    let _ = writeln!(out, "{title}");
    let _ = writeln!(out, "ASCII");
    let _ = writeln!(out, "DATASET UNSTRUCTURED_GRID");
    let _ = writeln!(out, "POINTS {} double", mesh.nodes.len());
    for p in &mesh.nodes {
        let _ = writeln!(out, "{:.8e} {:.8e} {:.8e}", p[0], p[1], p[2]);
    }
    let total_ints: usize = mesh.elements.iter().map(|e| 1 + e.nodes.len()).sum();
    let _ = writeln!(out, "CELLS {} {}", mesh.elements.len(), total_ints);
    for e in &mesh.elements {
        let _ = write!(out, "{}", e.nodes.len());
        for &nid in &e.nodes {
            let _ = write!(out, " {nid}");
        }
        let _ = writeln!(out);
    }
    let _ = writeln!(out, "CELL_TYPES {}", mesh.elements.len());
    for e in &mesh.elements {
        let vtk_type = match e.kind {
            ElementKind::Bar2 | ElementKind::Beam2 => 3,
            ElementKind::Tri3 => 5,
            ElementKind::Quad4 => 9,
            ElementKind::Tet4 => 10,
            ElementKind::Hex8 => 12,
        };
        let _ = writeln!(out, "{vtk_type}");
    }
    let _ = writeln!(out, "POINT_DATA {}", mesh.nodes.len());
    let _ = writeln!(out, "VECTORS displacement_m double");
    for u in &results.nodal_displacements_m {
        let _ = writeln!(out, "{:.8e} {:.8e} {:.8e}", u[0], u[1], u[2]);
    }
    let _ = writeln!(out, "CELL_DATA {}", mesh.elements.len());
    let _ = writeln!(out, "SCALARS von_mises_pa double 1");
    let _ = writeln!(out, "LOOKUP_TABLE default");
    for es in &results.element_stresses {
        let _ = writeln!(out, "{:.8e}", es.von_mises_pa);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// S1 acceptance: the checked-in cantilever case against beam theory
    /// derived independently in cases/structures_cantilever/README.md
    /// (L=1 m, b=0.05 m, h=0.10 m, P=1000 N in -z, E=200 GPa):
    /// I_y = 0.05*0.10^3/12 = 4.1667e-6 m^4,
    /// delta = P L^3/(3 E I_y) = 4.0e-4 m, sigma = P L c_z/I_y = 1.2e7 Pa.
    /// Band 1%: Beam2 is Euler-Bernoulli with cubic shape functions, the
    /// exact solution for a prismatic tip-loaded beam (no shear term), so
    /// anything beyond rounding is a defect, not discretisation error.
    /// The non-square section also pins the iy/iz and cy/cz axes: a swap
    /// moves both numbers by 4x, which the square-section verify gate
    /// cannot see.
    #[test]
    fn checked_in_cantilever_case_matches_independent_beam_theory() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let raw = std::fs::read_to_string(root.join("cases/structures_cantilever/scene.json"))
            .expect("checked-in cantilever case");
        let scene = StructScene::from_json_str(&raw).unwrap();
        let out = run_struct_scene(&scene, Some(&root.join("materials"))).unwrap();

        let tip_z = out.results.nodal_displacements_m[10][2];
        let ref_delta = 4.0e-4_f64;
        let ref_sigma = 1.2e7_f64;
        assert!(
            (tip_z.abs() - ref_delta).abs() / ref_delta < 0.01,
            "tip deflection {tip_z:e} m vs beam theory -{ref_delta:e} m"
        );
        assert!(tip_z < 0.0, "tip must deflect in -z, got {tip_z:e}");
        let sigma = out.results.max_abs_axial_stress_pa;
        assert!(
            (sigma - ref_sigma).abs() / ref_sigma < 0.01,
            "peak stress {sigma:e} Pa vs beam theory {ref_sigma:e} Pa"
        );
        // Equilibrium: reactions balance the applied -1000 N in z.
        assert!((out.results.reaction_sum_n[2] - 1000.0).abs() < 1e-6);
        assert!((out.results.applied_load_sum_n[2] + 1000.0).abs() < 1e-9);
    }
}
