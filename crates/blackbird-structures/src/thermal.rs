//! Phase 2: Modal analysis, steady-state / transient thermal conduction,
//! convection/radiation BCs, heat flux output, and one-way thermal stress.

use std::path::Path;

use blackbird_core::scene::sha256_hex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assemble::{
    AssembleError, DirichletBc, assemble_static_system, expand_constraint_presets,
    mesh_dof_per_node,
};
use crate::element::{
    ElementError, bar2_mass_3d, bar2_thermal_2x2, beam2_mass_3d, tet4_mass_3d,
};
use crate::material::{MaterialError, load_material};
use crate::mesh::ElementKind;
use crate::recover::{StructScene, StructResults, ElementStressResult, LoadPathSummary};
use crate::solve::{SolveError, solve_generalized_eigen, solve_linear_system};

const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

#[derive(Debug, Error)]
pub enum ThermalError {
    #[error(transparent)]
    Material(#[from] MaterialError),
    #[error(transparent)]
    Element(#[from] ElementError),
    #[error(transparent)]
    Assemble(#[from] AssembleError),
    #[error(transparent)]
    Solve(#[from] SolveError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid thermal configuration: {0}")]
    InvalidConfig(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModalResult {
    pub case_name: String,
    pub frequencies_hz: Vec<f64>,
    pub mode_shapes: Vec<Vec<f64>>,
    pub results_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TemperatureBc {
    pub node: usize,
    pub temperature_k: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConvectionBc {
    pub node: usize,
    pub h_w_m2k: f64,
    pub area_m2: f64,
    pub t_inf_k: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RadiationBc {
    pub node: usize,
    pub emissivity: f64,
    pub area_m2: f64,
    pub t_inf_k: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ThermalScene {
    pub case_name: String,
    pub material: String,
    #[serde(default = "default_area")]
    pub area_m2: f64,
    pub mesh: crate::mesh::StructMesh,
    #[serde(default)]
    pub fixed_temperatures: Vec<TemperatureBc>,
    #[serde(default)]
    pub nodal_heat_w: Vec<(usize, f64)>,
    #[serde(default)]
    pub convection_bcs: Vec<ConvectionBc>,
    #[serde(default)]
    pub radiation_bcs: Vec<RadiationBc>,
    #[serde(default = "default_t_init")]
    pub initial_temperature_k: f64,
    #[serde(default)]
    pub transient_dt_s: Option<f64>,
    #[serde(default)]
    pub transient_steps: usize,
}

fn default_area() -> f64 {
    1.0e-4
}
fn default_t_init() -> f64 {
    293.15
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ThermalResult {
    pub case_name: String,
    pub nodal_temperatures_k: Vec<f64>,
    pub element_heat_flux_w_m2: Vec<f64>,
    pub results_hash: String,
}

pub fn run_modal_analysis(
    scene: &StructScene,
    n_modes: usize,
    materials_dir: Option<&Path>,
) -> Result<ModalResult, ThermalError> {
    let mat = load_material(&scene.material, materials_dir)?;
    let sec = scene.effective_sections();
    let dof_per_node = mesh_dof_per_node(&scene.mesh);
    let sys = assemble_static_system(
        &scene.mesh,
        &mat,
        &sec,
        &scene.dirichlet_bcs,
        &scene.constraint_presets,
        &[],
        &[],
        &[],
        None,
        None,
        None,
    )?;

    let n_dof = sys.n_dof;
    let mut m_global = vec![0.0_f64; n_dof * n_dof];

    for elem in &scene.mesh.elements {
        match elem.kind {
            ElementKind::Bar2 => {
                let area = sec
                    .bar_area_m2
                    .ok_or(AssembleError::MissingSection("bar_area_m2"))?;
                let n0 = elem.nodes[0];
                let n1 = elem.nodes[1];
                let me = bar2_mass_3d(scene.mesh.nodes[n0], scene.mesh.nodes[n1], mat.rho_kg_m3, area)?;
                let map = [
                    n0 * dof_per_node,
                    n0 * dof_per_node + 1,
                    n0 * dof_per_node + 2,
                    n1 * dof_per_node,
                    n1 * dof_per_node + 1,
                    n1 * dof_per_node + 2,
                ];
                for i in 0..6 {
                    for j in 0..6 {
                        m_global[map[i] * n_dof + map[j]] += me[i][j];
                    }
                }
            }
            ElementKind::Beam2 => {
                let bsec = sec
                    .beam_section
                    .ok_or(AssembleError::MissingSection("beam_section"))?;
                let n0 = elem.nodes[0];
                let n1 = elem.nodes[1];
                let me = beam2_mass_3d(
                    scene.mesh.nodes[n0],
                    scene.mesh.nodes[n1],
                    mat.rho_kg_m3,
                    bsec,
                )?;
                let mut map = [0_usize; 12];
                for d in 0..6 {
                    map[d] = n0 * 6 + d;
                    map[6 + d] = n1 * 6 + d;
                }
                for i in 0..12 {
                    for j in 0..12 {
                        m_global[map[i] * n_dof + map[j]] += me[i][j];
                    }
                }
            }
            ElementKind::Tet4 => {
                let pts = [
                    scene.mesh.nodes[elem.nodes[0]],
                    scene.mesh.nodes[elem.nodes[1]],
                    scene.mesh.nodes[elem.nodes[2]],
                    scene.mesh.nodes[elem.nodes[3]],
                ];
                let me = tet4_mass_3d(pts, mat.rho_kg_m3)?;
                let mut map = [0_usize; 12];
                for (a, &nid) in elem.nodes.iter().enumerate() {
                    for d in 0..3 {
                        map[a * 3 + d] = nid * dof_per_node + d;
                    }
                }
                for i in 0..12 {
                    for j in 0..12 {
                        m_global[map[i] * n_dof + map[j]] += me[i][j];
                    }
                }
            }
            ElementKind::Tri3 | ElementKind::Hex8 | ElementKind::Quad4 => {
                // Lumped fallback diagonal mass for Tri3/Hex8 when mixed
                let diag = mat.rho_kg_m3 * 1e-4;
                for &nid in &elem.nodes {
                    for d in 0..3 {
                        let idx = nid * dof_per_node + d;
                        m_global[idx * n_dof + idx] += diag;
                    }
                }
            }
        }
    }

    let mut all_bcs = scene.dirichlet_bcs.clone();
    all_bcs.extend(expand_constraint_presets(&scene.constraint_presets, dof_per_node));

    let eig = solve_generalized_eigen(&sys.k_global, &m_global, n_dof, dof_per_node, &all_bcs, n_modes)?;
    let results_hash = sha256_hex(&serde_json::to_vec(&eig.frequencies_hz)?);
    Ok(ModalResult {
        case_name: scene.case_name.clone(),
        frequencies_hz: eig.frequencies_hz,
        mode_shapes: eig.mode_shapes,
        results_hash,
    })
}

pub fn run_thermal_analysis(
    scene: &ThermalScene,
    materials_dir: Option<&Path>,
) -> Result<ThermalResult, ThermalError> {
    let mat = load_material(&scene.material, materials_dir)?;
    let therm = mat.require_thermal()?;
    let n = scene.mesh.nodes.len();
    if n == 0 {
        return Err(ThermalError::InvalidConfig("thermal mesh has 0 nodes".into()));
    }

    let mut k_t = vec![0.0_f64; n * n];
    let mut c_t = vec![0.0_f64; n * n];
    let mut q_vec = vec![0.0_f64; n];

    for elem in &scene.mesh.elements {
        match elem.kind {
            ElementKind::Bar2 | ElementKind::Beam2 => {
                let n0 = elem.nodes[0];
                let n1 = elem.nodes[1];
                let (ke, ce, _len) = bar2_thermal_2x2(
                    scene.mesh.nodes[n0],
                    scene.mesh.nodes[n1],
                    therm.k_w_mk,
                    mat.rho_kg_m3,
                    therm.cp_j_kgk,
                    scene.area_m2,
                )?;
                let map = [n0, n1];
                for i in 0..2 {
                    for j in 0..2 {
                        k_t[map[i] * n + map[j]] += ke[i][j];
                        c_t[map[i] * n + map[j]] += ce[i][j];
                    }
                }
            }
            _ => {
                return Err(ThermalError::InvalidConfig(format!(
                    "thermal conduction currently supports 1D Bar2/Beam2 networks; got {:?}",
                    elem.kind
                )));
            }
        }
    }

    for &(nid, q) in &scene.nodal_heat_w {
        if nid < n {
            q_vec[nid] += q;
        }
    }
    for conv in &scene.convection_bcs {
        if conv.node < n {
            let ha = conv.h_w_m2k * conv.area_m2;
            k_t[conv.node * n + conv.node] += ha;
            q_vec[conv.node] += ha * conv.t_inf_k;
        }
    }

    let bcs: Vec<DirichletBc> = scene
        .fixed_temperatures
        .iter()
        .map(|t| DirichletBc {
            node: t.node,
            dof: 0,
            value: t.temperature_k,
        })
        .collect();

    let mut temps = vec![scene.initial_temperature_k; n];
    if let (Some(dt), steps) = (scene.transient_dt_s, scene.transient_steps.max(1)) {
        if scene.transient_steps > 0 {
            for _ in 0..steps {
                let mut a_eff = vec![0.0_f64; n * n];
                let mut rhs = vec![0.0_f64; n];
                for i in 0..n {
                    let mut c_dot_t = 0.0;
                    for j in 0..n {
                        a_eff[i * n + j] = k_t[i * n + j] + c_t[i * n + j] / dt;
                        c_dot_t += (c_t[i * n + j] / dt) * temps[j];
                    }
                    rhs[i] = q_vec[i] + c_dot_t;
                }
                let sys = crate::assemble::AssembledSystem {
                    n_dof: n,
                    dof_per_node: 1,
                    k_global: a_eff,
                    f_global: rhs,
                    dirichlet: bcs.clone(),
                };
                temps = solve_linear_system(&sys)?.displacements;
            }
        }
    } else {
        // Steady state (with linearized radiation if present)
        for rad in &scene.radiation_bcs {
            if rad.node < n {
                let t_ref = scene.initial_temperature_k;
                let h_rad = rad.emissivity
                    * STEFAN_BOLTZMANN
                    * rad.area_m2
                    * (t_ref * t_ref + rad.t_inf_k * rad.t_inf_k)
                    * (t_ref + rad.t_inf_k);
                k_t[rad.node * n + rad.node] += h_rad;
                q_vec[rad.node] += h_rad * rad.t_inf_k;
            }
        }
        let sys = crate::assemble::AssembledSystem {
            n_dof: n,
            dof_per_node: 1,
            k_global: k_t,
            f_global: q_vec,
            dirichlet: bcs,
        };
        temps = solve_linear_system(&sys)?.displacements;
    }

    let mut flux = Vec::with_capacity(scene.mesh.elements.len());
    for elem in &scene.mesh.elements {
        let n0 = elem.nodes[0];
        let n1 = elem.nodes[1];
        let p0 = scene.mesh.nodes[n0];
        let p1 = scene.mesh.nodes[n1];
        let len = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2))
            .sqrt()
            .max(1e-12);
        flux.push(-therm.k_w_mk * (temps[n1] - temps[n0]) / len);
    }

    let results_hash = sha256_hex(&serde_json::to_vec(&temps)?);
    Ok(ThermalResult {
        case_name: scene.case_name.clone(),
        nodal_temperatures_k: temps,
        element_heat_flux_w_m2: flux,
        results_hash,
    })
}

/// One-way thermal stress for 1D Bar2 trusses/bars given uniform `delta_t_k`.
pub fn run_bar_thermal_stress(
    scene: &StructScene,
    delta_t_k: f64,
    materials_dir: Option<&Path>,
) -> Result<StructResults, ThermalError> {
    let mat = load_material(&scene.material, materials_dir)?;
    let el = mat.require_isotropic_elastic()?;
    let therm = mat.require_thermal()?;
    let sec = scene.effective_sections();
    let area = sec
        .bar_area_m2
        .ok_or(AssembleError::MissingSection("bar_area_m2"))?;

    let mut sys = assemble_static_system(
        &scene.mesh,
        &mat,
        &sec,
        &scene.dirichlet_bcs,
        &scene.constraint_presets,
        &scene.point_loads,
        &[],
        &[],
        None,
        None,
        None,
    )?;

    // Equivalent thermal nodal force: F_th = E * A * alpha * delta_T * [-dir, +dir]
    for elem in &scene.mesh.elements {
        if elem.kind == ElementKind::Bar2 {
            let n0 = elem.nodes[0];
            let n1 = elem.nodes[1];
            let p0 = scene.mesh.nodes[n0];
            let p1 = scene.mesh.nodes[n1];
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let dz = p1[2] - p0[2];
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
            let dir = [dx / len, dy / len, dz / len];
            let f_th = el.e_pa * area * therm.alpha_per_k * delta_t_k;
            for (d, &dc) in dir.iter().enumerate() {
                sys.f_global[n0 * sys.dof_per_node + d] -= f_th * dc;
                sys.f_global[n1 * sys.dof_per_node + d] += f_th * dc;
            }
        }
    }

    let sol = solve_linear_system(&sys)?;
    let mut nodal_displacements_m = Vec::with_capacity(scene.mesh.nodes.len());
    let mut max_disp = 0.0_f64;
    for i in 0..scene.mesh.nodes.len() {
        let u = [
            sol.displacements[i * sys.dof_per_node],
            sol.displacements[i * sys.dof_per_node + 1],
            sol.displacements[i * sys.dof_per_node + 2],
        ];
        max_disp = max_disp.max((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt());
        nodal_displacements_m.push(u);
    }

    let eps_th = therm.alpha_per_k * delta_t_k;
    let mut element_stresses = Vec::new();
    let mut max_stress = 0.0_f64;
    for elem in &scene.mesh.elements {
        if elem.kind == ElementKind::Bar2 {
            let n0 = elem.nodes[0];
            let n1 = elem.nodes[1];
            let (total_strain, _) = crate::element::bar2_recover_axial(
                scene.mesh.nodes[n0],
                scene.mesh.nodes[n1],
                nodal_displacements_m[n0],
                nodal_displacements_m[n1],
                el.e_pa,
            )?;
            let mech_stress = el.e_pa * (total_strain - eps_th);
            max_stress = max_stress.max(mech_stress.abs());
            element_stresses.push(ElementStressResult {
                element_id: elem.id,
                axial_strain: total_strain,
                axial_stress_pa: mech_stress,
                von_mises_pa: mech_stress.abs(),
                principal_stresses_pa: [mech_stress.max(0.0), 0.0, mech_stress.min(0.0)],
                tresca_pa: mech_stress.abs(),
                voigt_stress_pa: [mech_stress, 0.0, 0.0, 0.0, 0.0, 0.0],
            });
        }
    }

    Ok(StructResults {
        max_displacement_m: max_disp,
        max_abs_axial_stress_pa: max_stress,
        max_von_mises_pa: max_stress,
        min_safety_factor_yield: None,
        reaction_sum_n: [0.0; 3],
        applied_load_sum_n: [0.0; 3],
        nodal_displacements_m,
        element_stresses,
        load_path: LoadPathSummary {
            top_element_ids: vec![0],
            peak_von_mises_pa: max_stress,
            summary: format!("thermal stress peak {:.3} MPa", max_stress * 1e-6),
        },
    })
}
