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
    ElementError, bar2_mass_3d, bar2_thermal_2x2, beam2_mass_3d, hex8_mass_3d, quad4_shell_mass,
    tet4_mass_3d, tri3_shell_mass,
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
    #[error("{field} references node {node}, but the thermal mesh has only {n_nodes} nodes")]
    NodeOutOfRange {
        field: &'static str,
        node: usize,
        n_nodes: usize,
    },
    #[error("{field} must be {requirement}, got {value}")]
    BadValue {
        field: &'static str,
        requirement: &'static str,
        value: f64,
    },
}

fn require_positive(field: &'static str, value: f64) -> Result<(), ThermalError> {
    if !value.is_finite() || value <= 0.0 {
        Err(ThermalError::BadValue {
            field,
            requirement: "finite and > 0",
            value,
        })
    } else {
        Ok(())
    }
}

fn require_finite(field: &'static str, value: f64) -> Result<(), ThermalError> {
    if !value.is_finite() {
        Err(ThermalError::BadValue {
            field,
            requirement: "finite",
            value,
        })
    } else {
        Ok(())
    }
}

fn require_node(field: &'static str, node: usize, n_nodes: usize) -> Result<(), ThermalError> {
    if node >= n_nodes {
        // A silently ignored BC would make the answer look converged while the
        // physics the user asked for never ran.
        Err(ThermalError::NodeOutOfRange {
            field,
            node,
            n_nodes,
        })
    } else {
        Ok(())
    }
}

/// Linearised radiation conductance for one node:
/// `h_r(T) = eps * sigma * A * (T^2 + T_inf^2) * (T + T_inf)`.
fn radiation_conductance(rad: &RadiationBc, surface_k: f64) -> f64 {
    rad.emissivity
        * STEFAN_BOLTZMANN
        * rad.area_m2
        * (surface_k * surface_k + rad.t_inf_k * rad.t_inf_k)
        * (surface_k + rad.t_inf_k)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModalResult {
    pub case_name: String,
    pub frequencies_hz: Vec<f64>,
    pub mode_shapes: Vec<Vec<f64>>,
    pub results_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TemperatureBc {
    pub node: usize,
    pub temperature_k: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ConvectionBc {
    pub node: usize,
    pub h_w_m2k: f64,
    pub area_m2: f64,
    pub t_inf_k: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RadiationBc {
    pub node: usize,
    pub emissivity: f64,
    pub area_m2: f64,
    pub t_inf_k: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
// Unknown fields are refused, not dropped: a typo'd key beside the
// correct one used to parse and solve as if it had never been written.
#[serde(deny_unknown_fields)]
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
            ElementKind::Tri3 => {
                let Some(t) = sec.shell_thickness_m else {
                    return Err(AssembleError::MissingSection("shell_thickness_m").into());
                };
                let pts = [
                    scene.mesh.nodes[elem.nodes[0]],
                    scene.mesh.nodes[elem.nodes[1]],
                    scene.mesh.nodes[elem.nodes[2]],
                ];
                let me = tri3_shell_mass(pts[0], pts[1], pts[2], mat.rho_kg_m3, t)?;
                for a in 0..3 {
                    for b in 0..3 {
                        for d in 0..6 {
                            let i = elem.nodes[a] * dof_per_node + d;
                            let j = elem.nodes[b] * dof_per_node + d;
                            m_global[i * n_dof + j] += me[a * 6 + d][b * 6 + d];
                        }
                    }
                }
            }
            ElementKind::Quad4 => {
                let Some(t) = sec.shell_thickness_m else {
                    return Err(AssembleError::MissingSection("shell_thickness_m").into());
                };
                let pts = [
                    scene.mesh.nodes[elem.nodes[0]],
                    scene.mesh.nodes[elem.nodes[1]],
                    scene.mesh.nodes[elem.nodes[2]],
                    scene.mesh.nodes[elem.nodes[3]],
                ];
                let me = quad4_shell_mass(pts, mat.rho_kg_m3, t)?;
                for a in 0..4 {
                    for b in 0..4 {
                        for d in 0..6 {
                            let i = elem.nodes[a] * dof_per_node + d;
                            let j = elem.nodes[b] * dof_per_node + d;
                            m_global[i * n_dof + j] += me[a * 6 + d][b * 6 + d];
                        }
                    }
                }
            }
            ElementKind::Hex8 => {
                if dof_per_node != 3 {
                    return Err(ThermalError::InvalidConfig(format!(
                        "Hex8 is a 3-DOF solid and has no rotational inertia, but this mesh \
                         reports {dof_per_node} DOF/node because it mixes solids with \
                         shells/beams; split them into separate modal cases"
                    )));
                }
                let pts = [
                    scene.mesh.nodes[elem.nodes[0]],
                    scene.mesh.nodes[elem.nodes[1]],
                    scene.mesh.nodes[elem.nodes[2]],
                    scene.mesh.nodes[elem.nodes[3]],
                    scene.mesh.nodes[elem.nodes[4]],
                    scene.mesh.nodes[elem.nodes[5]],
                    scene.mesh.nodes[elem.nodes[6]],
                    scene.mesh.nodes[elem.nodes[7]],
                ];
                let (me, _vol) = hex8_mass_3d(pts, mat.rho_kg_m3)?;
                let mut map = [0_usize; 24];
                for (a, &nid) in elem.nodes.iter().enumerate() {
                    for d in 0..3 {
                        map[a * 3 + d] = nid * dof_per_node + d;
                    }
                }
                for i in 0..24 {
                    for j in 0..24 {
                        m_global[map[i] * n_dof + map[j]] += me[i][j];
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

/// Maximum Picard sweeps for the radiation linearisation. A fixed `T^4` term
/// linearised once at the initial guess is wrong whenever the surface ends up
/// far from that guess, so the steady and transient paths both iterate.
const RADIATION_MAX_ITER: usize = 100;
const RADIATION_TOL_K: f64 = 1e-8;

/// Solves the linearised conduction system once with the radiation
/// conductances frozen at `linearisation_k`.
fn solve_conduction_once(
    k_t: &[f64],
    q_vec: &[f64],
    radiation_bcs: &[RadiationBc],
    linearisation_k: &[f64],
    bcs: &[DirichletBc],
    n: usize,
) -> Result<Vec<f64>, ThermalError> {
    let mut k_eff = k_t.to_vec();
    let mut rhs = q_vec.to_vec();
    for rad in radiation_bcs {
        let h_rad = radiation_conductance(rad, linearisation_k[rad.node]);
        k_eff[rad.node * n + rad.node] += h_rad;
        rhs[rad.node] += h_rad * rad.t_inf_k;
    }
    let sys = crate::assemble::AssembledSystem {
        n_dof: n,
        dof_per_node: 1,
        k_global: k_eff,
        f_global: rhs,
        dirichlet: bcs.to_vec(),
    };
    Ok(solve_linear_system(&sys)?.displacements)
}

/// Picard iteration on the radiation conductance. Returns the converged
/// temperature field or names the non-convergence instead of silently
/// returning the last (unconverged) sweep.
#[allow(clippy::too_many_arguments)]
fn solve_with_radiation(
    k_t: &[f64],
    q_vec: &[f64],
    radiation_bcs: &[RadiationBc],
    bcs: &[DirichletBc],
    n: usize,
    t_guess: &[f64],
    context: &str,
) -> Result<Vec<f64>, ThermalError> {
    let mut linearisation = t_guess.to_vec();
    let mut temps;
    for _ in 0..RADIATION_MAX_ITER {
        temps = solve_conduction_once(k_t, q_vec, radiation_bcs, &linearisation, bcs, n)?;
        let delta = temps
            .iter()
            .zip(linearisation.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let scale = temps.iter().map(|t| t.abs()).fold(1.0_f64, f64::max);
        linearisation = temps.clone();
        if delta <= RADIATION_TOL_K * scale {
            return Ok(temps);
        }
    }
    Err(ThermalError::InvalidConfig(format!(
        "radiation linearisation did not converge in {RADIATION_MAX_ITER} sweeps ({context}); \
         check that the radiation areas and emissivities are physical"
    )))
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
    require_positive("area_m2", scene.area_m2)?;
    require_positive("initial_temperature_k", scene.initial_temperature_k)?;
    if let Some(dt) = scene.transient_dt_s {
        require_positive("transient_dt_s", dt)?;
        if scene.transient_steps == 0 {
            return Err(ThermalError::InvalidConfig(
                "transient_dt_s is set but transient_steps is 0; a transient needs at least one step"
                    .into(),
            ));
        }
    }

    for t in &scene.fixed_temperatures {
        require_node("fixed_temperatures.node", t.node, n)?;
        require_positive("fixed_temperatures.temperature_k", t.temperature_k)?;
    }
    for &(node, q) in &scene.nodal_heat_w {
        require_node("nodal_heat_w.node", node, n)?;
        require_finite("nodal_heat_w", q)?;
    }
    for conv in &scene.convection_bcs {
        require_node("convection_bcs.node", conv.node, n)?;
        require_positive("convection_bcs.h_w_m2k", conv.h_w_m2k)?;
        require_positive("convection_bcs.area_m2", conv.area_m2)?;
        require_positive("convection_bcs.t_inf_k", conv.t_inf_k)?;
    }
    for rad in &scene.radiation_bcs {
        require_node("radiation_bcs.node", rad.node, n)?;
        require_positive("radiation_bcs.area_m2", rad.area_m2)?;
        require_positive("radiation_bcs.t_inf_k", rad.t_inf_k)?;
        if !rad.emissivity.is_finite() || rad.emissivity <= 0.0 || rad.emissivity > 1.0 {
            return Err(ThermalError::BadValue {
                field: "radiation_bcs.emissivity",
                requirement: "finite and in (0, 1]",
                value: rad.emissivity,
            });
        }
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
        q_vec[nid] += q;
    }
    for conv in &scene.convection_bcs {
        let ha = conv.h_w_m2k * conv.area_m2;
        k_t[conv.node * n + conv.node] += ha;
        q_vec[conv.node] += ha * conv.t_inf_k;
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

    // Fixed temperatures are imposed on the initial field as well. Starting a
    // transient with a constrained node still at the ambient initial value
    // injects a spurious heat impulse on the first step, which then decays
    // with the body's own time constant and biases every later step.
    let mut initial = vec![scene.initial_temperature_k; n];
    for t in &scene.fixed_temperatures {
        initial[t.node] = t.temperature_k;
    }
    let temps = if let Some(dt) = scene.transient_dt_s {
        // Backward Euler on the consistent capacity matrix. Radiation is
        // re-linearised at the current iterate inside every step, so a
        // transient that heats up does not keep the initial-temperature
        // conductance.
        let mut temps = initial;
        for step in 0..scene.transient_steps {
            let mut linearisation = temps.clone();
            let mut converged = false;
            for _ in 0..RADIATION_MAX_ITER {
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
                for rad in &scene.radiation_bcs {
                    let h_rad = radiation_conductance(rad, linearisation[rad.node]);
                    a_eff[rad.node * n + rad.node] += h_rad;
                    rhs[rad.node] += h_rad * rad.t_inf_k;
                }
                let sys = crate::assemble::AssembledSystem {
                    n_dof: n,
                    dof_per_node: 1,
                    k_global: a_eff,
                    f_global: rhs,
                    dirichlet: bcs.clone(),
                };
                let next = solve_linear_system(&sys)?.displacements;
                let delta = next
                    .iter()
                    .zip(linearisation.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                let scale = next.iter().map(|t| t.abs()).fold(1.0_f64, f64::max);
                converged = delta <= RADIATION_TOL_K * scale;
                linearisation = next;
                if converged {
                    break;
                }
            }
            if !converged {
                return Err(ThermalError::InvalidConfig(format!(
                    "radiation linearisation did not converge in {RADIATION_MAX_ITER} sweeps \
                     (transient step {step}); check the radiation areas and emissivities"
                )));
            }
            temps = linearisation;
        }
        temps
    } else {
        solve_with_radiation(
            &k_t,
            &q_vec,
            &scene.radiation_bcs,
            &bcs,
            n,
            &initial,
            "steady state",
        )?
    };

    let mut flux = Vec::with_capacity(scene.mesh.elements.len());
    for elem in &scene.mesh.elements {
        let n0 = elem.nodes[0];
        let n1 = elem.nodes[1];
        let p0 = scene.mesh.nodes[n0];
        let p1 = scene.mesh.nodes[n1];
        let len = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2))
            .sqrt();
        if len <= 1e-12 {
            return Err(ThermalError::InvalidConfig(format!(
                "element {} has zero length, so its heat flux is undefined",
                elem.id
            )));
        }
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
    require_finite("delta_t_k", delta_t_k)?;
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
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            if len <= 1e-12 {
                return Err(ThermalError::InvalidConfig(format!(
                    "element {} has zero length, so its thermal expansion direction is undefined",
                    elem.id
                )));
            }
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

    let mut reaction_sum_n = [0.0_f64; 3];
    let mut applied_load_sum_n = [0.0_f64; 3];
    for i in 0..scene.mesh.nodes.len() {
        reaction_sum_n[0] += sol.reactions[i * sys.dof_per_node];
        reaction_sum_n[1] += sol.reactions[i * sys.dof_per_node + 1];
        reaction_sum_n[2] += sol.reactions[i * sys.dof_per_node + 2];
        applied_load_sum_n[0] += sys.f_global[i * sys.dof_per_node];
        applied_load_sum_n[1] += sys.f_global[i * sys.dof_per_node + 1];
        applied_load_sum_n[2] += sys.f_global[i * sys.dof_per_node + 2];
    }

    let min_safety_factor_yield = mat.strength.as_ref().and_then(|s| {
        if max_stress > 0.0 {
            Some(s.yield_pa / max_stress)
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

    Ok(StructResults {
        max_displacement_m: max_disp,
        max_abs_axial_stress_pa: max_stress,
        max_von_mises_pa: max_stress,
        min_safety_factor_yield,
        reaction_sum_n,
        applied_load_sum_n,
        nodal_displacements_m,
        element_stresses,
        load_path: LoadPathSummary {
            top_element_ids: top_element_ids.clone(),
            peak_von_mises_pa: max_stress,
            summary: format!(
                "thermal stress peak {:.3} MPa; highest-stressed elements {:?}",
                max_stress * 1e-6,
                top_element_ids
            ),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assemble::SectionConfig;
    use crate::mesh::{ElementKind, ElementRecord, StructMesh};
    use crate::recover::StructScene;
    use std::collections::HashMap;
    use std::path::PathBuf;

    use crate::assemble::PointLoad;

    fn materials_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("materials")
    }

    /// A 1 m x 0.1 m shell strip free on its long edges, clamped at x = 0.
    /// 8 elements along x, 2 Tri3 per segment.
    fn strip_scene(thickness_m: f64) -> StructScene {
        let mut nodes = Vec::new();
        for i in 0..=8 {
            let x = i as f64 / 8.0;
            nodes.push([x, 0.0, 0.0]);
            nodes.push([x, 0.1, 0.0]);
        }
        let mut elements = Vec::new();
        for i in 0..8 {
            let b0 = 2 * i;
            let t0 = 2 * i + 1;
            let b1 = 2 * (i + 1);
            let t1 = 2 * (i + 1) + 1;
            elements.push(ElementRecord {
                id: elements.len(),
                kind: ElementKind::Tri3,
                nodes: vec![b0, b1, t1],
                physical_tag: None,
            });
            elements.push(ElementRecord {
                id: elements.len(),
                kind: ElementKind::Tri3,
                nodes: vec![b0, t1, t0],
                physical_tag: None,
            });
        }
        let mut bcs = Vec::new();
        for nid in [0usize, 1usize] {
            for dof in 0..6 {
                bcs.push(DirichletBc {
                    node: nid,
                    dof,
                    value: 0.0,
                });
            }
        }
        StructScene {
            schema_version: blackbird_core::scene::CURRENT_SCHEMA_VERSION.to_string(),
            case_name: "tri3_strip_modal".to_string(),
            seed: 0,
            analysis: crate::recover::StructAnalysisKind::LinearStatic,
            material: "Steel 4340".to_string(),
            bar_area_m2: 0.0,
            sections: SectionConfig {
                bar_area_m2: None,
                beam_section: None,
                shell_thickness_m: Some(thickness_m),
            },
            mesh: StructMesh {
                nodes,
                elements,
                node_sets: HashMap::new(),
                element_sets: HashMap::new(),
            },
            dirichlet_bcs: bcs,
            constraint_presets: Vec::new(),
            point_loads: Vec::new(),
            beam_loads: Vec::new(),
            face_pressures: Vec::new(),
            aero_field: None,
            gravity_mps2: None,
            centrifugal: None,
        }
    }

    #[test]
    fn hex8_consistent_mass_conserves_total_mass() {
        // Unit cube split into 8 nodes; volume 1.
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let rho = 2700.0;
        let (m, vol) = hex8_mass_3d(pts, rho).expect("unit cube must be valid");
        assert!((vol - 1.0).abs() < 1e-12, "volume {vol}");
        let total: f64 = m.iter().flat_map(|r| r.iter()).sum();
        assert!(
            (total - 3.0 * rho * 1.0).abs() < 1e-9,
            "sum of consistent mass must be 3*rho*V, got {total}"
        );
        // Symmetry, positive diagonal, and a row sum equal to rho*V for every
        // translational DOF (a consistent mass matrix is not diagonally
        // dominant; that property only holds for a lumped matrix).
        for (i, row_i) in m.iter().enumerate() {
            for (j, &mij) in row_i.iter().enumerate() {
                assert!((mij - m[j][i]).abs() < 1e-12);
            }
            assert!(row_i[i] > 0.0, "row {i} has a non-positive diagonal");
        }
        for a in 0..8 {
            for d in 0..3 {
                let i = a * 3 + d;
                let row: f64 = m[i].iter().sum();
                assert!(
                    (row - rho * 1.0 / 8.0).abs() < 1e-9,
                    "row {i} sums to {row}, expected rho*V/8"
                );
            }
        }
    }

    #[test]
    fn tri3_and_quad4_shell_mass_conserve_total_mass() {
        let rho = 7850.0;
        let t = 0.002;
        let (a, b, c) = ([0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.1, 0.0]);
        let area = 0.5 * 0.2 * 0.1;
        let m = tri3_shell_mass(a, b, c, rho, t).expect("valid triangle");
        let total: f64 = (0..3)
            .flat_map(|i| (0..3).flat_map(move |j| (0..3).map(move |d| (i, j, d))))
            .map(|(i, j, d)| m[i * 6 + d][j * 6 + d])
            .sum();
        assert!(
            (total - 3.0 * rho * area * t).abs() < 1e-12,
            "Tri3 translational mass {total} vs {}",
            3.0 * rho * area * t
        );
        // Exact thin-plate rotatory inertia: rho*A*t^3/12 in total.
        let rot: f64 = (0..3).flat_map(|i| (3..6).map(move |d| (i, d))).map(|(i, d)| m[i * 6 + d][i * 6 + d]).sum();
        assert!(
            (rot - rho * area * t.powi(3) / 12.0).abs() < 1e-18,
            "Tri3 rotatory inertia {rot}"
        );

        let quad = [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.2, 0.1, 0.0],
            [0.0, 0.1, 0.0],
        ];
        let mq = quad4_shell_mass(quad, rho, t).expect("valid quad");
        let quad_area = 0.2 * 0.1;
        let total_q: f64 = (0..4)
            .flat_map(|i| (0..4).flat_map(move |j| (0..3).map(move |d| (i, j, d))))
            .map(|(i, j, d)| mq[i * 6 + d][j * 6 + d])
            .sum();
        assert!(
            (total_q - 3.0 * rho * quad_area * t).abs() < 1e-12,
            "Quad4 translational mass {total_q}"
        );
        // The bilinear consistent pattern is symmetric and has a positive
        // diagonal; row sums must reproduce rho*A*t per translational DOF.
        for (i, row_i) in mq.iter().enumerate() {
            for (j, &mij) in row_i.iter().enumerate() {
                assert!((mij - mq[j][i]).abs() < 1e-18);
            }
        }
        for a in 0..4 {
            for d in 0..3 {
                let i = a * 6 + d;
                let row: f64 = mq[i].iter().sum();
                assert!(
                    (row - rho * quad_area * t / 4.0).abs() < 1e-14,
                    "Quad4 row {i} sums to {row}, expected rho*A*t/4"
                );
            }
        }
    }

    #[test]
    fn tri3_shell_modal_frequency_matches_beam_theory() {
        let t = 0.01_f64;
        let scene = strip_scene(t);
        let res = run_modal_analysis(&scene, 2, Some(&materials_dir()))
            .expect("shell strip modal solve must run");
        assert_eq!(res.frequencies_hz.len(), 2);

        // Euler-Bernoulli cantilever, free long edges (narrow-strip limit):
        // f_n = lambda_n^2 / (2*pi*L^2) * sqrt(E*t^2/(12*rho))
        let e = 200.0e9_f64;
        let rho = 7850.0_f64;
        let c = (e * t * t / (12.0 * rho)).sqrt() / (2.0 * std::f64::consts::PI);
        let f1 = 1.875_104_07_f64.powi(2) * c;
        let f2 = 4.694_091_13_f64.powi(2) * c;

        let e1 = (res.frequencies_hz[0] - f1).abs() / f1;
        let e2 = (res.frequencies_hz[1] - f2).abs() / f2;
        assert!(
            e1 < 0.04,
            "mode 1 {:.3} Hz vs beam theory {:.3} Hz ({:.1}%)",
            res.frequencies_hz[0],
            f1,
            e1 * 100.0
        );
        assert!(
            e2 < 0.10,
            "mode 2 {:.3} Hz vs beam theory {:.3} Hz ({:.1}%)",
            res.frequencies_hz[1],
            f2,
            e2 * 100.0
        );
    }

    #[test]
    fn modal_frequency_scales_linearly_with_thickness() {
        // Same mesh at thickness t and 2t: bending stiffness scales as t^3 and
        // mass as t, so every frequency must scale by exactly 2. A fake or
        // arbitrary mass term breaks this ratio immediately.
        let thin = run_modal_analysis(&strip_scene(0.005), 1, Some(&materials_dir()))
            .expect("thin strip modal solve");
        let thick = run_modal_analysis(&strip_scene(0.010), 1, Some(&materials_dir()))
            .expect("thick strip modal solve");
        let ratio = thick.frequencies_hz[0] / thin.frequencies_hz[0];
        assert!(
            (ratio - 2.0).abs() < 0.02,
            "f(2t)/f(t) = {ratio:.4}, expected ~2.0"
        );
    }

    fn bar_mesh(n: usize) -> StructMesh {
        let nodes: Vec<[f64; 3]> = (0..=n)
            .map(|i| [i as f64 / n as f64, 0.0, 0.0])
            .collect();
        let elements = (0..n)
            .map(|i| ElementRecord {
                id: i,
                kind: ElementKind::Bar2,
                nodes: vec![i, i + 1],
                physical_tag: None,
            })
            .collect();
        StructMesh {
            nodes,
            elements,
            node_sets: HashMap::new(),
            element_sets: HashMap::new(),
        }
    }

    fn conduction_scene(n: usize) -> ThermalScene {
        ThermalScene {
            case_name: "thermal_test".to_string(),
            material: "Steel 4340".to_string(),
            area_m2: 1.0e-4,
            mesh: bar_mesh(n),
            fixed_temperatures: vec![TemperatureBc {
                node: 0,
                temperature_k: 600.0,
            }],
            nodal_heat_w: Vec::new(),
            convection_bcs: Vec::new(),
            radiation_bcs: Vec::new(),
            initial_temperature_k: 300.0,
            transient_dt_s: None,
            transient_steps: 0,
        }
    }

    #[test]
    fn steady_radiation_balances_conduction_at_the_free_end() {
        // A rod held at 600 K with an insulated side and a radiating free end.
        // The converged nodal temperature must satisfy the nonlinear surface
        // energy balance eps*sigma*A*(T^4 - T_inf^4) = k*A_c*(T0 - T)/L.
        // A single linearisation at the initial guess cannot satisfy this.
        let n = 8;
        let rad_area = 2.0e-2;
        let mut scene = conduction_scene(n);
        scene.radiation_bcs = vec![RadiationBc {
            node: n,
            emissivity: 0.8,
            area_m2: rad_area,
            t_inf_k: 300.0,
        }];
        let res = run_thermal_analysis(&scene, Some(&materials_dir()))
            .expect("steady radiation solve must converge");
        let mat = load_material("Steel 4340", Some(&materials_dir())).expect("material");
        let k = mat.require_thermal().expect("thermal props").k_w_mk;
        let t_tip = res.nodal_temperatures_k[n];
        let q_in = k * scene.area_m2 * (600.0 - t_tip) / 1.0;
        let q_out = 0.8 * STEFAN_BOLTZMANN * rad_area * (t_tip.powi(4) - 300.0_f64.powi(4));
        assert!(
            q_out.abs() > 0.0,
            "the radiation sink must be non-zero at T_tip = {t_tip} K"
        );
        let rel = (q_in - q_out).abs() / q_out.abs();
        assert!(
            rel < 1e-5,
            "radiation balance off by {rel:.3e} (q_in={q_in:.4e} W, q_out={q_out:.4e} W, T_tip={t_tip:.3} K)"
        );
        assert!(
            t_tip > 300.0 && t_tip < 600.0,
            "tip temperature {t_tip} K must sit between the sink and the clamp"
        );
    }

    #[test]
    fn out_of_range_thermal_bc_is_refused_not_silently_dropped() {
        let mut scene = conduction_scene(2);
        scene.convection_bcs = vec![ConvectionBc {
            node: 7,
            h_w_m2k: 25.0,
            area_m2: 0.01,
            t_inf_k: 300.0,
        }];
        let err = run_thermal_analysis(&scene, Some(&materials_dir()))
            .expect_err("a BC on a missing node must not be ignored");
        assert!(
            matches!(
                err,
                ThermalError::NodeOutOfRange {
                    field: "convection_bcs.node",
                    node: 7,
                    n_nodes: 3,
                }
            ),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn transient_without_steps_is_refused() {
        let mut scene = conduction_scene(2);
        scene.transient_dt_s = Some(0.5);
        scene.transient_steps = 0;
        let err = run_thermal_analysis(&scene, Some(&materials_dir()))
            .expect_err("a transient with 0 steps has no result");
        assert!(
            err.to_string().contains("transient_steps"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn transient_cooling_matches_the_single_dof_time_constant() {
        // One bar element, node 0 held at 500 K, node 1 convecting to 300 K.
        // The consistent capacity is (rho cp A L / 6) [[2, 1], [1, 2]]. With
        // node 0 fixed, its row drops out and node 1's diagonal term is the
        // whole capacity acting on dT1/dt: C = (1/3) rho cp A L (the 1/6
        // off-diagonal multiplies dT0/dt = 0, it is not part of C). Node 1
        // then decays toward its steady value with tau = C / (k A / L + h A),
        // and backward Euler must reproduce that decay; a wrong capacity or a
        // dropped BC would not.
        let area = 1.0e-4;
        let length = 0.05;
        let h = 40.0;
        let area_conv = 2.0 * length * 0.01; // two 1 cm tall sides
        let mut scene = conduction_scene(1);
        scene.area_m2 = area;
        scene.mesh.nodes = vec![[0.0, 0.0, 0.0], [length, 0.0, 0.0]];
        scene.fixed_temperatures = vec![TemperatureBc {
            node: 0,
            temperature_k: 500.0,
        }];
        scene.convection_bcs = vec![ConvectionBc {
            node: 1,
            h_w_m2k: h,
            area_m2: area_conv,
            t_inf_k: 300.0,
        }];
        scene.initial_temperature_k = 300.0;

        let mat = load_material("Steel 4340", Some(&materials_dir())).expect("material");
        let therm = mat.require_thermal().expect("thermal props");
        let k = therm.k_w_mk;
        // Read the capacity from the element routine so the test cannot drift
        // from the assembly it is checking.
        let (_, ce, _) = crate::element::bar2_thermal_2x2(
            [0.0, 0.0, 0.0],
            [length, 0.0, 0.0],
            k,
            mat.rho_kg_m3,
            therm.cp_j_kgk,
            area,
        )
        .expect("thermal element");
        let cap = ce[1][1];
        let conductance = k * area / length + h * area_conv;
        let tau = cap / conductance;
        // Steady state of the same single DOF.
        let t_steady = (k * area / length * 500.0 + h * area_conv * 300.0) / conductance;

        let steps = 400usize;
        let dt = tau / 100.0;
        scene.transient_dt_s = Some(dt);
        scene.transient_steps = steps;
        let res = run_thermal_analysis(&scene, Some(&materials_dir())).expect("transient");
        let t_end = steps as f64 * dt;
        let exact = |t: f64| t_steady + (300.0 - t_steady) * (-t / tau).exp();
        let err_coarse = (res.nodal_temperatures_k[1] - exact(t_end)).abs();

        // Backward Euler is first order: halving dt must halve the error.
        scene.transient_steps = 2 * steps;
        scene.transient_dt_s = Some(0.5 * dt);
        let fine = run_thermal_analysis(&scene, Some(&materials_dir())).expect("transient");
        let err_fine = (fine.nodal_temperatures_k[1] - exact(t_end)).abs();
        assert!(
            err_fine < 0.02 * exact(t_end),
            "refined transient is {err_fine:.4} K off the exact {:.4} K",
            exact(t_end)
        );
        let ratio = err_coarse / err_fine;
        assert!(
            (1.7..=2.3).contains(&ratio),
            "backward Euler error ratio {ratio:.3} (dt halved) should be ~2; \
             errors {err_coarse:.4} K -> {err_fine:.4} K, tau={tau:.4} s"
        );
    }

    #[test]
    fn thermal_stress_reports_balanced_reactions() {
        // A three-node bar held at both ends and heated: the thermal loads are
        // self-equilibrated, and adding a 1 kN axial load at the free middle
        // node must be balanced by the end reactions. This checks the
        // reaction/applied bookkeeping that used to be hardcoded zeros.
        let l = 1.0;
        let dt = 80.0;
        let area = 1.0e-4;
        let mesh = StructMesh {
            nodes: vec![[0.0, 0.0, 0.0], [0.5 * l, 0.0, 0.0], [l, 0.0, 0.0]],
            elements: vec![
                ElementRecord {
                    id: 0,
                    kind: ElementKind::Bar2,
                    nodes: vec![0, 1],
                    physical_tag: None,
                },
                ElementRecord {
                    id: 1,
                    kind: ElementKind::Bar2,
                    nodes: vec![1, 2],
                    physical_tag: None,
                },
            ],
            node_sets: HashMap::new(),
            element_sets: HashMap::new(),
        };
        let mut bcs = Vec::new();
        for (node, dofs) in [(0usize, 0..3), (1usize, 1..3), (2usize, 0..3)] {
            for dof in dofs {
                bcs.push(DirichletBc {
                    node,
                    dof,
                    value: 0.0,
                });
            }
        }
        let scene = StructScene {
            schema_version: blackbird_core::scene::CURRENT_SCHEMA_VERSION.to_string(),
            case_name: "constrained_thermal_reactions".to_string(),
            seed: 0,
            analysis: crate::recover::StructAnalysisKind::TrussLinearStatic,
            material: "Steel 4340".to_string(),
            bar_area_m2: area,
            sections: SectionConfig::default(),
            mesh,
            dirichlet_bcs: bcs,
            constraint_presets: Vec::new(),
            point_loads: vec![PointLoad {
                node: 1,
                force: [1000.0, 0.0, 0.0],
                moment: [0.0; 3],
            }],
            beam_loads: Vec::new(),
            face_pressures: Vec::new(),
            aero_field: None,
            gravity_mps2: None,
            centrifugal: None,
        };
        let out = run_bar_thermal_stress(&scene, dt, Some(&materials_dir())).expect("thermal stress");
        // The applied (thermal + point) load has no net y/z component.
        assert!(out.applied_load_sum_n[1].abs() < 1e-9);
        assert!(out.applied_load_sum_n[2].abs() < 1e-9);
        // Equilibrium: the end reactions must cancel the 1 kN axial load.
        let rel = (out.reaction_sum_n[0] + 1000.0).abs() / 1000.0;
        assert!(
            rel < 1e-9,
            "reaction sum {:e} N must balance the 1 kN load ({rel:.2e})",
            out.reaction_sum_n[0]
        );

        let mat = load_material("Steel 4340", Some(&materials_dir())).expect("material");
        let therm = mat.require_thermal().expect("thermal");
        let el = mat.require_isotropic_elastic().expect("elastic");
        let stress = el.e_pa * therm.alpha_per_k * dt;
        assert!(
            out.min_safety_factor_yield.is_some(),
            "a known yield strength must produce a safety factor"
        );
        // The reported peak must not be below the fully restrained value.
        assert!(
            out.max_abs_axial_stress_pa >= 0.999 * stress,
            "peak stress {:.4e} Pa below the restrained {stress:.4e} Pa",
            out.max_abs_axial_stress_pa
        );
        assert_eq!(out.load_path.top_element_ids.len(), 2);
    }
}
