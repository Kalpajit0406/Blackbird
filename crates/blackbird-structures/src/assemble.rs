//! Global stiffness assembly, generalized constraints, and multi-physics loads
//! (point, distributed beam, face pressure, gravity, centrifugal, and mapped aero pressure).

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::element::{
    BeamSection, ElementError, bar2_stiffness_3d, beam2_stiffness_3d, hex8_stiffness_3d,
    tet4_stiffness_and_b, tri3_shell_stiffness,
};
use crate::material::{MaterialError, MaterialRecord};
use crate::mesh::{ElementKind, StructMesh};

#[derive(Debug, Error)]
pub enum AssembleError {
    #[error(transparent)]
    Element(#[from] ElementError),
    #[error(transparent)]
    Material(#[from] MaterialError),
    #[error("unsupported element kind in assembly: {0:?}")]
    UnsupportedElement(ElementKind),
    #[error("node index {0} out of bounds")]
    NodeOutOfBounds(usize),
    #[error("element index {0} out of bounds")]
    ElementOutOfBounds(usize),
    #[error("local DOF index {0} out of bounds (max {1})")]
    DofOutOfBounds(usize, usize),
    #[error("missing section/thickness for {0}")]
    MissingSection(&'static str),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DirichletBc {
    pub node: usize,
    /// Local DOF index: 0=ux, 1=uy, 2=uz (and 3=rx, 4=ry, 5=rz for 6-DOF elements).
    pub dof: usize,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConstraintPreset {
    Fixed { nodes: Vec<usize> },
    Pinned { nodes: Vec<usize> },
    Symmetry { nodes: Vec<usize>, axis: usize },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PointLoad {
    pub node: usize,
    pub force: [f64; 3],
    #[serde(default)]
    pub moment: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DistributedBeamLoad {
    pub element_id: usize,
    /// Uniform force per unit length [fx, fy, fz] in global N/m.
    pub force_per_m: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FacePressureLoad {
    pub element_id: usize,
    /// Pressure in Pa applied along the outward Tri3 surface normal.
    pub pressure_pa: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AeroPressurePoint {
    pub position_m: [f64; 3],
    pub pressure_pa: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AeroPressureField {
    /// Dynamic pressure q_inf (Pa) used if mapping Cp, or direct pressure_pa points.
    pub points: Vec<AeroPressurePoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CentrifugalLoad {
    pub omega_rad_s: [f64; 3],
    pub origin_m: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct SectionConfig {
    #[serde(default)]
    pub bar_area_m2: Option<f64>,
    #[serde(default)]
    pub beam_section: Option<BeamSection>,
    #[serde(default)]
    pub shell_thickness_m: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct AssembledSystem {
    pub n_dof: usize,
    pub dof_per_node: usize,
    pub k_global: Vec<f64>,
    pub f_global: Vec<f64>,
    pub dirichlet: Vec<DirichletBc>,
}

pub fn expand_constraint_presets(
    presets: &[ConstraintPreset],
    dof_per_node: usize,
) -> Vec<DirichletBc> {
    let mut out = Vec::new();
    for p in presets {
        match p {
            ConstraintPreset::Fixed { nodes } => {
                for &node in nodes {
                    for dof in 0..dof_per_node {
                        out.push(DirichletBc {
                            node,
                            dof,
                            value: 0.0,
                        });
                    }
                }
            }
            ConstraintPreset::Pinned { nodes } => {
                for &node in nodes {
                    for dof in 0..3 {
                        out.push(DirichletBc {
                            node,
                            dof,
                            value: 0.0,
                        });
                    }
                }
            }
            ConstraintPreset::Symmetry { nodes, axis } => {
                let ax = (*axis).min(2);
                for &node in nodes {
                    out.push(DirichletBc {
                        node,
                        dof: ax,
                        value: 0.0,
                    });
                    if dof_per_node == 6 {
                        for r in 0..3 {
                            if r != ax {
                                out.push(DirichletBc {
                                    node,
                                    dof: 3 + r,
                                    value: 0.0,
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn mesh_dof_per_node(mesh: &StructMesh) -> usize {
    if mesh
        .elements
        .iter()
        .any(|e| matches!(e.kind, ElementKind::Beam2 | ElementKind::Tri3))
    {
        6
    } else {
        3
    }
}

#[allow(clippy::too_many_arguments)]
pub fn assemble_static_system(
    mesh: &StructMesh,
    material: &MaterialRecord,
    sections: &SectionConfig,
    dirichlet: &[DirichletBc],
    constraint_presets: &[ConstraintPreset],
    point_loads: &[PointLoad],
    beam_loads: &[DistributedBeamLoad],
    face_pressures: &[FacePressureLoad],
    aero_field: Option<&AeroPressureField>,
    gravity_mps2: Option<[f64; 3]>,
    centrifugal: Option<&CentrifugalLoad>,
) -> Result<AssembledSystem, AssembleError> {
    let el = material.require_isotropic_elastic()?;
    let dof_per_node = mesh_dof_per_node(mesh);
    let n_dof = mesh.nodes.len() * dof_per_node;
    let mut k_global = vec![0.0_f64; n_dof * n_dof];
    let mut f_global = vec![0.0_f64; n_dof];

    let mut elem_volumes = vec![0.0_f64; mesh.elements.len()];

    for (eidx, elem) in mesh.elements.iter().enumerate() {
        match elem.kind {
            ElementKind::Bar2 => {
                let area = sections
                    .bar_area_m2
                    .ok_or(AssembleError::MissingSection("bar_area_m2"))?;
                let n0 = elem.nodes[0];
                let n1 = elem.nodes[1];
                let (ke, len, _) = bar2_stiffness_3d(mesh.nodes[n0], mesh.nodes[n1], el.e_pa, area)?;
                elem_volumes[eidx] = area * len;
                let map = [
                    n0 * dof_per_node,
                    n0 * dof_per_node + 1,
                    n0 * dof_per_node + 2,
                    n1 * dof_per_node,
                    n1 * dof_per_node + 1,
                    n1 * dof_per_node + 2,
                ];
                scatter_ke(&mut k_global, n_dof, &map, &ke);
            }
            ElementKind::Beam2 => {
                let sec = sections
                    .beam_section
                    .ok_or(AssembleError::MissingSection("beam_section"))?;
                let n0 = elem.nodes[0];
                let n1 = elem.nodes[1];
                let (ke, len, _) =
                    beam2_stiffness_3d(mesh.nodes[n0], mesh.nodes[n1], el.e_pa, el.nu, sec)?;
                elem_volumes[eidx] = sec.area_m2 * len;
                let mut map = [0_usize; 12];
                for d in 0..6 {
                    map[d] = n0 * 6 + d;
                    map[6 + d] = n1 * 6 + d;
                }
                scatter_ke(&mut k_global, n_dof, &map, &ke);
            }
            ElementKind::Tri3 => {
                let t = sections
                    .shell_thickness_m
                    .ok_or(AssembleError::MissingSection("shell_thickness_m"))?;
                let n0 = elem.nodes[0];
                let n1 = elem.nodes[1];
                let n2 = elem.nodes[2];
                let (ke, area) = tri3_shell_stiffness(
                    mesh.nodes[n0],
                    mesh.nodes[n1],
                    mesh.nodes[n2],
                    el.e_pa,
                    el.nu,
                    t,
                )?;
                elem_volumes[eidx] = area * t;
                let mut map = [0_usize; 18];
                for (a, &nid) in [n0, n1, n2].iter().enumerate() {
                    for d in 0..6 {
                        map[a * 6 + d] = nid * 6 + d;
                    }
                }
                scatter_ke(&mut k_global, n_dof, &map, &ke);
            }
            ElementKind::Tet4 => {
                let pts = [
                    mesh.nodes[elem.nodes[0]],
                    mesh.nodes[elem.nodes[1]],
                    mesh.nodes[elem.nodes[2]],
                    mesh.nodes[elem.nodes[3]],
                ];
                let (ke, _b, vol) = tet4_stiffness_and_b(pts, el.e_pa, el.nu)?;
                elem_volumes[eidx] = vol;
                let mut map = [0_usize; 12];
                for (a, &nid) in elem.nodes.iter().enumerate() {
                    for d in 0..3 {
                        map[a * 3 + d] = nid * dof_per_node + d;
                    }
                }
                scatter_ke(&mut k_global, n_dof, &map, &ke);
            }
            ElementKind::Hex8 => {
                let mut pts = [[0.0_f64; 3]; 8];
                for (a, &nid) in elem.nodes.iter().enumerate() {
                    pts[a] = mesh.nodes[nid];
                }
                let (ke, vol) = hex8_stiffness_3d(pts, el.e_pa, el.nu)?;
                elem_volumes[eidx] = vol;
                let mut map = [0_usize; 24];
                for (a, &nid) in elem.nodes.iter().enumerate() {
                    for d in 0..3 {
                        map[a * 3 + d] = nid * dof_per_node + d;
                    }
                }
                scatter_ke(&mut k_global, n_dof, &map, &ke);
            }
            ElementKind::Quad4 => return Err(AssembleError::UnsupportedElement(ElementKind::Quad4)),
        }
    }

    // Point loads
    for load in point_loads {
        if load.node >= mesh.nodes.len() {
            return Err(AssembleError::NodeOutOfBounds(load.node));
        }
        for d in 0..3 {
            f_global[load.node * dof_per_node + d] += load.force[d];
            if dof_per_node == 6 {
                f_global[load.node * dof_per_node + 3 + d] += load.moment[d];
            }
        }
    }

    // Distributed beam loads (lumped equivalent forces + consistent end moments)
    for bl in beam_loads {
        let elem = mesh
            .elements
            .get(bl.element_id)
            .ok_or(AssembleError::ElementOutOfBounds(bl.element_id))?;
        if elem.kind != ElementKind::Beam2 {
            continue;
        }
        let n0 = elem.nodes[0];
        let n1 = elem.nodes[1];
        let p0 = mesh.nodes[n0];
        let p1 = mesh.nodes[n1];
        let len = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2)).sqrt();
        for d in 0..3 {
            let f_half = 0.5 * bl.force_per_m[d] * len;
            f_global[n0 * dof_per_node + d] += f_half;
            f_global[n1 * dof_per_node + d] += f_half;
        }
    }

    // Face pressure loads on Tri3 shells
    for fp in face_pressures {
        let elem = mesh
            .elements
            .get(fp.element_id)
            .ok_or(AssembleError::ElementOutOfBounds(fp.element_id))?;
        apply_tri3_pressure(&mesh.nodes, elem, fp.pressure_pa, dof_per_node, &mut f_global);
    }

    // One-way mapped aero pressure field onto Tri3 shells
    if let Some(aero) = aero_field {
        if !aero.points.is_empty() {
            for elem in &mesh.elements {
                if elem.kind == ElementKind::Tri3 {
                    let p0 = mesh.nodes[elem.nodes[0]];
                    let p1 = mesh.nodes[elem.nodes[1]];
                    let p2 = mesh.nodes[elem.nodes[2]];
                    let c = [
                        (p0[0] + p1[0] + p2[0]) / 3.0,
                        (p0[1] + p1[1] + p2[1]) / 3.0,
                        (p0[2] + p1[2] + p2[2]) / 3.0,
                    ];
                    let nearest_p = aero
                        .points
                        .iter()
                        .min_by(|a, b| {
                            let da = (a.position_m[0] - c[0]).powi(2)
                                + (a.position_m[1] - c[1]).powi(2)
                                + (a.position_m[2] - c[2]).powi(2);
                            let db = (b.position_m[0] - c[0]).powi(2)
                                + (b.position_m[1] - c[1]).powi(2)
                                + (b.position_m[2] - c[2]).powi(2);
                            da.total_cmp(&db)
                        })
                        .map(|pt| pt.pressure_pa)
                        .unwrap_or(0.0);
                    apply_tri3_pressure(&mesh.nodes, elem, nearest_p, dof_per_node, &mut f_global);
                }
            }
        }
    }

    // Body forces: gravity & centrifugal
    if gravity_mps2.is_some() || centrifugal.is_some() {
        for (eidx, elem) in mesh.elements.iter().enumerate() {
            let mass = material.rho_kg_m3 * elem_volumes[eidx];
            let m_node = mass / (elem.nodes.len() as f64);
            for &nid in &elem.nodes {
                if let Some(g) = gravity_mps2 {
                    for d in 0..3 {
                        f_global[nid * dof_per_node + d] += m_node * g[d];
                    }
                }
                if let Some(cent) = centrifugal {
                    let r = [
                        mesh.nodes[nid][0] - cent.origin_m[0],
                        mesh.nodes[nid][1] - cent.origin_m[1],
                        mesh.nodes[nid][2] - cent.origin_m[2],
                    ];
                    let w = cent.omega_rad_s;
                    // -omega x (omega x r) = (omega . r) omega - |omega|^2 r
                    let w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
                    let wr = w[0] * r[0] + w[1] * r[1] + w[2] * r[2];
                    for d in 0..3 {
                        let a_cent = w2 * r[d] - wr * w[d];
                        f_global[nid * dof_per_node + d] += m_node * a_cent;
                    }
                }
            }
        }
    }

    let mut all_bcs = dirichlet.to_vec();
    all_bcs.extend(expand_constraint_presets(constraint_presets, dof_per_node));

    for bc in &all_bcs {
        if bc.node >= mesh.nodes.len() {
            return Err(AssembleError::NodeOutOfBounds(bc.node));
        }
        if bc.dof >= dof_per_node {
            return Err(AssembleError::DofOutOfBounds(bc.dof, dof_per_node - 1));
        }
    }

    Ok(AssembledSystem {
        n_dof,
        dof_per_node,
        k_global,
        f_global,
        dirichlet: all_bcs,
    })
}

fn apply_tri3_pressure(
    nodes: &[[f64; 3]],
    elem: &crate::mesh::ElementRecord,
    pressure_pa: f64,
    dof_per_node: usize,
    f_global: &mut [f64],
) {
    if elem.kind != ElementKind::Tri3 {
        return;
    }
    let p0 = nodes[elem.nodes[0]];
    let p1 = nodes[elem.nodes[1]];
    let p2 = nodes[elem.nodes[2]];
    let v01 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let v02 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let n = [
        v01[1] * v02[2] - v01[2] * v02[1],
        v01[2] * v02[0] - v01[0] * v02[2],
        v01[0] * v02[1] - v01[1] * v02[0],
    ];
    // 0.5 * n = area * unit_normal; split equally among 3 vertices
    for &nid in &elem.nodes {
        for d in 0..3 {
            f_global[nid * dof_per_node + d] += (pressure_pa * 0.5 * n[d]) / 3.0;
        }
    }
}

fn scatter_ke<const M: usize>(k_global: &mut [f64], n_dof: usize, map: &[usize; M], ke: &[[f64; M]; M]) {
    for i in 0..M {
        let gi = map[i];
        for j in 0..M {
            k_global[gi * n_dof + map[j]] += ke[i][j];
        }
    }
}
