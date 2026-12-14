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
    #[error("no element with id {0} in the mesh (loads name elements by id, not by position)")]
    ElementOutOfBounds(usize),
    #[error("load targets element {element_id}, which is {kind:?}, not a {expected} element")]
    LoadOnWrongElement {
        element_id: usize,
        kind: ElementKind,
        expected: &'static str,
    },
    #[error("invalid load: {0}")]
    InvalidLoad(String),
    #[error("local DOF index {0} out of bounds (max {1})")]
    DofOutOfBounds(usize, usize),
    #[error("missing section/thickness for {0}")]
    MissingSection(&'static str),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DirichletBc {
    pub node: usize,
    /// Local DOF index: 0=ux, 1=uy, 2=uz (and 3=rx, 4=ry, 5=rz for 6-DOF elements).
    pub dof: usize,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
// deny_unknown_fields works on internally-tagged enums in current serde:
// a typo beside `nodes`/`axis` is refused naming the field, not dropped.
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ConstraintPreset {
    Fixed { nodes: Vec<usize> },
    Pinned { nodes: Vec<usize> },
    Symmetry { nodes: Vec<usize>, axis: usize },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PointLoad {
    pub node: usize,
    pub force: [f64; 3],
    #[serde(default)]
    pub moment: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DistributedBeamLoad {
    pub element_id: usize,
    /// Uniform force per unit length [fx, fy, fz] in global N/m.
    pub force_per_m: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FacePressureLoad {
    pub element_id: usize,
    /// Pressure in Pa applied along the outward Tri3 surface normal.
    pub pressure_pa: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AeroPressurePoint {
    pub position_m: [f64; 3],
    pub pressure_pa: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AeroPressureField {
    /// Dynamic pressure q_inf (Pa) used if mapping Cp, or direct pressure_pa points.
    pub points: Vec<AeroPressurePoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CentrifugalLoad {
    pub omega_rad_s: [f64; 3],
    pub origin_m: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(deny_unknown_fields)]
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

/// Loads name their target by element `id` — the same id results report —
/// never by position in `mesh.elements`. (Position lookup meant a scene
/// whose ids were offset or shuffled either failed on a load whose element
/// existed or, worse, loaded a different element silently.)
pub fn element_by_id(
    mesh: &StructMesh,
    element_id: usize,
) -> Result<&crate::mesh::ElementRecord, AssembleError> {
    mesh.elements
        .iter()
        .find(|e| e.id == element_id)
        .ok_or(AssembleError::ElementOutOfBounds(element_id))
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
        if !load.force.iter().chain(load.moment.iter()).all(|v| v.is_finite()) {
            return Err(AssembleError::InvalidLoad(format!(
                "point load on node {} must be finite, got force {:?} moment {:?}",
                load.node, load.force, load.moment
            )));
        }
        // A moment on a translational (3-DOF) mesh has nowhere to go; dropping
        // it silently would report a solve of a different load case.
        if dof_per_node != 6 && load.moment.iter().any(|m| *m != 0.0) {
            return Err(AssembleError::InvalidLoad(format!(
                "point load on node {} carries moment {:?} but this mesh has {dof_per_node} \
                 DOFs per node (no rotational DOFs); use Beam2/Tri3 elements or drop the moment",
                load.node, load.moment
            )));
        }
        for d in 0..3 {
            f_global[load.node * dof_per_node + d] += load.force[d];
            if dof_per_node == 6 {
                f_global[load.node * dof_per_node + 3 + d] += load.moment[d];
            }
        }
    }

    // Distributed beam loads: consistent nodal loads for a uniform load.
    // In the local frame a uniform load q gives [qL/2, qL^2/12, qL/2, -qL^2/12]
    // on (uy, rz) and [qL/2, -qL^2/12, qL/2, qL^2/12] on (uz, ry) for the
    // bending planes, plus qL/2 on each axial node. The end moments matter:
    // lumping the load without them gives the wrong deflection on coarse
    // meshes (and zero mid-span deflection for a one-element simply supported
    // beam). The local vector is rotated back to global with the element frame.
    for bl in beam_loads {
        let elem = element_by_id(mesh, bl.element_id)?;
        if elem.kind != ElementKind::Beam2 {
            return Err(AssembleError::LoadOnWrongElement {
                element_id: bl.element_id,
                kind: elem.kind,
                expected: "Beam2",
            });
        }
        if !bl.force_per_m.iter().all(|f| f.is_finite()) {
            return Err(AssembleError::InvalidLoad(format!(
                "beam_loads force_per_m for element {} must be finite",
                bl.element_id
            )));
        }
        let sec = sections
            .beam_section
            .ok_or(AssembleError::MissingSection("beam_section"))?;
        let n0 = elem.nodes[0];
        let n1 = elem.nodes[1];
        let (_, len, frame) =
            beam2_stiffness_3d(mesh.nodes[n0], mesh.nodes[n1], el.e_pa, el.nu, sec)?;
        // Global -> local load components (frame rows are the local axes).
        let q = [0, 1, 2].map(|k| {
            frame[k][0] * bl.force_per_m[0]
                + frame[k][1] * bl.force_per_m[1]
                + frame[k][2] * bl.force_per_m[2]
        });
        let moment = q.map(|v| v * len * len / 12.0);
        let mut f_local = [0.0_f64; 12];
        // Axial
        f_local[0] = q[0] * len / 2.0;
        f_local[6] = q[0] * len / 2.0;
        // Local x-y bending (uy, rz)
        f_local[1] = q[1] * len / 2.0;
        f_local[7] = q[1] * len / 2.0;
        f_local[5] = moment[1];
        f_local[11] = -moment[1];
        // Local x-z bending (uz, ry); `ry` is positive from +z toward +x.
        f_local[2] = q[2] * len / 2.0;
        f_local[8] = q[2] * len / 2.0;
        f_local[4] = -moment[2];
        f_local[10] = moment[2];

        for (node_offset, node) in [(0_usize, n0), (6, n1)] {
            for blk in 0..2 {
                let off = node_offset + blk * 3;
                let f3 = [f_local[off], f_local[off + 1], f_local[off + 2]];
                for i in 0..3 {
                    let g = frame[0][i] * f3[0] + frame[1][i] * f3[1] + frame[2][i] * f3[2];
                    f_global[node * dof_per_node + blk * 3 + i] += g;
                }
            }
        }
    }

    // Face pressure loads on Tri3 shells. A pressure naming a non-Tri3
    // element used to be dropped silently by apply_tri3_pressure, so the
    // run completed with zero load and a zero-displacement "result".
    for fp in face_pressures {
        let elem = element_by_id(mesh, fp.element_id)?;
        if elem.kind != ElementKind::Tri3 {
            return Err(AssembleError::LoadOnWrongElement {
                element_id: fp.element_id,
                kind: elem.kind,
                expected: "Tri3",
            });
        }
        if !fp.pressure_pa.is_finite() {
            return Err(AssembleError::InvalidLoad(format!(
                "face_pressures pressure_pa for element {} must be finite, got {}",
                fp.element_id, fp.pressure_pa
            )));
        }
        apply_tri3_pressure(&mesh.nodes, elem, fp.pressure_pa, dof_per_node, &mut f_global);
    }

    // One-way mapped aero pressure field onto Tri3 shells
    if let Some(aero) = aero_field {
        if aero.points.is_empty() {
            return Err(AssembleError::InvalidLoad(
                "aero_field is present but carries no points, so it would apply zero pressure \
                 to every shell; drop the field or supply its mapped pressures"
                    .to_string(),
            ));
        }
        if let Some(bad) = aero
            .points
            .iter()
            .position(|pt| !pt.pressure_pa.is_finite() || !pt.position_m.iter().all(|c| c.is_finite()))
        {
            return Err(AssembleError::InvalidLoad(format!(
                "aero_field point {bad} is not finite (position {:?}, pressure {} Pa)",
                aero.points[bad].position_m, aero.points[bad].pressure_pa
            )));
        }
        let mut shells_seen = 0usize;
        for elem in &mesh.elements {
            if elem.kind == ElementKind::Tri3 {
                shells_seen += 1;
                let p0 = mesh.nodes[elem.nodes[0]];
                let p1 = mesh.nodes[elem.nodes[1]];
                let p2 = mesh.nodes[elem.nodes[2]];
                let c = [
                    (p0[0] + p1[0] + p2[0]) / 3.0,
                    (p0[1] + p1[1] + p2[1]) / 3.0,
                    (p0[2] + p1[2] + p2[2]) / 3.0,
                ];
                // The empty case is refused above, so a nearest point always
                // exists; `map_or` with an error would be dead code, but a
                // silent 0.0 here used to look like a real pressure.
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
                    .ok_or_else(|| {
                        AssembleError::InvalidLoad(
                            "aero_field emptied between the guard and the shell loop".to_string(),
                        )
                    })?
                    .pressure_pa;
                apply_tri3_pressure(&mesh.nodes, elem, nearest_p, dof_per_node, &mut f_global);
            }
        }
        if shells_seen == 0 {
            return Err(AssembleError::InvalidLoad(format!(
                "aero_field maps onto Tri3 shell elements, but this mesh has no Tri3 elements \
                 ({} element(s) of other kinds); the pressure would be silently dropped",
                mesh.elements.len()
            )));
        }
    }

    // Body forces: gravity & centrifugal
    if let Some(g) = gravity_mps2 {
        if !g.iter().all(|v| v.is_finite()) {
            return Err(AssembleError::InvalidLoad(format!(
                "gravity_mps2 must be finite, got {g:?}"
            )));
        }
    }
    if let Some(cent) = centrifugal {
        if !cent
            .omega_rad_s
            .iter()
            .chain(cent.origin_m.iter())
            .all(|v| v.is_finite())
        {
            return Err(AssembleError::InvalidLoad(format!(
                "centrifugal omega_rad_s/origin_m must be finite, got {:?} about {:?}",
                cent.omega_rad_s, cent.origin_m
            )));
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    use crate::mesh::ElementRecord;
    use crate::solve::solve_linear_system;

    /// Global DOF offset of the tip node (node 1, six DOFs per node).
    const TIP: usize = 6;

    fn material() -> MaterialRecord {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("materials");
        crate::material::load_material("Steel 4340", Some(&dir)).unwrap()
    }

    fn cantilever(beam_loads: Vec<DistributedBeamLoad>) -> Vec<f64> {
        let mesh = StructMesh {
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            elements: vec![ElementRecord {
                id: 0,
                kind: ElementKind::Beam2,
                nodes: vec![0, 1],
                physical_tag: None,
            }],
            node_sets: Default::default(),
            element_sets: Default::default(),
        };
        let sec = BeamSection::rectangular(0.1, 0.1);
        let sections = SectionConfig {
            bar_area_m2: None,
            beam_section: Some(sec),
            shell_thickness_m: None,
        };
        let bcs: Vec<DirichletBc> = (0..6).map(|dof| DirichletBc { node: 0, dof, value: 0.0 }).collect();
        let sys = assemble_static_system(
            &mesh, &material(), &sections, &bcs, &[], &[], &beam_loads, &[], None, None, None,
        )
        .unwrap();
        solve_linear_system(&sys).unwrap().displacements
    }
    /// A uniform transverse load with consistent nodal moments reproduces the
    /// closed-form cantilever tip deflection `q L^4 / (8 E I)` on a single
    /// element. Lumping the load (no end moments) does not.
    #[test]
    fn uniform_transverse_load_matches_the_cantilever_closed_form() {
        let q = -1000.0_f64;
        let disp = cantilever(vec![DistributedBeamLoad {
            element_id: 0,
            force_per_m: [0.0, q, 0.0],
        }]);
        let e_pa = material().require_isotropic_elastic().unwrap().e_pa;
        let sec = BeamSection::rectangular(0.1, 0.1);
        let expected = q / (8.0 * e_pa * sec.iz_m4);
        let got = disp[TIP + 1];
        assert!(
            (got - expected).abs() / expected.abs() < 1e-6,
            "tip uy = {got} vs {expected}"
        );
        // No axial motion from a purely transverse load.
        assert!(disp[TIP].abs() < 1e-15);
    }

    /// Same check in the x-z bending plane, which exercises the `ry` moment
    /// signs (the opposite sign convention to `rz`).
    #[test]
    fn uniform_z_load_matches_the_cantilever_closed_form() {
        let q = -1000.0_f64;
        let disp = cantilever(vec![DistributedBeamLoad {
            element_id: 0,
            force_per_m: [0.0, 0.0, q],
        }]);
        let e_pa = material().require_isotropic_elastic().unwrap().e_pa;
        let sec = BeamSection::rectangular(0.1, 0.1);
        let expected = q / (8.0 * e_pa * sec.iy_m4);
        let got = disp[TIP + 2];
        assert!(
            (got - expected).abs() / expected.abs() < 1e-6,
            "tip uz = {got} vs {expected}"
        );
        assert!(disp[TIP + 1].abs() < 1e-15);
    }

    /// A uniform axial load splits qL/2 per node and gives `q L^2 / (2 E A)`.
    #[test]
    fn uniform_axial_load_matches_the_bar_closed_form() {        let q = 1000.0_f64;
        let disp = cantilever(vec![DistributedBeamLoad {
            element_id: 0,
            force_per_m: [q, 0.0, 0.0],
        }]);
        let e_pa = material().require_isotropic_elastic().unwrap().e_pa;
        let sec = BeamSection::rectangular(0.1, 0.1);
        let expected = q / (2.0 * e_pa * sec.area_m2);
        let got = disp[TIP];
        assert!(
            (got - expected).abs() / expected.abs() < 1e-6,
            "tip ux = {got} vs {expected}"
        );
        assert!(disp[TIP + 1].abs() < 1e-15);
    }

    /// A uniform mapped aero pressure puts `p * A` on the shell, along the
    /// element normal, split equally between the three corners. This is the
    /// one-way CFD-to-structure coupling used for panel/VLM loads, so a
    /// missing factor of the area or a wrong normal would scale every aero
    /// load in the project.
    #[test]
    fn aero_pressure_maps_to_p_times_area_on_the_shell() {
        let p = 1200.0_f64;
        // A right triangle in the z = 0 plane with legs 0.4 and 0.3 (area 0.06).
        let mesh = StructMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [0.4, 0.0, 0.0],
                [0.0, 0.3, 0.0],
            ],
            elements: vec![ElementRecord {
                id: 0,
                kind: ElementKind::Tri3,
                nodes: vec![0, 1, 2],
                physical_tag: None,
            }],
            node_sets: Default::default(),
            element_sets: Default::default(),
        };
        let sec = SectionConfig {
            shell_thickness_m: Some(0.005),
            ..SectionConfig::default()
        };
        let bcs: Vec<DirichletBc> = (0..3)
            .map(|dof| DirichletBc {
                node: 0,
                dof,
                value: 0.0,
            })
            .collect();
        let aero = AeroPressureField {
            points: vec![
                AeroPressurePoint {
                    position_m: [0.1, 0.1, 0.0],
                    pressure_pa: p,
                },
                // A far-away point at a different pressure must not be chosen.
                AeroPressurePoint {
                    position_m: [50.0, 50.0, 50.0],
                    pressure_pa: -p,
                },
            ],
        };
        let sys = assemble_static_system(
            &mesh,
            &material(),
            &sec,
            &bcs,
            &[],
            &[],
            &[],
            &[],
            Some(&aero),
            None,
            None,
        )
        .expect("aero load assembles");
        let dof = sys.dof_per_node;
        let mut total = [0.0_f64; 3];
        for node in 0..3 {
            for (d, slot) in total.iter_mut().enumerate() {
                *slot += sys.f_global[node * dof + d];
            }
        }
        // Normal is +z, magnitude 0.4 * 0.3 = 0.12 (twice the area 0.06).
        assert!((total[0]).abs() < 1e-12, "no in-plane force, got {}", total[0]);
        assert!((total[1]).abs() < 1e-12, "no in-plane force, got {}", total[1]);
        let expected = p * 0.06;
        assert!(
            (total[2] - expected).abs() / expected < 1e-12,
            "shell force {} N vs p*A = {} N",
            total[2],
            expected
        );
        // Equal thirds, so no artificial moment about the centroid direction.
        for node in 0..3 {
            assert!((sys.f_global[node * dof + 2] - expected / 3.0).abs() < 1e-12);
        }
    }

    /// An aero field that cannot reach anything is refused rather than
    /// silently contributing no load: an empty point list, a non-finite
    /// sample, or a mesh with no shells.
    #[test]
    fn unusable_aero_fields_are_refused() {
        let tri_mesh = StructMesh {
            nodes: vec![[0.0; 3], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
            elements: vec![ElementRecord {
                id: 0,
                kind: ElementKind::Tri3,
                nodes: vec![0, 1, 2],
                physical_tag: None,
            }],
            node_sets: Default::default(),
            element_sets: Default::default(),
        };
        let tet_mesh = StructMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            elements: vec![ElementRecord {
                id: 0,
                kind: ElementKind::Tet4,
                nodes: vec![0, 1, 2, 3],
                physical_tag: None,
            }],
            node_sets: Default::default(),
            element_sets: Default::default(),
        };
        let bcs = vec![DirichletBc {
            node: 0,
            dof: 0,
            value: 0.0,
        }];
        let run = |mesh: &StructMesh, aero: &AeroPressureField| {
            assemble_static_system(
                mesh,
                &material(),
                &SectionConfig {
                    shell_thickness_m: Some(0.01),
                    ..SectionConfig::default()
                },
                &bcs,
                &[],
                &[],
                &[],
                &[],
                Some(aero),
                None,
                None,
            )
            .unwrap_err()
        };

        let empty = AeroPressureField { points: vec![] };
        let err = run(&tri_mesh, &empty);
        assert!(matches!(err, AssembleError::InvalidLoad(_)), "{err}");
        assert!(err.to_string().contains("no points"), "{err}");

        let nan = AeroPressureField {
            points: vec![AeroPressurePoint {
                position_m: [0.0; 3],
                pressure_pa: f64::NAN,
            }],
        };
        let err = run(&tri_mesh, &nan);
        assert!(err.to_string().contains("point 0"), "{err}");

        let ok_points = AeroPressureField {
            points: vec![AeroPressurePoint {
                position_m: [0.0; 3],
                pressure_pa: 10.0,
            }],
        };
        let err = run(&tet_mesh, &ok_points);
        assert!(err.to_string().contains("no Tri3"), "{err}");
        assert!(err.to_string().contains("silently dropped"), "{err}");
    }

    /// A distributed load on a non-beam element is an error, not a silent no-op.
    #[test]
    fn beam_load_on_a_solid_is_refused() {
        let mesh = StructMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            elements: vec![ElementRecord {
                id: 0,
                kind: ElementKind::Tet4,
                nodes: vec![0, 1, 2, 3],
                physical_tag: None,
            }],
            node_sets: Default::default(),
            element_sets: Default::default(),
        };
        let bcs: Vec<DirichletBc> = (0..3).map(|dof| DirichletBc { node: 0, dof, value: 0.0 }).collect();
        let err = assemble_static_system(
            &mesh,
            &material(),
            &SectionConfig::default(),
            &bcs,
            &[],
            &[],
            &[DistributedBeamLoad { element_id: 0, force_per_m: [0.0, -1.0, 0.0] }],
            &[],
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, AssembleError::LoadOnWrongElement { .. }));
    }

    /// Loads name elements by `id`, not by position: with ids offset by 100
    /// a beam load on id 101 must land on the second element, and the same
    /// scene with sequential ids must give the identical force vector.
    /// Position lookup failed the offset scene ("element index 101 out of
    /// bounds") and would have loaded the wrong element for shuffled ids.
    #[test]
    fn beam_load_resolves_element_by_id_not_position() {
        let build = |ids: [usize; 2]| {
            let mesh = StructMesh {
                nodes: vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]],
                elements: vec![
                    ElementRecord {
                        id: ids[0],
                        kind: ElementKind::Beam2,
                        nodes: vec![0, 1],
                        physical_tag: None,
                    },
                    ElementRecord {
                        id: ids[1],
                        kind: ElementKind::Beam2,
                        nodes: vec![1, 2],
                        physical_tag: None,
                    },
                ],
                node_sets: Default::default(),
                element_sets: Default::default(),
            };
            let sections = SectionConfig {
                bar_area_m2: None,
                beam_section: Some(BeamSection::rectangular(0.05, 0.1)),
                shell_thickness_m: None,
            };
            assemble_static_system(
                &mesh,
                &material(),
                &sections,
                &[],
                &[ConstraintPreset::Fixed { nodes: vec![0] }],
                &[],
                &[DistributedBeamLoad {
                    element_id: ids[1],
                    force_per_m: [0.0, 0.0, -100.0],
                }],
                &[],
                None,
                None,
                None,
            )
            .unwrap()
            .f_global
        };
        let sequential = build([0, 1]);
        let offset = build([100, 101]);
        assert_eq!(sequential, offset);
        // Total applied z force: -100 N/m over the 0.5 m element.
        let fz: f64 = (0..3).map(|n| sequential[n * 6 + 2]).sum();
        assert!((fz + 50.0).abs() < 1e-9, "fz={fz}");
    }

    /// A face pressure on a non-Tri3 element and a moment on a
    /// translational mesh are errors, not silent drops.
    #[test]
    fn face_pressure_on_a_beam_and_moment_on_a_bar_are_refused() {
        let beam_mesh = StructMesh {
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            elements: vec![ElementRecord {
                id: 0,
                kind: ElementKind::Beam2,
                nodes: vec![0, 1],
                physical_tag: None,
            }],
            node_sets: Default::default(),
            element_sets: Default::default(),
        };
        let sections = SectionConfig {
            bar_area_m2: None,
            beam_section: Some(BeamSection::rectangular(0.05, 0.1)),
            shell_thickness_m: None,
        };
        let err = assemble_static_system(
            &beam_mesh,
            &material(),
            &sections,
            &[],
            &[ConstraintPreset::Fixed { nodes: vec![0] }],
            &[],
            &[],
            &[FacePressureLoad {
                element_id: 0,
                pressure_pa: 1000.0,
            }],
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, AssembleError::LoadOnWrongElement { .. }), "{err}");

        let bar_mesh = StructMesh {
            elements: vec![ElementRecord {
                id: 0,
                kind: ElementKind::Bar2,
                nodes: vec![0, 1],
                physical_tag: None,
            }],
            ..beam_mesh
        };
        let err = assemble_static_system(
            &bar_mesh,
            &material(),
            &SectionConfig {
                bar_area_m2: Some(1.0e-4),
                ..Default::default()
            },
            &[],
            &[ConstraintPreset::Fixed { nodes: vec![0] }],
            &[PointLoad {
                node: 1,
                force: [0.0; 3],
                moment: [0.0, 0.0, 10.0],
            }],
            &[],
            &[],
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, AssembleError::InvalidLoad(_)), "{err}");
        assert!(err.to_string().contains("no rotational DOFs"), "{err}");
    }
}
