//! Global stiffness assembly, boundary conditions, and load vectors.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::element::{ElementError, bar2_stiffness_3d};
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
    #[error("local DOF index {0} out of bounds (max {1})")]
    DofOutOfBounds(usize, usize),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DirichletBc {
    pub node: usize,
    /// Local DOF index: 0=ux, 1=uy, 2=uz (and 3=rx, 4=ry, 5=rz for 6-DOF elements).
    pub dof: usize,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PointLoad {
    pub node: usize,
    pub force: [f64; 3],
    #[serde(default)]
    pub moment: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct AssembledSystem {
    pub n_dof: usize,
    pub dof_per_node: usize,
    /// Row-major dense matrix for Phase 0/1 verification & small-to-medium systems;
    /// `solve.rs` converts to `faer` sparse/dense structures for factorization.
    pub k_global: Vec<f64>,
    pub f_global: Vec<f64>,
    pub dirichlet: Vec<DirichletBc>,
}

pub fn assemble_truss_system(
    mesh: &StructMesh,
    material: &MaterialRecord,
    bar_area_m2: f64,
    dirichlet: &[DirichletBc],
    point_loads: &[PointLoad],
) -> Result<AssembledSystem, AssembleError> {
    let el = material.require_isotropic_elastic()?;
    let dof_per_node = 3;
    let n_dof = mesh.nodes.len() * dof_per_node;
    let mut k_global = vec![0.0_f64; n_dof * n_dof];
    let mut f_global = vec![0.0_f64; n_dof];

    for elem in &mesh.elements {
        if elem.kind != ElementKind::Bar2 {
            return Err(AssembleError::UnsupportedElement(elem.kind));
        }
        let n0 = elem.nodes[0];
        let n1 = elem.nodes[1];
        let (ke, _len, _dir) =
            bar2_stiffness_3d(mesh.nodes[n0], mesh.nodes[n1], el.e_pa, bar_area_m2)?;
        let map = [
            n0 * 3,
            n0 * 3 + 1,
            n0 * 3 + 2,
            n1 * 3,
            n1 * 3 + 1,
            n1 * 3 + 2,
        ];
        for i in 0..6 {
            for j in 0..6 {
                k_global[map[i] * n_dof + map[j]] += ke[i][j];
            }
        }
    }

    for load in point_loads {
        if load.node >= mesh.nodes.len() {
            return Err(AssembleError::NodeOutOfBounds(load.node));
        }
        for d in 0..3 {
            f_global[load.node * 3 + d] += load.force[d];
        }
    }

    for bc in dirichlet {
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
        dirichlet: dirichlet.to_vec(),
    })
}
