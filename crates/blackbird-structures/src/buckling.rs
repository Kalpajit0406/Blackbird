//! Phase 3: Linear eigenvalue buckling (geometric stiffness `K + lambda * K_g = 0`).

use std::path::Path;

use blackbird_core::scene::sha256_hex;
use faer::{Mat, Side};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assemble::{
    AssembleError, assemble_static_system, expand_constraint_presets, mesh_dof_per_node,
};
use crate::element::{ElementError, beam2_stiffness_3d};
use crate::material::{MaterialError, load_material};
use crate::mesh::ElementKind;
use crate::recover::StructScene;
use crate::solve::{DENSE_EIGEN_MAX_DOF, SolveError, solve_linear_system};

#[derive(Debug, Error)]
pub enum BucklingError {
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
    #[error("buckling failed: {0}")]
    Failed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BucklingResult {
    pub case_name: String,
    pub load_factors: Vec<f64>,
    pub mode_shapes: Vec<Vec<f64>>,
    pub results_hash: String,
}

/// Consistent 12x12 geometric stiffness matrix for a 3D `Beam2` under axial force `n_axial`
/// (+tension, -compression).
pub fn beam2_geometric_stiffness_3d(
    p0: [f64; 3],
    p1: [f64; 3],
    n_axial: f64,
) -> Result<[[f64; 12]; 12], ElementError> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let dz = p1[2] - p0[2];
    let l = (dx * dx + dy * dy + dz * dz).sqrt();
    if !l.is_finite() || l <= 1e-12 {
        return Err(ElementError::DegenerateGeometry("zero-length beam".into()));
    }
    let ex = [dx / l, dy / l, dz / l];
    let ref_v = if ex[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let ey = norm3_v(cross3_v(ref_v, ex))
        .ok_or_else(|| ElementError::DegenerateGeometry("beam reference frame is singular".into()))?;
    let ez = norm3_v(cross3_v(ex, ey))
        .ok_or_else(|| ElementError::DegenerateGeometry("beam reference frame is singular".into()))?;
    let r = [ex, ey, ez];

    let fac = n_axial / (30.0 * l);
    let l2 = l * l;
    let mut kl = [[0.0_f64; 12]; 12];
    // Bending x-y (uy: 1,7; rz: 5,11)
    for (i, j, v) in [
        (1, 1, 36.0 * fac),
        (1, 5, 3.0 * l * fac),
        (1, 7, -36.0 * fac),
        (1, 11, 3.0 * l * fac),
        (5, 5, 4.0 * l2 * fac),
        (5, 7, -3.0 * l * fac),
        (5, 11, -l2 * fac),
        (7, 7, 36.0 * fac),
        (7, 11, -3.0 * l * fac),
        (11, 11, 4.0 * l2 * fac),
    ] {
        kl[i][j] = v;
        kl[j][i] = v;
    }
    // Bending x-z (uz: 2,8; ry: 4,10)
    for (i, j, v) in [
        (2, 2, 36.0 * fac),
        (2, 4, -3.0 * l * fac),
        (2, 8, -36.0 * fac),
        (2, 10, -3.0 * l * fac),
        (4, 4, 4.0 * l2 * fac),
        (4, 8, 3.0 * l * fac),
        (4, 10, -l2 * fac),
        (8, 8, 36.0 * fac),
        (8, 10, 3.0 * l * fac),
        (10, 10, 4.0 * l2 * fac),
    ] {
        kl[i][j] = v;
        kl[j][i] = v;
    }

    let mut t = [[0.0_f64; 12]; 12];
    for blk in 0..4 {
        let off = blk * 3;
        for i in 0..3 {
            for j in 0..3 {
                t[off + i][off + j] = r[i][j];
            }
        }
    }
    let mut tmp = [[0.0_f64; 12]; 12];
    for i in 0..12 {
        for j in 0..12 {
            let mut s = 0.0;
            for k in 0..12 {
                s += kl[i][k] * t[k][j];
            }
            tmp[i][j] = s;
        }
    }
    let mut kg = [[0.0_f64; 12]; 12];
    for i in 0..12 {
        for j in 0..12 {
            let mut s = 0.0;
            for k in 0..12 {
                s += t[k][i] * tmp[k][j];
            }
            kg[i][j] = s;
        }
    }
    Ok(kg)
}

/// Solves linear static preload `K * u = F`, builds `K_g`, and finds lowest positive
/// buckling load factors `lambda` satisfying `(K + lambda * K_g) * phi = 0`.
pub fn run_linear_buckling(
    scene: &StructScene,
    n_modes: usize,
    materials_dir: Option<&Path>,
) -> Result<BucklingResult, BucklingError> {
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
    let n_dof = sys.n_dof;
    let mut kg_global = vec![0.0_f64; n_dof * n_dof];

    for elem in &scene.mesh.elements {
        match elem.kind {
            ElementKind::Beam2 => {
                let bsec = sec
                    .beam_section
                    .ok_or(AssembleError::MissingSection("beam_section"))?;
                let n0 = elem.nodes[0];
                let n1 = elem.nodes[1];
                let (_ke, len, r) =
                    beam2_stiffness_3d(scene.mesh.nodes[n0], scene.mesh.nodes[n1], el.e_pa, el.nu, bsec)?;
                let mut u0 = [0.0; 3];
                let mut u1 = [0.0; 3];
                for d in 0..3 {
                    u0[d] = sol.displacements[n0 * 6 + d];
                    u1[d] = sol.displacements[n1 * 6 + d];
                }
                let du_ax = (u1[0] - u0[0]) * r[0][0]
                    + (u1[1] - u0[1]) * r[0][1]
                    + (u1[2] - u0[2]) * r[0][2];
                let n_axial = el.e_pa * bsec.area_m2 * du_ax / len;
                let kg = beam2_geometric_stiffness_3d(scene.mesh.nodes[n0], scene.mesh.nodes[n1], n_axial)?;
                let mut map = [0_usize; 12];
                for d in 0..6 {
                    map[d] = n0 * 6 + d;
                    map[6 + d] = n1 * 6 + d;
                }
                for i in 0..12 {
                    for j in 0..12 {
                        kg_global[map[i] * n_dof + map[j]] += kg[i][j];
                    }
                }
            }
            ElementKind::Tri3 => {
                // Membrane geometric stiffness for Tri3 plate buckling:
                // Kg_w = integral( (grad N)^T [Nxx Nxy; Nxy Nyy] (grad N) dA )
                let t = sec
                    .shell_thickness_m
                    .ok_or(AssembleError::MissingSection("shell_thickness_m"))?;
                let n0 = elem.nodes[0];
                let n1 = elem.nodes[1];
                let n2 = elem.nodes[2];
                let p0 = scene.mesh.nodes[n0];
                let p1 = scene.mesh.nodes[n1];
                let p2 = scene.mesh.nodes[n2];
                // Use the element's own frame builder. This branch used to
                // rebuild it inline and therefore skipped the degenerate and
                // sliver refusals: a zero-area element divided by `area2 = 0`
                // and wrote inf/NaN into the geometric stiffness while
                // `norm3_v`'s floor hid the lost direction.
                let loc = crate::element::tri3_local_frame(p0, p1, p2)?;
                let area = loc.area;
                let area2 = loc.area2;
                let e1 = loc.e1;
                let e2 = loc.e2;
                let e3 = loc.e3;
                let x = loc.x;
                let y = loc.y;
                let b = [y[1] - y[2], y[2] - y[0], y[0] - y[1]];
                let c = [x[2] - x[1], x[0] - x[2], x[1] - x[0]];

                // Membrane strains from global displacements projected to (e1, e2)
                let mut um = [0.0_f64; 6];
                for (a, &nid) in [n0, n1, n2].iter().enumerate() {
                    let ug = [
                        sol.displacements[nid * 6],
                        sol.displacements[nid * 6 + 1],
                        sol.displacements[nid * 6 + 2],
                    ];
                    um[2 * a] = dot3_v(ug, e1);
                    um[2 * a + 1] = dot3_v(ug, e2);
                }
                let mut exx = 0.0;
                let mut eyy = 0.0;
                let mut gxy = 0.0;
                for a in 0..3 {
                    exx += (b[a] / area2) * um[2 * a];
                    eyy += (c[a] / area2) * um[2 * a + 1];
                    gxy += (c[a] / area2) * um[2 * a] + (b[a] / area2) * um[2 * a + 1];
                }
                let fac = el.e_pa * t / (1.0 - el.nu * el.nu);
                let nxx = fac * (exx + el.nu * eyy);
                let nyy = fac * (el.nu * exx + eyy);
                let nxy = fac * 0.5 * (1.0 - el.nu) * gxy;

                // Out-of-plane w DOF in global coords (along e3)
                for a in 0..3 {
                    for bb in 0..3 {
                        let gval = area
                            * ((b[a] * b[bb] * nxx + c[a] * c[bb] * nyy
                                + (b[a] * c[bb] + c[a] * b[bb]) * nxy)
                                / (area2 * area2));
                        let na = elem.nodes[a];
                        let nb = elem.nodes[bb];
                        for i in 0..3 {
                            for j in 0..3 {
                                kg_global[(na * 6 + i) * n_dof + (nb * 6 + j)] +=
                                    gval * e3[i] * e3[j];
                            }
                        }
                    }
                }
            }
            other => {
                // Linear buckling needs a geometric-stiffness matrix per
                // element. A solid or shell family without one would
                // silently report "no buckling modes", which is wrong: the
                // structure may well buckle. Fail loudly instead.
                return Err(BucklingError::Failed(format!(
                    "linear buckling is not implemented for {other:?} elements; \
                     only Beam2 and Tri3 carry a geometric stiffness matrix"
                )));
            }
        }
    }

    let mut all_bcs = scene.dirichlet_bcs.clone();
    all_bcs.extend(expand_constraint_presets(&scene.constraint_presets, dof_per_node));
    let mut is_constrained = vec![false; n_dof];
    for bc in &all_bcs {
        let gdof = bc.node * dof_per_node + bc.dof;
        if gdof < n_dof {
            is_constrained[gdof] = true;
        }
    }
    let free_dofs: Vec<usize> = (0..n_dof).filter(|&d| !is_constrained[d]).collect();
    let nf = free_dofs.len();
    if nf == 0 {
        return Err(BucklingError::Solve(SolveError::NoFreeDofs));
    }
    if nf > DENSE_EIGEN_MAX_DOF {
        return Err(BucklingError::Solve(SolveError::DenseEigenLimitExceeded(nf)));
    }

    // Solve (-Kg_ff) * phi = mu * K_ff * phi where lambda = 1 / mu
    let k_ff = Mat::<f64>::from_fn(nf, nf, |i, j| {
        0.5 * (sys.k_global[free_dofs[i] * n_dof + free_dofs[j]]
            + sys.k_global[free_dofs[j] * n_dof + free_dofs[i]])
    });
    let neg_kg_ff = Mat::<f64>::from_fn(nf, nf, |i, j| {
        -0.5 * (kg_global[free_dofs[i] * n_dof + free_dofs[j]]
            + kg_global[free_dofs[j] * n_dof + free_dofs[i]])
    });

    let llt = k_ff
        .llt(Side::Lower)
        .map_err(|_| BucklingError::Solve(SolveError::EigenFactorizationFailed))?;
    let l = llt.L();
    let mut y = neg_kg_ff.clone();
    for j in 0..nf {
        for i in 0..nf {
            let mut sum = y[(i, j)];
            for k in 0..i {
                sum -= l[(i, k)] * y[(k, j)];
            }
            y[(i, j)] = sum / l[(i, i)];
        }
    }
    let mut a_std = Mat::<f64>::zeros(nf, nf);
    for i in 0..nf {
        for j in 0..=i {
            let mut sum = y[(i, j)];
            for k in 0..j {
                sum -= l[(j, k)] * a_std[(i, k)];
            }
            let val = sum / l[(j, j)];
            a_std[(i, j)] = val;
            a_std[(j, i)] = val;
        }
    }

    let eig = a_std
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| BucklingError::Solve(SolveError::EigenFactorizationFailed))?;
    let evals = eig.S().column_vector();
    let evecs = eig.U();

    let mut pos_modes: Vec<(f64, usize)> = (0..nf)
        .filter_map(|i| {
            let mu = evals[i];
            if mu > 1e-12 {
                Some((1.0 / mu, i))
            } else {
                None
            }
        })
        .collect();
    pos_modes.sort_by(|a, b| a.0.total_cmp(&b.0));

    if pos_modes.is_empty() {
        return Err(BucklingError::Failed(
            "no positive compressive buckling modes found".into(),
        ));
    }

    let keep = n_modes.min(pos_modes.len());
    let mut load_factors = Vec::with_capacity(keep);
    let mut mode_shapes = Vec::with_capacity(keep);
    for &(lam, col) in pos_modes.iter().take(keep) {
        load_factors.push(lam);
        let mut phi_f = vec![0.0_f64; nf];
        for i in (0..nf).rev() {
            let mut sum = evecs[(i, col)];
            for k in (i + 1)..nf {
                sum -= l[(k, i)] * phi_f[k];
            }
            phi_f[i] = sum / l[(i, i)];
        }
        let max_a = phi_f.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_a <= 0.0 || !max_a.is_finite() {
            // The back-substitution produced an all-zero mode shape. Normalizing
            // it against the old `max(1e-18)` wrote 1e18-scale garbage into the
            // reported eigenvector, which then looked like a real mode.
            return Err(BucklingError::Failed(format!(
                "eigenvector for load factor {lam:.6e} cannot be normalized: its largest free-DOF \
                 component is {max_a}"
            )));
        }
        let mut full = vec![0.0_f64; n_dof];
        for (idx, &gi) in free_dofs.iter().enumerate() {
            full[gi] = phi_f[idx] / max_a;
        }
        mode_shapes.push(full);
    }

    let results_hash = sha256_hex(&serde_json::to_vec(&load_factors)?);
    Ok(BucklingResult {
        case_name: scene.case_name.clone(),
        load_factors,
        mode_shapes,
        results_hash,
    })
}

fn cross3_v(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3_v(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Unit vector of `a`, or `None` when `a` has no direction. The old
/// `sqrt(..).max(1e-18)` returned `[0, 0, 0]` for a degenerate edge without
/// telling the caller, which silently zeroed the whole element's contribution.
fn norm3_v(a: [f64; 3]) -> Option<[f64; 3]> {
    let n = dot3_v(a, a).sqrt();
    if n <= 0.0 || !n.is_finite() {
        return None;
    }
    Some([a[0] / n, a[1] / n, a[2] / n])
}
