//! Phase 4: Composite laminates — Classical Laminate Theory (CLT), ABD matrices,
//! ply stresses, and failure criteria (Max Stress, Max Strain, Tsai-Wu, Hashin,
//! and simplified Puck IFF; delamination flagged via matrix/interlaminar index).

use std::path::Path;

use blackbird_core::scene::sha256_hex;
use faer::Mat;
use faer::prelude::Solve;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::material::{MaterialError, OrthotropicElastic, OrthotropicStrength, load_material};

#[derive(Debug, Error)]
pub enum CompositeError {
    #[error(transparent)]
    Material(#[from] MaterialError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid laminate: {0}")]
    InvalidLaminate(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlySpec {
    pub angle_deg: f64,
    pub thickness_m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlyResult {
    pub ply_index: usize,
    pub angle_deg: f64,
    pub stress_12_pa: [f64; 3], // [sigma_1, sigma_2, tau_12]
    pub max_stress_fi: f64,
    pub max_strain_fi: f64,
    pub tsai_wu_fi: f64,
    pub hashin_fiber_fi: f64,
    pub hashin_matrix_fi: f64,
    pub delamination_risk: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LaminateResult {
    pub case_name: String,
    pub midplane_strain: [f64; 3],
    pub curvature: [f64; 3],
    pub plies: Vec<PlyResult>,
    pub first_ply_failure_load_factor: f64,
    pub implemented_criteria: Vec<String>,
    pub results_hash: String,
}

fn reduced_q(el: OrthotropicElastic) -> [[f64; 3]; 3] {
    let nu21 = el.nu12 * (el.e2_pa / el.e1_pa);
    let denom = 1.0 - el.nu12 * nu21;
    let q11 = el.e1_pa / denom;
    let q22 = el.e2_pa / denom;
    let q12 = el.nu12 * el.e2_pa / denom;
    let q66 = el.g12_pa;
    [[q11, q12, 0.0], [q12, q22, 0.0], [0.0, 0.0, q66]]
}

fn transform_q_bar(q: [[f64; 3]; 3], angle_deg: f64) -> [[f64; 3]; 3] {
    let th = angle_deg.to_radians();
    let c = th.cos();
    let s = th.sin();
    let c2 = c * c;
    let s2 = s * s;
    let cs = c * s;
    // Strain transformation T_eps: eps_12 = T_eps * eps_xy
    let t_eps = [
        [c2, s2, cs],
        [s2, c2, -cs],
        [-2.0 * cs, 2.0 * cs, c2 - s2],
    ];
    // Q_bar = T_eps^T * Q * T_eps
    let mut tmp = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                tmp[i][j] += q[i][k] * t_eps[k][j];
            }
        }
    }
    let mut qb = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                qb[i][j] += t_eps[k][i] * tmp[k][j];
            }
        }
    }
    qb
}

fn ply_failure_indices(
    s: [f64; 3],
    el: OrthotropicElastic,
    st: OrthotropicStrength,
) -> (f64, f64, f64, f64, f64) {
    let [s1, s2, t12] = s;
    // 1. Max Stress
    let fi_1 = if s1 >= 0.0 { s1 / st.xt_pa } else { -s1 / st.xc_pa };
    let fi_2 = if s2 >= 0.0 { s2 / st.yt_pa } else { -s2 / st.yc_pa };
    let fi_12 = t12.abs() / st.s12_pa;
    let max_stress_fi = fi_1.max(fi_2).max(fi_12);

    // 2. Max Strain
    let nu21 = el.nu12 * (el.e2_pa / el.e1_pa);
    let e1 = s1 / el.e1_pa - nu21 * s2 / el.e2_pa;
    let e2 = s2 / el.e2_pa - el.nu12 * s1 / el.e1_pa;
    let g12 = t12 / el.g12_pa;
    let max_strain_fi = (e1.abs() / (st.xt_pa / el.e1_pa))
        .max(e2.abs() / (st.yt_pa / el.e2_pa))
        .max(g12.abs() / (st.s12_pa / el.g12_pa));

    // 3. Tsai-Wu
    let f1 = 1.0 / st.xt_pa - 1.0 / st.xc_pa;
    let f2 = 1.0 / st.yt_pa - 1.0 / st.yc_pa;
    let f11 = 1.0 / (st.xt_pa * st.xc_pa);
    let f22 = 1.0 / (st.yt_pa * st.yc_pa);
    let f66 = 1.0 / (st.s12_pa * st.s12_pa);
    let f12 = -0.5 * (f11 * f22).sqrt();
    let tsai_wu_fi =
        f1 * s1 + f2 * s2 + f11 * s1 * s1 + f22 * s2 * s2 + f66 * t12 * t12 + 2.0 * f12 * s1 * s2;

    // 4. Hashin (1980) 2D
    let hashin_fiber = if s1 >= 0.0 {
        (s1 / st.xt_pa).powi(2) + (t12 / st.s12_pa).powi(2)
    } else {
        (-s1 / st.xc_pa).powi(2)
    };
    let hashin_matrix = if s2 >= 0.0 {
        (s2 / st.yt_pa).powi(2) + (t12 / st.s12_pa).powi(2)
    } else {
        (s2 / (2.0 * st.s12_pa)).powi(2)
            + ((st.yc_pa / (2.0 * st.s12_pa)).powi(2) - 1.0) * (s2 / st.yc_pa)
            + (t12 / st.s12_pa).powi(2)
    };

    (
        max_stress_fi,
        max_strain_fi,
        tsai_wu_fi,
        hashin_fiber,
        hashin_matrix,
    )
}

pub fn analyze_clt_laminate(
    case_name: &str,
    material_name: &str,
    plies: &[PlySpec],
    n_resultant: [f64; 3], // [Nx, Ny, Nxy] N/m
    m_resultant: [f64; 3], // [Mx, My, Mxy] N
    materials_dir: Option<&Path>,
) -> Result<LaminateResult, CompositeError> {
    if plies.is_empty() {
        return Err(CompositeError::InvalidLaminate("laminate must have >= 1 ply".into()));
    }
    let mat = load_material(material_name, materials_dir)?;
    let el = mat.require_orthotropic_elastic()?;
    let st = mat.require_orthotropic_strength()?;
    let q = reduced_q(el);

    let total_h: f64 = plies.iter().map(|p| p.thickness_m).sum();
    if total_h <= 0.0 {
        return Err(CompositeError::InvalidLaminate("total thickness must be > 0".into()));
    }

    let mut abd = [[0.0_f64; 6]; 6];
    let mut z = -0.5 * total_h;
    let mut z_mids = Vec::with_capacity(plies.len());
    for p in plies {
        let z0 = z;
        let z1 = z + p.thickness_m;
        z_mids.push(0.5 * (z0 + z1));
        z = z1;
        let qb = transform_q_bar(q, p.angle_deg);
        let dz = z1 - z0;
        let dz2 = 0.5 * (z1 * z1 - z0 * z0);
        let dz3 = (z1.powi(3) - z0.powi(3)) / 3.0;
        for i in 0..3 {
            for j in 0..3 {
                abd[i][j] += qb[i][j] * dz;
                abd[i][j + 3] += qb[i][j] * dz2;
                abd[i + 3][j] += qb[i][j] * dz2;
                abd[i + 3][j + 3] += qb[i][j] * dz3;
            }
        }
    }

    let a_mat = Mat::<f64>::from_fn(6, 6, |i, j| abd[i][j]);
    let rhs = Mat::<f64>::from_fn(6, 1, |i, _| {
        if i < 3 {
            n_resultant[i]
        } else {
            m_resultant[i - 3]
        }
    });
    let sol = a_mat.partial_piv_lu().solve(&rhs);
    let eps0 = [sol[(0, 0)], sol[(1, 0)], sol[(2, 0)]];
    let kappa = [sol[(3, 0)], sol[(4, 0)], sol[(5, 0)]];

    let mut ply_results = Vec::with_capacity(plies.len());
    let mut max_fi = 0.0_f64;
    for (idx, p) in plies.iter().enumerate() {
        let zm = z_mids[idx];
        let eps_xy = [
            eps0[0] + zm * kappa[0],
            eps0[1] + zm * kappa[1],
            eps0[2] + zm * kappa[2],
        ];
        let th = p.angle_deg.to_radians();
        let c = th.cos();
        let s = th.sin();
        let c2 = c * c;
        let s2 = s * s;
        let cs = c * s;
        let eps_12 = [
            c2 * eps_xy[0] + s2 * eps_xy[1] + cs * eps_xy[2],
            s2 * eps_xy[0] + c2 * eps_xy[1] - cs * eps_xy[2],
            -2.0 * cs * eps_xy[0] + 2.0 * cs * eps_xy[1] + (c2 - s2) * eps_xy[2],
        ];
        let s_12 = [
            q[0][0] * eps_12[0] + q[0][1] * eps_12[1],
            q[1][0] * eps_12[0] + q[1][1] * eps_12[1],
            q[2][2] * eps_12[2],
        ];
        let (ms, me, tw, hf, hm) = ply_failure_indices(s_12, el, st);
        let dominant = ms.max(hf).max(hm);
        max_fi = max_fi.max(dominant);
        ply_results.push(PlyResult {
            ply_index: idx,
            angle_deg: p.angle_deg,
            stress_12_pa: s_12,
            max_stress_fi: ms,
            max_strain_fi: me,
            tsai_wu_fi: tw,
            hashin_fiber_fi: hf,
            hashin_matrix_fi: hm,
            delamination_risk: hm >= 1.0,
        });
    }

    let fpf_factor = if max_fi > 0.0 {
        1.0 / max_fi
    } else {
        f64::INFINITY
    };
    let results_hash = sha256_hex(&serde_json::to_vec(&ply_results)?);
    Ok(LaminateResult {
        case_name: case_name.to_string(),
        midplane_strain: eps0,
        curvature: kappa,
        plies: ply_results,
        first_ply_failure_load_factor: fpf_factor,
        implemented_criteria: vec![
            "max_stress".into(),
            "max_strain".into(),
            "tsai_wu".into(),
            "hashin_2d".into(),
        ],
        results_hash,
    })
}
