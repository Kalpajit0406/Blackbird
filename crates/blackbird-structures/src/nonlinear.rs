//! Phase 4: Nonlinear static FEA — Co-rotational large-deflection beams (Newton-Raphson),
//! bilinear von Mises plasticity, Neo-Hookean hyperelasticity, and node-to-surface
//! penalty contact (frictionless + Coulomb).

use blackbird_core::scene::sha256_hex;
use faer::Mat;
use faer::prelude::Solve;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::buckling::beam2_geometric_stiffness_3d;
use crate::element::{BeamSection, beam2_stiffness_3d};

#[derive(Debug, Error)]
pub enum NonlinearError {
    #[error("Newton-Raphson failed to converge at load step {step}: residual history {residual_history:?}")]
    NonConvergence {
        step: usize,
        residual_history: Vec<f64>,
    },
    #[error("invalid nonlinear parameter: {0}")]
    InvalidParam(String),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ContactState {
    Open,
    Stick,
    Slip,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContactResult {
    pub penetration_m: f64,
    pub normal_force_n: f64,
    pub tangential_force_n: f64,
    pub state: ContactState,
}

/// Evaluates node-to-surface penalty contact with optional Coulomb friction.
pub fn evaluate_penalty_contact(
    gap_m: f64,
    tangential_slip_m: f64,
    k_normal: f64,
    k_tangent: f64,
    mu_friction: f64,
) -> ContactResult {
    if gap_m >= 0.0 {
        return ContactResult {
            penetration_m: 0.0,
            normal_force_n: 0.0,
            tangential_force_n: 0.0,
            state: ContactState::Open,
        };
    }
    let pen = -gap_m;
    let fn_force = k_normal * pen;
    let ft_trial = k_tangent * tangential_slip_m;
    let ft_limit = mu_friction * fn_force;
    if mu_friction <= 0.0 {
        ContactResult {
            penetration_m: pen,
            normal_force_n: fn_force,
            tangential_force_n: 0.0,
            state: ContactState::Slip,
        }
    } else if ft_trial.abs() <= ft_limit {
        ContactResult {
            penetration_m: pen,
            normal_force_n: fn_force,
            tangential_force_n: ft_trial,
            state: ContactState::Stick,
        }
    } else {
        ContactResult {
            penetration_m: pen,
            normal_force_n: fn_force,
            tangential_force_n: ft_limit.copysign(ft_trial),
            state: ContactState::Slip,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LargeDeflectionCantileverResult {
    pub tip_x_m: f64,
    pub tip_y_m: f64,
    pub residual_history: Vec<f64>,
    pub results_hash: String,
}

/// Solves large-deflection planar cantilever beam under tip vertical load `fy_tip`
/// using Updated Lagrangian / Co-rotational Newton-Raphson with `n_el` Beam2 elements.
pub fn solve_large_deflection_cantilever(
    length_m: f64,
    e_pa: f64,
    nu: f64,
    sec: BeamSection,
    fy_tip_n: f64,
    n_el: usize,
    n_steps: usize,
) -> Result<LargeDeflectionCantileverResult, NonlinearError> {
    if n_el == 0 || n_steps == 0 || length_m <= 0.0 {
        return Err(NonlinearError::InvalidParam("n_el, n_steps, length_m must be > 0".into()));
    }
    let n_nodes = n_el + 1;
    let n_dof = n_nodes * 3; // planar [ux, uy, rz] per node
    let mut coords_x: Vec<f64> = (0..n_nodes)
        .map(|i| length_m * (i as f64) / (n_el as f64))
        .collect();
    let coords_y = vec![0.0_f64; n_nodes];
    let mut u = vec![0.0_f64; n_dof]; // total [ux, uy, rz]
    let mut residual_history = Vec::new();
    let l0 = length_m / (n_el as f64);

    // Constrained DOFs: node 0 [ux=0, uy=0, rz=0] -> free DOFs are 3..n_dof
    let nf = n_dof - 3;

    for step in 1..=n_steps {
        let lam = (step as f64) / (n_steps as f64);
        let target_fy = lam * fy_tip_n;
        let mut converged = false;

        for _iter in 0..40 {
            let mut kt = vec![0.0_f64; n_dof * n_dof];
            let mut fint = vec![0.0_f64; n_dof];

            for e in 0..n_el {
                let x0 = coords_x[e] + u[e * 3];
                let y0 = coords_y[e] + u[e * 3 + 1];
                let x1 = coords_x[e + 1] + u[(e + 1) * 3];
                let y1 = coords_y[e + 1] + u[(e + 1) * 3 + 1];
                let dx = x1 - x0;
                let dy = y1 - y0;
                let len = (dx * dx + dy * dy).sqrt();
                let beta = dy.atan2(dx);
                let cs = dx / len;
                let sn = dy / len;

                // Co-rotational local deformations:
                // u_bar = len - l0
                // theta1 = rz0 - beta, theta2 = rz1 - beta
                let u_bar = len - l0;
                let th1 = u[e * 3 + 2] - beta;
                let th2 = u[(e + 1) * 3 + 2] - beta;

                let n_ax = (e_pa * sec.area_m2 / l0) * u_bar;
                let eiz_l = e_pa * sec.iz_m4 / l0;
                let m1 = eiz_l * (4.0 * th1 + 2.0 * th2);
                let m2 = eiz_l * (2.0 * th1 + 4.0 * th2);
                let v_sh = (m1 + m2) / len;

                // Local nodal internal forces [fx0, fy0, m0, fx1, fy1, m1]
                let f_loc = [-n_ax, v_sh, m1, n_ax, -v_sh, m2];
                // Wait: moment equilibrium on beam of length len: m1 + m2 + fy1*len = 0 -> fy1 = -(m1+m2)/len?
                // Careful with sign: if th1=th2=0 and v_sh = (m1+m2)/len, let's check virtual work:
                // delta_u_bar = cs*(du1-du0) + sn*(dv1-dv0)
                // delta_beta = (-sn*(du1-du0) + cs*(dv1-dv0)) / len
                // delta_th1 = d_rz0 - delta_beta, delta_th2 = d_rz1 - delta_beta
                // fint_e = n_ax * d(u_bar) + m1 * d(th1) + m2 * d(th2)
                //        = n_ax * [-cs, -sn, 0, cs, sn, 0]
                //        + (m1 + m2)/len * [sn, -cs, 0, -sn, cs, 0] + [0, 0, m1, 0, 0, m2]
                let _ = f_loc;
                let fe = [
                    -n_ax * cs - v_sh * sn,
                    -n_ax * sn + v_sh * cs,
                    m1,
                    n_ax * cs + v_sh * sn,
                    n_ax * sn - v_sh * cs,
                    m2,
                ];
                let map = [e * 3, e * 3 + 1, e * 3 + 2, (e + 1) * 3, (e + 1) * 3 + 1, (e + 1) * 3 + 2];
                for i in 0..6 {
                    fint[map[i]] += fe[i];
                }

                // Current element tangent stiffness in global 3D -> extract planar [ux, uy, rz]
                let (ke3d, _, _) =
                    beam2_stiffness_3d([x0, y0, 0.0], [x1, y1, 0.0], e_pa, nu, sec).unwrap();
                let kg3d = beam2_geometric_stiffness_3d([x0, y0, 0.0], [x1, y1, 0.0], n_ax).unwrap();
                let p_idx = [0_usize, 1, 5, 6, 7, 11];
                for i in 0..6 {
                    for j in 0..6 {
                        kt[map[i] * n_dof + map[j]] += ke3d[p_idx[i]][p_idx[j]] + kg3d[p_idx[i]][p_idx[j]];
                    }
                }
            }

            let mut res = vec![0.0_f64; nf];
            let mut r_norm_sq = 0.0;
            for (i, r_out) in res.iter_mut().enumerate().take(nf) {
                let gi = i + 3;
                let f_ext = if gi == (n_nodes - 1) * 3 + 1 {
                    target_fy
                } else {
                    0.0
                };
                let r = f_ext - fint[gi];
                *r_out = r;
                r_norm_sq += r * r;
            }
            let r_norm = r_norm_sq.sqrt();
            let f_scale = target_fy.abs().max(1.0);
            residual_history.push(r_norm / f_scale);
            if r_norm / f_scale < 1e-6 {
                converged = true;
                break;
            }

            let k_mat = Mat::<f64>::from_fn(nf, nf, |i, j| kt[(i + 3) * n_dof + (j + 3)]);
            let rhs = Mat::<f64>::from_fn(nf, 1, |i, _| res[i]);
            let du = k_mat.partial_piv_lu().solve(&rhs);
            for i in 0..nf {
                u[i + 3] += du[(i, 0)];
            }
        }

        if !converged {
            return Err(NonlinearError::NonConvergence {
                step,
                residual_history,
            });
        }
    }

    let tip_x = coords_x[n_nodes - 1] + u[(n_nodes - 1) * 3];
    let tip_y = coords_y[n_nodes - 1] + u[(n_nodes - 1) * 3 + 1];
    let _ = &mut coords_x;
    let results_hash = sha256_hex(&serde_json::to_vec(&(tip_x, tip_y))?);
    Ok(LargeDeflectionCantileverResult {
        tip_x_m: tip_x,
        tip_y_m: tip_y,
        residual_history,
        results_hash,
    })
}

/// Bilinear isotropic hardening 1D von Mises plasticity return-mapping.
/// Returns `(stress_pa, plastic_strain, tangent_modulus_pa)`.
pub fn bilinear_plastic_1d(
    strain: f64,
    e_pa: f64,
    sigma_y_pa: f64,
    e_tan_pa: f64,
) -> (f64, f64, f64) {
    let s_trial = e_pa * strain;
    if s_trial.abs() <= sigma_y_pa {
        return (s_trial, 0.0, e_pa);
    }
    let sign = s_trial.signum();
    let eps_y = sigma_y_pa / e_pa;
    let d_eps = strain.abs() - eps_y;
    let stress = sign * (sigma_y_pa + e_tan_pa * d_eps);
    let eps_p = sign * (strain.abs() - stress.abs() / e_pa);
    (stress, eps_p, e_tan_pa)
}

/// Incompressible Neo-Hookean uniaxial nominal (1st Piola-Kirchhoff) and
/// Cauchy stress for stretch `lambda`:
/// `sigma_cauchy = mu * (lambda^2 - 1 / lambda)`, `P_nom = mu * (lambda - 1 / lambda^2)`.
pub fn neo_hookean_uniaxial_stress(lambda: f64, mu_pa: f64) -> Result<(f64, f64), NonlinearError> {
    if !lambda.is_finite() || lambda <= 0.0 || !mu_pa.is_finite() || mu_pa <= 0.0 {
        return Err(NonlinearError::InvalidParam(
            "stretch lambda and shear modulus mu_pa must be positive".into(),
        ));
    }
    let sigma_cauchy = mu_pa * (lambda * lambda - 1.0 / lambda);
    let p_nominal = mu_pa * (lambda - 1.0 / (lambda * lambda));
    Ok((sigma_cauchy, p_nominal))
}
