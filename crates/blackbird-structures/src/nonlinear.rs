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
    #[error("tangent stiffness is singular or produced a non-finite increment at load step {step} (check the load level, the section properties and the supports)")]
    SingularTangent { step: usize },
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

/// Evaluates node-to-surface penalty contact with optional Coulomb friction
/// (`ft <= mu * fn`). Negative stiffness or a negative friction coefficient is
/// refused rather than silently treated as frictionless.
pub fn evaluate_penalty_contact(
    gap_m: f64,
    tangential_slip_m: f64,
    k_normal: f64,
    k_tangent: f64,
    mu_friction: f64,
) -> Result<ContactResult, NonlinearError> {
    for (name, value) in [
        ("gap_m", gap_m),
        ("tangential_slip_m", tangential_slip_m),
        ("k_normal", k_normal),
        ("k_tangent", k_tangent),
        ("mu_friction", mu_friction),
    ] {
        if !value.is_finite() {
            return Err(NonlinearError::InvalidParam(format!("{name} = {value} must be finite")));
        }
    }
    if k_normal <= 0.0 {
        return Err(NonlinearError::InvalidParam(format!(
            "k_normal = {k_normal} must be positive"
        )));
    }
    if k_tangent < 0.0 {
        return Err(NonlinearError::InvalidParam(format!(
            "k_tangent = {k_tangent} must be non-negative"
        )));
    }
    if mu_friction < 0.0 {
        return Err(NonlinearError::InvalidParam(format!(
            "mu_friction = {mu_friction} must be non-negative"
        )));
    }
    if gap_m >= 0.0 {
        return Ok(ContactResult {
            penetration_m: 0.0,
            normal_force_n: 0.0,
            tangential_force_n: 0.0,
            state: ContactState::Open,
        });
    }
    let pen = -gap_m;
    let fn_force = k_normal * pen;
    let ft_trial = k_tangent * tangential_slip_m;
    let ft_limit = mu_friction * fn_force;
    if mu_friction <= 0.0 {
        Ok(ContactResult {
            penetration_m: pen,
            normal_force_n: fn_force,
            tangential_force_n: 0.0,
            state: ContactState::Slip,
        })
    } else if ft_trial.abs() <= ft_limit {
        Ok(ContactResult {
            penetration_m: pen,
            normal_force_n: fn_force,
            tangential_force_n: ft_trial,
            state: ContactState::Stick,
        })
    } else {
        Ok(ContactResult {
            penetration_m: pen,
            normal_force_n: fn_force,
            tangential_force_n: ft_limit.copysign(ft_trial),
            state: ContactState::Slip,
        })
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
    if n_el == 0 || n_steps == 0 || !(length_m.is_finite() && length_m > 0.0) {
        return Err(NonlinearError::InvalidParam(
            "n_el, n_steps and length_m must be positive and length_m finite".into(),
        ));
    }
    if !(e_pa.is_finite() && e_pa > 0.0) {
        return Err(NonlinearError::InvalidParam(format!("e_pa = {e_pa} must be finite and positive")));
    }
    if !(nu.is_finite() && nu > -1.0 && nu < 0.5) {
        return Err(NonlinearError::InvalidParam(format!(
            "nu = {nu} must lie inside (-1, 0.5)"
        )));
    }
    if !fy_tip_n.is_finite() {
        return Err(NonlinearError::InvalidParam("fy_tip_n must be finite".into()));
    }
    let n_nodes = n_el + 1;
    let n_dof = n_nodes * 3; // planar [ux, uy, rz] per node
    let coords_x: Vec<f64> = (0..n_nodes)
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
                // u_bar = len - l0, theta1 = rz0 - beta, theta2 = rz1 - beta.
                let u_bar = len - l0;
                let th1 = u[e * 3 + 2] - beta;
                let th2 = u[(e + 1) * 3 + 2] - beta;

                let n_ax = (e_pa * sec.area_m2 / l0) * u_bar;
                let eiz_l = e_pa * sec.iz_m4 / l0;
                let m1 = eiz_l * (4.0 * th1 + 2.0 * th2);
                let m2 = eiz_l * (2.0 * th1 + 4.0 * th2);
                let v_sh = (m1 + m2) / len;

                // d(u_bar) = [-cs, -sn, 0, cs, sn, 0] . du
                // d(beta)  = [ sn, -cs, 0, -sn, cs, 0] . du / len
                // d(theta1) = d(rz0) - d(beta), d(theta2) = d(rz1) - d(beta)
                // fint = n_ax d(u_bar) + m1 d(theta1) + m2 d(theta2).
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

                // Tangent stiffness in the current configuration: the linear
                // 3D beam stiffness rotated by the element frame plus the
                // geometric stiffness from the axial force. This is the standard
                // co-rotational approximate tangent (the incremental spin terms
                // are omitted), so convergence is linear rather than quadratic.
                let (ke3d, _, _) = beam2_stiffness_3d([x0, y0, 0.0], [x1, y1, 0.0], e_pa, nu, sec)
                    .map_err(|err| NonlinearError::InvalidParam(format!("element {e}: {err}")))?;
                let kg3d = beam2_geometric_stiffness_3d([x0, y0, 0.0], [x1, y1, 0.0], n_ax)
                    .map_err(|err| NonlinearError::InvalidParam(format!("element {e}: {err}")))?;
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
            if !r_norm.is_finite() {
                return Err(NonlinearError::SingularTangent { step });
            }
            residual_history.push(r_norm / f_scale);
            if r_norm / f_scale < 1e-6 {
                converged = true;
                break;
            }

            let k_mat = Mat::<f64>::from_fn(nf, nf, |i, j| kt[(i + 3) * n_dof + (j + 3)]);
            let rhs = Mat::<f64>::from_fn(nf, 1, |i, _| res[i]);
            let du = k_mat.partial_piv_lu().solve(&rhs);
            let mut increment_ok = true;
            for i in 0..nf {
                let d = du[(i, 0)];
                if !d.is_finite() {
                    increment_ok = false;
                }
                u[i + 3] += d;
            }
            if !increment_ok {
                return Err(NonlinearError::SingularTangent { step });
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
    let results_hash = sha256_hex(&serde_json::to_vec(&(tip_x, tip_y))?);
    Ok(LargeDeflectionCantileverResult {
        tip_x_m: tip_x,
        tip_y_m: tip_y,
        residual_history,
        results_hash,
    })
}

/// Bilinear isotropic hardening 1D von Mises plasticity return-mapping.
/// Returns `(stress_pa, plastic_strain, tangent_modulus_pa)`, where
/// `e_tan_pa` is the slope of the stress-strain curve in the plastic range
/// (`0` = elastic-perfectly-plastic, which must be below `e_pa`).
pub fn bilinear_plastic_1d(
    strain: f64,
    e_pa: f64,
    sigma_y_pa: f64,
    e_tan_pa: f64,
) -> Result<(f64, f64, f64), NonlinearError> {
    if !strain.is_finite() {
        return Err(NonlinearError::InvalidParam(format!("strain = {strain} must be finite")));
    }
    if !(e_pa.is_finite() && e_pa > 0.0) {
        return Err(NonlinearError::InvalidParam(format!("e_pa = {e_pa} must be finite and positive")));
    }
    if !(sigma_y_pa.is_finite() && sigma_y_pa > 0.0) {
        return Err(NonlinearError::InvalidParam(format!(
            "sigma_y_pa = {sigma_y_pa} must be finite and positive"
        )));
    }
    if !(e_tan_pa.is_finite() && e_tan_pa >= 0.0 && e_tan_pa < e_pa) {
        return Err(NonlinearError::InvalidParam(format!(
            "e_tan_pa = {e_tan_pa} must satisfy 0 <= e_tan_pa < e_pa = {e_pa}"
        )));
    }
    let s_trial = e_pa * strain;
    if s_trial.abs() <= sigma_y_pa {
        return Ok((s_trial, 0.0, e_pa));
    }
    let sign = s_trial.signum();
    let eps_y = sigma_y_pa / e_pa;
    let d_eps = strain.abs() - eps_y;
    let stress = sign * (sigma_y_pa + e_tan_pa * d_eps);
    let eps_p = sign * (strain.abs() - stress.abs() / e_pa);
    Ok((stress, eps_p, e_tan_pa))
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Mattiasson load case: `P L^2 / (E I) = 4` gives `|v|/L = 0.66996`.
    fn mattiasson(n_el: usize) -> LargeDeflectionCantileverResult {
        let l = 1.0_f64;
        let e_pa = 200.0e9;
        let sec = BeamSection::rectangular(0.02, 0.02);
        let p_tip = 4.0 * e_pa * sec.iz_m4 / (l * l);
        solve_large_deflection_cantilever(l, e_pa, 0.3, sec, -p_tip, n_el, 10).unwrap()
    }

    #[test]
    fn penalty_contact_open_stick_and_slip() {
        let open = evaluate_penalty_contact(1e-3, 0.0, 1e8, 1e7, 0.3).unwrap();
        assert_eq!(open.state, ContactState::Open);
        assert_eq!(open.normal_force_n, 0.0);
        assert_eq!(open.penetration_m, 0.0);

        // fn = 1e8 * 1e-4 = 1e4 N, trial tangential = 1e7 * 1e-6 = 10 N, limit = 3000 N.
        let stick = evaluate_penalty_contact(-1e-4, 1e-6, 1e8, 1e7, 0.3).unwrap();
        assert_eq!(stick.state, ContactState::Stick);
        assert!((stick.normal_force_n - 1e4).abs() < 1e-9);
        assert!((stick.tangential_force_n - 10.0).abs() < 1e-9);

        let slip = evaluate_penalty_contact(-1e-4, 1e-3, 1e8, 1e7, 0.3).unwrap();
        assert_eq!(slip.state, ContactState::Slip);
        assert!((slip.tangential_force_n - 3000.0).abs() < 1e-9);
        // Opposite slip direction gives the opposite friction force.
        let slip_neg = evaluate_penalty_contact(-1e-4, -1e-3, 1e8, 1e7, 0.3).unwrap();
        assert!((slip_neg.tangential_force_n + 3000.0).abs() < 1e-9);

        let frictionless = evaluate_penalty_contact(-1e-4, 1e-3, 1e8, 1e7, 0.0).unwrap();
        assert_eq!(frictionless.state, ContactState::Slip);
        assert_eq!(frictionless.tangential_force_n, 0.0);
    }

    #[test]
    fn penalty_contact_rejects_bad_inputs() {
        assert!(evaluate_penalty_contact(-1e-4, 0.0, 0.0, 1e7, 0.3).is_err());
        assert!(evaluate_penalty_contact(-1e-4, 0.0, -1e8, 1e7, 0.3).is_err());
        assert!(evaluate_penalty_contact(-1e-4, 0.0, 1e8, -1e7, 0.3).is_err());
        assert!(evaluate_penalty_contact(-1e-4, 0.0, 1e8, 1e7, -0.3).is_err());
        assert!(evaluate_penalty_contact(f64::NAN, 0.0, 1e8, 1e7, 0.3).is_err());
    }

    /// Bilinear hardening has slope `E` up to `eps_y`, then `E_t`, and the
    /// plastic strain is `eps - sigma/E` in the plastic range.
    #[test]
    fn bilinear_plastic_follows_the_two_slopes() {
        let (e, sy, et) = (200.0e9, 400.0e6, 20.0e9);
        let eps_y = sy / e;
        let (s_el, ep_el, tan_el) = bilinear_plastic_1d(0.5 * eps_y, e, sy, et).unwrap();
        assert!((s_el - 0.5 * sy).abs() < 1e-6);
        assert_eq!(ep_el, 0.0);
        assert_eq!(tan_el, e);

        let eps = 1.5 * eps_y;
        let (s, ep, tan) = bilinear_plastic_1d(eps, e, sy, et).unwrap();
        let expected = sy + et * 0.5 * eps_y;
        assert!((s - expected).abs() / expected < 1e-12);
        assert!((ep - (eps - s / e)).abs() < 1e-15);
        assert!((tan - et).abs() < 1e-9);

        // Compression is the mirror image.
        let (s_c, ep_c, _) = bilinear_plastic_1d(-eps, e, sy, et).unwrap();
        assert!((s_c + s).abs() < 1e-6);
        assert!((ep_c + ep).abs() < 1e-15);
    }

    #[test]
    fn bilinear_plastic_rejects_bad_modulus() {
        assert!(bilinear_plastic_1d(0.01, 0.0, 400e6, 0.0).is_err());
        assert!(bilinear_plastic_1d(0.01, 200e9, 0.0, 0.0).is_err());
        // Hardening slope above the elastic modulus is not physical.
        assert!(bilinear_plastic_1d(0.01, 200e9, 400e6, 300e9).is_err());
        assert!(bilinear_plastic_1d(0.01, 200e9, 400e6, -1e9).is_err());
        assert!(bilinear_plastic_1d(f64::INFINITY, 200e9, 400e6, 0.0).is_err());
    }

    /// Neo-Hookean uniaxial stress reduces to `3 mu epsilon` at small strain.
    #[test]
    fn neo_hookean_reduces_to_three_mu_at_small_strain() {
        let mu = 1.5e6_f64;
        let eps = 1e-4_f64;
        let (sigma, _) = neo_hookean_uniaxial_stress(1.0 + eps, mu).unwrap();
        let rel = sigma / (3.0 * mu * eps);
        assert!((rel - 1.0).abs() < 2e-4, "sigma/(3 mu eps) = {rel}");
        // Nominal stress is the Cauchy stress divided by the stretch.
        let (_, p_nom) = neo_hookean_uniaxial_stress(1.0 + eps, mu).unwrap();
        assert!((p_nom - sigma / (1.0 + eps)).abs() < 1e-12 * sigma.abs());
        assert!(neo_hookean_uniaxial_stress(0.0, mu).is_err());
        assert!(neo_hookean_uniaxial_stress(1.0, 0.0).is_err());
    }

    #[test]
    fn large_deflection_zero_load_keeps_the_beam_straight() {
        let sec = BeamSection::rectangular(0.02, 0.02);
        let res = solve_large_deflection_cantilever(1.0, 200e9, 0.3, sec, 0.0, 10, 5).unwrap();
        assert!((res.tip_x_m - 1.0).abs() < 1e-15);
        assert!(res.tip_y_m.abs() < 1e-15);
    }

    /// The tip deflection must be mesh-independent once converged, and match
    /// the Mattiasson reference within 3%.
    #[test]
    fn large_deflection_is_mesh_independent_and_matches_mattiasson() {
        let coarse = mattiasson(10);
        let fine = mattiasson(40);
        let v_coarse = coarse.tip_y_m.abs();
        let v_fine = fine.tip_y_m.abs();
        let spread = (v_coarse - v_fine).abs() / v_fine;
        assert!(spread < 0.02, "coarse/fine tip spread {spread}");
        assert!((v_fine - 0.66996).abs() / 0.66996 < 0.03, "v_fine/L = {v_fine}");
        // Large deflection shortens the horizontal projection.
        assert!(fine.tip_x_m < 1.0 - 0.1, "tip_x = {}", fine.tip_x_m);
    }

    #[test]
    fn large_deflection_rejects_bad_inputs() {
        let sec = BeamSection::rectangular(0.02, 0.02);
        assert!(solve_large_deflection_cantilever(0.0, 200e9, 0.3, sec, -1.0, 10, 5).is_err());
        assert!(solve_large_deflection_cantilever(1.0, 0.0, 0.3, sec, -1.0, 10, 5).is_err());
        assert!(solve_large_deflection_cantilever(1.0, 200e9, 0.6, sec, -1.0, 10, 5).is_err());
        assert!(solve_large_deflection_cantilever(1.0, 200e9, 0.3, sec, f64::NAN, 10, 5).is_err());
        assert!(solve_large_deflection_cantilever(1.0, 200e9, 0.3, sec, -1.0, 0, 5).is_err());
    }
}
