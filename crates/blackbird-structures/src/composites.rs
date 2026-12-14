//! Phase 4: Composite laminates — Classical Laminate Theory (CLT), ABD matrices,
//! ply stresses, and *in-plane* failure criteria (Max Stress, Max Strain,
//! Tsai-Wu, Hashin 2D).
//!
//! What is not modelled is reported, never implied. There is no interlaminar
//! (delamination) analysis and no Puck inter-fibre criterion:
//!
//! - Delamination is an interlaminar event. It needs the transverse shear and
//!   peel stresses through the thickness (`Qx`, `Qz`, and a free-edge model),
//!   and CLT does not produce them — the signature takes only the in-plane
//!   stress resultants `N` and the bending moments `M`. The result therefore
//!   emits **no** delamination verdict at all; an earlier `delamination_risk`
//!   boolean was the matrix-mode Hashin index wearing a delamination name, and
//!   `hashin_matrix_fi` already reports that number.
//! - Puck IFF is not implemented. Its plane-stress Mode B/C split needs
//!   inclination parameters (`p_perp_parallel_pos/neg`, `p_perp_perp`) that the
//!   material file does not carry, and the published recommended set does not
//!   produce a Mode B surface that meets the Mode C surface for this material
//!   (`2*p_perp_parallel_neg*Yc/S12 = 2.37 > 1`, so the two never intersect).
//!   Shipping a guess would move the first-ply load factor silently.
//!
//! `LaminateResult::assumptions` carries those statements on the wire, and
//! `implemented_criteria` names only criteria that have a matching per-ply
//! field (gate `reported_criteria_have_a_field_and_no_verdict_is_faked`).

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
#[serde(deny_unknown_fields)]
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
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LaminateResult {
    pub case_name: String,
    pub midplane_strain: [f64; 3],
    pub curvature: [f64; 3],
    pub plies: Vec<PlyResult>,
    pub first_ply_failure_load_factor: f64,
    /// Criteria that actually produced a per-ply index in this result.
    pub implemented_criteria: Vec<String>,
    /// What this analysis does **not** model, and what it would need. Stated on
    /// the wire so a consumer cannot read a number as a verdict it is not.
    pub assumptions: Vec<String>,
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

    // 2. Max Strain. The limit depends on the sign of the strain: a ply in
    // compression must be judged against `xc` (or `yc`), not `xt`. Using the
    // tensile limits for both signs scored a compressive ply against a strength
    // it does not have -- for CFRP `xt = 2.28 GPa` but `xc = 1.44 GPa`, and
    // `yc = 0.228 GPa` against `yt = 0.057 GPa`, so a transverse compression
    // was *under*-predicted by 4x.
    let nu21 = el.nu12 * (el.e2_pa / el.e1_pa);
    let e1 = s1 / el.e1_pa - nu21 * s2 / el.e2_pa;
    let e2 = s2 / el.e2_pa - el.nu12 * s1 / el.e1_pa;
    let g12 = t12 / el.g12_pa;
    let fi_e1 = if e1 >= 0.0 {
        e1 / (st.xt_pa / el.e1_pa)
    } else {
        -e1 / (st.xc_pa / el.e1_pa)
    };
    let fi_e2 = if e2 >= 0.0 {
        e2 / (st.yt_pa / el.e2_pa)
    } else {
        -e2 / (st.yc_pa / el.e2_pa)
    };
    let max_strain_fi = fi_e1.max(fi_e2).max(g12.abs() / (st.s12_pa / el.g12_pa));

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
    // The compressive matrix branch is a function of the transverse *shear*
    // strength `S23`, not of `S12`. The material file carries no `S23`, so
    // `S12` stands in for it — a modelling assumption that moves this index and
    // is therefore named here and reported in `LaminateResult::assumptions`,
    // rather than hidden inside the arithmetic.
    let s23 = st.s12_pa;
    let hashin_matrix = if s2 >= 0.0 {
        (s2 / st.yt_pa).powi(2) + (t12 / st.s12_pa).powi(2)
    } else {
        (s2 / (2.0 * s23)).powi(2)
            + ((st.yc_pa / (2.0 * s23)).powi(2) - 1.0) * (s2 / st.yc_pa)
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
    for (i, p) in plies.iter().enumerate() {
        if !p.thickness_m.is_finite() || p.thickness_m <= 0.0 {
            return Err(CompositeError::InvalidLaminate(format!(
                "ply {i} thickness must be positive and finite, got {}",
                p.thickness_m
            )));
        }
        if !p.angle_deg.is_finite() {
            return Err(CompositeError::InvalidLaminate(format!(
                "ply {i} angle must be finite, got {}",
                p.angle_deg
            )));
        }
    }
    for v in n_resultant.iter().chain(m_resultant.iter()) {
        if !v.is_finite() {
            return Err(CompositeError::InvalidLaminate(format!(
                "resultants must be finite, got {v}"
            )));
        }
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
    // A singular ABD matrix would come back as `nan` midplane strains and be
    // printed as a result. Refuse it instead.
    if eps0.iter().chain(kappa.iter()).any(|v| !v.is_finite()) {
        return Err(CompositeError::InvalidLaminate(
            "the 6x6 ABD matrix is singular: no finite strain solution exists for these resultants"
                .into(),
        ));
    }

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
        // First-ply failure load factor must consider every implemented
        // criterion, not a subset. Missing max-strain or Tsai-Wu here would
        // over-predict the failure load.
        let dominant = ms.max(me).max(tw).max(hf).max(hm);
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
        assumptions: vec![
            "hashin_matrix_compression: S23 is not in the material file, so S12 is \
used ('S23 = S12') and this moves the compressive matrix index"
                .into(),
            "interlaminar_delamination: not modelled - CLT yields no transverse \
shear (Qx, Qz) or peel stress through the thickness, so no delamination \
verdict is reported"
                .into(),
            "puck_iff: not modelled - the plane-stress Mode B/C inclination \
parameters are not in the material file"
                .into(),
        ],
        results_hash,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn materials_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("materials")
    }

    fn properties() -> (OrthotropicElastic, OrthotropicStrength) {
        let mat = load_material("CFRP Unidirectional", Some(&materials_dir())).unwrap();
        (
            mat.require_orthotropic_elastic().unwrap(),
            mat.require_orthotropic_strength().unwrap(),
        )
    }

    #[test]
    fn transformed_reduced_stiffness_matches_closed_form() {
        // Qbar_11 = Q11 c^4 + 2 (Q12 + 2 Q66) s^2 c^2 + Q22 s^4
        // Qbar_66 = (Q11 + Q22 - 2 Q12 - 2 Q66) s^2 c^2 + Q66 (c^4 + s^4)
        // Qbar_16 = (Q11 - Q12 - 2 Q66) c^3 s - (Q22 - Q12 - 2 Q66) c s^3
        let (el, _st) = properties();
        let q = reduced_q(el);
        for angle in [0.0_f64, 30.0, 45.0, 60.0, 90.0, -45.0] {
            let qb = transform_q_bar(q, angle);
            let th = angle.to_radians();
            let (c, s) = (th.cos(), th.sin());
            let (c2, s2) = (c * c, s * s);
            let expect_11 = q[0][0] * c2 * c2
                + 2.0 * (q[0][1] + 2.0 * q[2][2]) * s2 * c2
                + q[1][1] * s2 * s2;
            let expect_22 = q[0][0] * s2 * s2
                + 2.0 * (q[0][1] + 2.0 * q[2][2]) * s2 * c2
                + q[1][1] * c2 * c2;
            let expect_66 = (q[0][0] + q[1][1] - 2.0 * q[0][1] - 2.0 * q[2][2]) * s2 * c2
                + q[2][2] * (c2 * c2 + s2 * s2);
            let expect_16 = (q[0][0] - q[0][1] - 2.0 * q[2][2]) * c2 * c * s
                - (q[1][1] - q[0][1] - 2.0 * q[2][2]) * c * s2 * s;
            let expect_12 = (q[0][0] + q[1][1] - 4.0 * q[2][2]) * s2 * c2 + q[0][1] * (c2 * c2 + s2 * s2);
            for (got, want, name) in [
                (qb[0][0], expect_11, "Qbar_11"),
                (qb[1][1], expect_22, "Qbar_22"),
                (qb[2][2], expect_66, "Qbar_66"),
                (qb[0][2], expect_16, "Qbar_16"),
                (qb[0][1], expect_12, "Qbar_12"),
            ] {
                let rel = (got - want).abs() / want.abs().max(1.0);
                assert!(
                    rel < 1e-12,
                    "{name} at {angle} deg: got {got:.6e}, closed form {want:.6e}"
                );
            }
            // A rotated ply must stay a valid symmetric stiffness.
            let tol = 1e-10 * qb[0][0];
            assert!((qb[1][0] - qb[0][1]).abs() < tol, "Qbar not symmetric at {angle} deg");
            assert!((qb[2][0] - qb[0][2]).abs() < tol, "Qbar not symmetric at {angle} deg");
            assert!(qb[0][0] > 0.0 && qb[1][1] > 0.0 && qb[2][2] > 0.0);
        }
    }

    #[test]
    fn angle_ply_rotated_by_90_swaps_the_axes() {
        let (el, _st) = properties();
        let q = reduced_q(el);
        let q90 = transform_q_bar(q, 90.0);
        assert!((q90[0][0] - q[1][1]).abs() / q[1][1] < 1e-12);
        assert!((q90[1][1] - q[0][0]).abs() / q[0][0] < 1e-12);
        assert!(q90[0][2].abs() < 1e-6, "a 90 deg ply has no shear coupling");
    }

    #[test]
    fn quasisotropic_laminate_is_isotropic_in_plane() {
        // [0/45/-45/90]s. The in-plane compliance must be isotropic:
        // S11 = S22, and S66 = 2 (S11 - S12). A shear resultant must produce
        // pure shear strain (A16 = A26 = 0).
        let t = 1.25e-4;
        let plies: Vec<PlySpec> = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]
            .iter()
            .map(|&angle_deg| PlySpec {
                angle_deg,
                thickness_m: t,
            })
            .collect();
        let solve = |n: [f64; 3]| {
            analyze_clt_laminate(
                "quasisotropic",
                "CFRP Unidirectional",
                &plies,
                n,
                [0.0; 3],
                Some(&materials_dir()),
            )
            .unwrap()
        };
        let axial = solve([1.0e5, 0.0, 0.0]);
        let transverse = solve([0.0, 1.0e5, 0.0]);
        let shear = solve([0.0, 0.0, 1.0e5]);

        let s11 = axial.midplane_strain[0] / 1.0e5;
        let s12 = axial.midplane_strain[1] / 1.0e5;
        let s22 = transverse.midplane_strain[1] / 1.0e5;
        let s66 = shear.midplane_strain[2] / 1.0e5;

        let rel = (s11 - s22).abs() / s11;
        assert!(rel < 1e-9, "S11 {s11:.6e} vs S22 {s22:.6e} ({rel:.2e} relative)");
        let rel66 = (s66 - 2.0 * (s11 - s12)).abs() / s66;
        assert!(
            rel66 < 1e-9,
            "S66 {s66:.6e} vs 2(S11-S12) {:.6e} ({rel66:.2e} relative)",
            2.0 * (s11 - s12)
        );
        // Poisson coupling must be the same for both load directions.
        let nu_a = -axial.midplane_strain[1] / axial.midplane_strain[0];
        let nu_t = -transverse.midplane_strain[0] / transverse.midplane_strain[1];
        assert!((nu_a - nu_t).abs() < 1e-9, "nu {nu_a:.6} vs {nu_t:.6}");
        // Isotropy also means no extension-shear coupling.
        assert!(
            shear.midplane_strain[0].abs() < 1e-14 && shear.midplane_strain[1].abs() < 1e-14,
            "shear load produced normal strains {:?}",
            &shear.midplane_strain[..2]
        );
        // Symmetric stacking: zero bending-extension coupling, so a pure
        // in-plane load leaves the laminate flat.
        assert!(axial.curvature.iter().all(|k| k.abs() < 1e-12));
    }

    #[test]
    fn the_max_strain_criterion_uses_the_compressive_limits() {
        // A unidirectional CFRP ply loaded in transverse compression must be
        // judged against `yc = 0.228 GPa`, not `yt = 0.057 GPa`. The old
        // `e2.abs() / (yt / E2)` scored it 4x too low, so a laminate that had
        // already failed read as comfortable.
        let el = OrthotropicElastic {
            e1_pa: 142.0e9,
            e2_pa: 10.3e9,
            g12_pa: 7.2e9,
            nu12: 0.27,
        };
        let st = OrthotropicStrength {
            xt_pa: 2.28e9,
            xc_pa: 1.44e9,
            yt_pa: 0.057e9,
            yc_pa: 0.228e9,
            s12_pa: 0.071e9,
        };
        // Exactly at the transverse compressive strength: FI = 1.
        let at_yc = ply_failure_indices([0.0, -st.yc_pa, 0.0], el, st);
        assert!(
            (at_yc.1 - 1.0).abs() < 1e-12,
            "max-strain FI at -yc must be 1.0, got {}",
            at_yc.1
        );
        // Half the compressive strength: FI = 0.5 (a tensile limit would say 2.0).
        let half = ply_failure_indices([0.0, -0.5 * st.yc_pa, 0.0], el, st);
        assert!((half.1 - 0.5).abs() < 1e-12, "FI at -yc/2 = {}", half.1);
        // At the tensile limit it is still 1.0, and above it > 1.
        let at_yt = ply_failure_indices([0.0, st.yt_pa, 0.0], el, st);
        assert!((at_yt.1 - 1.0).abs() < 1e-12, "FI at +yt = {}", at_yt.1);
        // Fibre compression likewise uses `xc`.
        let fibre_c = ply_failure_indices([-st.xc_pa, 0.0, 0.0], el, st);
        assert!(
            (fibre_c.1 - 1.0).abs() < 1e-12,
            "max-strain FI at -xc must be 1.0, got {}",
            fibre_c.1
        );
        // The max-stress criterion already switched on sign; check it agrees so
        // the two criteria are not 4x apart on a compressive transverse load.
        assert!((at_yc.0 - 1.0).abs() < 1e-12, "max-stress FI at -yc = {}", at_yc.0);
        assert!((fibre_c.0 - 1.0).abs() < 1e-12, "max-stress FI at -xc = {}", fibre_c.0);
    }

    #[test]
    fn laminate_rejects_non_physical_inputs() {
        let t = 1.25e-4;
        let good = [PlySpec { angle_deg: 0.0, thickness_m: t }];
        let err = analyze_clt_laminate(
            "bad",
            "CFRP Unidirectional",
            &[PlySpec { angle_deg: 0.0, thickness_m: 0.0 }],
            [1.0, 0.0, 0.0],
            [0.0; 3],
            Some(&materials_dir()),
        )
        .expect_err("a zero-thickness ply must be refused");
        assert!(err.to_string().contains("thickness"), "unexpected: {err}");

        let err = analyze_clt_laminate(
            "bad",
            "CFRP Unidirectional",
            &good,
            [f64::NAN, 0.0, 0.0],
            [0.0; 3],
            Some(&materials_dir()),
        )
        .expect_err("a non-finite resultant must be refused");
        assert!(err.to_string().contains("finite"), "unexpected: {err}");
    }

    /// A reported criterion must have a field, and a criterion that was not run
    /// must not be reported as a verdict.
    ///
    /// The old result carried `delamination_risk: bool`, computed from the
    /// matrix-mode Hashin index. Nothing in CLT computes an interlaminar stress,
    /// so that boolean was a delamination verdict the solver never reached - a
    /// consumer reading `delamination_risk: true` was told a delamination
    /// analysis had run and failed. It is gone; `hashin_matrix_fi` already
    /// reports the number, and the missing criterion is named in `assumptions`.
    #[test]
    fn reported_criteria_have_a_field_and_no_verdict_is_faked() {
        let t = 1.25e-4;
        let plies = [
            PlySpec { angle_deg: 0.0, thickness_m: t },
            PlySpec { angle_deg: 45.0, thickness_m: t },
        ];
        // A shear-heavy resultant so every criterion is exercised, not just the
        // transverse-tension one.
        let res = analyze_clt_laminate(
            "criteria_gate",
            "CFRP Unidirectional",
            &plies,
            [2.0e5, 1.0e5, 1.5e5],
            [0.0; 3],
            Some(&materials_dir()),
        )
        .expect("a valid laminate solves");

        for criterion in &res.implemented_criteria {
            let has_field = match criterion.as_str() {
                "max_stress" => res.plies.iter().all(|p| p.max_stress_fi.is_finite()),
                "max_strain" => res.plies.iter().all(|p| p.max_strain_fi.is_finite()),
                "tsai_wu" => res.plies.iter().all(|p| p.tsai_wu_fi.is_finite()),
                "hashin_2d" => res
                    .plies
                    .iter()
                    .all(|p| p.hashin_fiber_fi.is_finite() && p.hashin_matrix_fi.is_finite()),
                other => panic!("`{other}` is reported as implemented but has no field"),
            };
            assert!(has_field, "`{criterion}` is reported but carries no number");
        }

        // Nothing in the wire format may claim a criterion that was not run.
        let wire = serde_json::to_string(&res).expect("result serialises");
        for absent in ["delamination_risk", "puck_iff_fi"] {
            assert!(
                !wire.contains(absent),
                "the result still carries `{absent}`, which nothing computes"
            );
        }
        // ...and the gaps are stated, machine-readably, rather than implied.
        for needed in ["delamination", "puck_iff", "S23"] {
            assert!(
                res.assumptions.iter().any(|a| a.contains(needed)),
                "`{needed}` is not reported in assumptions: {:?}",
                res.assumptions
            );
        }
    }
}
