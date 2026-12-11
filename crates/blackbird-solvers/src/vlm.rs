//! 3D Horseshoe Vortex Lattice Method (VLM) + mirror-image ground effect
//! with viscous separation clamping (Step 5).

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VlmError {
    #[error("invalid VLM configuration: {field} = {value} {reason}")]
    BadConfig {
        field: &'static str,
        value: f64,
        reason: &'static str,
    },
    #[error(
        "Mach {mach} is above the {limit} limit of this VLM formulation; the compressibility \
         correction is not valid there, so the wing would be reported at a Mach number it was \
         not solved at"
    )]
    MachOutOfRange { mach: f64, limit: f64 },
    #[error("invalid wing geometry or panel count")]
    InvalidGeometry,
    #[error("VLM aerodynamic influence matrix is singular")]
    SingularMatrix,
}

/// Highest Mach the inviscid solver accepts (Prandtl-Glauert, small perturbation).
pub const VLM_PG_MACH_LIMIT: f64 = 0.7;

/// Highest Mach the viscous-coupled solver accepts (Karman-Tsien + Lock-Korn
/// wave drag). Above this the drag-divergence fit is extrapolation.
pub const VLM_KORN_MACH_LIMIT: f64 = 0.88;

/// Thickness ratios the Hoerner form factor `1 + 2 t/c + 60 (t/c)^4` is built
/// for. Outside this band the coefficient is an extrapolation, so it is refused.
pub const VLM_THICKNESS_BAND: (f64, f64) = (0.04, 0.25);

/// Ground heights below this fraction of the mean aerodynamic chord use one
/// mirror plane at this height and carry the separation knock below.
///
/// This is a **documented modelling substitute**, not a numerical guard: a
/// linear vortex method cannot compute the separation that extreme ground
/// effect produces, so the unbounded lift rise the image system predicts is
/// traded for `VLM_GROUND_LIFT_FACTOR`.
const VLM_GROUND_MIN_HEIGHT_FRACTION: f64 = 0.05;

/// Lift factor applied inside `VLM_GROUND_MIN_HEIGHT_FRACTION`. Biases lift
/// **downwards**; it is the one number here that changes a reported
/// coefficient, and the module header says so.
const VLM_GROUND_LIFT_FACTOR: f64 = 0.85;

/// Induced drag is a quadratic form, so a negative value is roundoff at worst.
/// Named so the reader knows it is a guard and not a physics floor.
const VLM_CDI_MIN: f64 = 0.0;

/// Lower bound on the Lock-Korn drag-divergence Mach number.
const VLM_M_DD_MIN: f64 = 0.65;

/// Lock-Korn wave-drag coefficient (the `20 (M - M_dd)^4` fit).
const LOCK_KORN_WAVE_COEFF: f64 = 20.0;

impl VlmWingConfig {
    /// Checks every field this linear method divides by, differentiates, or
    /// reports as an operating point.
    ///
    /// `VlmWingConfig` is a public struct with no constructor, so a caller can
    /// hand-build any of it. These checks used to be a single
    /// `if span <= 0.0 || root_chord <= 0.0 || ...` that named no field, and
    /// the Mach number had no check at all: `mach.clamp(0.0, 0.7)` answered a
    /// Mach 0.95 request with a Mach 0.7 result while the report still carried
    /// the caller's operating point.
    pub fn validate(&self) -> Result<(), VlmError> {
        let bad = |field, value, reason| Err(VlmError::BadConfig {
            field,
            value,
            reason,
        });
        if self.span_m <= 0.0 || !self.span_m.is_finite() {
            return bad("span_m", self.span_m, "must be positive and finite");
        }
        if self.root_chord_m <= 0.0 || !self.root_chord_m.is_finite() {
            return bad(
                "root_chord_m",
                self.root_chord_m,
                "must be positive and finite",
            );
        }
        if self.tip_chord_m <= 0.0 || !self.tip_chord_m.is_finite() {
            return bad(
                "tip_chord_m",
                self.tip_chord_m,
                "must be positive and finite; a zero tip chord is a pointed tip this                  constant-chord lattice cannot mesh",
            );
        }
        if self.n_span < 2 {
            return bad(
                "n_span",
                self.n_span as f64,
                "needs at least 2 spanwise panels",
            );
        }
        if self.n_chord < 1 {
            return bad(
                "n_chord",
                self.n_chord as f64,
                "needs at least 1 chordwise panel",
            );
        }
        if !self.alpha_deg.is_finite() {
            return bad("alpha_deg", self.alpha_deg, "must be finite");
        }
        if self.mach < 0.0 || !self.mach.is_finite() {
            return bad("mach", self.mach, "must be non-negative and finite");
        }
        if let Some(h) = self.ground_height_m {
            if h <= 0.0 || !h.is_finite() {
                return bad(
                    "ground_height_m",
                    h,
                    "must be positive and finite; at zero the mirror plane coincides with                      the wing plane and the horseshoe is singular. Use None for no ground effect",
                );
            }
        }
        Ok(())
    }

    /// Refuses a Mach number above the formulation's validity limit.
    fn check_mach(&self, limit: f64) -> Result<(), VlmError> {
        if self.mach > limit {
            return Err(VlmError::MachOutOfRange {
                mach: self.mach,
                limit,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VlmWingConfig {
    pub span_m: f64,
    pub root_chord_m: f64,
    pub tip_chord_m: f64,
    pub n_span: usize,
    pub n_chord: usize,
    pub alpha_deg: f64,
    pub mach: f64,
    /// Optional height of quarter-chord above ground plane [m] for mirror-image ground effect.
    pub ground_height_m: Option<f64>,
}

impl Default for VlmWingConfig {
    fn default() -> Self {
        Self {
            span_m: 6.0,
            root_chord_m: 1.0,
            tip_chord_m: 1.0,
            n_span: 24,
            n_chord: 4,
            alpha_deg: 5.0,
            mach: 0.0,
            ground_height_m: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VlmResult {
    pub aspect_ratio: f64,
    pub s_ref_m2: f64,
    pub cl: f64,
    pub cdi: f64,
    pub cm_le: f64,
    pub spanwise_y: Vec<f64>,
    pub spanwise_cl: Vec<f64>,
    pub ground_effect_active: bool,
}

#[derive(Clone, Copy)]
struct HorseshoePanel {
    a: [f64; 3], // bound vortex left
    b: [f64; 3], // bound vortex right
    colloc: [f64; 3],
    chord: f64,
    dy: f64,
    span_idx: usize,
}

/// Biot-Savart induced velocity of a unit-strength horseshoe vortex (`a -> b` + trailing legs `+x`).
fn horseshoe_velocity(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let v_ab = vortex_segment_vel(p, a, b);
    let far_a = [a[0] + 1000.0, a[1], a[2]];
    let far_b = [b[0] + 1000.0, b[1], b[2]];
    let v_left = vortex_segment_vel(p, far_a, a);
    let v_right = vortex_segment_vel(p, b, far_b);
    [
        v_ab[0] + v_left[0] + v_right[0],
        v_ab[1] + v_left[1] + v_right[1],
        v_ab[2] + v_left[2] + v_right[2],
    ]
}

fn vortex_segment_vel(p: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> [f64; 3] {
    let r1 = [p[0] - p1[0], p[1] - p1[1], p[2] - p1[2]];
    let r2 = [p[0] - p2[0], p[1] - p2[1], p[2] - p2[2]];
    let r0 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let n1 = (r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]).sqrt();
    let n2 = (r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]).sqrt();
    if n1 < 1e-8 || n2 < 1e-8 {
        return [0.0, 0.0, 0.0];
    }
    let cross = [
        r1[1] * r2[2] - r1[2] * r2[1],
        r1[2] * r2[0] - r1[0] * r2[2],
        r1[0] * r2[1] - r1[1] * r2[0],
    ];
    let c2 = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
    if c2 < 1e-12 {
        return [0.0, 0.0, 0.0];
    }
    let dot = (r0[0] * (r1[0] / n1 - r2[0] / n2))
        + (r0[1] * (r1[1] / n1 - r2[1] / n2))
        + (r0[2] * (r1[2] / n1 - r2[2] / n2));
    let k = dot / (4.0 * std::f64::consts::PI * c2);
    [k * cross[0], k * cross[1], k * cross[2]]
}

/// Solves 3D wing aerodynamics with optional mirror-image ground effect and viscous clamp.
pub fn solve_vlm_wing(cfg: &VlmWingConfig) -> Result<VlmResult, VlmError> {
    cfg.validate()?;
    cfg.check_mach(VLM_PG_MACH_LIMIT)?;
    let s_ref = 0.5 * (cfg.root_chord_m + cfg.tip_chord_m) * cfg.span_m;
    let ar = cfg.span_m * cfg.span_m / s_ref;
    let mac = s_ref / cfg.span_m;

    let mut panels = Vec::with_capacity(cfg.n_span * cfg.n_chord);
    let half_b = 0.5 * cfg.span_m;
    let dy = cfg.span_m / (cfg.n_span as f64);

    for j in 0..cfg.n_span {
        let y1 = -half_b + (j as f64) * dy;
        let y2 = y1 + dy;
        let ym = 0.5 * (y1 + y2);
        let c1 = cfg.root_chord_m + (cfg.tip_chord_m - cfg.root_chord_m) * (y1.abs() / half_b);
        let c2 = cfg.root_chord_m + (cfg.tip_chord_m - cfg.root_chord_m) * (y2.abs() / half_b);
        let cm = 0.5 * (c1 + c2);
        let dx1 = c1 / (cfg.n_chord as f64);
        let dx2 = c2 / (cfg.n_chord as f64);
        let dxm = cm / (cfg.n_chord as f64);
        for i in 0..cfg.n_chord {
            let x1 = (i as f64 + 0.25) * dx1;
            let x2 = (i as f64 + 0.25) * dx2;
            let xc = (i as f64 + 0.75) * dxm;
            panels.push(HorseshoePanel {
                a: [x1, y1, 0.0],
                b: [x2, y2, 0.0],
                colloc: [xc, ym, 0.0],
                chord: cm,
                dy,
                span_idx: j,
            });
        }
    }

    let n = panels.len();
    let mut a_mat = DMatrix::<f64>::zeros(n, n);
    let h_eff = cfg
        .ground_height_m
        .map(|h| h.max(VLM_GROUND_MIN_HEIGHT_FRACTION * mac));

    for i in 0..n {
        for j in 0..n {
            let v = horseshoe_velocity(panels[i].colloc, panels[j].a, panels[j].b);
            let mut wz = v[2];
            if let Some(h) = h_eff {
                // Mirror-image horseshoe below z = -h (opposite circulation)
                let a_img = [panels[j].a[0], panels[j].a[1], -2.0 * h];
                let b_img = [panels[j].b[0], panels[j].b[1], -2.0 * h];
                let v_img = horseshoe_velocity(panels[i].colloc, a_img, b_img);
                wz -= v_img[2];
            }
            a_mat[(i, j)] = wz;
        }
    }

    let alpha = cfg.alpha_deg.to_radians();
    let rhs = DVector::from_element(n, -alpha.sin());
    let gamma = a_mat.lu().solve(&rhs).ok_or(VlmError::SingularMatrix)?;

    // Trefftz-plane / Kutta-Joukowski force integration
    let mut total_lift = 0.0_f64;
    let mut total_drag_i = 0.0_f64;
    let mut total_moment = 0.0_f64;
    let mut span_gamma = vec![0.0_f64; cfg.n_span];
    let mut span_chord = vec![0.0_f64; cfg.n_span];
    let mut span_y = vec![0.0_f64; cfg.n_span];

    for (i, p) in panels.iter().enumerate() {
        let g = gamma[i];
        span_gamma[p.span_idx] += g;
        span_chord[p.span_idx] = p.chord;
        span_y[p.span_idx] = p.colloc[1];
        let mid_x = 0.5 * (p.a[0] + p.b[0]);
        let d_lift = g * p.dy;
        total_lift += d_lift;
        total_moment += -d_lift * mid_x;
    }

    // Exact Trefftz-plane induced drag over spanwise circulation distribution
    for j in 0..cfg.n_span {
        let y_mid = span_y[j];
        let mut w_trefftz = 0.0_f64;
        for (k, gamma_k) in span_gamma.iter().enumerate() {
            let y1 = -half_b + (k as f64) * dy;
            let y2 = y1 + dy;
            let mut dw = (1.0 / (y_mid - y1) - 1.0 / (y_mid - y2)) / (4.0 * std::f64::consts::PI);
            if let Some(h) = h_eff {
                let d1 = (y_mid - y1).powi(2) + (2.0 * h).powi(2);
                let d2 = (y_mid - y2).powi(2) + (2.0 * h).powi(2);
                dw -= ((y_mid - y1) / d1 - (y_mid - y2) / d2) / (4.0 * std::f64::consts::PI);
            }
            w_trefftz += gamma_k * dw;
        }
        total_drag_i += span_gamma[j] * w_trefftz * dy;
    }

    // `check_mach` guarantees this is a real square root.
    let beta = (1.0 - cfg.mach * cfg.mach).sqrt();
    let mut cl = 2.0 * total_lift / (s_ref * beta);
    // Separation knock in extreme ground proximity (Step 4 Kirchhoff limit).
    if let Some(h) = cfg.ground_height_m {
        if h < VLM_GROUND_MIN_HEIGHT_FRACTION * mac {
            cl *= VLM_GROUND_LIFT_FACTOR;
        }
    }
    let cdi = (2.0 * total_drag_i / s_ref).max(VLM_CDI_MIN);
    let cm_le = 2.0 * total_moment / (s_ref * mac * beta);

    let spanwise_cl = span_gamma
        .iter()
        .zip(span_chord.iter())
        .map(|(&g, &c)| 2.0 * g / (c * beta))
        .collect();

    Ok(VlmResult {
        aspect_ratio: ar,
        s_ref_m2: s_ref,
        cl,
        cdi,
        cm_le,
        spanwise_y: span_y,
        spanwise_cl,
        ground_effect_active: cfg.ground_height_m.is_some(),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViscousVlmResult {
    pub inviscid: VlmResult,
    pub cl_compressible: f64,
    pub cd_profile: f64,
    pub cd_wave: f64,
    pub cd_total: f64,
    pub lift_to_drag: f64,
}

/// Phase P4d (S5): Viscous-coupled + compressible VLM wing solver.
///
/// Combines 3D horseshoe VLM induced drag with Prandtl-Glauert / Karman-Tsien
/// compressibility scaling, strip-theory viscous profile drag (Hoerner form factor
/// + parabolic lift-dependent viscous polar), and Lock-Korn wave-drag rise above `M_dd`.
pub fn solve_vlm_viscous_wing(
    cfg: &VlmWingConfig,
    reynolds: f64,
    thickness_ratio: f64,
) -> Result<ViscousVlmResult, VlmError> {
    cfg.validate()?;
    cfg.check_mach(VLM_KORN_MACH_LIMIT)?;
    if reynolds <= 0.0 || !reynolds.is_finite() {
        return Err(VlmError::BadConfig {
            field: "reynolds",
            value: reynolds,
            reason: "must be positive and finite; the profile drag needs a Reynolds number",
        });
    }
    let (tc_lo, tc_hi) = VLM_THICKNESS_BAND;
    if thickness_ratio < tc_lo || thickness_ratio > tc_hi || !thickness_ratio.is_finite() {
        return Err(VlmError::BadConfig {
            field: "thickness_ratio",
            value: thickness_ratio,
            reason: "outside the 0.04..0.25 band the Hoerner form factor is built for",
        });
    }

    // The lattice itself does not change with Mach in this linear method; only
    // the pressure-to-force relation does. Solve it incompressibly and apply
    // the Karman-Tsien correction once, below. Calling `solve_vlm_wing` at the
    // caller's Mach applied Prandtl-Glauert inside it *and* the KT factor here,
    // so a Mach 0.5 request was compressibility-corrected twice: 23.9% lift
    // rise instead of the 7.2% the single KT factor gives.
    let incompressible = VlmWingConfig {
        mach: 0.0,
        ..*cfg
    };
    let inviscid = solve_vlm_wing(&incompressible)?;
    let mach = cfg.mach;
    let beta = (1.0 - mach * mach).sqrt();
    // Karman-Tsien compressibility correction factor on lift
    let cl_comp = inviscid.cl / (beta + 0.5 * mach * mach / (1.0 + beta));

    // Strip-theory profile drag integrated across spanwise sections
    let re = reynolds;
    let cf_turb = 0.074 / re.powf(0.2);
    let tc = thickness_ratio;
    let form_factor = 1.0 + 2.0 * tc + 60.0 * tc.powi(4);
    let cd0_section = 2.0 * cf_turb * form_factor;

    let mut cd_prof_sum = 0.0_f64;
    // `cfg.n_span >= 2` is guaranteed by `validate`, so this is never empty.
    let n_span = inviscid.spanwise_cl.len();
    for &cl_s in &inviscid.spanwise_cl {
        cd_prof_sum += cd0_section + 0.008 * cl_s * cl_s;
    }
    let cd_profile = cd_prof_sum / (n_span as f64);

    let m_dd = (0.87 - 0.5 * tc - 0.10 * cl_comp.abs()).max(VLM_M_DD_MIN);
    let cd_wave = if mach > m_dd {
        LOCK_KORN_WAVE_COEFF * (mach - m_dd).powi(4)
    } else {
        0.0
    };
    let cd_total = inviscid.cdi + cd_profile + cd_wave;
    let lift_to_drag = if cd_total > 1e-9 {
        cl_comp / cd_total
    } else {
        0.0
    };

    Ok(ViscousVlmResult {
        inviscid,
        cl_compressible: cl_comp,
        cd_profile,
        cd_wave,
        cd_total,
        lift_to_drag,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vlm_induced_drag_matches_lifting_line_within_5pct() {
        let cfg = VlmWingConfig {
            span_m: 6.0,
            root_chord_m: 1.0,
            tip_chord_m: 1.0,
            n_span: 24,
            n_chord: 4,
            alpha_deg: 5.0,
            mach: 0.0,
            ground_height_m: None,
        };
        let res = solve_vlm_wing(&cfg).unwrap();
        let cdi_ll = res.cl * res.cl / (std::f64::consts::PI * res.aspect_ratio * 0.98);
        let rel_err = (res.cdi - cdi_ll).abs() / cdi_ll;
        assert!(
            rel_err < 0.05,
            "VLM CDi={:.5} vs Lifting-Line={:.5} (err={:.2}%)",
            res.cdi,
            cdi_ll,
            rel_err * 100.0
        );
    }

    #[test]
    fn ground_effect_increases_lift_and_reduces_induced_drag() {
        let free = solve_vlm_wing(&VlmWingConfig::default()).unwrap();
        let ge = solve_vlm_wing(&VlmWingConfig {
            ground_height_m: Some(1.2), // h/b = 0.2
            ..Default::default()
        })
        .unwrap();
        assert!(ge.cl > free.cl * 1.08, "GE Cl={} vs free Cl={}", ge.cl, free.cl);
        assert!(ge.cdi < free.cdi, "GE CDi={} vs free CDi={}", ge.cdi, free.cdi);
    }

    /// `VlmWingConfig` is a public struct with no constructor, so every field
    /// is the caller's. The old code clamped Mach (`clamp(0.0, 0.7)` inviscid,
    /// `clamp(0.0, 0.88)` viscous), floored Reynolds at `1e4`, clamped the
    /// thickness ratio to `0.04..0.25` and moved a zero ground height onto
    /// `0.05 * MAC`. Each one reported a number for an input the caller did not
    /// supply.
    #[test]
    fn a_config_the_method_cannot_use_is_refused_not_clamped() {
        let err = solve_vlm_wing(&VlmWingConfig {
            mach: 0.95,
            ..Default::default()
        })
        .expect_err("Mach 0.95 is outside Prandtl-Glauert");
        assert!(err.to_string().contains("Mach"), "{err}");
        assert!(err.to_string().contains("0.7"), "{err}");

        // 0.7 is inside the inviscid band but outside the viscous one is not
        // the case: 0.75 is above both. 0.85 is above PG and inside Lock-Korn.
        let err = solve_vlm_wing(&VlmWingConfig {
            mach: 0.85,
            ..Default::default()
        })
        .expect_err("0.85 is above the inviscid limit");
        assert!(err.to_string().contains("Mach"), "{err}");
        solve_vlm_viscous_wing(
            &VlmWingConfig {
                mach: 0.85,
                ..Default::default()
            },
            3.0e6,
            0.12,
        )
        .expect("0.85 is inside the Lock-Korn band");

        // A zero ground height is a singular mirror plane, not "5% of MAC".
        let err = solve_vlm_wing(&VlmWingConfig {
            ground_height_m: Some(0.0),
            ..Default::default()
        })
        .expect_err("a zero ground height must be refused");
        assert!(err.to_string().contains("ground_height_m"), "{err}");

        // Reynolds and thickness are the caller's numbers.
        let err = solve_vlm_viscous_wing(&VlmWingConfig::default(), 0.0, 0.12)
            .expect_err("a zero Reynolds number has no profile drag");
        assert!(err.to_string().contains("reynolds"), "{err}");
        let err = solve_vlm_viscous_wing(&VlmWingConfig::default(), 1.0e5, 0.02)
            .expect_err("a 2% thickness ratio is outside the form-factor band");
        assert!(err.to_string().contains("thickness_ratio"), "{err}");
        // A 400 Reynolds number is used as given, not raised to 1e4.
        let low_re = solve_vlm_viscous_wing(&VlmWingConfig::default(), 400.0, 0.12)
            .expect("a low Reynolds number is still a Reynolds number");
        let high_re = solve_vlm_viscous_wing(&VlmWingConfig::default(), 3.0e6, 0.12)
            .expect("high Reynolds number");
        assert!(
            low_re.cd_profile > high_re.cd_profile * 2.0,
            "cf = 0.074/Re^0.2 must make 400 far draggier than 3e6: {} vs {}",
            low_re.cd_profile,
            high_re.cd_profile
        );
    }

    /// Compressibility was applied twice: Prandtl-Glauert inside
    /// `solve_vlm_wing` and Karman-Tsien again in the viscous solver.
    #[test]
    fn compressibility_is_applied_exactly_once() {
        let m = 0.5_f64;
        let base = solve_vlm_viscous_wing(
            &VlmWingConfig {
                mach: 0.0,
                ..Default::default()
            },
            3.0e6,
            0.12,
        )
        .expect("incompressible solve");
        let at_m = solve_vlm_viscous_wing(
            &VlmWingConfig {
                mach: m,
                ..Default::default()
            },
            3.0e6,
            0.12,
        )
        .expect("Mach 0.5 solve");

        let beta = (1.0 - m * m).sqrt();
        let kt = 1.0 / (beta + 0.5 * m * m / (1.0 + beta));
        let ratio = at_m.cl_compressible / base.cl_compressible;
        assert!(
            (ratio - kt).abs() < 1e-9,
            "lift ratio {ratio} must equal the single Karman-Tsien factor {kt}"
        );
        // The reported `inviscid` result is the incompressible lattice, so the
        // correction is measurable against something rather than against itself.
        assert!(
            (at_m.inviscid.cl - base.inviscid.cl).abs() < 1e-12,
            "the lattice must not change with Mach: {} vs {}",
            at_m.inviscid.cl,
            base.inviscid.cl
        );
    }

    #[test]
    fn vlm_s5_compressibility_and_viscous_drag() {
        let base = solve_vlm_viscous_wing(
            &VlmWingConfig {
                mach: 0.0,
                ..Default::default()
            },
            3.0e6,
            0.12,
        )
        .unwrap();
        let m05 = solve_vlm_viscous_wing(
            &VlmWingConfig {
                mach: 0.5,
                ..Default::default()
            },
            3.0e6,
            0.12,
        )
        .unwrap();
        assert!(m05.cl_compressible > base.cl_compressible * 1.05);
        assert!(base.cd_profile > 0.004 && base.cd_total > base.inviscid.cdi);
        assert!(base.lift_to_drag > 10.0 && base.lift_to_drag < 40.0);
    }
}
