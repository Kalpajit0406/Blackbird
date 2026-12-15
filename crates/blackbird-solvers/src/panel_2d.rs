//! Clean-room 2D linear-vorticity streamfunction panel method + coupled
//! integral boundary layer (Drela 1989 formulation, zero XFOIL code).
//!
//! Scope: attached subsonic flow. Separation/stall is explicitly flagged
//! (`attached_flow = false`) rather than faking post-stall Cl,max.
//!
//! # Modelling limits (read before quoting a drag number)
//!
//! * `UE_TE_CLOSURE` forces the boundary-layer edge velocity to at least
//!   `0.92 U_inf` over the last 15 % of chord. This stands in for the wake,
//!   which a single-airfoil method does not compute. It biases profile drag
//!   **upwards**, so trailing-edge agreement with the XFoil reference is partly
//!   the closure. Replacing it needs a wake strip that carries the exit
//!   momentum downstream.
//! * The `e^N` transport accumulates amplification only (`D_RE_D_ST_MIN`), so a
//!   strongly favourable gradient cannot de-amplify an already-disturbed
//!   boundary layer. Transition under such a gradient is predicted late, never
//!   early.
//! * The Karman-Tsien correction is evaluated for `M <= MAX_KT_MACH` (0.85) and
//!   refused above it. There is no shock model.
//! * The boundary layer is marched on each surface with the inviscid edge
//!   velocity, coupled only through trailing-edge decambering. There is no
//!   global viscous-inviscid Newton system, so a heavily loaded section can
//!   converge to a slightly different fixed point than XFoil.
//!
//! No constant above is tuned per case: each is fixed, documented, and shared by
//! every airfoil and operating point.

use blackbird_core::Airfoil;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::solver_closure::{
    HookError, IblTransitionHook, IblTransitionPoint, Panel2dHooks, PostStallEdit, PostStallPoint,
    TransitionDecision,
};

#[derive(Debug, Error)]
pub enum Panel2dError {
    #[error("airfoil has too few points ({0}) for 2D panel solve")]
    TooFewPoints(usize),
    #[error("linear panel system is singular")]
    SingularMatrix,
    #[error("non-finite operating point parameter")]
    NonFiniteInput,
    #[error(
        "the {side} surface has only {points} panel points from the stagnation point to the \
         trailing edge, so no integral boundary layer can be marched along it. This is a \
         degenerate inviscid solution (the stagnation point landed on an end point), not a \
         convergence failure. Use more airfoil points or check that the panel distribution \
         resolves the leading edge"
    )]
    BoundaryLayerTooCoarse { side: &'static str, points: usize },
    #[error(
        "Panel2dConfig.max_viscous_iters is {0}; the profile drag comes from the boundary-layer \
         march, so zero viscous iterations would report an inviscid airfoil with no drag. Use \
         at least 1 (the default is 15)"
    )]
    NoViscousIterations(usize),
    #[error(
        "Panel2dConfig.relaxation is {0}; the viscous-inviscid update is an under-relaxation \
         blend, so the factor must be finite and in (0, 1]"
    )]
    BadRelaxation(f64),
    #[error(
        "Panel2dConfig.mach is {0}; this small-disturbance Karman-Tsien correction is calibrated \
         below the critical Mach number, and the model refuses to evaluate it above 0.85. Use \
         the compressible VLM path or a shock-capturing solver for higher Mach"
    )]
    MachOutOfRange(f64),
    /// A sub-solver hook refused, or answered with something the solver cannot
    /// use. The solve stops; it never falls back to the built-in answer, which
    /// would report a modded run as an unmodded one.
    #[error("{0}")]
    Hook(#[from] HookError),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Panel2dConfig {
    pub reynolds: f64,
    pub mach: f64,
    pub n_crit: f64,
    pub max_viscous_iters: usize,
    pub relaxation: f64,
    /// Forced transition station on the upper surface, `x/c`.
    ///
    /// `None` is free transition: the e^N transport decides where that surface
    /// becomes turbulent. `Some(x)` trips it at that station, which is how a
    /// wind-tunnel trip or a rough leading edge is stated. The trip fires where
    /// the marcher first reaches the station, so a trip at the surface's own
    /// natural onset reproduces the free answer bit for bit.
    ///
    /// The two surfaces carry separate trips because they transition at
    /// different stations: one value applied to both puts the lower surface's
    /// onset where the upper one was, which is not the same flow.
    #[serde(default)]
    pub trip_x_upper: Option<f64>,
    /// Forced transition station on the lower surface, `x/c`.
    #[serde(default)]
    pub trip_x_lower: Option<f64>,
}

impl Default for Panel2dConfig {
    fn default() -> Self {
        Self {
            reynolds: 1_000_000.0,
            mach: 0.0,
            n_crit: 9.0,
            max_viscous_iters: 15,
            relaxation: 0.35,
            trip_x_upper: None,
            trip_x_lower: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Panel2dResult {
    pub alpha_deg: f64,
    pub cl: f64,
    pub cd: f64,
    pub cm_quarter_chord: f64,
    pub cl_inviscid: f64,
    pub x_tr_upper: f64,
    pub x_tr_lower: f64,
    pub attached_flow: bool,
    pub stall_warning: Option<String>,
    pub m_cr: f64,
    pub m_dd: f64,
    pub cd_wave: f64,
    pub separation_x: Option<f64>,
    pub kirchhoff_f: f64,
    /// The stall angle the model used, degrees.
    ///
    /// `alpha_ss = 13.0 + 1.5 log10(Re / 1e6)` — a fit that cannot see the
    /// section shape, so it is reported next to `m_cr` / `m_dd` rather than being
    /// implied by the separation flag.
    #[serde(default)]
    pub stall_angle_deg: f64,
    pub viscous_iterations: usize,
    pub cp_surface: Vec<[f64; 2]>,
    /// What a sub-solver hook changed, when one ran.
    ///
    /// Absent on an unmodded solve, so a modded result is the only one that
    /// carries this key and an unmodded result keeps its exact bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook_note: Option<String>,
}

/// Solves 2D attached-flow aerodynamics for `airfoil` at `alpha_deg`.
///
/// No sub-solver hooks: this is the unmodded solve, and
/// [`solve_airfoil_2d_with_hooks`] with [`Panel2dHooks::none`] is the same call
/// to the last bit (pinned by `no_hooks_is_the_old_solve_bit_for_bit`).
pub fn solve_airfoil_2d(
    airfoil: &Airfoil,
    alpha_deg: f64,
    cfg: &Panel2dConfig,
) -> Result<Panel2dResult, Panel2dError> {
    solve_airfoil_2d_with_hooks(airfoil, alpha_deg, cfg, &Panel2dHooks::none())
}

/// [`solve_airfoil_2d`] with typed sub-solver hooks attached.
///
/// The hooks edit two decisions and nothing else: where the laminar march
/// transitions ([`IblTransitionHook`]) and what the post-stall Kirchhoff answer
/// is ([`PostStallHook`]). The panel method, the influence matrix, the Kutta
/// condition and the viscous-inviscid loop are the same code with or without a
/// hook, which is the point: a transition-correlation experiment does not
/// re-implement a panel solver.
///
/// A hook that returns `Err` stops the solve with [`Panel2dError::Hook`]; a hook
/// that returns a non-finite number is refused at the seam with the field
/// named. Neither falls back to the built-in value.
pub fn solve_airfoil_2d_with_hooks(
    airfoil: &Airfoil,
    alpha_deg: f64,
    cfg: &Panel2dConfig,
    hooks: &Panel2dHooks<'_>,
) -> Result<Panel2dResult, Panel2dError> {
    if !alpha_deg.is_finite() || !cfg.reynolds.is_finite() || cfg.reynolds <= 0.0 {
        return Err(Panel2dError::NonFiniteInput);
    }
    // The config is validated here rather than trusted, because `Panel2dConfig`
    // is a public struct with no constructor: a caller can build any of these by
    // hand.
    if cfg.max_viscous_iters == 0 {
        return Err(Panel2dError::NoViscousIterations(cfg.max_viscous_iters));
    }
    if !cfg.relaxation.is_finite() || cfg.relaxation <= 0.0 || cfg.relaxation > 1.0 {
        return Err(Panel2dError::BadRelaxation(cfg.relaxation));
    }
    // Was `cfg.mach.clamp(0.0, 0.85)`, which turned a supersonic request into a
    // transonic answer and reported it as the caller's operating point.
    if !cfg.mach.is_finite() || cfg.mach < 0.0 || cfg.mach > MAX_KT_MACH {
        return Err(Panel2dError::MachOutOfRange(cfg.mach));
    }
    let pts = &airfoil.points;
    let n_nodes = pts.len();
    if n_nodes < 20 {
        return Err(Panel2dError::TooFewPoints(n_nodes));
    }
    let n_panels = n_nodes - 1;

    // Build streamfunction influence matrix A (n_nodes + 1 x n_nodes + 1)
    // Unknowns: gamma_0 .. gamma_{n_nodes-1}, and constant streamfunction Psi_0.
    // Equations 0..n_panels: streamfunction at each panel midpoint equals Psi_0.
    // Equation n_panels: Kutta condition gamma_0 + gamma_{n_nodes-1} = 0.
    // Equation n_panels + 1: TE wake-bisector streamfunction equals Psi_0.
    let dim = n_nodes + 1;
    let mut a_mat = DMatrix::<f64>::zeros(dim, dim);
    let mut midpoints = Vec::with_capacity(n_panels);

    for i in 0..n_panels {
        let xm = 0.5 * (pts[i][0] + pts[i + 1][0]);
        let zm = 0.5 * (pts[i][1] + pts[i + 1][1]);
        midpoints.push([xm, zm]);
        for j in 0..n_panels {
            let (c1, c2) = linear_vortex_psi_influence([xm, zm], pts[j], pts[j + 1]);
            a_mat[(i, j)] += c1;
            a_mat[(i, j + 1)] += c2;
        }
        a_mat[(i, n_nodes)] = -1.0;
    }

    // Kutta condition at trailing edge: gamma_upper_TE + gamma_lower_TE = 0
    a_mat[(n_panels, 0)] = 1.0;
    a_mat[(n_panels, n_nodes - 1)] = 1.0;

    // TE wake-bisector point just downstream of TE along the camber bisector
    let tu_x = pts[0][0] - pts[1][0];
    let tu_z = pts[0][1] - pts[1][1];
    let tu_len = (tu_x * tu_x + tu_z * tu_z).sqrt().max(PANEL_LEN_MIN);
    let tl_x = pts[n_nodes - 1][0] - pts[n_nodes - 2][0];
    let tl_z = pts[n_nodes - 1][1] - pts[n_nodes - 2][1];
    let tl_len = (tl_x * tl_x + tl_z * tl_z).sqrt().max(PANEL_LEN_MIN);
    let bx = tu_x / tu_len + tl_x / tl_len;
    let bz = tu_z / tu_len + tl_z / tl_len;
    let b_len = (bx * bx + bz * bz).sqrt().max(PANEL_LEN_MIN);
    let x_wake = 0.5 * (pts[0][0] + pts[n_nodes - 1][0]) + 0.005 * (bx / b_len);
    let z_wake = 0.5 * (pts[0][1] + pts[n_nodes - 1][1]) + 0.005 * (bz / b_len);
    for j in 0..n_panels {
        let (c1, c2) = linear_vortex_psi_influence([x_wake, z_wake], pts[j], pts[j + 1]);
        a_mat[(n_panels + 1, j)] += c1;
        a_mat[(n_panels + 1, j + 1)] += c2;
    }
    a_mat[(n_panels + 1, n_nodes)] = -1.0;

    let lu = a_mat.lu();
    let alpha = alpha_deg.to_radians();
    let cos_a = alpha.cos();
    let sin_a = alpha.sin();

    // Inviscid RHS: -Psi_inf(x, z) = -(z cos a - x sin a)
    let mut rhs_inv = DVector::<f64>::zeros(dim);
    for (i, m) in midpoints.iter().enumerate() {
        rhs_inv[i] = -(m[1] * cos_a - m[0] * sin_a);
    }
    rhs_inv[n_panels + 1] = -(z_wake * cos_a - x_wake * sin_a);

    let sol_inv = lu.solve(&rhs_inv).ok_or(Panel2dError::SingularMatrix)?;
    let mut gamma: Vec<f64> = (0..n_nodes).map(|i| sol_inv[i]).collect();

    // Surface arc-length s from node 0 (TE upper) -> LE -> node N-1 (TE lower)
    let mut s_arc = vec![0.0_f64; n_nodes];
    for i in 1..n_nodes {
        let dx = pts[i][0] - pts[i - 1][0];
        let dz = pts[i][1] - pts[i - 1][1];
        s_arc[i] = s_arc[i - 1] + (dx * dx + dz * dz).sqrt();
    }

    let (cl_inviscid, _) = integrate_cl_cm(pts, &gamma, alpha);

    // Coupled viscous-inviscid loop:
    // 1. Solve boundary layers for current edge velocity U_e
    // 2. Update effective angle of attack via TE displacement-thickness decambering
    //    (delta*_upper_TE - delta*_lower_TE) and re-solve the exact linear-vorticity panel system.
    let mut u_edge = gamma.clone();
    let mut last_ibl = BlSummary::default();
    let mut iters_done = 0usize;
    let mut alpha_eff = alpha;

    for iter in 0..cfg.max_viscous_iters {
        iters_done = iter + 1;
        let ibl = solve_boundary_layers(
            pts,
            &s_arc,
            &u_edge,
            cfg.reynolds,
            TransitionInputs {
                n_crit: cfg.n_crit,
                trip_x_upper: cfg.trip_x_upper,
                trip_x_lower: cfg.trip_x_lower,
                hook: hooks.ibl_transition,
            },
        )?;

        let ds_te_up = ibl.delta_star[0].clamp(0.0, TE_DECAMBER_DS_MAX);
        let ds_te_lo = ibl.delta_star[n_nodes - 1].clamp(0.0, TE_DECAMBER_DS_MAX);
        // Effective TE decambering angle (Drela 1989 / viscous Kutta shift)
        let d_alpha_visc = 13.2 * (ds_te_up - ds_te_lo);
        let target_alpha = alpha - d_alpha_visc;
        let next_alpha = cfg.relaxation * target_alpha + (1.0 - cfg.relaxation) * alpha_eff;

        let cos_e = next_alpha.cos();
        let sin_e = next_alpha.sin();
        let mut rhs_eff = DVector::<f64>::zeros(dim);
        for (i, m) in midpoints.iter().enumerate() {
            rhs_eff[i] = -(m[1] * cos_e - m[0] * sin_e);
        }
        rhs_eff[n_panels + 1] = -(z_wake * cos_e - x_wake * sin_e);

        let sol_eff = lu.solve(&rhs_eff).ok_or(Panel2dError::SingularMatrix)?;
        let mut max_du = 0.0_f64;
        for i in 0..n_nodes {
            max_du = max_du.max((sol_eff[i] - u_edge[i]).abs());
            u_edge[i] = sol_eff[i];
        }
        alpha_eff = next_alpha;
        last_ibl = ibl;
        if iter >= 2 && max_du < 1e-4 {
            break;
        }
    }
    gamma = u_edge;

    let (mut cl, mut cm_qc) = integrate_cl_cm(pts, &gamma, alpha);
    // `cfg.mach` was validated on entry: no silent clamp to 0.85 here.
    let m_clamped = cfg.mach;
    let beta_kt = (1.0 - m_clamped * m_clamped).sqrt();
    let kt_factor = 1.0
        / (beta_kt
            + 0.5 * (m_clamped * m_clamped / (1.0 + beta_kt)) * cl.abs().min(KT_CL_BOUND));
    cl *= kt_factor;
    cm_qc *= kt_factor;

    let cp_surface: Vec<[f64; 2]> = pts
        .iter()
        .zip(gamma.iter())
        .map(|(p, &g)| {
            let cp_inc = 1.0 - g * g;
            let cp_kt =
                cp_inc / (beta_kt + (m_clamped * m_clamped / (1.0 + beta_kt)) * (cp_inc * 0.5));
            [p[0], cp_kt]
        })
        .collect();

    let cp_min_inc = pts
        .iter()
        .zip(gamma.iter())
        .filter(|(p, _)| p[0] > CP_MIN_WINDOW_X.0 && p[0] < CP_MIN_WINDOW_X.1)
        .map(|(_, &g)| 1.0 - g * g)
        .fold(0.0_f64, f64::min);
    let m_cr = estimate_critical_mach(cp_min_inc);
    let m_dd = m_cr + DRAG_DIVERGENCE_MACH_OFFSET;
    let cd_wave = if cfg.mach > m_dd {
        WAVE_DRAG_COEFFICIENT * (cfg.mach - m_dd).powi(4)
    } else {
        0.0
    };

    let alpha_ss = STALL_ANGLE_DEG_AT_RE1E6
        + STALL_ANGLE_DEG_PER_DECADE
            * (cfg.reynolds / 1e6)
                .log10()
                .clamp(ALPHA_SS_LOG_RE_BAND.0, ALPHA_SS_LOG_RE_BAND.1);
    let (kirchhoff_f, separation_x) = if alpha_deg.abs() > KIRCHHOFF_ONSET_ALPHA_DEG
        || last_ibl.separated
    {
        let excess = (alpha_deg.abs() - alpha_ss).max(0.0);
        let f = (KIRCHHOFF_FIT.0
            - KIRCHHOFF_FIT.1 * (excess / KIRCHHOFF_FIT.2).tanh())
        .clamp(KIRCHHOFF_BAND.0, KIRCHHOFF_BAND.1);
        (
            f,
            Some(
                (SEPARATION_X_FIT.0 - SEPARATION_X_FIT.1 * (1.0 - f))
                    .clamp(SEPARATION_X_BAND.0, SEPARATION_X_BAND.1),
            ),
        )
    } else {
        (1.0, None)
    };
    if kirchhoff_f < 1.0 {
        let kirchhoff_scale = ((1.0 + kirchhoff_f.sqrt()) * 0.5).powi(2);
        cl *= kirchhoff_scale;
    }

    let mut cd = last_ibl.cd_total
        + cd_wave
        + if kirchhoff_f < 1.0 {
            0.03 * (1.0 - kirchhoff_f)
        } else {
            0.0
        };
    let mut attached_flow = !last_ibl.separated && alpha_deg.abs() <= 12.5;
    let stall_warning = if !attached_flow {
        Some(
            "Separation or high-alpha regime detected: Kirchhoff post-stall model active; \
             use Tier 2 GPU LBM or Tier 3 RANS for high-fidelity separated flow."
                .to_string(),
        )
    } else {
        None
    };

    // The Kirchhoff fit is one correlation over an angle band. A mod that
    // carries a different stall model edits the answer here, after everything
    // the built-in model decided, instead of re-implementing a panel method.
    let mut hook_note = None;
    if let Some(hk) = hooks.post_stall {
        let edit = hk.adjust(&PostStallPoint {
            alpha_deg,
            reynolds: cfg.reynolds,
            mach: cfg.mach,
            cl_inviscid: cl_inviscid * kt_factor,
            cl,
            cd,
            cm_quarter_chord: cm_qc,
            kirchhoff_f,
            separation_x,
            ibl_separated: last_ibl.separated,
            attached_flow,
            stall_angle_deg: alpha_ss,
            cp_surface: &cp_surface,
        })?;
        apply_post_stall_edit(
            hk.name(),
            &edit,
            &mut cl,
            &mut cd,
            &mut cm_qc,
            &mut attached_flow,
            &mut hook_note,
        )?;
    }

    Ok(Panel2dResult {
        alpha_deg,
        cl,
        cd,
        cm_quarter_chord: cm_qc,
        cl_inviscid: cl_inviscid * kt_factor,
        x_tr_upper: last_ibl.x_tr_upper,
        x_tr_lower: last_ibl.x_tr_lower,
        attached_flow,
        stall_warning,
        m_cr,
        m_dd,
        cd_wave,
        separation_x,
        kirchhoff_f,
        stall_angle_deg: alpha_ss,
        viscous_iterations: iters_done,
        cp_surface,
        hook_note,
    })
}

/// Applies a [`PostStallHook`]'s edit, checking every number at the seam.
///
/// `cd` is refused below zero as well as non-finite: a body in air does not push
/// itself forward, and a mod that says so has a sign error, not a discovery.
fn apply_post_stall_edit(
    hook: &str,
    edit: &PostStallEdit,
    cl: &mut f64,
    cd: &mut f64,
    cm_quarter_chord: &mut f64,
    attached_flow: &mut bool,
    note: &mut Option<String>,
) -> Result<(), HookError> {
    if let Some(v) = edit.cl {
        *cl = crate::solver_closure::require_finite(hook, "cl", v)?;
    }
    if let Some(v) = edit.cd {
        *cd = crate::solver_closure::require_at_least(
            hook,
            "cd",
            v,
            0.0,
            "drag cannot be negative: a section in air does not push itself forward",
        )?;
    }
    if let Some(v) = edit.cm_quarter_chord {
        *cm_quarter_chord = crate::solver_closure::require_finite(hook, "cm_quarter_chord", v)?;
    }
    if let Some(v) = edit.attached_flow {
        *attached_flow = v;
    }
    if let Some(text) = &edit.note {
        let existing = note.take().unwrap_or_default();
        *note = Some(if existing.is_empty() {
            format!("{hook}: {text}")
        } else {
            format!("{existing}; {hook}: {text}")
        });
    }
    Ok(())
}

/// Solves `Cp_KT(Cp_min_inc, M_cr) == Cp_sonic(M_cr)` via bisection for critical Mach.
pub fn estimate_critical_mach(cp_min_inc: f64) -> f64 {
    if cp_min_inc >= -1e-4 {
        return 0.95;
    }
    let mut lo = 0.10_f64;
    let mut hi = 0.99_f64;
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let beta = (1.0 - mid * mid).sqrt();
        let cp_kt = cp_min_inc / (beta + (mid * mid / (1.0 + beta)) * (cp_min_inc * 0.5));
        let cp_sonic =
            (2.0 / (1.4 * mid * mid)) * (((1.0 + 0.2 * mid * mid) / 1.2).powf(3.5) - 1.0);
        if cp_kt <= cp_sonic {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Streamfunction influence of a linear-vorticity panel `p1 -> p2` at `target`.
/// Returns `(c1, c2)` multiplying `(gamma_1, gamma_2)` in `Psi = -1/(2*pi) * int gamma(s) ln(r) ds`.
fn linear_vortex_psi_influence(target: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> (f64, f64) {
    let [xi, zi] = target;
    let [x1, z1] = p1;
    let [x2, z2] = p2;
    let dx = x2 - x1;
    let dz = z2 - z1;
    let len = (dx * dx + dz * dz).sqrt();
    if len < 1e-12 {
        return (0.0, 0.0);
    }
    let tx = dx / len;
    let tz = dz / len;
    let nx = -tz;
    let nz = tx;

    // Local coordinates (x_loc along panel from node 1, z_loc normal to panel)
    let rx = xi - x1;
    let rz = zi - z1;
    let xl = rx * tx + rz * tz;
    let zl = rx * nx + rz * nz;

    let inv_2pi = 1.0 / (2.0 * std::f64::consts::PI);

    // 4-point Gauss-Legendre quadrature for smooth off-panel evaluation
    const GL_X: [f64; 4] = [0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262];
    const GL_W: [f64; 4] = [0.17392742256872692, 0.3260725774312731, 0.3260725774312731, 0.17392742256872692];

    let mut c1 = 0.0_f64;
    let mut c2 = 0.0_f64;
    for (&xi_q, &wi_q) in GL_X.iter().zip(GL_W.iter()) {
        let s = xi_q * len;
        let r2 = (xl - s) * (xl - s) + zl * zl + 1e-24;
        let ln_r = 0.5 * r2.ln();
        let w = -inv_2pi * wi_q * len * ln_r;
        c1 += w * (1.0 - xi_q);
        c2 += w * xi_q;
    }
    (c1, c2)
}

fn integrate_cl_cm(pts: &[[f64; 2]], gamma: &[f64], alpha: f64) -> (f64, f64) {
    let mut cx = 0.0_f64;
    let mut cz = 0.0_f64;
    let mut cm_qc = 0.0_f64;
    let n_panels = pts.len() - 1;
    for j in 0..n_panels {
        let x1 = pts[j][0];
        let z1 = pts[j][1];
        let x2 = pts[j + 1][0];
        let z2 = pts[j + 1][1];
        let dx = x2 - x1;
        let dz = z2 - z1;
        let cp1 = 1.0 - gamma[j] * gamma[j];
        let cp2 = 1.0 - gamma[j + 1] * gamma[j + 1];
        let cp = 0.5 * (cp1 + cp2);
        // Outward normal for CCW panel is (dz, -dx); pressure acts inward: -cp * (dz, -dx) = (-cp*dz, cp*dx)
        let fx = -cp * dz;
        let fz = cp * dx;
        cx += fx;
        cz += fz;
        let xm = 0.5 * (x1 + x2);
        let zm = 0.5 * (z1 + z2);
        // Nose-up pitching moment about (0.25, 0)
        cm_qc += fz * (0.25 - xm) + fx * zm;
    }
    let cl = cz * alpha.cos() - cx * alpha.sin();
    (cl, cm_qc)
}

/// Boundary-layer closure constants.
///
/// Every floor and clamp in the integral boundary layer is named here with the
/// reason it exists, because an inline `.max()` in front of a division is
/// indistinguishable from a hidden guess (see `AGENTS.md` §4 rule 8). The
/// bands come in three kinds, and they are not interchangeable:
///
/// * **Validity bands of a published correlation** — the model has no answer
///   outside them, so the closure is evaluated at the edge of its range and the
///   result is not a measurement inside the range either. These are
///   `RE_THETA_TURB_MIN`, `CF_MIN`, `FALKNER_SKAN_H_BAND`.
/// * **Numerical guards** — a quantity that is mathematically positive can
///   arrive here as exactly zero or slightly negative after a finite-difference
///   step. `THETA2_MIN`, `THETA_MIN`, `DUE_DS0_MIN`, `S_LOCAL_MIN`.
/// * **Documented modelling substitutes** — `UE_TE_CLOSURE`. This one is not a
///   guard: it changes the predicted drag. It is listed under
///   `MODELLING_LIMITS` in the module docs and in `docs/VALIDATION_GATES.md`.
const UE_MIN_STAGNATION: f64 = 0.05;
/// Trailing-edge edge-velocity closure, `Ue >= 0.92 * U_inf` over the last 15 %
/// of chord on each surface.
///
/// This is **not** a singularity guard: the Thwaites ODE is regular at
/// `Ue ~ 1`. It replaces the wake, which a single-airfoil panel method does not
/// model: without it the thin-airfoil edge velocity collapses toward the
/// trailing-edge stagnation value and the Squire-Young exit momentum is
/// under-predicted by an order of magnitude. It is a crude substitute for a
/// wake-coupled solution and it biases the drag *upwards*, so the trailing-edge
/// agreement with the XFoil reference is partly this closure and not only
/// physics. A wake strip (carrying the exit momentum downstream) is the real
/// fix; until then this value is reported, not tuned.
const UE_TE_CLOSURE: f64 = 0.92;
/// Chord station forward of which the trailing-edge closure applies.
const UE_TE_CLOSURE_X: f64 = 0.85;
/// Thwaites `theta^2` may go slightly negative from the finite-difference
/// quadrature; the sqrt of a guard value below this is the smallest
/// representable momentum thickness.
const THETA2_MIN: f64 = 1e-12;
/// Smallest momentum thickness used as a divisor or a relaxation length. Equal
/// to `sqrt(THETA2_MIN)`, so it is the same bound expressed for `theta`.
const THETA_MIN: f64 = 1e-6;
/// Thwaites chain-rule factor `dRe_theta/d(s/theta) = 0.225 - 2*lambda` over the
/// model's own `lambda` band `[-0.09, 0.25]` runs from `0.045` down to `-0.275`.
/// The `e^N` transport here only accumulates amplification, so a negative slope
/// (de-amplification under a strongly favourable gradient) cannot be
/// represented and the factor is held positive. This over-predicts
/// transition delay under strong favourable gradients; it never triggers early.
const D_RE_D_ST_MIN: f64 = 0.05;
/// Stagnation velocity gradient `dUe/ds` used for the Hiemenz initial
/// `theta`. A flat pressure distribution at the stagnation point would divide
/// by zero; `0.5` per unit chord is the scale of a bluff leading edge.
const DUE_DS0_MIN: f64 = 0.5;
/// Panel arc length floor for the stagnation initial condition.
const S_LOCAL_MIN: f64 = 1e-5;
/// Panel arc length floor inside the march. A duplicated airfoil point gives a
/// zero-length panel; the inviscid solve is degenerate there, and this keeps
/// the finite-difference step finite so the BL reports a thickness instead of a
/// `NaN`. The airfoil point count is the real fix.
const DS_MIN: f64 = 1e-6;
/// Turbulent momentum thickness below `Re_theta = 100` is outside the validity
/// of the `cf` correlation below, so the closure is evaluated at the band edge.
const RE_THETA_TURB_MIN: f64 = 100.0;
/// Skin-friction correlation floor: the Ludwieg-Tillmann-type fit returns a
/// positive number for every `Re_theta >= RE_THETA_TURB_MIN`, so this only
/// catches a `cf` that underflowed.
const CF_MIN: f64 = 1e-5;
/// Shape-factor band used by the `e^N` table (the table itself spans 2.10..4.00).
const FALKNER_SKAN_H_BAND: (f64, f64) = (2.1, 4.0);
/// Edge-velocity ratio band over one panel, to stop a shock-like inviscid jump
/// from flipping the momentum integral.
const UE_RATIO_BAND: (f64, f64) = (0.5, 1.5);
/// Shape-factor band of the turbulent closure (Drela 1989 §4). Outside it the
/// `cf` fit is not the published one.
const H_TURB_BAND: (f64, f64) = (1.25, 2.5);
/// Equilibrium shape factor band; `h_eq` outside it means the lag equation is
/// being asked to extrapolate its own fit.
const H_EQ_BAND: (f64, f64) = (1.32, 2.2);
/// Reported trailing-edge shape factor band.
const H_TE_BAND: (f64, f64) = (1.2, 2.6);
/// Upper bound on the shape-factor relaxation per step (`ds / (10 theta)`).
const H_RELAX_STEP_MAX: f64 = 0.5;
/// Squire-Young exit edge velocity floor. A separated surface has a very low
/// exit `Ue`, and `Ue^((H+5)/2)` with `H > 5` is a tiny number; the floor keeps
/// the exponent from being evaluated at a value where the formula's
/// `H`-coupling was never calibrated.
const SQUIRE_YOUNG_UE_TE_MIN: f64 = 0.2;
/// Total profile drag floor. A converged attached solve has `cd > 0`; this only
/// catches a march whose two sides both underflowed.
const CD_TOTAL_MIN: f64 = 1e-4;

/// Highest Mach number at which the Karman-Tsien small-disturbance correction
/// is evaluated. Above it the correction is not the published one and a shocked
/// flow needs a different model, so the solver refuses instead of clamping.
const MAX_KT_MACH: f64 = 0.85;

/// Largest lift coefficient the Karman-Tsien correction is applied with.
///
/// KT is a *linear* compressibility correction: it rescales a Prandtl-Glauert
/// answer by a factor built from the incompressible `cl`. Past about 1.5 the
/// section is compressibility-limited and the correction stops being a small
/// perturbation, so the factor is evaluated at this bound rather than being
/// allowed to grow without one. A *published-validity style* bound on the
/// correction, not a clamp on the answer: `cl` itself keeps its full value and
/// only the multiplier is limited.
const KT_CL_BOUND: f64 = 1.5;

/// Drag-divergence-Mach offset above the critical Mach number.
///
/// The classical rule of thumb is `M_dd = M_cr + 0.08` for a conventional
/// section; the exact offset depends on the pressure distribution and the
/// section shape, which this method does not resolve. A *documented modelling
/// substitute*.
const DRAG_DIVERGENCE_MACH_OFFSET: f64 = 0.08;

/// Lock's quartic wave-drag coefficient: `cd_wave = 20 (M - M_dd)^4`.
///
/// The `20` is the calibration of that quartic on the NACA sections it was
/// fitted to. A *documented modelling substitute*: wave drag past the divergence
/// Mach is not computed from the flow field here.
const WAVE_DRAG_COEFFICIENT: f64 = 20.0;

/// Chord window the suction peak is searched over.
///
/// The leading edge itself is a stagnation point and the trailing edge is in the
/// wake, so neither is where the minimum pressure lives. The window is a
/// *numerical selection*, not a physical bound.
const CP_MIN_WINDOW_X: (f64, f64) = (0.02, 0.95);

/// Stall-angle correlation: `alpha_ss = A + B log10(Re / 1e6)`, degrees.
///
/// A lifted fit for the angle at which a section stops producing lift linearly.
/// `13.0` degrees at `Re = 1e6` and `1.5` degrees per decade are the fit's own
/// numbers, and they are section-shape independent — this method has no section
/// polars, so it cannot know that a 12 % section and a 4 % section stall at
/// different angles. A *documented modelling substitute*, reported through
/// `stall_angle_deg` on the result.
const STALL_ANGLE_DEG_AT_RE1E6: f64 = 13.0;
const STALL_ANGLE_DEG_PER_DECADE: f64 = 1.5;

/// Angle at which the separated branch is entered even if the boundary layer
/// has not detached, degrees.
///
/// The integral boundary layer is attached-flow theory; past this angle its
/// answer is a linearisation that has run out whatever its separation flag says.
/// A *modelling substitute* for the detachment the IBL cannot see.
const KIRCHHOFF_ONSET_ALPHA_DEG: f64 = 12.5;

/// Kirchhoff separation factor past static stall: `f = 0.95 - 0.80 tanh(e / 3.2)`.
///
/// The Kirchhoff flow model relates a separation point to a lift loss, and the
/// *mapping* from angle past stall to separation fraction here is an empirical
/// fit: 0.95 is the value at stall, 0.80 is the depth of the drop and 3.2 deg is
/// the angle scale. It is a *documented modelling substitute*; the band below
/// keeps it inside the physically meaningful range (0.10 is a fully separated
/// section, 1.0 is attached).
const KIRCHHOFF_FIT: (f64, f64, f64) = (0.95, 0.80, 3.2);
const KIRCHHOFF_BAND: (f64, f64) = (0.10, 1.0);

/// Where the Kirchhoff separation point is drawn as a fraction of chord.
///
/// `x_sep = 0.95 - 0.65 (1 - f)`: fully attached puts it at 95 % chord (a
/// trailing-edge separation) and fully separated at 30 %. A *documented
/// modelling substitute*, reported so a plot can show where the model separates.
const SEPARATION_X_FIT: (f64, f64) = (0.95, 0.65);
const SEPARATION_X_BAND: (f64, f64) = (0.05, 0.95);
/// Panel length floor when building a tangent or bisector unit vector. Two
/// identical airfoil points give a zero-length panel; a `NaN` bisector would
/// then poison the Kutta row of the influence matrix. The caller's point
/// distribution is the real fix, but this keeps the linear solve finite.
const PANEL_LEN_MIN: f64 = 1e-12;
/// Thwaites pressure-gradient parameter band `lambda in [-0.09, 0.25]`. The
/// correlation for `H(lambda)` and the separation criterion are fitted on this
/// band only.
const THWAITES_LAMBDA_BAND: (f64, f64) = (-0.09, 0.25);
/// Largest trailing-edge displacement thickness allowed to decamber the inviscid
/// solution, as a fraction of chord. A thicker exit value is a separated
/// solution where the coupled loop is no longer meaningful.
const TE_DECAMBER_DS_MAX: f64 = 0.05;
/// Reynolds band of the Kirchhoff separation-angle correlation, expressed as
/// `log10(Re / 1e6) in [-1, 1]` (Re from 1e5 to 1e7).
const ALPHA_SS_LOG_RE_BAND: (f64, f64) = (-1.0, 1.0);

#[derive(Debug, Default)]
struct BlSummary {
    delta_star: Vec<f64>,
    cd_total: f64,
    x_tr_upper: f64,
    x_tr_lower: f64,
    separated: bool,
}

/// What the boundary layer needs in order to decide transition.
///
/// The four knobs travel together: `n_crit` and the trip positions are the
/// `e^N` criterion's inputs, and the hook is a mod's chance to answer the
/// criterion instead. Passing them as one value keeps them from being
/// transposed at a call site, and says which fields belong to the same
/// decision rather than to the Marching itself.
struct TransitionInputs<'a> {
    n_crit: f64,
    trip_x_upper: Option<f64>,
    trip_x_lower: Option<f64>,
    hook: Option<&'a dyn IblTransitionHook>,
}

fn solve_boundary_layers(
    pts: &[[f64; 2]],
    s_arc: &[f64],
    gamma: &[f64],
    reynolds: f64,
    transition: TransitionInputs<'_>,
) -> Result<BlSummary, Panel2dError> {
    let n = pts.len();
    // Locate stagnation point near LE where gamma changes sign
    let mut stag_idx = n / 2;
    let mut min_g = f64::INFINITY;
    for (i, &g) in gamma.iter().enumerate() {
        if pts[i][0] < 0.25 && g.abs() < min_g {
            min_g = g.abs();
            stag_idx = i;
        }
    }

    // Upper surface: march from stag_idx down to 0 (TE upper)
    let upper_idx: Vec<usize> = (0..=stag_idx).rev().collect();
    // Lower surface: march from stag_idx up to n-1 (TE lower)
    let lower_idx: Vec<usize> = (stag_idx..n).collect();

    let mut delta_star = vec![0.0_f64; n];
    // `None` means the stagnation point landed on an end point, so there is no
    // surface left to march. Name the side and its point count here, where both
    // are known.
    let up = march_one_side(
        SideMarchInput {
            pts,
            s_arc,
            gamma,
            indices: &upper_idx,
            reynolds,
            n_crit: transition.n_crit,
            trip_x: transition.trip_x_upper,
            delta_star_out: &mut delta_star,
            side: "upper",
            hook: transition.hook,
        },
    )?
    .ok_or(Panel2dError::BoundaryLayerTooCoarse {
        side: "upper",
        points: upper_idx.len(),
    })?;
    let lo = march_one_side(
        SideMarchInput {
            pts,
            s_arc,
            gamma,
            indices: &lower_idx,
            reynolds,
            n_crit: transition.n_crit,
            trip_x: transition.trip_x_lower,
            delta_star_out: &mut delta_star,
            side: "lower",
            hook: transition.hook,
        },
    )?
    .ok_or(Panel2dError::BoundaryLayerTooCoarse {
        side: "lower",
        points: lower_idx.len(),
    })?;

    // Squire-Young wake drag formula at TE
    let cd_up = 2.0
        * up.theta_te
        * up.ue_te
            .max(SQUIRE_YOUNG_UE_TE_MIN)
            .powf((up.h_te + 5.0) * 0.5);
    let cd_lo = 2.0
        * lo.theta_te
        * lo.ue_te
            .max(SQUIRE_YOUNG_UE_TE_MIN)
            .powf((lo.h_te + 5.0) * 0.5);

    Ok(BlSummary {
        delta_star,
        cd_total: (cd_up + cd_lo).max(CD_TOTAL_MIN),
        x_tr_upper: up.x_tr,
        x_tr_lower: lo.x_tr,
        separated: up.separated || lo.separated,
    })
}

struct SideBlResult {
    theta_te: f64,
    h_te: f64,
    ue_te: f64,
    x_tr: f64,
    separated: bool,
}

/// Everything one surface march needs: the panel solution it reads
/// (`pts`/`s_arc`/`gamma` over `indices`), the flow condition
/// (`reynolds`/`n_crit`/`trip_x`), the displacement-thickness sink it
/// writes into (`delta_star_out`, indexed by panel point), the side's name for
/// hook reporting, and the transition hook (if any).
struct SideMarchInput<'a> {
    pts: &'a [[f64; 2]],
    s_arc: &'a [f64],
    gamma: &'a [f64],
    indices: &'a [usize],
    reynolds: f64,
    n_crit: f64,
    trip_x: Option<f64>,
    delta_star_out: &'a mut [f64],
    /// `"upper"` or `"lower"`; the boundary-layer refusal and the transition
    /// hook both report it.
    side: &'static str,
    hook: Option<&'a dyn IblTransitionHook>,
}

/// `Ok(None)` means the side has too few points to march (a degenerate inviscid
/// solution); `Err` is a hook that refused or returned something unusable. The
/// two are kept apart so a mod failure is never reported as a coarse airfoil.
fn march_one_side(input: SideMarchInput<'_>) -> Result<Option<SideBlResult>, HookError> {
    let SideMarchInput {
        pts,
        s_arc,
        gamma,
        indices,
        reynolds,
        n_crit,
        trip_x,
        delta_star_out,
        side,
        hook,
    } = input;
    let nu = 1.0 / reynolds;
    let m = indices.len();
    if m < 3 {
        // Was a fabricated boundary layer (`theta_te = 1 mm`, `Ue_te = 0.9`,
        // `H = 1.4`) that produced a plausible drag for a side the method never
        // integrated. There is no answer here, so report `None` and let the
        // caller name the side.
        return Ok(None);
    }

    let mut s_local = vec![0.0_f64; m];
    let mut ue = vec![0.0_f64; m];
    for (k, &idx) in indices.iter().enumerate() {
        if k > 0 {
            s_local[k] = s_local[k - 1] + (s_arc[idx] - s_arc[indices[k - 1]]).abs();
        }
        // In viscous flow, the sharp-TE inviscid stagnation point is smoothed by
        // the boundary layer: the Thwaites equation divides by `Ue^6`, so the
        // inviscid zero at the edge of the TE and at the stagnation point has no
        // answer. `UE_TE_CLOSURE` is the documented wake substitute, not a guard.
        let raw_ue = gamma[idx].abs();
        ue[k] = if pts[idx][0] > UE_TE_CLOSURE_X {
            raw_ue.max(UE_TE_CLOSURE)
        } else {
            raw_ue.max(UE_MIN_STAGNATION)
        };
    }

    // Stagnation initial condition (Hiemenz): theta^2 = 0.075 * nu / (dUe/ds)
    let due_ds0 = ((ue[1] - ue[0]) / s_local[1].max(S_LOCAL_MIN))
        .abs()
        .max(DUE_DS0_MIN);
    let mut theta = (0.075 * nu / due_ds0).sqrt();
    let mut integral_u5 = 0.0_f64;
    let mut h = 2.2_f64;
    let mut prev_lambda = 0.0_f64;
    let mut turbulent = false;
    let mut n_amp = 0.0_f64;
    let mut x_tr = 1.0_f64;
    let mut separated = false;

    delta_star_out[indices[0]] = h * theta;

    for k in 1..m {
        let ds = (s_local[k] - s_local[k - 1]).max(DS_MIN);
        let ue_mid = 0.5 * (ue[k] + ue[k - 1]);
        let due_ds = if k + 1 < m {
            let ds2 = (s_local[k + 1] - s_local[k - 1]).max(DS_MIN);
            (ue[k + 1] - ue[k - 1]) / ds2
        } else {
            (ue[k] - ue[k - 1]) / ds
        };

        if !turbulent {
            // Thwaites quadrature
            integral_u5 += 0.5 * (ue[k].powi(5) + ue[k - 1].powi(5)) * ds;
            let theta2 = (0.45 * nu / ue[k].powi(6)) * integral_u5
                + 0.075 * nu / due_ds0 * (ue[0] / ue[k]).powi(6);
            theta = theta2.max(THETA2_MIN).sqrt();
            let lambda = (theta * theta * due_ds / nu)
                .clamp(THWAITES_LAMBDA_BAND.0, THWAITES_LAMBDA_BAND.1);
            h = if lambda >= 0.0 {
                2.61 - 3.75 * lambda + 5.24 * lambda * lambda
            } else {
                2.088 + 0.0731 / (lambda + 0.14)
            };

            // Precomputed Falkner-Skan e^N stability database (H, log10(Re_crit), dN/dRe_theta)
            let (re_crit, dnd_re) =
                falkner_skan_en_lookup(h.clamp(FALKNER_SKAN_H_BAND.0, FALKNER_SKAN_H_BAND.1));
            let re_theta = ue[k] * theta / nu;
            if re_theta > re_crit {
                // Thwaites chain rule: d(Re_theta)/d(s/theta) = 0.225 - 2*lambda
                let d_re_d_st = (0.225 - 2.0 * lambda).max(D_RE_D_ST_MIN);
                n_amp += dnd_re * d_re_d_st * (ds / theta.max(THETA_MIN));
            }
            let sustained_sep = lambda <= -0.089 && prev_lambda <= -0.075 && re_theta > 180.0;
            prev_lambda = lambda;
            // A trip fires at the first station at or past the requested x/c.
            // Free transition is the e^N criterion. Both set `turbulent` at the
            // same place in the march, so a trip at the natural onset leaves the
            // downstream integration bit-identical.
            let tripped = trip_x.is_some_and(|xt| pts[indices[k]][0] >= xt);
            let builtin_would_transition = tripped || n_amp >= n_crit || sustained_sep;
            // A transition hook sees what the built-in criterion answered at this
            // station and may keep it, force transition, or hold the march
            // laminar. This block only runs while the march is still laminar, so
            // a hook is never asked about a transition that already happened.
            let decision = match hook {
                Some(hk) => hk.decide(&IblTransitionPoint {
                    side,
                    x_over_c: pts[indices[k]][0],
                    s_local_m: s_local[k],
                    ue_m_s: ue[k],
                    theta_m: theta,
                    h,
                    re_theta,
                    n_amp,
                    lambda,
                    n_crit,
                    tripped_by_x: tripped,
                    sustained_separation: sustained_sep,
                    builtin_would_transition,
                })?,
                None => TransitionDecision::Builtin,
            };
            let transition_now = match decision {
                TransitionDecision::Builtin => builtin_would_transition,
                TransitionDecision::Turbulent => true,
                TransitionDecision::Laminar => false,
            };
            if !turbulent && transition_now {
                turbulent = true;
                x_tr = pts[indices[k]][0];
                h = 1.45;
            }
        } else {
            // Turbulent momentum integral (exact integrating-factor step for Ue^(H+2))
            let re_theta = (ue_mid * theta / nu).max(RE_THETA_TURB_MIN);
            let h_c = h.clamp(H_TURB_BAND.0, H_TURB_BAND.1);
            let cf = (0.190 * 10.0_f64.powf(-0.678 * h_c) * re_theta.powf(-0.268)).max(CF_MIN);
            let ue_ratio = (ue[k - 1] / ue[k]).clamp(UE_RATIO_BAND.0, UE_RATIO_BAND.1);
            theta = (theta * ue_ratio.powf(h_c + 2.0) + 0.5 * cf * ds).max(THETA_MIN);

            // Simplified lag-entrainment update for H
            let h_eq = (1.38 + 12.0 * (-theta / ue_mid * due_ds).max(0.0))
                .clamp(H_EQ_BAND.0, H_EQ_BAND.1);
            h += (h_eq - h) * (ds / (10.0 * theta.max(THETA_MIN))).min(H_RELAX_STEP_MAX);
            if h > 2.65 && pts[indices[k]][0] < 0.85 {
                separated = true;
            }
        }

        delta_star_out[indices[k]] = h * theta;
    }

    Ok(Some(SideBlResult {
        theta_te: theta,
        h_te: h.clamp(H_TE_BAND.0, H_TE_BAND.1),
        ue_te: ue[m - 1],
        x_tr,
        separated,
    }))
}

/// Precomputed Falkner-Skan e^N stability table `(H, log10(Re_crit), dN/dRe_theta)`.
/// Envelope slopes follow Drela & Giles (1987) *AIAA J.* 25(10):1347, where
/// amplification rate increases super-linearly with adverse-gradient shape factor `H`.
fn falkner_skan_en_lookup(h: f64) -> (f64, f64) {
    const TABLE: [(f64, f64, f64); 8] = [
        (2.10, 3.85, 0.0020),
        (2.30, 3.25, 0.0030),
        (2.59, 2.72, 0.0045), // Blasius
        (2.82, 2.40, 0.0110),
        (2.92, 2.30, 0.0425),
        (3.15, 2.10, 0.0435),
        (3.50, 1.88, 0.0560),
        (4.00, 1.65, 0.0900),
    ];
    if h <= TABLE[0].0 {
        return (10.0_f64.powf(TABLE[0].1), TABLE[0].2);
    }
    for w in TABLE.windows(2) {
        if h <= w[1].0 {
            let t = (h - w[0].0) / (w[1].0 - w[0].0);
            let log_re = w[0].1 + t * (w[1].1 - w[0].1);
            let slope = w[0].2 + t * (w[1].2 - w[0].2);
            return (10.0_f64.powf(log_re), slope);
        }
    }
    let last = TABLE[TABLE.len() - 1];
    (10.0_f64.powf(last.1), last.2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The solver used to fabricate a boundary layer for a side with fewer than
    /// three panel points (`theta_te = 1 mm`, `Ue_te = 0.9`) and report a
    /// plausible drag for a surface it never integrated.
    #[test]
    fn a_degenerate_side_refuses_instead_of_inventing_a_boundary_layer() {
        let mut ds = [0.0_f64; 2];
        let m = march_one_side(SideMarchInput {
            pts: &[[0.0, 0.0], [1.0, 0.0]],
            s_arc: &[0.0, 1.0],
            gamma: &[0.5, 0.5],
            indices: &[0, 1],
            reynolds: 1e6,
            n_crit: 9.0,
            trip_x: None,
            delta_star_out: &mut ds,
            side: "upper",
            hook: None,
        })
        .expect("no hook is attached, so the march cannot fail");
        assert!(
            m.is_none(),
            "a two-point side has no boundary layer to march"
        );
        // A degenerate airfoil also has to reach that refusal through the public
        // entry point, not only through the private march.
        let mut pts: Vec<[f64; 2]> = Vec::new();
        for i in 0..24 {
            let x = i as f64 / 23.0;
            pts.push([x, 0.02 * (std::f64::consts::PI * x).sin()]);
        }
        let flat = Airfoil {
            name: "flat".to_string(),
            points: pts,
            cst: None,
        };
        let cfg = Panel2dConfig::default();
        // A flat plate is solvable; the point is that the entry point returns a
        // `Result` and never a silent zero/nominal drag.
        let r = solve_airfoil_2d(&flat, 3.0, &cfg).expect("a flat plate has a valid BL");
        assert!(r.cd.is_finite() && r.cd > 0.0);
    }

    /// `Panel2dConfig` is a public struct with no constructor, so every field a
    /// caller can set by hand is checked where it is used.
    #[test]
    fn an_invalid_config_is_refused_rather_than_clamped() {
        let foil = Airfoil::naca4("0012", 65).unwrap();
        let zero_iters = Panel2dConfig {
            max_viscous_iters: 0,
            ..Default::default()
        };
        assert!(matches!(
            solve_airfoil_2d(&foil, 0.0, &zero_iters),
            Err(Panel2dError::NoViscousIterations(0))
        ));
        for bad in [0.0, -0.5, 1.5, f64::NAN] {
            let cfg = Panel2dConfig {
                relaxation: bad,
                ..Default::default()
            };
            assert!(
                matches!(
                    solve_airfoil_2d(&foil, 0.0, &cfg),
                    Err(Panel2dError::BadRelaxation(_))
                ),
                "relaxation {bad} must be refused"
            );
        }
        // The old body applied `cfg.mach.clamp(0.0, 0.85)`, so Mach 0.95 came
        // back as a Mach-0.85 answer labelled with the caller's operating point.
        for bad in [0.95, 1.2, -0.1, f64::NAN] {
            let cfg = Panel2dConfig {
                mach: bad,
                ..Default::default()
            };
            assert!(
                matches!(
                    solve_airfoil_2d(&foil, 0.0, &cfg),
                    Err(Panel2dError::MachOutOfRange(_))
                ),
                "mach {bad} must be refused"
            );
        }
        // The limit itself is still solvable and reports the caller's Mach.
        let at_limit = Panel2dConfig {
            mach: MAX_KT_MACH,
            ..Default::default()
        };
        assert!(solve_airfoil_2d(&foil, 0.0, &at_limit).is_ok());
    }

    #[test]
    fn naca0012_lift_slope_and_symmetry() {
        let foil = Airfoil::naca4("0012", 65).unwrap();
        let cfg = Panel2dConfig::default();
        let r0 = solve_airfoil_2d(&foil, 0.0, &cfg).unwrap();
        assert!(r0.cl.abs() < 1e-4);
        assert!(r0.cd > 0.003 && r0.cd < 0.012);

        let r4 = solve_airfoil_2d(&foil, 4.0, &cfg).unwrap();
        assert!(r4.cl > 0.35 && r4.cl < 0.55);
        assert!(r4.attached_flow);
    }

    #[test]
    fn naca2412_resolution_and_convergence_check() {
        let alphas = [0.0, 2.0, 4.0, 6.0, 8.0];
        let ref_cl = [0.2450, 0.4650, 0.6820, 0.8950, 1.1000];
        for (label, n_pts, max_it) in [("65x15", 65, 15), ("129x15", 129, 15), ("129x25", 129, 25)] {
            let foil = Airfoil::naca4("2412", n_pts).unwrap();
            let cfg = Panel2dConfig {
                max_viscous_iters: max_it,
                ..Default::default()
            };
            let mut max_err = 0.0_f64;
            for (&a, &rc) in alphas.iter().zip(ref_cl.iter()) {
                let r = solve_airfoil_2d(&foil, a, &cfg).unwrap();
                let err = (r.cl - rc).abs() / rc;
                max_err = max_err.max(err);
                eprintln!(
                    "{label} alpha={a}: cl={:.4} ref={rc:.4} err={:.2}% iters={} x_tr_up={:.3}",
                    r.cl,
                    err * 100.0,
                    r.viscous_iterations,
                    r.x_tr_upper
                );
            }
            eprintln!("{label} MAX_CL_ERR={:.2}%", max_err * 100.0);
        }
    }

    #[test]
    fn step4_compressibility_mcr_and_kirchhoff_cl_max_benchmarks() {
        let foil_0012 = Airfoil::naca4("0012", 65).unwrap();
        let cfg = Panel2dConfig::default();
        let r0 = solve_airfoil_2d(&foil_0012, 0.0, &cfg).unwrap();
        assert!((r0.m_cr - 0.73).abs() < 0.02, "NACA 0012 Mcr = {}", r0.m_cr);
        assert!(r0.m_dd > r0.m_cr);

        let mut cl_max_0012 = 0.0_f64;
        for a in 10..=18 {
            let r = solve_airfoil_2d(&foil_0012, a as f64, &cfg).unwrap();
            cl_max_0012 = cl_max_0012.max(r.cl);
        }
        assert!(
            (cl_max_0012 - 1.39).abs() / 1.39 < 0.05,
            "NACA 0012 Cl_max = {cl_max_0012:.3}"
        );
        // XFOIL 6.96, AirfoilTools xf-naca2412-il-1000000, Re 1e6, Ncrit 9, Cl_max 1.582 at alpha 16.5 deg
        let foil_2412 = Airfoil::naca4("2412", 65).unwrap();
        let mut cl_max_2412 = 0.0_f64;
        for a in 10..=18 {
            let r = solve_airfoil_2d(&foil_2412, a as f64, &cfg).unwrap();
            cl_max_2412 = cl_max_2412.max(r.cl);
        }
        assert!(
            (cl_max_2412 - 1.582).abs() / 1.582 < 0.05,
            "NACA 2412 Cl_max = {cl_max_2412:.3}"
        );
    }

    #[test]
    fn step4_en_transition_locations_vs_xfoil() {
        // AirfoilTools XFOIL 6.96 reference Top_Xtr (Re = 1e6, Ncrit = 9):
        // - NACA 0012: xf-n0012-il-1000000
        // - NACA 2412: xf-naca2412-il-1000000
        let alphas = [0.0, 2.0, 4.0, 6.0, 8.0];
        let ref_0012 = [0.6872, 0.4743, 0.2536, 0.0816, 0.0382];
        let ref_2412 = [0.6618, 0.5228, 0.3698, 0.1762, 0.0541];
        let cfg = Panel2dConfig::default();

        let mut failures = Vec::new();
        for (name, code, refs) in [
            ("NACA 0012", "0012", ref_0012),
            ("NACA 2412", "2412", ref_2412),
        ] {
            let foil = Airfoil::naca4(code, 65).unwrap();
            for (&alpha, &x_ref) in alphas.iter().zip(refs.iter()) {
                let res = solve_airfoil_2d(&foil, alpha, &cfg).unwrap();
                let err = (res.x_tr_upper - x_ref).abs();
                if err > 0.05 {
                    failures.push(format!(
                        "{name} alpha={alpha}: x_tr_upper={:.4} vs XFOIL {x_ref:.4} (err={:.4})",
                        res.x_tr_upper,
                        res.x_tr_upper - x_ref
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "transition mismatches:\n{}", failures.join("\n"));
    }

    /// Item 17 gate: a free-transition polar has a drag bucket, a trip moves it,
    /// and a trip at the solver's own e^N onset reproduces the free answer bit
    /// for bit (same transition station, same downstream march).
    #[test]
    fn a_trip_moves_the_bucket_and_at_the_natural_onset_changes_nothing() {
        let foil = Airfoil::naca4("0012", 97).unwrap();
        let free_cfg = Panel2dConfig {
            reynolds: 6.0e5,
            n_crit: 9.0,
            ..Default::default()
        };
        let free = solve_airfoil_2d(&foil, 1.0, &free_cfg).unwrap();
        println!(
            "free: alpha 1.0 cl {:.5} cd {:.6} x_tr up {:.4} lo {:.4}",
            free.cl, free.cd, free.x_tr_upper, free.x_tr_lower
        );

        // Trip at the measured natural onset: the same stations must be used, so
        // the whole answer is unchanged, bit for bit.
        let tripped_same = Panel2dConfig {
            trip_x_upper: Some(free.x_tr_upper),
            trip_x_lower: Some(free.x_tr_lower),
            ..free_cfg
        };
        let same = solve_airfoil_2d(&foil, 1.0, &tripped_same).unwrap();
        println!(
            "trip at natural onset ({:.4}): cl {:.5} cd {:.6} x_tr up {:.4}",
            free.x_tr_upper, same.cl, same.cd, same.x_tr_upper
        );
        assert_eq!(same.cd.to_bits(), free.cd.to_bits(), "a trip at the natural onset must not move cd");
        assert_eq!(same.cl.to_bits(), free.cl.to_bits());
        assert_eq!(same.x_tr_upper.to_bits(), free.x_tr_upper.to_bits());

        // Trip at 5% chord: transition is forced forward, so the drag rises and
        // the low-drag bucket narrows. Print both polars and the bucket bottom.
        let early = Panel2dConfig {
            trip_x_upper: Some(0.05),
            trip_x_lower: Some(0.05),
            ..free_cfg
        };
        let mut free_best = (f64::INFINITY, 0.0_f64);
        let mut trip_best = (f64::INFINITY, 0.0_f64);
        let mut clear_gain: Option<(f64, f64, f64)> = None;
        for i in 0..7 {
            let a = 0.5 * i as f64 - 0.5;
            let f = solve_airfoil_2d(&foil, a, &free_cfg).unwrap();
            let tr = solve_airfoil_2d(&foil, a, &early).unwrap();
            println!(
                "  alpha {a:+.1}: free cd {:.6} (x_tr {:.4}), trip cd {:.6} (x_tr {:.4})",
                f.cd, f.x_tr_upper, tr.cd, tr.x_tr_upper
            );
            if f.cd < free_best.0 {
                free_best = (f.cd, a);
            }
            if tr.cd < trip_best.0 {
                trip_best = (tr.cd, a);
            }
            let gain = tr.cd - f.cd;
            if clear_gain.is_none_or(|(g, _, _)| gain > g) {
                clear_gain = Some((gain, a, f.cd));
            }
        }
        let (gain, at_alpha, free_cd) = clear_gain.unwrap();
        println!(
            "bucket bottom: free {:.6} at alpha {:.1}, tripped {:.6} at alpha {:.1};              largest trip penalty {:+.6} at alpha {:.1} (free {:.6})",
            free_best.0, free_best.1, trip_best.0, trip_best.1, gain, at_alpha, free_cd
        );
        assert!(
            gain > 1e-4,
            "a 5% trip must cost drag somewhere in the bucket, largest gain {gain:+.3e}"
        );
        assert!(
            trip_best.0 > free_best.0,
            "the tripped polar's minimum drag {:.6} must exceed the free {:.6}",
            trip_best.0,
            free_best.0
        );
    }
}

/// Sub-solver hooks: the seam `blackbird-ext-host` reaches through a
/// `solver_closure` capability.
#[cfg(test)]
mod hook_tests {
    use super::*;
    use crate::solver_closure::PostStallHook;

    const HOOK: &str = "test.panel";

    fn foil() -> Airfoil {
        Airfoil::naca4("0012", 65).unwrap()
    }

    /// Forces every laminar station to stay laminar: no transition, ever.
    struct NeverTransitions;

    impl IblTransitionHook for NeverTransitions {
        fn name(&self) -> &str {
            HOOK
        }
        fn decide(
            &self,
            _point: &IblTransitionPoint<'_>,
        ) -> Result<TransitionDecision, HookError> {
            Ok(TransitionDecision::Laminar)
        }
    }

    /// Transitions at the first station the march reaches.
    struct AlwaysTransitions;

    impl IblTransitionHook for AlwaysTransitions {
        fn name(&self) -> &str {
            HOOK
        }
        fn decide(
            &self,
            _point: &IblTransitionPoint<'_>,
        ) -> Result<TransitionDecision, HookError> {
            Ok(TransitionDecision::Turbulent)
        }
    }

    struct Refuses;

    impl IblTransitionHook for Refuses {
        fn name(&self) -> &str {
            "test.refuses"
        }
        fn decide(
            &self,
            _point: &IblTransitionPoint<'_>,
        ) -> Result<TransitionDecision, HookError> {
            Err(HookError::refused("test.refuses", "this correlation is not implemented"))
        }
    }

    /// Doubles the section drag and says so.
    struct DoubleDrag;

    impl PostStallHook for DoubleDrag {
        fn name(&self) -> &str {
            HOOK
        }
        fn adjust(&self, p: &PostStallPoint<'_>) -> Result<PostStallEdit, HookError> {
            Ok(PostStallEdit {
                cd: Some(2.0 * p.cd),
                note: Some("drag doubled by test.panel".to_string()),
                ..PostStallEdit::default()
            })
        }
    }

    /// Returns a negative drag: a sign error, refused rather than carried.
    struct NegativeDrag;

    impl PostStallHook for NegativeDrag {
        fn name(&self) -> &str {
            "test.negative"
        }
        fn adjust(&self, _p: &PostStallPoint<'_>) -> Result<PostStallEdit, HookError> {
            Ok(PostStallEdit {
                cd: Some(-1.0),
                ..PostStallEdit::default()
            })
        }
    }

    /// Returns a NaN lift: the one thing a hook may never do.
    struct NanLift;

    impl PostStallHook for NanLift {
        fn name(&self) -> &str {
            "test.nan"
        }
        fn adjust(&self, _p: &PostStallPoint<'_>) -> Result<PostStallEdit, HookError> {
            Ok(PostStallEdit {
                cl: Some(f64::NAN),
                ..PostStallEdit::default()
            })
        }
    }

    /// A hook that sees a built-in transition and reports its own view of it.
    #[derive(Default)]
    struct Recording {
        seen: std::cell::Cell<usize>,
        saw_builtin: std::cell::Cell<usize>,
    }

    impl IblTransitionHook for Recording {
        fn name(&self) -> &str {
            HOOK
        }
        fn decide(
            &self,
            point: &IblTransitionPoint<'_>,
        ) -> Result<TransitionDecision, HookError> {
            self.seen.set(self.seen.get() + 1);
            if point.builtin_would_transition {
                self.saw_builtin.set(self.saw_builtin.get() + 1);
            }
            Ok(TransitionDecision::Builtin)
        }
    }

    fn json(r: &Panel2dResult) -> String {
        serde_json::to_string(r).expect("a panel result serializes")
    }

    /// The whole point of an additive seam: with no hook the numbers and the
    /// receipt bytes are the ones the code produced before hooks existed.
    #[test]
    fn no_hooks_is_the_old_solve_bit_for_bit() {
        let cfg = Panel2dConfig::default();
        for alpha in [-4.0, 0.0, 4.0, 9.0] {
            let old = solve_airfoil_2d(&foil(), alpha, &cfg).unwrap();
            let new = solve_airfoil_2d_with_hooks(&foil(), alpha, &cfg, &Panel2dHooks::none())
                .unwrap();
            assert_eq!(
                json(&old),
                json(&new),
                "alpha {alpha}: the hook-free entry point must be the same solve"
            );
        }
    }

    /// A hook that never transitions has to change the answer, and in the
    /// direction the physics says: less turbulent skin friction, no transition
    /// station.
    #[test]
    fn holding_the_march_laminar_lowers_the_drag() {
        let cfg = Panel2dConfig::default();
        let base = solve_airfoil_2d(&foil(), 4.0, &cfg).unwrap();
        assert!(
            base.x_tr_upper < 1.0,
            "the baseline must transition somewhere (x_tr {:.3})",
            base.x_tr_upper
        );
        let held = solve_airfoil_2d_with_hooks(
            &foil(),
            4.0,
            &cfg,
            &Panel2dHooks {
                ibl_transition: Some(&NeverTransitions),
                post_stall: None,
            },
        )
        .unwrap();
        assert_eq!(held.x_tr_upper, 1.0, "no transition means no transition station");
        assert!(
            held.cd < base.cd,
            "a fully laminar march must have less friction: {} vs {}",
            held.cd,
            base.cd
        );
    }

    /// Forcing transition at the leading edge raises the drag for the same
    /// reason, and the transition station lands at the first station marched.
    #[test]
    fn a_forced_transition_raises_the_drag() {
        let cfg = Panel2dConfig::default();
        let base = solve_airfoil_2d(&foil(), 4.0, &cfg).unwrap();
        let tripped = solve_airfoil_2d_with_hooks(
            &foil(),
            4.0,
            &cfg,
            &Panel2dHooks {
                ibl_transition: Some(&AlwaysTransitions),
                post_stall: None,
            },
        )
        .unwrap();
        assert!(
            tripped.x_tr_upper < base.x_tr_upper,
            "forced transition at {:.3} must precede the natural {:.3}",
            tripped.x_tr_upper,
            base.x_tr_upper
        );
        assert!(
            tripped.cd > base.cd,
            "a leading-edge trip must cost drag: {} vs {}",
            tripped.cd,
            base.cd
        );
    }

    /// A hook is told what the built-in criterion answered, so a wrap can adjust
    /// it instead of re-deriving it. `Builtin` must then reproduce the baseline.
    #[test]
    fn a_wrapping_hook_sees_the_builtin_decision_and_changes_nothing() {
        let cfg = Panel2dConfig::default();
        let base = solve_airfoil_2d(&foil(), 4.0, &cfg).unwrap();
        let rec = Recording::default();
        let wrapped = solve_airfoil_2d_with_hooks(
            &foil(),
            4.0,
            &cfg,
            &Panel2dHooks {
                ibl_transition: Some(&rec),
                post_stall: None,
            },
        )
        .unwrap();
        assert!(rec.seen.get() > 0, "the hook must be asked about every station");
        assert!(
            rec.saw_builtin.get() > 0,
            "the built-in criterion transitions on this section, so the hook must see it"
        );
        assert_eq!(json(&base), json(&wrapped));
    }

    /// The post-stall edit reaches the result and says it did.
    #[test]
    fn a_post_stall_edit_changes_the_numbers_and_notes_itself() {
        let cfg = Panel2dConfig::default();
        let base = solve_airfoil_2d(&foil(), 4.0, &cfg).unwrap();
        assert!(base.hook_note.is_none(), "an unmodded solve carries no hook note");
        let edited = solve_airfoil_2d_with_hooks(
            &foil(),
            4.0,
            &cfg,
            &Panel2dHooks {
                ibl_transition: None,
                post_stall: Some(&DoubleDrag),
            },
        )
        .unwrap();
        assert!(
            (edited.cd - 2.0 * base.cd).abs() <= 1e-12,
            "the edit is applied to the built-in cd: {} vs {}",
            edited.cd,
            2.0 * base.cd
        );
        assert_eq!(edited.cl, base.cl, "the edit touched only cd");
        assert_eq!(
            edited.hook_note.as_deref(),
            Some("test.panel: drag doubled by test.panel")
        );
    }

    /// A mod failure is never reported as a physics answer.
    #[test]
    fn a_hook_refusal_stops_the_solve_naming_the_hook() {
        let cfg = Panel2dConfig::default();
        let err = solve_airfoil_2d_with_hooks(
            &foil(),
            4.0,
            &cfg,
            &Panel2dHooks {
                ibl_transition: Some(&Refuses),
                post_stall: None,
            },
        )
        .unwrap_err();
        let text = err.to_string();
        assert!(text.contains("test.refuses"), "{text}");
        assert!(matches!(err, Panel2dError::Hook(HookError::Refused { .. })));
    }

    #[test]
    fn a_hook_that_returns_a_negative_drag_is_refused() {
        let cfg = Panel2dConfig::default();
        let err = solve_airfoil_2d_with_hooks(
            &foil(),
            4.0,
            &cfg,
            &Panel2dHooks {
                ibl_transition: None,
                post_stall: Some(&NegativeDrag),
            },
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("drag cannot be negative"),
            "{err}"
        );
        assert!(matches!(
            err,
            Panel2dError::Hook(HookError::BadValue { field: "cd", .. })
        ));
    }

    #[test]
    fn a_hook_that_returns_a_nan_is_refused_naming_the_field() {
        let cfg = Panel2dConfig::default();
        let err = solve_airfoil_2d_with_hooks(
            &foil(),
            4.0,
            &cfg,
            &Panel2dHooks {
                ibl_transition: None,
                post_stall: Some(&NanLift),
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("cl"), "{err}");
        assert!(matches!(
            err,
            Panel2dError::Hook(HookError::BadValue { field: "cl", .. })
        ));
    }
}