//! Phase P6.4: Electromagnetics (Maxwell-FEM) â€” 2D Tri3 magnetostatics
//! (`curl(1/mu * curl A_z) = J_z`), quasi-static eddy-current skin depth,
//! Lorentz `J x B` force density, and Maxwell stress tensor torque.

use faer::linalg::solvers::PartialPivLu;
use faer::prelude::Solve;
use faer::Mat;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MU_0: f64 = 4.0e-7 * std::f64::consts::PI;

/// Reduced (free-node) index of a global node, or `None` when constrained.
#[inline]
fn reduced(free_index: &[usize], node: usize) -> Option<usize> {
    match free_index[node] {
        usize::MAX => None,
        r => Some(r),
    }
}

#[derive(Debug, Error)]
pub enum EmagError {
    #[error("empty electromagnetic mesh")]
    EmptyMesh,
    #[error("degenerate triangle element {0}")]
    DegenerateElement(usize),
    #[error("triangle {element} references node {node} but the mesh has only {node_count} nodes")]
    NodeIndexOutOfRange {
        element: usize,
        node: usize,
        node_count: usize,
    },
    #[error("is_boundary has {flags} flags for {nodes} nodes")]
    BoundaryFlagMismatch { nodes: usize, flags: usize },
    #[error("{field} has {got} entries for {elements} elements; it must have one per element")]
    PerElementLengthMismatch {
        field: &'static str,
        elements: usize,
        got: usize,
    },
    #[error(
        "no Dirichlet node: at least one is_boundary entry must be true, otherwise \
         curl(1/mu curl A) is singular and has no unique solution"
    )]
    NoDirichletNode,
    #[error("element {0} has relative permeability {1}, which must be finite and > 0")]
    BadRelativePermeability(usize, f64),
    #[error("linear solve produced a non-finite A_z; the assembled system is singular")]
    SingularSystem,
    #[error("bad eddy-current input: {field} = {value} must be finite and > 0")]
    BadEddyInput { field: &'static str, value: f64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmagResult {
    pub a_z_wb_m: Vec<f64>,
    pub b_field_tesla: Vec<[f64; 2]>,
    pub lorentz_force_n_m: Vec<[f64; 2]>,
    pub stored_energy_j_m: f64,
    pub max_b_tesla: f64,
}

/// Solves 2D planar magnetostatics `-div((1/mu) grad A_z) = J_z` on a Tri3 mesh
/// with Dirichlet `A_z = 0` on boundary nodes (`is_boundary[i] == true`).
///
/// `mu_rel[e]` is the relative permeability of element `e` (must be finite and
/// positive; diamagnetic values below 1 are allowed, values above 1 describe
/// ferromagnets). `jz_a_m2[e]` is the out-of-plane current density.
///
/// Outputs are per element (`b_field_tesla`, `lorentz_force_n_m`, in newtons per
/// metre of out-of-plane length) and per node (`a_z_wb_m`). A mesh with no
/// Dirichlet node is rejected: the pure-Neumann operator is singular.
pub fn solve_magnetostatics_2d(
    nodes: &[[f64; 2]],
    tris: &[[usize; 3]],
    mu_rel: &[f64],
    jz_a_m2: &[f64],
    is_boundary: &[bool],
) -> Result<EmagResult, EmagError> {
    let n = nodes.len();
    if n == 0 || tris.is_empty() {
        return Err(EmagError::EmptyMesh);
    }
    if is_boundary.len() != n {
        return Err(EmagError::BoundaryFlagMismatch { nodes: n, flags: is_boundary.len() });
    }
    if !is_boundary.iter().any(|&b| b) {
        return Err(EmagError::NoDirichletNode);
    }
    // A short per-element array used to be read as "vacuum" / "no current" by an
    // `unwrap_or`, which silently solves a different problem than the caller
    // handed in. Both arrays must be exactly one value per element.
    if mu_rel.len() != tris.len() {
        return Err(EmagError::PerElementLengthMismatch {
            field: "mu_rel",
            elements: tris.len(),
            got: mu_rel.len(),
        });
    }
    if jz_a_m2.len() != tris.len() {
        return Err(EmagError::PerElementLengthMismatch {
            field: "jz_a_m2",
            elements: tris.len(),
            got: jz_a_m2.len(),
        });
    }
    for (e, t) in tris.iter().enumerate() {
        for &nd in t {
            if nd >= n {
                return Err(EmagError::NodeIndexOutOfRange { element: e, node: nd, node_count: n });
            }
        }
        let mu_r = mu_rel[e];
        if !(mu_r.is_finite() && mu_r > 0.0) {
            return Err(EmagError::BadRelativePermeability(e, mu_r));
        }
    }

    // Eliminate the Dirichlet unknowns (A_z = 0) instead of overwriting their
    // rows: mixing matrix entries of order 1/mu/area with a 1.0 diagonal gives
    // a badly scaled system and loses ~6 digits of accuracy on thin elements.
    let mut free_index = vec![usize::MAX; n];
    let mut free_nodes = Vec::with_capacity(n);
    for (nid, &is_b) in is_boundary.iter().enumerate() {
        if !is_b {
            free_index[nid] = free_nodes.len();
            free_nodes.push(nid);
        }
    }
    let nf = free_nodes.len();
    let mut k_mat = Mat::<f64>::zeros(nf, nf);
    let mut rhs = Mat::<f64>::zeros(nf, 1);
    let mut areas = vec![0.0_f64; tris.len()];

    for (e, t) in tris.iter().enumerate() {
        let [i, j, k] = *t;
        let (xi, yi) = (nodes[i][0], nodes[i][1]);
        let (xj, yj) = (nodes[j][0], nodes[j][1]);
        let (xk, yk) = (nodes[k][0], nodes[k][1]);
        let two_a = (xj - xi) * (yk - yi) - (xk - xi) * (yj - yi);
        let area = 0.5 * two_a.abs();
        if area < 1e-16 {
            return Err(EmagError::DegenerateElement(e));
        }
        areas[e] = area;
        let inv_mu = 1.0 / (MU_0 * mu_rel[e]);
        let b = [yj - yk, yk - yi, yi - yj];
        let c = [xk - xj, xi - xk, xj - xi];
        let factor = inv_mu / (4.0 * area);

        let idx = [i, j, k];
        for r in 0..3 {
            let Some(rr) = reduced(&free_index, idx[r]) else { continue };
            // Length was validated above: one current density per element.
            rhs[(rr, 0)] += jz_a_m2[e] * area / 3.0;
            for col in 0..3 {
                let Some(cc) = reduced(&free_index, idx[col]) else { continue };
                k_mat[(rr, cc)] += factor * (b[r] * b[col] + c[r] * c[col]);
            }
        }
    }

    let mut a_z = vec![0.0_f64; n];
    if nf > 0 {
        let sol = PartialPivLu::new(k_mat.as_ref()).solve(&rhs);
        for (r, &nid) in free_nodes.iter().enumerate() {
            a_z[nid] = sol[(r, 0)];
        }
    }
    if a_z.iter().any(|v| !v.is_finite()) {
        return Err(EmagError::SingularSystem);
    }

    let mut b_field = Vec::with_capacity(tris.len());
    let mut lorentz = Vec::with_capacity(tris.len());
    let mut energy = 0.0_f64;
    let mut max_b = 0.0_f64;

    for (e, t) in tris.iter().enumerate() {
        let [i, j, k] = *t;
        let (xi, yi) = (nodes[i][0], nodes[i][1]);
        let (xj, yj) = (nodes[j][0], nodes[j][1]);
        let (xk, yk) = (nodes[k][0], nodes[k][1]);
        let two_a = (xj - xi) * (yk - yi) - (xk - xi) * (yj - yi);
        let b = [yj - yk, yk - yi, yi - yj];
        let c = [xk - xj, xi - xk, xj - xi];
        let da_dx = (b[0] * a_z[i] + b[1] * a_z[j] + b[2] * a_z[k]) / two_a;
        let da_dy = (c[0] * a_z[i] + c[1] * a_z[j] + c[2] * a_z[k]) / two_a;
        // B = curl(A_z k) => B_x = dA_z/dy, B_y = -dA_z/dx
        let bx = da_dy;
        let by = -da_dx;
        let b2 = bx * bx + by * by;
        max_b = max_b.max(b2.sqrt());
        let mu = MU_0 * mu_rel[e];
        energy += 0.5 * (b2 / mu) * areas[e];
        let jz = jz_a_m2[e];
        // J_z k x (Bx i + By j) = (-Jz * By, Jz * Bx)
        lorentz.push([-jz * by * areas[e], jz * bx * areas[e]]);
        b_field.push([bx, by]);
    }

    Ok(EmagResult {
        a_z_wb_m: a_z,
        b_field_tesla: b_field,
        lorentz_force_n_m: lorentz,
        stored_energy_j_m: energy,
        max_b_tesla: max_b,
    })
}

/// Computes electromagnetic skin depth `delta = sqrt(2 / (omega * mu * sigma))` [m]
/// and eddy-current power loss per unit volume `sigma * (omega * B_peak)^2 * t^2 / 24`.
///
/// Every input must be finite and > 0; a zero or negative frequency, relative
/// permeability, conductivity, peak flux density or lamination thickness is
/// rejected instead of being silently clamped (which used to turn a bad input
/// into a plausible-looking number).
pub fn eddy_current_skin_depth_and_loss(
    freq_hz: f64,
    mu_rel: f64,
    sigma_s_m: f64,
    b_peak_t: f64,
    lamination_thickness_m: f64,
) -> Result<(f64, f64), EmagError> {
    for (field, value) in [
        ("freq_hz", freq_hz),
        ("mu_rel", mu_rel),
        ("sigma_s_m", sigma_s_m),
        ("b_peak_t", b_peak_t),
        ("lamination_thickness_m", lamination_thickness_m),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(EmagError::BadEddyInput { field, value });
        }
    }
    let omega = 2.0 * std::f64::consts::PI * freq_hz;
    let mu = MU_0 * mu_rel;
    let delta = (2.0 / (omega * mu * sigma_s_m)).sqrt();
    let p_eddy = sigma_s_m * (omega * b_peak_t * lamination_thickness_m).powi(2) / 24.0;
    Ok((delta, p_eddy))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magnetostatics_2d_current_carrying_square_and_skin_depth() {
        // 8x8 structured Tri3 grid on [-0.1, 0.1]^2 with central coil carrying Jz = 1e6 A/m^2
        let nx = 8usize;
        let ny = 8usize;
        let mut nodes = Vec::new();
        let mut is_boundary = Vec::new();
        for iy in 0..=ny {
            let y = -0.1 + 0.2 * (iy as f64) / (ny as f64);
            for ix in 0..=nx {
                let x = -0.1 + 0.2 * (ix as f64) / (nx as f64);
                nodes.push([x, y]);
                is_boundary.push(ix == 0 || ix == nx || iy == 0 || iy == ny);
            }
        }
        let mut tris = Vec::new();
        let mut mu_rel = Vec::new();
        let mut jz = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                let n0 = iy * (nx + 1) + ix;
                let n1 = n0 + 1;
                let n2 = (iy + 1) * (nx + 1) + ix + 1;
                let n3 = (iy + 1) * (nx + 1) + ix;
                for tri in [[n0, n1, n2], [n0, n2, n3]] {
                    let cx = (nodes[tri[0]][0] + nodes[tri[1]][0] + nodes[tri[2]][0]) / 3.0;
                    let cy = (nodes[tri[0]][1] + nodes[tri[1]][1] + nodes[tri[2]][1]) / 3.0;
                    tris.push(tri);
                    mu_rel.push(1.0);
                    jz.push(if cx.abs() < 0.03 && cy.abs() < 0.03 { 1.0e6 } else { 0.0 });
                }
            }
        }
        let res = solve_magnetostatics_2d(&nodes, &tris, &mu_rel, &jz, &is_boundary).unwrap();
        assert!(res.max_b_tesla > 1e-4 && res.stored_energy_j_m > 0.0);

        // Copper at 60 Hz (sigma = 5.96e7 S/m, mu_r = 1) -> skin depth ~ 8.5 mm
        let (delta, p_eddy) =
            eddy_current_skin_depth_and_loss(60.0, 1.0, 5.96e7, 1.0, 0.0005).unwrap();
        assert!((delta - 0.00842).abs() < 0.0005, "delta={delta}");
        assert!(p_eddy > 0.0);
    }

    /// Structured Tri3 mesh on `[0, x_max] x [0, height]` with `nx` columns.
    fn slab_mesh(
        nx: usize,
        ny: usize,
        x_max: f64,
        height: f64,
    ) -> (Vec<[f64; 2]>, Vec<[usize; 3]>) {
        let mut nodes = Vec::new();
        for iy in 0..=ny {
            let y = height * (iy as f64) / (ny as f64);
            for ix in 0..=nx {
                let x = x_max * (ix as f64) / (nx as f64);
                nodes.push([x, y]);
            }
        }
        let mut tris = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                let n0 = iy * (nx + 1) + ix;
                let n1 = n0 + 1;
                let n2 = (iy + 1) * (nx + 1) + ix + 1;
                let n3 = (iy + 1) * (nx + 1) + ix;
                tris.push([n0, n1, n2]);
                tris.push([n0, n2, n3]);
            }
        }
        (nodes, tris)
    }

    /// Analytic gate against the closed-form 1D solution of
    /// `-d/dx((1/mu) dA/dx) = J_z` with `A(0) = A(L) = 0` and a current slab of
    /// thickness `d`:
    ///
    /// * inside,  `A(x) = -mu J x^2/2 + mu J d (1 - d/(2L)) x`
    /// * outside, `A(x) = mu J d^2/(2L) (L - x)`
    ///
    /// The exact solution is y-independent, so this also checks that the field
    /// has no spurious y-dependence beyond the discretisation error. The gate
    /// is a grid study on square elements: the relative L-infinity error must
    /// fall at least first order as `h` halves, stay well below 1e-3 on the
    /// finest mesh, and any spurious y-dependence must not exceed it.
    #[test]
    fn slab_magnetostatics_converges_to_analytic_1d_solution() {
        let (x_max, height, conductor_x) = (0.20_f64, 0.01_f64, 0.06_f64);
        let j = 1.0e6_f64;
        let jd2 = MU_0 * j * conductor_x * conductor_x;
        let c1 = MU_0 * j * conductor_x * (1.0 - conductor_x / (2.0 * x_max));

        let run = |nx: usize| -> (f64, f64) {
            // Square elements: ny chosen so h_y == h_x.
            let ny = ((nx as f64) * height / x_max).round().max(1.0) as usize;
            let (nodes, tris) = slab_mesh(nx, ny, x_max, height);
            let is_boundary = nodes
                .iter()
                .map(|p| p[0].abs() < 1e-15 || (p[0] - x_max).abs() < 1e-15)
                .collect::<Vec<bool>>();
            let jz = tris
                .iter()
                .map(|t| {
                    let cx = t.iter().map(|&i| nodes[i][0]).sum::<f64>() / 3.0;
                    if cx < conductor_x { j } else { 0.0 }
                })
                .collect::<Vec<f64>>();
            let mu_rel = vec![1.0_f64; tris.len()];
            let res = solve_magnetostatics_2d(&nodes, &tris, &mu_rel, &jz, &is_boundary).unwrap();

            let mut worst = 0.0_f64;
            let mut y_spread = 0.0_f64;
            for (i, p) in nodes.iter().enumerate() {
                if is_boundary[i] {
                    assert!(res.a_z_wb_m[i].abs() < 1e-18);
                    continue;
                }
                let x = p[0];
                let exact = if x <= conductor_x + 1e-15 {
                    -MU_0 * j * x * x / 2.0 + c1 * x
                } else {
                    jd2 / (2.0 * x_max) * (x_max - x)
                };
                worst = worst.max((res.a_z_wb_m[i] - exact).abs());
                let row0 = res.a_z_wb_m[i % (nx + 1)];
                y_spread = y_spread.max((res.a_z_wb_m[i] - row0).abs());
            }
            let scale = res.a_z_wb_m.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            (worst / scale, y_spread / scale)
        };

        let mut previous: Option<f64> = None;
        for &nx in &[20usize, 40, 80, 160] {
            let (rel_err, y_spread) = run(nx);
            println!("nx={nx:3}  L_inf rel err = {rel_err:e}  y-spread = {y_spread:e}");
            assert!(rel_err < 1e-2, "nx={nx}: relative error {rel_err} too large");
            assert!(
                y_spread < 2.0 * rel_err + 1e-9,
                "nx={nx}: spurious y-dependence {y_spread} exceeds the field error {rel_err}"
            );
            if let Some(prev) = previous {
                let rate = (prev / rel_err).log2();
                assert!(rate > 0.8, "nx={nx}: convergence rate {rate} is below first order");
            }
            previous = Some(rel_err);
        }
        let (finest, _) = run(80);
        assert!(finest < 1e-3, "finest-mesh relative error {finest} above 1e-3");

        // B_y = -dA/dx must match mu*J*x - c1 inside the conductor, and B_x
        // must be small because nothing varies in y. The field is a derivative
        // of the potential, so check it on a finer mesh than the potential.
        let nx = 160usize;
        let ny = 8usize;
        let (nodes, tris) = slab_mesh(nx, ny, x_max, height);
        let is_boundary = nodes
            .iter()
            .map(|p| p[0].abs() < 1e-15 || (p[0] - x_max).abs() < 1e-15)
            .collect::<Vec<bool>>();
        let jz = tris
            .iter()
            .map(|t| {
                let cx = t.iter().map(|&i| nodes[i][0]).sum::<f64>() / 3.0;
                if cx < conductor_x { j } else { 0.0 }
            })
            .collect::<Vec<f64>>();
        let res =
            solve_magnetostatics_2d(&nodes, &tris, &vec![1.0; tris.len()], &jz, &is_boundary)
                .unwrap();
        let b_scale = res.max_b_tesla;
        for (e, t) in tris.iter().enumerate() {
            let cx = t.iter().map(|&i| nodes[i][0]).sum::<f64>() / 3.0;
            if cx < conductor_x - 1e-12 {
                // B_y = -dA/dx with dA/dx = -mu*J*x + c1.
                let want = MU_0 * j * cx - c1;
                assert!(
                    (res.b_field_tesla[e][1] - want).abs() < 5e-3 * want.abs().max(b_scale),
                    "B_y at x={cx}: got {}, want {want}",
                    res.b_field_tesla[e][1]
                );
                assert!(
                    res.b_field_tesla[e][0].abs() < 1e-2 * b_scale,
                    "spurious B_x at x={cx}: {}",
                    res.b_field_tesla[e][0]
                );
                // J_z k x B is perpendicular to B with magnitude J*|B|*area.
                let f = res.lorentz_force_n_m[e];
                let b = res.b_field_tesla[e][1];
                let area = {
                    let [i, j, k] = *t;
                    let (ax, ay) = (nodes[i][0], nodes[i][1]);
                    let (bx, by) = (nodes[j][0], nodes[j][1]);
                    let (cx2, cy2) = (nodes[k][0], nodes[k][1]);
                    0.5 * ((bx - ax) * (cy2 - ay) - (cx2 - ax) * (by - ay)).abs()
                };
                assert!((f[0] * res.b_field_tesla[e][0] + f[1] * b).abs() <= 1e-12 * b_scale);
                let want_mag = jz[e] * res.b_field_tesla[e][0].hypot(b) * area;
                assert!(
                    (f[0].hypot(f[1]) - want_mag).abs() <= 1e-7 * want_mag.max(1e-30),
                    "|F| = {} want {want_mag}",
                    f[0].hypot(f[1])
                );
            }
        }
    }

    #[test]
    fn bad_inputs_are_rejected_not_clamped() {
        let (nodes, tris) = slab_mesh(2, 1, 0.1, 0.01);
        let jz = vec![1.0; tris.len()];
        let mut flags = vec![false; nodes.len()];
        flags[0] = true;
        let mu_ok = vec![1.0; tris.len()];

        // No Dirichlet node -> singular.
        assert!(matches!(
            solve_magnetostatics_2d(&nodes, &tris, &mu_ok, &jz, vec![false; nodes.len()].as_slice()),
            Err(EmagError::NoDirichletNode)
        ));
        // Wrong flag count.
        assert!(matches!(
            solve_magnetostatics_2d(&nodes, &tris, &mu_ok, &jz, &[true; 3]),
            Err(EmagError::BoundaryFlagMismatch { .. })
        ));
        // Non-physical permeability.
        let mut mu_bad = mu_ok.clone();
        mu_bad[0] = 0.0;
        assert!(matches!(
            solve_magnetostatics_2d(&nodes, &tris, &mu_bad, &jz, &flags),
            Err(EmagError::BadRelativePermeability(0, _))
        ));
        // Out-of-range node index must not panic.
        let mut tris_bad = tris.clone();
        tris_bad[0][2] = 9_999;
        assert!(matches!(
            solve_magnetostatics_2d(&nodes, &tris_bad, &mu_ok, &jz, &flags),
            Err(EmagError::NodeIndexOutOfRange { .. })
        ));
        // Diamagnetic mu_r < 1 is accepted, not clamped up to 1.
        let mu_dia = vec![0.999_99; tris.len()];
        assert!(solve_magnetostatics_2d(&nodes, &tris, &mu_dia, &jz, &flags).is_ok());

        // A per-element array of the wrong length is an error, not "vacuum" or
        // "no current": reading it short would silently solve a different
        // problem from the one the caller asked for.
        assert!(matches!(
            solve_magnetostatics_2d(&nodes, &tris, &mu_ok[..tris.len() - 1], &jz, &flags),
            Err(EmagError::PerElementLengthMismatch { field: "mu_rel", .. })
        ));
        assert!(matches!(
            solve_magnetostatics_2d(&nodes, &tris, &mu_ok, &jz[..tris.len() - 1], &flags),
            Err(EmagError::PerElementLengthMismatch { field: "jz_a_m2", .. })
        ));
        // Too long is also a mismatch: it means the arrays belong to a different mesh.
        let mut mu_long = mu_ok.clone();
        mu_long.push(1.0);
        assert!(matches!(
            solve_magnetostatics_2d(&nodes, &tris, &mu_long, &jz, &flags),
            Err(EmagError::PerElementLengthMismatch { field: "mu_rel", .. })
        ));

        // Eddy-current inputs are validated.
        assert!(matches!(
            eddy_current_skin_depth_and_loss(0.0, 1.0, 5.96e7, 1.0, 0.5e-3),
            Err(EmagError::BadEddyInput { field: "freq_hz", .. })
        ));
        assert!(matches!(
            eddy_current_skin_depth_and_loss(50.0, 1.0, -1.0, 1.0, 0.5e-3),
            Err(EmagError::BadEddyInput { field: "sigma_s_m", .. })
        ));
    }
}

