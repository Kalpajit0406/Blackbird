//! Phase P6.4: Electromagnetics (Maxwell-FEM) -- 2D Tri3 magnetostatics
//! (`curl(1/mu * curl A_z) = J_z`), quasi-static eddy-current skin depth,
//! Lorentz `J x B` force density, and the Maxwell stress force and torque
//! integrated over a closed contour (see [`maxwell_stress_force_torque_2d`]).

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
    #[error("{field}[{index}] is not finite: {value}")]
    NonFiniteInput {
        field: &'static str,
        index: usize,
        value: f64,
    },
    #[error("Maxwell-stress torque reference point about = ({0}, {1}) is not finite")]
    BadAboutPoint(f64, f64),
    #[error(
        "Maxwell-stress contour has zero signed area ({signed_area}) for its extent {extent}: \
         its corners are collinear or the loop is self-intersecting, so the outward normal \
         cannot be determined"
    )]
    ZeroAreaContour { signed_area: f64, extent: f64 },
    #[error("bad eddy-current input: {field} = {value} must be finite and > 0")]
    BadEddyInput { field: &'static str, value: f64 },
    #[error(
        "Maxwell-stress contour needs at least 3 corner points, got {0}; the contour is \
         closed implicitly by joining the last point to the first"
    )]
    TooFewContourPoints(usize),
    #[error("Maxwell-stress contour point {0} is not finite")]
    BadContourPoint(usize),
    #[error(
        "Maxwell-stress contour segment {0} has zero length; two consecutive corner points \
         are the same point"
    )]
    DegenerateContourSegment(usize),
    #[error(
        "Maxwell-stress contour has zero extent in both x and y (bounding box {width} x {height}): \
         there is no interior to sample, so no surface force can be integrated over it"
    )]
    DegenerateContour { width: f64, height: f64 },
    #[error(
        "Maxwell-stress contour segment {segment} sample ({x}, {y}) lies outside every mesh \
         triangle; the contour must run through the solved domain"
    )]
    ContourOutsideMesh { segment: usize, x: f64, y: f64 },
    #[error("{field} has {got} entries for {elements} elements; it must have one per element")]
    MaxwellPerElementLengthMismatch {
        field: &'static str,
        elements: usize,
        got: usize,
    },
    #[error("hex element {0} is degenerate (non-positive Jacobian at a Gauss point)")]
    DegenerateHexElement(usize),
    #[error("hex {element} references node {node} but the mesh has only {node_count} nodes")]
    HexNodeIndexOutOfRange {
        element: usize,
        node: usize,
        node_count: usize,
    },
    #[error("dirichlet_nodes has {flags} entries for {nodes} nodes")]
    DirichletFlagMismatch { nodes: usize, flags: usize },
    #[error("dirichlet value array has {got} entries for {nodes} nodes")]
    DirichletValueMismatch { nodes: usize, got: usize },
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
    // A non-finite node coordinate or current density used to reach the
    // assembly, produce a NaN matrix and be reported as `SingularSystem`
    // ("the assembled system is singular"), which names the wrong cause.
    for (i, p) in nodes.iter().enumerate() {
        for (c, &v) in p.iter().enumerate() {
            if !v.is_finite() {
                return Err(EmagError::NonFiniteInput {
                    field: if c == 0 { "nodes x" } else { "nodes y" },
                    index: i,
                    value: v,
                });
            }
        }
    }
    for (e, &jz) in jz_a_m2.iter().enumerate() {
        if !jz.is_finite() {
            return Err(EmagError::NonFiniteInput {
                field: "jz_a_m2",
                index: e,
                value: jz,
            });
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
        // Degeneracy is a *relative* property: the threshold is a fraction of the
        // element's own edge length squared, so it means "two vertices coincide or
        // three are collinear to double precision" at any scale. The old absolute
        // `area < 1e-16` called a perfectly valid 10 nm element (area 1e-16 m^2) a
        // degenerate one, so a micro-scale device could not be meshed at all, while
        // a sliver on a metre-scale mesh (area 1e-10) passed.
        let edge_sq = (xj - xi) * (xj - xi)
            + (yj - yi) * (yj - yi)
            + (xk - xj) * (xk - xj)
            + (yk - yj) * (yk - yj)
            + (xi - xk) * (xi - xk)
            + (yi - yk) * (yi - yk);
        if area <= DEGENERATE_AREA_RELATIVE * edge_sq {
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

/// Net electromagnetic force and out-of-plane torque from the Maxwell stress
/// tensor, per unit out-of-plane length.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MaxwellForceTorque {
    /// Force on the enclosed body [N/m].
    pub force_n_m: [f64; 2],
    /// Out-of-plane torque about the requested point [N m / m].
    pub torque_nm_per_m: f64,
}

/// A triangle is degenerate when its area is below this fraction of its summed
/// squared edge lengths.
///
/// `area / sum(edge^2)` is `sin(theta) / 4` for the worst vertex, so doubling
/// precision runs out at about `1e-16`; `1e-12` is four decades above round-off
/// and still far below any element a mesh generator will emit on purpose. Being
/// relative, it holds for a nanometre-scale device and a metre-scale machine
/// alike -- unlike the absolute `1e-16 m^2` it replaces.
const DEGENERATE_AREA_RELATIVE: f64 = 1.0e-12;

/// Barycentric containment test used to sample the field on the contour.
fn find_element(nodes: &[[f64; 2]], tris: &[[usize; 3]], p: [f64; 2]) -> Option<usize> {
    for (e, t) in tris.iter().enumerate() {
        let [i, j, k] = *t;
        let (x1, y1) = (nodes[i][0], nodes[i][1]);
        let (x2, y2) = (nodes[j][0], nodes[j][1]);
        let (x3, y3) = (nodes[k][0], nodes[k][1]);
        // `det` is twice the signed area, so the same relative test as the
        // assembly loop: an element that cannot carry barycentric coordinates is
        // skipped, a small but well-shaped one is not.
        let det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3);
        let edge_sq = (x2 - x1) * (x2 - x1)
            + (y2 - y1) * (y2 - y1)
            + (x3 - x2) * (x3 - x2)
            + (y3 - y2) * (y3 - y2)
            + (x1 - x3) * (x1 - x3)
            + (y1 - y3) * (y1 - y3);
        if det.abs() <= 2.0 * DEGENERATE_AREA_RELATIVE * edge_sq {
            continue;
        }
        let l1 = ((y2 - y3) * (p[0] - x3) + (x3 - x2) * (p[1] - y3)) / det;
        let l2 = ((y3 - y1) * (p[0] - x3) + (x1 - x3) * (p[1] - y3)) / det;
        let l3 = 1.0 - l1 - l2;
        if l1 >= 0.0 && l2 >= 0.0 && l3 >= 0.0 {
            return Some(e);
        }
    }
    None
}

/// Integrates the Maxwell stress tensor `T = (1/mu)(B B^T - |B|^2 I / 2)` over a
/// closed contour that encloses the body, giving the net force and the torque
/// about `about`.
///
/// The contour is a list of corner points joined in order, with the last point
/// joined back to the first; either winding is accepted, because the outward
/// normal is derived from the contour's own signed area. `mu_rel[e]` and
/// `b_field_tesla[e]` are the per-element values [`solve_magnetostatics_2d`]
/// returned. The field is sampled on the **inner** face of each segment, so a
/// contour may sit exactly on a mesh edge instead of landing on an ambiguous
/// point where the element lookup would depend on triangle order.
///
/// A contour that leaves the solved domain is refused, naming the segment: a
/// stress integral that silently skipped a segment would report a force from
/// part of the boundary, which is not a force on the body.
///
/// This is the quantity a rotor cross-section needs. `B = curl(A_z k)` gives
/// `B_x = dA_z/dy`, `B_y = -dA_z/dx`, and the out-of-plane torque is the
/// contour integral of `(r - r_about) x (T n) dl`.
pub fn maxwell_stress_force_torque_2d(
    nodes: &[[f64; 2]],
    tris: &[[usize; 3]],
    mu_rel: &[f64],
    b_field_tesla: &[[f64; 2]],
    contour: &[[f64; 2]],
    about: [f64; 2],
) -> Result<MaxwellForceTorque, EmagError> {
    if contour.len() < 3 {
        return Err(EmagError::TooFewContourPoints(contour.len()));
    }
    if mu_rel.len() != tris.len() {
        return Err(EmagError::MaxwellPerElementLengthMismatch {
            field: "mu_rel",
            elements: tris.len(),
            got: mu_rel.len(),
        });
    }
    if b_field_tesla.len() != tris.len() {
        return Err(EmagError::MaxwellPerElementLengthMismatch {
            field: "b_field_tesla",
            elements: tris.len(),
            got: b_field_tesla.len(),
        });
    }
    if !(about[0].is_finite() && about[1].is_finite()) {
        return Err(EmagError::BadAboutPoint(about[0], about[1]));
    }
    // `find_element` indexes `nodes` with the triangle's node ids, so an
    // out-of-range id used to panic inside the contour integration; refuse it
    // with the same named error the 2D solver returns.
    for (e, t) in tris.iter().enumerate() {
        for &nd in t {
            if nd >= nodes.len() {
                return Err(EmagError::NodeIndexOutOfRange {
                    element: e,
                    node: nd,
                    node_count: nodes.len(),
                });
            }
        }
    }
    for (i, p) in nodes.iter().enumerate() {
        for (c, &v) in p.iter().enumerate() {
            if !v.is_finite() {
                return Err(EmagError::NonFiniteInput {
                    field: if c == 0 { "nodes x" } else { "nodes y" },
                    index: i,
                    value: v,
                });
            }
        }
    }
    for (e, &mu_r) in mu_rel.iter().enumerate() {
        if !(mu_r.is_finite() && mu_r > 0.0) {
            return Err(EmagError::BadRelativePermeability(e, mu_r));
        }
    }
    for (e, &[bx, by]) in b_field_tesla.iter().enumerate() {
        if !(bx.is_finite() && by.is_finite()) {
            return Err(EmagError::NonFiniteInput {
                field: "b_field_tesla",
                index: e,
                value: if !bx.is_finite() { bx } else { by },
            });
        }
    }
    for (i, p) in contour.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite()) {
            return Err(EmagError::BadContourPoint(i));
        }
    }

    // Characteristic length of the contour, for the inward nudge and for the
    // relative zero-area test.
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in contour {
        lo[0] = lo[0].min(p[0]);
        lo[1] = lo[1].min(p[1]);
        hi[0] = hi[0].max(p[0]);
        hi[1] = hi[1].max(p[1]);
    }
    let extent = (hi[0] - lo[0]).max(hi[1] - lo[1]);
    // The nudge moves the sample point just inside the contour. It must scale
    // with the contour: the old `(extent * 1e-7).max(1e-12)` dropped a 1e-12 m
    // absolute offset on a contour 1e-20 m across, which put the sample point
    // *outside* the loop and flipped the sign of the integrated force.
    if !extent.is_finite() || extent <= 0.0 {
        return Err(EmagError::DegenerateContour {
            width: hi[0] - lo[0],
            height: hi[1] - lo[1],
        });
    }

    // Signed area picks the winding so the caller does not have to. A contour
    // whose area is zero to round-off (collinear corners, or a self-
    // intersecting bowtie) has no defined winding: picking a sign anyway
    // integrated a force from an arbitrary normal.
    let mut signed_area = 0.0_f64;
    for s in 0..contour.len() {
        let a = contour[s];
        let b = contour[(s + 1) % contour.len()];
        signed_area += a[0] * b[1] - b[0] * a[1];
    }
    if signed_area.abs() <= 1e-12 * extent * extent {
        return Err(EmagError::ZeroAreaContour { signed_area, extent });
    }
    let winding = if signed_area >= 0.0 { 1.0 } else { -1.0 };
    let nudge = extent * 1e-7;

    let mut force = [0.0_f64; 2];
    let mut torque = 0.0_f64;
    let m = contour.len();
    for s in 0..m {
        let p1 = contour[s];
        let p2 = contour[(s + 1) % m];
        let d = [p2[0] - p1[0], p2[1] - p1[1]];
        let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
        if !len.is_finite() || len <= 0.0 {
            return Err(EmagError::DegenerateContourSegment(s));
        }
        // For a counter-clockwise contour `(dy, -dx)/len` points outward.
        let nrm = [winding * d[1] / len, -winding * d[0] / len];
        let mid = [(p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5];
        let sample = [mid[0] - nrm[0] * nudge, mid[1] - nrm[1] * nudge];
        let e = find_element(nodes, tris, sample).ok_or(EmagError::ContourOutsideMesh {
            segment: s,
            x: sample[0],
            y: sample[1],
        })?;
        let mu = MU_0 * mu_rel[e];
        let [bx, by] = b_field_tesla[e];
        let b2 = bx * bx + by * by;
        let txx = (bx * bx - 0.5 * b2) / mu;
        let txy = bx * by / mu;
        let tyy = (by * by - 0.5 * b2) / mu;
        let tx = txx * nrm[0] + txy * nrm[1];
        let ty = txy * nrm[0] + tyy * nrm[1];
        force[0] += tx * len;
        force[1] += ty * len;
        let rx = mid[0] - about[0];
        let ry = mid[1] - about[1];
        torque += (rx * ty - ry * tx) * len;
    }
    Ok(MaxwellForceTorque {
        force_n_m: force,
        torque_nm_per_m: torque,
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

/// Result of the 3D scalar-potential magnetostatic solve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Emag3dResult {
    /// Magnetic scalar potential `Phi` [A] per node (`H = -grad Phi`).
    pub phi_a: Vec<f64>,
    /// Magnetic field strength `H` [A/m] per element (centroid value).
    pub h_field_a_m: Vec<[f64; 3]>,
    /// Flux density `B = mu H` [T] per element (centroid value).
    pub b_field_tesla: Vec<[f64; 3]>,
    pub stored_energy_j: f64,
    pub max_b_tesla: f64,
}

/// Hex8 node signs in reference coordinates (xi, eta, zeta in {-1, +1}).
const HEX_SIGNS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

fn hex_shape_grad_ref(s: [f64; 3], i: usize) -> [f64; 3] {
    let (xi, eta, zeta) = (s[0], s[1], s[2]);
    let sg = HEX_SIGNS[i];
    let (a, b, c) = (sg[0], sg[1], sg[2]);
    [
        0.125 * a * (1.0 + b * eta) * (1.0 + c * zeta),
        0.125 * b * (1.0 + a * xi) * (1.0 + c * zeta),
        0.125 * c * (1.0 + a * xi) * (1.0 + b * eta),
    ]
}

/// Solves 3D magnetostatics `-div(mu grad Phi) = rho_m` on a hex8 mesh, with
/// `H = -grad Phi` and `B = mu H`. `dirichlet_nodes[i]` nodes are held at
/// `dirichlet_values[i]` [A]; all other faces are natural (zero normal flux).
/// `rho_m[e]` is the element magnetic-charge density [A/m^2] on the right-hand
/// side. Stiffness uses 2x2x2 Gauss quadrature, exact for parallelepipeds.
pub fn solve_magnetostatics_3d_scalar(
    nodes: &[[f64; 3]],
    hexes: &[[usize; 8]],
    mu_rel: &[f64],
    rho_m_a_m2: &[f64],
    dirichlet_nodes: &[bool],
    dirichlet_values: &[f64],
) -> Result<Emag3dResult, EmagError> {
    let n = nodes.len();
    if n == 0 || hexes.is_empty() {
        return Err(EmagError::EmptyMesh);
    }
    if dirichlet_nodes.len() != n {
        return Err(EmagError::DirichletFlagMismatch { nodes: n, flags: dirichlet_nodes.len() });
    }
    if dirichlet_values.len() != n {
        return Err(EmagError::DirichletValueMismatch { nodes: n, got: dirichlet_values.len() });
    }
    if !dirichlet_nodes.iter().any(|&b| b) {
        return Err(EmagError::NoDirichletNode);
    }
    if mu_rel.len() != hexes.len() {
        return Err(EmagError::PerElementLengthMismatch {
            field: "mu_rel",
            elements: hexes.len(),
            got: mu_rel.len(),
        });
    }
    if rho_m_a_m2.len() != hexes.len() {
        return Err(EmagError::PerElementLengthMismatch {
            field: "rho_m_a_m2",
            elements: hexes.len(),
            got: rho_m_a_m2.len(),
        });
    }
    for (i, p) in nodes.iter().enumerate() {
        for (c, &v) in p.iter().enumerate() {
            if !v.is_finite() {
                return Err(EmagError::NonFiniteInput {
                    field: match c {
                        0 => "nodes x",
                        1 => "nodes y",
                        _ => "nodes z",
                    },
                    index: i,
                    value: v,
                });
            }
        }
    }
    for (e, h) in hexes.iter().enumerate() {
        for &nd in h {
            if nd >= n {
                return Err(EmagError::HexNodeIndexOutOfRange {
                    element: e,
                    node: nd,
                    node_count: n,
                });
            }
        }
        let mu_r = mu_rel[e];
        if !(mu_r.is_finite() && mu_r > 0.0) {
            return Err(EmagError::BadRelativePermeability(e, mu_r));
        }
        if !rho_m_a_m2[e].is_finite() {
            return Err(EmagError::BadEddyInput { field: "rho_m_a_m2", value: rho_m_a_m2[e] });
        }
    }
    for (i, &d) in dirichlet_nodes.iter().enumerate() {
        if d && !dirichlet_values[i].is_finite() {
            return Err(EmagError::BadEddyInput { field: "dirichlet_values", value: dirichlet_values[i] });
        }
    }

    let g = 1.0 / 3.0_f64.sqrt();
    let gauss_pts: [[f64; 3]; 8] = [
        [-g, -g, -g], [g, -g, -g], [g, g, -g], [-g, g, -g],
        [-g, -g, g], [g, -g, g], [g, g, g], [-g, g, g],
    ];

    // Element stiffness builder: returns ((grad N)^T (grad N) detJ summed, detJ summed).
    let element_stiffness = |e: usize, mu: f64| -> Result<(Mat<f64>, f64), EmagError> {
        let h = hexes[e];
        let mut ke = Mat::<f64>::zeros(8, 8);
        let mut vol = 0.0_f64;
        for gp in gauss_pts {
            // Jacobian J = dx/dxi.
            let mut jac = [[0.0_f64; 3]; 3];
            let mut grads_ref = [[0.0_f64; 3]; 8];
            for i in 0..8 {
                grads_ref[i] = hex_shape_grad_ref(gp, i);
                let p = nodes[h[i]];
                for r in 0..3 {
                    for cdir in 0..3 {
                        jac[r][cdir] += grads_ref[i][cdir] * p[r];
                    }
                }
            }
            let det = jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
                - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
                + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
            if !det.is_finite() || det <= 0.0 {
                return Err(EmagError::DegenerateHexElement(e));
            }
            vol += det;
            // Inverse Jacobian (adjugate / det).
            let inv = [
                [
                    (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1]) / det,
                    (jac[0][2] * jac[2][1] - jac[0][1] * jac[2][2]) / det,
                    (jac[0][1] * jac[1][2] - jac[0][2] * jac[1][1]) / det,
                ],
                [
                    (jac[1][2] * jac[2][0] - jac[1][0] * jac[2][2]) / det,
                    (jac[0][0] * jac[2][2] - jac[0][2] * jac[2][0]) / det,
                    (jac[0][2] * jac[1][0] - jac[0][0] * jac[1][2]) / det,
                ],
                [
                    (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]) / det,
                    (jac[0][1] * jac[2][0] - jac[0][0] * jac[2][1]) / det,
                    (jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]) / det,
                ],
            ];
            // grad_x N = invJ^T grad_xi N (row r of invJ dotted with ref grad).
            let mut grads = [[0.0_f64; 3]; 8];
            for i in 0..8 {
                for r in 0..3 {
                    grads[i][r] = inv[0][r] * grads_ref[i][0]
                        + inv[1][r] * grads_ref[i][1]
                        + inv[2][r] * grads_ref[i][2];
                }
            }
            for a in 0..8 {
                for b in 0..8 {
                    ke[(a, b)] += mu
                        * (grads[a][0] * grads[b][0] + grads[a][1] * grads[b][1] + grads[a][2] * grads[b][2])
                        * det;
                }
            }
        }
        Ok((ke, vol))
    };

    let mut free_index = vec![usize::MAX; n];
    let mut free_nodes = Vec::new();
    for (nid, &is_d) in dirichlet_nodes.iter().enumerate() {
        if !is_d {
            free_index[nid] = free_nodes.len();
            free_nodes.push(nid);
        }
    }
    let nf = free_nodes.len();
    let mut k_mat = Mat::<f64>::zeros(nf, nf);
    let mut rhs = Mat::<f64>::zeros(nf, 1);
    let mut volumes = vec![0.0_f64; hexes.len()];

    for e in 0..hexes.len() {
        let mu = MU_0 * mu_rel[e];
        let (ke, vol) = element_stiffness(e, mu)?;
        volumes[e] = vol;
        let h = hexes[e];
        for a in 0..8 {
            // Consistent load from rho_m (constant per element): rho * V/8 each node.
            let fa = rho_m_a_m2[e] * vol / 8.0;
            if let Some(rr) = reduced(&free_index, h[a]) {
                rhs[(rr, 0)] += fa;
            }
            for b in 0..8 {
                let val = ke[(a, b)];
                match (reduced(&free_index, h[a]), reduced(&free_index, h[b])) {
                    (Some(rr), Some(cc)) => k_mat[(rr, cc)] += val,
                    // Dirichlet column: move K * Phi_D to the right-hand side.
                    (Some(rr), None) => rhs[(rr, 0)] -= val * dirichlet_values[h[b]],
                    _ => {}
                }
            }
        }
    }

    let mut phi = dirichlet_values.to_vec();
    if nf > 0 {
        let sol = PartialPivLu::new(k_mat.as_ref()).solve(&rhs);
        for (r, &nid) in free_nodes.iter().enumerate() {
            phi[nid] = sol[(r, 0)];
        }
    }
    if phi.iter().any(|v| !v.is_finite()) {
        return Err(EmagError::SingularSystem);
    }

    // Centroid fields: grad Phi at xi=eta=zeta=0.
    let mut h_field = Vec::with_capacity(hexes.len());
    let mut b_field = Vec::with_capacity(hexes.len());
    let mut energy = 0.0_f64;
    let mut max_b = 0.0_f64;
    for e in 0..hexes.len() {
        let h = hexes[e];
        let mut jac = [[0.0_f64; 3]; 3];
        let mut grads_ref = [[0.0_f64; 3]; 8];
        for i in 0..8 {
            grads_ref[i] = hex_shape_grad_ref([0.0, 0.0, 0.0], i);
            let p = nodes[h[i]];
            for r in 0..3 {
                for cdir in 0..3 {
                    jac[r][cdir] += grads_ref[i][cdir] * p[r];
                }
            }
        }
        let det = jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
            - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
            + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
        if !det.is_finite() || det <= 0.0 {
            return Err(EmagError::DegenerateHexElement(e));
        }
        let inv = [
            [
                (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1]) / det,
                (jac[0][2] * jac[2][1] - jac[0][1] * jac[2][2]) / det,
                (jac[0][1] * jac[1][2] - jac[0][2] * jac[1][1]) / det,
            ],
            [
                (jac[1][2] * jac[2][0] - jac[1][0] * jac[2][2]) / det,
                (jac[0][0] * jac[2][2] - jac[0][2] * jac[2][0]) / det,
                (jac[0][2] * jac[1][0] - jac[0][0] * jac[1][2]) / det,
            ],
            [
                (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]) / det,
                (jac[0][1] * jac[2][0] - jac[0][0] * jac[2][1]) / det,
                (jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]) / det,
            ],
        ];
        let mut grad_phi = [0.0_f64; 3];
        for i in 0..8 {
            let mut gx = [0.0_f64; 3];
            for r in 0..3 {
                gx[r] = inv[0][r] * grads_ref[i][0]
                    + inv[1][r] * grads_ref[i][1]
                    + inv[2][r] * grads_ref[i][2];
            }
            for r in 0..3 {
                grad_phi[r] += gx[r] * phi[h[i]];
            }
        }
        // H = -grad Phi, B = mu H (element-constant mu).
        let mu = MU_0 * mu_rel[e];
        let hv = [-grad_phi[0], -grad_phi[1], -grad_phi[2]];
        let bv = [mu * hv[0], mu * hv[1], mu * hv[2]];
        let b2 = bv[0] * bv[0] + bv[1] * bv[1] + bv[2] * bv[2];
        max_b = max_b.max(b2.sqrt());
        energy += 0.5 * (b2 / mu) * volumes[e];
        h_field.push(hv);
        b_field.push(bv);
    }

    Ok(Emag3dResult {
        phi_a: phi,
        h_field_a_m: h_field,
        b_field_tesla: b_field,
        stored_energy_j: energy,
        max_b_tesla: max_b,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magnetostatics_3d_matches_the_two_layer_slab() {
        let xs = [0.0_f64, 0.4, 1.0];
        let mut nodes: Vec<[f64; 3]> = Vec::new();
        let node_id = |ix: usize, iy: usize, iz: usize| (ix * 2 + iy) * 2 + iz;
        for &x in &xs {
            for iy in 0..2 {
                for iz in 0..2 {
                    nodes.push([x, 0.1 * iy as f64, 0.1 * iz as f64]);
                }
            }
        }
        let mut hexes: Vec<[usize; 8]> = Vec::new();
        for ix in 0..2 {
            let mut h = [0usize; 8];
            for i in 0..8 {
                let sg = HEX_SIGNS[i];
                let (dx, dy, dz) = (sg[0], sg[1], sg[2]);
                h[i] = node_id(ix + (dx > 0.0) as usize, (dy > 0.0) as usize, (dz > 0.0) as usize);
            }
            hexes.push(h);
        }
        let n = nodes.len();
        let mut is_d = vec![false; n];
        let mut dval = vec![0.0_f64; n];
        for nid in 0..n {
            if nodes[nid][0] == 0.0 {
                is_d[nid] = true;
            } else if nodes[nid][0] == 1.0 {
                is_d[nid] = true;
                dval[nid] = 1.0;
            }
        }
        let rho = [0.0_f64, 0.0];
        let res = solve_magnetostatics_3d_scalar(&nodes, &hexes, &[1.0, 4.0], &rho, &is_d, &dval).unwrap();
        let q = 1.0 / (0.4_f64 + 0.6 / 4.0);
        let phi_if_exact = q * 0.4;
        // H = -grad Phi and Phi rises with x, so B_x = -mu0 q (negative).
        let b_exact = -MU_0 * q;
        for (nid, node) in nodes.iter().enumerate() {
            if node[0] == 0.4 {
                assert!((res.phi_a[nid] - phi_if_exact).abs() < 1e-9, "interface Phi {} vs exact {}", res.phi_a[nid], phi_if_exact);
            }
        }
        for e in 0..2 {
            assert!((res.b_field_tesla[e][0] - b_exact).abs() / b_exact < 1e-9, "element {e} Bx {} vs exact {}", res.b_field_tesla[e][0], b_exact);
            assert!(res.b_field_tesla[e][1].abs() < 1e-12 && res.b_field_tesla[e][2].abs() < 1e-12);
        }
        let e_exact = 0.5 * b_exact * b_exact / MU_0 * (0.4_f64 + 0.6 / 4.0) * 0.01;
        assert!((res.stored_energy_j - e_exact).abs() / e_exact < 1e-9, "energy {} vs {}", res.stored_energy_j, e_exact);
        let res1 = solve_magnetostatics_3d_scalar(&nodes, &hexes, &[1.0, 1.0], &rho, &is_d, &dval).unwrap();
        for (nid, node) in nodes.iter().enumerate() {
            assert!((res1.phi_a[nid] - node[0]).abs() < 1e-12, "node {nid} Phi {}", res1.phi_a[nid]);
        }
    }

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

    /// A two-rectangle mesh over `[-1, 1]^2` split at `x = split`, four
    /// triangles, so a contour can sample one side without hitting the split at
    /// a corner where the lookup would depend on triangle order.
    fn two_band_mesh(split: f64) -> (Vec<[f64; 2]>, Vec<[usize; 3]>) {
        let nodes = vec![
            [-1.0, -1.0],
            [split, -1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
            [split, 1.0],
            [1.0, 1.0],
        ];
        let tris = vec![[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]];
        (nodes, tris)
    }

    #[test]
    fn maxwell_stress_force_and_torque_integrate_the_tensor() {
        // The module header claimed a "Maxwell stress tensor torque" while no
        // such function existed. These checks tie the implementation to the
        // tensor arithmetic, because the integral is the part that can be wrong
        // in a way that still returns a plausible number.
        let (nodes, tris) = two_band_mesh(0.25);
        let mu = vec![1.0; tris.len()];
        // Right band carries B = x_hat, left band carries no field.
        let b = vec![[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]];
        let contour = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];

        // Only the right edge sits in the field. Its outward normal is +x, so
        // the traction is (B^2 / 2mu, 0) and the edge is 2 long.
        let ft = maxwell_stress_force_torque_2d(
            &nodes,
            &tris,
            &mu,
            &b,
            &contour,
            [0.0, 0.0],
        )
        .expect("contour inside the mesh");
        let expected = 1.0 / MU_0;
        assert!(
            (ft.force_n_m[0] - expected).abs() < 1e-18 + 1e-9 * expected,
            "force on the right edge must be B^2/(2 mu) * 2 = 1/mu: {}",
            ft.force_n_m[0]
        );
        assert!(ft.force_n_m[1].abs() < 1e-18);
        // About the origin the right edge is at y = 0, so the lever arm in x
        // does not produce a torque from an x-directed force.
        assert!(ft.torque_nm_per_m.abs() < 1e-18);

        // Taken about (0, 1), the same force has a lever arm of -1 in y:
        // M = (rx * ty - ry * tx) * len = (0 - (-1) * (1/(2mu))) * 2 = 1/mu.
        let ft = maxwell_stress_force_torque_2d(
            &nodes,
            &tris,
            &mu,
            &b,
            &contour,
            [0.0, 1.0],
        )
        .expect("contour inside the mesh");
        assert!(
            (ft.torque_nm_per_m - expected).abs() < 1e-18 + 1e-9 * expected,
            "torque about (0, 1) must be 1/mu: {}",
            ft.torque_nm_per_m
        );

        // Either winding must give the same answer: a clockwise contour is not
        // a different physical situation.
        let mut clockwise = contour;
        clockwise.reverse();
        let ft_cw = maxwell_stress_force_torque_2d(
            &nodes,
            &tris,
            &mu,
            &b,
            &clockwise,
            [0.0, 0.0],
        )
        .expect("clockwise contour inside the mesh");
        assert!(
            (ft_cw.force_n_m[0] - expected).abs() < 1e-18 + 1e-9 * expected,
            "a clockwise contour must give the same force: {}",
            ft_cw.force_n_m[0]
        );

        // A uniform field over a closed contour presses equally on all four
        // sides, so the net force and torque vanish. This is the closure check:
        // a sign error in one normal would leave a residue here.
        let uniform = vec![[1.0, 0.0]; tris.len()];
        let ft = maxwell_stress_force_torque_2d(
            &nodes,
            &tris,
            &mu,
            &uniform,
            &contour,
            [0.37, -0.11],
        )
        .expect("uniform field");
        assert!(
            ft.force_n_m[0].abs() < 1e-9 && ft.force_n_m[1].abs() < 1e-9,
            "a uniform field gives no net force: {:?}",
            ft.force_n_m
        );
        assert!(
            ft.torque_nm_per_m.abs() < 1e-9,
            "a uniform field gives no net torque: {}",
            ft.torque_nm_per_m
        );
    }

    #[test]
    fn maxwell_stress_refuses_a_contour_it_cannot_integrate() {
        // A stress integral that dropped a segment it could not sample would
        // report the force on part of the boundary, which is not a force on the
        // body. Each of these is refused with the segment or point named.
        let (nodes, tris) = two_band_mesh(0.25);
        let mu = vec![1.0; tris.len()];
        let b = vec![[1.0, 0.0]; tris.len()];

        // A contour that leaves the solved domain.
        let outside = [[10.0, 10.0], [11.0, 10.0], [11.0, 11.0]];
        let err = maxwell_stress_force_torque_2d(&nodes, &tris, &mu, &b, &outside, [0.0, 0.0])
            .unwrap_err();
        assert!(
            matches!(err, EmagError::ContourOutsideMesh { segment: 0, .. }),
            "{err}"
        );
        assert!(err.to_string().contains("outside"), "{err}");

        // Fewer than three corners is not a contour.
        let err =
            maxwell_stress_force_torque_2d(&nodes, &tris, &mu, &b, &[[-1.0, -1.0], [1.0, 1.0]], [0.0, 0.0])
                .unwrap_err();
        assert!(matches!(err, EmagError::TooFewContourPoints(2)), "{err}");

        // A repeated corner has no segment to integrate over.
        let degenerate = [
            [-1.0, -1.0],
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
        ];
        let err =
            maxwell_stress_force_torque_2d(&nodes, &tris, &mu, &b, &degenerate, [0.0, 0.0])
                .unwrap_err();
        assert!(
            matches!(err, EmagError::DegenerateContourSegment(0)),
            "{err}"
        );

        // A non-finite corner is refused by index, not treated as zero.
        let bad = [[-1.0, -1.0], [f64::NAN, -1.0], [1.0, 1.0]];
        let err = maxwell_stress_force_torque_2d(&nodes, &tris, &mu, &b, &bad, [0.0, 0.0])
            .unwrap_err();
        assert!(matches!(err, EmagError::BadContourPoint(1)), "{err}");

        // A contour with no extent has no interior to sample. The old
        // `(extent * 1e-7).max(1e-12)` would have nudged the sample point
        // outside a contour smaller than 1e-5 m and flipped the force sign.
        let point_contour = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]];
        let err =
            maxwell_stress_force_torque_2d(&nodes, &tris, &mu, &b, &point_contour, [0.0, 0.0])
                .unwrap_err();
        assert!(
            matches!(err, EmagError::DegenerateContour { .. }),
            "{err}"
        );
        assert!(err.to_string().contains("zero extent"), "{err}");

        // The per-element arrays must match the mesh, as in the solver.
        let square = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let err = maxwell_stress_force_torque_2d(
            &nodes,
            &tris,
            &mu[..2],
            &b,
            &square,
            [0.0, 0.0],
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                EmagError::MaxwellPerElementLengthMismatch { field: "mu_rel", .. }
            ),
            "{err}"
        );
        let err =
            maxwell_stress_force_torque_2d(&nodes, &tris, &mu, &b[..2], &square, [0.0, 0.0])
                .unwrap_err();
        assert!(
            matches!(
                err,
                EmagError::MaxwellPerElementLengthMismatch {
                    field: "b_field_tesla",
                    ..
                }
            ),
            "{err}"
        );
    }

    #[test]
    fn slab_stress_force_matches_the_solved_field_direction() {
        // A solve whose field is genuinely one-directional: the slab gate above
        // has B = (0, B_y) everywhere (`A` varies in x only). `J x B` with
        // `J = J_z k` and `B = B_y j` is `-J_z B_y i`, so the force on the
        // conductor is in x and has no y component. The contour below encloses
        // part of the current-carrying slab, and the stress integral must agree
        // with that direction.
        let (x_max, height, conductor_x) = (0.20_f64, 0.01_f64, 0.06_f64);
        let (nodes, tris) = slab_mesh(20, 1, x_max, height);
        let mu = vec![1.0; tris.len()];
        let jz = tris
            .iter()
            .map(|t| {
                let cx = t.iter().map(|&i| nodes[i][0]).sum::<f64>() / 3.0;
                if cx < conductor_x {
                    1.0e6
                } else {
                    0.0
                }
            })
            .collect::<Vec<f64>>();
        let flags = nodes
            .iter()
            .map(|p| p[0].abs() < 1e-15 || (p[0] - x_max).abs() < 1e-15)
            .collect::<Vec<bool>>();
        let solved = solve_magnetostatics_2d(&nodes, &tris, &mu, &jz, &flags).unwrap();

        // A thin contour just inside the domain's Dirichlet walls, spanning the
        // conductor. It never touches a domain edge, so every sample lands in a
        // triangle rather than on the boundary.
        let inset = 0.002_f64;
        let contour = [
            [inset, inset],
            [conductor_x - inset, inset],
            [conductor_x - inset, height - inset],
            [inset, height - inset],
        ];
        let ft = maxwell_stress_force_torque_2d(
            &nodes,
            &tris,
            &mu,
            &solved.b_field_tesla,
            &contour,
            [conductor_x * 0.5, height * 0.5],
        )
        .expect("contour inside the solved slab");

        // The field has no x component, so no force can appear in y. The 1e-2
        // band below is the discretisation level: a Tri3 solution on one element
        // row carries a small transverse B, and the measured y/x ratio here is
        // about 0.24%.
        assert!(
            ft.force_n_m[1].abs() < 1e-2 * ft.force_n_m[0].abs().max(1.0),
            "a y-directed field can only push in x: {:?}",
            ft.force_n_m
        );
        // The conductor sits near the left Dirichlet wall, so the wall's
        // reaction is not symmetric and the net x force is not zero. A zero
        // here would mean the integral missed the field entirely.
        assert!(
            ft.force_n_m[0].abs() > 1.0,
            "the enclosed slab must feel its field: {:?}",
            ft.force_n_m
        );
        // The field is y-independent, so the top and bottom faces contribute
        // equally and the net torque about the contour's centre cancels.
        assert!(
            ft.torque_nm_per_m.abs() < 1e-2 * ft.force_n_m[0].abs().max(1.0),
            "a y-independent field over a contour centred on the slab gives no torque: {}",
            ft.torque_nm_per_m
        );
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

