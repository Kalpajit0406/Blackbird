//! Structural finite element formulations:
//! - `Bar2` (3D axial truss, 3 DOF/node)
//! - `Beam2` (3D Euler-Bernoulli beam, 6 DOF/node: axial + bending + torsion)
//! - `Tri3` (3D triangular shell: CST membrane + plate bending, 6 DOF/node)
//! - `Tet4` (4-node linear tetrahedron, 3 DOF/node)
//! - `Hex8` (8-node isoparametric hexahedron with 2x2x2 Gauss integration, 3 DOF/node)

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ElementError {
    #[error("degenerate element length/volume: {0}")]
    DegenerateGeometry(String),
    #[error("invalid section/thickness property: {0}")]
    InvalidProperty(String),
}

pub type Bar2Stiffness = ([[f64; 6]; 6], f64, [f64; 3]);
pub type Beam2Stiffness = ([[f64; 12]; 12], f64, [[f64; 3]; 3]);
pub type Tet4Stiffness = ([[f64; 12]; 12], [[f64; 12]; 6], f64);

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BeamSection {
    pub area_m2: f64,
    pub iy_m4: f64,
    pub iz_m4: f64,
    pub j_m4: f64,
    pub cy_m: f64,
    pub cz_m: f64,
}

impl BeamSection {
    /// Every field must be finite and positive. `area_m2`/`iy_m4`/`iz_m4`/
    /// `j_m4` enter the stiffness; `cy_m`/`cz_m` are the extreme-fibre
    /// distances stress recovery multiplies curvature by, so a negative
    /// `cz_m` used to pass every check and silently shrink the reported
    /// peak stress (measured: 10.8 MPa reported for a 12.0 MPa cantilever).
    pub fn validate(&self) -> Result<(), ElementError> {
        for (field, value) in [
            ("area_m2", self.area_m2),
            ("iy_m4", self.iy_m4),
            ("iz_m4", self.iz_m4),
            ("j_m4", self.j_m4),
            ("cy_m", self.cy_m),
            ("cz_m", self.cz_m),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(ElementError::InvalidProperty(format!(
                    "beam section {field} must be finite and positive, got {value}"
                )));
            }
        }
        Ok(())
    }

    pub fn rectangular(width_y_m: f64, height_z_m: f64) -> Self {
        let area_m2 = width_y_m * height_z_m;
        let iy_m4 = width_y_m * height_z_m.powi(3) / 12.0;
        let iz_m4 = height_z_m * width_y_m.powi(3) / 12.0;
        let a = width_y_m.max(height_z_m);
        let b = width_y_m.min(height_z_m);
        let j_m4 = a * b.powi(3) * (1.0 / 3.0 - 0.21 * (b / a) * (1.0 - b.powi(4) / (12.0 * a.powi(4))));
        Self {
            area_m2,
            iy_m4,
            iz_m4,
            j_m4,
            cy_m: 0.5 * width_y_m,
            cz_m: 0.5 * height_z_m,
        }
    }
}

/// Computes the 6x6 global stiffness matrix for a 3D axial bar (`Bar2`)
/// and returns `(ke, length, direction_cosines)`.
pub fn bar2_stiffness_3d(
    p0: [f64; 3],
    p1: [f64; 3],
    e_pa: f64,
    area_m2: f64,
) -> Result<Bar2Stiffness, ElementError> {
    if !area_m2.is_finite() || area_m2 <= 0.0 {
        return Err(ElementError::InvalidProperty(format!(
            "bar area_m2 must be positive, got {area_m2}"
        )));
    }
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let dz = p1[2] - p0[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if !len.is_finite() || len <= 1e-12 {
        return Err(ElementError::DegenerateGeometry(format!(
            "bar length too small ({len})"
        )));
    }
    let l = dx / len;
    let m = dy / len;
    let n = dz / len;
    let k_axial = e_pa * area_m2 / len;
    let dir = [l, m, n, -l, -m, -n];
    let mut ke = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            ke[i][j] = k_axial * dir[i] * dir[j];
        }
    }
    Ok((ke, len, [l, m, n]))
}

/// Recovers axial strain and axial stress (Pa, +tension / -compression) for a 3D `Bar2`.
pub fn bar2_recover_axial(
    p0: [f64; 3],
    p1: [f64; 3],
    u0: [f64; 3],
    u1: [f64; 3],
    e_pa: f64,
) -> Result<(f64, f64), ElementError> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let dz = p1[2] - p0[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if !len.is_finite() || len <= 1e-12 {
        return Err(ElementError::DegenerateGeometry("zero-length bar".into()));
    }
    let l = dx / len;
    let m = dy / len;
    let n = dz / len;
    let du = [u1[0] - u0[0], u1[1] - u0[1], u1[2] - u0[2]];
    let elongation = l * du[0] + m * du[1] + n * du[2];
    let strain = elongation / len;
    let stress = e_pa * strain;
    Ok((strain, stress))
}

fn beam_local_frame(p0: [f64; 3], p1: [f64; 3]) -> Result<(f64, [[f64; 3]; 3]), ElementError> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let dz = p1[2] - p0[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if !len.is_finite() || len <= 1e-12 {
        return Err(ElementError::DegenerateGeometry("zero-length beam".into()));
    }
    let ex = [dx / len, dy / len, dz / len];
    // Choose a reference vector not parallel to ex.
    let ref_v = if ex[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let ey = normalize3(cross3(ref_v, ex))
        .ok_or_else(|| ElementError::DegenerateGeometry("beam reference frame is singular".into()))?;
    let ez = normalize3(cross3(ex, ey))
        .ok_or_else(|| ElementError::DegenerateGeometry("beam reference frame is singular".into()))?;
    Ok((len, [ex, ey, ez]))
}

/// 3D Euler-Bernoulli beam element (`Beam2`, 6 DOF/node: `ux, uy, uz, rx, ry, rz`).
pub fn beam2_stiffness_3d(
    p0: [f64; 3],
    p1: [f64; 3],
    e_pa: f64,
    nu: f64,
    sec: BeamSection,
) -> Result<Beam2Stiffness, ElementError> {
    // `<= 0.0` alone let NaN/inf through (both comparisons are false);
    // validate() also covers cy_m/cz_m, which only stress recovery reads.
    sec.validate()?;
    let (l, r) = beam_local_frame(p0, p1)?;
    let g_pa = e_pa / (2.0 * (1.0 + nu));
    let l2 = l * l;
    let l3 = l2 * l;

    let mut kl = [[0.0_f64; 12]; 12];
    // Axial (0, 6)
    let ka = e_pa * sec.area_m2 / l;
    kl[0][0] = ka;
    kl[0][6] = -ka;
    kl[6][0] = -ka;
    kl[6][6] = ka;

    // Torsion (3, 9)
    let kt = g_pa * sec.j_m4 / l;
    kl[3][3] = kt;
    kl[3][9] = -kt;
    kl[9][3] = -kt;
    kl[9][9] = kt;

    // Bending in local x-y plane (uy: 1, 7; rz: 5, 11) using iz
    let eiz = e_pa * sec.iz_m4;
    let c1z = 12.0 * eiz / l3;
    let c2z = 6.0 * eiz / l2;
    let c3z = 4.0 * eiz / l;
    let c4z = 2.0 * eiz / l;
    for (i, j, val) in [
        (1, 1, c1z),
        (1, 5, c2z),
        (1, 7, -c1z),
        (1, 11, c2z),
        (5, 5, c3z),
        (5, 7, -c2z),
        (5, 11, c4z),
        (7, 7, c1z),
        (7, 11, -c2z),
        (11, 11, c3z),
    ] {
        kl[i][j] = val;
        kl[j][i] = val;
    }

    // Bending in local x-z plane (uz: 2, 8; ry: 4, 10) using iy
    // Positive ry rotates +z toward +x, so dz/dx = -ry -> signs on (2,4) are negative.
    let eiy = e_pa * sec.iy_m4;
    let c1y = 12.0 * eiy / l3;
    let c2y = 6.0 * eiy / l2;
    let c3y = 4.0 * eiy / l;
    let c4y = 2.0 * eiy / l;
    for (i, j, val) in [
        (2, 2, c1y),
        (2, 4, -c2y),
        (2, 8, -c1y),
        (2, 10, -c2y),
        (4, 4, c3y),
        (4, 8, c2y),
        (4, 10, c4y),
        (8, 8, c1y),
        (8, 10, c2y),
        (10, 10, c3y),
    ] {
        kl[i][j] = val;
        kl[j][i] = val;
    }

    // Global-to-local 12x12 transformation T (block diagonal of 3x3 rotation R)
    let mut t = [[0.0_f64; 12]; 12];
    for blk in 0..4 {
        let off = blk * 3;
        for i in 0..3 {
            for j in 0..3 {
                t[off + i][off + j] = r[i][j];
            }
        }
    }

    // Ke = T^T * Kl * T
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
    let mut ke = [[0.0_f64; 12]; 12];
    for i in 0..12 {
        for j in 0..12 {
            let mut s = 0.0;
            for k in 0..12 {
                s += t[k][i] * tmp[k][j];
            }
            ke[i][j] = s;
        }
    }

    Ok((ke, l, r))
}

/// Recovers max axial + bending normal stress (Pa) in a 3D `Beam2` element.
pub fn beam2_recover_max_stress(
    p0: [f64; 3],
    p1: [f64; 3],
    u_global: [f64; 12],
    e_pa: f64,
    sec: BeamSection,
) -> Result<f64, ElementError> {
    let (l, r) = beam_local_frame(p0, p1)?;
    let mut ul = [0.0_f64; 12];
    for blk in 0..4 {
        let off = blk * 3;
        for i in 0..3 {
            let mut s = 0.0;
            for j in 0..3 {
                s += r[i][j] * u_global[off + j];
            }
            ul[off + i] = s;
        }
    }
    let sigma_axial = e_pa * (ul[6] - ul[0]) / l;
    // Curvature at ends x=0 and x=L: kappa_z = d^2 v / dx^2, kappa_y = d^2 w / dx^2
    let l2 = l * l;
    let kappa_z0 = (-6.0 * ul[1] - 4.0 * l * ul[5] + 6.0 * ul[7] - 2.0 * l * ul[11]) / l2;
    let kappa_z1 = (6.0 * ul[1] + 2.0 * l * ul[5] - 6.0 * ul[7] + 4.0 * l * ul[11]) / l2;
    let kappa_y0 = (-6.0 * ul[2] + 4.0 * l * ul[4] + 6.0 * ul[8] + 2.0 * l * ul[10]) / l2;
    let kappa_y1 = (6.0 * ul[2] - 2.0 * l * ul[4] - 6.0 * ul[8] - 4.0 * l * ul[10]) / l2;

    let bend0 = e_pa * (kappa_z0.abs() * sec.cy_m + kappa_y0.abs() * sec.cz_m);
    let bend1 = e_pa * (kappa_z1.abs() * sec.cy_m + kappa_y1.abs() * sec.cz_m);
    Ok(sigma_axial.abs() + bend0.max(bend1))
}

/// Local frame, in-plane coordinates and the DKT corner-to-mid-node rotation
/// maps for a Tri3 shell, shared by the stiffness, the stress recovery and the
/// buckling geometric stiffness so the three can never drift apart.
///
/// `crate`-visible because `buckling.rs` used to rebuild this frame itself and
/// therefore skipped the degenerate-geometry refusal, dividing by `area2 = 0`
/// for a flat element.
pub(crate) struct Tri3Local {
    pub(crate) area: f64,
    pub(crate) area2: f64,
    pub(crate) x: [f64; 3],
    pub(crate) y: [f64; 3],
    pub(crate) e1: [f64; 3],
    pub(crate) e2: [f64; 3],
    pub(crate) e3: [f64; 3],
    pub(crate) map_bx: [[f64; 9]; 6],
    pub(crate) map_by: [[f64; 9]; 6],
}

/// A Tri3 whose shortest edge is below this fraction of its longest edge has no
/// usable normal: the in-plane axes come from edge directions that are lost to
/// rounding. `1e-9` is an aspect ratio of 1e9, far beyond any real shell mesh (a
/// boundary-layer strip runs near 1e3), so this rejects numerically meaningless
/// geometry only. It is **relative**, because the old absolute
/// `area2 <= 1e-14` test refused a legitimately small element (a 0.1 mm
/// triangle has `area2 = 8.7e-15`) while accepting a huge sliver.
const TRI3_MIN_EDGE_RATIO: f64 = 1e-9;

pub(crate) fn tri3_local_frame(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
) -> Result<Tri3Local, ElementError> {
    let v01 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let v02 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let v12 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let (e01, e02, e12) = (norm3(v01), norm3(v02), norm3(v12));
    let longest = e01.max(e02).max(e12);
    if !longest.is_finite() || longest <= 0.0 {
        return Err(ElementError::DegenerateGeometry(
            "Tri3 shell element has no finite edge length".into(),
        ));
    }
    let shortest = e01.min(e02).min(e12);
    if !shortest.is_finite() || shortest < TRI3_MIN_EDGE_RATIO * longest {
        return Err(ElementError::DegenerateGeometry(format!(
            "Tri3 shell element is a sliver: shortest edge {shortest:.3e} m against longest \
             {longest:.3e} m (aspect {:.1e}, limit {TRI3_MIN_EDGE_RATIO:.0e})",
            longest / shortest
        )));
    }
    let normal = cross3(v01, v02);
    let area2 = norm3(normal);
    if !area2.is_finite() || area2 <= TRI3_MIN_EDGE_RATIO * longest * longest {
        return Err(ElementError::DegenerateGeometry(format!(
            "Tri3 shell element is flat: doubled area {area2:.3e} m^2 for edges up to \
             {longest:.3e} m"
        )));
    }
    let area = 0.5 * area2;
    let e1 = normalize3(v01).ok_or_else(|| {
        ElementError::DegenerateGeometry("Tri3 shell element has no in-plane axis".into())
    })?;
    let e3 = [normal[0] / area2, normal[1] / area2, normal[2] / area2];
    let e2 = cross3(e3, e1);

    let x = [0.0, dot3(v01, e1), dot3(v02, e1)];
    let y = [0.0, dot3(v01, e2), dot3(v02, e2)];

    let mut map_bx = [[0.0_f64; 9]; 6];
    let mut map_by = [[0.0_f64; 9]; 6];
    for c_node in 0..3 {
        map_bx[c_node][c_node * 3 + 2] = -1.0; // bx = -ry
        map_by[c_node][c_node * 3 + 1] = 1.0; // by = +rx
    }
    let edges = [(0_usize, 1_usize, 3_usize), (1, 2, 4), (2, 0, 5)];
    for (ci, cj, mid) in edges {
        let dx = x[cj] - x[ci];
        let dy = y[cj] - y[ci];
        let len = (dx * dx + dy * dy).sqrt();
        let cs = dx / len;
        let sn = dy / len;
        let w_fac = 1.5 / len;
        map_bx[mid][ci * 3] -= cs * w_fac;
        map_bx[mid][cj * 3] += cs * w_fac;
        map_by[mid][ci * 3] -= sn * w_fac;
        map_by[mid][cj * 3] += sn * w_fac;

        for cn in [ci, cj] {
            let rx_col = cn * 3 + 1;
            let ry_col = cn * 3 + 2;
            map_bx[mid][rx_col] += -0.25 * cs * sn - 0.5 * sn * cs;
            map_bx[mid][ry_col] += 0.25 * cs * cs - 0.5 * sn * sn;
            map_by[mid][rx_col] += -0.25 * sn * sn + 0.5 * cs * cs;
            map_by[mid][ry_col] += 0.25 * sn * cs + 0.5 * cs * sn;
        }
    }

    Ok(Tri3Local {
        area,
        area2,
        x,
        y,
        e1,
        e2,
        e3,
        map_bx,
        map_by,
    })
}

/// 3-node triangular shell (`Tri3`, 6 DOF/node: CST membrane + constant-moment
/// Kirchhoff/Mindlin plate bending + drilling stabilization).
pub fn tri3_shell_stiffness(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    e_pa: f64,
    nu: f64,
    thickness_m: f64,
) -> Result<([[f64; 18]; 18], f64), ElementError> {
    if thickness_m <= 0.0 || !thickness_m.is_finite() {
        return Err(ElementError::InvalidProperty(
            "shell thickness must be positive".into(),
        ));
    }
    let fr = tri3_local_frame(p0, p1, p2)?;
    let Tri3Local {
        area,
        area2,
        x,
        y,
        e1,
        e2,
        e3,
        map_bx,
        map_by,
    } = fr;

    let b = [y[1] - y[2], y[2] - y[0], y[0] - y[1]];
    let c = [x[2] - x[1], x[0] - x[2], x[1] - x[0]];


    // Plane-stress constitutive matrix D_m
    let fac_m = e_pa * thickness_m / (1.0 - nu * nu);
    let d_m = [
        [fac_m, fac_m * nu, 0.0],
        [fac_m * nu, fac_m, 0.0],
        [0.0, 0.0, fac_m * 0.5 * (1.0 - nu)],
    ];

    let mut bm = [[0.0_f64; 6]; 3];
    for a in 0..3 {
        bm[0][2 * a] = b[a] / area2;
        bm[1][2 * a + 1] = c[a] / area2;
        bm[2][2 * a] = c[a] / area2;
        bm[2][2 * a + 1] = b[a] / area2;
    }

    let mut kl = [[0.0_f64; 18]; 18];
    // Membrane stiffness (DOFs 0,1 per node -> 0,1, 6,7, 12,13)
    let m_dofs = [0, 1, 6, 7, 12, 13];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0;
            for r in 0..3 {
                for s in 0..3 {
                    sum += bm[r][i] * d_m[r][s] * bm[s][j];
                }
            }
            kl[m_dofs[i]][m_dofs[j]] += sum * area;
        }
    }

    // Bending stiffness (DOFs uz=2, rx=3, ry=4 per node) via Batoz (1980)
    // Discrete Kirchhoff Triangle (DKT) built directly from 6-node quadratic
    // shape functions and cubic-Hermite edge rotations (beta_x = w,x, beta_y = w,y;
    // with right-hand-rule rotations rx = w,y = beta_y, ry = -w,x = -beta_x).
    let d_b_fac = e_pa * thickness_m.powi(3) / (12.0 * (1.0 - nu * nu));
    let d_b = [
        [d_b_fac, d_b_fac * nu, 0.0],
        [d_b_fac * nu, d_b_fac, 0.0],
        [0.0, 0.0, d_b_fac * 0.5 * (1.0 - nu)],
    ];

    // Map 9 corner DOFs q = [w0, rx0, ry0, w1, rx1, ry1, w2, rx2, ry2]
    // to 6-node [bx0..bx5] and [by0..by5] (nodes 3=mid(0,1), 4=mid(1,2), 5=mid(2,0)).
    // The maps come from `tri3_local_frame` so the recovery sees identical data.

    let gps = [(0.5, 0.5), (0.0, 0.5), (0.5, 0.0)];
    let bend_dofs = [2, 3, 4, 8, 9, 10, 14, 15, 16];
    let mut kb = [[0.0_f64; 9]; 9];
    let x12 = x[0] - x[1];
    let x31 = x[2] - x[0];
    let y12 = y[0] - y[1];
    let y31 = y[2] - y[0];

    for (xi, eta) in gps {
        let l1 = 1.0 - xi - eta;
        let l2 = xi;
        let l3 = eta;
        // dN/dxi and dN/deta for 6-node triangle [N1,N2,N3,N4,N5,N6]
        let dn_dxi = [
            -(4.0 * l1 - 1.0),
            4.0 * l2 - 1.0,
            0.0,
            4.0 * (l1 - l2),
            4.0 * l3,
            -4.0 * l3,
        ];
        let dn_deta = [
            -(4.0 * l1 - 1.0),
            0.0,
            4.0 * l3 - 1.0,
            -4.0 * l2,
            4.0 * l2,
            4.0 * (l1 - l3),
        ];
        let mut dn_dx = [0.0_f64; 6];
        let mut dn_dy = [0.0_f64; 6];
        for m in 0..6 {
            dn_dx[m] = (y31 * dn_dxi[m] + y12 * dn_deta[m]) / area2;
            dn_dy[m] = (-x31 * dn_dxi[m] - x12 * dn_deta[m]) / area2;
        }

        let mut bb = [[0.0_f64; 9]; 3];
        for i in 0..9 {
            let mut dbx_dx = 0.0;
            let mut dbx_dy = 0.0;
            let mut dby_dx = 0.0;
            let mut dby_dy = 0.0;
            for m in 0..6 {
                dbx_dx += dn_dx[m] * map_bx[m][i];
                dbx_dy += dn_dy[m] * map_bx[m][i];
                dby_dx += dn_dx[m] * map_by[m][i];
                dby_dy += dn_dy[m] * map_by[m][i];
            }
            bb[0][i] = dbx_dx;
            bb[1][i] = dby_dy;
            bb[2][i] = dbx_dy + dby_dx;
        }
        let w = area / 3.0;
        for i in 0..9 {
            for j in 0..9 {
                let mut sum = 0.0;
                for r in 0..3 {
                    for s in 0..3 {
                        sum += bb[r][i] * d_b[r][s] * bb[s][j];
                    }
                }
                kb[i][j] += sum * w;
            }
        }
    }
    for i in 0..9 {
        for j in 0..9 {
            kl[bend_dofs[i]][bend_dofs[j]] += kb[i][j];
        }
    }

    // Drilling DOF stabilization (rz: 5, 11, 17)
    let k_drill = 1e-4 * e_pa * thickness_m * area;
    for d in [5, 11, 17] {
        kl[d][d] += k_drill;
    }

    // Transform local -> global
    let r = [e1, e2, e3];
    let mut t = [[0.0_f64; 18]; 18];
    for blk in 0..6 {
        let off = blk * 3;
        for i in 0..3 {
            for j in 0..3 {
                t[off + i][off + j] = r[i][j];
            }
        }
    }
    let mut tmp = [[0.0_f64; 18]; 18];
    for i in 0..18 {
        for j in 0..18 {
            let mut s = 0.0;
            for k in 0..18 {
                s += kl[i][k] * t[k][j];
            }
            tmp[i][j] = s;
        }
    }
    let mut ke = [[0.0_f64; 18]; 18];
    for i in 0..18 {
        for j in 0..18 {
            let mut s = 0.0;
            for k in 0..18 {
                s += t[k][i] * tmp[k][j];
            }
            ke[i][j] = s;
        }
    }
    Ok((ke, area))
}

/// Tri3 shell stress recovery.
///
/// Membrane stress comes from the constant-strain CST part; bending stress is
/// added as `sigma_b = E/(1 - nu^2) * z * D0 * kappa` at the plate's extreme
/// fibres `z = +-t/2`, with `kappa` the DKT curvature at the three integration
/// points. The returned Voigt stress is the extreme-fibre state with the largest
/// von Mises value over those points and both faces, expressed in the element's
/// local frame `[sxx, syy, szz, txy, tyz, tzx]`; the second return value is the
/// matching total axial strain `eps_m_xx + z * kappa_x`.
///
/// This replaces an earlier placeholder that scaled the elastic modulus by the
/// nodal displacement magnitude; nothing below is fitted to anything.
pub fn tri3_shell_recover_stress(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    u18: [f64; 18],
    e_pa: f64,
    nu: f64,
    thickness_m: f64,
) -> Result<([f64; 6], f64), ElementError> {
    if thickness_m <= 0.0 || !thickness_m.is_finite() {
        return Err(ElementError::InvalidProperty(
            "shell thickness must be positive".into(),
        ));
    }
    let fr = tri3_local_frame(p0, p1, p2)?;
    let Tri3Local {
        area,
        area2,
        x,
        y,
        e1,
        e2,
        e3,
        map_bx,
        map_by,
    } = fr;
    let r = [e1, e2, e3];

    // Rotate the global node vectors into the local frame.
    let mut ul = [0.0_f64; 18];
    for blk in 0..6 {
        for d in 0..3 {
            ul[blk * 3 + d] = u18[blk * 3] * r[d][0] + u18[blk * 3 + 1] * r[d][1] + u18[blk * 3 + 2] * r[d][2];
        }
    }

    // Membrane strain from the CST B matrix.
    let b = [y[1] - y[2], y[2] - y[0], y[0] - y[1]];
    let c = [x[2] - x[1], x[0] - x[2], x[1] - x[0]];
    let mut bm = [[0.0_f64; 6]; 3];
    for a in 0..3 {
        bm[0][2 * a] = b[a] / area2;
        bm[1][2 * a + 1] = c[a] / area2;
        bm[2][2 * a] = c[a] / area2;
        bm[2][2 * a + 1] = b[a] / area2;
    }
    let m_dofs = [0usize, 1, 6, 7, 12, 13];
    let mut qm = [0.0_f64; 6];
    for (i, d) in m_dofs.iter().enumerate() {
        qm[i] = ul[*d];
    }
    let mut eps_m = [0.0_f64; 3];
    for r_i in 0..3 {
        let mut s = 0.0;
        for i in 0..6 {
            s += bm[r_i][i] * qm[i];
        }
        eps_m[r_i] = s;
    }

    let plane = |ee: f64, nn: f64| {
        let f = ee / (1.0 - nn * nn);
        [[f, f * nn, 0.0], [f * nn, f, 0.0], [0.0, 0.0, f * 0.5 * (1.0 - nn)]]
    };
    let d0 = plane(e_pa, nu);
    let mut sig_m = [0.0_f64; 3];
    for i in 0..3 {
        let mut s = 0.0;
        for j in 0..3 {
            s += d0[i][j] * eps_m[j];
        }
        sig_m[i] = s;
    }

    // DKT curvatures at the integration points.
    let bend_dofs = [2usize, 3, 4, 8, 9, 10, 14, 15, 16];
    let mut qb = [0.0_f64; 9];
    for (i, d) in bend_dofs.iter().enumerate() {
        qb[i] = ul[*d];
    }
    let x12 = x[0] - x[1];
    let x31 = x[2] - x[0];
    let y12 = y[0] - y[1];
    let y31 = y[2] - y[0];

    let gps = [(0.5, 0.5), (0.0, 0.5), (0.5, 0.0)];
    let z_edge = 0.5 * thickness_m;
    let mut best_vm = f64::NEG_INFINITY;
    let mut best_voigt = [0.0_f64; 6];
    let mut best_eps = 0.0_f64;

    for (xi, eta) in gps {
        let l1 = 1.0 - xi - eta;
        let l2 = xi;
        let l3 = eta;
        let dn_dxi = [
            -(4.0 * l1 - 1.0),
            4.0 * l2 - 1.0,
            0.0,
            4.0 * (l1 - l2),
            4.0 * l3,
            -4.0 * l3,
        ];
        let dn_deta = [
            -(4.0 * l1 - 1.0),
            0.0,
            4.0 * l3 - 1.0,
            -4.0 * l2,
            4.0 * l2,
            4.0 * (l1 - l3),
        ];
        let mut dn_dx = [0.0_f64; 6];
        let mut dn_dy = [0.0_f64; 6];
        for m in 0..6 {
            dn_dx[m] = (y31 * dn_dxi[m] + y12 * dn_deta[m]) / area2;
            dn_dy[m] = (-x31 * dn_dxi[m] - x12 * dn_deta[m]) / area2;
        }
        let mut bb = [[0.0_f64; 9]; 3];
        for i in 0..9 {
            let mut dbx_dx = 0.0;
            let mut dbx_dy = 0.0;
            let mut dby_dx = 0.0;
            let mut dby_dy = 0.0;
            for m in 0..6 {
                dbx_dx += dn_dx[m] * map_bx[m][i];
                dbx_dy += dn_dy[m] * map_bx[m][i];
                dby_dx += dn_dx[m] * map_by[m][i];
                dby_dy += dn_dy[m] * map_by[m][i];
            }
            bb[0][i] = dbx_dx;
            bb[1][i] = dby_dy;
            bb[2][i] = dbx_dy + dby_dx;
        }
        let mut kappa = [0.0_f64; 3];
        for r_i in 0..3 {
            let mut s = 0.0;
            for i in 0..9 {
                s += bb[r_i][i] * qb[i];
            }
            kappa[r_i] = s;
        }

        for z in [-z_edge, z_edge] {
            let mut sig = [0.0_f64; 3];
            for i in 0..3 {
                let mut s = 0.0;
                for j in 0..3 {
                    s += d0[i][j] * kappa[j];
                }
                sig[i] = sig_m[i] + z * s;
            }
            let voigt = [sig[0], sig[1], 0.0, sig[2], 0.0, 0.0];
            let (vm, _, _) = stress_invariants(voigt);
            if vm > best_vm {
                best_vm = vm;
                best_voigt = voigt;
                best_eps = eps_m[0] + z * kappa[0];
            }
        }
    }
    // A shell carries no out-of-plane normal stress; the area factor is only
    // used to keep the degenerate-geometry check meaningful.
    let _ = area;
    Ok((best_voigt, best_eps))
}

/// 3D isotropic linear elasticity 6x6 constitutive matrix `[D]` in Voigt order
/// `[exx, eyy, ezz, gxy, gyz, gzx]`.
pub fn isotropic_d_matrix_3d(e_pa: f64, nu: f64) -> [[f64; 6]; 6] {
    let fac = e_pa / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let d11 = fac * (1.0 - nu);
    let d12 = fac * nu;
    let g = fac * 0.5 * (1.0 - 2.0 * nu);
    [
        [d11, d12, d12, 0.0, 0.0, 0.0],
        [d12, d11, d12, 0.0, 0.0, 0.0],
        [d12, d12, d11, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, g, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, g, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, g],
    ]
}

/// 4-node linear tetrahedron (`Tet4`, 3 DOF/node). Returns `(ke, b_mat, volume)`.
pub fn tet4_stiffness_and_b(
    pts: [[f64; 3]; 4],
    e_pa: f64,
    nu: f64,
) -> Result<Tet4Stiffness, ElementError> {
    // Jacobian matrix J = [x1-x0, x2-x0, x3-x0] (columns)
    let j = [
        [pts[1][0] - pts[0][0], pts[2][0] - pts[0][0], pts[3][0] - pts[0][0]],
        [pts[1][1] - pts[0][1], pts[2][1] - pts[0][1], pts[3][1] - pts[0][1]],
        [pts[1][2] - pts[0][2], pts[2][2] - pts[0][2], pts[3][2] - pts[0][2]],
    ];
    let det = det3(j);
    let vol = det / 6.0;
    if !vol.is_finite() || vol <= 1e-15 {
        return Err(ElementError::DegenerateGeometry(format!(
            "Tet4 volume must be positive, got {vol:.3e}"
        )));
    }
    let inv_j = inv3(j, det);
    // Shape function gradients in physical coords: dN_a/dx_k
    let d_xi = [
        [-1.0, -1.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let mut dn = [[0.0_f64; 3]; 4];
    for a in 0..4 {
        for k in 0..3 {
            dn[a][k] = d_xi[a][0] * inv_j[0][k]
                + d_xi[a][1] * inv_j[1][k]
                + d_xi[a][2] * inv_j[2][k];
        }
    }

    let mut b = [[0.0_f64; 12]; 6];
    for (a, dn_a) in dn.iter().enumerate() {
        let c = a * 3;
        b[0][c] = dn_a[0];
        b[1][c + 1] = dn_a[1];
        b[2][c + 2] = dn_a[2];
        b[3][c] = dn_a[1];
        b[3][c + 1] = dn_a[0];
        b[4][c + 1] = dn_a[2];
        b[4][c + 2] = dn_a[1];
        b[5][c] = dn_a[2];
        b[5][c + 2] = dn_a[0];
    }

    let d = isotropic_d_matrix_3d(e_pa, nu);
    let mut ke = [[0.0_f64; 12]; 12];
    for i in 0..12 {
        for j_col in 0..12 {
            let mut sum = 0.0;
            for r in 0..6 {
                for s in 0..6 {
                    sum += b[r][i] * d[r][s] * b[s][j_col];
                }
            }
            ke[i][j_col] = sum * vol;
        }
    }
    Ok((ke, b, vol))
}

pub fn tet4_recover_stress(
    pts: [[f64; 3]; 4],
    u12: [f64; 12],
    e_pa: f64,
    nu: f64,
) -> Result<[f64; 6], ElementError> {
    let (_ke, b, _vol) = tet4_stiffness_and_b(pts, e_pa, nu)?;
    let d = isotropic_d_matrix_3d(e_pa, nu);
    let mut strain = [0.0_f64; 6];
    for r in 0..6 {
        for c in 0..12 {
            strain[r] += b[r][c] * u12[c];
        }
    }
    let mut stress = [0.0_f64; 6];
    for r in 0..6 {
        for c in 0..6 {
            stress[r] += d[r][c] * strain[c];
        }
    }
    Ok(stress)
}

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

fn hex8_b_matrix(
    pts: &[[f64; 3]; 8],
    xi: f64,
    eta: f64,
    zeta: f64,
) -> Result<([[f64; 24]; 6], f64), ElementError> {
    let mut d_nat = [[0.0_f64; 3]; 8];
    for a in 0..8 {
        let [sx, sy, sz] = HEX_SIGNS[a];
        d_nat[a][0] = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta);
        d_nat[a][1] = 0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta);
        d_nat[a][2] = 0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta);
    }

    // J[row=nat][col=phys] = sum_a d_nat[a][row] * pts[a][col]
    let mut jac = [[0.0_f64; 3]; 3];
    for a in 0..8 {
        for r in 0..3 {
            for c in 0..3 {
                jac[r][c] += d_nat[a][r] * pts[a][c];
            }
        }
    }
    let det = det3(jac);
    if !det.is_finite() || det <= 1e-15 {
        return Err(ElementError::DegenerateGeometry(format!(
            "Hex8 Jacobian determinant must be positive, got {det:.3e}"
        )));
    }
    let inv_j = inv3(jac, det);

    let mut dn = [[0.0_f64; 3]; 8];
    for a in 0..8 {
        for c in 0..3 {
            dn[a][c] = inv_j[c][0] * d_nat[a][0]
                + inv_j[c][1] * d_nat[a][1]
                + inv_j[c][2] * d_nat[a][2];
        }
    }

    let mut b = [[0.0_f64; 24]; 6];
    for (a, dn_a) in dn.iter().enumerate() {
        let col = a * 3;
        b[0][col] = dn_a[0];
        b[1][col + 1] = dn_a[1];
        b[2][col + 2] = dn_a[2];
        b[3][col] = dn_a[1];
        b[3][col + 1] = dn_a[0];
        b[4][col + 1] = dn_a[2];
        b[4][col + 2] = dn_a[1];
        b[5][col] = dn_a[2];
        b[5][col + 2] = dn_a[0];
    }
    Ok((b, det))
}

/// 8-node isoparametric hexahedron (`Hex8`, 3 DOF/node) with 2x2x2 Gauss integration.
/// Returns `(ke_24x24, volume)`.
pub fn hex8_stiffness_3d(
    pts: [[f64; 3]; 8],
    e_pa: f64,
    nu: f64,
) -> Result<([[f64; 24]; 24], f64), ElementError> {
    let gp = 1.0 / 3.0_f64.sqrt();
    let d = isotropic_d_matrix_3d(e_pa, nu);
    let mut ke = [[0.0_f64; 24]; 24];
    let mut vol = 0.0;

    for xi in [-gp, gp] {
        for eta in [-gp, gp] {
            for zeta in [-gp, gp] {
                let (b, det) = hex8_b_matrix(&pts, xi, eta, zeta)?;
                vol += det;
                for i in 0..24 {
                    for j in 0..24 {
                        let mut sum = 0.0;
                        for r in 0..6 {
                            for s in 0..6 {
                                sum += b[r][i] * d[r][s] * b[s][j];
                            }
                        }
                        ke[i][j] += sum * det;
                    }
                }
            }
        }
    }
    Ok((ke, vol))
}

pub fn hex8_recover_center_stress(
    pts: [[f64; 3]; 8],
    u24: [f64; 24],
    e_pa: f64,
    nu: f64,
) -> Result<[f64; 6], ElementError> {
    let (b, _det) = hex8_b_matrix(&pts, 0.0, 0.0, 0.0)?;
    let d = isotropic_d_matrix_3d(e_pa, nu);
    let mut strain = [0.0_f64; 6];
    for r in 0..6 {
        for c in 0..24 {
            strain[r] += b[r][c] * u24[c];
        }
    }
    let mut stress = [0.0_f64; 6];
    for r in 0..6 {
        for c in 0..6 {
            stress[r] += d[r][c] * strain[c];
        }
    }
    Ok(stress)
}

/// Returns `(von_mises, [sigma1, sigma2, sigma3], tresca)` for Voigt stress
/// `[sxx, syy, szz, txy, tyz, tzx]`.
pub fn stress_invariants(s: [f64; 6]) -> (f64, [f64; 3], f64) {
    let vm = (0.5
        * ((s[0] - s[1]).powi(2)
            + (s[1] - s[2]).powi(2)
            + (s[2] - s[0]).powi(2)
            + 6.0 * (s[3].powi(2) + s[4].powi(2) + s[5].powi(2))))
    .sqrt();

    let mut a = [
        [s[0], s[3], s[5]],
        [s[3], s[1], s[4]],
        [s[5], s[4], s[2]],
    ];
    // 3x3 cyclic Jacobi symmetric eigenvalues
    for _ in 0..25 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            p = 0;
            q = 2;
            max_off = a[0][2].abs();
        }
        if a[1][2].abs() > max_off {
            p = 1;
            q = 2;
            max_off = a[1][2].abs();
        }
        if max_off <= 1e-18 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let sn = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for (r, row) in a.iter_mut().enumerate() {
            if r != p && r != q {
                let arp = row[p];
                let arq = row[q];
                row[p] = c * arp - sn * arq;
                row[q] = sn * arp + c * arq;
            }
        }
        let col_p = [a[0][p], a[1][p], a[2][p]];
        let col_q = [a[0][q], a[1][q], a[2][q]];
        for (r, (&vp, &vq)) in col_p.iter().zip(col_q.iter()).enumerate() {
            if r != p && r != q {
                a[p][r] = vp;
                a[q][r] = vq;
            }
        }
    }
    let mut prin = [a[0][0], a[1][1], a[2][2]];
    prin.sort_by(|x, y| y.total_cmp(x));
    let tresca = prin[0] - prin[2];
    (vm, prin, tresca)
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Unit vector of `a`, or `None` when `a` has no direction (zero length, or a
/// non-finite component). Callers refuse that case by name: an earlier version
/// divided by `norm3(a).max(1e-18)`, which turned a degenerate direction into a
/// finite vector of magnitude ~1e18 instead of an error.
fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm3(a);
    if n <= 0.0 || !n.is_finite() {
        return None;
    }
    Some([a[0] / n, a[1] / n, a[2] / n])
}

fn det3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn inv3(m: [[f64; 3]; 3], det: f64) -> [[f64; 3]; 3] {
    let inv = 1.0 / det;
    [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ]
}

// ============================================================================
// Phase 2: Consistent Mass & Thermal Element Matrices
// ============================================================================

/// Consistent 6x6 mass matrix for a 3D `Bar2` element.
pub fn bar2_mass_3d(
    p0: [f64; 3],
    p1: [f64; 3],
    rho_kg_m3: f64,
    area_m2: f64,
) -> Result<[[f64; 6]; 6], ElementError> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let dz = p1[2] - p0[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if !len.is_finite() || len <= 1e-12 {
        return Err(ElementError::DegenerateGeometry("zero-length bar".into()));
    }
    let m_fac = rho_kg_m3 * area_m2 * len / 6.0;
    let mut me = [[0.0_f64; 6]; 6];
    for d in 0..3 {
        me[d][d] = 2.0 * m_fac;
        me[d + 3][d + 3] = 2.0 * m_fac;
        me[d][d + 3] = m_fac;
        me[d + 3][d] = m_fac;
    }
    Ok(me)
}

/// Consistent 12x12 mass matrix for a 3D Euler-Bernoulli `Beam2` element.
pub fn beam2_mass_3d(
    p0: [f64; 3],
    p1: [f64; 3],
    rho_kg_m3: f64,
    sec: BeamSection,
) -> Result<[[f64; 12]; 12], ElementError> {
    let (l, r) = beam_local_frame(p0, p1)?;
    let total_m = rho_kg_m3 * sec.area_m2 * l;
    let mut ml = [[0.0_f64; 12]; 12];

    // Axial (0, 6)
    let ma = total_m / 6.0;
    ml[0][0] = 2.0 * ma;
    ml[0][6] = ma;
    ml[6][0] = ma;
    ml[6][6] = 2.0 * ma;

    // Torsion (3, 9): polar inertia I_p = Iy + Iz
    let mt = rho_kg_m3 * (sec.iy_m4 + sec.iz_m4) * l / 6.0;
    ml[3][3] = 2.0 * mt;
    ml[3][9] = mt;
    ml[9][3] = mt;
    ml[9][9] = 2.0 * mt;

    // Bending in x-y (uy: 1, 7; rz: 5, 11)
    let mb = total_m / 420.0;
    let l2 = l * l;
    for (i, j, v) in [
        (1, 1, 156.0 * mb),
        (1, 5, 22.0 * l * mb),
        (1, 7, 54.0 * mb),
        (1, 11, -13.0 * l * mb),
        (5, 5, 4.0 * l2 * mb),
        (5, 7, 13.0 * l * mb),
        (5, 11, -3.0 * l2 * mb),
        (7, 7, 156.0 * mb),
        (7, 11, -22.0 * l * mb),
        (11, 11, 4.0 * l2 * mb),
    ] {
        ml[i][j] = v;
        ml[j][i] = v;
    }

    // Bending in x-z (uz: 2, 8; ry: 4, 10) — negative sign on (2,4) due to right-hand rule
    for (i, j, v) in [
        (2, 2, 156.0 * mb),
        (2, 4, -22.0 * l * mb),
        (2, 8, 54.0 * mb),
        (2, 10, 13.0 * l * mb),
        (4, 4, 4.0 * l2 * mb),
        (4, 8, -13.0 * l * mb),
        (4, 10, -3.0 * l2 * mb),
        (8, 8, 156.0 * mb),
        (8, 10, 22.0 * l * mb),
        (10, 10, 4.0 * l2 * mb),
    ] {
        ml[i][j] = v;
        ml[j][i] = v;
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
                s += ml[i][k] * t[k][j];
            }
            tmp[i][j] = s;
        }
    }
    let mut me = [[0.0_f64; 12]; 12];
    for i in 0..12 {
        for j in 0..12 {
            let mut s = 0.0;
            for k in 0..12 {
                s += t[k][i] * tmp[k][j];
            }
            me[i][j] = s;
        }
    }
    Ok(me)
}

/// Consistent 12x12 mass matrix for a `Tet4` solid element.
pub fn tet4_mass_3d(pts: [[f64; 3]; 4], rho_kg_m3: f64) -> Result<[[f64; 12]; 12], ElementError> {
    let j = [
        [pts[1][0] - pts[0][0], pts[2][0] - pts[0][0], pts[3][0] - pts[0][0]],
        [pts[1][1] - pts[0][1], pts[2][1] - pts[0][1], pts[3][1] - pts[0][1]],
        [pts[1][2] - pts[0][2], pts[2][2] - pts[0][2], pts[3][2] - pts[0][2]],
    ];
    let vol = det3(j) / 6.0;
    if !vol.is_finite() || vol <= 1e-15 {
        return Err(ElementError::DegenerateGeometry("degenerate Tet4".into()));
    }
    let m_fac = rho_kg_m3 * vol / 20.0;
    let mut me = [[0.0_f64; 12]; 12];
    for a in 0..4 {
        for b in 0..4 {
            let w = if a == b { 2.0 * m_fac } else { m_fac };
            for d in 0..3 {
                me[a * 3 + d][b * 3 + d] = w;
            }
        }
    }
    Ok(me)
}

/// Consistent 24x24 mass matrix for a `Hex8` solid element (3 DOF/node).
///
/// Uses the same trilinear shape functions and 2x2x2 Gauss rule as
/// `hex8_stiffness_3d`, so `sum(rows) = rho * volume` exactly for any
/// element whose Jacobian is integrated by that rule. Also returns the
/// integrated volume.
pub fn hex8_mass_3d(
    pts: [[f64; 3]; 8],
    rho_kg_m3: f64,
) -> Result<([[f64; 24]; 24], f64), ElementError> {
    let gp = 1.0 / 3.0_f64.sqrt();
    let mut w = [[0.0_f64; 8]; 8];
    let mut vol = 0.0_f64;
    for xi in [-gp, gp] {
        for eta in [-gp, gp] {
            for zeta in [-gp, gp] {
                let (_b, det) = hex8_b_matrix(&pts, xi, eta, zeta)?;
                vol += det;
                let mut n = [0.0_f64; 8];
                for (a, na) in n.iter_mut().enumerate() {
                    let [sx, sy, sz] = HEX_SIGNS[a];
                    *na = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * (1.0 + sz * zeta);
                }
                for a in 0..8 {
                    for b in 0..8 {
                        w[a][b] += n[a] * n[b] * det;
                    }
                }
            }
        }
    }
    let mut me = [[0.0_f64; 24]; 24];
    for a in 0..8 {
        for b in 0..8 {
            let v = rho_kg_m3 * w[a][b];
            for d in 0..3 {
                me[a * 3 + d][b * 3 + d] = v;
            }
        }
    }
    Ok((me, vol))
}

/// Consistent 18x18 mass matrix for a `Tri3` shell element (6 DOF per node).
///
/// Translational block is the exact consistent CST mass
/// `rho * A * t / 12 * [[2,1,1],[1,2,1],[1,1,2]]` per global direction.
/// The rotational block carries the exact thin-plate rotatory inertia
/// `rho * A * t^3 / 12` of the element, split evenly over its nine nodal
/// rotational DOFs (`rho * A * t^3 / 108` each).
pub fn tri3_shell_mass(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    rho_kg_m3: f64,
    thickness_m: f64,
) -> Result<[[f64; 18]; 18], ElementError> {
    let fr = tri3_local_frame(p0, p1, p2)?;
    if !thickness_m.is_finite() || thickness_m <= 0.0 {
        return Err(ElementError::DegenerateGeometry(format!(
            "Tri3 shell thickness must be positive, got {thickness_m:.3e}"
        )));
    }
    let total_m = rho_kg_m3 * fr.area * thickness_m;
    let mut me = [[0.0_f64; 18]; 18];
    let cons = total_m / 12.0;
    let pattern = [[2.0_f64, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]];
    for a in 0..3 {
        for b in 0..3 {
            let v = cons * pattern[a][b];
            for d in 0..3 {
                me[a * 6 + d][b * 6 + d] = v;
            }
        }
    }
    let rot = total_m * thickness_m * thickness_m / 108.0;
    for a in 0..3 {
        for d in 3..6 {
            me[a * 6 + d][a * 6 + d] = rot;
        }
    }
    Ok(me)
}

/// Consistent 24x24 mass matrix for a `Quad4` shell element (6 DOF per node).
///
/// Translational block is the bilinear-quad consistent mass
/// `rho * A * t / 36 * [[4,2,1,2],[2,4,2,1],[1,2,4,2],[2,1,2,4]]` per global
/// direction; the rotational block carries the exact thin-plate rotatory
/// inertia `rho * A * t^3 / 12`, split evenly over its twelve nodal
/// rotational DOFs.
pub fn quad4_shell_mass(
    pts: [[f64; 3]; 4],
    rho_kg_m3: f64,
    thickness_m: f64,
) -> Result<[[f64; 24]; 24], ElementError> {
    if !thickness_m.is_finite() || thickness_m <= 0.0 {
        return Err(ElementError::DegenerateGeometry(format!(
            "Quad4 shell thickness must be positive, got {thickness_m:.3e}"
        )));
    }
    let d1 = [
        pts[2][0] - pts[0][0],
        pts[2][1] - pts[0][1],
        pts[2][2] - pts[0][2],
    ];
    let d2 = [
        pts[3][0] - pts[1][0],
        pts[3][1] - pts[1][1],
        pts[3][2] - pts[1][2],
    ];
    let cr = cross3(d1, d2);
    let area = 0.5 * norm3(cr);
    if !area.is_finite() || area <= 1e-14 {
        return Err(ElementError::DegenerateGeometry(
            "degenerate Quad4 shell element".into(),
        ));
    }
    let total_m = rho_kg_m3 * area * thickness_m;
    let pattern = [
        [4.0_f64, 2.0, 1.0, 2.0],
        [2.0, 4.0, 2.0, 1.0],
        [1.0, 2.0, 4.0, 2.0],
        [2.0, 1.0, 2.0, 4.0],
    ];
    let mut me = [[0.0_f64; 24]; 24];
    for a in 0..4 {
        for b in 0..4 {
            let v = total_m / 36.0 * pattern[a][b];
            for d in 0..3 {
                me[a * 6 + d][b * 6 + d] = v;
            }
        }
    }
    let rot = total_m * thickness_m * thickness_m / 144.0;
    for a in 0..4 {
        for d in 3..6 {
            me[a * 6 + d][a * 6 + d] = rot;
        }
    }
    Ok(me)
}

pub type Thermal1dMatrices = ([[f64; 2]; 2], [[f64; 2]; 2], f64);

/// 1D thermal conductivity & capacitance matrices (2x2) for a `Bar2` / `Beam2` segment.
pub fn bar2_thermal_2x2(
    p0: [f64; 3],
    p1: [f64; 3],
    k_w_mk: f64,
    rho_kg_m3: f64,
    cp_j_kgk: f64,
    area_m2: f64,
) -> Result<Thermal1dMatrices, ElementError> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let dz = p1[2] - p0[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if !len.is_finite() || len <= 1e-12 {
        return Err(ElementError::DegenerateGeometry("zero-length thermal bar".into()));
    }
    let kc = k_w_mk * area_m2 / len;
    let kt = [[kc, -kc], [-kc, kc]];
    let cc = rho_kg_m3 * cp_j_kgk * area_m2 * len / 6.0;
    let ct = [[2.0 * cc, cc], [cc, 2.0 * cc]];
    Ok((kt, ct, len))
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_but_well_shaped_triangle_is_accepted_and_a_sliver_is_refused() {
        // The old guard was `area2 <= 1e-14`: absolute, so a 0.1 mm equilateral
        // triangle (doubled area 8.7e-15) was refused as degenerate while a
        // 1e12-aspect sliver twelve orders longer passed. The test is now on the
        // edge ratio, which is scale-free.
        let l = 1.0e-7_f64;
        let small = tri3_local_frame([0.0, 0.0, 0.0], [l, 0.0, 0.0], [0.5 * l, 0.866 * l, 0.0])
            .expect("a 0.1 um equilateral triangle is a valid shell element");
        assert!(small.area2 > 0.0 && small.area2 < 1.0e-14, "area2 {}", small.area2);

        // Same shape scaled up twice must give the same local coordinates: the
        // frame is invariant under a uniform change of units.
        let big = tri3_local_frame([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.866, 0.0]).unwrap();
        let ratio = small.x[1] / big.x[1];
        assert!((ratio - l).abs() < 1e-18, "frame scaled by {ratio}, expected {l}");

        // A sliver: one edge 1e-12 m against 1.4 m is an aspect of 1e12.
        let sliver = tri3_local_frame([0.0, 0.0, 0.0], [1.0e-12, 0.0, 0.0], [0.0, 1.0, 1.0]);
        let err = match sliver {
            Err(e) => e,
            Ok(_) => panic!("a 1e12-aspect sliver must be refused"),
        };
        assert!(err.to_string().contains("sliver"), "{err}");

        // A collinear triangle has plenty of edge length but no area.
        let flat = tri3_local_frame([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]);
        let err = match flat {
            Err(e) => e,
            Ok(_) => panic!("a flat triangle must be refused"),
        };
        assert!(err.to_string().contains("flat"), "{err}");
    }
}
