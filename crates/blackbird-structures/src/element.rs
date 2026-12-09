//! Structural finite element formulations.
//! Phase 0: 3D Truss/Bar (`Bar2`, axial only).
//! Phase 1 adds Euler-Bernoulli 3D beam, Tri3 shell, Tet4, and Hex8.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ElementError {
    #[error("degenerate element length/volume: {0}")]
    DegenerateGeometry(String),
    #[error("invalid section/thickness property: {0}")]
    InvalidProperty(String),
}

pub type Bar2Stiffness = ([[f64; 6]; 6], f64, [f64; 3]);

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
