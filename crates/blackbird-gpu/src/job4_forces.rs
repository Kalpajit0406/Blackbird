//! Job 4 force-field extraction (original clean-room implementation).
//! Momentum-exchange boundary forces are standard public LBM literature
//! (Ladd 1994 momentum exchange; see also Lehmann 2022 for the GPU
//! streaming context). Torque about a reference point is r x F with
//! r measured from that point to the boundary link midpoint.

/// Torque (lattice units) from per-link forces applied at link midpoints.
/// `links` holds, per boundary link: force on the body `(fx, fy, fz)` and
/// the link midpoint in cell coordinates `(mx, my, mz)`, both relative
/// to the whole domain. `center` is the moment centre in cells.
pub fn torque_from_links(links: &[(f64, f64, f64)], mids: &[(f64, f64, f64)], center: [f64; 3]) -> [f64; 3] {
    let mut t = [0.0_f64; 3];
    for (f, m) in links.iter().zip(mids.iter()) {
        let rx = m.0 - center[0];
        let ry = m.1 - center[1];
        let rz = m.2 - center[2];
        t[0] += ry * f.2 - rz * f.1;
        t[1] += rz * f.0 - rx * f.2;
        t[2] += rx * f.1 - ry * f.0;
    }
    t
}

/// Sum a per-cell force field buffer `(fx, fy, fz, speed)` (the external
/// solver's `forces` array layout) into totals and a torque about
/// `center_cells`. Cell force `(fx,fy,fz)` acts at the cell centre
/// `(x, y, z)` in cell coordinates.
///
/// The buffer length must equal `nx * ny * nz`: a short field would silently
/// drop whole z-planes, and a long one would be indexed past its grid.
pub fn totals_from_force_field(
    forces: &[[f32; 4]],
    nx: usize,
    ny: usize,
    center_cells: [f64; 3],
) -> Result<([f64; 3], [f64; 3]), crate::GpuError> {
    if nx == 0 || ny == 0 {
        return Err(crate::GpuError::BadInput {
            field: "nx/ny",
            message: format!("force-field grid must be at least 1x1, got {nx}x{ny}"),
        });
    }
    if !forces.len().is_multiple_of(nx * ny) {
        return Err(crate::GpuError::BadInput {
            field: "forces",
            message: format!(
                "force field has {} cells, not a whole number of {nx}x{ny} planes",
                forces.len()
            ),
        });
    }
    let mut ftot = [0.0_f64; 3];
    let mut ttot = [0.0_f64; 3];
    for (idx, f) in forces.iter().enumerate() {
        let fx = f[0] as f64;
        let fy = f[1] as f64;
        let fz = f[2] as f64;
        if !(fx == 0.0 && fy == 0.0 && fz == 0.0) {
            let x = (idx % nx) as f64;
            let y = ((idx / nx) % ny) as f64;
            let z = (idx / (nx * ny)) as f64;
            let rx = x - center_cells[0];
            let ry = y - center_cells[1];
            let rz = z - center_cells[2];
            ftot[0] += fx;
            ftot[1] += fy;
            ftot[2] += fz;
            ttot[0] += ry * fz - rz * fy;
            ttot[1] += rz * fx - rx * fz;
            ttot[2] += rx * fy - ry * fx;
        }
    }
    Ok((ftot, ttot))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torque_known_answer_offset_force() {
        // Single link: force (0, 2, 0) at midpoint (3, 4, 5), centre origin.
        // r x F = (4*0 - 5*2, 5*0 - 3*0, 3*2 - 4*0) = (-10, 0, 6).
        let links = [(0.0, 2.0, 0.0)];
        let mids = [(3.0, 4.0, 5.0)];
        let t = torque_from_links(&links, &mids, [0.0, 0.0, 0.0]);
        assert!((t[0] + 10.0).abs() < 1e-12, "tx={}", t[0]);
        assert!(t[1].abs() < 1e-12);
        assert!((t[2] - 6.0).abs() < 1e-12, "tz={}", t[2]);
    }

    #[test]
    fn torque_zero_for_central_force() {
        // Force through the centre gives zero torque.
        let links = [(1.0, 0.0, 0.0)];
        let mids = [(5.0, 2.0, 2.0)];
        let t = torque_from_links(&links, &mids, [2.0, 2.0, 2.0]);
        assert!(t.iter().all(|v| v.abs() < 1e-12), "{t:?}");
    }

    #[test]
    fn force_field_totals_match_direct_sum() {
        // 2x2x1 grid, one live cell at idx 3 (x=1,y=1,z=0), F=(0,3,0).
        let mut forces = vec![[0.0_f32; 4]; 4];
        forces[3] = [0.0, 3.0, 0.0, 0.0];
        let (f, t) = totals_from_force_field(&forces, 2, 2, [0.0, 0.0, 0.0]).expect("2x2 grid");
        assert!((f[1] - 3.0).abs() < 1e-12);
        // r=(1,1,0), F=(0,3,0): r x F = (1*0-0*3, 0*0-1*0, 1*3-1*0) = (0,0,3).
        assert!((t[2] - 3.0).abs() < 1e-12, "tz={}", t[2]);
        assert!(t[0].abs() < 1e-12 && t[1].abs() < 1e-12);
    }

    /// A short or ragged field used to sum whatever it had, dropping whole
    /// z-planes of boundary force without saying so.
    #[test]
    fn force_field_refuses_a_ragged_buffer() {
        let forces = vec![[1.0_f32, 0.0, 0.0, 0.0]; 5];
        assert!(matches!(
            totals_from_force_field(&forces, 2, 2, [0.0; 3]),
            Err(crate::GpuError::BadInput { field: "forces", .. })
        ));
        assert!(matches!(
            totals_from_force_field(&[], 0, 2, [0.0; 3]),
            Err(crate::GpuError::BadInput { field: "nx/ny", .. })
        ));
    }
}
