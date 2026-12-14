//! Heightfield terrain collision (step R8): a regular grid of
//! heights over the XZ plane, bilinear height/normal sampling, and
//! exact sphere contact against the triangulated cells near the
//! sphere.
//!
//! Implemented clean-room from textbook heightfield geometry
//! (bilinear interpolation on a regular grid; the surface is the
//! graph `y = h(x, z)` and the solid is below it). No engine source
//! was consulted.
//!
//! Conventions and honest limits:
//!
//! - The grid covers `x ∈ [origin_x, origin_x + (cols-1)*spacing_x]`,
//!   `z ∈ [origin_z, origin_z + (rows-1)*spacing_z]`; `heights_m`
//!   is row-major (`heights_m[row * cols + col]`, row = z index).
//!   Outside the footprint there is no terrain: sampling returns
//!   `None` and bodies fall past the edge, exactly as stated — the
//!   edge is a cliff, not an infinite extension.
//! - [`Heightfield::sample`] is the bilinear surface: height and
//!   the analytic normal of the bilinear patch
//!   (`n = normalize(-∂h/∂x, 1, -∂h/∂z)` with the patch's exact
//!   partial derivatives). A linear surface is reproduced exactly;
//!   a curved surface carries the bilinear interpolation error,
//!   bounded by `(spacing² / 8) · max|second derivative|` per axis —
//!   the gate in this module measures both against analytic
//!   surfaces with bands stated before measuring.
//! - Sphere contact is **not** the bilinear approximation: each
//!   cell is split into two triangles (fixed diagonal, stated
//!   below) and the sphere is tested against the triangles of the
//!   cells its XZ disc overlaps, reusing the exact
//!   closest-point-on-triangle query from `mesh`. Any triangle
//!   closer than the radius to the centre must overlap that disc,
//!   so the local window is exact for contact, not a heuristic.
//!   The triangulated surface and the bilinear surface differ by
//!   at most the interpolation error above; contact uses the
//!   triangles, sampling reports the bilinear patch, and both are
//!   labelled as what they are.
//! - Cell diagonal: from `(col, row)` to `(col+1, row+1)` in grid
//!   indices, wound so triangle normals point up (+Y side). The
//!   choice is fixed and deterministic; a saddle cell's two
//!   triangulations differ, and this one is the stated surface.
//! - Terrain is a static collider like `mesh`: evolution contact
//!   is the `colliders` contact-point solve (coupled normal +
//   Coulomb friction impulses with torque, warm-started).

use glam::DVec3;

use blackbird_core::scene::{MAX_RIGID_DIMENSION_M, MAX_RIGID_POSITION_M, MIN_RIGID_DIMENSION_M};

use crate::error::RigidError;
use crate::mesh::{closest_point_triangle, MeshContact};

/// Height-sample budget for one heightfield (rows × cols). Matches
/// the scene-level terrain budget in `blackbird-core`.
pub const MAX_HEIGHTFIELD_SAMPLES: usize = 1_000_000;

/// A static heightfield terrain collider. See the module docs for
/// the grid layout and the two surfaces (bilinear sample,
/// triangulated contact).
#[derive(Debug, Clone, PartialEq)]
pub struct Heightfield {
    /// World XZ of grid sample (row 0, col 0) [m].
    pub origin_xz_m: [f64; 2],
    /// Grid spacing [m] in X and Z, both positive.
    pub spacing_xz_m: [f64; 2],
    /// Number of samples along Z (>= 2).
    pub rows: usize,
    /// Number of samples along X (>= 2).
    pub cols: usize,
    /// Row-major heights [m], `rows * cols` entries.
    pub heights_m: Vec<f64>,
}

impl Heightfield {
    /// Builds a heightfield, refusing by name: fewer than 2 rows or
    /// columns, a sample count over budget, a heights length that
    /// is not `rows * cols`, non-finite heights/origin, and
    /// non-positive or non-finite spacing.
    pub fn new(
        origin_xz_m: [f64; 2],
        spacing_xz_m: [f64; 2],
        rows: usize,
        cols: usize,
        heights_m: Vec<f64>,
    ) -> Result<Self, RigidError> {
        let bad = |detail: String| RigidError::BadTerrain { detail };
        if rows < 2 || cols < 2 {
            return Err(bad(format!(
                "rows {rows} x cols {cols}: a heightfield needs at least 2x2 samples to \
                 have a surface"
            )));
        }
        let samples = rows.checked_mul(cols).ok_or_else(|| {
            bad(format!(
                "rows {rows} x cols {cols} overflows the sample count"
            ))
        })?;
        if samples > MAX_HEIGHTFIELD_SAMPLES {
            return Err(bad(format!(
                "{samples} height samples is over the {MAX_HEIGHTFIELD_SAMPLES} budget"
            )));
        }
        if heights_m.len() != samples {
            return Err(bad(format!(
                "heights_m has {} entries but rows {rows} x cols {cols} needs {samples}",
                heights_m.len()
            )));
        }
        // World-coordinate / spacing caps (adversarial cycle 7),
        // mirrored from preflight: origin or height at 1e308 and
        // spacing at 1e-308/1e308 validated clean and then NaN'd
        // the clamp or refused at run on non-finite energy.
        if origin_xz_m
            .iter()
            .any(|c| !c.is_finite() || c.abs() > MAX_RIGID_POSITION_M)
        {
            return Err(bad(format!(
                "origin_xz_m {origin_xz_m:?} is not finite or is past \
                 {MAX_RIGID_POSITION_M} m"
            )));
        }
        for (axis, spacing) in spacing_xz_m.iter().enumerate() {
            if !spacing.is_finite()
                || !(MIN_RIGID_DIMENSION_M..=MAX_RIGID_DIMENSION_M).contains(spacing)
            {
                return Err(bad(format!(
                    "spacing_xz_m[{axis}] {spacing} is outside \
                     {MIN_RIGID_DIMENSION_M}..={MAX_RIGID_DIMENSION_M} m"
                )));
            }
        }
        for (index, height) in heights_m.iter().enumerate() {
            if !height.is_finite() || height.abs() > MAX_RIGID_POSITION_M {
                return Err(bad(format!(
                    "heights_m[{index}] {height} is not finite or is past \
                     {MAX_RIGID_POSITION_M} m"
                )));
            }
        }
        Ok(Self {
            origin_xz_m,
            spacing_xz_m,
            rows,
            cols,
            heights_m,
        })
    }

    fn height_at(&self, row: usize, col: usize) -> f64 {
        self.heights_m[row * self.cols + col]
    }

    /// World position of grid sample (row, col).
    fn sample_position(&self, row: usize, col: usize) -> DVec3 {
        DVec3::new(
            self.origin_xz_m[0] + col as f64 * self.spacing_xz_m[0],
            self.height_at(row, col),
            self.origin_xz_m[1] + row as f64 * self.spacing_xz_m[1],
        )
    }

    /// Bilinear height and analytic patch normal at world `(x, z)`,
    /// or `None` outside the footprint. On the footprint boundary
    /// the edge cell is used (the surface includes its boundary).
    pub fn sample(&self, x_m: f64, z_m: f64) -> Option<(f64, DVec3)> {
        if !x_m.is_finite() || !z_m.is_finite() {
            return None;
        }
        let gx = (x_m - self.origin_xz_m[0]) / self.spacing_xz_m[0];
        let gz = (z_m - self.origin_xz_m[1]) / self.spacing_xz_m[1];
        if gx < 0.0 || gz < 0.0 || gx > (self.cols - 1) as f64 || gz > (self.rows - 1) as f64 {
            return None;
        }
        // Cell containing the point; the far boundary folds into
        // the last cell with local coordinate 1.
        let col = (gx.floor() as usize).min(self.cols - 2);
        let row = (gz.floor() as usize).min(self.rows - 2);
        let u = gx - col as f64;
        let v = gz - row as f64;
        let h00 = self.height_at(row, col);
        let h10 = self.height_at(row, col + 1);
        let h01 = self.height_at(row + 1, col);
        let h11 = self.height_at(row + 1, col + 1);
        let height = (h00 * (1.0 - u) + h10 * u) * (1.0 - v) + (h01 * (1.0 - u) + h11 * u) * v;
        // Exact partial derivatives of the bilinear patch.
        let dh_du = (h10 - h00) * (1.0 - v) + (h11 - h01) * v;
        let dh_dv = (h01 - h00) * (1.0 - u) + (h11 - h10) * u;
        let dh_dx = dh_du / self.spacing_xz_m[0];
        let dh_dz = dh_dv / self.spacing_xz_m[1];
        let normal = DVec3::new(-dh_dx, 1.0, -dh_dz).normalize();
        Some((height, normal))
    }

    /// Approximate signed distance from a point to the bilinear
    /// surface: `(y - h(x, z)) · n_y`, exact for a planar patch and
    /// a first-order approximation on a curved one. `None` outside
    /// the footprint. Used by the CCD sweep, where conservative
    /// advancement steps are additionally safety-factored; contact
    /// itself uses the exact triangulated query below.
    pub fn approx_signed_distance(&self, point_m: DVec3) -> Option<(f64, DVec3)> {
        let (height, normal) = self.sample(point_m.x, point_m.z)?;
        Some(((point_m.y - height) * normal.y, normal))
    }

    /// Exact sphere contact against the triangulated cells the
    /// sphere's XZ disc overlaps. `None` when separated or when
    /// the disc misses the footprint entirely.
    /// Cell window (col_lo, col_hi, row_lo, row_hi) overlapped by
    /// a sphere's XZ disc, clamped to the grid; `None` when the
    /// disc misses the footprint entirely (the clamped window
    /// would otherwise name edge cells).
    fn disc_cell_window(
        &self,
        centre_m: DVec3,
        radius_m: f64,
    ) -> Option<(usize, usize, usize, usize)> {
        if !centre_m.is_finite() || !radius_m.is_finite() || radius_m <= 0.0 {
            return None;
        }
        let cell_range = |centre: f64, origin: f64, spacing: f64, count: usize| {
            let lo = ((centre - radius_m - origin) / spacing).floor();
            let hi = ((centre + radius_m - origin) / spacing).floor();
            let lo = lo.clamp(0.0, (count - 2) as f64) as usize;
            let hi = hi.clamp(0.0, (count - 2) as f64) as usize;
            (lo, hi)
        };
        let max_x = self.origin_xz_m[0] + (self.cols - 1) as f64 * self.spacing_xz_m[0];
        let max_z = self.origin_xz_m[1] + (self.rows - 1) as f64 * self.spacing_xz_m[1];
        if centre_m.x + radius_m < self.origin_xz_m[0]
            || centre_m.x - radius_m > max_x
            || centre_m.z + radius_m < self.origin_xz_m[1]
            || centre_m.z - radius_m > max_z
        {
            return None;
        }
        let (col_lo, col_hi) = cell_range(
            centre_m.x,
            self.origin_xz_m[0],
            self.spacing_xz_m[0],
            self.cols,
        );
        let (row_lo, row_hi) = cell_range(
            centre_m.z,
            self.origin_xz_m[1],
            self.spacing_xz_m[1],
            self.rows,
        );
        Some((col_lo, col_hi, row_lo, row_hi))
    }

    /// Signed distance to the closest triangulated cell the
    /// sphere's XZ disc overlaps (refresh cycle 8): the
    /// geometric spawn-overlap depth measure. Unlike
    /// `sphere_contact`, which keeps the maximum-penetration
    /// triangle for the clamp push-out (a centre below a flat
    /// 1 m-cell terrain reads 0.91 m for a 0.2 m sphere sunk
    /// 0.1 m, because far triangles are farther below-side),
    /// this keeps the closest triangle, so penetration
    /// `radius - signed` is the true depth (0.3 m there) and
    /// matches the mesh closest-point convention and the
    /// preflight mirror. Ties keep the earlier triangle.
    pub fn closest_signed_distance_disc(&self, centre_m: DVec3, radius_m: f64) -> Option<f64> {
        let (col_lo, col_hi, row_lo, row_hi) = self.disc_cell_window(centre_m, radius_m)?;
        let mut best: Option<f64> = None;
        for row in row_lo..=row_hi {
            for col in col_lo..=col_hi {
                let p00 = self.sample_position(row, col);
                let p10 = self.sample_position(row, col + 1);
                let p01 = self.sample_position(row + 1, col);
                let p11 = self.sample_position(row + 1, col + 1);
                for (a, b, c) in [(p00, p11, p10), (p00, p01, p11)] {
                    let closest = closest_point_triangle(centre_m, a, b, c);
                    let delta = centre_m - closest;
                    let distance = delta.length();
                    let signed = if (b - a).cross(c - a).dot(delta) < 0.0 {
                        -distance
                    } else {
                        distance
                    };
                    if best.is_none_or(|prev: f64| signed.abs() < prev.abs()) {
                        best = Some(signed);
                    }
                }
            }
        }
        best
    }

    /// Triangulated cells overlapping the XZ window
    /// `[min_xz, max_xz]` (cycle 9 box/capsule CCD candidate set),
    /// in row-major cell order, same fixed diagonal and winding as
    /// `sphere_contact`. `None` when the window misses the
    /// footprint entirely or covers more than `max_cells` cells
    /// (the caller then falls back to a labelled conservative
    /// bound instead of materialising an unbounded window).
    pub(crate) fn triangles_in_xz_window(
        &self,
        min_xz_m: [f64; 2],
        max_xz_m: [f64; 2],
        max_cells: usize,
    ) -> Option<Vec<[DVec3; 3]>> {
        if !min_xz_m.iter().chain(&max_xz_m).all(|c| c.is_finite()) {
            return None;
        }
        let max_x = self.origin_xz_m[0] + (self.cols - 1) as f64 * self.spacing_xz_m[0];
        let max_z = self.origin_xz_m[1] + (self.rows - 1) as f64 * self.spacing_xz_m[1];
        if max_xz_m[0] < self.origin_xz_m[0]
            || min_xz_m[0] > max_x
            || max_xz_m[1] < self.origin_xz_m[1]
            || min_xz_m[1] > max_z
        {
            return None;
        }
        let cell_range = |lo: f64, hi: f64, origin: f64, spacing: f64, count: usize| {
            let lo = ((lo - origin) / spacing)
                .floor()
                .clamp(0.0, (count - 2) as f64) as usize;
            let hi = ((hi - origin) / spacing)
                .floor()
                .clamp(0.0, (count - 2) as f64) as usize;
            (lo, hi)
        };
        let (col_lo, col_hi) = cell_range(
            min_xz_m[0],
            max_xz_m[0],
            self.origin_xz_m[0],
            self.spacing_xz_m[0],
            self.cols,
        );
        let (row_lo, row_hi) = cell_range(
            min_xz_m[1],
            max_xz_m[1],
            self.origin_xz_m[1],
            self.spacing_xz_m[1],
            self.rows,
        );
        let cells = (col_hi - col_lo + 1).checked_mul(row_hi - row_lo + 1)?;
        if cells > max_cells {
            return None;
        }
        let mut triangles = Vec::with_capacity(cells * 2);
        for row in row_lo..=row_hi {
            for col in col_lo..=col_hi {
                let p00 = self.sample_position(row, col);
                let p10 = self.sample_position(row, col + 1);
                let p01 = self.sample_position(row + 1, col);
                let p11 = self.sample_position(row + 1, col + 1);
                triangles.push([p00, p11, p10]);
                triangles.push([p00, p01, p11]);
            }
        }
        Some(triangles)
    }

    /// Grid sample positions whose XZ lies in
    /// `[min_xz_m, max_xz_m]`, row-major (cycle 10 vertex-in-face
    /// contact query: a terrain peak node inside a box face, which
    /// corner sampling misses — the bilinear surface's peaks are
    /// at nodes). At most `max_nodes` samples are returned: a
    /// window past the cap is scanned on a deterministic stride
    /// covering the whole window, so a peak between strided nodes
    /// can be missed — the labelled residual of the bounded scan
    /// (see `colliders`). Empty when the window misses the
    /// footprint.
    pub(crate) fn nodes_in_xz_window(
        &self,
        min_xz_m: [f64; 2],
        max_xz_m: [f64; 2],
        max_nodes: usize,
    ) -> Vec<DVec3> {
        if !min_xz_m.iter().chain(&max_xz_m).all(|c| c.is_finite()) || max_nodes == 0 {
            return Vec::new();
        }
        let max_x = self.origin_xz_m[0] + (self.cols - 1) as f64 * self.spacing_xz_m[0];
        let max_z = self.origin_xz_m[1] + (self.rows - 1) as f64 * self.spacing_xz_m[1];
        if max_xz_m[0] < self.origin_xz_m[0]
            || min_xz_m[0] > max_x
            || max_xz_m[1] < self.origin_xz_m[1]
            || min_xz_m[1] > max_z
        {
            return Vec::new();
        }
        let range = |lo: f64, hi: f64, origin: f64, spacing: f64, count: usize| {
            let lo = ((lo - origin) / spacing)
                .ceil()
                .clamp(0.0, (count - 1) as f64);
            let hi = ((hi - origin) / spacing)
                .floor()
                .clamp(0.0, (count - 1) as f64);
            (lo as usize, hi as usize)
        };
        let (col_lo, col_hi) = range(
            min_xz_m[0],
            max_xz_m[0],
            self.origin_xz_m[0],
            self.spacing_xz_m[0],
            self.cols,
        );
        let (row_lo, row_hi) = range(
            min_xz_m[1],
            max_xz_m[1],
            self.origin_xz_m[1],
            self.spacing_xz_m[1],
            self.rows,
        );
        if col_lo > col_hi || row_lo > row_hi {
            return Vec::new();
        }
        let cols = col_hi - col_lo + 1;
        let rows = row_hi - row_lo + 1;
        // Stride so the strided grid fits the cap, covering the
        // whole window rather than one corner of it.
        let mut stride = 1usize;
        while (rows.div_ceil(stride)).saturating_mul(cols.div_ceil(stride)) > max_nodes {
            stride += 1;
        }
        let mut nodes = Vec::new();
        let mut row = row_lo;
        while row <= row_hi {
            let mut col = col_lo;
            while col <= col_hi {
                nodes.push(self.sample_position(row, col));
                col += stride;
            }
            row += stride;
        }
        nodes
    }

    pub fn sphere_contact(&self, centre_m: DVec3, radius_m: f64) -> Option<MeshContact> {
        let (col_lo, col_hi, row_lo, row_hi) = self.disc_cell_window(centre_m, radius_m)?;
        let mut best: Option<MeshContact> = None;
        for row in row_lo..=row_hi {
            for col in col_lo..=col_hi {
                let p00 = self.sample_position(row, col);
                let p10 = self.sample_position(row, col + 1);
                let p01 = self.sample_position(row + 1, col);
                let p11 = self.sample_position(row + 1, col + 1);
                // Fixed diagonal p00-p11, wound for +Y normals:
                // (p00, p11, p10) and (p00, p01, p11) both have
                // (b-a)x(c-a) with positive Y for a flat cell.
                for (a, b, c) in [(p00, p11, p10), (p00, p01, p11)] {
                    let closest = closest_point_triangle(centre_m, a, b, c);
                    let delta = centre_m - closest;
                    let distance = delta.length();
                    let face_normal = (b - a).cross(c - a).normalize();
                    let side = face_normal.dot(delta);
                    let signed = if side < 0.0 { -distance } else { distance };
                    if signed >= radius_m {
                        continue;
                    }
                    let normal = if distance > 0.0 {
                        if side < 0.0 {
                            -delta / distance
                        } else {
                            delta / distance
                        }
                    } else {
                        face_normal
                    };
                    let contact = MeshContact {
                        point_m: closest,
                        normal,
                        penetration_m: radius_m - signed,
                        triangle: row * (self.cols - 1) + col,
                    };
                    if best.is_none_or(|prev| contact.penetration_m > prev.penetration_m) {
                        best = Some(contact);
                    }
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_from_fn(
        rows: usize,
        cols: usize,
        spacing: f64,
        f: impl Fn(f64, f64) -> f64,
    ) -> Heightfield {
        let mut heights = Vec::new();
        for row in 0..rows {
            for col in 0..cols {
                heights.push(f(col as f64 * spacing, row as f64 * spacing));
            }
        }
        Heightfield::new([0.0, 0.0], [spacing, spacing], rows, cols, heights)
            .expect("analytic grid")
    }

    /// R8 gate (band stated before measuring): a linear surface is
    /// reproduced by bilinear sampling to 1e-12 in height and
    /// normal, at arbitrary interior points.
    #[test]
    fn linear_surface_sampled_exactly() {
        // h = 0.3x - 0.2z + 1.5; analytic normal from gradient.
        let terrain = grid_from_fn(9, 9, 0.5, |x, z| 0.3 * x - 0.2 * z + 1.5);
        let expected_normal = DVec3::new(-0.3, 1.0, 0.2).normalize();
        for (x, z) in [
            (0.13, 0.71),
            (1.7, 2.3),
            (3.99, 0.01),
            (2.0, 2.0),
            (0.0, 4.0),
        ] {
            let (height, normal) = terrain.sample(x, z).expect("inside footprint");
            let analytic = 0.3 * x - 0.2 * z + 1.5;
            assert!(
                (height - analytic).abs() <= 1e-12,
                "height {height} vs analytic {analytic} at ({x}, {z})"
            );
            assert!(
                (normal - expected_normal).length() <= 1e-12,
                "normal {normal} vs analytic {expected_normal}"
            );
        }
        // Outside the footprint: no terrain, stated as None.
        assert!(terrain.sample(-0.01, 2.0).is_none());
        assert!(terrain.sample(2.0, 4.01).is_none());
        assert!(terrain.sample(f64::NAN, 2.0).is_none());
    }

    /// R8 gate (bands stated before measuring): for the quadratic
    /// surface h = 0.1x² sampled at spacing 0.5 m, bilinear height
    /// error is at most (spacing²/8)·|h''| = 0.00625 m (band
    /// 0.0063 m) and slope error at most (spacing/2)·|h''| = 0.05
    /// (band 0.06 in dh/dx), measured over a dense sweep of the
    /// footprint.
    #[test]
    fn quadratic_surface_within_bilinear_error_bounds() {
        let terrain = grid_from_fn(9, 17, 0.5, |x, _z| 0.1 * x * x);
        let mut max_height_error = 0.0_f64;
        let mut max_slope_error = 0.0_f64;
        for i in 0..=800 {
            let x = i as f64 * 0.01;
            let (height, normal) = terrain.sample(x, 1.3).expect("inside");
            max_height_error = max_height_error.max((height - 0.1 * x * x).abs());
            // Recover dh/dx from the normal: n = (-s, 1, 0)/|..|.
            let slope = -normal.x / normal.y;
            max_slope_error = max_slope_error.max((slope - 0.2 * x).abs());
        }
        assert!(
            max_height_error <= 0.0063,
            "bilinear height error {max_height_error} over the 0.0063 band"
        );
        assert!(
            max_slope_error <= 0.06,
            "bilinear slope error {max_slope_error} over the 0.06 band"
        );
        // The error is real, not a degenerate pass: cell-centre
        // error for this surface is exactly the bound.
        assert!(max_height_error > 0.006, "measured {max_height_error}");
    }

    #[test]
    fn sphere_contact_flat_and_slope_and_edge() {
        let flat = grid_from_fn(5, 5, 1.0, |_x, _z| 0.0);
        let contact = flat
            .sphere_contact(DVec3::new(2.0, 0.3, 2.0), 0.5)
            .expect("contact");
        assert!((contact.penetration_m - 0.2).abs() < 1e-12);
        assert!((contact.normal - DVec3::Y).length() < 1e-12);
        assert!(flat
            .sphere_contact(DVec3::new(2.0, 1.0, 2.0), 0.5)
            .is_none());
        // Disc misses the footprint: no contact even below y=0.
        assert!(flat
            .sphere_contact(DVec3::new(10.0, -1.0, 2.0), 0.5)
            .is_none());
        // Slope h = x: sphere centre on the surface line at
        // (2, 2, 2) is inside by the radius; push-out normal is the
        // slope normal (-1, 1, 0)/sqrt(2).
        let slope = grid_from_fn(5, 5, 1.0, |x, _z| x);
        let contact = slope
            .sphere_contact(DVec3::new(2.0, 2.0, 2.0), 0.5)
            .expect("slope contact");
        assert!((contact.penetration_m - 0.5).abs() < 1e-9);
        let expected = DVec3::new(-1.0, 1.0, 0.0).normalize();
        assert!(
            (contact.normal - expected).length() < 1e-9,
            "normal {} vs {expected}",
            contact.normal
        );
    }

    #[test]
    fn invalid_heightfields_are_refused_by_name() {
        for (rows, cols, heights) in [
            (1, 4, vec![0.0; 4]),
            (4, 1, vec![0.0; 4]),
            (3, 3, vec![0.0; 8]),
            (2, 2, vec![0.0, f64::NAN, 0.0, 0.0]),
        ] {
            let err = Heightfield::new([0.0, 0.0], [1.0, 1.0], rows, cols, heights)
                .expect_err("invalid heightfield must be refused");
            assert!(matches!(err, RigidError::BadTerrain { .. }), "{err}");
        }
        for spacing in [[0.0, 1.0], [1.0, -1.0], [f64::INFINITY, 1.0]] {
            assert!(Heightfield::new([0.0, 0.0], spacing, 2, 2, vec![0.0; 4]).is_err());
        }
        assert!(Heightfield::new([f64::NAN, 0.0], [1.0, 1.0], 2, 2, vec![0.0; 4]).is_err());
        // Adversarial cycle 7 world-coordinate/spacing caps.
        assert!(Heightfield::new([1e308, 0.0], [1.0, 1.0], 2, 2, vec![0.0; 4]).is_err());
        assert!(Heightfield::new([0.0, 0.0], [1.0, 1.0], 2, 2, vec![1e308; 4]).is_err());
        assert!(Heightfield::new([0.0, 0.0], [1e-308, 1.0], 2, 2, vec![0.0; 4]).is_err());
        assert!(Heightfield::new([0.0, 0.0], [1e308, 1.0], 2, 2, vec![0.0; 4]).is_err());
        assert!(Heightfield::new([1e6, 0.0], [1.0, 1.0], 2, 2, vec![0.0; 4]).is_ok());
    }
}
