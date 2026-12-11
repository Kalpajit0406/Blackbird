//! Terrain heightfield and ground-contact models (Job D).
//!
//! - `Terrain`: analytic hill field + optional imported height grid, with
//!   bilinear sampling and a triangulated mesh builder (for GLB/Stl output
//!   and the viewport).
//! - Hard ground: penalty contact with Coulomb friction (normal force
//!   k*z_pen, tangential force bounded by mu*N).
//! - Soft soil: Bekker pressure-sinkage p = (k_c/b + k_phi) * z^n and
//!   Janosi shear traction tau = (c + p*tan(phi)) * (1 - exp(-j/K)).
//!   Wheel forces use a rectangular contact patch (width b, length l).
//!
//! References: Bekker, "Theory of Land Locomotion" (1969); Janosi & Hanamoto
//! (1960). No maintained Rust Bekker library was found in the audit research,
//! so the model is implemented here from the published equations.

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum TerrainError {
    #[error("terrain grid must be at least 2x2, got {nx}x{ny}")]
    GridTooSmall { nx: usize, ny: usize },
    #[error("terrain grid is {nx}x{ny} = {} samples, but {samples} heights were given", nx * ny)]
    GridSizeMismatch {
        nx: usize,
        ny: usize,
        samples: usize,
    },
    #[error("terrain extent must be positive and finite, got {0} m")]
    BadExtent(f64),
    #[error("terrain heights contain a non-finite value")]
    NonFiniteHeight,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Terrain {
    /// Domain extent [m] in x and y (square, centred at origin).
    pub extent_m: f64,
    pub nx: usize,
    pub ny: usize,
    /// Heights [m], row-major (iy * nx + ix).
    pub heights: Vec<f64>,
    /// Analytic hill amplitude [m] used when no grid was imported.
    pub hill_amplitude_m: f64,
    pub hill_wavelength_m: f64,
    pub seed: u64,
}

impl Terrain {
    pub fn analytic(extent_m: f64, nx: usize, ny: usize, amplitude_m: f64, wavelength_m: f64, seed: u64) -> Self {
        let mut t = Terrain {
            extent_m,
            nx: nx.max(2),
            ny: ny.max(2),
            heights: Vec::new(),
            hill_amplitude_m: amplitude_m,
            hill_wavelength_m: wavelength_m.max(0.1),
            seed,
        };
        t.heights.resize(t.nx * t.ny, 0.0);
        for iy in 0..t.ny {
            for ix in 0..t.nx {
                let (x, y) = t.xy(ix, iy);
                t.heights[iy * t.nx + ix] = t.analytic_height(x, y);
            }
        }
        t
    }

    fn analytic_height(&self, x: f64, y: f64) -> f64 {
        let k = 2.0 * std::f64::consts::PI / self.hill_wavelength_m;
        let a = self.hill_amplitude_m;
        // Deterministic multi-sine field (smooth, no imported data needed).
        let p1 = (self.seed % 7) as f64 * 0.7;
        let p2 = (self.seed % 5) as f64 * 1.3;
        a * (0.55 * (k * x + p1).sin() * (0.8 * k * y + p2).cos()
            + 0.30 * (1.7 * k * x - 0.6 * k * y).sin()
            + 0.15 * (2.9 * k * y + 1.1 * k * x).sin())
    }

    /// Builds a terrain from an imported height grid. A grid smaller than
    /// 2x2 or with the wrong number of samples is a structured error, not a
    /// panic (the sampler indexes `nx - 2` and `ny - 2`).
    pub fn from_grid(
        extent_m: f64,
        heights: Vec<f64>,
        nx: usize,
        ny: usize,
    ) -> Result<Self, TerrainError> {
        if nx < 2 || ny < 2 {
            return Err(TerrainError::GridTooSmall { nx, ny });
        }
        if heights.len() != nx * ny {
            return Err(TerrainError::GridSizeMismatch {
                nx,
                ny,
                samples: heights.len(),
            });
        }
        if !extent_m.is_finite() || extent_m <= 0.0 {
            return Err(TerrainError::BadExtent(extent_m));
        }
        if heights.iter().any(|h| !h.is_finite()) {
            return Err(TerrainError::NonFiniteHeight);
        }
        Ok(Terrain { extent_m, nx, ny, heights, hill_amplitude_m: 0.0, hill_wavelength_m: 1.0, seed: 0 })
    }

    pub fn xy(&self, ix: usize, iy: usize) -> (f64, f64) {
        let x = -self.extent_m * 0.5 + self.extent_m * ix as f64 / (self.nx - 1) as f64;
        let y = -self.extent_m * 0.5 + self.extent_m * iy as f64 / (self.ny - 1) as f64;
        (x, y)
    }

    /// Bilinear height at (x, y); clamped at the domain edge.
    pub fn height_at(&self, x: f64, y: f64) -> f64 {
        let fx = ((x + self.extent_m * 0.5) / self.extent_m * (self.nx - 1) as f64).clamp(0.0, (self.nx - 1) as f64);
        let fy = ((y + self.extent_m * 0.5) / self.extent_m * (self.ny - 1) as f64).clamp(0.0, (self.ny - 1) as f64);
        let ix = (fx.floor() as usize).min(self.nx - 2);
        let iy = (fy.floor() as usize).min(self.ny - 2);
        let tx = fx - ix as f64;
        let ty = fy - iy as f64;
        let h00 = self.heights[iy * self.nx + ix];
        let h10 = self.heights[iy * self.nx + ix + 1];
        let h01 = self.heights[(iy + 1) * self.nx + ix];
        let h11 = self.heights[(iy + 1) * self.nx + ix + 1];
        (h00 * (1.0 - tx) + h10 * tx) * (1.0 - ty) + (h01 * (1.0 - tx) + h11 * tx) * ty
    }

    /// Analytic bump profile for a road test (raised cosine hump).
    pub fn bump_height(x: f64, height_m: f64, half_width_m: f64) -> f64 {
        if x.abs() >= half_width_m {
            0.0
        } else {
            height_m * 0.5 * (1.0 + (std::f64::consts::PI * x / half_width_m).cos())
        }
    }

    /// Triangulated mesh ((positions, triangles)) for export/display.
    pub fn mesh(&self) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let mut pos = Vec::with_capacity(self.nx * self.ny);
        for iy in 0..self.ny {
            for ix in 0..self.nx {
                let (x, y) = self.xy(ix, iy);
                pos.push([x, y, self.heights[iy * self.nx + ix]]);
            }
        }
        let mut tris = Vec::with_capacity((self.nx - 1) * (self.ny - 1) * 2);
        for iy in 0..self.ny - 1 {
            for ix in 0..self.nx - 1 {
                let a = iy * self.nx + ix;
                let b = a + 1;
                let c = a + self.nx;
                let d = c + 1;
                tris.push([a, b, d]);
                tris.push([a, d, c]);
            }
        }
        (pos, tris)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum GroundMaterial {
    Hard {
        /// Penalty stiffness [N/m].
        stiffness_n_m: f64,
        /// Coulomb friction coefficient.
        friction_mu: f64,
    },
    SoftSoil {
        /// Cohesive modulus k_c [N/m^(n+1)].
        k_c: f64,
        /// Frictional modulus k_phi [N/m^(n+2)].
        k_phi: f64,
        /// Sinkage exponent n.
        exponent_n: f64,
        /// Cohesion c [Pa].
        cohesion_pa: f64,
        /// Internal friction angle phi [rad].
        friction_angle_rad: f64,
        /// Shear deformation modulus K [m].
        shear_modulus_k_m: f64,
    },
}

impl GroundMaterial {
    pub fn hard_default() -> Self {
        GroundMaterial::Hard { stiffness_n_m: 200_000.0, friction_mu: 0.7 }
    }

    /// Typical moist loam (Bekker, "Theory of Land Locomotion" tables):
    /// k_c = 1.01e4 N/m^{n+1}, k_phi = 1.032e6 N/m^{n+2}, n = 1.1,
    /// c = 1.04e4 Pa, phi = 22 deg, K = 0.025 m.
    pub fn loam_default() -> Self {
        GroundMaterial::SoftSoil {
            k_c: 1.01e4,
            k_phi: 1.032e6,
            exponent_n: 1.1,
            cohesion_pa: 1.04e4,
            friction_angle_rad: 22.0_f64.to_radians(),
            shear_modulus_k_m: 0.025,
        }
    }

    pub fn is_soft(&self) -> bool {
        matches!(self, GroundMaterial::SoftSoil { .. })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ContactResult {
    /// Normal force pushing the wheel/foot up [N] (>= 0).
    pub normal_n: f64,
    /// Sinkage (penetration) depth [m] (0 on hard ground at rest load, small under load).
    pub sinkage_m: f64,
    /// Tangential (traction/braking) force available/applied [N].
    pub tangential_n: f64,
}

/// Bekker pressure at sinkage z for patch width b.
pub fn bekker_pressure(g: &GroundMaterial, z_m: f64, patch_width_m: f64) -> f64 {
    match *g {
        GroundMaterial::SoftSoil { k_c, k_phi, exponent_n, .. } => {
            if z_m <= 0.0 {
                0.0
            } else {
                (k_c / patch_width_m.max(1e-6) + k_phi) * z_m.powf(exponent_n)
            }
        }
        GroundMaterial::Hard { .. } => 0.0,
    }
}

/// Sinkage under a vertical load W on a rectangular patch (b x l):
/// solves Bekker pressure * area = W for z (bisection, monotone).
pub fn sinkage_for_load(g: &GroundMaterial, load_n: f64, width_m: f64, length_m: f64) -> f64 {
    match *g {
        GroundMaterial::Hard { stiffness_n_m, .. } => load_n.max(0.0) / stiffness_n_m.max(1.0),
        GroundMaterial::SoftSoil { .. } => {
            if load_n <= 0.0 {
                return 0.0;
            }
            let area = width_m * length_m;
            let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                let f = bekker_pressure(g, mid, width_m) * area;
                if f < load_n { lo = mid; } else { hi = mid; }
            }
            0.5 * (lo + hi)
        }
    }
}

/// Janosi shear traction integrated over shear displacement j (slip path).
pub fn janosi_traction(g: &GroundMaterial, pressure_pa: f64, shear_disp_m: f64) -> f64 {
    match *g {
        GroundMaterial::SoftSoil { cohesion_pa, friction_angle_rad, shear_modulus_k_m, .. } => {
            let tau_max = cohesion_pa + pressure_pa * friction_angle_rad.tan();
            tau_max * (1.0 - (-shear_disp_m.max(0.0) / shear_modulus_k_m.max(1e-6)).exp())
        }
        GroundMaterial::Hard { .. } => 0.0,
    }
}

/// Slip speed at which regularized Coulomb friction reaches `tanh(1) = 76%` of
/// its bound [m/s]. Small enough that a rolling tyre is at full traction,
/// large enough to keep the explicit contact step from chattering.
pub const FRICTION_REGULARIZATION_M_S: f64 = 0.05;

/// Shear-displacement modulus used by the soft-soil velocity ramp [m/s]:
/// traction reaches `1 - e^-1 = 63%` of the Janosi value at this slip speed.
pub const SOFT_SOIL_SLIP_RAMP_M_S: f64 = 0.5;

/// Evaluate ground reaction for a wheel/foot at (x, y) resting with its
/// contact point at height `point_z` above the terrain datum, moving with
/// tangential slip velocity `slip_m_s` (positive = driving forward).
/// `slip_path_m` is the accumulated shear displacement (used by Janosi).
/// On hard ground the friction bound is `mu * N` from the current penetration,
/// so a wheel that is not touching the ground has no traction.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_contact(
    terrain: &Terrain,
    g: &GroundMaterial,
    x: f64,
    y: f64,
    point_z: f64,
    width_m: f64,
    length_m: f64,
    slip_m_s: f64,
    slip_path_m: f64,
) -> ContactResult {
    let ground_z = terrain.height_at(x, y);
    let pen = ground_z - point_z; // > 0 means below ground surface
    match *g {
        GroundMaterial::Hard { stiffness_n_m, friction_mu } => {
            let normal = if pen > 0.0 { stiffness_n_m * pen } else { 0.0 };
            // Regularized Coulomb friction: F = -mu N tanh(v / v_ref).
            // Bounded by mu*N, zero at zero slip, smooth through zero.
            let tangential =
                -friction_mu * normal * (slip_m_s / FRICTION_REGULARIZATION_M_S).tanh();
            ContactResult { normal_n: normal, sinkage_m: pen.max(0.0), tangential_n: tangential }
        }
        GroundMaterial::SoftSoil { .. } => {
            // Sinkage sets pressure; contact exists where the pad intersects soil.
            let z = pen.max(0.0);
            let p = bekker_pressure(g, z, width_m);
            let normal = p * width_m * length_m;
            let tau = janosi_traction(g, p, slip_path_m.max(0.0));
            // The velocity ramp only removes the zero-slip singularity; the
            // magnitude still comes from the Janosi shear-displacement law.
            let ramp = 1.0 - (-slip_m_s.abs() / SOFT_SOIL_SLIP_RAMP_M_S).exp();
            let tangential = tau * width_m * length_m * ramp * slip_m_s.signum();
            ContactResult { normal_n: normal, sinkage_m: z, tangential_n: tangential }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat() -> Terrain {
        Terrain::analytic(20.0, 21, 21, 0.0, 10.0, 0)
    }

    #[test]
    fn hard_ground_no_sinkage_under_static_load() {
        let g = GroundMaterial::hard_default();
        let z = sinkage_for_load(&g, 500.0, 0.1, 0.2);
        if let GroundMaterial::Hard { stiffness_n_m, .. } = g {
            assert!((z - 500.0 / stiffness_n_m).abs() < 1e-12);
        }
        let t = flat();
        // Point exactly at ground height: no penetration, no force.
        let r = evaluate_contact(&t, &g, 0.0, 0.0, 0.0, 0.1, 0.2, 0.0, 0.0);
        assert!((r.normal_n).abs() < 1e-9 && r.sinkage_m.abs() < 1e-12);
        // 1 cm penetration gives k*0.01 N.
        let r2 = evaluate_contact(&t, &g, 0.0, 0.0, -0.01, 0.1, 0.2, 0.0, 0.0);
        assert!((r2.normal_n - 2000.0).abs() < 1e-6, "{}", r2.normal_n);
    }

    #[test]
    fn bekker_sinkage_matches_analytic() {
        let g = GroundMaterial::loam_default();
        let (w_n, l_m) = (500.0_f64, 0.12_f64);
        let (b, l) = (0.10_f64, 0.20_f64);
        let z = sinkage_for_load(&g, w_n, b, l);
        // Analytic inverse: z = (p / (kc/b + kphi))^(1/n), p = W/(b*l).
        if let GroundMaterial::SoftSoil { k_c, k_phi, exponent_n, .. } = g {
            let p = w_n / (b * l);
            let z_an = (p / (k_c / b + k_phi)).powf(1.0 / exponent_n);
            assert!((z - z_an).abs() / z_an < 0.02, "sinkage {z} vs analytic {z_an}");
        }
        let _ = (w_n, l_m);
        assert!(z > 0.005 && z < 0.5, "plausible loam sinkage {z}");
    }

    #[test]
    fn janosi_traction_monotone_and_bounded() {
        let g = GroundMaterial::loam_default();
        let p = 50_000.0;
        let t0 = janosi_traction(&g, p, 0.0);
        let t1 = janosi_traction(&g, p, 0.025);
        let t2 = janosi_traction(&g, p, 0.25);
        assert!(t0.abs() < 1e-9);
        assert!(t1 > 0.5 * t2 && t1 < t2);
        if let GroundMaterial::SoftSoil { cohesion_pa, friction_angle_rad, .. } = g {
            let tmax = cohesion_pa + p * friction_angle_rad.tan();
            assert!(t2 <= tmax && t2 > 0.999 * tmax, "{t2} vs {tmax}");
        }
    }

    #[test]
    fn terrain_bilinear_and_bump() {
        let t = Terrain::analytic(10.0, 11, 11, 0.3, 5.0, 42);
        let h = t.height_at(0.0, 0.0);
        assert!(h.is_finite() && h.abs() <= 0.3);
        // Grid nodes reproduce exactly.
        let (x, y) = t.xy(5, 5);
        assert!((t.height_at(x, y) - t.heights[5 * t.nx + 5]).abs() < 1e-12);
        assert!((Terrain::bump_height(0.0, 0.08, 0.5) - 0.08).abs() < 1e-12);
        assert!(Terrain::bump_height(0.6, 0.08, 0.5).abs() < 1e-12);
        let (pos, tris) = t.mesh();
        assert_eq!(pos.len(), 121);
        assert_eq!(tris.len(), 200);
    }

    #[test]
    fn soft_contact_sinkage_grows_with_load() {
        let t = flat();
        let g = GroundMaterial::loam_default();
        let a = evaluate_contact(&t, &g, 0.0, 0.0, -0.02, 0.10, 0.20, 0.0, 0.0);
        let b = evaluate_contact(&t, &g, 0.0, 0.0, -0.08, 0.10, 0.20, 0.0, 0.0);
        assert!(b.normal_n > a.normal_n && a.normal_n > 0.0);
        assert!((a.sinkage_m - 0.02).abs() < 1e-12);
    }

    #[test]
    fn hard_ground_friction_is_regularized_coulomb() {
        let t = flat();
        let g = GroundMaterial::hard_default();
        let mu = if let GroundMaterial::Hard { friction_mu, .. } = g { friction_mu } else { 0.0 };
        // 1 cm penetration -> 2000 N normal, 1400 N friction bound.
        let n = 2000.0;
        let idle = evaluate_contact(&t, &g, 0.0, 0.0, -0.01, 0.1, 0.2, 0.0, 0.0);
        assert!(idle.tangential_n.abs() < 1e-12, "zero slip must give zero traction");
        let slow = evaluate_contact(&t, &g, 0.0, 0.0, -0.01, 0.1, 0.2, 0.01, 0.0);
        let fast = evaluate_contact(&t, &g, 0.0, 0.0, -0.01, 0.1, 0.2, 5.0, 0.0);
        assert!(slow.tangential_n < 0.0 && fast.tangential_n < 0.0, "driving slip resists");
        assert!(slow.tangential_n.abs() < fast.tangential_n.abs(), "monotone in slip");
        assert!(fast.tangential_n.abs() <= mu * n + 1e-9, "bounded by mu*N");
        assert!(
            (fast.tangential_n.abs() - mu * n).abs() < 1e-6,
            "large slip must saturate at mu*N = {}, got {}",
            mu * n,
            fast.tangential_n.abs()
        );
        // No penetration -> no normal force -> no friction, however fast the slip.
        let airborne = evaluate_contact(&t, &g, 0.0, 0.0, 0.5, 0.1, 0.2, 5.0, 0.0);
        assert!(airborne.normal_n.abs() < 1e-12 && airborne.tangential_n.abs() < 1e-12);
    }

    #[test]
    fn imported_grid_rejects_bad_shapes_without_panicking() {
        assert!(matches!(
            Terrain::from_grid(10.0, vec![0.0], 1, 1),
            Err(TerrainError::GridTooSmall { .. })
        ));
        assert!(matches!(
            Terrain::from_grid(10.0, vec![0.0; 5], 2, 2),
            Err(TerrainError::GridSizeMismatch { samples: 5, .. })
        ));
        assert!(Terrain::from_grid(10.0, vec![0.0; 4], 2, 2).is_ok());
        assert!(matches!(
            Terrain::from_grid(0.0, vec![0.0; 4], 2, 2),
            Err(TerrainError::BadExtent(_))
        ));
        assert!(matches!(
            Terrain::from_grid(10.0, vec![f64::NAN; 4], 2, 2),
            Err(TerrainError::NonFiniteHeight)
        ));
    }
}
