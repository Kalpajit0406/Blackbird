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
    #[error(
        "terrain grid {nx}x{ny} exceeds the {max}-sample budget: the heightfield is \
         allocated in full, so an unbounded grid aborts the process instead of \
         refusing; reduce nx/ny (shipped cases use at most 64x64)"
    )]
    GridTooLarge { nx: usize, ny: usize, max: usize },
    #[error("terrain grid is {nx}x{ny} = {} samples, but {samples} heights were given", nx.saturating_mul(*ny))]
    GridSizeMismatch {
        nx: usize,
        ny: usize,
        samples: usize,
    },
    #[error("terrain extent must be positive and finite, got {0} m")]
    BadExtent(f64),
    #[error("terrain hill amplitude must be finite and non-negative, got {0} m")]
    BadAmplitude(f64),
    #[error(
        "terrain hill wavelength must be finite and positive, got {0} m; a zero or negative \
         wavelength has no wave number"
    )]
    BadWavelength(f64),
    #[error("terrain heights contain a non-finite value")]
    NonFiniteHeight,
    #[error(
        "ground material field `{field}` must be {reason}, got {value}; a contact model cannot \
         divide by or scale with this value"
    )]
    BadGroundMaterial {
        field: &'static str,
        value: f64,
        reason: &'static str,
    },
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
    /// Analytic multi-sine hill field over a square domain.
    ///
    /// Refuses rather than silently correcting: the old body applied
    /// `nx.max(2)`, `ny.max(2)` and `wavelength_m.max(0.1)`, so a caller asking
    /// for a 1x1 grid or a 1 mm wavelength got a different terrain than the one
    /// it specified and had no way to find out.
    pub fn analytic(
        extent_m: f64,
        nx: usize,
        ny: usize,
        amplitude_m: f64,
        wavelength_m: f64,
        seed: u64,
    ) -> Result<Self, TerrainError> {
        if nx < 2 || ny < 2 {
            return Err(TerrainError::GridTooSmall { nx, ny });
        }
        // The heights vector is allocated in full below, and preflight
        // builds the terrain to validate it — a 100000x100000 scene
        // grid aborted `scene validate` itself trying to allocate
        // 80 GB (adversarial cycle 5). Refuse by name instead.
        if nx
            .checked_mul(ny)
            .is_none_or(|n| n > crate::scene::MAX_TERRAIN_SAMPLES)
        {
            return Err(TerrainError::GridTooLarge {
                nx,
                ny,
                max: crate::scene::MAX_TERRAIN_SAMPLES,
            });
        }
        if !extent_m.is_finite() || extent_m <= 0.0 {
            return Err(TerrainError::BadExtent(extent_m));
        }
        if !amplitude_m.is_finite() || amplitude_m < 0.0 {
            return Err(TerrainError::BadAmplitude(amplitude_m));
        }
        if !wavelength_m.is_finite() || wavelength_m <= 0.0 {
            return Err(TerrainError::BadWavelength(wavelength_m));
        }
        let mut t = Terrain {
            extent_m,
            nx,
            ny,
            heights: Vec::new(),
            hill_amplitude_m: amplitude_m,
            hill_wavelength_m: wavelength_m,
            seed,
        };
        t.heights.resize(t.nx * t.ny, 0.0);
        for iy in 0..t.ny {
            for ix in 0..t.nx {
                let (x, y) = t.xy(ix, iy);
                t.heights[iy * t.nx + ix] = t.analytic_height(x, y);
            }
        }
        Ok(t)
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
        if nx.checked_mul(ny) != Some(heights.len()) {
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

/// Fraction of a ridge's surface slope that is still present at height `z` [m],
/// over a ridge of wavelength `wavelength_m`.
///
/// Flow over a sinusoidal ridge is the textbook small-perturbation problem: the
/// induced vertical velocity decays as `exp(-2*pi*z/L)`, so the slope is the
/// `z = 0` (contact) limit, not the airspeed a wing at altitude sees.
///
/// It lives here because three callers must agree and none owns the others: the
/// VLM turns a station's slope into incidence, preflight predicts the peak
/// before the solve runs, and the view prints the number the solve will apply.
/// A second copy of the exponent would eventually disagree with this one, and a
/// viewer that disagrees with the solver is worse than a viewer that says
/// nothing.
///
/// Returns `1.0` for an unusable wavelength (a decay is not a division, so there
/// is nothing to guard here beyond the intent of the caller) - the terrain
/// itself refuses a zero wavelength, so this is only ever reached by a caller
/// holding a number it did not validate.
pub fn orographic_slope_decay(height_m: f64, wavelength_m: f64) -> f64 {
    if !wavelength_m.is_finite() || wavelength_m <= 0.0 {
        return 1.0;
    }
    (-std::f64::consts::TAU * height_m / wavelength_m).exp()
}

/// Incidence a span station sees over ground of slope `slope`, at height `z` [m]
/// and ridge wavelength `wavelength_m`, in radians.
///
/// `slope` is a dimensionless `dh/dx`. The *velocity* attenuates with height, so
/// the decay sits inside the `atan`, not in front of the finished angle.
pub fn orographic_incidence_rad(slope: f64, height_m: f64, wavelength_m: f64) -> f64 {
    (slope * orographic_slope_decay(height_m, wavelength_m)).atan()
}

impl Terrain {
    /// `dh/dx` at `(x, y)`, smeared to `height_m` above the mean plane by the
    /// linearised potential-flow solution.
    ///
    /// This is the general form of [`orographic_slope_decay`], and the two agree
    /// exactly when the ridge does not vary across the flow - the `k_y = 0` case
    /// of one sine. Flow over *any* terrain is linearised component by component,
    /// and a mode with wavenumber vector `(k_x, k_y)` decays as `exp(-|k| z)`
    /// with `|k| = hypot(k_x, k_y)`. The height-decayed slope is therefore the
    /// boundary slope convolved with the half-space Poisson kernel:
    ///
    /// ```text
    /// dh/dx(x, y, z) = integral of dh/dx(x', y') * P(x - x', y - y', z) dx' dy',
    ///   P = z / (2 pi (u^2 + v^2 + z^2)^(3/2)),
    /// ```
    ///
    /// whose 2-D Fourier transform is exactly `exp(-|k| z)`.
    ///
    /// Three approximations are gone, and each was measured on
    /// `cases/wing_over_hills`'s own field (8 m amplitude, 90 m wavelength,
    /// seed 0):
    ///
    /// * **A single scalar factor on the composed slope.** `orographic_slope_decay`
    ///   treats every ripple as the fundamental, but [`Terrain::analytic`] sums
    ///   three (`k`, `1.7k`, `2.9k`), so aloft it keeps a slope the physics has
    ///   removed. Measured: 20 % of the peak wrong at 10 m, 53 % at 30 m, 79 % at
    ///   60 m, and 4.50x on a station where the fundamental happened to cancel.
    ///   The error grew with height, which is the wrong way round.
    /// * **A 1-D kernel applied to a 2-D field.** Convolving only along `x` decays
    ///   each mode by `exp(-|k_x| z)` instead of `exp(-|k| z)`, so a ridge that
    ///   also tilts across the flow is propagated too high: measured 15 % of the
    ///   peak at 30 m on the shipped field, growing with height. The `y` integral
    ///   is what carries that, so it is done here.
    /// * **A truncated integration window.** The kernel has a long tail, and
    ///   clipping it at a few heights is a low bias that grows as `z` falls. The
    ///   integral runs over the whole grid instead; outside it the terrain is not
    ///   defined, and sampling past the edge would integrate a *repeated* boundary
    ///   value (`height_at` clamps) and invent relief that is not there - that
    ///   measured as a 0.47 ratio where the truth was 4.5x.
    ///
    /// `height_m` at or below one grid cell falls back to the local central
    /// difference: the kernel is then narrower than the sample spacing, the
    /// quadrature cannot resolve it, and the surface slope *is* the answer.
    ///
    /// A grid that is too coarse for its own field is a limit of the terrain, not
    /// of this kernel: the shipped 48x48 over 240 m samples the 53 m ripple at ten
    /// cells a wavelength and comes out ~7 % off its own analytic slope. A scene
    /// that wants the short relief has to state a finer `nx`/`ny`.
    pub fn orographic_slope_at_height(&self, x: f64, y: f64, height_m: f64) -> f64 {
        let cx = self.extent_m / (self.nx - 1) as f64;
        let cy = self.extent_m / (self.ny - 1) as f64;
        let local = (self.height_at(x + cx, y) - self.height_at(x - cx, y)) / (2.0 * cx);
        if !height_m.is_finite() || height_m <= cx.max(cy) {
            return local;
        }
        let z = height_m;
        let z2 = z * z;
        let half = 0.5 * self.extent_m;
        // Node slope from the grid itself, one-sided at the boundary. Reading
        // `heights` directly avoids four interpolations per cell.
        let slope = |ix: usize, iy: usize| -> f64 {
            let lo = ix.saturating_sub(1);
            let hi = (ix + 1).min(self.nx - 1);
            let s = |i: usize| self.heights[iy * self.nx + i];
            (s(hi) - s(lo)) / ((hi - lo) as f64 * cx)
        };
        let mut acc = 0.0;
        let (hx, hy) = (0.5 * cx, 0.5 * cy);
        for iy in 0..self.ny - 1 {
            let yc = -half + (iy as f64 + 0.5) * cy;
            for ix in 0..self.nx - 1 {
                let xc = -half + (ix as f64 + 0.5) * cx;
                // The cell's mean slope: the height field is piecewise bilinear,
                // so its `x` slope is piecewise constant in `x` and linear in `y`.
                let s = 0.25
                    * (slope(ix, iy) + slope(ix + 1, iy) + slope(ix, iy + 1) + slope(ix + 1, iy + 1));
                // The slope is smooth over one cell but the kernel is not: at low
                // altitude it varies across the cell itself. Four kernel samples
                // over the cell solve that for a quarter of a cell area each,
                // which is what keeps the low-altitude case honest.
                let mut kw = 0.0;
                for sy in [-hy, hy] {
                    for sx in [-hx, hx] {
                        let u = xc + sx - x;
                        let v = yc + sy - y;
                        let r2 = u * u + v * v + z2;
                        kw += z / (r2 * r2.sqrt());
                    }
                }
                acc += s * kw;
            }
        }
        acc * cx * cy / (8.0 * std::f64::consts::PI)
    }

    /// The orographic incidence increment, in radians, that a span station at
    /// `(x, y)` sees at `height_m`: `atan` of [`Self::orographic_slope_at_height`].
    ///
    /// The `atan` is here and not in the caller because the decay has to sit
    /// inside it (the *velocity* attenuates with height, so an angle computed
    /// afterwards would be a different function of the slope).
    pub fn orographic_incidence_rad(&self, x: f64, y: f64, height_m: f64) -> f64 {
        self.orographic_slope_at_height(x, y, height_m).atan()
    }

    /// The largest orographic incidence this field presents at `height_m`, over
    /// a probe lattice of at most `max_stations` points, in radians.
    ///
    /// Preflight and the view both need one number - "the steepest upwash this
    /// ground can give a wing at this height" - and it has to be the same model
    /// the solver applies per station, or the warning and the solve disagree.
    /// The quadrature is `O(nx * ny)` per station, so evaluating every node of a
    /// large grid twice over is not free; the probe lattice is capped and the
    /// count it used is returned so the caller can say what it measured.
    ///
    /// When the lattice covers the grid the result is the field's own maximum;
    /// below that it is a lower bound on it, which is the conservative direction
    /// for a warning about being past the attached-flow band.
    pub fn peak_orographic_incidence_rad(
        &self,
        height_m: f64,
        max_stations: usize,
    ) -> (f64, usize) {
        let cells = self.nx.max(2) * self.ny.max(2);
        let mut n = if max_stations >= 4 {
            (max_stations as f64).sqrt().floor() as usize
        } else {
            1
        };
        n = n.clamp(1, self.nx.max(self.ny).max(1));
        // Never probe more points than there are grid nodes.
        if n * n > cells {
            n = (cells as f64).sqrt().floor().max(1.0) as usize;
        }
        let half = 0.5 * self.extent_m;
        let mut peak = 0.0_f64;
        for iy in 0..n {
            let y = -half + self.extent_m * (iy as f64 + 0.5) / n as f64;
            for ix in 0..n {
                let x = -half + self.extent_m * (ix as f64 + 0.5) / n as f64;
                peak = peak.max(self.orographic_incidence_rad(x, y, height_m).abs());
            }
        }
        (peak, n * n)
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
    /// Checks every field the contact laws divide by or scale with.
    ///
    /// The Bekker and Janosi laws divide by the patch width and by the shear
    /// deformation modulus, and the penalty law scales by the stiffness. Those
    /// three used to be floored inline (`stiffness_n_m.max(1.0)`,
    /// `shear_modulus_k_m.max(1e-6)`, `patch_width_m.max(1e-6)`), so a material
    /// with a 0.5 N/m stiffness reported half the sinkage of the one the caller
    /// asked for. Naming the bad field is the only answer that lets the caller
    /// fix it.
    pub fn validate(&self) -> Result<(), TerrainError> {
        match *self {
            GroundMaterial::Hard {
                stiffness_n_m,
                friction_mu,
            } => {
                if !stiffness_n_m.is_finite() || stiffness_n_m <= 0.0 {
                    return Err(TerrainError::BadGroundMaterial {
                        field: "stiffness_n_m",
                        value: stiffness_n_m,
                        reason: "finite and positive (it is the penalty spring, N/m)",
                    });
                }
                if !friction_mu.is_finite() || friction_mu < 0.0 {
                    return Err(TerrainError::BadGroundMaterial {
                        field: "friction_mu",
                        value: friction_mu,
                        reason: "finite and non-negative",
                    });
                }
            }
            GroundMaterial::SoftSoil {
                k_c,
                k_phi,
                exponent_n,
                cohesion_pa,
                friction_angle_rad,
                shear_modulus_k_m,
            } => {
                for (field, value, reason) in [
                    ("k_c", k_c, "finite and non-negative (N/m^(n+1))"),
                    ("k_phi", k_phi, "finite and non-negative (N/m^(n+2))"),
                    (
                        "cohesion_pa",
                        cohesion_pa,
                        "finite and non-negative (a negative cohesion is not soil)",
                    ),
                ] {
                    if !value.is_finite() || value < 0.0 {
                        return Err(TerrainError::BadGroundMaterial {
                            field,
                            value,
                            reason,
                        });
                    }
                }
                if !exponent_n.is_finite() || exponent_n <= 0.0 {
                    return Err(TerrainError::BadGroundMaterial {
                        field: "exponent_n",
                        value: exponent_n,
                        reason: "finite and positive (it is the sinkage exponent)",
                    });
                }
                if !friction_angle_rad.is_finite()
                    || friction_angle_rad < 0.0
                    || friction_angle_rad >= std::f64::consts::FRAC_PI_2
                {
                    return Err(TerrainError::BadGroundMaterial {
                        field: "friction_angle_rad",
                        value: friction_angle_rad,
                        reason: "finite and in [0, pi/2): tan(phi) diverges at pi/2",
                    });
                }
                if !shear_modulus_k_m.is_finite() || shear_modulus_k_m <= 0.0 {
                    return Err(TerrainError::BadGroundMaterial {
                        field: "shear_modulus_k_m",
                        value: shear_modulus_k_m,
                        reason: "finite and positive (the Janosi law divides by it, m)",
                    });
                }
            }
        }
        Ok(())
    }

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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactResult {
    /// Normal force pushing the wheel/foot up [N] (>= 0).
    pub normal_n: f64,
    /// Sinkage (penetration) depth [m] (0 on hard ground at rest load, small under load).
    pub sinkage_m: f64,
    /// Tangential (traction/braking) force available/applied [N].
    pub tangential_n: f64,
}

/// Smallest contact-patch width accepted by the Bekker law [m].
///
/// The law divides by the patch width, so a zero-width patch has no pressure.
/// This is a named geometric bound on the *patch the caller asked for*, checked
/// with [`TerrainError::BadGroundMaterial`], not a floor on the computed
/// pressure: 1 mm is the smallest patch that is a patch rather than a line.
pub const MIN_PATCH_WIDTH_M: f64 = 1e-3;

fn check_patch(field: &'static str, value: f64) -> Result<(), TerrainError> {
    if !value.is_finite() || value < MIN_PATCH_WIDTH_M {
        return Err(TerrainError::BadGroundMaterial {
            field,
            value,
            reason: "finite and at least MIN_PATCH_WIDTH_M (0.001 m): the Bekker law divides by \
                     the contact-patch width",
        });
    }
    Ok(())
}

/// Bekker pressure at sinkage z for patch width b.
pub fn bekker_pressure(
    g: &GroundMaterial,
    z_m: f64,
    patch_width_m: f64,
) -> Result<f64, TerrainError> {
    g.validate()?;
    check_patch("patch_width_m", patch_width_m)?;
    match *g {
        GroundMaterial::SoftSoil {
            k_c,
            k_phi,
            exponent_n,
            ..
        } => {
            // Negative sinkage is no penetration, and `z^n` of a negative z is
            // not a pressure. `0.0` here is the exact answer, not a floor.
            if z_m <= 0.0 {
                Ok(0.0)
            } else {
                Ok((k_c / patch_width_m + k_phi) * z_m.powf(exponent_n))
            }
        }
        GroundMaterial::Hard { .. } => Ok(0.0),
    }
}

/// Sinkage under a vertical load W on a rectangular patch (b x l):
/// solves Bekker pressure * area = W for z (bisection, monotone).
pub fn sinkage_for_load(
    g: &GroundMaterial,
    load_n: f64,
    width_m: f64,
    length_m: f64,
) -> Result<f64, TerrainError> {
    g.validate()?;
    if !load_n.is_finite() {
        return Err(TerrainError::BadGroundMaterial {
            field: "load_n",
            value: load_n,
            reason: "finite (a non-finite load has no sinkage)",
        });
    }
    check_patch("width_m", width_m)?;
    check_patch("length_m", length_m)?;
    match *g {
        GroundMaterial::Hard { stiffness_n_m, .. } => {
            // A tensile (negative) load lifts the foot clear: no sinkage.
            if load_n <= 0.0 {
                Ok(0.0)
            } else {
                Ok(load_n / stiffness_n_m)
            }
        }
        GroundMaterial::SoftSoil { .. } => {
            if load_n <= 0.0 {
                return Ok(0.0);
            }
            let area = width_m * length_m;
            let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                let f = bekker_pressure(g, mid, width_m)? * area;
                if f < load_n {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            // The bracket is [0, 1] m, so a load the soil cannot carry inside
            // 1 m of sinkage saturates at the top of the bracket. Say so rather
            // than returning a number the bisection never found.
            if hi >= 1.0 {
                let carried = bekker_pressure(g, 1.0, width_m)? * area;
                if carried < load_n {
                    return Err(TerrainError::BadGroundMaterial {
                        field: "load_n",
                        value: load_n,
                        reason: "no more than the soil can carry within 1 m of sinkage; check \
                                 the material moduli or the contact area",
                    });
                }
            }
            Ok(0.5 * (lo + hi))
        }
    }
}

/// Janosi shear traction integrated over shear displacement j (slip path).
pub fn janosi_traction(
    g: &GroundMaterial,
    pressure_pa: f64,
    shear_disp_m: f64,
) -> Result<f64, TerrainError> {
    g.validate()?;
    if !pressure_pa.is_finite() {
        return Err(TerrainError::BadGroundMaterial {
            field: "pressure_pa",
            value: pressure_pa,
            reason: "finite (a non-finite pressure has no shear strength)",
        });
    }
    match *g {
        GroundMaterial::SoftSoil {
            cohesion_pa,
            friction_angle_rad,
            shear_modulus_k_m,
            ..
        } => {
            let tau_max = cohesion_pa + pressure_pa * friction_angle_rad.tan();
            // A negative shear displacement is the same slip path backwards.
            let j = shear_disp_m.abs();
            Ok(tau_max * (1.0 - (-j / shear_modulus_k_m).exp()))
        }
        GroundMaterial::Hard { .. } => Ok(0.0),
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
) -> Result<ContactResult, TerrainError> {
    g.validate()?;
    check_patch("width_m", width_m)?;
    check_patch("length_m", length_m)?;
    if !point_z.is_finite() || !slip_m_s.is_finite() || !slip_path_m.is_finite() {
        return Err(TerrainError::BadGroundMaterial {
            field: "contact inputs",
            value: point_z,
            reason: "finite (point_z, slip_m_s and slip_path_m must all be numbers)",
        });
    }
    let ground_z = terrain.height_at(x, y);
    let pen = ground_z - point_z; // > 0 means below ground surface
    match *g {
        GroundMaterial::Hard {
            stiffness_n_m,
            friction_mu,
        } => {
            // `pen <= 0` is no penetration: the exact answer is zero force. This
            // is a one-sided contact, not a floor on a computed quantity.
            let normal = if pen > 0.0 { stiffness_n_m * pen } else { 0.0 };
            // Regularized Coulomb friction: F = -mu N tanh(v / v_ref).
            // Bounded by mu*N, zero at zero slip, smooth through zero.
            let tangential =
                -friction_mu * normal * (slip_m_s / FRICTION_REGULARIZATION_M_S).tanh();
            Ok(ContactResult {
                normal_n: normal,
                sinkage_m: pen.max(0.0),
                tangential_n: tangential,
            })
        }
        GroundMaterial::SoftSoil { .. } => {
            // Sinkage sets pressure; contact exists where the pad intersects soil.
            let z = pen.max(0.0);
            let p = bekker_pressure(g, z, width_m)?;
            let normal = p * width_m * length_m;
            let tau = janosi_traction(g, p, slip_path_m)?;
            // The velocity ramp only removes the zero-slip singularity; the
            // magnitude still comes from the Janosi shear-displacement law.
            let ramp = 1.0 - (-slip_m_s.abs() / SOFT_SOIL_SLIP_RAMP_M_S).exp();
            let tangential = tau * width_m * length_m * ramp * slip_m_s.signum();
            Ok(ContactResult {
                normal_n: normal,
                sinkage_m: z,
                tangential_n: tangential,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat() -> Terrain {
        Terrain::analytic(20.0, 21, 21, 0.0, 10.0, 0).expect("a 21x21 flat field is valid")
    }

    /// The decay is one function because three callers must agree: the VLM
    /// turns a station slope into incidence, preflight predicts the peak, and
    /// the view prints the number the solve will apply. It used to be in two
    /// places and the view did not have it at all - it printed the ground-level
    /// slope (30.73 deg on the 8 m / 90 m case) as what the wing saw, when the
    /// solver applied 0.71 deg at 30 m.
    #[test]
    fn orographic_decay_is_the_linear_ridge_solution() {
        // exp(-2*pi*z/L): one wavelength up the decay has gone as e^-2pi.
        let decay = orographic_slope_decay(90.0, 90.0);
        assert!((decay - (-std::f64::consts::TAU).exp()).abs() < 1e-15);
        // At the surface the surface slope is what a wheel feels.
        assert_eq!(orographic_slope_decay(0.0, 90.0), 1.0);
        // Height and wavelength enter only through z/L.
        assert!(
            (orographic_slope_decay(30.0, 90.0) - orographic_slope_decay(60.0, 180.0)).abs()
                < 1e-15
        );
        // Decay falls monotonically with height: nothing wings do makes the
        // ground's upwash grow as you climb.
        let mut prev = orographic_slope_decay(0.0, 40.0);
        for k in 1..40 {
            let d = orographic_slope_decay(k as f64, 40.0);
            assert!(d < prev, "decay grew at z={k}: {d} vs {prev}");
            prev = d;
        }
        // The incidence is `atan(slope*decay)`, not `decay*atan(slope)`: the
        // velocity attenuates, not the angle. A 45 deg slope at 30 m over a
        // 90 m ridge is a little over 7 deg, not 5.5 deg.
        let inc = orographic_incidence_rad(1.0, 30.0, 90.0).to_degrees();
        assert!((inc - 7.0).abs() < 0.1, "45 deg slope at 30 m/90 m gave {inc} deg");
        let wrong = orographic_slope_decay(30.0, 90.0) * 45.0;
        assert!(inc > wrong, "the decay belongs inside the atan: {inc} vs {wrong}");
        // An unusable wavelength cannot decay: the caller validated it already,
        // and returning 1.0 is the statement that the slope is the slope.
        assert_eq!(orographic_slope_decay(10.0, 0.0), 1.0);
    }

    /// A single 2-D Fourier mode must come out of the quadrature as
    /// `exp(-|k| z)`, with `|k|` the **full** wavenumber.
    ///
    /// This is the check that the Poisson kernel is the right operator and not
    /// just a smooth filter: for one mode its 2-D transform is `exp(-|k| z)`
    /// exactly, so the two have to agree to quadrature error. Using only the
    /// `x` wavenumber - which is what a ridge-only convolution does - would come
    /// out high by `exp((|k| - |k_x|) z)`, and that error grows with height.
    #[test]
    fn the_general_decay_reproduces_the_closed_form_for_one_mode() {
        let extent = 1200.0_f64;
        let amplitude = 6.0;
        let wavelength = 120.0;
        let k = std::f64::consts::TAU / wavelength;
        let (nx, ny) = (1201_usize, 481_usize);
        let mut heights = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                let x = -0.5 * extent + extent * ix as f64 / (nx - 1) as f64;
                let y = -0.5 * extent + extent * iy as f64 / (ny - 1) as f64;
                // `sin(kx) cos(0.8ky)` = half of two modes of wavenumber
                // `k * hypot(1, 0.8)`.
                heights.push(amplitude * (k * x).sin() * (0.8 * k * y).cos());
            }
        }
        let terrain = Terrain::from_grid(extent, heights, nx, ny).expect("a sampled mode");
        // `dh/dx` of `A sin(kx) cos(0.8ky)` is `A k cos(kx) cos(...)`, maximal at
        // the origin.
        let surface = amplitude * k;
        let kk = k * (1.0 + 0.8 * 0.8_f64).sqrt();
        for z in [10.0_f64, 30.0, 60.0] {
            let got = terrain.orographic_slope_at_height(0.0, 0.0, z);
            let want = surface * (-kk * z).exp();
            let rel = (got - want).abs() / want.abs();
            println!("z={z:5.1} m: quadrature {got:.6}, closed form {want:.6}, rel {rel:.4}");
            assert!(rel < 2e-2, "z={z}: {got} vs {want} (rel {rel})");
        }
    }

    /// The quadrature must reproduce the exact Fourier decay of the shipped
    /// multi-sine field, and the one-factor model must be shown to be wrong.
    ///
    /// `Terrain::analytic` sums three sines in `x` with wavenumber vectors
    /// `(k, 0.8k)`, `(1.7k, 0.6k)` and `(1.1k, 2.9k)`, so the linearised solution
    /// is known in closed form: each decays as `exp(-|k| z)` independently. That
    /// is the reference, not another approximation. Three things are asserted:
    ///
    /// 1. The quadrature matches the exact sum to quadrature error. That is what
    ///    proves it is the general solution and not a smooth filter.
    /// 2. Applying the **single** factor `exp(-2*pi*z/L)` to the composed surface
    ///    slope is wrong, and the error grows with height: measured here as 57 %
    ///    of the field's peak at 10 m, 204 % at 30 m and 554 % at 60 m. It decays
    ///    the short ripples as if they were the fundamental, so aloft it keeps an
    ///    upwash the physics has removed - 4.50x on a station where the
    ///    fundamental happened to cancel (`cases/wing_over_hills`).
    /// 3. On the *shipped* 48x48 over 240 m the same quadrature is 11 % off its
    ///    own analytic field at 10 m and 21 % at 60 m. Two causes, both real: a
    ///    53 m ripple sampled at 5.1 m has ten cells a wavelength, and a kernel
    ///    whose footprint is a few flight heights no longer fits in a 240 m
    ///    domain at 60 m (15 % of its mass per side falls outside). A scene that
    ///    wants the short relief must state a finer `nx`/`ny`; a scene flown high
    ///    must state a larger `extent_m`.
    #[test]
    fn the_general_decay_matches_the_exact_fourier_solution_and_the_scalar_one_does_not() {
        let amplitude = 8.0_f64;
        let wavelength = 90.0_f64;
        let extent = 1200.0_f64;
        let k = std::f64::consts::TAU / wavelength;
        // Component `|k|` for the three terms of `Terrain::analytic`.
        let kk = [
            k * (1.0 + 0.8 * 0.8_f64).sqrt(),
            k * (1.7 * 1.7 + 0.6 * 0.6_f64).sqrt(),
            k * (1.1 * 1.1 + 2.9 * 2.9_f64).sqrt(),
        ];

        // `analytic_height` at seed 0:
        //   h = a[0.55 sin(kx) cos(0.8ky) + 0.30 sin(1.7kx - 0.6ky)
        //        + 0.15 sin(2.9ky + 1.1kx)]
        let height_of = |x: f64, y: f64| {
            amplitude
                * (0.55 * (k * x).sin() * (0.8 * k * y).cos()
                    + 0.30 * (1.7 * k * x - 0.6 * k * y).sin()
                    + 0.15 * (2.9 * k * y + 1.1 * k * x).sin())
        };
        let surf = |y: f64| {
            amplitude
                * k
                * (0.55 * (0.8 * k * y).cos()
                    + 0.30 * 1.7 * (-0.6 * k * y).cos()
                    + 0.15 * 1.1 * (2.9 * k * y).cos())
        };
        let exact = |y: f64, z: f64| {
            amplitude
                * k
                * (0.55 * (0.8 * k * y).cos() * (-kk[0] * z).exp()
                    + 0.30 * 1.7 * (-0.6 * k * y).cos() * (-kk[1] * z).exp()
                    + 0.15 * 1.1 * (2.9 * k * y).cos() * (-kk[2] * z).exp())
        };

        // 1 m x 2.5 m cells: the shortest ripple (31 m) is 12 cells a wavelength
        // and the domain is 600 m from the probe, so neither interpolation nor the
        // domain edge is what the measurement sees.
        let (nx, ny) = (1201_usize, 481_usize);
        let mut heights = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                let x = -0.5 * extent + extent * ix as f64 / (nx - 1) as f64;
                let y = -0.5 * extent + extent * iy as f64 / (ny - 1) as f64;
                heights.push(height_of(x, y));
            }
        }
        let fine = Terrain::from_grid(extent, heights, nx, ny).expect("a sampled hill field");
        let coarse =
            Terrain::analytic(240.0, 48, 48, amplitude, wavelength, 0).expect("the shipped grid");
        let coarse_exact = |y: f64, z: f64| {
            amplitude
                * k
                * (0.55 * (0.8 * k * y).cos() * (-kk[0] * z).exp()
                    + 0.30 * 1.7 * (-0.6 * k * y).cos() * (-kk[1] * z).exp()
                    + 0.15 * 1.1 * (2.9 * k * y).cos() * (-kk[2] * z).exp())
        };
        let _ = coarse_exact;

        let mut worst_scalar = [0.0_f64; 3];
        let mut worst_coarse = 0.0_f64;
        for (slot, z) in [10.0_f64, 30.0, 60.0].into_iter().enumerate() {
            let mut peak = 0.0_f64;
            let mut quad_abs = 0.0_f64;
            let mut scalar_abs = 0.0_f64;
            let mut coarse_abs = 0.0_f64;
            for i in 0..=120 {
                // -60..60 m: every crest and trough of the 2.9k ripple in y.
                let y = -60.0 + i as f64;
                let want = exact(y, z);
                peak = peak.max(want.abs());
                quad_abs = quad_abs.max((fine.orographic_slope_at_height(0.0, y, z) - want).abs());
                scalar_abs =
                    scalar_abs.max((orographic_slope_decay(z, wavelength) * surf(y) - want).abs());
                // The shipped grid sees a smaller, 240 m domain; its own analytic
                // field is the same formula, so the gap is pure discretisation.
                coarse_abs = coarse_abs.max((
                    coarse.orographic_slope_at_height(0.0, y, z) - coarse_exact(y, z)
                ).abs());
            }
            println!(
                "z={z:5.1}: quadrature {:.2}% of peak; shipped grid {:.1}%; one factor {:.1}%",
                100.0 * quad_abs / peak,
                100.0 * coarse_abs / peak,
                100.0 * scalar_abs / peak
            );
            assert!(
                quad_abs / peak < 0.02,
                "z={z}: quadrature is {:.2}% of the peak off the exact Fourier sum",
                100.0 * quad_abs / peak
            );
            // 240 m at 60 m of flight height is smaller than the kernel's own
            // footprint, so this bound has to hold grid and domain together - it
            // is a limit of the scene, and it is reported rather than tightened.
            assert!(
                coarse_abs / peak < 0.25,
                "z={z}: the shipped grid is {:.1}% off its own field",
                100.0 * coarse_abs / peak
            );
            worst_coarse = worst_coarse.max(coarse_abs / peak);
            worst_scalar[slot] = scalar_abs / peak;
        }

        // The one-factor model is materially wrong aloft, and worse the higher
        // the wing flies. That growth is what makes it a physics error and not a
        // constant offset that could be absorbed into one number.
        assert!(
            worst_scalar[0] > 0.10,
            "the one-factor model must be visibly wrong at 10 m: {:.3}",
            worst_scalar[0]
        );
        assert!(
            worst_scalar[1] > 1.5 * worst_scalar[0] && worst_scalar[2] > worst_scalar[1],
            "the one-factor error must grow with height: {worst_scalar:?}"
        );
        assert!(
            worst_scalar[2] > 0.50,
            "at 60 m the one-factor model must be off by more than half the peak: {:.3}",
            worst_scalar[2]
        );
        // And the coarse-grid measurement is a real limit, not a rounding note:
        // it is why a scene with short relief has to state a finer grid.
        assert!(
            worst_coarse > 0.02,
            "the shipped 48x48 grid must show its own resolution error: {worst_coarse:.3}"
        );
    }

    /// Degenerate cases: level ground has no upwash at any height, a height under
    /// one cell is the surface slope itself, and the angle is `atan` of the
    /// slope.
    #[test]
    fn the_general_decay_is_clean_at_its_limits() {
        let level = Terrain::analytic(120.0, 24, 24, 0.0, 40.0, 1).expect("level ground");
        for z in [1.0_f64, 5.0, 50.0] {
            assert_eq!(level.orographic_slope_at_height(3.0, 7.0, z), 0.0);
        }
        let hills = Terrain::analytic(240.0, 48, 48, 8.0, 90.0, 0).expect("hill field");
        let cell = 240.0 / 47.0;
        let surface = (hills.height_at(cell, 10.0) - hills.height_at(-cell, 10.0)) / (2.0 * cell);
        assert!(
            (hills.orographic_slope_at_height(0.0, 10.0, 0.5 * cell) - surface).abs() < 1e-12,
            "under one cell the surface slope is the answer"
        );
        let ang = hills.orographic_incidence_rad(0.0, 10.0, 30.0);
        assert!((ang - hills.orographic_slope_at_height(0.0, 10.0, 30.0).atan()).abs() < 1e-15);
    }

    #[test]
    fn terrain_analytic_refuses_instead_of_silently_correcting() {
        // The old body applied `nx.max(2)`, `ny.max(2)` and `wavelength_m.max(0.1)`,
        // so each of these returned a terrain the caller had not asked for.
        assert!(matches!(
            Terrain::analytic(10.0, 1, 11, 0.2, 5.0, 0),
            Err(TerrainError::GridTooSmall { nx: 1, ny: 11 })
        ));
        assert!(matches!(
            Terrain::analytic(0.0, 11, 11, 0.2, 5.0, 0),
            Err(TerrainError::BadExtent(_))
        ));
        assert!(matches!(
            Terrain::analytic(10.0, 11, 11, -1.0, 5.0, 0),
            Err(TerrainError::BadAmplitude(_))
        ));
        assert!(matches!(
            Terrain::analytic(10.0, 11, 11, 0.2, 0.0, 0),
            Err(TerrainError::BadWavelength(_))
        ));
        // The accepted field keeps the resolution and the wavelength exactly.
        let t = Terrain::analytic(10.0, 3, 5, 0.2, 4.0, 0).expect("valid");
        assert_eq!((t.nx, t.ny), (3, 5));
        assert!((t.hill_wavelength_m - 4.0).abs() < 1e-15);
    }

    #[test]
    fn hard_ground_no_sinkage_under_static_load() {
        let g = GroundMaterial::hard_default();
        let z = sinkage_for_load(&g, 500.0, 0.1, 0.2).expect("valid material and patch");
        if let GroundMaterial::Hard { stiffness_n_m, .. } = g {
            assert!((z - 500.0 / stiffness_n_m).abs() < 1e-12);
        }
        let t = flat();
        // Point exactly at ground height: no penetration, no force.
        let r = evaluate_contact(&t, &g, 0.0, 0.0, 0.0, 0.1, 0.2, 0.0, 0.0).expect("valid");
        assert!((r.normal_n).abs() < 1e-9 && r.sinkage_m.abs() < 1e-12);
        // 1 cm penetration gives k*0.01 N.
        let r2 = evaluate_contact(&t, &g, 0.0, 0.0, -0.01, 0.1, 0.2, 0.0, 0.0).expect("valid");
        assert!((r2.normal_n - 2000.0).abs() < 1e-6, "{}", r2.normal_n);
    }

    #[test]
    fn bekker_sinkage_matches_analytic() {
        let g = GroundMaterial::loam_default();
        let (w_n, l_m) = (500.0_f64, 0.12_f64);
        let (b, l) = (0.10_f64, 0.20_f64);
        let z = sinkage_for_load(&g, w_n, b, l).expect("valid material and patch");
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
        let t0 = janosi_traction(&g, p, 0.0).expect("valid material");
        let t1 = janosi_traction(&g, p, 0.025).expect("valid material");
        let t2 = janosi_traction(&g, p, 0.25).expect("valid material");
        assert!(t0.abs() < 1e-9);
        assert!(t1 > 0.5 * t2 && t1 < t2);
        if let GroundMaterial::SoftSoil { cohesion_pa, friction_angle_rad, .. } = g {
            let tmax = cohesion_pa + p * friction_angle_rad.tan();
            assert!(t2 <= tmax && t2 > 0.999 * tmax, "{t2} vs {tmax}");
        }
    }

    #[test]
    fn terrain_bilinear_and_bump() {
        let t = Terrain::analytic(10.0, 11, 11, 0.3, 5.0, 42).expect("valid analytic field");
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
        let a = evaluate_contact(&t, &g, 0.0, 0.0, -0.02, 0.10, 0.20, 0.0, 0.0).expect("valid");
        let b = evaluate_contact(&t, &g, 0.0, 0.0, -0.08, 0.10, 0.20, 0.0, 0.0).expect("valid");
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
        let idle = evaluate_contact(&t, &g, 0.0, 0.0, -0.01, 0.1, 0.2, 0.0, 0.0).expect("valid");
        assert!(idle.tangential_n.abs() < 1e-12, "zero slip must give zero traction");
        let slow = evaluate_contact(&t, &g, 0.0, 0.0, -0.01, 0.1, 0.2, 0.01, 0.0).expect("valid");
        let fast = evaluate_contact(&t, &g, 0.0, 0.0, -0.01, 0.1, 0.2, 5.0, 0.0).expect("valid");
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
        let airborne = evaluate_contact(&t, &g, 0.0, 0.0, 0.5, 0.1, 0.2, 5.0, 0.0).expect("valid");
        assert!(airborne.normal_n.abs() < 1e-12 && airborne.tangential_n.abs() < 1e-12);
    }

    /// The contact laws used to floor the material and the patch inline
    /// (`stiffness_n_m.max(1.0)`, `shear_modulus_k_m.max(1e-6)`,
    /// `patch_width_m.max(1e-6)`), so a wrong material reported a plausible
    /// force. Every one of those is now a named refusal.
    #[test]
    fn the_contact_laws_refuse_a_bad_material_or_patch() {
        let t = flat();
        let soft = GroundMaterial::SoftSoil {
            k_c: 1.01e4,
            k_phi: 1.032e6,
            exponent_n: 1.1,
            cohesion_pa: 1.04e4,
            friction_angle_rad: 22.0_f64.to_radians(),
            shear_modulus_k_m: 0.0,
        };
        assert!(matches!(
            soft.validate(),
            Err(TerrainError::BadGroundMaterial {
                field: "shear_modulus_k_m",
                ..
            })
        ));
        assert!(matches!(
            evaluate_contact(&t, &soft, 0.0, 0.0, -0.01, 0.1, 0.2, 0.0, 0.0),
            Err(TerrainError::BadGroundMaterial {
                field: "shear_modulus_k_m",
                ..
            })
        ));
        // A material is refused even on the path that never divides by it:
        // `bekker_pressure` calls `validate` first.
        assert!(bekker_pressure(&soft, 0.01, 0.1).is_err());

        let zero_stiffness = GroundMaterial::Hard {
            stiffness_n_m: 0.0,
            friction_mu: 0.7,
        };
        assert!(matches!(
            zero_stiffness.validate(),
            Err(TerrainError::BadGroundMaterial {
                field: "stiffness_n_m",
                ..
            })
        ));
        assert!(sinkage_for_load(&zero_stiffness, 500.0, 0.1, 0.2).is_err());
        // A tiny but positive stiffness is a number the caller gave, so it is
        // used: the old `.max(1.0)` would have reported 500 m instead of 1000 m.
        let soft_stiffness = GroundMaterial::Hard {
            stiffness_n_m: 0.5,
            friction_mu: 0.7,
        };
        assert_eq!(
            sinkage_for_load(&soft_stiffness, 500.0, 0.1, 0.2).expect("positive stiffness"),
            1000.0
        );

        let pi_over_2 = GroundMaterial::SoftSoil {
            k_c: 1.01e4,
            k_phi: 1.032e6,
            exponent_n: 1.1,
            cohesion_pa: 1.04e4,
            friction_angle_rad: std::f64::consts::FRAC_PI_2,
            shear_modulus_k_m: 0.025,
        };
        assert!(pi_over_2.validate().is_err(), "tan(pi/2) diverges");

        // Patch width and length are refused, not floored, and the dead-band is
        // smaller than one millimetre.
        let loam = GroundMaterial::loam_default();
        for (w, l) in [(0.0_f64, 0.2_f64), (0.1, 0.0), (-0.1, 0.2)] {
            assert!(
                matches!(
                    evaluate_contact(&t, &loam, 0.0, 0.0, -0.01, w, l, 0.0, 0.0),
                    Err(TerrainError::BadGroundMaterial {
                        field: "width_m" | "length_m",
                        ..
                    })
                ),
                "patch {w} x {l} must be refused"
            );
        }
        // A load the soil cannot carry inside the 1 m bisection bracket is
        // named instead of being reported at the top of the bracket.
        assert!(sinkage_for_load(&loam, 1e12, 0.1, 0.2).is_err());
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
