//! Job 4 lattice-to-SI unit conversion (original clean-room implementation).
//! Standard LBM scaling (public literature / FluidX3D DOCUMENTATION
//! "Unit Conversion" feature fact, rho_lbm = 1): choose a physical length
//! per lattice cell `dx_phys` [m] and a physical velocity per lattice
//! velocity `u_phys` [m/s]; time and density scales follow. Given a
//! reference speed and reference length, Reynolds number fixes viscosity.

use crate::GpuError;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LbmUnits {
    /// Physical length of one lattice cell [m].
    pub dx_m: f64,
    /// Physical velocity of one lattice velocity unit [m/s].
    pub u_scale: f64,
    /// Physical density of lattice rho = 1 [kg/m^3].
    pub rho_scale: f64,
}

impl LbmUnits {
    /// Build from cell size, lattice reference speed, and physical speed.
    ///
    /// Every scale divides by one of these, so a zero or non-finite input is
    /// refused instead of producing an infinite `u_scale` that turns every
    /// converted force into `inf`.
    pub fn new(
        dx_m: f64,
        u_lbm_ref: f64,
        u_phys_ref: f64,
        rho_scale: f64,
    ) -> Result<Self, GpuError> {
        if !dx_m.is_finite() || dx_m <= 0.0 {
            return Err(GpuError::BadInput {
                field: "dx_m",
                message: format!("cell size must be positive and finite, got {dx_m}"),
            });
        }
        if !u_lbm_ref.is_finite() || u_lbm_ref <= 0.0 {
            return Err(GpuError::BadInput {
                field: "u_lbm_ref",
                message: format!(
                    "lattice reference speed must be positive and finite, got {u_lbm_ref}"
                ),
            });
        }
        if !u_phys_ref.is_finite() || u_phys_ref <= 0.0 {
            return Err(GpuError::BadInput {
                field: "u_phys_ref",
                message: format!(
                    "physical reference speed must be positive and finite, got {u_phys_ref}"
                ),
            });
        }
        if !rho_scale.is_finite() || rho_scale <= 0.0 {
            return Err(GpuError::BadInput {
                field: "rho_scale",
                message: format!("density scale must be positive and finite, got {rho_scale}"),
            });
        }
        Ok(Self {
            dx_m,
            u_scale: u_phys_ref / u_lbm_ref,
            rho_scale,
        })
    }

    /// Build from a physical case: body length `l_phys` [m] resolved by
    /// `length_cells` cells, free-stream `u_phys` [m/s] at lattice speed
    /// `u_lbm`, density `rho_phys` [kg/m^3].
    pub fn from_physical_case(
        l_phys: f64,
        length_cells: f64,
        u_lbm: f64,
        u_phys: f64,
        rho_phys: f64,
    ) -> Result<Self, GpuError> {
        if !l_phys.is_finite() || l_phys <= 0.0 {
            return Err(GpuError::BadInput {
                field: "l_phys",
                message: format!("body length must be positive and finite, got {l_phys}"),
            });
        }
        if !length_cells.is_finite() || length_cells <= 0.0 {
            return Err(GpuError::BadInput {
                field: "length_cells",
                message: format!(
                    "cell count across the body must be positive and finite, got {length_cells}"
                ),
            });
        }
        Self::new(l_phys / length_cells, u_lbm, u_phys, rho_phys)
    }

    pub fn dt_s(&self) -> f64 {
        self.dx_m / self.u_scale
    }

    /// Lattice viscosity from Reynolds number: nu_lbm = u_lbm * L_cells / Re.
    /// A non-positive Reynolds number is refused rather than clamped to 1.
    pub fn nu_lbm(
        &self,
        u_lbm_ref: f64,
        length_cells: f64,
        reynolds: f64,
    ) -> Result<f64, GpuError> {
        if !reynolds.is_finite() || reynolds <= 0.0 {
            return Err(GpuError::BadInput {
                field: "reynolds",
                message: format!("Reynolds number must be positive and finite, got {reynolds}"),
            });
        }
        if !u_lbm_ref.is_finite() || u_lbm_ref <= 0.0 {
            return Err(GpuError::BadInput {
                field: "u_lbm_ref",
                message: format!(
                    "lattice reference speed must be positive and finite, got {u_lbm_ref}"
                ),
            });
        }
        if !length_cells.is_finite() || length_cells <= 0.0 {
            return Err(GpuError::BadInput {
                field: "length_cells",
                message: format!("reference length must be positive, got {length_cells}"),
            });
        }
        Ok(u_lbm_ref * length_cells / reynolds)
    }

    /// Physical kinematic viscosity [m^2/s] from lattice nu.
    pub fn nu_phys(&self, nu_lbm: f64) -> f64 {
        nu_lbm * self.dx_m * self.u_scale
    }

    /// Pressure scale [Pa]: p_phys = rho_lbm * dx^2 * rho_scale * ... with
    /// rho_lbm in lattice units (1/3 per unit density in D3Q19 sound speed
    /// squared c_s^2 = 1/3). p_phys = p_lbm * rho_scale * u_scale^2.
    pub fn pressure_scale(&self) -> f64 {
        self.rho_scale * self.u_scale * self.u_scale
    }

    /// Force scale [N]: F_phys = F_lbm * rho_scale * u_scale^2 * dx^2.
    pub fn force_scale(&self) -> f64 {
        self.pressure_scale() * self.dx_m * self.dx_m
    }

    /// Torque scale [N*m]: T_phys = T_lbm * force_scale * dx.
    pub fn torque_scale(&self) -> f64 {
        self.force_scale() * self.dx_m
    }

    pub fn force_to_si(&self, f_lbm: f64) -> f64 {
        f_lbm * self.force_scale()
    }

    pub fn torque_to_si(&self, t_lbm: f64) -> f64 {
        t_lbm * self.torque_scale()
    }

    pub fn length_to_si(&self, cells: f64) -> f64 {
        cells * self.dx_m
    }

    pub fn speed_to_si(&self, u_lbm: f64) -> f64 {
        u_lbm * self.u_scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_round_trip_and_scales() {
        // 0.1 m body on 20 cells, u_lbm 0.05 = 10 m/s, rho 1.225.
        let u = LbmUnits::from_physical_case(0.1, 20.0, 0.05, 10.0, 1.225).expect("valid units");
        assert!((u.dx_m - 0.005).abs() < 1e-15);
        assert!((u.u_scale - 200.0).abs() < 1e-9);
        assert!((u.speed_to_si(0.05) - 10.0).abs() < 1e-9);
        assert!((u.length_to_si(20.0) - 0.1).abs() < 1e-12);
        // dt such that one lattice step at u_scale covers dx.
        assert!((u.dt_s() * u.u_scale - u.dx_m).abs() < 1e-15);
        // nu round trip: Re = 1e4 at u 0.05, L 20 cells.
        let nu_l = u.nu_lbm(0.05, 20.0, 1.0e4).expect("valid Re");
        assert!((nu_l - 1.0e-4).abs() < 1e-15);
        let nu_p = u.nu_phys(nu_l);
        // Re_phys = U*L/nu_p must recover 1e4.
        let re_p = 10.0 * 0.1 / nu_p;
        assert!((re_p - 1.0e4).abs() / 1.0e4 < 1e-9, "re_p={re_p}");
        // Force/torque scales are positive and ordered.
        assert!(u.force_scale() > 0.0);
        assert!(u.torque_scale() > u.force_scale() * u.dx_m * 0.999);
        assert!((u.torque_to_si(2.0) - 2.0 * u.torque_scale()).abs() < 1e-12);
    }

    #[test]
    fn units_new_matches_from_physical_case() {
        let a = LbmUnits::new(0.005, 0.05, 10.0, 1.225).expect("valid units");
        let b = LbmUnits::from_physical_case(0.1, 20.0, 0.05, 10.0, 1.225).expect("valid units");
        assert_eq!(a, b);
    }

    /// `Re < 1` used to be silently clamped to `Re = 1`, which returns a
    /// viscosity for a Reynolds number the caller never asked for.
    #[test]
    fn conversion_refuses_degenerate_inputs() {
        let u = LbmUnits::from_physical_case(0.1, 20.0, 0.05, 10.0, 1.225).expect("valid units");
        for re in [0.0, -5.0, f64::NAN, f64::INFINITY] {
            match u.nu_lbm(0.05, 20.0, re) {
                Err(GpuError::BadInput { field: "reynolds", .. }) => {}
                other => panic!("Re={re} should be refused, got {other:?}"),
            }
        }
        // Re = 0.5 is a legitimate number, not an error: tau would exceed the
        // stable BGK range, and that check belongs to the solver, not here.
        assert!((u.nu_lbm(0.05, 20.0, 0.5).expect("Re 0.5 is valid") - 2.0).abs() < 1e-12);
        assert!(LbmUnits::new(0.0, 0.05, 10.0, 1.225).is_err());
        assert!(LbmUnits::new(0.005, 0.0, 10.0, 1.225).is_err());
        assert!(LbmUnits::new(0.005, 0.05, 0.0, 1.225).is_err());
        assert!(LbmUnits::new(0.005, 0.05, 10.0, 0.0).is_err());
        assert!(LbmUnits::from_physical_case(0.0, 20.0, 0.05, 10.0, 1.225).is_err());
        assert!(LbmUnits::from_physical_case(0.1, 0.0, 0.05, 10.0, 1.225).is_err());
    }
}
