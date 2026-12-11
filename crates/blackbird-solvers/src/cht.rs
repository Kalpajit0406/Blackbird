//! Phase P6.2: Conjugate Heat Transfer (CHT) coupling 1D/2D solid conduction
//! with convective fluid boundary layer across a shared thermal interface.

use faer::Mat;
use faer::linalg::solvers::PartialPivLu;
use faer::prelude::Solve;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChtConfig {
    pub wall_thickness_m: f64,
    pub k_solid_w_mk: f64,
    pub h_conv_w_m2k: f64,
    pub t_base_k: f64,
    pub t_fluid_inf_k: f64,
    pub n_solid_cells: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChtResult {
    pub t_interface_k: f64,
    pub heat_flux_w_m2: f64,
    pub solid_temps_k: Vec<f64>,
    pub analytic_t_interface_k: f64,
    pub analytic_heat_flux_w_m2: f64,
}

/// A CHT input the solver will not integrate.
///
/// A zero wall thickness used to divide by zero inside the conductance and
/// return `NaN` temperatures, which a caller could print as a result. The
/// solver now refuses the input and names the offending field.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ChtError {
    #[error("wall_thickness_m must be finite and > 0, got {0}")]
    BadWallThickness(f64),
    #[error("k_solid_w_mk must be finite and > 0, got {0}")]
    BadConductivity(f64),
    #[error("h_conv_w_m2k must be finite and > 0, got {0}")]
    BadConvectionCoefficient(f64),
    #[error("t_base_k must be finite and > 0, got {0}")]
    BadBaseTemperature(f64),
    #[error("t_fluid_inf_k must be finite and > 0, got {0}")]
    BadFluidTemperature(f64),
    #[error("the solid temperature solution is not finite at cell {cell}")]
    NonFiniteSolution { cell: usize },
}

/// Solves coupled solid conduction + convective fluid interface (CHT) via implicit
/// FVM linear system (`faer` LU) enforcing `q_solid == q_conv` at the wetted wall.
///
/// Every input is validated first: a non-positive or non-finite wall thickness,
/// conductivity, convection coefficient or temperature is refused by name
/// instead of producing `NaN` temperatures.
pub fn solve_conjugate_heat_transfer(cfg: &ChtConfig) -> Result<ChtResult, ChtError> {
    if !(cfg.wall_thickness_m.is_finite() && cfg.wall_thickness_m > 0.0) {
        return Err(ChtError::BadWallThickness(cfg.wall_thickness_m));
    }
    if !(cfg.k_solid_w_mk.is_finite() && cfg.k_solid_w_mk > 0.0) {
        return Err(ChtError::BadConductivity(cfg.k_solid_w_mk));
    }
    if !(cfg.h_conv_w_m2k.is_finite() && cfg.h_conv_w_m2k > 0.0) {
        return Err(ChtError::BadConvectionCoefficient(cfg.h_conv_w_m2k));
    }
    for (value, err) in [
        (cfg.t_base_k, ChtError::BadBaseTemperature as fn(f64) -> ChtError),
        (cfg.t_fluid_inf_k, ChtError::BadFluidTemperature),
    ] {
        // Temperatures are absolute, so a value at or below 0 K is not physical.
        if !(value.is_finite() && value > 0.0) {
            return Err(err(value));
        }
    }

    let n = cfg.n_solid_cells.max(2);
    let dx = cfg.wall_thickness_m / (n as f64);
    let k = cfg.k_solid_w_mk;
    let h = cfg.h_conv_w_m2k;

    let mut a = Mat::<f64>::zeros(n, n);
    let mut b = Mat::<f64>::zeros(n, 1);
    let cond = k / dx;

    for i in 0..n {
        if i == 0 {
            // Dirichlet base temperature at x = 0 (half-cell distance dx/2)
            let c_base = 2.0 * cond;
            a[(i, i)] = c_base + cond;
            a[(i, i + 1)] = -cond;
            b[(i, 0)] = c_base * cfg.t_base_k;
        } else if i == n - 1 {
            // Coupled CHT interface: series resistance (dx/(2k) + 1/h)
            let c_int = 1.0 / (0.5 * dx / k + 1.0 / h);
            a[(i, i - 1)] = -cond;
            a[(i, i)] = cond + c_int;
            b[(i, 0)] = c_int * cfg.t_fluid_inf_k;
        } else {
            a[(i, i - 1)] = -cond;
            a[(i, i)] = 2.0 * cond;
            a[(i, i + 1)] = -cond;
        }
    }

    let sol = PartialPivLu::new(a.as_ref()).solve(&b);
    let solid_temps_k: Vec<f64> = (0..n).map(|i| sol[(i, 0)]).collect();
    if let Some(cell) = solid_temps_k.iter().position(|t| !t.is_finite()) {
        return Err(ChtError::NonFiniteSolution { cell });
    }
    let t_last = solid_temps_k[n - 1];
    let q_num = (t_last - cfg.t_fluid_inf_k) / (0.5 * dx / k + 1.0 / h);
    let t_iface_num = cfg.t_fluid_inf_k + q_num / h;

    let r_tot = cfg.wall_thickness_m / k + 1.0 / h;
    let q_analytic = (cfg.t_base_k - cfg.t_fluid_inf_k) / r_tot;
    let t_iface_analytic = cfg.t_fluid_inf_k + q_analytic / h;

    Ok(ChtResult {
        t_interface_k: t_iface_num,
        heat_flux_w_m2: q_num,
        solid_temps_k,
        analytic_t_interface_k: t_iface_analytic,
        analytic_heat_flux_w_m2: q_analytic,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cht_matches_exact_series_thermal_resistance() {
        let cfg = ChtConfig {
            wall_thickness_m: 0.02,
            k_solid_w_mk: 160.0, // Al 6061
            h_conv_w_m2k: 250.0,
            t_base_k: 400.0,
            t_fluid_inf_k: 288.15,
            n_solid_cells: 20,
        };
        let res = solve_conjugate_heat_transfer(&cfg).expect("valid CHT config");
        let rel_q = (res.heat_flux_w_m2 - res.analytic_heat_flux_w_m2).abs()
            / res.analytic_heat_flux_w_m2.abs();
        let rel_t = (res.t_interface_k - res.analytic_t_interface_k).abs()
            / res.analytic_t_interface_k;
        assert!(rel_q < 1e-6 && rel_t < 1e-6, "rel_q={rel_q} rel_t={rel_t}");
    }

    #[test]
    fn cht_refuses_non_physical_inputs_instead_of_returning_nan() {
        let good = ChtConfig {
            wall_thickness_m: 0.02,
            k_solid_w_mk: 160.0,
            h_conv_w_m2k: 250.0,
            t_base_k: 400.0,
            t_fluid_inf_k: 288.15,
            n_solid_cells: 20,
        };
        // Zero thickness used to divide by zero and hand back NaN temperatures.
        let mut cfg = good.clone();
        cfg.wall_thickness_m = 0.0;
        assert_eq!(
            solve_conjugate_heat_transfer(&cfg).unwrap_err(),
            ChtError::BadWallThickness(0.0)
        );

        let mut cfg = good.clone();
        cfg.k_solid_w_mk = -1.0;
        assert_eq!(
            solve_conjugate_heat_transfer(&cfg).unwrap_err(),
            ChtError::BadConductivity(-1.0)
        );

        let mut cfg = good.clone();
        cfg.h_conv_w_m2k = f64::NAN;
        assert!(matches!(
            solve_conjugate_heat_transfer(&cfg),
            Err(ChtError::BadConvectionCoefficient(_))
        ));

        let mut cfg = good.clone();
        cfg.t_base_k = 0.0;
        assert_eq!(
            solve_conjugate_heat_transfer(&cfg).unwrap_err(),
            ChtError::BadBaseTemperature(0.0)
        );

        let mut cfg = good.clone();
        cfg.t_fluid_inf_k = f64::INFINITY;
        assert!(matches!(
            solve_conjugate_heat_transfer(&cfg),
            Err(ChtError::BadFluidTemperature(_))
        ));
    }

    #[test]
    fn cht_energy_balance_holds_for_any_cell_count() {
        // The numerical interface temperature must equal the analytic one for
        // a coarse and a fine mesh: the discretisation is exact for a 1D wall
        // with a pure series resistance, so refinement cannot change it.
        let mut prev: Option<f64> = None;
        for n in [2usize, 5, 40] {
            let cfg = ChtConfig {
                wall_thickness_m: 0.02,
                k_solid_w_mk: 160.0,
                h_conv_w_m2k: 250.0,
                t_base_k: 400.0,
                t_fluid_inf_k: 288.15,
                n_solid_cells: n,
            };
            let res = solve_conjugate_heat_transfer(&cfg).expect("valid config");
            let rel = (res.heat_flux_w_m2 - res.analytic_heat_flux_w_m2).abs()
                / res.analytic_heat_flux_w_m2;
            assert!(rel < 1e-9, "n={n} rel_q={rel}");
            // Monotone temperature through the wall, base hotter than interface.
            assert!(res.solid_temps_k[0] > res.solid_temps_k[n.max(2) - 1]);
            if let Some(p) = prev {
                // Mesh-independent to solver accuracy, compared relatively.
                assert!((p - res.heat_flux_w_m2).abs() / p.abs() < 1e-9, "n={n}");
            }
            prev = Some(res.heat_flux_w_m2);
        }
    }
}
