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

/// Solves coupled solid conduction + convective fluid interface (CHT) via implicit
/// FVM linear system (`faer` LU) enforcing `q_solid == q_conv` at the wetted wall.
pub fn solve_conjugate_heat_transfer(cfg: &ChtConfig) -> ChtResult {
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
    let t_last = solid_temps_k[n - 1];
    let q_num = (t_last - cfg.t_fluid_inf_k) / (0.5 * dx / k + 1.0 / h);
    let t_iface_num = cfg.t_fluid_inf_k + q_num / h;

    let r_tot = cfg.wall_thickness_m / k + 1.0 / h;
    let q_analytic = (cfg.t_base_k - cfg.t_fluid_inf_k) / r_tot;
    let t_iface_analytic = cfg.t_fluid_inf_k + q_analytic / h;

    ChtResult {
        t_interface_k: t_iface_num,
        heat_flux_w_m2: q_num,
        solid_temps_k,
        analytic_t_interface_k: t_iface_analytic,
        analytic_heat_flux_w_m2: q_analytic,
    }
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
        let res = solve_conjugate_heat_transfer(&cfg);
        let rel_q = (res.heat_flux_w_m2 - res.analytic_heat_flux_w_m2).abs()
            / res.analytic_heat_flux_w_m2.abs();
        let rel_t = (res.t_interface_k - res.analytic_t_interface_k).abs()
            / res.analytic_t_interface_k;
        assert!(rel_q < 1e-6 && rel_t < 1e-6, "rel_q={rel_q} rel_t={rel_t}");
    }
}
