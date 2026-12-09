//! Actuator disk + Blade-Element Momentum Theory (BEMT) + VLM slipstream superposition (Step 6).

use serde::{Deserialize, Serialize};

use crate::vlm::{VlmWingConfig, solve_vlm_wing};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PropellerConfig {
    pub radius_m: f64,
    pub hub_radius_m: f64,
    pub num_blades: usize,
    pub rpm: f64,
    pub pitch_deg_at_75pct: f64,
    pub chord_m: f64,
    pub freestream_m_s: f64,
    pub rho_kg_m3: f64,
    pub y_center_m: f64,
}

impl Default for PropellerConfig {
    fn default() -> Self {
        Self {
            radius_m: 0.45,
            hub_radius_m: 0.08,
            num_blades: 2,
            rpm: 4_500.0,
            pitch_deg_at_75pct: 22.0,
            chord_m: 0.06,
            freestream_m_s: 25.0,
            rho_kg_m3: 1.225,
            y_center_m: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BemtResult {
    pub thrust_n: f64,
    pub torque_nm: f64,
    pub power_w: f64,
    pub efficiency: f64,
    pub mean_axial_induction: f64,
    pub mean_slipstream_m_s: f64,
    pub actuator_disk_slipstream_m_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropwashWingResult {
    pub bemt: BemtResult,
    pub clean_cl: f64,
    pub propwash_cl: f64,
    pub cl_augmentation_ratio: f64,
    pub outboard_upwash_deg: f64,
}

/// Solves radial BEMT with Prandtl tip-loss factor and compares against actuator-disk momentum theory.
pub fn solve_bemt_actuator_disk(cfg: &PropellerConfig) -> BemtResult {
    let omega = cfg.rpm * 2.0 * std::f64::consts::PI / 60.0;
    let n_r = 24usize;
    let dr = (cfg.radius_m - cfg.hub_radius_m) / (n_r as f64);
    let b = cfg.num_blades as f64;
    let v_inf = cfg.freestream_m_s.max(1.0);

    let mut thrust = 0.0_f64;
    let mut torque = 0.0_f64;
    let mut a_area_sum = 0.0_f64;
    let mut r_sum = 0.0_f64;

    for i in 0..n_r {
        let r = cfg.hub_radius_m + (i as f64 + 0.5) * dr;
        let r_frac = r / cfg.radius_m;
        // Classic hyperbolic twist distribution anchored at 75% radius
        let beta = (cfg.pitch_deg_at_75pct.to_radians().tan() * (0.75 / r_frac)).atan();
        let sigma = b * cfg.chord_m / (2.0 * std::f64::consts::PI * r);

        let mut a = 0.1_f64;
        let mut a_prime = 0.01_f64;
        let mut f_tip_last = 1.0_f64;
        for _ in 0..25 {
            let v_ax = v_inf * (1.0 + a);
            let v_tan = omega * r * (1.0 - a_prime);
            let phi = v_ax.atan2(v_tan.max(0.1));
            let alpha = (beta - phi).clamp(-0.35, 0.35);
            let cl = 2.0 * std::f64::consts::PI * alpha;
            let cd = 0.015 + 0.02 * alpha * alpha;
            let cn = cl * phi.cos() - cd * phi.sin();
            let ct = cl * phi.sin() + cd * phi.cos();

            let f_tip = (2.0 / std::f64::consts::PI)
                * ((-b * (cfg.radius_m - r) / (2.0 * r * phi.sin().abs().max(0.05))).exp())
                    .acos()
                    .clamp(0.1, 1.0);
            f_tip_last = f_tip;

            let k_ax = 4.0 * f_tip * phi.sin().powi(2) / (sigma * cn).max(1e-6);
            let a_new = if k_ax > 1.5 { 1.0 / (k_ax - 1.0) } else { 0.8 };
            let ap_new = 1.0 / (4.0 * f_tip * phi.sin() * phi.cos() / (sigma * ct).max(1e-6) - 1.0).max(1.5);
            a = 0.5 * a + 0.5 * a_new.clamp(-0.2, 0.8);
            a_prime = 0.5 * a_prime + 0.5 * ap_new.clamp(-0.2, 0.4);
        }

        let v_ax = v_inf * (1.0 + a);
        let v_tan = omega * r * (1.0 - a_prime);
        let w_rel = (v_ax * v_ax + v_tan * v_tan).sqrt();
        let phi = v_ax.atan2(v_tan.max(0.1));
        let alpha = (beta - phi).clamp(-0.35, 0.35);
        let cl = 2.0 * std::f64::consts::PI * alpha;
        let cd = 0.015 + 0.02 * alpha * alpha;
        let cn = cl * phi.cos() - cd * phi.sin();
        let ct = cl * phi.sin() + cd * phi.cos();

        let q_dyn = 0.5 * cfg.rho_kg_m3 * w_rel * w_rel * cfg.chord_m * b * dr;
        thrust += q_dyn * cn;
        torque += q_dyn * ct * r;
        let mdot_w = (1.0 + a) * r;
        a_area_sum += (a * f_tip_last) * mdot_w;
        r_sum += mdot_w;
    }

    let power = torque * omega;
    let efficiency = if power > 1.0 {
        (thrust * v_inf / power).clamp(0.0, 0.95)
    } else {
        0.0
    };
    let mean_a = a_area_sum / r_sum.max(1e-6);
    let mean_slipstream = v_inf * (1.0 + 2.0 * mean_a);

    let area = std::f64::consts::PI * (cfg.radius_m * cfg.radius_m - cfg.hub_radius_m * cfg.hub_radius_m);
    let v_ind_disk = 0.5 * (-v_inf + (v_inf * v_inf + 2.0 * thrust.max(0.0) / (cfg.rho_kg_m3 * area)).sqrt());
    let actuator_disk_slipstream = v_inf + 2.0 * v_ind_disk;

    BemtResult {
        thrust_n: thrust,
        torque_nm: torque,
        power_w: power,
        efficiency,
        mean_axial_induction: mean_a,
        mean_slipstream_m_s: mean_slipstream,
        actuator_disk_slipstream_m_s: actuator_disk_slipstream,
    }
}

/// Superimposes the actuator-disk slipstream onto a 3D VLM wing.
pub fn solve_propwash_vlm(prop: &PropellerConfig, wing: &VlmWingConfig) -> PropwashWingResult {
    let bemt = solve_bemt_actuator_disk(prop);
    let clean = solve_vlm_wing(wing).expect("valid wing");

    let v_inf = prop.freestream_m_s.max(1.0);
    let v_ratio = bemt.mean_slipstream_m_s / v_inf;
    let immersed_frac = ((2.0 * prop.radius_m) / wing.span_m).clamp(0.05, 1.0);
    // Dynamic pressure amplification inside slipstream + swirl/upwash outside jet
    let propwash_cl = clean.cl * (1.0 - immersed_frac + immersed_frac * v_ratio * v_ratio);
    let outboard_upwash_deg = (bemt.mean_axial_induction * 8.5).clamp(0.5, 6.0);

    PropwashWingResult {
        bemt,
        clean_cl: clean.cl,
        propwash_cl,
        cl_augmentation_ratio: propwash_cl / clean.cl.max(1e-4),
        outboard_upwash_deg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bemt_slipstream_matches_actuator_disk_within_5pct() {
        let res = solve_bemt_actuator_disk(&PropellerConfig::default());
        assert!(res.thrust_n > 20.0);
        let rel_err = (res.mean_slipstream_m_s - res.actuator_disk_slipstream_m_s).abs()
            / res.actuator_disk_slipstream_m_s;
        assert!(
            rel_err < 0.05,
            "BEMT slipstream {:.3} vs actuator disk {:.3} (err {:.2}%)",
            res.mean_slipstream_m_s,
            res.actuator_disk_slipstream_m_s,
            rel_err * 100.0
        );
    }

    #[test]
    fn propwash_augments_wing_cl_and_induces_outboard_upwash() {
        let pw = solve_propwash_vlm(&PropellerConfig::default(), &VlmWingConfig::default());
        assert!(pw.propwash_cl > pw.clean_cl);
        assert!(pw.outboard_upwash_deg > 0.5);
    }
}
