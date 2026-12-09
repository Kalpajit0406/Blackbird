//! Phase 6: Particle simulations — DEM (granular contact + Archard wear)
//! and one-way Lagrangian DPM (particle tracking in an aero velocity field).

use blackbird_core::scene::sha256_hex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ParticleError {
    #[error("invalid particle simulation parameter: {0}")]
    InvalidParam(String),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DemParticle {
    pub pos_m: [f64; 3],
    pub vel_mps: [f64; 3],
    pub radius_m: f64,
    pub mass_kg: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DemWallResult {
    pub final_particles: Vec<DemParticle>,
    pub cumulative_wear_volume_m3: f64,
    pub max_contact_force_n: f64,
    pub results_hash: String,
}

/// Runs DEM granular particles against a rigid `z = 0` wall with linear spring-dashpot
/// normal contact, Coulomb sliding friction, and Archard wear (`V_wear = k_w * F_n * ds`).
#[allow(clippy::too_many_arguments)]
pub fn run_dem_wall_impact(
    mut particles: Vec<DemParticle>,
    k_n: f64,
    c_n: f64,
    mu_friction: f64,
    archard_k_per_pa: f64,
    gravity_z: f64,
    dt_s: f64,
    steps: usize,
) -> Result<DemWallResult, ParticleError> {
    if particles.is_empty() || dt_s <= 0.0 {
        return Err(ParticleError::InvalidParam("particles non-empty and dt > 0 required".into()));
    }
    let mut wear_vol = 0.0_f64;
    let mut max_fn = 0.0_f64;

    for _ in 0..steps {
        for p in &mut particles {
            let pen = (p.radius_m - p.pos_m[2]).max(0.0);
            let mut f = [0.0, 0.0, p.mass_kg * gravity_z];
            if pen > 0.0 {
                let fn_val = (k_n * pen - c_n * p.vel_mps[2]).max(0.0);
                max_fn = max_fn.max(fn_val);
                f[2] += fn_val;
                let vt = p.vel_mps[0].hypot(p.vel_mps[1]);
                if vt > 1e-12 {
                    let ft = mu_friction * fn_val;
                    f[0] -= ft * p.vel_mps[0] / vt;
                    f[1] -= ft * p.vel_mps[1] / vt;
                    wear_vol += archard_k_per_pa * fn_val * vt * dt_s;
                }
            }
            for (d, &fd) in f.iter().enumerate() {
                p.vel_mps[d] += (fd / p.mass_kg) * dt_s;
                p.pos_m[d] += p.vel_mps[d] * dt_s;
            }
        }
    }

    let results_hash = sha256_hex(&serde_json::to_vec(&(wear_vol, max_fn))?);
    Ok(DemWallResult {
        final_particles: particles,
        cumulative_wear_volume_m3: wear_vol,
        max_contact_force_n: max_fn,
        results_hash,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DpmTrajectoryResult {
    pub final_pos_m: [f64; 3],
    pub final_vel_mps: [f64; 3],
    pub results_hash: String,
}

/// One-way Lagrangian DPM particle tracking in a uniform/sampled fluid velocity
/// `u_fluid_mps` using Stokes / Schiller-Naumann drag.
#[allow(clippy::too_many_arguments)]
pub fn run_dpm_stokes_track(
    pos0: [f64; 3],
    vel0: [f64; 3],
    u_fluid_mps: [f64; 3],
    rho_fluid: f64,
    mu_fluid: f64,
    rho_particle: f64,
    diameter_m: f64,
    stokes_only: bool,
    dt_s: f64,
    steps: usize,
) -> Result<DpmTrajectoryResult, ParticleError> {
    if diameter_m <= 0.0 || dt_s <= 0.0 || mu_fluid <= 0.0 {
        return Err(ParticleError::InvalidParam("diameter, mu_fluid, and dt must be > 0".into()));
    }
    let tau_p = rho_particle * diameter_m * diameter_m / (18.0 * mu_fluid);
    let mut pos = pos0;
    let mut vel = vel0;

    for _ in 0..steps {
        let rel = [
            u_fluid_mps[0] - vel[0],
            u_fluid_mps[1] - vel[1],
            u_fluid_mps[2] - vel[2],
        ];
        let speed = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt();
        let re_p = rho_fluid * speed * diameter_m / mu_fluid;
        let f_drag = if stokes_only || re_p <= 1e-6 {
            1.0
        } else {
            1.0 + 0.15 * re_p.powf(0.687)
        };
        let coeff = f_drag / tau_p;
        // Semi-implicit Euler: v^{n+1} = (v^n + dt * coeff * u_f) / (1 + dt * coeff)
        for d in 0..3 {
            vel[d] = (vel[d] + dt_s * coeff * u_fluid_mps[d]) / (1.0 + dt_s * coeff);
            pos[d] += vel[d] * dt_s;
        }
    }

    let results_hash = sha256_hex(&serde_json::to_vec(&(pos, vel))?);
    Ok(DpmTrajectoryResult {
        final_pos_m: pos,
        final_vel_mps: vel,
        results_hash,
    })
}
