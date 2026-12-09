//! International Standard Atmosphere (ISA) with delta-ISA offset and
//! explicit separation of geometric, pressure, and density altitudes.

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const ISA_T0_K: f64 = 288.15;
pub const ISA_P0_PA: f64 = 101_325.0;
pub const ISA_RHO0_KG_M3: f64 = 1.225;
pub const ISA_LAPSE_K_PER_M: f64 = 0.0065;
pub const ISA_G0_M_S2: f64 = 9.80665;
pub const ISA_R_AIR: f64 = 287.05287;
pub const ISA_GAMMA: f64 = 1.4;
pub const TROPOPAUSE_M: f64 = 11_000.0;
pub const STRATOSPHERE_TOP_M: f64 = 20_000.0;

#[derive(Debug, Error)]
pub enum AtmosphereError {
    #[error("altitude {0} m is outside supported ISA range (-1000..=20000 m)")]
    AltitudeOutOfRange(f64),
    #[error("non-finite atmosphere parameter")]
    NonFinite,
}

/// Input specification for an atmospheric operating condition.
/// Geometric altitude and pressure altitude are kept distinct.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct AtmosphereCondition {
    /// Geometric altitude above mean sea level [m].
    pub geometric_altitude_m: f64,
    /// Pressure altitude [m] (equals geometric_altitude_m under standard QNH 1013.25 hPa).
    pub pressure_altitude_m: f64,
    /// Temperature deviation from ISA [K] (Delta-ISA).
    #[serde(default)]
    pub temperature_offset_k: f64,
}

impl Default for AtmosphereCondition {
    fn default() -> Self {
        Self {
            geometric_altitude_m: 0.0,
            pressure_altitude_m: 0.0,
            temperature_offset_k: 0.0,
        }
    }
}

/// Computed atmospheric state in strict SI units.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct AtmosphereState {
    pub geometric_altitude_m: f64,
    pub pressure_altitude_m: f64,
    pub density_altitude_m: f64,
    pub temperature_offset_k: f64,
    pub temperature_k: f64,
    pub pressure_pa: f64,
    pub density_kg_m3: f64,
    pub dynamic_viscosity_pa_s: f64,
    pub kinematic_viscosity_m2_s: f64,
    pub speed_of_sound_m_s: f64,
}

/// Computes ISA standard temperature and pressure at a given pressure altitude [m].
fn isa_standard_tp(h_m: f64) -> Result<(f64, f64), AtmosphereError> {
    if !h_m.is_finite() {
        return Err(AtmosphereError::NonFinite);
    }
    if !(-1000.0..=STRATOSPHERE_TOP_M).contains(&h_m) {
        return Err(AtmosphereError::AltitudeOutOfRange(h_m));
    }
    if h_m <= TROPOPAUSE_M {
        let t = ISA_T0_K - ISA_LAPSE_K_PER_M * h_m;
        let p = ISA_P0_PA * (t / ISA_T0_K).powf(5.256);
        Ok((t, p))
    } else {
        let t_trop = ISA_T0_K - ISA_LAPSE_K_PER_M * TROPOPAUSE_M;
        let p_trop = ISA_P0_PA * (t_trop / ISA_T0_K).powf(5.256);
        let p = p_trop * (-ISA_G0_M_S2 * (h_m - TROPOPAUSE_M) / (ISA_R_AIR * t_trop)).exp();
        Ok((t_trop, p))
    }
}

/// Computes density altitude [m] corresponding to a given air density [kg/m^3].
fn density_altitude_from_rho(rho: f64) -> f64 {
    let t_trop = ISA_T0_K - ISA_LAPSE_K_PER_M * TROPOPAUSE_M;
    let rho_trop = ISA_RHO0_KG_M3 * (t_trop / ISA_T0_K).powf(4.256);
    if rho >= rho_trop {
        let t_eq = ISA_T0_K * (rho / ISA_RHO0_KG_M3).powf(1.0 / 4.256);
        (ISA_T0_K - t_eq) / ISA_LAPSE_K_PER_M
    } else {
        TROPOPAUSE_M - (ISA_R_AIR * t_trop / ISA_G0_M_S2) * (rho / rho_trop).ln()
    }
}

/// Sutherland's law for dry air dynamic viscosity [Pa*s].
pub fn sutherland_viscosity(temperature_k: f64) -> f64 {
    const MU_REF: f64 = 1.716e-5;
    const T_REF: f64 = 273.15;
    const S_REF: f64 = 110.4;
    MU_REF * (temperature_k / T_REF).powf(1.5) * (T_REF + S_REF) / (temperature_k + S_REF)
}

impl AtmosphereCondition {
    /// Evaluates the full ISA + Delta-ISA state.
    pub fn evaluate(&self) -> Result<AtmosphereState, AtmosphereError> {
        if !self.geometric_altitude_m.is_finite()
            || !self.pressure_altitude_m.is_finite()
            || !self.temperature_offset_k.is_finite()
        {
            return Err(AtmosphereError::NonFinite);
        }
        let (t_isa, p_pa) = isa_standard_tp(self.pressure_altitude_m)?;
        let t_k = (t_isa + self.temperature_offset_k).max(1.0);
        let rho = if self.temperature_offset_k == 0.0 && self.pressure_altitude_m <= TROPOPAUSE_M {
            ISA_RHO0_KG_M3 * (t_isa / ISA_T0_K).powf(4.256)
        } else {
            p_pa / (ISA_R_AIR * t_k)
        };
        let density_altitude_m = density_altitude_from_rho(rho);
        let mu = sutherland_viscosity(t_k);
        let nu = mu / rho;
        let a = (ISA_GAMMA * ISA_R_AIR * t_k).sqrt();

        Ok(AtmosphereState {
            geometric_altitude_m: self.geometric_altitude_m,
            pressure_altitude_m: self.pressure_altitude_m,
            density_altitude_m,
            temperature_offset_k: self.temperature_offset_k,
            temperature_k: t_k,
            pressure_pa: p_pa,
            density_kg_m3: rho,
            dynamic_viscosity_pa_s: mu,
            kinematic_viscosity_m2_s: nu,
            speed_of_sound_m_s: a,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sea_level_isa_matches_constants() {
        let state = AtmosphereCondition::default().evaluate().unwrap();
        assert!((state.temperature_k - 288.15).abs() < 1e-9);
        assert!((state.pressure_pa - 101_325.0).abs() < 1e-9);
        assert!((state.density_kg_m3 - 1.225).abs() < 1e-6);
        assert!((state.density_altitude_m - 0.0).abs() < 1e-4);
    }

    #[test]
    fn hot_day_increases_density_altitude() {
        let cond = AtmosphereCondition {
            geometric_altitude_m: 1000.0,
            pressure_altitude_m: 1000.0,
            temperature_offset_k: 20.0,
        };
        let state = cond.evaluate().unwrap();
        assert!(state.density_altitude_m > state.pressure_altitude_m + 500.0);
        assert!((state.geometric_altitude_m - 1000.0).abs() < 1e-9);
    }
}
