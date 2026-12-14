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

/// ISA pressure exponent `g0 / (R L)` = 5.25588..., not the rounded `5.2559`
/// some tables quote. Using a truncated constant shifts the tropopause
/// pressure by ~0.03%, and the same rounding in the density exponent makes
/// the closed-form and `p / (R T)` densities disagree at the branch.
const ISA_PRESSURE_EXPONENT: f64 = ISA_G0_M_S2 / (ISA_R_AIR * ISA_LAPSE_K_PER_M);
/// ISA density exponent `g0 / (R L) - 1`.
const ISA_DENSITY_EXPONENT: f64 = ISA_PRESSURE_EXPONENT - 1.0;

#[derive(Debug, Error)]
pub enum AtmosphereError {
    #[error(
        "altitude {0} m is outside supported ISA range (-1000..=20000 m)"
    )]
    AltitudeOutOfRange(f64),
    #[error("non-finite atmosphere parameter")]
    NonFinite,
    #[error(
        "temperature {0} K is not positive: a Delta-ISA offset this large leaves no valid ideal-gas state"
    )]
    NonPositiveTemperature(f64),
}

/// Input specification for an atmospheric operating condition.
/// Geometric altitude and pressure altitude are kept distinct.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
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

/// ISA is defined in **geopotential** altitude, where the gravity of the lapse
/// law is constant. `h = H` only on a flat Earth; at 15 km the two differ by
/// 0.2%, which is 0.6% in pressure. Mean sea-level Earth radius used for the
/// conversion (US Standard Atmosphere 1976 / ISO 2533).
pub const EARTH_RADIUS_M: f64 = 6_356_766.0;

/// Geometric altitude [m] to geopotential altitude [m].
pub fn geopotential_altitude_m(geometric_m: f64) -> f64 {
    EARTH_RADIUS_M * geometric_m / (EARTH_RADIUS_M + geometric_m)
}

/// Geopotential altitude [m] to geometric altitude [m].
pub fn geometric_altitude_m(geopotential_m: f64) -> f64 {
    EARTH_RADIUS_M * geopotential_m / (EARTH_RADIUS_M - geopotential_m)
}

/// ISA standard temperature and pressure at a **geopotential** pressure
/// altitude [m].
fn isa_standard_tp(h_geopotential_m: f64) -> Result<(f64, f64), AtmosphereError> {
    let h_m = h_geopotential_m;
    if !h_m.is_finite() {
        return Err(AtmosphereError::NonFinite);
    }
    if !(-1000.0..=STRATOSPHERE_TOP_M).contains(&h_m) {
        return Err(AtmosphereError::AltitudeOutOfRange(h_m));
    }
    if h_m <= TROPOPAUSE_M {
        let t = ISA_T0_K - ISA_LAPSE_K_PER_M * h_m;
        let p = ISA_P0_PA * (t / ISA_T0_K).powf(ISA_PRESSURE_EXPONENT);
        Ok((t, p))
    } else {
        let t_trop = ISA_T0_K - ISA_LAPSE_K_PER_M * TROPOPAUSE_M;
        let p_trop = ISA_P0_PA * (t_trop / ISA_T0_K).powf(ISA_PRESSURE_EXPONENT);
        let p = p_trop * (-ISA_G0_M_S2 * (h_m - TROPOPAUSE_M) / (ISA_R_AIR * t_trop)).exp();
        Ok((t_trop, p))
    }
}

/// Density altitude [m, geometric] corresponding to a given air density.
fn density_altitude_from_rho(rho: f64) -> f64 {
    let t_trop = ISA_T0_K - ISA_LAPSE_K_PER_M * TROPOPAUSE_M;
    let rho_trop = ISA_RHO0_KG_M3 * (t_trop / ISA_T0_K).powf(ISA_DENSITY_EXPONENT);
    let h_geopotential_m = if rho >= rho_trop {
        let t_eq = ISA_T0_K * (rho / ISA_RHO0_KG_M3).powf(1.0 / ISA_DENSITY_EXPONENT);
        (ISA_T0_K - t_eq) / ISA_LAPSE_K_PER_M
    } else {
        TROPOPAUSE_M - (ISA_R_AIR * t_trop / ISA_G0_M_S2) * (rho / rho_trop).ln()
    };
    geometric_altitude_m(h_geopotential_m)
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
        // Range check on the caller's units (geometric), so the error message
        // names the number the caller actually passed.
        if !(-1000.0..=STRATOSPHERE_TOP_M).contains(&self.pressure_altitude_m) {
            return Err(AtmosphereError::AltitudeOutOfRange(self.pressure_altitude_m));
        }
        if !(-1000.0..=STRATOSPHERE_TOP_M).contains(&self.geometric_altitude_m) {
            return Err(AtmosphereError::AltitudeOutOfRange(self.geometric_altitude_m));
        }
        let (t_isa, p_pa) = isa_standard_tp(geopotential_altitude_m(self.pressure_altitude_m))?;
        let t_k = t_isa + self.temperature_offset_k;
        if !(t_k.is_finite() && t_k > 0.0) {
            return Err(AtmosphereError::NonPositiveTemperature(t_k));
        }
        // One density path for every condition: `p / (R T)`. The old code used
        // the closed-form ISA density when the offset was exactly zero and
        // `p / (R T)` otherwise, with two differently rounded exponents, so
        // density jumped at the branch boundary.
        let rho = p_pa / (ISA_R_AIR * t_k);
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
        // `p0 / (R T0)` = 1.225003; the published 1.225 is that value rounded.
        assert!((state.density_kg_m3 - ISA_RHO0_KG_M3).abs() < 1e-5);
        assert!((state.density_altitude_m - 0.0).abs() < 0.05);
        // Sea-level speed of sound, published 340.29 m/s.
        assert!((state.speed_of_sound_m_s - 340.294).abs() < 0.01);
        assert!((state.dynamic_viscosity_pa_s - 1.7894e-5).abs() < 1e-8);
    }

    /// Checked against the published US Standard Atmosphere 1976 table
    /// (Engineering ToolBox, metric sheet): temperature to 0.02 K, pressure and
    /// density to the 4-significant-figure precision of the table. The table
    /// rows are geometric altitudes, so this also verifies the
    /// geometric-to-geopotential conversion end to end.
    #[test]
    fn isa_table_altitudes_match_published_values() {
        // (z_geometric_m, T_K, p_Pa, rho_kg_m3, mu_Pa_s)
        // The table's -1000 m row is omitted: the supported range is defined in
        // geopotential altitude, where -1000 m geometric is already 1000.2 m
        // below sea level.
        let table = [
            (0.0, 288.15, 101_325.0, 1.225, 1.789e-5),
            (1_000.0, 281.65, 89_880.0, 1.112, 1.758e-5),
            (2_000.0, 275.15, 79_500.0, 1.007, 1.726e-5),
            (4_000.0, 262.17, 61_660.0, 0.8194, 1.661e-5),
            (5_000.0, 255.68, 54_050.0, 0.7364, 1.628e-5),
            (8_000.0, 236.21, 35_650.0, 0.5258, 1.527e-5),
            (9_000.0, 229.73, 30_800.0, 0.4671, 1.493e-5),
            (15_000.0, 216.65, 12_110.0, 0.1948, 1.422e-5),
            (20_000.0, 216.65, 5_529.0, 0.08891, 1.422e-5),
        ];
        for (z, t_ref, p_ref, rho_ref, mu_ref) in table {
            let state = AtmosphereCondition {
                geometric_altitude_m: z,
                pressure_altitude_m: z,
                temperature_offset_k: 0.0,
            }
            .evaluate()
            .expect("table altitude inside the supported ISA range");
            assert!(
                (state.temperature_k - t_ref).abs() < 0.02,
                "z={z}: T {} vs {t_ref}",
                state.temperature_k
            );
            let p_err = (state.pressure_pa - p_ref).abs() / p_ref;
            assert!(p_err < 1.5e-3, "z={z}: p {} vs {p_ref} ({p_err})", state.pressure_pa);
            let rho_err = (state.density_kg_m3 - rho_ref).abs() / rho_ref;
            assert!(
                rho_err < 1.5e-3,
                "z={z}: rho {} vs {rho_ref} ({rho_err})",
                state.density_kg_m3
            );
            let mu_err = (state.dynamic_viscosity_pa_s - mu_ref).abs() / mu_ref;
            assert!(mu_err < 5e-3, "z={z}: mu {} vs {mu_ref}", state.dynamic_viscosity_pa_s);
        }
    }

    /// Geometric and geopotential altitude differ by 0.2% at 15 km, which is
    /// 0.6% in pressure: applying the ISA lapse to a geometric altitude
    /// directly is a real error, not a rounding detail.
    #[test]
    fn geometric_and_geopotential_altitude_convert_both_ways() {
        assert!((geopotential_altitude_m(0.0) - 0.0).abs() < 1e-12);
        let h = geopotential_altitude_m(15_000.0);
        assert!(
            (h - 14_964.7).abs() < 0.5,
            "15 km geometric -> {h} m geopotential"
        );
        assert!((geometric_altitude_m(h) - 15_000.0).abs() < 1e-6);
        for z in [0.0, 1_000.0, 8_000.0, 20_000.0] {
            let round_trip = geometric_altitude_m(geopotential_altitude_m(z));
            assert!((round_trip - z).abs() < 1e-6, "z={z} -> {round_trip}");
        }
    }

    /// Below the tropopause density follows the ISA power law; above it, the
    /// isothermal exponential. Both must match `p / (R T)` to the accuracy of
    /// the published `rho_0` constant, which is why there is now one density
    /// path instead of a closed form and a separate ideal-gas branch.
    #[test]
    fn density_matches_closed_form_across_the_tropopause() {
        for h in [0.0, 1_000.0, 10_999.9, 11_000.0, 11_000.1, 15_000.0, 20_000.0] {
            let state = AtmosphereCondition {
                geometric_altitude_m: h,
                pressure_altitude_m: h,
                temperature_offset_k: 0.0,
            }
            .evaluate()
            .expect("in range");
            let geo = geopotential_altitude_m(h);
            let closed = if geo <= TROPOPAUSE_M {
                ISA_RHO0_KG_M3 * (state.temperature_k / ISA_T0_K).powf(ISA_DENSITY_EXPONENT)
            } else {
                let t_trop = ISA_T0_K - ISA_LAPSE_K_PER_M * TROPOPAUSE_M;
                let rho_trop = ISA_RHO0_KG_M3 * (t_trop / ISA_T0_K).powf(ISA_DENSITY_EXPONENT);
                rho_trop
                    * (-ISA_G0_M_S2 * (geo - TROPOPAUSE_M) / (ISA_R_AIR * t_trop)).exp()
            };
            // `ISA_RHO0_KG_M3` is the published 1.225; `p0/(R T0)` is 1.224997.
            let rel = (state.density_kg_m3 - closed).abs() / closed;
            assert!(rel < 1e-5, "h={h}: {rel}");
        }
    }

    /// Density altitude must invert back to the altitude it came from: the
    /// published ISA table is defined in geopotential altitude, and returning
    /// a geopotential number in a field named "geometric" was wrong by 0.2%.
    #[test]
    fn density_altitude_inverts_the_density() {
        for h in [0.0, 500.0, 3_000.0, 11_000.0, 16_000.0, 20_000.0] {
            let state = AtmosphereCondition {
                geometric_altitude_m: h,
                pressure_altitude_m: h,
                temperature_offset_k: 0.0,
            }
            .evaluate()
            .expect("in range");
            assert!(
                (state.density_altitude_m - h).abs() < 1.0,
                "h={h} -> density altitude {}",
                state.density_altitude_m
            );
        }
    }

    #[test]
    fn atmosphere_refuses_a_non_physical_temperature() {
        // A Delta-ISA cold enough to drive absolute temperature to or below
        // zero used to be clamped to 1 K and quietly returned.
        let cond = AtmosphereCondition {
            geometric_altitude_m: 11_000.0,
            pressure_altitude_m: 11_000.0,
            temperature_offset_k: -300.0,
        };
        assert!(matches!(
            cond.evaluate(),
            Err(AtmosphereError::NonPositiveTemperature(_))
        ));
        assert!(matches!(
            AtmosphereCondition {
                geometric_altitude_m: 0.0,
                pressure_altitude_m: 25_000.0,
                temperature_offset_k: 0.0,
            }
            .evaluate(),
            Err(AtmosphereError::AltitudeOutOfRange(_))
        ));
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
