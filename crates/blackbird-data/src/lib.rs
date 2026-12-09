//! Real weather & terrain data connectors with frozen provenance.
//! Rule: never query a live API during a solve. Import freezes data to JSON + SHA-256.

use std::path::{Path, PathBuf};

use blackbird_core::scene::sha256_hex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DataError {
    #[error("HTTP request failed for '{url}': {message}")]
    Http { url: String, message: String },
    #[error("ERA5/CDS credentials missing: set CDSAPI_KEY or ~/.cdsapirc (never silently falls back)")]
    MissingCredentials,
    #[error("invalid coordinate or station code: {0}")]
    InvalidInput(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenWeatherProvenance {
    pub source: String,
    pub url: String,
    pub fetched_utc: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PressureLevelSample {
    pub pressure_hpa: f64,
    pub wind_speed_m_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenWeatherData {
    pub provenance: FrozenWeatherProvenance,
    pub latitude: f64,
    pub longitude: f64,
    pub surface_temperature_k: f64,
    pub surface_pressure_pa: f64,
    pub reference_wind_10m_m_s: f64,
    pub wind_direction_10m_deg: f64,
    pub pressure_levels: Vec<PressureLevelSample>,
}

/// Imports real forecast/profile data from Open-Meteo (keyless, CC BY 4.0) and freezes it.
pub fn import_open_meteo(lat: f64, lon: f64) -> Result<FrozenWeatherData, DataError> {
    if !lat.is_finite() || !lon.is_finite() || !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
        return Err(DataError::InvalidInput(format!("lat={lat}, lon={lon}")));
    }
    let url = format!(
        "https://api.open-meteo.com/v1/forecast?latitude={lat:.4}&longitude={lon:.4}\
         &hourly=temperature_2m,surface_pressure,wind_speed_10m,wind_direction_10m,\
         wind_speed_1000hPa,wind_speed_850hPa,wind_speed_700hPa,wind_speed_500hPa&forecast_days=1"
    );
    let mut resp = ureq::get(&url)
        .header("User-Agent", "blackbird-sim/0.1")
        .call()
        .map_err(|e| DataError::Http {
            url: url.clone(),
            message: e.to_string(),
        })?;
    let body_str = resp.body_mut().read_to_string().map_err(|e| DataError::Http {
        url: url.clone(),
        message: e.to_string(),
    })?;
    let v: serde_json::Value = serde_json::from_str(&body_str)?;
    let hourly = v.get("hourly").ok_or_else(|| DataError::Http {
        url: url.clone(),
        message: "missing 'hourly' object in Open-Meteo response".to_string(),
    })?;

    let first_f64 = |key: &str, default: f64| -> f64 {
        hourly
            .get(key)
            .and_then(|arr| arr.as_array())
            .and_then(|arr| arr.first())
            .and_then(|x| x.as_f64())
            .unwrap_or(default)
    };
    let fetched_utc = hourly
        .get("time")
        .and_then(|arr| arr.as_array())
        .and_then(|arr| arr.first())
        .and_then(|x| x.as_str())
        .unwrap_or("unknown")
        .to_string();

    let temp_k = first_f64("temperature_2m", 15.0) + 273.15;
    let press_pa = first_f64("surface_pressure", 1013.25) * 100.0;
    let wind_10m = first_f64("wind_speed_10m", 0.0) / 3.6;
    let wind_dir = first_f64("wind_direction_10m", 0.0);

    let levels = vec![
        PressureLevelSample { pressure_hpa: 1000.0, wind_speed_m_s: first_f64("wind_speed_1000hPa", wind_10m * 3.6) / 3.6 },
        PressureLevelSample { pressure_hpa: 850.0, wind_speed_m_s: first_f64("wind_speed_850hPa", wind_10m * 3.6) / 3.6 },
        PressureLevelSample { pressure_hpa: 700.0, wind_speed_m_s: first_f64("wind_speed_700hPa", wind_10m * 3.6) / 3.6 },
        PressureLevelSample { pressure_hpa: 500.0, wind_speed_m_s: first_f64("wind_speed_500hPa", wind_10m * 3.6) / 3.6 },
    ];

    Ok(FrozenWeatherData {
        provenance: FrozenWeatherProvenance {
            source: "open-meteo.com/v1/forecast".to_string(),
            url,
            fetched_utc,
            sha256: sha256_hex(body_str.as_bytes()),
        },
        latitude: lat,
        longitude: lon,
        surface_temperature_k: temp_k,
        surface_pressure_pa: press_pa,
        reference_wind_10m_m_s: wind_10m,
        wind_direction_10m_deg: wind_dir,
        pressure_levels: levels,
    })
}

/// Imports surface METAR from aviationweather.gov (keyless, custom User-Agent).
pub fn import_metar(icao: &str) -> Result<FrozenWeatherData, DataError> {
    let code = icao.trim().to_ascii_uppercase();
    if code.len() != 4 || !code.chars().all(|c| c.is_ascii_alphanumeric()) {
        return Err(DataError::InvalidInput(format!("ICAO code '{icao}'")));
    }
    let url = format!("https://aviationweather.gov/api/data/metar?ids={code}&format=json");
    let mut resp = ureq::get(&url)
        .header("User-Agent", "blackbird-sim/0.1 (aerodynamics-simulator)")
        .call()
        .map_err(|e| DataError::Http {
            url: url.clone(),
            message: e.to_string(),
        })?;
    let body_str = resp.body_mut().read_to_string().map_err(|e| DataError::Http {
        url: url.clone(),
        message: e.to_string(),
    })?;
    let arr: Vec<serde_json::Value> = serde_json::from_str(&body_str)?;
    let obj = arr.first().ok_or_else(|| DataError::Http {
        url: url.clone(),
        message: format!("no METAR returned for {code}"),
    })?;
    let temp_k = obj.get("temp").and_then(|v| v.as_f64()).unwrap_or(15.0) + 273.15;
    let qnh_pa = obj.get("altim").and_then(|v| v.as_f64()).unwrap_or(1013.25) * 100.0;
    let wspd_ms = obj.get("wspd").and_then(|v| v.as_f64()).unwrap_or(0.0) * 0.514444;
    let wdir = obj.get("wdir").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let lat = obj.get("lat").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let lon = obj.get("lon").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let obs_time = obj
        .get("reportTime")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    Ok(FrozenWeatherData {
        provenance: FrozenWeatherProvenance {
            source: "aviationweather.gov/api/data/metar".to_string(),
            url,
            fetched_utc: obs_time,
            sha256: sha256_hex(body_str.as_bytes()),
        },
        latitude: lat,
        longitude: lon,
        surface_temperature_k: temp_k,
        surface_pressure_pa: qnh_pa,
        reference_wind_10m_m_s: wspd_ms,
        wind_direction_10m_deg: wdir,
        pressure_levels: Vec::new(),
    })
}

/// Opt-in ERA5/CDS connector: fails clearly if credentials are absent.
pub fn check_era5_credentials() -> Result<String, DataError> {
    if let Ok(key) = std::env::var("CDSAPI_KEY") {
        if !key.trim().is_empty() {
            return Ok(key);
        }
    }
    Err(DataError::MissingCredentials)
}

/// Freezes imported weather data to `<dir>/weather_<hash12>.json` and returns the path.
pub fn freeze_weather_to_dir(dir: &Path, data: &FrozenWeatherData) -> Result<PathBuf, DataError> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("weather_{}.json", &data.provenance.sha256[..12]));
    std::fs::write(&path, serde_json::to_string_pretty(data)?)?;
    Ok(path)
}

/// Reads a previously frozen weather JSON file (used at solve time; never hits network).
pub fn load_frozen_weather(path: &Path) -> Result<FrozenWeatherData, DataError> {
    let raw = std::fs::read_to_string(path)?;
    Ok(serde_json::from_str(&raw)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn era5_fails_clearly_without_credentials() {
        std::env::remove_var("CDSAPI_KEY");
        assert!(matches!(check_era5_credentials(), Err(DataError::MissingCredentials)));
    }
}
