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

    let first_f64 = |key: &str| -> Option<f64> {
        hourly
            .get(key)
            .and_then(|arr| arr.as_array())
            .and_then(|arr| arr.first())
            .and_then(|x| x.as_f64())
    };
    // Required fields: defaulting a missing temperature or pressure would
    // silently invent weather, so a gap is an error that names the field.
    let required_f64 = |key: &str| -> Result<f64, DataError> {
        first_f64(key).ok_or_else(|| DataError::Http {
            url: url.clone(),
            message: format!("Open-Meteo response has no usable '{key}' value"),
        })
    };
    let fetched_utc = hourly
        .get("time")
        .and_then(|arr| arr.as_array())
        .and_then(|arr| arr.first())
        .and_then(|x| x.as_str())
        .ok_or_else(|| DataError::Http {
            url: url.clone(),
            message: "Open-Meteo response has no 'time' stamp, so the freeze has no provenance".to_string(),
        })?
        .to_string();

    let temp_k = required_f64("temperature_2m")? + 273.15;
    let press_pa = required_f64("surface_pressure")? * 100.0;
    // Open-Meteo reports wind in km/h.
    let wind_10m = required_f64("wind_speed_10m")? / 3.6;
    let wind_dir = required_f64("wind_direction_10m")?;

    // Pressure-level winds are optional (the API returns null for some
    // levels). An absent level is left out; it is never filled in from the
    // 10 m wind, which would fabricate an entire vertical profile.
    let mut levels = Vec::new();
    for (pressure_hpa, key) in [
        (1000.0, "wind_speed_1000hPa"),
        (850.0, "wind_speed_850hPa"),
        (700.0, "wind_speed_700hPa"),
        (500.0, "wind_speed_500hPa"),
    ] {
        if let Some(v) = first_f64(key) {
            levels.push(PressureLevelSample {
                pressure_hpa,
                wind_speed_m_s: v / 3.6,
            });
        }
    }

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
    let required = |obj: &serde_json::Value, key: &str, code: &str| -> Result<f64, DataError> {
        obj.get(key).and_then(|v| v.as_f64()).ok_or_else(|| DataError::Http {
            url: url.clone(),
            message: format!("METAR for {code} has no numeric '{key}'"),
        })
    };
    let temp_k = required(obj, "temp", &code)? + 273.15;
    let qnh_pa = required(obj, "altim", &code)? * 100.0;
    // METAR wind speed is in knots.
    let wspd_ms = required(obj, "wspd", &code)? * 0.514444;
    let wdir = required(obj, "wdir", &code)?;
    // Station coordinates are required: a 0/0 default would place the weather
    // in the Gulf of Guinea and look like real data.
    let lat = required(obj, "lat", &code)?;
    let lon = required(obj, "lon", &code)?;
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

/// `~/.cdsapirc` in the format the CDS client documents: an optional `url:`
/// line and a `key: <uid>:<api-key>` line.
fn cdsapirc_has_key(path: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    text.lines().any(|line| {
        line.trim()
            .strip_prefix("key:")
            .is_some_and(|value| !value.trim().is_empty())
    })
}

/// Opt-in ERA5/CDS connector: succeeds only when a real credential is present.
/// Looks at `CDSAPI_KEY` first, then `~/.cdsapirc` (the client's own format).
/// The key itself is never returned or logged.
pub fn check_era5_credentials() -> Result<(), DataError> {
    if std::env::var("CDSAPI_KEY").is_ok_and(|key| !key.trim().is_empty()) {
        return Ok(());
    }
    for var in ["HOME", "USERPROFILE"] {
        if let Ok(home) = std::env::var(var) {
            if !home.trim().is_empty() && cdsapirc_has_key(&Path::new(&home).join(".cdsapirc")) {
                return Ok(());
            }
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
        // Point the home lookup at a directory that cannot hold a cdsapirc,
        // so the test does not depend on the developer's real credentials.
        let empty_home = std::env::temp_dir().join("blackbird_no_cds_home");
        let _ = std::fs::create_dir_all(&empty_home);
        let saved: Vec<(String, Option<String>)> = ["HOME", "USERPROFILE"]
            .into_iter()
            .map(|k| (k.to_string(), std::env::var(k).ok()))
            .collect();
        for k in ["HOME", "USERPROFILE"] {
            std::env::set_var(k, &empty_home);
        }
        let result = check_era5_credentials();
        for (k, v) in saved {
            match v {
                Some(v) => std::env::set_var(&k, v),
                None => std::env::remove_var(&k),
            }
        }
        assert!(matches!(result, Err(DataError::MissingCredentials)));
    }

    #[test]
    fn cdsapirc_parsing_requires_a_non_empty_key_line() {
        let dir = std::env::temp_dir().join("blackbird_cdsapirc_test");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("cdsapirc");
        std::fs::write(&path, "url: https://cds.climate.copernicus.eu/api/v2\nkey: 1234:abcd\n")
            .expect("write");
        assert!(cdsapirc_has_key(&path));
        std::fs::write(&path, "url: https://cds.climate.copernicus.eu/api/v2\nkey:\n").expect("write");
        assert!(!cdsapirc_has_key(&path), "an empty key is not a credential");
        std::fs::write(&path, "url: https://cds.climate.copernicus.eu/api/v2\n").expect("write");
        assert!(!cdsapirc_has_key(&path), "a url line alone is not a credential");
        assert!(!cdsapirc_has_key(&dir.join("missing_cdsapirc")));
    }

    #[test]
    fn frozen_weather_round_trip_keeps_provenance() {
        let data = FrozenWeatherData {
            provenance: FrozenWeatherProvenance {
                source: "unit-test".into(),
                url: "https://example.invalid/data".into(),
                fetched_utc: "2026-12-11T00:00".into(),
                sha256: "0123456789abcdef0123456789abcdef".into(),
            },
            latitude: 51.5,
            longitude: -0.1,
            surface_temperature_k: 283.15,
            surface_pressure_pa: 101_325.0,
            reference_wind_10m_m_s: 4.5,
            wind_direction_10m_deg: 220.0,
            pressure_levels: vec![PressureLevelSample {
                pressure_hpa: 850.0,
                wind_speed_m_s: 9.0,
            }],
        };
        let dir = std::env::temp_dir().join("blackbird_weather_freeze_test");
        let path = freeze_weather_to_dir(&dir, &data).expect("freeze");
        assert!(path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("weather_0123456789ab")));
        let back = load_frozen_weather(&path).expect("load");
        assert_eq!(back.provenance.sha256, data.provenance.sha256);
        assert_eq!(back.provenance.fetched_utc, data.provenance.fetched_utc);
        assert!((back.surface_temperature_k - 283.15).abs() < 1e-12);
        assert_eq!(back.pressure_levels.len(), 1);
        assert!((back.pressure_levels[0].wind_speed_m_s - 9.0).abs() < 1e-12);
    }
}
