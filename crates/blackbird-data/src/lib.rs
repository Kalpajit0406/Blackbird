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
    /// A response body (live or recorded fixture) that does not parse or
    /// validate; `context` names the URL or fixture file it came from.
    #[error("{context}: {message}")]
    Parse { context: String, message: String },
    #[error("ERA5/CDS credentials missing: set CDSAPI_KEY or ~/.cdsapirc (never silently falls back)")]
    MissingCredentials,
    #[error("invalid coordinate or station code: {0}")]
    InvalidInput(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    /// A frozen weather file does not match the record hash it carries.
    ///
    /// The hash inside a frozen file was recorded provenance only: it names the
    /// source body the numbers were parsed from, and nothing re-derived it on
    /// load. A file edited on disk therefore still claimed the original source
    /// sample. `record_sha256` covers the record itself, and this is what a
    /// mismatch reports.
    #[error(
        "frozen weather {path} does not match its own record hash: recorded {recorded}, \
         recomputed {actual}. The file was edited after it was frozen, or it was copied \
         from another sample; re-freeze it from the source rather than using these numbers"
    )]
    HashMismatch {
        /// File that was read.
        path: String,
        /// Hash stored in the file.
        recorded: String,
        /// Hash recomputed from the values in the file.
        actual: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenWeatherProvenance {
    pub source: String,
    pub url: String,
    /// The source's own time stamp for the sample these numbers come from.
    ///
    /// This field was called `fetched_utc` and held exactly this value -- the
    /// hourly stamp of the Open-Meteo sample, or the METAR observation time -- so
    /// every frozen file claimed to record when it was fetched and recorded the
    /// weather's time instead. On the committed samples the two are days apart.
    /// `alias = "fetched_utc"` keeps those files readable, and they are read
    /// correctly now because the old value really was the sample time.
    #[serde(default, alias = "fetched_utc")]
    pub sample_utc: String,
    /// When this process froze the sample, from the system clock, `YYYY-MM-DDTHH:MM:SSZ`.
    ///
    /// Empty for files frozen before the field existed; a reader must treat empty
    /// as "not recorded", never as "now".
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub frozen_at_utc: String,
    pub sha256: String,
    /// SHA-256 over this record's own canonical JSON, with this field blanked.
    ///
    /// `sha256` above names the source body the numbers came from; it cannot
    /// detect a frozen file that was edited afterwards. This one can: it is
    /// recomputed on load and refused on a mismatch. Empty for files frozen
    /// before it existed, which is reported as unverified rather than as valid.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub record_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PressureLevelSample {
    pub pressure_hpa: f64,
    pub wind_speed_m_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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

fn check_lat_lon(lat: f64, lon: f64) -> Result<(), DataError> {
    if !lat.is_finite() || !lon.is_finite() || !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
        return Err(DataError::InvalidInput(format!("lat={lat}, lon={lon}")));
    }
    Ok(())
}

fn bad_field(url: &str, message: String) -> DataError {
    DataError::Parse { context: url.to_string(), message }
}

/// Validate a frozen record before it is written or trusted at solve time.
/// A typo'd or hand-edited file must be refused by field name, never read as
/// plausible weather (and a short `sha256` must not panic the freeze path,
/// which slices its first 12 chars for the file name).
pub fn validate_frozen_weather(data: &FrozenWeatherData) -> Result<(), DataError> {
    let bad = |field: &str, value: String, why: &str| {
        DataError::InvalidInput(format!("frozen weather field '{field}' = {value}: {why}"))
    };
    check_lat_lon(data.latitude, data.longitude)
        .map_err(|_| bad("latitude/longitude", format!("{},{}", data.latitude, data.longitude), "outside -90..=90 / -180..=180"))?;
    if !data.surface_temperature_k.is_finite() || !(150.0..=350.0).contains(&data.surface_temperature_k) {
        return Err(bad("surface_temperature_k", data.surface_temperature_k.to_string(), "outside the physical 150..=350 K band"));
    }
    if !data.surface_pressure_pa.is_finite() || !(1_000.0..=120_000.0).contains(&data.surface_pressure_pa) {
        return Err(bad("surface_pressure_pa", data.surface_pressure_pa.to_string(), "outside 1000..=120000 Pa"));
    }
    if !data.reference_wind_10m_m_s.is_finite() || data.reference_wind_10m_m_s < 0.0 {
        return Err(bad("reference_wind_10m_m_s", data.reference_wind_10m_m_s.to_string(), "wind speed cannot be negative"));
    }
    if !data.wind_direction_10m_deg.is_finite() || !(0.0..=360.0).contains(&data.wind_direction_10m_deg) {
        return Err(bad("wind_direction_10m_deg", data.wind_direction_10m_deg.to_string(), "outside 0..=360 degrees"));
    }
    for level in &data.pressure_levels {
        if !level.pressure_hpa.is_finite() || level.pressure_hpa <= 0.0 || level.pressure_hpa > 1_100.0 {
            return Err(bad("pressure_levels.pressure_hpa", level.pressure_hpa.to_string(), "outside 0..=1100 hPa"));
        }
        if !level.wind_speed_m_s.is_finite() || level.wind_speed_m_s < 0.0 {
            return Err(bad("pressure_levels.wind_speed_m_s", level.wind_speed_m_s.to_string(), "wind speed cannot be negative"));
        }
    }
    let sha = &data.provenance.sha256;
    if sha.len() != 64 || !sha.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(bad("provenance.sha256", sha.clone(), "must be 64 hex characters"));
    }
    if data.provenance.source.trim().is_empty() {
        return Err(bad("provenance.source", String::new(), "must name the source"));
    }
    if data.provenance.sample_utc.trim().is_empty() {
        return Err(bad("provenance.sample_utc", String::new(), "must carry the sample time stamp"));
    }
    Ok(())
}

/// Parse an Open-Meteo forecast response body into a frozen record. This is
/// the exact code path the live fetch uses; tests feed it a recorded/fixture
/// payload so no test touches the network. `url` is only provenance/error
/// context (a fixture path is passed there by the CLI's offline replay).
pub fn parse_open_meteo_response(
    body_str: &str,
    url: &str,
    lat: f64,
    lon: f64,
) -> Result<FrozenWeatherData, DataError> {
    check_lat_lon(lat, lon)?;
    let v: serde_json::Value = serde_json::from_str(body_str).map_err(|e| {
        bad_field(url, format!("malformed Open-Meteo JSON response: {e}"))
    })?;
    // The payload echoes the (grid-snapped) coordinates it answered for; a
    // payload for somewhere else must not freeze under the requested place.
    for (key, want) in [("latitude", lat), ("longitude", lon)] {
        if let Some(got) = v.get(key).and_then(|x| x.as_f64()) {
            if !got.is_finite() || (got - want).abs() > 2.0 {
                return Err(bad_field(url, format!(
                    "Open-Meteo response '{key}' is {got}, more than 2 degrees from the requested {want}; refusing to freeze another place's weather"
                )));
            }
        }
    }
    let hourly = v.get("hourly").ok_or_else(|| {
        bad_field(url, "missing 'hourly' object in Open-Meteo response".to_string())
    })?;
    let first_f64 = |key: &str| -> Option<f64> {
        hourly.get(key).and_then(|arr| arr.as_array())
            .and_then(|arr| arr.first()).and_then(|x| x.as_f64())
            .filter(|x| x.is_finite())
    };
    // Required fields: defaulting a missing temperature or pressure would
    // silently invent weather, so a gap is an error that names the field.
    let required_f64 = |key: &str| -> Result<f64, DataError> {
        first_f64(key).ok_or_else(|| bad_field(url, format!("Open-Meteo response has no usable '{key}' value")))
    };
    let sample_utc = hourly.get("time").and_then(|arr| arr.as_array())
        .and_then(|arr| arr.first()).and_then(|x| x.as_str())
        .filter(|t| !t.trim().is_empty())
        .ok_or_else(|| bad_field(url, "Open-Meteo response has no 'time' stamp, so the freeze has no provenance".to_string()))?
        .to_string();
    let temp_c = required_f64("temperature_2m")?;
    if !(-90.0..=60.0).contains(&temp_c) {
        return Err(bad_field(url, format!("Open-Meteo 'temperature_2m' is {temp_c} C, outside -90..=60")));
    }
    let press_hpa = required_f64("surface_pressure")?;
    if !(10.0..=1_100.0).contains(&press_hpa) {
        return Err(bad_field(url, format!("Open-Meteo 'surface_pressure' is {press_hpa} hPa, outside 10..=1100")));
    }
    // Open-Meteo reports wind in km/h.
    let wind_kmh = required_f64("wind_speed_10m")?;
    if wind_kmh < 0.0 {
        return Err(bad_field(url, format!("Open-Meteo 'wind_speed_10m' is {wind_kmh} km/h; wind speed cannot be negative")));
    }
    let wind_dir = required_f64("wind_direction_10m")?;
    if !(0.0..=360.0).contains(&wind_dir) {
        return Err(bad_field(url, format!("Open-Meteo 'wind_direction_10m' is {wind_dir}, outside 0..=360 degrees")));
    }
    // Pressure-level winds are optional (the API returns null for some
    // levels). An absent level is left out; it is never filled in from the
    // 10 m wind, which would fabricate an entire vertical profile. A present
    // but impossible value is refused by name, not dropped.
    let mut levels = Vec::new();
    for (pressure_hpa, key) in [(1000.0, "wind_speed_1000hPa"), (850.0, "wind_speed_850hPa"), (700.0, "wind_speed_700hPa"), (500.0, "wind_speed_500hPa")] {
        if let Some(v) = first_f64(key) {
            if v < 0.0 {
                return Err(bad_field(url, format!("Open-Meteo '{key}' is {v} km/h; wind speed cannot be negative")));
            }
            levels.push(PressureLevelSample { pressure_hpa, wind_speed_m_s: v / 3.6 });
        }
    }
    let data = FrozenWeatherData {
        provenance: FrozenWeatherProvenance {
            source: "open-meteo.com/v1/forecast".to_string(),
            url: url.to_string(),
            sample_utc,
            frozen_at_utc: utc_now_iso8601(),
            sha256: sha256_hex(body_str.as_bytes()),
            record_sha256: String::new(),
        },
        latitude: lat,
        longitude: lon,
        surface_temperature_k: temp_c + 273.15,
        surface_pressure_pa: press_hpa * 100.0,
        reference_wind_10m_m_s: wind_kmh / 3.6,
        wind_direction_10m_deg: wind_dir,
        pressure_levels: levels,
    };
    validate_frozen_weather(&data)?;
    Ok(data)
}

/// Imports real forecast/profile data from Open-Meteo (keyless, CC BY 4.0) and freezes it.
pub fn import_open_meteo(lat: f64, lon: f64) -> Result<FrozenWeatherData, DataError> {
    check_lat_lon(lat, lon)?;
    let url = format!(
        "https://api.open-meteo.com/v1/forecast?latitude={lat:.4}&longitude={lon:.4}\
         &hourly=temperature_2m,surface_pressure,wind_speed_10m,wind_direction_10m,\
         wind_speed_1000hPa,wind_speed_850hPa,wind_speed_700hPa,wind_speed_500hPa&forecast_days=1"
    );
    let mut resp = ureq::get(&url)
        .header("User-Agent", "blackbird-sim/0.1")
        .call()
        .map_err(|e| DataError::Http { url: url.clone(), message: e.to_string() })?;
    let body_str = resp.body_mut().read_to_string().map_err(|e| DataError::Http {
        url: url.clone(),
        message: e.to_string(),
    })?;
    parse_open_meteo_response(&body_str, &url, lat, lon)
}

/// Parse an aviationweather.gov METAR JSON body (the live fetch's exact code
/// path; tests feed a fixture, never the network).
pub fn parse_metar_response(body_str: &str, url: &str, code: &str) -> Result<FrozenWeatherData, DataError> {
    let arr: Vec<serde_json::Value> = serde_json::from_str(body_str).map_err(|e| {
        bad_field(url, format!("malformed METAR JSON response for {code}: {e}"))
    })?;
    let obj = arr.first().ok_or_else(|| bad_field(url, format!("no METAR returned for {code}")))?;
    let required = |key: &str| -> Result<f64, DataError> {
        obj.get(key).and_then(|v| v.as_f64()).filter(|x| x.is_finite())
            .ok_or_else(|| bad_field(url, format!("METAR for {code} has no numeric '{key}'")))
    };
    let temp_c = required("temp")?;
    if !(-90.0..=60.0).contains(&temp_c) {
        return Err(bad_field(url, format!("METAR for {code} 'temp' is {temp_c} C, outside -90..=60")));
    }
    let qnh_hpa = required("altim")?;
    if !(10.0..=1_100.0).contains(&qnh_hpa) {
        return Err(bad_field(url, format!("METAR for {code} 'altim' is {qnh_hpa} hPa, outside 10..=1100")));
    }
    // METAR wind speed is in knots.
    let wspd_kt = required("wspd")?;
    if wspd_kt < 0.0 {
        return Err(bad_field(url, format!("METAR for {code} 'wspd' is {wspd_kt} kt; wind speed cannot be negative")));
    }
    let wdir = required("wdir")?;
    if !(0.0..=360.0).contains(&wdir) {
        return Err(bad_field(url, format!("METAR for {code} 'wdir' is {wdir}, outside 0..=360 degrees")));
    }
    // Station coordinates are required: a 0/0 default would place the weather
    // in the Gulf of Guinea and look like real data.
    let lat = required("lat")?;
    let lon = required("lon")?;
    check_lat_lon(lat, lon).map_err(|_| bad_field(url, format!("METAR for {code} station coordinates lat={lat}, lon={lon} are out of range")))?;
    // `reportTime` is when the station made the observation. An absent one is
    // recorded as `unknown` with the field documented as free text, and the freeze
    // time is written separately so provenance still says when we fetched.
    let sample_utc = obj.get("reportTime").and_then(|v| v.as_str())
        .filter(|t| !t.trim().is_empty()).unwrap_or("unknown").to_string();
    let data = FrozenWeatherData {
        provenance: FrozenWeatherProvenance {
            source: "aviationweather.gov/api/data/metar".to_string(),
            url: url.to_string(),
            sample_utc,
            frozen_at_utc: utc_now_iso8601(),
            sha256: sha256_hex(body_str.as_bytes()),
            // Filled by `freeze_weather_to_dir`: the record hash covers the
            // frozen file, and this route has not built one yet.
            record_sha256: String::new(),
        },
        latitude: lat,
        longitude: lon,
        surface_temperature_k: temp_c + 273.15,
        surface_pressure_pa: qnh_hpa * 100.0,
        reference_wind_10m_m_s: wspd_kt * 0.514444,
        wind_direction_10m_deg: wdir,
        pressure_levels: Vec::new(),
    };
    validate_frozen_weather(&data)?;
    Ok(data)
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
        .map_err(|e| DataError::Http { url: url.clone(), message: e.to_string() })?;
    let body_str = resp.body_mut().read_to_string().map_err(|e| DataError::Http {
        url: url.clone(),
        message: e.to_string(),
    })?;
    parse_metar_response(&body_str, &url, &code)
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

/// Current UTC time as `YYYY-MM-DDTHH:MM:SSZ`.
///
/// Implemented here rather than by adding a date library: it is the days-to-civil
/// algorithm from Howard Hinnant's `chrono`-compatible date paper, applied to the
/// Unix epoch seconds. A clock before the epoch yields an empty string, which the
/// provenance field documents as "not recorded".
pub fn utc_now_iso8601() -> String {
    let secs = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_secs() as i64,
        Err(_) => return String::new(),
    };
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // days -> civil date (Hinnant): shift the epoch to 0000-03-01.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3_600,
        (rem % 3_600) / 60,
        rem % 60
    )
}

/// The record hash of a frozen weather file: SHA-256 over its canonical JSON
/// with `provenance.record_sha256` blanked.
///
/// Blanking the field is what makes the hash checkable: the value it would
/// otherwise contain is the hash of the value, which has no fixed point.
pub fn weather_record_sha256(data: &FrozenWeatherData) -> Result<String, DataError> {
    let mut copy = data.clone();
    copy.provenance.record_sha256 = String::new();
    Ok(sha256_hex(
        serde_json::to_string(&copy)?.as_bytes(),
    ))
}

/// Freezes imported weather data to `<dir>/weather_<hash12>.json` and returns the path.
///
/// The written file carries `provenance.record_sha256`, so a later load can tell
/// whether the numbers are still the ones this process froze.
pub fn freeze_weather_to_dir(dir: &Path, data: &FrozenWeatherData) -> Result<PathBuf, DataError> {
    validate_frozen_weather(data)?;
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("weather_{}.json", &data.provenance.sha256[..12]));
    let mut record = data.clone();
    record.provenance.record_sha256 = weather_record_sha256(data)?;
    std::fs::write(&path, serde_json::to_string_pretty(&record)?)?;
    Ok(path)
}

/// Whether a loaded record carries a hash that covers its own values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordIntegrity {
    /// The file carried a record hash and it matched the values read back.
    Verified,
    /// The file predates the record hash, so its values are unverified.
    Unrecorded,
}

/// Reloads a frozen file **without** checking its record hash.
///
/// Only for readers that deliberately want the numbers of an old file; every
/// solve should go through [`load_frozen_weather`].
pub fn load_frozen_weather_unchecked(path: &Path) -> Result<FrozenWeatherData, DataError> {
    let raw = std::fs::read_to_string(path)?;
    serde_json::from_str(&raw).map_err(|e| {
        DataError::InvalidInput(format!("frozen weather {}: {e}", path.display()))
    })
}

/// Reads a previously frozen weather JSON file at solve time; never hits the network.
///
/// A file whose `provenance.record_sha256` does not match its own values is
/// refused by name. A file frozen before the field existed is returned with
/// [`RecordIntegrity::Unrecorded`] so the caller can say the numbers are
/// unverified instead of implying they were checked.
pub fn load_frozen_weather(
    path: &Path,
) -> Result<(FrozenWeatherData, RecordIntegrity), DataError> {
    let data = load_frozen_weather_unchecked(path)?;
    validate_frozen_weather(&data).map_err(|e| {
        DataError::InvalidInput(format!("frozen weather {}: {e}", path.display()))
    })?;
    if data.provenance.record_sha256.is_empty() {
        return Ok((data, RecordIntegrity::Unrecorded));
    }
    let actual = weather_record_sha256(&data)?;
    if !actual.eq_ignore_ascii_case(&data.provenance.record_sha256) {
        return Err(DataError::HashMismatch {
            path: path.display().to_string(),
            recorded: data.provenance.record_sha256.clone(),
            actual,
        });
    }
    Ok((data, RecordIntegrity::Verified))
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
                sample_utc: "2026-12-11T00:00".into(),
                frozen_at_utc: "2026-12-11T03:04:05Z".into(),
                sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
                record_sha256: String::new(),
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
        let (back, integrity) = load_frozen_weather(&path).expect("load");
        assert_eq!(integrity, RecordIntegrity::Verified);
        assert_eq!(back.provenance.sha256, data.provenance.sha256);
        assert_eq!(back.provenance.sample_utc, data.provenance.sample_utc);
        assert_eq!(back.provenance.frozen_at_utc, data.provenance.frozen_at_utc);
        assert!((back.surface_temperature_k - 283.15).abs() < 1e-12);
        assert_eq!(back.pressure_levels.len(), 1);
        assert!((back.pressure_levels[0].wind_speed_m_s - 9.0).abs() < 1e-12);
    }

    /// Rewrites the committed frozen samples with their record hash.
    ///
    /// `#[ignore]`d because it touches the repository's data files: it is a
    /// maintenance step, not a gate. It changes no number - the freeze path
    /// serializes the record it parsed - and it is what puts a checkable hash on
    /// the two committed samples.
    #[test]
    #[ignore = "rewrites data/weather_*.json; run by hand after a format change"]
    fn refresh_committed_weather_hashes() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("data");
        let mut rewritten = 0usize;
        for entry in std::fs::read_dir(&dir).expect("data dir").flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let data = load_frozen_weather_unchecked(&path).expect("committed sample parses");
            let written = freeze_weather_to_dir(&dir, &data).expect("refreeze");
            let (back, integrity) = load_frozen_weather(&written).expect("verify");
            assert_eq!(integrity, RecordIntegrity::Verified);
            assert_eq!(back.provenance.sample_utc, data.provenance.sample_utc);
            rewritten += 1;
        }
        assert!(rewritten >= 1, "no committed weather samples were found");
        println!("rewrote {rewritten} frozen weather sample(s) with their record hash");
    }

    /// A frozen file is checked against the hash it carries, not just read.
    ///
    /// The hash inside a frozen file named the *source body* the numbers were
    /// parsed from; nothing re-derived it on load, so a file edited afterwards
    /// still claimed the original sample and a solve happily used the edited
    /// numbers. `record_sha256` covers the record, and a mismatch is refused by
    /// name with both hashes.
    #[test]
    fn an_edited_frozen_file_is_refused_by_its_record_hash() {
        let data = FrozenWeatherData {
            provenance: FrozenWeatherProvenance {
                source: "unit-test".into(),
                url: "https://example.invalid/data".into(),
                sample_utc: "2026-12-11T00:00".into(),
                frozen_at_utc: "2026-12-11T03:04:05Z".into(),
                sha256: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".into(),
                record_sha256: String::new(),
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
        let dir = std::env::temp_dir().join("blackbird_weather_tamper_test");
        let path = freeze_weather_to_dir(&dir, &data).expect("freeze");
        let (clean, integrity) = load_frozen_weather(&path).expect("clean load");
        assert_eq!(integrity, RecordIntegrity::Verified);
        assert_eq!(clean.provenance.sample_utc, data.provenance.sample_utc);

        // Edit one number in the file, exactly as a hand edit would.
        let text = std::fs::read_to_string(&path).expect("read");
        let edited = text.replace("283.15", "313.15");
        assert_ne!(edited, text, "the fixture must contain the value to edit");
        std::fs::write(&path, &edited).expect("write");

        match load_frozen_weather(&path) {
            Err(DataError::HashMismatch {
                path: named,
                recorded,
                actual,
            }) => {
                assert!(named.ends_with("weather_fedcba987654.json") || named.contains("weather_"));
                assert_ne!(recorded, actual);
            }
            other => panic!("an edited file must be refused, got {other:?}"),
        }

        // The unchecked reader still returns the numbers, which is what makes
        // this a check rather than an inability to read the file at all.
        let raw = load_frozen_weather_unchecked(&path).expect("unchecked load");
        assert!((raw.surface_temperature_k - 313.15).abs() < 1e-12);
    }

    /// A file frozen before the record hash existed is reported as unverified,
    /// never as verified.
    #[test]
    fn a_file_without_a_record_hash_is_reported_unverified() {
        let dir = std::env::temp_dir().join("blackbird_weather_nohash_test");
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("weather_old.json");
        std::fs::write(
            &path,
            r#"{"provenance":{"source":"s","url":"u","sample_utc":"2026-12-09T00:00",
"sha256":"45c47514a8a23a5157259aa6b19991776b32e4556f9730e6371ed11e32e6b494"},
"latitude":22.5,"longitude":88.3,"surface_temperature_k":291.55,
"surface_pressure_pa":101320.0,"reference_wind_10m_m_s":0.61,
"wind_direction_10m_deg":256.0,"pressure_levels":[]}"#,
        )
        .expect("write");
        let (data, integrity) = load_frozen_weather(&path).expect("old file loads");
        assert_eq!(integrity, RecordIntegrity::Unrecorded);
        assert_eq!(data.provenance.sample_utc, "2026-12-09T00:00");
    }

    /// A file frozen before the rename still reads, and its `fetched_utc` is
    /// understood as the sample time it always was.
    #[test]
    fn an_old_fetched_utc_reads_back_as_the_sample_time() {
        let raw = r#"{
            "provenance": {
                "source": "open-meteo.com/v1/forecast",
                "url": "https://api.open-meteo.com/v1/forecast?latitude=22.5",
                "fetched_utc": "2026-12-09T00:00",
                "sha256": "45c47514a8a23a5157259aa6b19991776b32e4556f9730e6371ed11e32e6b494"
            },
            "latitude": 22.5,
            "longitude": 88.3,
            "surface_temperature_k": 291.55,
            "surface_pressure_pa": 101320.0,
            "reference_wind_10m_m_s": 0.61,
            "wind_direction_10m_deg": 256.0,
            "pressure_levels": []
        }"#;
        let back: FrozenWeatherData = serde_json::from_str(raw).expect("old file parses");
        assert_eq!(back.provenance.sample_utc, "2026-12-09T00:00");
        // An old file has no fetch time, and that is reported as absent rather than
        // being invented from the sample time.
        assert!(back.provenance.frozen_at_utc.is_empty());
    }


    const OPEN_METEO_FIXTURE: &str = r#"{
        "latitude": 22.5625, "longitude": 88.375,
        "hourly": {
            "time": ["2026-12-13T00:00", "2026-12-13T01:00"],
            "temperature_2m": [18.5, 18.1],
            "surface_pressure": [1013.2, 1013.0],
            "wind_speed_10m": [36.0, 30.0],
            "wind_direction_10m": [270.0, 260.0],
            "wind_speed_1000hPa": [18.0, 17.0],
            "wind_speed_850hPa": [72.0, 70.0],
            "wind_speed_700hPa": [null, 90.0],
            "wind_speed_500hPa": [108.0, 100.0]
        }
    }"#;

    /// Fixture payload through the live fetch's parser: unit conversions are
    /// the API's (C->K, hPa->Pa, km/h->m/s), a null level is omitted (never
    /// filled from the 10 m wind), provenance hashes the exact body.
    #[test]
    fn open_meteo_fixture_parses_with_unit_conversions() {
        let wx = parse_open_meteo_response(OPEN_METEO_FIXTURE, "fixture://open_meteo.json", 22.57, 88.36)
            .expect("fixture parses");
        assert!((wx.surface_temperature_k - 291.65).abs() < 1e-9);
        assert!((wx.surface_pressure_pa - 101_320.0).abs() < 1e-6);
        assert!((wx.reference_wind_10m_m_s - 10.0).abs() < 1e-9, "36 km/h = 10 m/s");
        assert_eq!(wx.wind_direction_10m_deg, 270.0);
        assert_eq!(wx.provenance.sample_utc, "2026-12-13T00:00");
        assert_eq!(wx.provenance.sha256, sha256_hex(OPEN_METEO_FIXTURE.as_bytes()));
        let levels: Vec<f64> = wx.pressure_levels.iter().map(|l| l.pressure_hpa).collect();
        assert_eq!(levels, vec![1000.0, 850.0, 500.0], "null 700 hPa level omitted");
        assert!((wx.pressure_levels[1].wind_speed_m_s - 20.0).abs() < 1e-9);
    }

    /// Every malformed fixture is refused naming the field, offline.
    #[test]
    fn malformed_open_meteo_fixtures_are_refused_by_field_name() {
        let cases: Vec<(String, &str)> = vec![
            ("not json".into(), "malformed"),
            (r#"{"latitude":22.5,"longitude":88.3}"#.into(), "hourly"),
            (OPEN_METEO_FIXTURE.replace("[18.5, 18.1]", "[null, 18.1]"), "temperature_2m"),
            (OPEN_METEO_FIXTURE.replace("1013.2", "0.0"), "surface_pressure"),
            (OPEN_METEO_FIXTURE.replace("[36.0, 30.0]", "[-36.0, 30.0]"), "wind_speed_10m"),
            (OPEN_METEO_FIXTURE.replace("270.0", "361.0"), "wind_direction_10m"),
            (OPEN_METEO_FIXTURE.replace("[72.0, 70.0]", "[-72.0, 70.0]"), "wind_speed_850hPa"),
            (OPEN_METEO_FIXTURE.replace(r#"["2026-12-13T00:00", "2026-12-13T01:00"]"#, "[]"), "time"),
            (OPEN_METEO_FIXTURE.replace("22.5625", "51.5"), "latitude"),
        ];
        for (body, needle) in cases {
            let err = parse_open_meteo_response(&body, "fixture://bad.json", 22.57, 88.36)
                .unwrap_err().to_string();
            assert!(err.contains(needle), "error should name {needle}: {err}");
            assert!(err.contains("fixture://bad.json"), "error names its source: {err}");
        }
        // Out-of-range coordinates refuse before any parsing.
        assert!(parse_open_meteo_response(OPEN_METEO_FIXTURE, "fixture://x", 91.0, 0.0).is_err());
        assert!(parse_open_meteo_response(OPEN_METEO_FIXTURE, "fixture://x", 0.0, -181.0).is_err());
    }

    #[test]
    fn metar_fixture_parses_and_malformed_is_refused_by_name() {
        let body = r#"[{"icaoId":"VECC","temp":20.0,"altim":1013.0,"wspd":10.0,"wdir":90.0,
                        "lat":22.65,"lon":88.45,"reportTime":"2026-12-13T00:00:00Z"}]"#;
        let wx = parse_metar_response(body, "fixture://metar.json", "VECC").expect("metar parses");
        assert!((wx.surface_temperature_k - 293.15).abs() < 1e-9);
        assert!((wx.reference_wind_10m_m_s - 5.14444).abs() < 1e-9, "10 kt in m/s");
        assert_eq!(wx.provenance.sample_utc, "2026-12-13T00:00:00Z");
        for (bad, needle) in [
            ("[]", "no METAR"),
            (r#"[{"temp":20.0}]"#, "altim"),
            (r#"[{"temp":20.0,"altim":1013.0,"wspd":-1.0,"wdir":90.0,"lat":22.0,"lon":88.0}]"#, "wspd"),
            (r#"[{"temp":20.0,"altim":1013.0,"wspd":1.0,"wdir":400.0,"lat":22.0,"lon":88.0}]"#, "wdir"),
            (r#"[{"temp":20.0,"altim":1013.0,"wspd":1.0,"wdir":90.0,"lat":122.0,"lon":88.0}]"#, "lat=122"),
        ] {
            let err = parse_metar_response(bad, "fixture://metar.json", "VECC").unwrap_err().to_string();
            assert!(err.contains(needle), "error should name {needle}: {err}");
        }
    }

    /// A typo'd frozen field is refused (not dropped), an impossible frozen
    /// value names its file and field, and a short sha refuses instead of
    /// panicking the freeze file-name slice.
    #[test]
    fn frozen_weather_typo_and_impossible_values_are_refused() {
        let dir = std::env::temp_dir().join("blackbird_weather_typo_test");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let good = parse_open_meteo_response(OPEN_METEO_FIXTURE, "fixture://x", 22.57, 88.36).unwrap();
        let mut value = serde_json::to_value(&good).unwrap();
        value["surface_temperatur_k"] = serde_json::json!(291.65);
        let typo = dir.join("typo.json");
        std::fs::write(&typo, value.to_string()).unwrap();
        let err = load_frozen_weather(&typo).unwrap_err().to_string();
        assert!(err.contains("surface_temperatur_k"), "{err}");
        assert!(err.contains("typo.json"), "{err}");

        let mut bad = good.clone();
        bad.reference_wind_10m_m_s = -3.0;
        let path = dir.join("bad_wind.json");
        std::fs::write(&path, serde_json::to_string(&bad).unwrap()).unwrap();
        let err = load_frozen_weather(&path).unwrap_err().to_string();
        assert!(err.contains("reference_wind_10m_m_s") && err.contains("bad_wind.json"), "{err}");

        let mut short = good;
        short.provenance.sha256 = "abc".into();
        let err = freeze_weather_to_dir(&dir, &short).unwrap_err().to_string();
        assert!(err.contains("sha256"), "{err}");
    }

    /// The clock stamp is a real UTC date in the 20th/21st century, not a template.
    #[test]
    fn the_freeze_stamp_is_a_plausible_iso8601_utc_date() {
        let s = utc_now_iso8601();
        assert_eq!(s.len(), 20, "{s}");
        assert!(s.ends_with('Z'), "{s}");
        assert_eq!(&s[4..5], "-");
        assert_eq!(&s[10..11], "T");
        let year: i32 = s[..4].parse().expect("year");
        assert!((2020..2100).contains(&year), "{s}");
        let month: u32 = s[5..7].parse().expect("month");
        assert!((1..=12).contains(&month), "{s}");
        let day: u32 = s[8..10].parse().expect("day");
        assert!((1..=31).contains(&day), "{s}");
        let hour: u32 = s[11..13].parse().expect("hour");
        assert!(hour < 24, "{s}");
    }
}
