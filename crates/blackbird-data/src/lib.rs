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
    let sample_utc = hourly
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
            sample_utc,
            frozen_at_utc: utc_now_iso8601(),
            sha256: sha256_hex(body_str.as_bytes()),
            // Filled by `freeze_weather_to_dir`: the record hash covers the
            // frozen file, and this route has not built one yet.
            record_sha256: String::new(),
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
    // `reportTime` is when the station made the observation. An absent one is
    // recorded as `unknown` with the field documented as free text, and the freeze
    // time is written separately so provenance still says when we fetched.
    let sample_utc = obj
        .get("reportTime")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    Ok(FrozenWeatherData {
        provenance: FrozenWeatherProvenance {
            source: "aviationweather.gov/api/data/metar".to_string(),
            url,
            sample_utc,
            frozen_at_utc: utc_now_iso8601(),
            sha256: sha256_hex(body_str.as_bytes()),
            // Filled by `freeze_weather_to_dir`: the record hash covers the
            // frozen file, and this route has not built one yet.
            record_sha256: String::new(),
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
    Ok(serde_json::from_str(&raw)?)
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
                sha256: "0123456789abcdef0123456789abcdef".into(),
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
                sha256: "fedcba9876543210fedcba9876543210".into(),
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
