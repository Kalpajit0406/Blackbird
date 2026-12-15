//! Public-API depth tests for `blackbird-data`.
//!
//! No test here touches the network: live fetch entry points are called only
//! with inputs that are refused before any request, and parsers are fed
//! recorded fixtures. The suite pins unit conversions, provenance hashing,
//! freeze/load integrity (verified / unrecorded / tampered), every named
//! validation refusal, and the ERA5 credential rule.

use std::path::PathBuf;

use blackbird_data::{
    DataError, FrozenWeatherData, FrozenWeatherProvenance, PressureLevelSample, RecordIntegrity,
    check_era5_credentials, freeze_weather_to_dir, import_metar, import_open_meteo,
    load_frozen_weather, load_frozen_weather_unchecked, parse_metar_response,
    parse_open_meteo_response, utc_now_iso8601, validate_frozen_weather,
    weather_record_sha256,
};

const OPEN_METEO: &str = r#"{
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

const METAR: &str = r#"[{"icaoId":"VECC","temp":20.0,"altim":1013.0,"wspd":10.0,"wdir":90.0,
    "lat":22.65,"lon":88.45,"reportTime":"2026-12-13T00:00:00Z"}]"#;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("blackbird_data_suite_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn sample() -> FrozenWeatherData {
    parse_metar_response(METAR, "fixture://metar.json", "VECC").expect("METAR fixture parses")
}

#[test]
fn parsers_convert_units_hash_the_source_and_refuse_malformed_payloads() {
    let wx = parse_open_meteo_response(OPEN_METEO, "fixture://om.json", 22.57, 88.36)
        .expect("Open-Meteo fixture parses");
    assert!((wx.surface_temperature_k - (18.5 + 273.15)).abs() < 1e-12);
    assert!((wx.surface_pressure_pa - 101_320.0).abs() < 1e-9);
    assert!((wx.reference_wind_10m_m_s - 10.0).abs() < 1e-12, "36 km/h");
    assert_eq!(wx.wind_direction_10m_deg, 270.0);
    assert_eq!(wx.provenance.source, "open-meteo.com/v1/forecast");
    assert_eq!(wx.provenance.url, "fixture://om.json");
    assert_eq!(wx.provenance.sample_utc, "2026-12-13T00:00");
    assert!(!wx.provenance.frozen_at_utc.is_empty());
    // Null 700 hPa level is omitted, never interpolated; other levels convert.
    assert_eq!(
        wx.pressure_levels.iter().map(|l| l.pressure_hpa).collect::<Vec<_>>(),
        vec![1000.0, 850.0, 500.0]
    );
    assert!((wx.pressure_levels[1].wind_speed_m_s - 20.0).abs() < 1e-12);
    assert_eq!(wx.provenance.sha256.len(), 64);
    assert!(wx.provenance.sha256.chars().all(|c| c.is_ascii_hexdigit()));
    // The source hash changes when the source body changes.
    let other = OPEN_METEO.replace("18.5", "18.6");
    let wx2 = parse_open_meteo_response(&other, "fixture://om2.json", 22.57, 88.36).unwrap();
    assert_ne!(wx.provenance.sha256, wx2.provenance.sha256);

    // A grid-snapped coordinate within 2 degrees is accepted; beyond is refused
    // as another place's weather.
    assert!(parse_open_meteo_response(OPEN_METEO, "fixture://om.json", 22.57, 88.36).is_ok());
    let far = parse_open_meteo_response(OPEN_METEO, "fixture://om.json", 25.0, 88.36)
        .unwrap_err()
        .to_string();
    assert!(far.contains("latitude") && far.contains("another place"), "{far}");

    // Malformed Open-Meteo payloads name the offending field and the source.
    for (body, needle) in [
        ("{not json".to_string(), "malformed"),
        (OPEN_METEO.replace("\"temperature_2m\": [18.5, 18.1]", "\"temperature_2m\": []"), "temperature_2m"),
        (OPEN_METEO.replace("\"temperature_2m\": [18.5, 18.1]", "\"temperature_2m\": [\"hot\", 18.1]"), "temperature_2m"),
        (OPEN_METEO.replace("1013.2", "5.0"), "surface_pressure"),
        (OPEN_METEO.replace("[36.0, 30.0]", "[null, 30.0]"), "wind_speed_10m"),
        (OPEN_METEO.replace("270.0", "-0.1"), "wind_direction_10m"),
        (OPEN_METEO.replace("[108.0, 100.0]", "[-108.0, 100.0]"), "wind_speed_500hPa"),
        (OPEN_METEO.replace("\"time\": [\"2026-12-13T00:00\", \"2026-12-13T01:00\"],", "\"time\": [],"), "time"),
        (OPEN_METEO.replace("18.5", "null"), "temperature_2m"),
    ] {
        let err = parse_open_meteo_response(&body, "fixture://bad.json", 22.57, 88.36)
            .expect_err("malformed payload must be refused")
            .to_string();
        assert!(err.contains(needle), "error should name {needle}: {err}");
        assert!(err.contains("fixture://bad.json"), "error should name its source: {err}");
    }

    // METAR: units (C -> K, hPa -> Pa, kt -> m/s) and provenance.
    let metar = sample();
    assert!((metar.surface_temperature_k - 293.15).abs() < 1e-12);
    assert!((metar.surface_pressure_pa - 101_300.0).abs() < 1e-9);
    assert!((metar.reference_wind_10m_m_s - 5.14444).abs() < 1e-9);
    assert_eq!(metar.wind_direction_10m_deg, 90.0);
    assert!(metar.pressure_levels.is_empty());
    assert_eq!(metar.provenance.sample_utc, "2026-12-13T00:00:00Z");
    assert_eq!(metar.provenance.sha256.len(), 64);

    // An absent reportTime is recorded as "unknown", never as "now".
    let no_time = r#"[{"temp":20.0,"altim":1013.0,"wspd":1.0,"wdir":90.0,"lat":22.0,"lon":88.0}]"#;
    let no_time = parse_metar_response(no_time, "fixture://m.json", "VECC").unwrap();
    assert_eq!(no_time.provenance.sample_utc, "unknown");

    for (bad, needle) in [
        ("{not json", "malformed METAR JSON"),
        ("[]", "no METAR"),
        (r#"[{"altim":1013.0,"wspd":1.0,"wdir":90.0,"lat":22.0,"lon":88.0}]"#, "temp"),
        (r#"[{"temp":90.0,"altim":1013.0,"wspd":1.0,"wdir":90.0,"lat":22.0,"lon":88.0}]"#, "temp"),
        (r#"[{"temp":20.0,"altim":5.0,"wspd":1.0,"wdir":90.0,"lat":22.0,"lon":88.0}]"#, "altim"),
        (r#"[{"temp":20.0,"altim":1013.0,"wspd":-0.5,"wdir":90.0,"lat":22.0,"lon":88.0}]"#, "wspd"),
        (r#"[{"temp":20.0,"altim":1013.0,"wspd":1.0,"wdir":361.0,"lat":22.0,"lon":88.0}]"#, "wdir"),
        (r#"[{"temp":20.0,"altim":1013.0,"wspd":1.0,"wdir":90.0,"lon":88.0}]"#, "lat"),
        (r#"[{"temp":20.0,"altim":1013.0,"wspd":1.0,"wdir":90.0,"lat":22.0,"lon":-181.0}]"#, "lon"),
    ] {
        let err = parse_metar_response(bad, "fixture://m.json", "VECC")
            .expect_err("malformed METAR must be refused")
            .to_string();
        assert!(err.contains(needle), "error should name {needle}: {err}");
    }
}

#[test]
fn freeze_and_load_round_trip_preserves_values_and_detects_tampering() {
    let dir = temp_dir("roundtrip");
    let data = sample();

    // Freeze writes `weather_<source-sha12>.json` and the re-freeze lands on
    // the same path with identical values.
    let path = freeze_weather_to_dir(&dir, &data).expect("freeze");
    assert_eq!(
        path.file_name().and_then(|n| n.to_str()),
        Some(format!("weather_{}.json", &data.provenance.sha256[..12]).as_str())
    );
    assert!(path.is_file());
    let path2 = freeze_weather_to_dir(&dir, &data).expect("re-freeze");
    assert_eq!(path, path2);
    let (loaded, integrity) = load_frozen_weather(&path).expect("clean load");
    assert_eq!(integrity, RecordIntegrity::Verified);
    assert_eq!(loaded.provenance.sha256, data.provenance.sha256);
    assert_eq!(loaded.provenance.url, data.provenance.url);
    assert_eq!(loaded.provenance.sample_utc, data.provenance.sample_utc);
    assert_eq!(loaded.provenance.frozen_at_utc, data.provenance.frozen_at_utc);
    assert_eq!(loaded.latitude, data.latitude);
    assert_eq!(loaded.longitude, data.longitude);
    assert_eq!(loaded.surface_temperature_k.to_bits(), data.surface_temperature_k.to_bits());
    assert_eq!(loaded.surface_pressure_pa.to_bits(), data.surface_pressure_pa.to_bits());
    assert_eq!(loaded.reference_wind_10m_m_s.to_bits(), data.reference_wind_10m_m_s.to_bits());
    assert_eq!(loaded.wind_direction_10m_deg.to_bits(), data.wind_direction_10m_deg.to_bits());
    assert_eq!(loaded.pressure_levels.len(), data.pressure_levels.len());

    // The record hash is the hash with its own field blanked, and an uppercase
    // copy of the same hex is still the same hash.
    let computed = weather_record_sha256(&loaded).unwrap();
    assert_eq!(computed, loaded.provenance.record_sha256);
    let mut upper = loaded.clone();
    upper.provenance.record_sha256 = computed.to_ascii_uppercase();
    let upper_path = dir.join("uppercase_hash.json");
    std::fs::write(&upper_path, serde_json::to_string_pretty(&upper).unwrap()).unwrap();
    let (_, integrity) = load_frozen_weather(&upper_path).expect("uppercase hash verifies");
    assert_eq!(integrity, RecordIntegrity::Verified);

    // A hand-edited number is refused naming both hashes and the file, while
    // the unchecked reader still sees what is on disk.
    let text = std::fs::read_to_string(&path).unwrap();
    let edited = text.replace("293.15", "313.15");
    assert_ne!(edited, text);
    std::fs::write(&path, &edited).unwrap();
    match load_frozen_weather(&path) {
        Err(DataError::HashMismatch { path: named, recorded, actual }) => {
            assert!(named.ends_with(&format!("weather_{}.json", &data.provenance.sha256[..12])));
            assert_ne!(recorded, actual);
            assert_eq!(recorded, loaded.provenance.record_sha256);
        }
        other => panic!("an edited file must be refused, got {other:?}"),
    }
    let raw = load_frozen_weather_unchecked(&path).expect("unchecked reader sees the edit");
    assert!((raw.surface_temperature_k - 313.15).abs() < 1e-12);

    // A file frozen before record hashes existed loads as Unrecorded, not as
    // verified.
    let mut old = loaded.clone();
    old.provenance.record_sha256 = String::new();
    let old_path = dir.join("old_record.json");
    std::fs::write(&old_path, serde_json::to_string_pretty(&old).unwrap()).unwrap();
    let (back, integrity) = load_frozen_weather(&old_path).expect("hashless file loads");
    assert_eq!(integrity, RecordIntegrity::Unrecorded);
    assert_eq!(back.surface_temperature_k, loaded.surface_temperature_k);

    // Freezing invalid data refuses by field and writes nothing.
    let mut bad = data.clone();
    bad.reference_wind_10m_m_s = -1.0;
    let bad_dir = dir.join("bad");
    let err = freeze_weather_to_dir(&bad_dir, &bad).unwrap_err().to_string();
    assert!(err.contains("reference_wind_10m_m_s"), "{err}");
    assert!(!bad_dir.exists() || std::fs::read_dir(&bad_dir).unwrap().next().is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn frozen_validation_and_live_fetch_entry_points_refuse_bad_inputs_before_io() {
    let good = sample();
    let assert_bad = |mutate: &dyn Fn(&mut FrozenWeatherData), needle: &str| {
        let mut data = good.clone();
        mutate(&mut data);
        let err = validate_frozen_weather(&data)
            .expect_err(&format!("mutation for '{needle}' must be refused"))
            .to_string();
        assert!(err.contains(needle), "error should name {needle}: {err}");
    };
    assert_bad(&|d| d.latitude = 91.0, "latitude/longitude");
    assert_bad(&|d| d.longitude = -181.0, "latitude/longitude");
    assert_bad(&|d| d.surface_temperature_k = f64::NAN, "surface_temperature_k");
    assert_bad(&|d| d.surface_temperature_k = 149.0, "surface_temperature_k");
    assert_bad(&|d| d.surface_temperature_k = 351.0, "surface_temperature_k");
    assert_bad(&|d| d.surface_pressure_pa = 999.0, "surface_pressure_pa");
    assert_bad(&|d| d.surface_pressure_pa = 120_001.0, "surface_pressure_pa");
    assert_bad(&|d| d.surface_pressure_pa = f64::INFINITY, "surface_pressure_pa");
    assert_bad(&|d| d.reference_wind_10m_m_s = -0.1, "reference_wind_10m_m_s");
    assert_bad(&|d| d.reference_wind_10m_m_s = f64::NAN, "reference_wind_10m_m_s");
    assert_bad(&|d| d.wind_direction_10m_deg = 360.1, "wind_direction_10m_deg");
    assert_bad(&|d| d.wind_direction_10m_deg = -0.1, "wind_direction_10m_deg");
    assert_bad(
        &|d| d.pressure_levels = vec![PressureLevelSample { pressure_hpa: 0.0, wind_speed_m_s: 1.0 }],
        "pressure_hpa",
    );
    assert_bad(
        &|d| d.pressure_levels = vec![PressureLevelSample { pressure_hpa: 1101.0, wind_speed_m_s: 1.0 }],
        "pressure_hpa",
    );
    assert_bad(
        &|d| d.pressure_levels = vec![PressureLevelSample { pressure_hpa: 850.0, wind_speed_m_s: -1.0 }],
        "pressure_levels.wind_speed_m_s",
    );
    assert_bad(
        &|d| d.provenance.sha256 = "abc".into(),
        "provenance.sha256",
    );
    assert_bad(
        &|d| d.provenance.sha256 = "z".repeat(64),
        "provenance.sha256",
    );
    assert_bad(&|d| d.provenance.source = "   ".into(), "provenance.source");
    assert_bad(&|d| d.provenance.sample_utc = String::new(), "provenance.sample_utc");

    // Live-fetch entry points validate their arguments before any request:
    // these calls run offline and must fail as invalid input.
    for (lat, lon) in [(91.0, 0.0), (-90.5, 0.0), (0.0, 181.0), (f64::NAN, 0.0)] {
        match import_open_meteo(lat, lon) {
            Err(DataError::InvalidInput(msg)) => assert!(msg.contains("lat") || msg.contains("lon"), "{msg}"),
            other => panic!("import_open_meteo({lat}, {lon}) must refuse before network, got {other:?}"),
        }
    }
    for bad in ["", "ABC", "ABCDE", "AB-1"] {
        match import_metar(bad) {
            Err(DataError::InvalidInput(_)) => {}
            other => panic!("import_metar({bad:?}) must refuse before network, got {other:?}"),
        }
    }

    // The freeze stamp is a real UTC ISO-8601 date in this century.
    let stamp = utc_now_iso8601();
    assert_eq!(stamp.len(), 20, "{stamp}");
    assert!(stamp.ends_with('Z'), "{stamp}");
    let year: i32 = stamp[..4].parse().unwrap();
    assert!((2020..2100).contains(&year), "{stamp}");
}

#[test]
fn era5_credentials_require_env_key_or_cdsapirc_key_line() {
    let saved: Vec<(String, Option<String>)> = ["CDSAPI_KEY", "HOME", "USERPROFILE"]
        .into_iter()
        .map(|k| (k.to_string(), std::env::var(k).ok()))
        .collect();
    let restore = || {
        for (k, v) in &saved {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
    };
    let home = temp_dir("cds_home");

    // No env key and no cdsapirc in the home directory: MissingCredentials.
    std::env::remove_var("CDSAPI_KEY");
    std::env::set_var("HOME", &home);
    std::env::set_var("USERPROFILE", &home);
    assert!(matches!(check_era5_credentials(), Err(DataError::MissingCredentials)));

    // An empty key line is not a credential.
    std::fs::write(home.join(".cdsapirc"), "url: https://cds.climate.copernicus.eu/api/v2\nkey:\n").unwrap();
    assert!(matches!(check_era5_credentials(), Err(DataError::MissingCredentials)));

    // A key line is.
    std::fs::write(home.join(".cdsapirc"), "url: https://cds.climate.copernicus.eu/api/v2\nkey: 1234:abcd\n").unwrap();
    assert!(check_era5_credentials().is_ok());

    // The environment variable wins even with a clean home; whitespace is not a key.
    let _ = std::fs::remove_file(home.join(".cdsapirc"));
    std::env::set_var("CDSAPI_KEY", "   ");
    assert!(matches!(check_era5_credentials(), Err(DataError::MissingCredentials)));
    std::env::set_var("CDSAPI_KEY", "placeholder-not-a-real-key");
    assert!(check_era5_credentials().is_ok());

    restore();
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn committed_weather_samples_load_as_verified_records() {
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("data");
    let mut seen = 0usize;
    for entry in std::fs::read_dir(&data_dir).expect("data/ directory").flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let (data, integrity) = load_frozen_weather(&path)
            .unwrap_or_else(|e| panic!("committed sample {} must load: {e}", path.display()));
        assert_eq!(integrity, RecordIntegrity::Verified, "{}", path.display());
        assert!(!data.provenance.source.is_empty());
        assert!(!data.provenance.sample_utc.is_empty());
        seen += 1;
    }
    assert!(seen >= 1, "no committed weather samples found in {}", data_dir.display());
}

#[test]
fn provenance_struct_denies_unknown_fields() {
    // A typo in the provenance block is refused by serde, not silently dropped.
    let mut value = serde_json::to_value(sample()).unwrap();
    value["provenance"]["sourcee"] = serde_json::json!("typo");
    let text = value.to_string();
    let err = serde_json::from_str::<FrozenWeatherData>(&text)
        .expect_err("unknown provenance field must be refused")
        .to_string();
    assert!(err.contains("sourcee"), "{err}");
    // The struct fields round-trip as JSON with the documented names.
    let back: FrozenWeatherData = serde_json::from_str(&serde_json::to_string(&sample()).unwrap()).unwrap();
    assert_eq!(back.provenance.sample_utc, "2026-12-13T00:00:00Z");
    let _ = FrozenWeatherProvenance {
        source: String::new(),
        url: String::new(),
        sample_utc: String::new(),
        frozen_at_utc: String::new(),
        sha256: String::new(),
        record_sha256: String::new(),
    };
}
