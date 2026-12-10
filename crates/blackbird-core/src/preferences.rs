use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Units {
    #[default]
    Si,
    Imperial,
}

fn default_units() -> Units {
    Units::Si
}

fn default_colormap() -> String {
    "viridis".to_owned()
}

fn default_live_mode() -> String {
    "poiseuille".to_owned()
}

fn default_project_dir() -> Option<String> {
    None
}

fn default_log_verbosity() -> String {
    "info".to_owned()
}

fn nonempty_env_var(name: &str) -> Option<String> {
    match std::env::var(name) {
        Ok(value) if !value.is_empty() => Some(value),
        _ => None,
    }
}

#[derive(Debug, Error)]
pub enum PreferencesError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unknown preference key '{0}'")]
    UnknownKey(String),
    #[error("invalid value '{value}' for preference key '{key}'")]
    InvalidValue { key: String, value: String },
}

// Preferences never change solver results: `units` is display-only and `log_verbosity` is logging-only. SI is canonical in files.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Preferences {
    #[serde(default = "default_units")]
    pub units: Units,
    #[serde(default = "default_colormap")]
    pub default_colormap: String,
    #[serde(default = "default_live_mode")]
    pub default_live_mode: String,
    #[serde(default = "default_project_dir")]
    pub default_project_dir: Option<String>,
    #[serde(default = "default_log_verbosity")]
    pub log_verbosity: String,
}

impl Preferences {
    #[allow(clippy::should_implement_trait)]
    pub fn default() -> Self {
        Self {
            units: default_units(),
            default_colormap: default_colormap(),
            default_live_mode: default_live_mode(),
            default_project_dir: default_project_dir(),
            log_verbosity: default_log_verbosity(),
        }
    }

    pub fn path() -> PathBuf {
        let configured = if cfg!(target_os = "windows") {
            nonempty_env_var("APPDATA").map(|appdata| {
                PathBuf::from(appdata)
                    .join("blackbird")
                    .join("preferences.json")
            })
        } else {
            nonempty_env_var("HOME").map(|home| {
                if cfg!(target_os = "linux") {
                    PathBuf::from(home)
                        .join(".config")
                        .join("blackbird")
                        .join("preferences.json")
                } else {
                    PathBuf::from(home)
                        .join(".blackbird")
                        .join("preferences.json")
                }
            })
        };

        configured.unwrap_or_else(|| {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join(".blackbird")
                .join("preferences.json")
        })
    }

    pub fn load() -> (Self, Option<String>) {
        Self::load_from(&Self::path())
    }

    pub fn load_from(path: &Path) -> (Self, Option<String>) {
        match std::fs::read_to_string(path) {
            Ok(contents) => match serde_json::from_str(&contents) {
                Ok(preferences) => (preferences, None),
                Err(error) => (
                    Self::default(),
                    Some(format!(
                        "warning: could not parse preferences file '{}': {error}; defaults are used",
                        path.display()
                    )),
                ),
            },
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                (Self::default(), None)
            }
            Err(error) => (
                Self::default(),
                Some(format!(
                    "warning: could not read preferences file '{}': {error}; defaults are used",
                    path.display()
                )),
            ),
        }
    }

    pub fn save(&self) -> Result<(), PreferencesError> {
        self.save_to(&Self::path())
    }

    pub fn save_to(&self, path: &Path) -> Result<(), PreferencesError> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)?;
        }

        let mut json = serde_json::to_string_pretty(self)?;
        json.push('\n');
        std::fs::write(path, json)?;
        Ok(())
    }

    pub fn set(&mut self, key: &str, value: &str) -> Result<(), PreferencesError> {
        match key {
            "units" => {
                self.units = match value {
                    "si" => Units::Si,
                    "imperial" => Units::Imperial,
                    _ => {
                        return Err(PreferencesError::InvalidValue {
                            key: key.to_owned(),
                            value: value.to_owned(),
                        });
                    }
                };
                Ok(())
            }
            "default_colormap" => {
                if !matches!(value, "viridis" | "turbo" | "blue_white_red") {
                    return Err(PreferencesError::InvalidValue {
                        key: key.to_owned(),
                        value: value.to_owned(),
                    });
                }
                self.default_colormap = value.to_owned();
                Ok(())
            }
            "default_live_mode" => {
                if !matches!(
                    value,
                    "poiseuille" | "cylinder" | "uvlm" | "newmark" | "none"
                ) {
                    return Err(PreferencesError::InvalidValue {
                        key: key.to_owned(),
                        value: value.to_owned(),
                    });
                }
                self.default_live_mode = value.to_owned();
                Ok(())
            }
            "default_project_dir" => {
                self.default_project_dir = if value.is_empty() {
                    None
                } else {
                    Some(value.to_owned())
                };
                Ok(())
            }
            "log_verbosity" => {
                if !matches!(value, "error" | "warn" | "info" | "debug" | "trace") {
                    return Err(PreferencesError::InvalidValue {
                        key: key.to_owned(),
                        value: value.to_owned(),
                    });
                }
                self.log_verbosity = value.to_owned();
                Ok(())
            }
            _ => Err(PreferencesError::UnknownKey(key.to_owned())),
        }
    }
}

impl Default for Preferences {
    fn default() -> Self {
        Self::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn test_dir(test_name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "blackbird_preferences_test_{}_{}",
            std::process::id(),
            test_name
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temporary preferences test directory");
        dir
    }

    #[test]
    fn defaults_are_documented() {
        let prefs = Preferences::default();

        assert_eq!(prefs.units, Units::Si);
        assert_eq!(prefs.default_colormap, "viridis");
        assert_eq!(prefs.default_live_mode, "poiseuille");
        assert_eq!(prefs.default_project_dir, None);
        assert_eq!(prefs.log_verbosity, "info");
    }

    #[test]
    fn round_trip_all_fields() {
        let dir = test_dir("round_trip_all_fields");
        let path = dir.join("nested").join("preferences.json");

        let mut prefs = Preferences::default();
        prefs.set("units", "imperial").expect("set units");
        prefs
            .set("default_colormap", "turbo")
            .expect("set default_colormap");
        prefs
            .set("default_live_mode", "cylinder")
            .expect("set default_live_mode");
        prefs
            .set("default_project_dir", "/tmp/blackbird_project")
            .expect("set default_project_dir");
        prefs
            .set("log_verbosity", "debug")
            .expect("set log_verbosity");

        prefs.save_to(&path).expect("save preferences");

        let (loaded, warning) = Preferences::load_from(&path);
        assert_eq!(warning, None);
        assert_eq!(loaded, prefs);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_file_returns_defaults() {
        let dir = test_dir("missing_file_returns_defaults");
        let path = dir.join("preferences.json");

        let (loaded, warning) = Preferences::load_from(&path);
        assert_eq!(loaded, Preferences::default());
        assert_eq!(warning, None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_key_and_invalid_value_rejected() {
        let mut prefs = Preferences::default();

        match prefs.set("nope", "x") {
            Err(PreferencesError::UnknownKey(key)) => assert_eq!(key, "nope"),
            Err(error) => panic!("expected UnknownKey for 'nope', got {error:?}"),
            Ok(()) => panic!("expected UnknownKey for 'nope', but set succeeded"),
        }

        match prefs.set("default_colormap", "rainbow") {
            Err(PreferencesError::InvalidValue { key, value }) => {
                assert_eq!(key, "default_colormap");
                assert_eq!(value, "rainbow");
            }
            Err(error) => {
                panic!("expected InvalidValue for 'default_colormap', got {error:?}")
            }
            Ok(()) => {
                panic!("expected InvalidValue for 'default_colormap', but set succeeded")
            }
        }

        match prefs.set("units", "furlongs") {
            Err(PreferencesError::InvalidValue { key, value }) => {
                assert_eq!(key, "units");
                assert_eq!(value, "furlongs");
            }
            Err(error) => panic!("expected InvalidValue for 'units', got {error:?}"),
            Ok(()) => panic!("expected InvalidValue for 'units', but set succeeded"),
        }
    }

    #[test]
    fn missing_field_parses_with_default() {
        let dir = test_dir("missing_field_parses_with_default");
        let path = dir.join("preferences.json");
        fs::write(&path, r#"{"default_colormap": "turbo"}"#)
            .expect("write partial preferences");

        let (loaded, warning) = Preferences::load_from(&path);

        assert_eq!(warning, None);
        assert_eq!(loaded.units, Units::Si);
        assert_eq!(loaded.default_colormap, "turbo");
        assert_eq!(loaded.default_live_mode, "poiseuille");
        assert_eq!(loaded.default_project_dir, None);
        assert_eq!(loaded.log_verbosity, "info");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unparsable_file_returns_defaults_with_warning() {
        let dir = test_dir("unparsable_file_returns_defaults_with_warning");
        let path = dir.join("preferences.json");
        fs::write(&path, "{not json").expect("write unparsable preferences");

        let (loaded, warning) = Preferences::load_from(&path);

        assert_eq!(loaded, Preferences::default());
        let warning = warning.expect("unparsable preferences should produce a warning");
        assert!(warning.contains(&path.display().to_string()));
        assert!(warning.contains("defaults are used"));

        let _ = fs::remove_dir_all(&dir);
    }
}
